#!/usr/bin/env python3
"""CUDA FK/IK and self-collision gate for direct-SDK TCB705 inference.

Runs under the dedicated cuRobo Conda environment and communicates with the
Python-3.12 camera bridge through line-delimited JSON.  It deliberately uses
the same single-arm collision models as the cuRobo VR path, so it checks each
arm's self collision only; it does not model arm-to-arm or scene collisions.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from tcb705_dual_sdk_infer.common import load_config
from tcb705_dual_sdk_infer.joint_limit_recovery import (
    interpolate_pose_wxyz,
    joint_limit_projection_scale,
)
from tcb705_dual_sdk_infer.trajectory_smoothing import evaluate_arm_joint_candidate


class ArmCuroboBackend:
    """One TCB705 FK/IK solver, optionally with per-arm self collision."""

    def __init__(
        self,
        side: str,
        config_path: str,
        max_cost: float,
        self_collision_enabled: bool,
        optimization_dt: float,
        joint_limits_deg: list[list[float]],
        joint_limit_soft_margin_deg: float,
        max_ik_candidate_step_deg: float,
        joint_limit_recovery_enabled: bool,
        joint_limit_recovery_activation_margin_deg: float,
        joint_limit_recovery_cushion: float,
        joint_limit_recovery_retry_factors: list[float],
    ) -> None:
        try:
            import torch
            from curobo.config_io import load_yaml
            from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
            from curobo.kinematics import Kinematics
            from curobo.types import DeviceCfg, GoalToolPose, JointState, Pose
            from curobo._src.cost.cost_self_collision import SelfCollisionCost
            from curobo._src.cost.cost_self_collision_cfg import SelfCollisionCostCfg
            from curobo._src.types.robot import RobotCfg
        except Exception as exc:  # pragma: no cover - deployment dependency
            raise RuntimeError(f"cuRobo import failed: {exc}") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("cuRobo FK/IK requires a CUDA GPU")

        path = Path(config_path)
        if not path.is_file():
            raise FileNotFoundError(f"{side} collision config not found: {path}")
        self.side = side
        self.max_cost = float(max_cost)
        self.self_collision_enabled = bool(self_collision_enabled)
        self.joint_limits_deg = np.asarray(joint_limits_deg, dtype=np.float64).reshape(7, 2)
        self.joint_limit_soft_margin_deg = max(0.0, float(joint_limit_soft_margin_deg))
        self.max_ik_candidate_step_deg = max(0.0, float(max_ik_candidate_step_deg))
        self.joint_limit_recovery_enabled = bool(joint_limit_recovery_enabled)
        self.joint_limit_recovery_activation_margin_deg = max(
            self.joint_limit_soft_margin_deg,
            float(joint_limit_recovery_activation_margin_deg),
        )
        self.joint_limit_recovery_cushion = float(joint_limit_recovery_cushion)
        if not 0.0 < self.joint_limit_recovery_cushion <= 1.0:
            raise ValueError("joint-limit pose projection cushion must be in (0, 1]")
        self.joint_limit_recovery_retry_factors = [
            float(value) for value in joint_limit_recovery_retry_factors
        ]
        if (
            not self.joint_limit_recovery_retry_factors
            or self.joint_limit_recovery_retry_factors[0] != 1.0
            or self.joint_limit_recovery_retry_factors[-1] != 0.0
            or any(a <= b for a, b in zip(
                self.joint_limit_recovery_retry_factors,
                self.joint_limit_recovery_retry_factors[1:],
            ))
        ):
            raise ValueError("pose projection retry factors must decrease from 1.0 to 0.0")
        self.device_cfg = DeviceCfg(device=torch.device("cuda", 0))
        robot_data = load_yaml(str(path))
        robot_cfg = RobotCfg.create(
            robot_data,
            device_cfg=self.device_cfg,
            # Keep the robot config compatible with the existing CuRobo YAML.
            # The fast path disables collision work in IK and never evaluates
            # the collision cost below.
            load_collision_spheres=True,
        )
        self.kinematics = Kinematics(robot_cfg.kinematics)
        self.joint_names = list(self.kinematics.joint_names)
        if len(self.joint_names) != 7:
            raise RuntimeError(f"{side}: cuRobo found {len(self.joint_names)} joints, expected 7")
        self.JointState = JointState
        self.GoalToolPose = GoalToolPose
        self.Pose = Pose
        self.torch = torch
        tool_frames = list(robot_data["kinematics"].get("tool_frames", []))
        if len(tool_frames) != 1:
            raise RuntimeError(f"{side}: expected exactly one tool frame, got {tool_frames}")
        self.tool_frame = str(tool_frames[0])
        self.ik = InverseKinematics(
            InverseKinematicsCfg.create(
                robot=robot_cfg,
                num_seeds=4,
                seed_solver_num_seeds=4,
                max_batch_size=1,
                self_collision_check=self.self_collision_enabled,
                load_collision_spheres=self.self_collision_enabled,
                use_cuda_graph=True,
                optimization_dt=float(optimization_dt),
                velocity_regularization_weight=1.0,
                acceleration_regularization_weight=10.0,
                position_tolerance=0.003,
                orientation_tolerance=0.05,
                success_requires_convergence=True,
            )
        )
        self.cost = None
        if self.self_collision_enabled:
            self.cost = SelfCollisionCost(
                SelfCollisionCostCfg(
                    weight=1.0,
                    device_cfg=self.device_cfg,
                    self_collision_kin_config=robot_cfg.kinematics.self_collision_config,
                    store_pair_distance=False,
                )
            )
            self.cost.setup_batch_tensors(1, 1)

    def _joint_state(self, joints_rad: list[float]):
        q = np.asarray(joints_rad, dtype=np.float32)
        if q.shape != (7,) or not np.all(np.isfinite(q)):
            raise ValueError(f"{self.side}: expected seven finite joint radians, got {q.shape}")
        return self.JointState.from_numpy(
            joint_names=self.joint_names,
            position=q.reshape(1, 7),
            device_cfg=self.device_cfg,
        )

    def check(self, joints_rad: list[float]) -> dict[str, Any]:
        if not self.self_collision_enabled:
            return {"allowed": True, "self_collision_cost": None, "max_self_collision_cost": None, "skipped": True}
        state = self._joint_state(joints_rad)
        kin_state = self.kinematics.compute_kinematics(state)
        if kin_state.robot_spheres is None:
            raise RuntimeError(f"{self.side}: cuRobo collision spheres were not generated")
        cost = float(self.cost.forward(kin_state.robot_spheres).max().item())
        return {
            "allowed": bool(cost <= self.max_cost),
            "self_collision_cost": cost,
            "max_self_collision_cost": self.max_cost,
        }

    def fk(self, joints_rad: list[float]) -> dict[str, list[float]]:
        pose = self.ik.compute_kinematics(self._joint_state(joints_rad)).tool_poses.get_link_pose(self.tool_frame)
        position = pose.position.reshape(-1, 3)[0].detach().cpu().numpy().astype(float)
        quaternion = pose.quaternion.reshape(-1, 4)[0].detach().cpu().numpy().astype(float)
        return {"position_m": position.tolist(), "quaternion_wxyz": quaternion.tolist()}

    def solve_eef(self, current_joints_rad: list[float], position_m: list[float], quaternion_wxyz: list[float]) -> dict[str, Any]:
        position = np.asarray(position_m, dtype=np.float32)
        quaternion = np.asarray(quaternion_wxyz, dtype=np.float32)
        if position.shape != (3,) or quaternion.shape != (4,) or not np.all(np.isfinite(position)) or not np.all(np.isfinite(quaternion)):
            raise ValueError(f"{self.side}: invalid EEF target")
        norm = float(np.linalg.norm(quaternion))
        if norm <= 1.0e-8:
            raise ValueError(f"{self.side}: EEF target has a zero quaternion")
        pose = self.Pose(
            position=self.torch.as_tensor(position.reshape(1, 3), device=self.device_cfg.device),
            quaternion=self.torch.as_tensor((quaternion / norm).reshape(1, 4), device=self.device_cfg.device),
        )
        goal = self.GoalToolPose.from_poses({self.tool_frame: pose}, ordered_tool_frames=[self.tool_frame], num_goalset=1)
        current_state = self._joint_state(current_joints_rad)
        result = self.ik.solve_pose(goal_tool_poses=goal, current_state=current_state, return_seeds=1)
        success = bool(result.success.reshape(-1)[0].item()) and result.js_solution is not None
        report: dict[str, Any] = {
            "allowed": False,
            "ik_success": success,
            "position_error_m": float(result.position_error.reshape(-1)[0].item()),
            "orientation_error_rad": float(result.rotation_error.reshape(-1)[0].item()),
            "resolved_position_m": position.astype(float).tolist(),
            "resolved_quaternion_wxyz": (quaternion / norm).astype(float).tolist(),
        }
        if not success:
            return report
        joints = result.js_solution.position.reshape(-1, 7)[0].detach().cpu().numpy().astype(float).tolist()
        joint_guard = evaluate_arm_joint_candidate(
            joints,
            current_joints_rad,
            self.joint_limits_deg,
            soft_margin_deg=self.joint_limit_soft_margin_deg,
            max_candidate_step_deg=self.max_ik_candidate_step_deg,
        )
        report["joints_rad"] = joints
        report["joint_guard"] = joint_guard
        recovery_guard = evaluate_arm_joint_candidate(
            joints,
            current_joints_rad,
            self.joint_limits_deg,
            soft_margin_deg=self.joint_limit_recovery_activation_margin_deg,
            max_candidate_step_deg=self.max_ik_candidate_step_deg,
        )
        recovery_needed = bool(
            self.joint_limit_recovery_enabled
            and recovery_guard["soft_limit_outward_violations"]
        )
        if recovery_needed:
            recovered = self._recover_from_outward_joint_limit(
                position,
                quaternion / norm,
                current_joints_rad,
                joints,
                joint_guard,
                recovery_guard,
            )
            report["joint_limit_recovery"] = recovered["telemetry"]
            if recovered["selected"] is not None:
                selected = recovered["selected"]
                joints = selected["joints_rad"]
                joint_guard = selected["joint_guard"]
                report["joints_rad"] = joints
                report["joint_guard"] = joint_guard
                report["position_error_m"] = selected["position_error_m"]
                report["orientation_error_rad"] = selected["orientation_error_rad"]
                report["resolved_position_m"] = selected["projected_position_m"]
                report["resolved_quaternion_wxyz"] = selected["projected_quaternion_wxyz"]
            else:
                report["reason"] = "joint_limit_recovery_unavailable"
                return report
        if not bool(joint_guard["allowed"]):
            report["reason"] = joint_guard["reason"]
            return report
        if self.self_collision_enabled:
            report.update(self.check(joints))
        else:
            # IK succeeded and this explicit fast mode has no collision gate.
            report.update(
                {
                    "allowed": True,
                    "self_collision_cost": None,
                    "max_self_collision_cost": None,
                    "self_collision_skipped": True,
                }
            )
        return report

    def _recover_from_outward_joint_limit(
        self,
        target_position_m: np.ndarray,
        target_quaternion_wxyz: np.ndarray,
        current_joints_rad: list[float],
        primary_joints_rad: list[float],
        primary_guard: dict[str, Any],
        recovery_guard: dict[str, Any],
    ) -> dict[str, Any]:
        """Shorten one EEF increment so it stops at the joint comfort boundary."""

        current_pose = self.fk(current_joints_rad)
        projection_scale, scale_report = joint_limit_projection_scale(
            primary_joints_rad,
            current_joints_rad,
            recovery_guard["soft_limit_outward_violations"],
            self.joint_limits_deg,
            self.joint_limit_recovery_activation_margin_deg,
            cushion=self.joint_limit_recovery_cushion,
        )
        telemetry: dict[str, Any] = {
            "attempted": True,
            "method": "eef_pose_projection",
            "activation_margin_deg": self.joint_limit_recovery_activation_margin_deg,
            "primary_joint_guard": primary_guard,
            "activation_joint_guard": recovery_guard,
            "scale": scale_report,
            "candidates": [],
            "selected": False,
        }
        current_position = np.asarray(current_pose["position_m"], dtype=np.float64)
        current_quaternion = np.asarray(current_pose["quaternion_wxyz"], dtype=np.float64)
        for factor in self.joint_limit_recovery_retry_factors:
            applied_scale = float(projection_scale * factor)
            projected_position, projected_quaternion = interpolate_pose_wxyz(
                current_position,
                current_quaternion,
                target_position_m,
                target_quaternion_wxyz,
                applied_scale,
            )
            pose = self.Pose(
                position=self.torch.as_tensor(
                    projected_position.astype(np.float32).reshape(1, 3),
                    device=self.device_cfg.device,
                ),
                quaternion=self.torch.as_tensor(
                    projected_quaternion.astype(np.float32).reshape(1, 4),
                    device=self.device_cfg.device,
                ),
            )
            goal = self.GoalToolPose.from_poses(
                {self.tool_frame: pose},
                ordered_tool_frames=[self.tool_frame],
                num_goalset=1,
            )
            result = self.ik.solve_pose(
                goal_tool_poses=goal,
                current_state=self._joint_state(current_joints_rad),
                return_seeds=1,
            )
            success = bool(result.success.reshape(-1)[0].item()) and result.js_solution is not None
            candidate = (
                result.js_solution.position.reshape(-1, 7)[0].detach().cpu().numpy().astype(float)
                if success else np.asarray(current_joints_rad, dtype=np.float64)
            )
            candidate_guard = evaluate_arm_joint_candidate(
                candidate,
                current_joints_rad,
                self.joint_limits_deg,
                soft_margin_deg=self.joint_limit_recovery_activation_margin_deg,
                max_candidate_step_deg=self.max_ik_candidate_step_deg,
            )
            item: dict[str, Any] = {
                "factor": factor,
                "applied_scale": applied_scale,
                "ik_success": success,
                "position_error_m": float(result.position_error.reshape(-1)[0].item()),
                "orientation_error_rad": float(result.rotation_error.reshape(-1)[0].item()),
                "projected_position_m": projected_position.tolist(),
                "projected_quaternion_wxyz": projected_quaternion.tolist(),
                "joints_rad": candidate.tolist(),
                "joint_guard": candidate_guard,
            }
            telemetry["candidates"].append(item)
            if success and bool(candidate_guard["allowed"]):
                collision = self.check(item["joints_rad"])
                item["collision"] = collision
                if bool(collision["allowed"]):
                    # Downstream logging and the hard guard still use the
                    # original safety margin, not the wider comfort margin.
                    item["joint_guard"] = evaluate_arm_joint_candidate(
                        candidate,
                        current_joints_rad,
                        self.joint_limits_deg,
                        soft_margin_deg=self.joint_limit_soft_margin_deg,
                        max_candidate_step_deg=self.max_ik_candidate_step_deg,
                    )
                    telemetry["selected"] = True
                    telemetry["selected_factor"] = factor
                    telemetry["selected_scale"] = applied_scale
                    telemetry["selected_margin_deg"] = float(
                        candidate_guard["minimum_limit_margin_deg"]
                    )
                    return {"selected": item, "telemetry": telemetry}
        telemetry["reason"] = "no_continuous_collision_free_projected_pose"
        return {"selected": None, "telemetry": telemetry}


class DualCollisionGate:
    """Own two independent TCB705 FK/IK backends, with optional collision."""

    def __init__(self, config: dict[str, Any], self_collision_enabled: bool, optimization_dt: float) -> None:
        curobo = config["curobo"]
        joint_limits_deg = config["robot"]["joint_limits_deg"]
        joint_limit_soft_margin_deg = float(curobo.get("joint_limit_soft_margin_deg", 3.0))
        max_ik_candidate_step_deg = float(curobo.get("max_ik_candidate_step_deg", 20.0))
        recovery = curobo.get("joint_limit_pose_projection", {})
        recovery_enabled = bool(recovery.get("enabled", True))
        recovery_activation_margin_deg = float(recovery.get("activation_margin_deg", 8.0))
        recovery_cushion = float(recovery.get("cushion", 0.95))
        recovery_retry_factors = list(recovery.get("retry_factors", [1.0, 0.5, 0.0]))
        self.self_collision_enabled = bool(self_collision_enabled)
        self.checkers = {
            "left": ArmCuroboBackend(
                "left", str(curobo["left_collision_config"]), float(curobo["max_self_collision_cost"]),
                self.self_collision_enabled, optimization_dt, joint_limits_deg,
                joint_limit_soft_margin_deg, max_ik_candidate_step_deg,
                recovery_enabled, recovery_activation_margin_deg, recovery_cushion, recovery_retry_factors,
            ),
            "right": ArmCuroboBackend(
                "right", str(curobo["right_collision_config"]), float(curobo["max_self_collision_cost"]),
                self.self_collision_enabled, optimization_dt, joint_limits_deg,
                joint_limit_soft_margin_deg, max_ik_candidate_step_deg,
                recovery_enabled, recovery_activation_margin_deg, recovery_cushion, recovery_retry_factors,
            ),
        }

    def status(self) -> dict[str, Any]:
        return {
            "arms": {side: {
                "joints": len(checker.joint_names),
                "max_self_collision_cost": checker.max_cost,
                "joint_limit_soft_margin_deg": checker.joint_limit_soft_margin_deg,
                "max_ik_candidate_step_deg": checker.max_ik_candidate_step_deg,
                "joint_limit_pose_projection": {
                    "enabled": checker.joint_limit_recovery_enabled,
                    "activation_margin_deg": checker.joint_limit_recovery_activation_margin_deg,
                    "cushion": checker.joint_limit_recovery_cushion,
                    "retry_factors": checker.joint_limit_recovery_retry_factors,
                },
            }
                     for side, checker in self.checkers.items()},
            "scope": "per-arm self-collision only" if self.self_collision_enabled else "FK/IK only; self-collision disabled",
        }

    def check(self, request: dict[str, Any]) -> dict[str, Any]:
        reports = {
            side: self.checkers[side].check(request[f"{side}_joints_rad"])
            for side in ("left", "right")
        }
        return {"allowed": all(report["allowed"] for report in reports.values()), "arms": reports}

    def fk(self, request: dict[str, Any]) -> dict[str, Any]:
        return {
            side: self.checkers[side].fk(request[f"{side}_joints_rad"])
            for side in ("left", "right")
        }

    def solve_eef(self, request: dict[str, Any]) -> dict[str, Any]:
        action = np.asarray(request["action"], dtype=np.float64)
        if action.shape != (16,) or not np.all(np.isfinite(action)):
            raise ValueError(f"expected finite EEF action [16], got {action.shape}")
        reports = {
            "left": self.checkers["left"].solve_eef(request["left_joints_rad"], action[:3].tolist(), action[3:7].tolist()),
            "right": self.checkers["right"].solve_eef(request["right_joints_rad"], action[8:11].tolist(), action[11:15].tolist()),
        }
        allowed = all(report["allowed"] for report in reports.values())
        result: dict[str, Any] = {"allowed": allowed, "arms": reports}
        if allowed:
            result["joint_action"] = [
                *reports["left"]["joints_rad"], float(np.clip(action[7], 0.0, 1.0)),
                *reports["right"]["joints_rad"], float(np.clip(action[15], 0.0, 1.0)),
            ]
            result["resolved_eef_action"] = [
                *reports["left"]["resolved_position_m"],
                *reports["left"]["resolved_quaternion_wxyz"],
                float(np.clip(action[7], 0.0, 1.0)),
                *reports["right"]["resolved_position_m"],
                *reports["right"]["resolved_quaternion_wxyz"],
                float(np.clip(action[15], 0.0, 1.0)),
            ]
        else:
            blocked_reasons = [
                f"{side}:{report.get('reason') or ('ik_failed' if not report.get('ik_success') else 'collision_rejected')}"
                for side, report in reports.items()
                if not bool(report.get("allowed", False))
            ]
            result["reason"] = ";".join(blocked_reasons)
        return result

    def solve_eef_chunk(self, request: dict[str, Any]) -> dict[str, Any]:
        """VR-style continuous IK: each point seeds the next in this worker."""
        actions = np.asarray(request["actions"], dtype=np.float64)
        if actions.ndim != 2 or actions.shape[0] == 0 or actions.shape[1] != 16 or not np.all(np.isfinite(actions)):
            raise ValueError(f"expected non-empty finite EEF actions [N,16], got {actions.shape}")
        left_joints = [float(value) for value in request["left_joints_rad"]]
        right_joints = [float(value) for value in request["right_joints_rad"]]
        reports: list[dict[str, Any]] = []
        joint_actions: list[list[float]] = []
        for action in actions:
            left = self.checkers["left"].solve_eef(left_joints, action[:3].tolist(), action[3:7].tolist())
            right = self.checkers["right"].solve_eef(right_joints, action[8:11].tolist(), action[11:15].tolist())
            allowed = bool(left["allowed"] and right["allowed"])
            report = {"allowed": allowed, "arms": {"left": left, "right": right}}
            reports.append(report)
            if not allowed:
                return {"allowed": False, "ik_reports": reports, "joint_actions": joint_actions}
            left_joints = [float(value) for value in left["joints_rad"]]
            right_joints = [float(value) for value in right["joints_rad"]]
            joint_actions.append(
                [*left_joints, float(np.clip(action[7], 0.0, 1.0)), *right_joints, float(np.clip(action[15], 0.0, 1.0))]
            )
        return {"allowed": True, "ik_reports": reports, "joint_actions": joint_actions}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--disable-self-collision", action="store_true")
    parser.add_argument("--vr-style", action="store_true", help="use VR continuous-IK optimization timestep")
    parser.add_argument("--control-hz", type=float, default=5.0)
    args = parser.parse_args()
    optimization_dt = 1.0 / max(1.0, float(args.control_hz)) if args.vr_style else 0.2
    gate = DualCollisionGate(
        load_config(args.config), self_collision_enabled=not args.disable_self_collision, optimization_dt=optimization_dt
    )
    for raw_line in sys.stdin:
        request: dict[str, Any] = {}
        try:
            request = json.loads(raw_line)
            command = request["command"]
            if command == "init":
                result = gate.status()
            elif command == "check":
                result = gate.check(request)
            elif command == "fk":
                result = gate.fk(request)
            elif command == "solve_eef":
                result = gate.solve_eef(request)
            elif command == "solve_eef_chunk":
                result = gate.solve_eef_chunk(request)
            elif command == "shutdown":
                result = {}
            else:
                raise ValueError(f"unknown command: {command}")
            response = {"id": request.get("id"), "ok": True, "result": result}
        except Exception as exc:
            response = {"id": request.get("id"), "ok": False, "error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(response), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
