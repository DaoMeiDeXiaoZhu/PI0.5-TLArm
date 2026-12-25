#!/usr/bin/env python3
"""Validate the per-arm cuRobo collision configs without ROS or robot SDK."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from curobo.config_io import load_yaml
from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
from curobo.types import DeviceCfg, GoalToolPose, JointState, Pose
from curobo._src.types.robot import RobotCfg


DEFAULT_ROOT = Path("/home/ubuntu/lz/spacemouse_ros2/tl_kinematics/config/curobo")


def _validate_one(side: str, path: Path) -> None:
    data = load_yaml(str(path))
    device_cfg = DeviceCfg(device=torch.device("cuda", 0))
    robot_cfg = RobotCfg.create(
        data,
        device_cfg=device_cfg,
        load_collision_spheres=True,
    )
    tool_frame = f"{side}_tl_robot_link_end"
    ik_cfg = InverseKinematicsCfg.create(
        robot=robot_cfg,
        num_seeds=4,
        seed_solver_num_seeds=4,
        max_batch_size=1,
        self_collision_check=True,
        load_collision_spheres=True,
        use_cuda_graph=False,
        success_requires_convergence=True,
    )
    solver = InverseKinematics(ik_cfg)
    try:
        names = list(solver.kinematics.joint_names)
        if len(names) != 7:
            raise RuntimeError(f"{side}: expected 7 joints, got {names}")
        state = JointState.from_numpy(
            joint_names=names,
            position=torch.zeros((1, 7), dtype=torch.float32).cpu().numpy(),
            device_cfg=device_cfg,
        )
        kin = solver.compute_kinematics(state)
        pose = kin.tool_poses.get_link_pose(tool_frame)
        goal = GoalToolPose.from_poses(
            {tool_frame: pose}, ordered_tool_frames=[tool_frame], num_goalset=1
        )
        result = solver.solve_pose(
            goal_tool_poses=goal,
            current_state=state,
            return_seeds=1,
        )
        success = bool(result.success.reshape(-1)[0].item())
        print(f"{side}: joints=7 collision_solver_ready=True self_collision_solve={success}")
    finally:
        destroy = getattr(solver, "destroy", None)
        if destroy is not None:
            destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required for collision solver validation")
    for side in ("left", "right"):
        path = args.config_root / f"{side}_tcb705_collision.yml"
        if not path.is_file():
            raise SystemExit(f"missing collision config: {path}")
        _validate_one(side, path)
    print("collision config validation passed; no ROS or robot SDK was started")


if __name__ == "__main__":
    main()
