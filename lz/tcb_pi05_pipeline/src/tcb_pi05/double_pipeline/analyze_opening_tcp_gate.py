#!/usr/bin/env python3
"""Compute reproducible left-arm opening TCP safety metrics from offline reports."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np


DEFAULT_URDF = Path("/home/ubuntu/lz/spacemouse_ros2/tl_robot_description/urdf/dual_tcb705.urdf")


def parse_xyz(value: str | None, default: tuple[float, float, float]) -> np.ndarray:
    return np.asarray([float(item) for item in value.split()] if value else default, dtype=np.float64)


def rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = [float(value) for value in rpy]
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.asarray([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    ry = np.asarray([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rz = np.asarray([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def axis_angle_matrix(axis: np.ndarray, theta: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    x, y, z = [float(value) for value in axis]
    c, s = math.cos(theta), math.sin(theta)
    one_c = 1.0 - c
    return np.asarray(
        [
            [c + x * x * one_c, x * y * one_c - z * s, x * z * one_c + y * s],
            [y * x * one_c + z * s, c + y * y * one_c, y * z * one_c - x * s],
            [z * x * one_c - y * s, z * y * one_c + x * s, c + z * z * one_c],
        ],
        dtype=np.float64,
    )


def transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return matrix


@dataclass(frozen=True)
class UrdfJoint:
    name: str
    parent: str
    child: str
    joint_type: str
    xyz: np.ndarray
    rpy: np.ndarray
    axis: np.ndarray


class SimpleUrdfFk:
    def __init__(self, urdf_path: Path, base_frame: str, end_frame: str) -> None:
        root = ET.parse(urdf_path).getroot()
        child_to_joint: dict[str, UrdfJoint] = {}
        for joint_element in root.findall("joint"):
            parent_element = joint_element.find("parent")
            child_element = joint_element.find("child")
            if parent_element is None or child_element is None:
                continue
            origin_element = joint_element.find("origin")
            axis_element = joint_element.find("axis")
            joint = UrdfJoint(
                name=str(joint_element.attrib["name"]),
                parent=str(parent_element.attrib["link"]),
                child=str(child_element.attrib["link"]),
                joint_type=str(joint_element.attrib.get("type", "fixed")),
                xyz=parse_xyz(
                    origin_element.attrib.get("xyz") if origin_element is not None else None,
                    (0.0, 0.0, 0.0),
                ),
                rpy=parse_xyz(
                    origin_element.attrib.get("rpy") if origin_element is not None else None,
                    (0.0, 0.0, 0.0),
                ),
                axis=parse_xyz(
                    axis_element.attrib.get("xyz") if axis_element is not None else None,
                    (1.0, 0.0, 0.0),
                ),
            )
            child_to_joint[joint.child] = joint

        reverse_chain: list[UrdfJoint] = []
        frame = end_frame
        while frame != base_frame:
            if frame not in child_to_joint:
                raise ValueError(f"Cannot trace URDF chain from {base_frame!r} to {end_frame!r}")
            joint = child_to_joint[frame]
            reverse_chain.append(joint)
            frame = joint.parent
        self.chain = list(reversed(reverse_chain))
        self.active_joint_names = [
            joint.name
            for joint in self.chain
            if joint.joint_type in ("revolute", "continuous", "prismatic")
        ]

    def position(self, joint_angles_rad: np.ndarray) -> np.ndarray:
        values = np.asarray(joint_angles_rad, dtype=np.float64).reshape(-1)
        if len(values) != len(self.active_joint_names):
            raise ValueError(f"Expected {len(self.active_joint_names)} joints, got {len(values)}")
        joint_values = dict(zip(self.active_joint_names, values, strict=True))
        pose = np.eye(4, dtype=np.float64)
        for joint in self.chain:
            pose = pose @ transform(rpy_matrix(joint.rpy), joint.xyz)
            if joint.joint_type in ("revolute", "continuous"):
                pose = pose @ transform(
                    axis_angle_matrix(joint.axis, joint_values[joint.name]), np.zeros(3)
                )
            elif joint.joint_type == "prismatic":
                pose = pose @ transform(np.eye(3), joint.axis * joint_values[joint.name])
        return pose[:3, 3]


def percentiles(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(array)),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "max": float(np.max(array)),
    }


def analyze_report(report_dir: Path, fk: SimpleUrdfFk, joint_limit_deg: float) -> dict[str, Any]:
    rows = [
        json.loads(line)
        for line in (report_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise RuntimeError(f"No frames found in {report_dir}")

    joint_error_deg: list[float] = []
    tcp_error_mm: list[float] = []
    backward_mm: list[float] = []
    limited_tcp_error_mm: list[float] = []
    limited_backward_mm: list[float] = []
    limit_rad = math.radians(joint_limit_deg)
    for row in rows:
        predicted = np.asarray(row["predicted_action"], dtype=np.float64)[:7]
        target = np.asarray(row["target_action"], dtype=np.float64)[:7]
        predicted_xyz = fk.position(predicted)
        target_xyz = fk.position(target)
        displacement = predicted_xyz - target_xyz
        limited = target + np.clip(predicted - target, -limit_rad, limit_rad)
        limited_displacement = fk.position(limited) - target_xyz

        joint_error_deg.append(float(np.degrees(np.max(np.abs(predicted - target)))))
        tcp_error_mm.append(float(np.linalg.norm(displacement) * 1000.0))
        backward_mm.append(float(max(0.0, -displacement[0]) * 1000.0))
        limited_tcp_error_mm.append(float(np.linalg.norm(limited_displacement) * 1000.0))
        limited_backward_mm.append(float(max(0.0, -limited_displacement[0]) * 1000.0))

    return {
        "report_dir": str(report_dir),
        "frames": len(rows),
        "joint_max_error_deg": percentiles(joint_error_deg),
        "left_tcp_false_move_mm": percentiles(tcp_error_mm),
        "left_backward_negative_x_mm": percentiles(backward_mm),
        "limited_joint_step_deg": joint_limit_deg,
        "limited_left_tcp_false_move_mm": percentiles(limited_tcp_error_mm),
        "limited_left_backward_negative_x_mm": percentiles(limited_backward_mm),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, action="append", required=True)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--joint-limit-deg", type=float, default=1.0)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    urdf = args.urdf.expanduser().resolve()
    if not urdf.is_file():
        raise FileNotFoundError(urdf)
    if args.joint_limit_deg <= 0:
        raise ValueError("--joint-limit-deg must be positive")
    fk = SimpleUrdfFk(urdf, "left_tl_robot_link0", "left_tl_robot_link_end")
    results = [
        analyze_report(path.expanduser().resolve(), fk, args.joint_limit_deg)
        for path in args.report_dir
    ]
    payload = {
        "urdf": str(urdf),
        "backward_definition": "max(0, -(predicted_tcp_x - target_tcp_x)) in left arm base frame",
        "results": results,
    }
    rendered = json.dumps(payload, indent=2) + "\n"
    if args.output is not None:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
        print(f"Report: {output}")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
