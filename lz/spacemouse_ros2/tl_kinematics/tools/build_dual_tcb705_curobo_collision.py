#!/usr/bin/env python3
"""Build an experimental cuRobo collision-sphere config for dual TCB705.

This is an offline asset-generation tool.  It does not start ROS, open the
SDK, or connect to either arm.  The generated YAML is intentionally separate
from the default kinematics-only VR path until its sphere fit is reviewed.
"""

from __future__ import annotations

import argparse
import copy
import xml.etree.ElementTree as ET
from pathlib import Path

import torch

from curobo.robot_builder import RobotBuilder
from curobo._src.types.device_cfg import DeviceCfg


DEFAULT_URDF = Path(
    "/home/ubuntu/lz/spacemouse_ros2/tl_robot_description/urdf/dual_tcb705_collision.urdf"
)
DEFAULT_MESH_ROOT = Path(
    "/home/ubuntu/lz/spacemouse_ros2/tl_robot_description/meshes/TCB705_05N"
)
DEFAULT_OUTPUT_DIR = Path(
    "/home/ubuntu/lz/spacemouse_ros2/tl_kinematics/config/curobo"
)


def _write_single_arm_urdf(source: Path, side: str, output: Path) -> None:
    """Keep base_link and one arm branch so cuRobo sees exactly 7 joints."""
    tree = ET.parse(source)
    root = tree.getroot()
    prefix = f"{side}_tl_robot_"
    keep_links = {"base_link"}
    keep_links.update(f"{prefix}link{i}" for i in range(8))
    keep_links.add(f"{prefix}link_end")

    for link in list(root.findall("link")):
        if link.attrib.get("name") not in keep_links:
            root.remove(link)
    for joint in list(root.findall("joint")):
        parent = joint.find("parent")
        child = joint.find("child")
        if (
            parent is None
            or child is None
            or parent.attrib.get("link") not in keep_links
            or child.attrib.get("link") not in keep_links
        ):
            root.remove(joint)

    root.attrib["name"] = f"{side}_tcb705_collision"
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(copy.deepcopy(root)).write(output, encoding="utf-8", xml_declaration=True)


def _build_one_arm(
    *,
    side: str,
    urdf: Path,
    mesh_root: Path,
    output_dir: Path,
    sphere_density: float,
    iterations: int,
    collision_samples: int,
) -> None:
    side_urdf = output_dir / f"{side}_tcb705_collision.urdf"
    side_yaml = output_dir / f"{side}_tcb705_collision.yml"
    _write_single_arm_urdf(urdf, side, side_urdf)

    tool_frame = f"{side}_tl_robot_link_end"
    builder = RobotBuilder(
        urdf_path=str(side_urdf),
        asset_path=str(mesh_root),
        tool_frames=[tool_frame],
        device_cfg=DeviceCfg(device=torch.device("cuda", 0)),
    )
    if len(builder._joint_names) != 9:
        raise RuntimeError(
            f"{side}: expected 9 joints including the fixed base/TCP joints, "
            f"got {len(builder._joint_names)}: {builder._joint_names}"
        )
    spheres = builder.fit_collision_spheres(
        sphere_density=sphere_density,
        iterations=iterations,
        compute_metrics=True,
    )
    builder.compute_collision_matrix(
        prune_collisions=True,
        num_samples=collision_samples,
        seed=42,
    )
    config = builder.build()
    # The proven VR solver uses each arm's link0 as its cuRobo base frame.
    # Keep that exact frame here; using the dual URDF root base_link rotates
    # VR translation deltas into the world/base frame for the collision path.
    config.base_link = f"{side}_tl_robot_link0"
    collision_links = set(spheres)
    config.self_collision_ignore = {
        link: [name for name in names if name in collision_links]
        for link, names in (config.self_collision_ignore or {}).items()
        if link in collision_links
    }
    builder.save(config, str(side_yaml))
    active_joint_names = [
        name
        for name in builder._joint_names
        if not name.endswith("_joint0") and not name.endswith("_joint_end")
    ]
    print(
        f"wrote {side_yaml}: joints={len(active_joint_names)}, "
        f"links={len(spheres)}, spheres={sum(len(v) for v in spheres.values())}, "
        f"ignore_pairs={len(builder.collision_matrix)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--mesh-root", type=Path, default=DEFAULT_MESH_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sphere-density", type=float, default=0.5)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--collision-samples", type=int, default=1000)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA GPU is required for cuRobo sphere fitting; this tool does not "
            "modify the runtime path when CUDA is unavailable."
        )
    if not args.urdf.is_file():
        raise SystemExit(f"missing URDF: {args.urdf}")
    if not args.mesh_root.is_dir():
        raise SystemExit(f"missing mesh root: {args.mesh_root}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for side in ("left", "right"):
        _build_one_arm(
            side=side,
            urdf=args.urdf,
            mesh_root=args.mesh_root,
            output_dir=args.output_dir,
            sphere_density=args.sphere_density,
            iterations=args.iterations,
            collision_samples=args.collision_samples,
        )


if __name__ == "__main__":
    main()
