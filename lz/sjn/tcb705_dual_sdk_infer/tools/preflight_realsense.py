#!/usr/bin/env python3
"""Open the configured RealSense cameras and capture model-input frames only."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / ".python_bridge"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from tcb705_dual_sdk_infer.direct_bridge import RealSenseRig  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "default.json",
    )
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    rollout = config["rollout"]
    rig = RealSenseRig(
        config["cameras"],
        image_size=int(config["policy"]["image_size"]),
        start_timeout_sec=float(rollout.get("camera_start_timeout_sec", 10.0)),
        start_retries=int(rollout.get("camera_start_retries", 3)),
        open_retries=int(rollout.get("camera_open_retries", 3)),
        reopen_delay_sec=float(rollout.get("camera_reopen_delay_sec", 3.0)),
    )
    try:
        rig.start()
        images = rig.frames()
        for camera in config["cameras"]:
            key = str(camera["feature_key"])
            image = images[key]
            print(
                f"PASS role={camera['role']} serial={camera['serial']} "
                f"key={key} shape={image.shape} dtype={image.dtype} "
                f"min={int(image.min())} max={int(image.max())} mean={float(image.mean()):.2f}"
            )
    finally:
        rig.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
