#!/usr/bin/env python3
"""Display JPEG frames sent by replay_lerobot_joint_target_dual_arm.py.

The replay environment may contain a headless OpenCV build.  This helper is
launched with system Python, whose OpenCV build has Qt/HighGUI support.
Protocol on stdin: uint32 big-endian JPEG length followed by JPEG bytes.
Protocol on stdout: one byte per frame, Q for quit, K otherwise, E on error.
"""

from __future__ import annotations

import struct
import sys

import cv2
import numpy as np


def read_exact(size: int) -> bytes | None:
    chunks = []
    remaining = int(size)
    while remaining:
        chunk = sys.stdin.buffer.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def main() -> int:
    window_name = sys.argv[1] if len(sys.argv) > 1 else "TCB705 replay cameras"
    try:
        while True:
            header = read_exact(4)
            if header is None:
                break
            size = struct.unpack("!I", header)[0]
            if size <= 0 or size > 50_000_000:
                raise RuntimeError(f"invalid JPEG size: {size}")
            payload = read_exact(size)
            if payload is None:
                break
            image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError("failed to decode JPEG frame")
            cv2.imshow(window_name, image)
            key = cv2.waitKey(1) & 0xFF
            sys.stdout.buffer.write(b"Q" if key in (ord("q"), 27) else b"K")
            sys.stdout.buffer.flush()
    except Exception as exc:
        print(f"camera viewer failed: {exc}", file=sys.stderr)
        try:
            sys.stdout.buffer.write(b"E")
            sys.stdout.buffer.flush()
        except Exception:
            pass
        return 1
    finally:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
