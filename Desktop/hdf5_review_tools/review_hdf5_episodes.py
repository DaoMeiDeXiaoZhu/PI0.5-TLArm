#!/usr/bin/env python3
"""Interactive HDF5 episode review with optional trajectory overlay.

Reads UMI data.hdf5 directly — no pre-rendered MP4 needed.
Layout: global camera (960x720, left) + left wrist / right wrist / XY panel (320x240 each, right column).

Controls:
  Q/q       - mark as problem, move to problem/ folder, next episode
  SPACE     - pause / resume
  N/Enter   - next episode (keep)
  P/p       - previous episode
  R/r       - restart current episode from frame 0
  +/=       - speed up  (0.25x → 0.5x → 1x → 2x → 4x → 8x)
  -         - slow down
  ESC       - quit

Usage:
  python3 sjn/review_hdf5_episodes.py [data_dir] [--calibration calib.json]

Examples:
  python3 sjn/review_hdf5_episodes.py sjn/data
  python3 sjn/review_hdf5_episodes.py sjn/data --calibration sjn/output/episode0_historical_extrinsics.json
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation


CAMERA_KEYS = {
    "global":      "cameraColor/global_camera",
    "left_wrist":  "cameraColor/left_wrist_camera",
    "right_wrist": "cameraColor/right_wrist_camera",
}
LEFT_COLOR  = (45,  75,  235)
RIGHT_COLOR = (235, 130,  35)
GT_COLOR    = (65,  210,  65)
SPEEDS      = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]


# ── drawing helpers ──────────────────────────────────────────────────────────

def scalar_text(value: Any) -> str:
    if isinstance(value, bytes):      return value.decode("utf-8")
    if isinstance(value, np.bytes_):  return bytes(value).decode("utf-8")
    if isinstance(value, str):        return value
    if isinstance(value, np.ndarray) and value.shape == ():
        return scalar_text(value.item())
    return str(value)


def draw_label(img: np.ndarray, text: str, pos: tuple[int, int],
               color: tuple[int, int, int] = (255, 255, 255)) -> None:
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color,     1, cv2.LINE_AA)


def draw_polyline(img: np.ndarray, pixels: np.ndarray,
                  color: tuple[int, int, int], dashed: bool) -> None:
    pixels = np.asarray(pixels, dtype=np.float64)
    for i in range(len(pixels) - 1):
        a, b = pixels[i], pixels[i + 1]
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            continue
        if dashed and i % 2:
            continue
        cv2.line(img, tuple(np.rint(a).astype(int)),
                 tuple(np.rint(b).astype(int)), color, 2, cv2.LINE_AA)


def fit_to_panel(img: np.ndarray, width: int, height: int) -> np.ndarray:
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    scale  = min(width / img.shape[1], height / img.shape[0])
    rsz    = cv2.resize(img, (round(img.shape[1] * scale), round(img.shape[0] * scale)))
    y = (height - rsz.shape[0]) // 2
    x = (width  - rsz.shape[1]) // 2
    canvas[y:y + rsz.shape[0], x:x + rsz.shape[1]] = rsz
    return canvas


# ── trajectory projection ────────────────────────────────────────────────────

class GlobalProjector:
    def __init__(self, payload: dict) -> None:
        sec = payload.get("global", payload)
        self.K = np.asarray(sec["camera_matrix"], dtype=np.float64)
        self.D = np.asarray(
            sec.get("distortion_coefficients", [0, 0, 0, 0, 0]), dtype=np.float64
        ).reshape(-1, 1)
        self.marker_offsets: dict[str, np.ndarray | None] = {}
        for side in ("left", "right"):
            v = sec.get(f"{side}_metrics", {}).get("marker_offset_from_link_end_m")
            self.marker_offsets[side] = np.asarray(v, dtype=np.float64) if v is not None else None
        self.T: dict[str, np.ndarray] = {
            "left":  np.asarray(sec["camera_from_left_base"],  dtype=np.float64),
            "right": np.asarray(sec["camera_from_right_base"], dtype=np.float64),
        }

    @classmethod
    def from_json(cls, path: Path) -> "GlobalProjector":
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def project_base(self, xyz: np.ndarray, side: str) -> np.ndarray:
        """Project (N,3) points given in the arm base frame to pixels."""
        xyz     = np.asarray(xyz, dtype=np.float64)
        hom     = np.c_[xyz, np.ones(len(xyz))]
        cam_xyz = (self.T[side] @ hom.T).T[:, :3]
        valid   = np.isfinite(cam_xyz).all(axis=1) & (cam_xyz[:, 2] > 1e-6)
        pix     = np.full((len(xyz), 2), np.nan)
        if valid.any():
            pts, _ = cv2.projectPoints(
                cam_xyz[valid], np.zeros(3), np.zeros(3), self.K, self.D
            )
            pix[valid] = pts.reshape(-1, 2)
        return pix

    def marker_xyz(self, eef_pose: np.ndarray, side: str) -> np.ndarray:
        start = 0 if side == "left" else 7
        xyz   = np.asarray(eef_pose[:, start:start + 3], dtype=np.float64)
        off   = self.marker_offsets[side]
        if off is not None:
            rpy = np.asarray(eef_pose[:, start + 3:start + 6], dtype=np.float64)
            xyz = xyz + Rotation.from_euler("xyz", rpy).apply(off)
        return xyz

    def project(self, eef_pose: np.ndarray, side: str) -> np.ndarray:
        return self.project_base(self.marker_xyz(eef_pose, side), side)

    def jaw_pixels(self, pose: np.ndarray, side: str, opening: float,
                   length: float = 0.07, max_half_deg: float = 40.0) -> np.ndarray:
        """Pixels of [pivot, jaw_a_tip, jaw_b_tip], jaws lie along the tool +z axis
        and spread along JAW_AXIS of the TCP frame."""
        start = 0 if side == "left" else 7
        rot   = Rotation.from_euler("xyz", pose[start + 3:start + 6])
        pivot = self.marker_xyz(pose[None], side)[0]
        half  = np.deg2rad(4 + (max_half_deg - 4) * np.clip(opening / GRIPPER_MAX, 0, 1))
        pts   = [pivot]
        for sign in (-1, 1):
            local = np.zeros(3)
            local[2]        = length * np.cos(half)
            local[JAW_AXIS] = sign * length * np.sin(half)
            pts.append(pivot + rot.apply(local))
        return self.project_base(np.array(pts), side)


def draw_overlay(img: np.ndarray, proj: GlobalProjector,
                 eef: np.ndarray, fi: int, past: int = 20, future: int = 50) -> None:
    begin, end = max(0, fi - past), min(len(eef), fi + future + 1)
    cur = fi - begin
    for side, color in (("left", LEFT_COLOR), ("right", RIGHT_COLOR)):
        pix = proj.project(eef[begin:end], side)
        draw_polyline(img, pix[:cur + 1], color,    dashed=False)
        draw_polyline(img, pix[cur:],     GT_COLOR, dashed=True)
        if 0 <= cur < len(pix) and np.isfinite(pix[cur]).all():
            opening = eef[fi, 6 if side == "left" else 13]
            draw_gripper(img, proj.jaw_pixels(eef[fi], side, opening), opening, color)


GRIPPER_MAX = 1000.0   # eef_pose gripper channel: ~67 (closed) .. 1000 (fully open)
JAW_AXIS    = 1        # TCP-frame axis (0=x, 1=y) along which the two jaws spread


def draw_gripper(img: np.ndarray, jaw_px: np.ndarray, opening: float,
                 color: tuple[int, int, int]) -> None:
    """Scissor-style jaw icon pivoting at jaw_px[0], aligned with the real gripper."""
    if not np.isfinite(jaw_px).all():
        return
    pivot = np.rint(jaw_px[0]).astype(int)
    for tip in np.rint(jaw_px[1:]).astype(int):
        cv2.line(img, tuple(pivot), tuple(tip), (0, 0, 0), 5, cv2.LINE_AA)
        cv2.line(img, tuple(pivot), tuple(tip), color, 3, cv2.LINE_AA)
    cv2.circle(img, tuple(pivot), 4, (255, 255, 255), -1, cv2.LINE_AA)
    text = f"{np.clip(opening / GRIPPER_MAX, 0, 1) * 100:.0f}%"
    org  = (int(pivot[0]) + 10, int(pivot[1]) + 18)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def traj_panel(eef: np.ndarray, fi: int,
               past: int = 20, future: int = 50,
               width: int = 320, height: int = 240) -> np.ndarray:
    panel = np.full((height, width, 3), 24, dtype=np.uint8)
    begin, end = max(0, fi - past), min(len(eef), fi + future + 1)
    series = [
        (eef[begin:end, 0:2], LEFT_COLOR),
        (eef[begin:end, 7:9], RIGHT_COLOR),
    ]
    all_pts = np.concatenate([v for v, _ in series])
    finite  = np.isfinite(all_pts).all(axis=1)
    if finite.any():
        lo, hi  = all_pts[finite].min(0), all_pts[finite].max(0)
        span    = np.maximum(hi - lo, 1e-3)
        pad     = 0.12 * span
        lo, hi  = lo - pad, hi + pad
        span    = hi - lo
        cur     = fi - begin
        for vals, color in series:
            px = np.c_[
                16 + (vals[:, 0] - lo[0]) / span[0] * (width  - 32),
                height - 24 - (vals[:, 1] - lo[1]) / span[1] * (height - 48),
            ]
            draw_polyline(panel, px[:cur + 1], color,    dashed=False)
            draw_polyline(panel, px[cur:],     GT_COLOR, dashed=True)
            if 0 <= cur < len(px) and np.isfinite(px[cur]).all():
                cv2.circle(panel, tuple(np.rint(px[cur]).astype(int)), 4, color, -1, cv2.LINE_AA)
    draw_label(panel, "trajectory: arm-base XY", (8, 20))
    return panel


# ── frame composition ────────────────────────────────────────────────────────

def make_frame(
    global_img:  np.ndarray,
    left_img:    np.ndarray,
    right_img:   np.ndarray,
    eef:         np.ndarray,
    fi:          int,
    n_frames:    int,
    proj:        GlobalProjector | None,
    label:       str,
    speed:       float,
    paused:      bool,
) -> np.ndarray:
    g = global_img.copy()
    if proj is not None:
        draw_overlay(g, proj, eef, fi)
    else:
        draw_label(g, "no calibration: overlay disabled", (12, 25), (0, 200, 255))

    global_panel = fit_to_panel(g,         960, 720)
    left_panel   = fit_to_panel(left_img,  320, 240)
    right_panel  = fit_to_panel(right_img, 320, 240)
    tp           = traj_panel(eef, fi)

    speed_str = f"{speed:.2g}x"
    draw_label(global_panel, f"{label}  frame {fi + 1}/{n_frames}  {speed_str}", (12, 25))
    draw_label(global_panel,
               "Q=problem  SPC=pause  N/Enter=next  P=prev  R=restart  +/-=speed  ESC=quit",
               (12, 705), (180, 180, 180))

    # progress bar
    H, W = global_panel.shape[:2]
    bx, by, bh = 12, H - 10, 5
    bw = W - 24
    cv2.rectangle(global_panel, (bx, by), (bx + bw, by + bh), (60, 60, 60), -1)
    prog = int(bw * fi / max(n_frames - 1, 1))
    cv2.rectangle(global_panel, (bx, by), (bx + prog, by + bh), (0, 200, 80), -1)

    if paused:
        draw_label(global_panel, "PAUSED", (W // 2 - 60, H // 2), (0, 200, 255))

    draw_label(left_panel,  "left wrist",  (8, 225))
    draw_label(right_panel, "right wrist", (8, 225))

    return np.hstack([global_panel, np.vstack([left_panel, right_panel, tp])])


# ── episode I/O ──────────────────────────────────────────────────────────────

def find_episodes(data_dir: Path) -> list[Path]:
    skip = {"scripts", "problem"}

    def ep_num(p: Path) -> int:
        try:    return int(p.name.replace("episode", ""))
        except: return 0

    # flat: data_dir/episodeN/data.hdf5
    direct = sorted(
        [p for p in data_dir.iterdir()
         if p.is_dir() and p.name not in skip and (p / "data.hdf5").exists()],
        key=ep_num,
    )
    if direct:
        return direct

    # nested: data_dir/date_dir/episodeN/data.hdf5
    episodes: list[Path] = []
    for date_dir in sorted(data_dir.iterdir()):
        if not date_dir.is_dir() or date_dir.name in skip:
            continue
        for ep_dir in sorted(date_dir.iterdir(), key=ep_num):
            if (ep_dir / "data.hdf5").exists():
                episodes.append(ep_dir)
    return episodes


def load_episode(
    hdf5_path: Path, tmp_dir: str
) -> tuple[dict[str, cv2.VideoCapture], np.ndarray]:
    caps: dict[str, cv2.VideoCapture] = {}
    with h5py.File(hdf5_path, "r") as f:
        eef = np.asarray(f["eef_pose"][:], dtype=np.float64)
        for name, key in CAMERA_KEYS.items():
            raw  = base64.b64decode(scalar_text(f[key][()]))
            path = Path(tmp_dir) / f"{name}.mp4"
            path.write_bytes(raw)
            cap  = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                raise RuntimeError(f"cannot open {name} video")
            caps[name] = cap
    return caps, eef[:, :14]


def move_to_problem(ep_path: Path, data_dir: Path) -> None:
    rel  = ep_path.relative_to(data_dir)
    dest = data_dir / "problem" / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(ep_path), str(dest))
    print(f"  -> moved to problem/{rel}")


# ── interactive playback ─────────────────────────────────────────────────────

def play_episode(
    ep_path:  Path,
    data_dir: Path,
    idx:      int,
    total:    int,
    proj:     GlobalProjector | None,
) -> str:
    hdf5  = ep_path / "data.hdf5"
    label = (
        f"{ep_path.parent.name}/{ep_path.name}"
        if ep_path.parent != data_dir else ep_path.name
    )
    print(f"[{idx + 1}/{total}] {label}  (loading...)", end="\r", flush=True)

    with tempfile.TemporaryDirectory(prefix="sjn_review_") as tmp_dir:
        try:
            caps, eef = load_episode(hdf5, tmp_dir)
        except Exception as exc:
            print(f"\n  Error: {exc} — skipping")
            return "next"

        fps      = caps["global"].get(cv2.CAP_PROP_FPS) or 30.0
        n_frames = int(min(
            len(eef),
            *(int(caps[k].get(cv2.CAP_PROP_FRAME_COUNT)) for k in CAMERA_KEYS),
        ))
        print(f"[{idx + 1}/{total}] {label}  ({n_frames} frames @ {fps:.0f} fps)")

        speed_idx = 2   # 1x
        paused    = False
        result    = "next"
        fi        = 0   # next frame index to read
        last      = None

        def restart() -> None:
            nonlocal fi, paused
            for cap in caps.values():
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            fi     = 0
            paused = False

        while True:
            speed    = SPEEDS[speed_idx]
            skip     = max(0, int(speed) - 1)
            delay_ms = max(1, int(1000 / fps / speed))

            if not paused and fi < n_frames:
                frames: dict[str, np.ndarray] = {}
                ok = True
                for name, cap in caps.items():
                    ret, img = cap.read()
                    if not ret:
                        ok = False
                        break
                    frames[name] = img
                if not ok:
                    break   # end of video → auto-advance to next

                display_fi = fi
                fi        += 1

                for _ in range(skip):
                    if fi >= n_frames:
                        break
                    if all(cap.grab() for cap in caps.values()):
                        fi += 1
                    else:
                        break

                last = make_frame(
                    frames["global"], frames["left_wrist"], frames["right_wrist"],
                    eef, display_fi, n_frames, proj, label, speed, paused=False,
                )
                cv2.imshow("Episode Review", last)

            elif paused and last is not None:
                paused_frame = make_frame(
                    *[np.zeros((1, 1, 3), dtype=np.uint8)] * 3,  # placeholder — reuse last
                    eef, max(0, fi - 1), n_frames, proj, label, speed, paused=True,
                )
                # overlay PAUSED on the last real frame instead of blank images
                tmp = last.copy()
                H, W = tmp.shape[:2]
                draw_label(tmp, "PAUSED", (W // 2 - 60, H // 2), (0, 200, 255))
                cv2.imshow("Episode Review", tmp)

            key = cv2.waitKey(30 if paused else delay_ms) & 0xFF

            if   key in (ord("q"), ord("Q")):  result = "problem"; break
            elif key == ord(" "):               paused = not paused
            elif key in (ord("n"), ord("N"), 13): result = "next"; break
            elif key in (ord("p"), ord("P")):  result = "prev"; break
            elif key in (ord("r"), ord("R")):  restart()
            elif key in (ord("+"), ord("=")):  speed_idx = min(speed_idx + 1, len(SPEEDS) - 1)
            elif key == ord("-"):              speed_idx = max(speed_idx - 1, 0)
            elif key == 27:                    result = "quit"; break

        for cap in caps.values():
            cap.release()

    return result


# ── main ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data_dir", nargs="?", default="sjn/data",
                   help="directory containing episodeN/ subdirectories (default: sjn/data)")
    p.add_argument("--calibration", type=Path, default=None,
                   help="calibration JSON for trajectory overlay on global camera")
    return p.parse_args()


def main() -> int:
    args     = parse_args()
    data_dir = Path(args.data_dir).expanduser().resolve()

    if not data_dir.is_dir():
        print(f"Error: {data_dir} not found")
        return 1

    proj = GlobalProjector.from_json(args.calibration) if args.calibration else None

    print(f"Scanning: {data_dir}")
    episodes = find_episodes(data_dir)
    if not episodes:
        print("No episodes found.")
        return 0

    print(f"Found {len(episodes)} episodes")
    print("Q=problem | SPC=pause | N/Enter=next | P=prev | R=restart | +/-=speed | ESC=quit\n")

    cv2.namedWindow("Episode Review", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Episode Review", 1280, 720)

    i     = 0
    moved = 0
    while i < len(episodes):
        ep = episodes[i]
        if not ep.exists():
            i += 1
            continue

        action = play_episode(ep, data_dir, i, len(episodes), proj)

        if action == "problem":
            move_to_problem(ep, data_dir)
            moved += 1
            i += 1
        elif action == "next":
            i += 1
        elif action == "prev":
            j = i - 1
            while j >= 0 and not episodes[j].exists():
                j -= 1
            if j >= 0:
                i = j
        elif action == "quit":
            break

    cv2.destroyAllWindows()
    print(f"\nDone. Reviewed {i}/{len(episodes)} episodes, moved {moved} to problem/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
