#!/usr/bin/env python3
"""Convert RL rollout episodes (episode_NNNNNN.npz + 3 camera mp4) into HDF5 -- a SUPERSET of the teleop
pika_data `data.hdf5` layout, so rollouts and demos can share one pipeline.

Old-layout keys (same names/shapes/semantics where derivable):
  cameraColor/{global,left_wrist,right_wrist}_camera  scalar bytes: base64 of the mp4 file (as in teleop files)
  eef_pose (T,14)  per arm: x,y,z(m), roll,pitch,yaw(rad, scipy 'xyz' extrinsic), gripper_raw(0..1000 = opening*1000)
  instruction / language_instruction (task text), start_index=0, keyframes=0, cmd_vel=[0,0], hand/left, hand/right = 0
NOT written (rollouts never recorded them): joint (T,16), Lidar, PointCloudData, cameraDepth/*.
Rollout-specific keys:
  state (T,16) float32 and action (T,16) float32 -- exactly as in the npz (xyz, quat wxyz, gripper opening 0..1; the
  action is the EXECUTED, safety-limited, DAgger-merged one), is_intervention (T,) bool, t (T,) float64.
  attrs: outcome, policy_version, task, steps, image_size, video_fourcc, video_fps, source_npz, images_preprocessed
  ("letterbox224": frames are already 224x224 letterboxed -- do NOT apply the teleop crop box).
Output: <dst>/<archive_name>/episode_NNNNNN.hdf5 (written via .tmp then renamed; existing files are skipped).
"""
from __future__ import annotations

import argparse, base64, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

CAMS = {"global": "global_camera", "left_wrist": "left_wrist_camera", "right_wrist": "right_wrist_camera"}


def rpy_from_wxyz(q: np.ndarray) -> np.ndarray:
    return Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_euler("xyz")


def convert(npz: Path, out: Path) -> str:
    if out.exists():
        return "skip"
    z = np.load(npz, allow_pickle=True)
    state, action = z["state"].astype(np.float32), z["action"].astype(np.float32)
    meta = json.loads(str(z["meta"]))
    T = len(state)
    eef = np.concatenate([
        state[:, 0:3], rpy_from_wxyz(state[:, 3:7]), state[:, 7:8] * 1000.0,
        state[:, 8:11], rpy_from_wxyz(state[:, 11:15]), state[:, 15:16] * 1000.0,
    ], axis=1).astype(np.float32)
    tmp = out.with_name(out.name + ".tmp")
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(tmp, "w") as f:
        for cam, name in CAMS.items():
            mp4 = npz.with_name(npz.stem + f".{cam}.mp4")
            f.create_dataset(f"cameraColor/{name}", data=np.bytes_(base64.b64encode(mp4.read_bytes())))
        f.create_dataset("eef_pose", data=eef)
        task = meta.get("task", "")
        f.create_dataset("instruction", data=np.bytes_(task))
        f.create_dataset("language_instruction", data=np.bytes_(task))
        f.create_dataset("start_index", data=np.int64(0))
        f.create_dataset("keyframes", data=np.int64(0))
        f.create_dataset("cmd_vel", data=np.zeros(2, np.int64))
        f.create_dataset("hand/left", data=np.float64(0.0))
        f.create_dataset("hand/right", data=np.float64(0.0))
        f.create_dataset("state", data=state, compression="gzip", compression_opts=1)
        f.create_dataset("action", data=action, compression="gzip", compression_opts=1)
        f.create_dataset("is_intervention", data=z["is_intervention"].astype(bool))
        f.create_dataset("t", data=z["t"].astype(np.float64))
        f.attrs.update({
            "outcome": meta.get("outcome", "unlabeled"), "policy_version": meta.get("policy_version", ""),
            "task": task, "steps": int(meta.get("steps", T)), "image_size": int(meta.get("image_size", 224)),
            "video_fourcc": meta.get("video_fourcc", ""), "video_fps": float(meta.get("video_fps", 30.0)),
            "source_npz": str(npz), "images_preprocessed": "letterbox224",
        })
    os.replace(tmp, out)
    return "ok"


def _job(args):
    try:
        return args[0], convert(*args)
    except Exception as e:  # keep going; report at the end
        return args[0], f"FAIL {type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", required=True, help="rollout dirs (rl_record_*)")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="per-dir cap (testing)")
    a = ap.parse_args()
    jobs = []
    for s in map(Path, a.src):
        files = sorted(s.glob("episode_*.npz"))
        if a.limit:
            files = files[: a.limit]
        jobs += [(p, Path(a.dst) / s.name / (p.stem + ".hdf5")) for p in files]
    print(f"{len(jobs)} episodes", flush=True)
    counts, fails = {"ok": 0, "skip": 0}, []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (p, r) in enumerate(ex.map(_job, jobs), 1):
            if r.startswith("FAIL"):
                fails.append((str(p), r))
            else:
                counts[r] += 1
            if i % 25 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} {counts} fails={len(fails)}", flush=True)
    for p, r in fails:
        print("FAILED", p, r, flush=True)
    print("DONE", counts, "fails", len(fails), flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
