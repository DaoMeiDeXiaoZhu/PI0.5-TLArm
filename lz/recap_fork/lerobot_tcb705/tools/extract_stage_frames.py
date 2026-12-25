#!/usr/bin/env python
"""Decode demo HDF5 episodes into small training frames for fine-tuning Qwen3-VL as a phase classifier.

Every --stride steps, for the 3 cameras (global, left wrist, right wrist), resize to 320x224 (70 visual tokens each).
Output: <out>/frames.npy  uint8 [N,3,224,320,3] (memmap), <out>/index.npz  ep[N], step[N], n_steps per episode.

    python tools/extract_stage_frames.py --root <dir with episode*/data.hdf5> --out ~/stage_frames
"""
import argparse, base64, glob, io, time
from pathlib import Path

import av, cv2, h5py, numpy as np, torch

CAMS = ("global_camera", "left_wrist_camera", "right_wrist_camera")
W, H = 320, 224


def sample_video(b64, steps):
    c = av.open(io.BytesIO(base64.b64decode(b64))); out = []
    try:
        for i, fr in enumerate(c.decode(video=0)):
            if i in steps: out.append(cv2.resize(fr.to_ndarray(format="rgb24"), (W, H), interpolation=cv2.INTER_AREA))
    finally:
        c.close()
    return out


class Eps(torch.utils.data.Dataset):
    def __init__(self, files, stride): self.files, self.stride = files, stride
    def __len__(self): return len(self.files)
    def __getitem__(self, k):
        f = self.files[k]; ep = int(Path(f).parent.name[7:])
        with h5py.File(f) as h:
            n = h["joint"].shape[0]; steps = list(range(0, n, self.stride))
            blobs = [h[f"cameraColor/{c}"][()] for c in CAMS]
        want = set(steps); per = [sample_video(b, want) for b in blobs]
        m = min(len(steps), *(len(p) for p in per)); steps = steps[:m]
        arr = np.stack([np.stack([per[c][i] for c in range(3)]) for i in range(m)])      # [m,3,H,W,3]
        return ep, np.array(steps), arr, n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=15); ap.add_argument("--workers", type=int, default=16); a = ap.parse_args()
    files = sorted(glob.glob(f"{a.root}/episode*/data.hdf5"), key=lambda p: int(Path(p).parent.name[7:]))
    lens = []
    for f in files:
        with h5py.File(f) as h: lens.append(h["joint"].shape[0])
    N = sum(len(range(0, n, a.stride)) for n in lens)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    mm = np.lib.format.open_memmap(f"{a.out}/frames.npy", mode="w+", dtype=np.uint8, shape=(N, 3, H, W, 3))
    dl = torch.utils.data.DataLoader(Eps(files, a.stride), batch_size=None, num_workers=a.workers, prefetch_factor=2)
    ep_l, st_l, n_l, pos, t0 = [], [], {}, 0, time.time()
    for k, (ep, st, arr, n) in enumerate(dl):
        m = len(st); mm[pos:pos + m] = arr.numpy() if hasattr(arr, "numpy") else arr; pos += m
        ep_l += [ep] * m; st_l += st.tolist(); n_l[int(ep)] = int(n)
        if (k + 1) % 20 == 0: print(f"{k+1}/{len(files)} eps  {pos} frames  {time.time()-t0:.0f}s", flush=True)
    mm.flush()
    np.savez(f"{a.out}/index.npz", ep=np.array(ep_l), step=np.array(st_l), rows=pos, ep_ids=np.array(list(n_l.keys())), ep_steps=np.array(list(n_l.values())))
    print("FRAMES DONE", pos, "of", N, f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
