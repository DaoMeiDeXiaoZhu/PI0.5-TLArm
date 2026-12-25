#!/usr/bin/env python
"""Segment VR-teleop HDF5 demos into subtasks from gripper state and print/write the result.
    python tools/segment_demos.py --root <dir with episode*/data.hdf5> [--out segments.json]
"""
import argparse, glob, json, sys
from pathlib import Path
import h5py, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lerobot.rl.subtask_segmentation import segment_episode

ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out"); a = ap.parse_args()
files = sorted(glob.glob(f"{a.root}/episode*/data.hdf5"), key=lambda p: int(Path(p).parent.name[7:]))
res, bad = {}, []
for f in files:
    name = Path(f).parent.name
    with h5py.File(f) as h:
        j = h["joint"][()]
    seg = segment_episode(j[:, 7] / 1000.0, j[:, 15] / 1000.0)
    if seg is None: bad.append(name); continue
    res[name] = seg
def col(k): return np.array([v[k] for v in res.values()], float)
n = col("n_steps"); tg, tr, tf = col("t_grasp"), col("t_release"), col("t_fold_end"); cyc = col("n_fold_cycles")
p = lambda x: f"{np.percentile(x,5):.1f} / {np.median(x):.1f} / {np.percentile(x,95):.1f}"
print(f"segmented {len(res)}/{len(files)}   no both-closed phase: {bad}")
print("seconds (p5 / median / p95), 30 Hz:")
print(f"  t_grasp     (both grippers closed):        {p(tg/30)}")
print(f"  t_release   (subtask 1 done):              {p(tr/30)}")
print(f"  t_fold_end  (subtask 2 done):              {p(tf/30)}")
print(f"  episode length:                            {p(n/30)}")
print(f"  grasp_align duration (t_release-t_grasp):  {p((tr-tg)/30)}")
print(f"  fold duration (t_fold_end-t_release):      {p((tf-tr)/30)}")
print(f"  retreat duration (end - t_fold_end):       {p((n-tf)/30)}")
print(f"  fraction of episode at subtask 1 / 2:      {np.median(tr/n):.2f} / {np.median(tf/n):.2f}")
u, c = np.unique(cyc, return_counts=True); print("  closed segments after release:", dict(zip(u.astype(int), c)))
ub, cb = np.unique([v["n_both_runs"] for v in res.values()], return_counts=True); print("  both-closed runs per episode:", dict(zip(ub.astype(int), cb)))
if a.out: Path(a.out).write_text(json.dumps(res)); print("wrote", a.out)
