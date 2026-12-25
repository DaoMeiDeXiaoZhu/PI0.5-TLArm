#!/usr/bin/env python
"""Pre-flight check of a learner config (seconds, no model load): catches the mistakes that otherwise only show up minutes into a run.
    python tools/preflight_config.py --config configs/tcb705_learner_real.json [--ram-gb 94]
Checks: offline buffer capacity >= frames of the demo episodes actually used (the fork raises AFTER loading the model), online buffer >= warm-up,
estimated RAM of both buffers (0.9 MB per stored frame: 3 cameras x 224x224x3 bf16), referenced files exist, critic is the pretrained v2 one."""
import argparse, json, os, sys
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--ram-gb", type=float, default=94.0)
ap.add_argument("--meta-python", default=sys.executable, help="python with pandas+pyarrow (reads the dataset's episode table)")
a = ap.parse_args(); c = json.load(open(a.config)); p = c["policy"]; problems, notes = [], []
root = Path(c["dataset"]["root"]); n_ep = c["dataset"].get("max_episodes")
frames = None
try:
    import glob, pandas as pd
    e = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(root / "meta/episodes/chunk-*/*.parquet")))])
    lens = (e["dataset_to_index"] - e["dataset_from_index"]).tolist(); frames = sum(lens[: n_ep] if n_ep else lens)
except Exception as exc:
    notes.append(f"could not read the dataset episode table ({exc}); capacity check skipped")
if frames is not None:
    notes.append(f"demo episodes used: {n_ep or 'all'} = {frames} frames; offline capacity {p['offline_buffer_capacity']}")
    if p["offline_buffer_capacity"] < frames:
        problems.append(f"offline_buffer_capacity {p['offline_buffer_capacity']} < {frames} demo frames: the fork raises after loading the model. Lower dataset.max_episodes or raise the capacity")
if p["online_buffer_capacity"] < p["online_step_before_learning"]:
    problems.append("online_buffer_capacity < online_step_before_learning: learning would never start")
gb = (p["offline_buffer_capacity"] + p["online_buffer_capacity"]) * 0.9e-3
notes.append(f"replay buffers if full: {gb:.0f} GB of RAM (of {a.ram_gb:.0f} GB); model + checkpointing need ~25 GB more")
if gb + 25 > a.ram_gb: problems.append(f"buffers ({gb:.0f} GB) + ~25 GB for the model exceed {a.ram_gb:.0f} GB RAM")
for k in ("pi05_checkpoint", "critic_pretrained_path", "text_tokenizer_name"):
    v = p.get(k)
    if v and not v.startswith("/home/user") and not os.path.exists(v): problems.append(f"{k}: {v} not found")
if p.get("critic_target") == "mc" and "critic_final_v2" not in str(p.get("critic_pretrained_path")): problems.append("critic_pretrained_path is not the v2 critic (v1 was trained on mis-scaled image features and is invalid)")
if not p.get("production_prompt_format"): problems.append("production_prompt_format is false: the actor prompt would differ from the production model's")
for n in notes: print("  ", n)
print("PREFLIGHT FAILED:" if problems else "PREFLIGHT OK")
for q in problems: print("  -", q)
raise SystemExit(1 if problems else 0)
