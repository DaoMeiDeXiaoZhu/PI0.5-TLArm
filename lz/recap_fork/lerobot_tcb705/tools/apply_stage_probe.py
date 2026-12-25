#!/usr/bin/env python
"""Apply a trained phase probe (tools/train_stage_probe.py --save) to online-episode frame sets and compare with the
gripper-state rule. Input npz per episode: steps, img_global/img_left/img_right (uint8 [n,320,448,3]), state, outcome.
    python tools/apply_stage_probe.py --probe probe.pt --frames online/ --model ~/vlm_marker/model
"""
import argparse, glob, os, sys
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_stage_features import pool                       # noqa: E402
from train_stage_probe import monotone_decode, NAMES            # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from subtask_segmentation import segment_episode                # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True); ap.add_argument("--frames", required=True); ap.add_argument("--model", required=True)
    a = ap.parse_args()
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained(a.model, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda", local_files_only=True).eval()
    P = torch.load(a.probe, map_location="cuda", weights_only=False)
    cams = P["cams"]; d = P["mu"].shape[0]; hidden = d // (len(cams) * 5)  # derived, not hardcoded (feature dim is
    # the frozen VLM's actual hidden size, e.g. 1024 for Qwen3-VL-8B -- NOT the 4096 this used to assume)
    net = (nn.Linear(d, 4) if P["kind"] == "linear" else
           nn.Sequential(nn.Dropout(0.3), nn.Linear(d, 512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, 4))).cuda().eval()
    net.load_state_dict(P["state"])
    key = ["img_global", "img_left", "img_right"]
    print(f"probe: cams={cams} kind={P['kind']}\n")
    for f in sorted(glob.glob(f"{a.frames}/episode_*.npz")):
        z = np.load(f, allow_pickle=False); steps = z["steps"]; n = len(steps)
        feats = np.zeros((n, 3, 5, hidden), np.float16)
        for c in range(3):
            imgs = [Image.fromarray(x) for x in z[key[c]]]
            for i in range(0, n, 32):
                ip = proc.image_processor(images=imgs[i:i + 32], return_tensors="pt")
                with torch.no_grad():
                    res = model.model.get_image_features(ip["pixel_values"].to("cuda", torch.bfloat16), ip["image_grid_thw"].cuda())
                # res[0] is flat [n_images*rows_per, hidden] -- split per image before pooling, see
                # tools/extract_stage_features.py for why (must match its feature extraction exactly).
                rows_per = ip["image_grid_thw"].prod(1)[0].item()
                gh, gw = int(ip["image_grid_thw"][0, 1].item()), int(ip["image_grid_thw"][0, 2].item())
                feats[i:i + 32, c] = torch.stack(
                    [pool(t.float(), gh, gw) for t in res[0].split(rows_per, dim=0)]
                ).half().cpu().numpy()
        X = torch.from_numpy(feats[:, cams].astype(np.float32)).reshape(n, -1).cuda()
        X = (X - P["mu"].cuda()) / P["sd"].cuda()
        with torch.no_grad():
            lp = torch.log_softmax(net(X), -1).cpu().numpy()
        path = monotone_decode(lp)
        b1 = steps[np.where(path >= 2)[0][0]] if (path >= 2).any() else None
        b2 = steps[np.where(path >= 3)[0][0]] if (path >= 3).any() else None
        st = z["state"].astype(float); rule = segment_episode(st[:, 7], st[:, 15])
        fmt = lambda v: "  never" if v is None else f"{v/30:6.1f}s"
        print(f"{os.path.basename(f)[8:14]} {str(z['outcome']):8s} steps={int(steps[-1])+1:5d}  probe: sub1 {fmt(b1)} sub2 {fmt(b2)}"
              f"   | gripper rule: sub1 {fmt(rule['t_release'] if rule else None)} sub2 {fmt(rule['t_fold_end'] if rule else None)}")
        print("        phases:", "".join(map(str, path)))


if __name__ == "__main__":
    main()
