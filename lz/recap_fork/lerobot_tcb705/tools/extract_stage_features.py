#!/usr/bin/env python
"""Extract frozen Qwen3-VL vision features for phase classification of the VR-teleop demos.

For every episode, every `--stride` steps, for each of the 3 cameras (global, left wrist, right wrist): crop +
letterbox-resize to 224x224 using the EXACT same geometry as the real online rig (rl_transition_recorder.letterbox /
direct_bridge.resize_rgb_for_policy, config/default.json crop=[0,140,640,340] for global, no crop for the wrists) so
the frozen VLM sees the same pixels here as it will at rollout-classification time -- run Qwen3-VL's vision tower +
merger, keep the 140 visual tokens (10x14 grid, 4096-d) pooled as [global mean, 2x2 grid means] -> 5 x 4096 per image.
Output: <out>/feats.npy [N,3,5,4096] float16 + <out>/index.npz (episode number, step) per row.

    python tools/extract_stage_features.py --root <dir with episode*/data.hdf5> --out ~/stage_feats
"""
import argparse, base64, glob, io, sys, time
from pathlib import Path

import av
import cv2
import h5py
import numpy as np
import torch
from PIL import Image

CAMS = ("global_camera", "left_wrist_camera", "right_wrist_camera")
MODEL = "/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"  # override with --model
IMAGE_SIZE = 224
GLOBAL_CROP = (0, 140, 640, 340)  # x, y, width, height -- tcb705_dual_sdk_infer/config/default.json, global camera only
CROPS = (GLOBAL_CROP, None, None)  # matches CAMS order: global, left_wrist, right_wrist


def letterbox(image: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """uint8 HxWx3 (RGB) -> size x size x3, aspect preserved, black padding, centred.
    Copied from tcb705_dual_sdk_infer/src/tcb705_dual_sdk_infer/rl_transition_recorder.py so this matches exactly
    what the online rig feeds the policy/classifier at rollout time (not an arbitrary resize)."""
    h, w = image.shape[:2]
    ratio = max(w / size, h / size)
    rh, rw = int(h / ratio), int(w / ratio)
    resized = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_LINEAR)
    out = np.zeros((size, size, 3), dtype=np.uint8)
    top, left = (size - rh) // 2, (size - rw) // 2
    out[top:top + rh, left:left + rw] = resized
    return out


def sample_video(b64: bytes, steps: set[int], crop: tuple[int, int, int, int] | None) -> list[np.ndarray]:
    c = av.open(io.BytesIO(base64.b64decode(b64)))
    out = []
    try:
        for i, fr in enumerate(c.decode(video=0)):
            if i in steps:
                frame = fr.to_ndarray(format="rgb24")
                if crop is not None:
                    x, y, cw, ch = crop
                    frame = frame[y:y + ch, x:x + cw]
                out.append(letterbox(frame))
    finally:
        c.close()
    return out


class Episodes(torch.utils.data.Dataset):
    def __init__(self, files, stride, processor):
        self.files, self.stride, self.proc = files, stride, processor

    def __len__(self):
        return len(self.files)

    def __getitem__(self, k):
        f = self.files[k]
        ep = int(Path(f).parent.name[7:])
        with h5py.File(f) as h:
            n = h["joint"].shape[0]
            steps = list(range(0, n, self.stride))
            blobs = [h[f"cameraColor/{c}"][()] for c in CAMS]
        want = set(steps)
        per_cam = [sample_video(b, want, crop) for b, crop in zip(blobs, CROPS)]
        m = min(len(steps), *(len(p) for p in per_cam))
        steps = steps[:m]
        imgs = [Image.fromarray(per_cam[c][i]) for i in range(m) for c in range(3)]      # row-major: step, camera
        ip = self.proc.image_processor(images=imgs, return_tensors="pt")
        return ep, np.array(steps), ip["pixel_values"].half(), ip["image_grid_thw"]


def pool(tokens: torch.Tensor, h: int | None = None, w: int | None = None) -> torch.Tensor:
    """[h*w,4096] visual-token grid -> [5,4096]: global mean + 2x2 grid means.
    h/w come from the image processor's image_grid_thw (patch grid actually produced for this image's pixel size) --
    NOT hardcoded, because the crop+letterbox geometry (tools/extract_stage_features.py) now feeds 224x224 square
    images (matching the real rollout rig), which give a different token grid than the old 448x320 resize did.
    If h/w are omitted (e.g. old call sites), fall back to assuming a square grid."""
    n = tokens.shape[0]
    if h is None or w is None:
        h = w = int(round(n ** 0.5))
    g = tokens.view(h, w, -1)
    rh, rw = max(1, h // 2), max(1, w // 2)
    parts = [g.mean((0, 1))] + [g[r * rh:(r + 1) * rh, c * rw:(c + 1) * rw].mean((0, 1)) for r in (0, 1) for c in (0, 1)]
    return torch.stack(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=15); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained(a.model, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda",
                                                            local_files_only=True).eval()
    files = sorted(glob.glob(f"{a.root}/episode*/data.hdf5"), key=lambda p: int(Path(p).parent.name[7:]))
    dl = torch.utils.data.DataLoader(Episodes(files, a.stride, proc), batch_size=None, num_workers=a.workers,
                                     prefetch_factor=2)
    feats, eps, steps = [], [], []
    t0 = time.time()
    for k, (ep, st, pv, grid) in enumerate(dl):
        n_img = len(grid); rows_per = grid.prod(1)[0].item()
        out = []
        with torch.no_grad():
            for i in range(0, n_img, 48):                       # 48 images per GPU call
                g = grid[i:i + 48]; sl = slice(i * rows_per, (i + len(g)) * rows_per)
                res = model.model.get_image_features(pv[sl].cuda(), g.cuda())
                # res[0] (last_hidden_state), not res.pooler_output: the latter is already 2x2-merged (4x the
                # hidden dim, different token grid). res[0] is a FLAT [len(g)*rows_per, hidden] tensor -- all
                # images' patches concatenated, NOT pre-split per image -- so it must be chunked by rows_per before
                # pooling. `for t in tok` (iterating rows of the flat tensor = iterating individual PATCHES, not
                # images) was a real bug hit 2026-09-28: ran without crashing but silently pooled garbage (one
                # patch's own feature dims reshaped as a fake spatial grid).
                tok = res[0]
                gh, gw = int(g[0, 1].item()), int(g[0, 2].item())
                out += [pool(t.float(), gh, gw).half().cpu() for t in tok.split(rows_per, dim=0)]
        f = torch.stack(out).view(len(st), 3, 5, -1)
        feats.append(f.numpy()); eps += [ep] * len(st); steps += st.tolist()
        if (k + 1) % 10 == 0:
            print(f"{k+1}/{len(files)} episodes  {sum(len(x) for x in feats)} samples  {time.time()-t0:.0f}s", flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    np.save(f"{a.out}/feats.npy", np.concatenate(feats))
    np.savez(f"{a.out}/index.npz", ep=np.array(eps), step=np.array(steps))
    print("EXTRACT DONE", np.concatenate(feats).shape, f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
