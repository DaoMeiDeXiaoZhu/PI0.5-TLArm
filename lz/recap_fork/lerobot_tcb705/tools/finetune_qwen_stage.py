#!/usr/bin/env python
"""LoRA fine-tune Qwen3-VL-8B as a fold-phase classifier (0 approach, 1 grasp_align, 2 fold, 3 retreat) from the three
camera views. The answer is read from the model's next-token logits over the tokens "0".."3" after "PHASE: ".
Doubles as a GPU stability test: long sustained load, checkpoints, per-step throughput and a GPU/PCIe status line.

    python tools/finetune_qwen_stage.py --frames ~/stage_frames --segments <subtask_segments.json> --out ~/qwen_stage_run
"""
import argparse, json, math, subprocess, sys, time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_stage_probe import phase_of, monotone_decode, NAMES   # noqa: E402

MODEL = "/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
PROMPT = ("A robot folds a pair of shorts with two arms. Three views at the same moment: image 1 overhead camera, "
          "image 2 left wrist camera, image 3 right wrist camera.\nWhich phase is it in?\n"
          "0 = approach (arms moving toward the shorts, nothing grasped yet)\n"
          "1 = grasp_align (both grippers hold the shorts, lifting and aligning)\n"
          "2 = fold (folding the shorts, one arm at a time)\n"
          "3 = retreat (fold finished, arms returning)\nAnswer with one digit.")


def gpu_status() -> str:
    try:
        o = subprocess.check_output(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,clocks.sm,utilization.gpu,memory.used,pcie.link.gen.current,pcie.link.width.current",
                                     "--format=csv,noheader,nounits"], text=True, timeout=5).strip()
        t, p, c, u, m, g, w = [x.strip() for x in o.split(",")]
        return f"GPU {t}C {float(p):.0f}W sm{c}MHz util{u}% mem{int(m)/1024:.1f}G pcie=Gen{g}x{w}"
    except Exception as e:  # noqa: BLE001
        return f"GPU status unavailable ({e!r})"


class Data(torch.utils.data.Dataset):
    def __init__(self, frames_path, rows, labels, processor):
        self.path, self.rows, self.labels, self.proc, self.fr = frames_path, rows, labels, processor, None
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        if self.fr is None: self.fr = np.load(self.path, mmap_mode="r")
        r = self.rows[i]
        return [Image.fromarray(np.asarray(self.fr[r, c])) for c in range(3)], int(self.labels[i]), int(r)


def make_collate(processor):
    def collate(batch):
        texts, imgs = [], []
        for ims, _, _ in batch:
            msgs = [{"role": "user", "content": [{"type": "image", "image": im} for im in ims] + [{"type": "text", "text": PROMPT}]}]
            texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "PHASE: ")
            imgs += ims
        enc = processor(text=texts, images=imgs, padding=True, return_tensors="pt")
        return enc, torch.tensor([b[1] for b in batch]), torch.tensor([b[2] for b in batch])
    return collate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True); ap.add_argument("--segments", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n-train", type=int, default=150); ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--epochs", type=float, default=1.0); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (0 = full)")
    ap.add_argument("--max-minutes", type=float, default=0, help="wall-clock cap for the stability test (0 = none)")
    ap.add_argument("--save-every", type=int, default=300); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-eval", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    idx = np.load(f"{a.frames}/index.npz"); ep, step = idx["ep"], idx["step"]
    segs = json.load(open(a.segments))
    y = np.array([phase_of(segs[f"episode{e}"], s) for e, s in zip(ep, step)])
    order = sorted(set(ep.tolist())); train_eps = set(order[:a.n_train])
    tr = np.array([e in train_eps for e in ep]); tr_rows, va_rows = np.where(tr)[0], np.where(~tr)[0]
    print(f"train {len(tr_rows)} samples ({len(train_eps)} eps)  val {len(va_rows)} samples ({len(order)-len(train_eps)} eps)", flush=True)

    proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True); proc.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda", local_files_only=True)
    model.config.use_cache = False
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                     target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)")
    model = get_peft_model(model, cfg)
    for n, p in model.named_parameters():
        if p.requires_grad: p.data = p.data.float()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
    model.print_trainable_parameters()
    ids = torch.tensor([proc.tokenizer.encode(c, add_special_tokens=False)[0] for c in "0123"], device="cuda")
    fp = f"{a.frames}/frames.npy"; collate = make_collate(proc)

    def forward(enc):
        enc = {k: v.cuda() for k, v in enc.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**enc, logits_to_keep=1).logits[:, -1, :]
        return logits[:, ids].float()

    dl = torch.utils.data.DataLoader(Data(fp, tr_rows, y[tr_rows], proc), batch_size=a.bs, shuffle=True, num_workers=a.workers,
                                     collate_fn=collate, drop_last=True, persistent_workers=True, prefetch_factor=2)
    total = a.max_steps or int(len(dl) * a.epochs)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 30) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    print(f"steps: {total}  bs {a.bs}  | {gpu_status()}", flush=True)
    model.train(); t0 = time.time(); s = 0; run_l, run_a, run_n = 0., 0., 0; done = False
    while not done:
        for enc, lab, _ in dl:
            lg = forward(enc); loss = torch.nn.functional.cross_entropy(lg, lab.cuda())
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            s += 1; run_l += loss.item() * len(lab); run_a += (lg.argmax(1).cpu() == lab).sum().item(); run_n += len(lab)
            if s % 20 == 0:
                el = time.time() - t0
                print(f"step {s}/{total} loss {run_l/run_n:.4f} acc {run_a/run_n:.3f} | {s*a.bs/el:.1f} samples/s  elapsed {el/60:.1f}min  "
                      f"peakmem {torch.cuda.max_memory_allocated()/2**30:.1f}G | {gpu_status()}", flush=True)
                run_l, run_a, run_n = 0., 0., 0
            if s % a.save_every == 0: model.save_pretrained(out / "ckpt")
            if s >= total or (a.max_minutes and (time.time() - t0) / 60 >= a.max_minutes): done = True; break
    model.save_pretrained(out / "final"); print(f"TRAIN DONE steps={s} {(time.time()-t0)/60:.1f}min | {gpu_status()}", flush=True)
    if a.skip_eval: return
    model.eval(); vdl = torch.utils.data.DataLoader(Data(fp, va_rows, y[va_rows], proc), batch_size=16, shuffle=False, num_workers=a.workers, collate_fn=collate)
    P = []
    with torch.no_grad():
        for enc, lab, _ in vdl: P.append(torch.log_softmax(forward(enc), -1).cpu().numpy())
    lp = np.concatenate(P); yv = y[va_rows]; pred = lp.argmax(1)
    print(f"VAL frame acc {(pred == yv).mean():.3f}")
    cm = np.zeros((4, 4), int)
    for t, p in zip(yv, pred): cm[t, p] += 1
    print("confusion (rows true, cols pred)", NAMES); print(cm)
    e1, e2 = [], []
    for e in sorted(set(ep[va_rows])):
        m = ep[va_rows] == e; o = np.argsort(step[va_rows][m]); L = lp[m][o]; st = step[va_rows][m][o]; path = monotone_decode(L); sg = segs[f"episode{e}"]
        for k, key, lst in ((2, "t_release", e1), (3, "t_fold_end", e2)):
            hit = np.where(path >= k)[0]; lst.append(abs((st[hit[0]] if len(hit) else st[-1]) - sg[key]) / 30.0)
    print(f"boundary err (monotone decode): subtask1 median {np.median(e1):.2f}s within2s {np.mean(np.array(e1)<=2):.0%} | subtask2 median {np.median(e2):.2f}s within2s {np.mean(np.array(e2)<=2):.0%}")
    np.save(out / "val_logp.npy", lp)


if __name__ == "__main__":
    main()
