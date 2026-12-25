#!/usr/bin/env python
"""Train + validate a phase classifier on frozen Qwen3-VL features (tools/extract_stage_features.py).

Labels come from gripper-state segmentation (rl/subtask_segmentation.py): 0 approach, 1 grasp_align, 2 fold, 3 retreat.
Split by episode number: train < --n-train (150), validation >= --n-train (50 held-out episodes, never trained on).

    python tools/train_stage_probe.py --feats ~/stage_feats --segments <.../subtask_segments.json> --save ~/stage_feats/probe.pt

Reports frame accuracy / per-class recall / confusion, and BOUNDARY error (seconds between predicted and true
subtask-completion time), with and without monotone decoding (phases can only advance).
"""
import argparse, json
import numpy as np
import torch
import torch.nn as nn

NAMES = ["approach", "grasp_align", "fold", "retreat"]


def phase_of(seg, step):
    if step < seg["t_grasp"]: return 0
    if step < seg["t_release"]: return 1
    if step <= seg["t_fold_end"]: return 2
    return 3


def monotone_decode(logp):
    """Best non-decreasing phase sequence under per-step log-probs [T,K] (Viterbi with 'never go back')."""
    T, K = logp.shape
    score = np.full((T, K), -1e18); back = np.zeros((T, K), int)
    score[0] = logp[0]
    for t in range(1, T):
        for k in range(K):
            j = int(np.argmax(score[t - 1, :k + 1])); back[t, k] = j; score[t, k] = score[t - 1, j] + logp[t, k]
    path = [int(np.argmax(score[-1]))]
    for t in range(T - 1, 0, -1): path.append(back[t, path[-1]])
    return np.array(path[::-1])


def fit(Xtr, ytr, Xva, yva, kind, epochs, wd, dev):
    d = Xtr.shape[1]
    if kind == "linear":
        net = nn.Linear(d, 4)
    else:
        net = nn.Sequential(nn.Dropout(0.3), nn.Linear(d, 512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, 4))
    net = net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
    Xtr, ytr = Xtr.to(dev), ytr.to(dev)
    w = torch.bincount(ytr, minlength=4).float(); w = (w.sum() / (4 * w.clamp(min=1))).to(dev)
    lossf = nn.CrossEntropyLoss(weight=w)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Xtr), device=dev)
        for i in range(0, len(perm), 512):
            b = perm[i:i + 512]; opt.zero_grad(); lossf(net(Xtr[b]), ytr[b]).backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return net, torch.log_softmax(net(Xva.to(dev)), -1).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True); ap.add_argument("--segments", required=True)
    ap.add_argument("--n-train", type=int, default=150); ap.add_argument("--save")
    ap.add_argument("--only", choices=["global", "wrists", "all3"], help="train/save only this camera set")
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--wd", type=float, default=1e-2)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    F = np.load(f"{a.feats}/feats.npy", mmap_mode="r"); idx = np.load(f"{a.feats}/index.npz")
    ep, step = idx["ep"], idx["step"]
    segs = json.load(open(a.segments))
    y = np.array([phase_of(segs[f"episode{e}"], s) for e, s in zip(ep, step)])
    order = np.array(sorted(set(ep.tolist())))              # split by episode RANK (episode numbers need not be contiguous)
    train_eps = set(order[:a.n_train].tolist())
    tr = np.array([e in train_eps for e in ep]); va = ~tr
    print(f"train {tr.sum()} samples / {len(set(ep[tr]))} eps   val {va.sum()} samples / {len(set(ep[va]))} eps")
    print("label balance train:", np.bincount(y[tr], minlength=4) / tr.sum())

    def feats(cams):
        X = torch.from_numpy(np.ascontiguousarray(F[:, cams])).float().reshape(len(F), -1)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-4
        return (X - mu) / sd, mu, sd

    best = None
    for cams_name, cams in (("global", [0]), ("wrists", [1, 2]), ("all3", [0, 1, 2])):
        if a.only and cams_name != a.only: continue
        X, mu, sd = feats(cams)
        for kind in ("linear", "mlp"):
            torch.manual_seed(0)
            net, lp = fit(X[tr], torch.from_numpy(y[tr]), X[va], torch.from_numpy(y[va]), kind, a.epochs, a.wd, dev)
            acc = (lp.argmax(1) == y[va]).mean()
            # boundary error with monotone decoding, per validation episode
            errs = {1: [], 2: []}; okmono = []
            for e in sorted(set(ep[va])):
                m = (ep[va] == e); order = np.argsort(step[va][m]); L = lp[m][order]; st = step[va][m][order]
                path = monotone_decode(L); okmono.append((path == y[va][m][order]).mean())
                sg = segs[f"episode{e}"]
                for k, key in ((1, "t_release"), (2, "t_fold_end")):
                    hit = np.where(path >= k + 1)[0]
                    pred = st[hit[0]] if len(hit) else st[-1]
                    errs[k].append(abs(pred - sg[key]) / 30.0)
            r = dict(cams=cams_name, kind=kind, acc=acc, mono_acc=float(np.mean(okmono)),
                     e1=np.median(errs[1]), e1_w2=np.mean(np.array(errs[1]) <= 2), e2=np.median(errs[2]), e2_w2=np.mean(np.array(errs[2]) <= 2))
            print(f"  [{cams_name:6s} {kind:6s}] frame acc {acc:.3f} | monotone acc {r['mono_acc']:.3f} | "
                  f"subtask1 boundary median err {r['e1']:.2f}s (within 2s: {r['e1_w2']:.0%}) | "
                  f"subtask2 {r['e2']:.2f}s (within 2s: {r['e2_w2']:.0%})", flush=True)
            if best is None or r["mono_acc"] > best[0]["mono_acc"]:
                best = (r, net, mu, sd, cams, lp)
    r, net, mu, sd, cams, lp = best
    print(f"\nbest by val monotone accuracy: {r['cams']} {r['kind']}")
    pred = lp.argmax(1); yv = y[va]
    cm = np.zeros((4, 4), int)
    for t, p in zip(yv, pred): cm[t, p] += 1
    print("confusion (rows=true, cols=pred):", NAMES); print(cm)
    print("per-class recall:", {NAMES[k]: round(cm[k, k] / max(cm[k].sum(), 1), 3) for k in range(4)})
    if a.save:
        torch.save(dict(state=net.state_dict(), mu=mu, sd=sd, cams=cams, kind=r["kind"], names=NAMES), a.save)
        print("saved", a.save)


if __name__ == "__main__":
    main()
