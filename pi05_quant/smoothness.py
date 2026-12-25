"""Smoothness of executed EEF targets per recorded episode. Usage: python smoothness.py label=dir [label=dir ...]
Reference (stock-RTC round2, ~/rl_record_round2_006000) is always appended. Metric: accel / speed (speed-normalised)."""
import sys, glob, json, numpy as np
POS = [0, 1, 2, 8, 9, 10]
def stats(f):
    d = np.load(f, allow_pickle=True); a = d["action"].astype(np.float64); meta = json.loads(str(d["meta"]))
    p = a[:, POS] * 1000; d1 = np.diff(p, axis=0); d2 = np.diff(p, 2, axis=0); d3 = np.diff(p, 3, axis=0)
    n = lambda x: np.linalg.norm(x.reshape(len(x), 2, 3), axis=-1)
    sp = n(d1).mean(); ac = np.sqrt((n(d2) ** 2).mean())
    return dict(steps=len(a), interv=int(d["is_intervention"].sum()), outcome=meta.get("outcome"), speed=sp, acc=ac,
                p99=np.percentile(n(d2), 99), jerk=np.sqrt((n(d3) ** 2).mean()), ratio=ac / sp)
def load(dirn, usable=False):
    out = []
    for f in sorted(glob.glob(f"{dirn}/*.npz")):
        try: s = stats(f)
        except Exception: continue
        if usable and (s["steps"] < 600 or s["interv"]): continue
        out.append((f.split("/")[-1], s))
    return out
base = [s for _, s in load("/home/ubuntu/rl_record_round2_006000", usable=True)]
b = lambda k: np.array([s[k] for s in base])
print(f"reference stock RTC: {len(base)} eps | acc/speed median {np.median(b('ratio')):.2f} [p10 {np.percentile(b('ratio'),10):.2f} .. p90 {np.percentile(b('ratio'),90):.2f}] | acc_rms {np.median(b('acc')):.2f} | p99 {np.median(b('p99')):.2f}\n")
print(f"{'run':34s} {'episode':20s} {'steps':>5s} {'interv':>6s} {'outcome':>8s} {'speed':>6s} {'acc':>5s} {'p99':>6s} {'jerk':>5s} {'acc/spd':>7s}  vs-ref")
for arg in sys.argv[1:]:
    label, dirn = arg.split("=", 1); rows = load(dirn)
    for name, s in rows:
        pct = 100 * (b("ratio") < s["ratio"]).mean()
        print(f"{label:34s} {name:20s} {s['steps']:5d} {s['interv']:6d} {str(s['outcome']):>8s} {s['speed']:6.2f} {s['acc']:5.2f} {s['p99']:6.2f} {s['jerk']:5.2f} {s['ratio']:7.2f}  p{pct:.0f}")
    if rows: print(f"{label:34s} {'MEAN':20s} {'':>5s} {'':>6s} {'':>8s} {np.mean([s['speed'] for _,s in rows]):6.2f} {np.mean([s['acc'] for _,s in rows]):5.2f} {np.mean([s['p99'] for _,s in rows]):6.2f} {np.mean([s['jerk'] for _,s in rows]):5.2f} {np.mean([s['ratio'] for _,s in rows]):7.2f}\n")
