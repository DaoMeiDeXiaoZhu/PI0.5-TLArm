"""真机 rollout 里程碑预标注: 由 npz state 的夹爪通道 (dim7 / dim15, 0=闭 1=开) 估计 m1 右手 / m2 左手 / m3 对折 / m4 折叠.
规则 (与 zbl 数据预标注一致):
  - 开头夹爪值接近 0 的闭合段 = 空夹爪待机, 跳过; 开头已夹着布 = 片段, 该侧 m1/m2 置空
  - 双手各夹 >=3 次 = 先整理再叠: 第一次夹紧是整理, 从第二次起算; m4 取右手第三次夹紧的松开处
  - m4 与 m3 相差 <15 帧且 m3 不在末帧 = 只有 m1 m2 m3, m4 置空
用法: python3 prefill_milestones.py --eval            (和已有人工标注对比)
      python3 prefill_milestones.py --apply          (只给还没有任何里程碑的 episode 写预标注: auto_marks/auto_flags)"""
import argparse, glob, json, os, shutil, sys, time
import numpy as np
CLOSED, MIN_HOLD, MERGE_GAP, GRASP_MIN, RELEASE_MIN, START_TOL, IDLE_MAX = 250, 15, 10, 40, 30, 3, 10
HERE = os.path.dirname(os.path.abspath(__file__)); ANN = HERE + "/milestone_annotations.json"
DIRS = ["rl_record_round2_006000", "rl_record_absolute_fixed_020000", "rl_record_round3_004000"]

def segments(mask):
    idx = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    segs = [[a, b - 1] for a, b in zip(idx[::2], idx[1::2])]; merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] <= MERGE_GAP: merged[-1][1] = s[1]
        else: merged.append(s)
    return [(a, b) for a, b in merged if b - a + 1 >= MIN_HOLD]

def detect(g):
    """g: (T,2) [左,右] 夹爪, 0=闭 1000=开"""
    g = np.asarray(g, np.float32); T = len(g); flags = []
    none = dict(m1=None, m2=None, m3=None, m4=None)
    if T < 60: return none, ["too_short"]
    pad = np.pad(g, ((2, 2), (0, 0)), mode="edge")
    gs = np.stack([np.median(np.lib.stride_tricks.sliding_window_view(pad[:, c], 5), axis=1) for c in (0, 1)], 1)
    L, R = segments(gs[:, 0] < CLOSED), segments(gs[:, 1] < CLOSED)
    def lead(segs, c, side):
        if segs and segs[0][0] <= START_TOL:
            a, b = segs[0]
            if float(np.median(g[a:b + 1, c])) < IDLE_MAX: return segs[1:], False
            flags.append("start_hold_" + side); return segs, True
        return segs, False
    L, sL = lead(L, 0, "L"); R, sR = lead(R, 1, "R")
    if len(R) >= 3 and len(L) >= 3:                      # 先整理再叠
        lo, hi = max(R[1][0], L[1][0]), min(R[1][1], L[1][1])
        return dict(m1=int(R[1][0]), m2=int(L[1][0]), m3=int(hi) if hi - lo + 1 >= MIN_HOLD else None, m4=int(R[2][1])), ["tidy_first"]
    def first(segs, started):
        if not segs or started: return None
        good = [s for s in segs if s[1] - s[0] + 1 >= GRASP_MIN]
        if good: return good[0][0]
        flags.append("short_grasp"); return max(segs, key=lambda s: s[1] - s[0])[0]
    m = dict(m1=first(R, sR), m2=first(L, sL), m3=None, m4=None)
    if not R and not L and gs.min() >= 900: flags.append("no_grip_signal")
    else:
        if not R: flags.append("no_right_grasp")
        if not L: flags.append("no_left_grasp")
    both = [(max(a, c), min(b, d)) for a, b in L for c, d in R if min(b, d) - max(a, c) + 1 >= MIN_HOLD]
    if both:
        m["m3"] = max(both, key=lambda s: s[1] - s[0])[1]
        if len(both) > 1: flags.append("multi_both_hold")
    elif L and R: flags.append("no_both_hold")
    ends = [b for a, b in L + R if b - a + 1 >= RELEASE_MIN]
    if ends:
        m["m4"] = max(ends)
        if m["m4"] >= T - 5: flags.append("ends_closed")
        if m["m3"] is not None and m["m4"] - m["m3"] < 15:
            flags.append("m4_eq_m3")
            if m["m3"] < T - 5: m["m4"] = None
    return {k: (int(v) if v is not None else None) for k, v in m.items()}, flags

def load_grip(path, swap=False):
    s = np.load(path, allow_pickle=True)["state"]; g = s[:, [7, 15]] * 1000.0
    return g[:, ::-1] if swap else g

def episodes():
    for d in DIRS:
        for f in sorted(glob.glob(f"{HERE}/{d}/episode_*.npz")): yield f"{d}/{os.path.basename(f)}", f

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--eval", action="store_true"); ap.add_argument("--apply", action="store_true"); ap.add_argument("--hints", action="store_true", help="预标 auto_k_fail / auto_mistake_intervals (不覆盖人工值)"); ap.add_argument("--swap", action="store_true"); ap.add_argument("--overwrite", action="store_true", help="也覆盖已有里程碑(旧值存入 old_marks)")
    a = ap.parse_args(); ann = json.load(open(ANN)); M = ("m1", "m2", "m3", "m4")
    if a.eval:
        lab = [(k, f) for k, f in episodes() if any((ann.get(k) or {}).get(m) is not None for m in M)]
        print("人工已标里程碑的 rollout:", len(lab))
        for swap in (False, True):
            ok = {m: [0, 0] for m in M}; nullok = 0
            for k, f in lab:
                p, _ = detect(load_grip(f, swap)); h = ann[k]
                nullok += all((h.get(m) is None) == (p[m] is None) for m in M)
                for m in M:
                    if h.get(m) is not None and p[m] is not None: ok[m][1] += 1; ok[m][0] += abs(h[m] - p[m]) <= 30
            print(f"swap={swap}  空值模式完全一致 {nullok}/{len(lab)}  | 差<=30帧(1秒):", {m: f"{v[0]}/{v[1]}" for m, v in ok.items()})
    if a.apply:
        shutil.copy(ANN, ANN + ".bak_preprefill_" + time.strftime("%Y%m%d_%H%M%S")); n = 0
        for k, f in episodes():
            e = ann.get(k) or {}
            if any(e.get(m) is not None for m in M) and not a.overwrite: continue
            p, fl = detect(load_grip(f, a.swap)); e = dict(e) if e else {"outcome_confirmed": None}
            if any(e.get(m) is not None for m in M) and "old_marks" not in e: e["old_marks"] = {m: e.get(m) for m in M}   # 旧含义(抓取/提起/拉开/松开)的人工标注, 留档
            e.update(p); e["auto_marks"] = dict(p); e["auto_flags"] = fl; ann[k] = e; n += 1
        json.dump(ann, open(ANN + ".tmp", "w"), indent=1); os.replace(ANN + ".tmp", ANN); print("已预标注", n, "条")

LEAD = 45      # 失误区间 = 接管起点前 1.5 秒 (30fps), 与 ValueFormer 的 V_bin 标签偏移一致
MIN_RUN = 5    # 短于此的接管(抖动)忽略

def hints():
    ann = json.load(open(ANN)); M = ("m1", "m2", "m3", "m4"); nI = nK = 0
    shutil.copy(ANN, ANN + ".bak_prehints2_" + time.strftime("%Y%m%d_%H%M%S"))
    for k, f in episodes():
        z = np.load(f, allow_pickle=True); iv = z["is_intervention"].astype(bool); e = ann.setdefault(k, {"outcome_confirmed": None})
        idx = np.flatnonzero(np.diff(np.r_[0, iv.astype(np.int8), 0])); runs = [(int(a), int(b) - 1) for a, b in zip(idx[::2], idx[1::2])]
        drop = e.get("dagger_drop", []); ivs = []
        for a, b in runs:
            if b - a + 1 < MIN_RUN or any(da <= a and b <= db for da, db in drop): continue
            lo = max(0, a - LEAD)
            if ivs and lo <= ivs[-1][1]: ivs[-1][1] = a          # 与上一个区间重叠则合并
            else: ivs.append([int(lo), int(a)])
        if ivs: e["auto_mistake_intervals"] = ivs; nI += 1
        else: e.pop("auto_mistake_intervals", None)
        oc = e.get("outcome_confirmed") or json.loads(str(z["meta"]))["outcome"]
        reached = [e[m] for m in M if e.get(m) is not None]
        if oc == "failure" and reached: e["auto_k_fail"] = int(max(reached)); nK += 1     # 低置信: 最后到达的里程碑之后出的错
        else: e.pop("auto_k_fail", None)
    json.dump(ann, open(ANN + ".tmp", "w"), indent=1); os.replace(ANN + ".tmp", ANN)
    print(f"预标注失误区间 {nI} 条 (有接管), 预标注 k_fail {nK} 条 (失败且有里程碑)")

if __name__ == "__main__" and "--hints" in sys.argv: hints()
