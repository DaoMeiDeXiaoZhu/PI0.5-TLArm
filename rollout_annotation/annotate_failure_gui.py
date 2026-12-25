#!/usr/bin/env python3
"""[失败标注版] 在 annotate_milestones_gui.py 基础上增加 k_fail / mistake_intervals (复现 ValueFormer 的标签):
  t = 把当前帧标为 k_fail(失败发生的帧)   i = 标失误区间(第一次按=起点, 第二次按=终点; 同一帧按两次=取消)   o = 删除当前帧所在(或最近)的区间
  输出写进同一份 milestone_annotations.json: "k_fail": int|null, "mistake_intervals": [[起,止],...] (帧号, 含端点)
  python3 annotate_failure_gui.py --failures [--include-success] [--all]
  --failures: 只列确认失败(或录制结果为失败)的 episode, 已标 k_fail 的默认隐藏; --include-success: 成功的 episode 也列出(可标区间)

Video-player style milestone annotation tool for real rollout episodes (Tk GUI).

Shows the three cameras side by side, plays in REAL time (uses the recorded timestamps), and has a
draggable timeline with the DAgger-intervention stretches and your milestone marks drawn on it.
Output is the SAME file/format as annotate_milestones.py (milestone_annotations.json):
  "<archive>/<episode>.npz": {"m1","m2","m3","m4": video frame index or null, "outcome_confirmed": "success"|"failure"|null}
Every change is auto-saved (atomic write); a timestamped backup of the file is made at startup.

Video mode keys: f=confirm FAILURE, y=confirm success, g=+50 frames (f's old job); pressing next (s/Enter) auto-confirms SUCCESS when M1 is marked
and no outcome was confirmed yet (so only failures need a keypress).
Keys: r rescan disk for newly arrived episodes (video mode) | space play/pause | a/d or Left/Right +-1 | A/D or Shift+Left/Right +-10 | b/f +-50 | Home/End
      1..4 mark M1..M4 at current frame | y confirm recorded outcome | n flip outcome | u clear this episode
      x remove the DAgger label of the whole intervention run under the cursor | c cut the DAgger label from the run start up to the
      current frame (the run then starts here) | z restore all DAgger labels of this episode  (stored as "dagger_drop": [[a,b],...],
      inclusive video-frame indices; the npz is NOT modified - the dataset builder must subtract these ranges from is_intervention)
      Delete or k  exclude the WHOLE episode from training (soft delete: sets "excluded": true in the annotation file, files stay on
      disk; press again to undo) - the dataset builder must skip episodes with "excluded": true
      s/Enter next episode | p previous | [ ] slower/faster | q/Esc quit
Usage: python3 annotate_milestones_gui.py [--date 2026-10-19] [--all] [--include-short]

Video mode (--video-root DIR): annotate episodes that only exist as ONE composite preview mp4 (e.g. zbl_file_all_check/**/
preview_with_traj.mp4: global + wrists + trajectory panel in a single 16:9 video, no npz). There are no recorded timestamps or
DAgger flags, so t = frame/fps and no intervention stretches are drawn. Annotations go to a SEPARATE file by default
(milestone_annotations_allcheck.json), keyed "<DIR name>/<relative mp4 path>":
  python3 annotate_milestones_gui.py --video-root ~/zbl_file_all_check [--video-name preview_with_traj.mp4] [--date ...] [--all]
"""
from __future__ import annotations

import argparse, bisect, glob, io, json, os, shutil, threading, time
import tkinter as tk
from tkinter import ttk
from pathlib import Path

try:
    import av
except ImportError:      # video mode (--video-root) can fall back to cv2; the npz mode needs av
    av = None
    import cv2
import numpy as np
from PIL import Image, ImageTk

ARCHIVES = [os.path.expanduser("~/rollout_annotation/" + d) for d in ("rl_record_round2_006000", "rl_record_absolute_fixed_020000", "rl_record_round3_004000")]
OUT_PATH = os.path.expanduser("~/rollout_annotation/milestone_annotations.json")
VIDEO_MODE = False   # --video-root 模式: f=确认失败, y=确认成功, 按下一条时自动确认(已标 M1 且未确认→成功)
VIDEO_OUT_PATH = os.path.expanduser("~/milestone_annotation/milestone_annotations_allcheck.json")
AUTO_FLAG_ZH = {"no_grip_signal": "夹爪数据全程无变化(无法自动判断)", "no_left_grasp": "左手始终未夹(单手?)", "no_right_grasp": "右手始终未夹",
                "short_grasp": "抓取很短", "multi_both_hold": "有多段双手夹紧", "no_both_hold": "无双手同时夹紧", "m4_eq_m3": "折叠好≈对折好(只有一次松开)",
                "ends_closed": "结束时仍夹着", "too_short": "episode 过短", "other_instruction": "指令不是 Fold the shorts"}
VIDEO_MS = [("m1", "右手抓到"), ("m2", "左手抓到"), ("m3", "对折好"), ("m4", "折叠好")]   # milestones used in --video-root mode
CAMS = ("global", "left_wrist", "right_wrist")
CAM_LABEL = {"global": "global", "left_wrist": "left wrist", "right_wrist": "right wrist"}
MS = [("m1", "右手"), ("m2", "左手"), ("m3", "对折"), ("m4", "折叠")]
MS_COLOR = {"m1": "#e6194b", "m2": "#f58231", "m3": "#3cb44b", "m4": "#4363d8"}
VIEW = 336          # each camera shown at VIEW x VIEW (recordings are 224x224)
TL_W, TL_H = VIEW * 3, 80
SPEEDS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
FAIL_MODE = False
INCLUDE_SUCCESS = False
KFAIL_COLOR = "#ff2d95"; MI_COLOR = "#d62728"
EMPTY = {"m1": None, "m2": None, "m3": None, "m4": None, "outcome_confirmed": None}


def fail_done(a, raw):
    """失败的 episode: 标了 k_fail 才算完; 其余(成功): 看过(按 s 离开)/标了区间/排除 就算完"""
    if a.get("excluded"): return True
    if (a.get("outcome_confirmed") or raw) == "failure": return a.get("k_fail") is not None
    return bool(a.get("mistake_reviewed") or a.get("mistake_intervals"))


def decode(path: Path) -> np.ndarray:
    c = av.open(str(path))
    fr = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    c.close()
    return np.stack(fr)


class Episode:
    def __init__(self, name: str, path: Path, raw_outcome: str, steps: int, kind: str = "npz", short: str | None = None):
        self.name, self.path, self.raw_outcome, self.steps = name, path, raw_outcome, steps
        self.kind, self.short = kind, short   # kind: "npz" (3 cams + npz) | "video" (single composite mp4)
        self.view_h = VIEW                    # displayed height of a "video" episode (width is TL_W)
        self.frames = None      # dict cam -> (T,H,W,3)
        self.t = None           # seconds from start, per frame
        self.interv = None      # bool per frame
        self.error = None
        self.loading = False

    def load_video(self):
        """one composite mp4 -> JPEG bytes per frame (already scaled to the display width) to keep RAM small"""
        def images():
            if av is not None:
                c = av.open(str(self.path)); fps = float(c.streams.video[0].average_rate or 30)
                yield fps
                for f in c.decode(video=0): yield f.to_image()
                c.close()
            else:
                cap = cv2.VideoCapture(str(self.path)); yield cap.get(cv2.CAP_PROP_FPS) or 30.0
                while True:
                    ok, bgr = cap.read()
                    if not ok: break
                    yield Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                cap.release()
        it = images(); fps = float(next(it))
        out = []
        for im in it:
            if not out: self.view_h = round(im.height * TL_W / im.width)
            buf = io.BytesIO(); im.resize((TL_W, self.view_h), Image.BILINEAR).save(buf, "JPEG", quality=90); out.append(buf.getvalue())
        self.t = np.arange(len(out)) / fps
        self.interv = np.zeros(len(out), bool)
        self.frames = {"video": out}

    def load(self):
        try:
            if self.kind == "video":
                self.load_video(); self.loading = False; return
            z = np.load(self.path, allow_pickle=True)
            t = z["t"].astype(np.float64)
            self.t = t - t[0]
            self.interv = z["is_intervention"].astype(bool)
            fr = {cam: decode(self.path.with_name(self.path.stem + f".{cam}.mp4")) for cam in CAMS}
            n = min(len(self.t), *[len(v) for v in fr.values()])
            self.frames = {cam: v[:n] for cam, v in fr.items()}
            self.t, self.interv = self.t[:n], self.interv[:n]
        except Exception as e:  # noqa: BLE001
            self.error = repr(e)
        self.loading = False

    def run_at(self, i):
        """(start, end) inclusive of the raw intervention run containing frame i, else None"""
        if self.interv is None or not (0 <= i < len(self.interv)) or not self.interv[i]: return None
        a = i
        while a > 0 and self.interv[a - 1]: a -= 1
        b = i
        while b < len(self.interv) - 1 and self.interv[b + 1]: b += 1
        return a, b

    @property
    def n(self):
        return len(self.t) if self.t is not None else 0


class App:
    def __init__(self, root, episodes, ann, out_path, rescan=None):
        self.root, self.eps, self.ann, self.out_path = root, episodes, ann, out_path
        self.rescan = rescan   # 视频模式: 重新扫描磁盘, 把新传到的 episode 补进列表 (按 r)
        self.pend = None   # 失误区间起点(等待终点)
        self.raw = {e.name: e.raw_outcome for e in episodes}
        self.cur = None; self.idx = 0; self.playing = False; self.speed = 1.0
        self.play_wall = self.play_t = 0.0; self.photo = None; self.cache = {}
        root.title("Milestone + 失败标注")
        self._build()
        root.protocol("WM_DELETE_WINDOW", self.quit)
        self._bind()
        pending = [i for i, e in enumerate(self.eps) if not self.done(e.name)]
        self.open_episode(pending[0] if pending else 0)
        self.root.after(15, self.tick)

    # ---------------- UI ----------------
    def _build(self):
        r = self.root
        left = ttk.Frame(r); left.pack(side="left", fill="y", padx=(8, 4), pady=8)
        ttk.Label(left, text="Episodes (✓=已标注)").pack(anchor="w")
        self.lb = tk.Listbox(left, width=38, height=34, exportselection=False, activestyle="none")
        sb = ttk.Scrollbar(left, command=self.lb.yview); self.lb.config(yscrollcommand=sb.set)
        self.lb.pack(side="left", fill="y"); sb.pack(side="left", fill="y")
        self.lb.bind("<<ListboxSelect>>", self._on_pick)
        main = ttk.Frame(r); main.pack(side="left", fill="both", padx=(4, 8), pady=8)
        self.title = ttk.Label(main, text="", font=("TkDefaultFont", 12, "bold")); self.title.pack(anchor="w")
        self.canvas = tk.Canvas(main, width=VIEW * 3, height=VIEW + 18, bg="black", highlightthickness=0)
        self.canvas.pack(); self.img_id = self.canvas.create_image(0, 18, anchor="nw")
        for i, cam in enumerate(CAMS):
            self.canvas.create_text(i * VIEW + 6, 9, anchor="w", fill="#ddd", text=CAM_LABEL[cam], tags="camlbl")
        self.tl = tk.Canvas(main, width=TL_W, height=TL_H, bg="#222", highlightthickness=0); self.tl.pack(pady=(6, 0))
        self.tl.bind("<Button-1>", self._tl_seek); self.tl.bind("<B1-Motion>", self._tl_seek)
        self.info = ttk.Label(main, text=""); self.info.pack(anchor="w", pady=(2, 0))
        bar = ttk.Frame(main); bar.pack(anchor="w", pady=4)
        for txt, d in (("⏮ -50", -50), ("◀ -10", -10), ("◀ -1", -1)):
            ttk.Button(bar, text=txt, width=7, command=lambda d=d: self.step(d)).pack(side="left")
        self.pbtn = ttk.Button(bar, text="▶ 播放", width=9, command=self.toggle); self.pbtn.pack(side="left", padx=4)
        for txt, d in (("+1 ▶", 1), ("+10 ▶", 10), ("+50 ⏭", 50)):
            ttk.Button(bar, text=txt, width=7, command=lambda d=d: self.step(d)).pack(side="left")
        ttk.Label(bar, text="  速度").pack(side="left")
        self.sp = ttk.Combobox(bar, width=6, state="readonly", values=[f"{s:g}x" for s in SPEEDS]); self.sp.set("1x")
        self.sp.pack(side="left"); self.sp.bind("<<ComboboxSelected>>", self._on_speed)
        mrow = ttk.Frame(main); mrow.pack(anchor="w", pady=4)
        self.mval = {}
        for key, label in MS:
            f = ttk.Frame(mrow, padding=(0, 0, 14, 0)); f.pack(side="left")
            b = tk.Button(f, text=f"{label} [{key[1]}]", bg=MS_COLOR[key], fg="white", width=11,
                          command=lambda k=key: self.mark(k)); b.pack()
            v = ttk.Label(f, text="—"); v.pack(); self.mval[key] = v
            g = ttk.Frame(f); g.pack()
            ttk.Button(g, text="跳到", width=4, command=lambda k=key: self.goto_mark(k)).pack(side="left")
            ttk.Button(g, text="✕", width=2, command=lambda k=key: self.clear_mark(k)).pack(side="left")
        orow = ttk.Frame(main); orow.pack(anchor="w", pady=4)
        self.olabel = ttk.Label(orow, text=""); self.olabel.pack(side="left", padx=(0, 8))
        ttk.Button(orow, text="确认为 成功" + (" [y]" if VIDEO_MODE else ""), command=lambda: self.set_outcome("success")).pack(side="left")
        ttk.Button(orow, text="确认为 失败" + (" [f]" if VIDEO_MODE else ""), command=lambda: self.set_outcome("failure")).pack(side="left", padx=4)
        ttk.Button(orow, text="清空本条 [u]", command=self.clear_all).pack(side="left", padx=(16, 4))
        drow = ttk.Frame(main); drow.pack(anchor="w", pady=2)
        ttk.Label(drow, text="DAgger 标签:").pack(side="left", padx=(0, 6))
        ttk.Button(drow, text="去掉当前整段 [x]", command=lambda: self.drop_dagger("all")).pack(side="left")
        ttk.Button(drow, text="去掉片段开头到当前帧 [c]", command=lambda: self.drop_dagger("head")).pack(side="left", padx=4)
        ttk.Button(drow, text="恢复本条全部 [z]", command=self.restore_dagger).pack(side="left")
        ttk.Button(drow, text="排除/恢复整条数据 [Del]", command=self.toggle_exclude).pack(side="left", padx=(24, 0))
        krow = ttk.Frame(main); krow.pack(anchor="w", pady=2)
        tk.Button(krow, text="失败帧 k_fail [t]", bg=KFAIL_COLOR, fg="white", width=14, command=self.mark_kfail).pack(side="left")
        self.kval = ttk.Label(krow, text="—", width=18); self.kval.pack(side="left", padx=4)
        ttk.Button(krow, text="跳到", width=4, command=self.goto_kfail).pack(side="left")
        ttk.Button(krow, text="✕", width=2, command=self.clear_kfail).pack(side="left", padx=(0, 18))
        tk.Button(krow, text="失误区间 起/止 [i]", bg=MI_COLOR, fg="white", width=16, command=self.mark_interval).pack(side="left")
        ttk.Button(krow, text="删除区间 [o]", command=self.del_interval).pack(side="left", padx=4)
        ttk.Button(krow, text="清空区间", command=self.clear_intervals).pack(side="left")
        ttk.Button(krow, text="采纳预标注 [h]", command=self.adopt_auto).pack(side="left", padx=(14, 0))
        self.ival = ttk.Label(main, text="", foreground="#a00"); self.ival.pack(anchor="w")
        ttk.Button(orow, text="◀ 上一条 [p]", command=lambda: self.nav(-1)).pack(side="left", padx=(16, 4))
        ttk.Button(orow, text="下一条 [s] ▶", command=lambda: self.nav(1)).pack(side="left")
        self.status = ttk.Label(main, text="", foreground="#666"); self.status.pack(anchor="w")
        self.refresh_list()

    def _bind(self):
        r = self.root
        def b(keys, fn):
            for k in keys: r.bind(k, lambda e, fn=fn: (fn(), "break")[1])
        b(["<space>"], self.toggle)
        b(["<Left>", "<KeyPress-a>"], lambda: self.step(-1)); b(["<Right>", "<KeyPress-d>"], lambda: self.step(1))
        b(["<Shift-Left>", "<KeyPress-A>"], lambda: self.step(-10)); b(["<Shift-Right>", "<KeyPress-D>"], lambda: self.step(10))
        b(["<KeyPress-b>"], lambda: self.step(-50)); b(["<KeyPress-f>"], lambda: self.step(50))
        b(["<Home>"], lambda: self.seek(0)); b(["<End>"], lambda: self.seek(10**9))
        for i, (k, _) in enumerate(MS, 1): b([f"<KeyPress-{i}>"], lambda k=k: self.mark(k))
        b(["<KeyPress-y>"], lambda: self.set_outcome(self.cur.raw_outcome if self.cur.raw_outcome in ("success", "failure") else None))
        b(["<KeyPress-n>"], lambda: self.set_outcome({"success": "failure", "failure": "success"}.get(self.cur.raw_outcome)))
        b(["<KeyPress-u>"], self.clear_all)
        b(["<KeyPress-x>"], lambda: self.drop_dagger("all")); b(["<KeyPress-c>"], lambda: self.drop_dagger("head"))
        b(["<KeyPress-z>"], self.restore_dagger)
        b(["<KeyPress-t>"], self.mark_kfail); b(["<KeyPress-i>"], self.mark_interval); b(["<KeyPress-o>"], self.del_interval); b(["<KeyPress-h>"], self.adopt_auto)
        b(["<Delete>", "<KeyPress-k>"], self.toggle_exclude)
        b(["<KeyPress-s>", "<Return>"], lambda: self.nav(1)); b(["<KeyPress-p>"], lambda: self.nav(-1))
        if VIDEO_MODE:
            b(["<KeyPress-f>"], lambda: self.set_outcome("failure")); b(["<KeyPress-y>"], lambda: self.set_outcome("success"))
            b(["<KeyPress-g>"], lambda: self.step(50))      # 原 f(+50帧) 让给"确认失败"
        b(["<KeyPress-bracketleft>"], lambda: self.bump_speed(-1)); b(["<KeyPress-bracketright>"], lambda: self.bump_speed(1))
        b(["<KeyPress-r>"], self.refresh_episodes)
        b(["<KeyPress-q>", "<Escape>"], self.quit)

    # ---------------- data ----------------
    def done(self, name):
        a = self.ann.get(name) or {}
        if FAIL_MODE: return fail_done(a, self.raw.get(name))
        return a.get("outcome_confirmed") is not None or bool(a.get("excluded"))

    def toggle_exclude(self):
        a = self.marks()
        a["excluded"] = not a.get("excluded", False)
        if not a["excluded"]: a.pop("excluded")
        self.save(); self.refresh_list(); self.refresh_panel(); self.render()
        self.status.config(text=("已排除整条数据（不参与训练）" if a.get("excluded") else "已取消排除") + "  " + self.status.cget("text"))

    def dropped(self, name, n=None):
        """bool mask (len n) of frames whose DAgger label was removed in the annotation file"""
        e = next((x for x in self.eps if x.name == name), None)
        n = n if n is not None else (e.n if e else 0)
        m = np.zeros(n, bool)
        for a, b in (self.ann.get(name) or {}).get("dagger_drop", []): m[max(a, 0):b + 1] = True
        return m

    def eff_interv(self, e):
        return e.interv & ~self.dropped(e.name, e.n)

    def drop_dagger(self, mode):
        e = self.cur
        if e.frames is None: return
        r = e.run_at(self.idx)
        if r is None or not self.eff_interv(e)[self.idx]:
            self.status.config(text="当前帧不在（未被去除的）DAgger 片段内"); return
        a, b = r[0], (r[1] if mode == "all" else self.idx)
        lst = self.marks().setdefault("dagger_drop", [])
        lst.append([int(a), int(b)])
        self.save(); self.refresh_list(); self.refresh_panel(); self.render()
        self.status.config(text=f"已去除 DAgger 标签 帧 {a}-{b}（{'整段' if mode == 'all' else '片段开头到当前帧'}）  " + self.status.cget("text"))

    def restore_dagger(self):
        a = self.ann.get(self.cur.name)
        if a and a.get("dagger_drop"): a["dagger_drop"] = []; self.save(); self.refresh_list(); self.refresh_panel(); self.render()

    # ---------------- k_fail / mistake_intervals ----------------
    def _refresh_all(self):
        self.save(); self.refresh_list(); self.refresh_panel(); self.render()

    def _hint_text(self, m):
        parts = []
        if m.get("auto_k_fail") is not None and m.get("k_fail") is None: parts.append(f"k_fail≈{m['auto_k_fail']}(低置信)")
        if m.get("auto_mistake_intervals") and not m.get("mistake_intervals"): parts.append("区间≈" + " ".join(f"[{a}-{b}]" for a, b in m["auto_mistake_intervals"]))
        return ("    💡建议[h采纳]: " + "  ".join(parts)) if parts else ""

    def mark_kfail(self):
        if self.cur.frames is None: return
        m = self.marks(); m["k_fail"] = int(self.idx)
        if m.get("outcome_confirmed") is None: m["outcome_confirmed"] = "failure"
        self._refresh_all()

    def clear_kfail(self):
        self.marks().pop("k_fail", None); self._refresh_all()

    def goto_kfail(self):
        v = (self.ann.get(self.cur.name) or {}).get("k_fail")
        if v is not None: self.step(v - self.idx)

    def mark_interval(self):
        if self.cur.frames is None: return
        if self.pend is None:
            self.pend = int(self.idx); self.status.config(text=f"区间起点 = 帧 {self.pend}，移动到终点再按 [i]（同一帧再按取消）")
            self.refresh_panel(); self.render(); return
        a, b = sorted((self.pend, int(self.idx))); self.pend = None
        if a == b: self.status.config(text="已取消区间起点"); self.refresh_panel(); self.render(); return
        lst = self.marks().setdefault("mistake_intervals", []); lst.append([a, b]); lst.sort()
        self._refresh_all()

    def del_interval(self):
        lst = (self.ann.get(self.cur.name) or {}).get("mistake_intervals") or []
        if not lst: return
        hit = [iv for iv in lst if iv[0] <= self.idx <= iv[1]] or [min(lst, key=lambda iv: min(abs(iv[0] - self.idx), abs(iv[1] - self.idx)))]
        lst.remove(hit[0])
        if not lst: self.marks().pop("mistake_intervals", None)
        self._refresh_all()

    def adopt_auto(self):
        """[h] 采纳预标注的 k_fail / 失误区间 (只填当前还空着的项)"""
        if self.cur.frames is None: return
        a = self.marks(); ak, ai = a.get("auto_k_fail"), a.get("auto_mistake_intervals")
        if ak is not None and a.get("k_fail") is None:
            a["k_fail"] = int(ak)
            if a.get("outcome_confirmed") is None: a["outcome_confirmed"] = "failure"
        if ai and not a.get("mistake_intervals"): a["mistake_intervals"] = [[int(x), int(y)] for x, y in ai]
        self._refresh_all()

    def clear_intervals(self):
        self.pend = None; self.marks().pop("mistake_intervals", None); self._refresh_all()

    def marks(self):
        return self.ann.setdefault(self.cur.name, dict(EMPTY))

    def save(self):
        tmp = self.out_path + ".tmp"
        json.dump(self.ann, open(tmp, "w"), indent=1); os.replace(tmp, self.out_path)
        self.status.config(text=f"已自动保存 {time.strftime('%H:%M:%S')}  ({sum(1 for e in self.eps if self.done(e.name))}/{len(self.eps)} 已标注)")

    def row_text(self, e):
        a = self.ann.get(e.name) or {}
        oc = a.get("outcome_confirmed"); nm = sum(1 for k in ("m1", "m2", "m3", "m4") if a.get(k) is not None)
        conf = f"→{oc[:4]}" if oc else ""
        nd = len(a.get("dagger_drop", []))
        kf = " K" if a.get("k_fail") is not None else (" ✔看过" if a.get("mistake_reviewed") else ""); ni = len(a.get("mistake_intervals") or []); kf += f" I{ni}" if ni else ""
        disp = e.short or e.name.replace('rl_record_', '')
        if a.get("excluded"): return f"✗ {disp}  [{e.raw_outcome[:4]}] 已排除"
        return f"{'✓' if oc else '·'} {disp}  [{e.raw_outcome[:4]}{conf}] M{nm}/4" + (f" D-{nd}" if nd else "") + kf

    def refresh_list(self):
        y = self.lb.yview()[0]
        self.lb.delete(0, "end")
        for j, e in enumerate(self.eps):
            self.lb.insert("end", self.row_text(e))
            oc = (self.ann.get(e.name) or {}).get("outcome_confirmed")
            self.lb.itemconfig(j, foreground="#999999" if (self.ann.get(e.name) or {}).get("excluded") else {"success": "#0a7a0a", "failure": "#c02020"}.get(oc, "black"))
        self.lb.yview_moveto(y)
        if self.cur is not None:
            i = self.eps.index(self.cur); self.lb.selection_set(i); self.lb.see(i)
        self.lb.update_idletasks()

    # ---------------- episode loading ----------------
    def ensure_loaded(self, i):
        e = self.eps[i]
        if e.frames is None and not e.loading and e.error is None:
            e.loading = True; threading.Thread(target=e.load, daemon=True).start()
        return e

    def open_episode(self, i):
        i = max(0, min(i, len(self.eps) - 1))
        self.playing = False; self.pbtn.config(text="▶ 播放")
        self.cur = self.ensure_loaded(i); self.idx = 0
        for j in (i + 1, i + 2):
            if j < len(self.eps): self.ensure_loaded(j)
        for j, e in enumerate(self.eps):          # drop far-away episodes to bound RAM
            if abs(j - i) > 2 and e.frames is not None: e.frames = None
        self.refresh_list(); self.refresh_panel(); self.root.after(100, self._wait_loaded)

    def _wait_loaded(self):
        if self.cur.frames is None and self.cur.error is None:
            self.title.config(text=f"{self.cur.name}  加载中…"); self.root.after(150, self._wait_loaded); return
        self.refresh_panel(); self.render()

    def _on_pick(self, _):
        sel = self.lb.curselection()
        if sel: self.open_episode(sel[0]); self.root.focus_set()

    # ---------------- actions ----------------
    def auto_confirm(self):
        """视频模式: 离开当前条时, 若已标 M1 且没确认过结局(没按过 f/y/n) -> 自动确认为成功"""
        a = self.ann.get(self.cur.name) or {}
        if self.cur.frames is not None and a.get("m1") is not None and a.get("outcome_confirmed") is None and not a.get("excluded"):
            a["outcome_confirmed"] = "success"; self.save()
            return True

    def nav(self, d):
        if FAIL_MODE and d > 0 and self.cur.frames is not None and self.cur.name in self.raw:
            a = self.marks()
            if (a.get("outcome_confirmed") or self.raw[self.cur.name]) != "failure" and not a.get("mistake_reviewed"):
                a["mistake_reviewed"] = True; self.save(); self.refresh_list()
        auto = d > 0 and VIDEO_MODE and self.auto_confirm()
        self.open_episode(self.eps.index(self.cur) + d)
        if auto: self.status.config(text="上一条已自动确认为 成功   " + self.status.cget("text"))

    def seek(self, i):
        if self.cur.frames is None: return
        self.idx = max(0, min(int(i), self.cur.n - 1)); self.play_wall, self.play_t = time.time(), self.cur.t[self.idx]
        self.render()

    def step(self, d):
        self.playing = False; self.pbtn.config(text="▶ 播放"); self.seek(self.idx + d)

    def toggle(self):
        if self.cur.frames is None: return
        if self.idx >= self.cur.n - 1: self.idx = 0
        self.playing = not self.playing; self.pbtn.config(text="⏸ 暂停" if self.playing else "▶ 播放")
        self.play_wall, self.play_t = time.time(), self.cur.t[self.idx]

    def _on_speed(self, _=None):
        self.speed = float(self.sp.get().rstrip("x")); self.play_wall, self.play_t = time.time(), self.cur.t[self.idx] if self.cur.t is not None else 0
        self.root.focus_set()

    def bump_speed(self, d):
        i = max(0, min(len(SPEEDS) - 1, SPEEDS.index(self.speed) + d)); self.sp.set(f"{SPEEDS[i]:g}x"); self._on_speed()

    def _tl_seek(self, ev):
        if self.cur.frames is None: return
        self.playing = False; self.pbtn.config(text="▶ 播放")
        self.seek(round(max(0, min(ev.x, TL_W - 1)) / (TL_W - 1) * (self.cur.n - 1)))

    def mark(self, k):
        if self.cur.frames is None: return
        self.marks()[k] = int(self.idx); self.save(); self.refresh_list(); self.refresh_panel(); self.render()

    def clear_mark(self, k):
        self.marks()[k] = None; self.save(); self.refresh_list(); self.refresh_panel(); self.render()

    def goto_mark(self, k):
        v = (self.ann.get(self.cur.name) or {}).get(k)
        if v is not None: self.step(v - self.idx)

    def clear_all(self):
        keep = (self.ann.get(self.cur.name) or {}).get("dagger_drop", [])
        ex = (self.ann.get(self.cur.name) or {}).get("excluded")
        self.ann[self.cur.name] = dict(EMPTY, **({"dagger_drop": keep} if keep else {}), **({"excluded": True} if ex else {})); self.save(); self.refresh_list(); self.refresh_panel(); self.render()

    def set_outcome(self, o):
        if o is None: return
        self.marks()["outcome_confirmed"] = o; self.save(); self.refresh_list(); self.refresh_panel()

    def refresh_episodes(self):
        """[r] 重新扫描磁盘, 把边传边到的新 episode 追加到列表末尾 (已有的不动, 不改变当前位置)"""
        if self.rescan is None: self.status.config(text="仅视频模式 (--video-root) 支持刷新"); return
        have = {e.name for e in self.eps}
        new = [e for e in self.rescan() if e.name not in have]
        self.eps.extend(new); self.refresh_list()
        self.status.config(text=f"刷新: 新增 {len(new)} 条, 共 {len(self.eps)} 条")

    def quit(self):
        self.save() if self.cur is not None and self.cur.name in self.ann else None
        self.root.destroy()

    # ---------------- drawing ----------------
    def refresh_panel(self):
        e = self.cur; m = self.ann.get(e.name) or EMPTY
        n = e.n or e.steps
        self.title.config(text=f"{e.name}   录制结果: {e.raw_outcome}   {n} 帧" + (f"   ⚠ 加载失败 {e.error}" if e.error else ""))
        auto = m.get("auto_marks")     # 脚本自动预填的原值 (--video-root 预填文件里才有): 没改=自动, 改过=已改
        for k, _ in MS:
            tag = "" if auto is None or m.get(k) is None else (" 自动" if auto.get(k) == m[k] else " 已改")
            self.mval[k].config(text="—" if m.get(k) is None else f"帧 {m[k]}{tag}")
        if m.get("auto_flags"):
            self.title.config(text=self.title.cget("text") + "   ⚠ 自动判断可疑: " + "、".join(AUTO_FLAG_ZH.get(f, f) for f in m["auto_flags"]))
        oc = m.get("outcome_confirmed")
        if m.get("excluded"): self.title.config(text=self.title.cget("text") + "   ✗ 已排除（不参与训练）")
        kf = m.get("k_fail"); ivs = m.get("mistake_intervals") or []
        self.kval.config(text="—" if kf is None else f"帧 {kf}  ({e.t[kf]:.1f}s)" if e.t is not None and kf < len(e.t) else f"帧 {kf}")
        self.ival.config(text=("失误区间: " + "  ".join(f"[{a}-{b}]" for a, b in ivs) if ivs else "失误区间: 无") + (f"    ⏳ 起点已标 帧 {self.pend}，等终点" if self.pend is not None else "")
                         + self._hint_text(m))
        self.olabel.config(text=f"结局: 录制={e.raw_outcome} → 确认={oc or '未确认'}", foreground="#0a0" if oc else "#c60")

    def render(self):
        e = self.cur
        if e.frames is None: return
        i = self.idx
        vid = e.kind == "video"
        if vid:
            self.photo = ImageTk.PhotoImage(Image.open(io.BytesIO(e.frames["video"][i])))
        else:
            img = np.concatenate([e.frames[c][i] for c in CAMS], axis=1)
            self.photo = ImageTk.PhotoImage(Image.fromarray(img).resize((VIEW * 3, VIEW), Image.BILINEAR))
        want_h = e.view_h if vid else VIEW + 18
        if int(self.canvas.cget("height")) != want_h:
            self.canvas.config(height=want_h); self.canvas.coords(self.img_id, 0, 0 if vid else 18)
            self.canvas.itemconfig("camlbl", state="hidden" if vid else "normal")
        self.canvas.itemconfig(self.img_id, image=self.photo)
        self.draw_timeline()
        self.info.config(text=f"帧 {i}/{e.n - 1}    t = {e.t[i]:.1f}s / {e.t[-1]:.1f}s    {'⚠ 人工接管中' if self.eff_interv(e)[i] else ('（DAgger 标签已去除）' if e.interv[i] else '')}")

    def draw_timeline(self):
        e, tl = self.cur, self.tl
        tl.delete("all"); n = e.n; X = lambda f: f / max(n - 1, 1) * (TL_W - 1)
        tl.create_rectangle(0, 20, TL_W, 44, fill="#3a3a3a", outline="")
        for iv, col, y0, y1 in ((e.interv, "#6b5a45", 20, 44), (self.eff_interv(e), "#c97b1a", 20, 44)):
            s = None
            for j in range(n + 1):
                on = j < n and iv[j]
                if on and s is None: s = j
                if (not on) and s is not None: tl.create_rectangle(X(s), y0, X(j - 1) + 1, y1, fill=col, outline=""); s = None
        for k, label in MS:
            v = (self.ann.get(e.name) or {}).get(k)
            if v is not None:
                x = X(v); tl.create_line(x, 6, x, 58, fill=MS_COLOR[k], width=3); tl.create_text(x + 3, 10, anchor="w", text=label, fill=MS_COLOR[k], font=("TkDefaultFont", 9, "bold"))
        for a, b in (self.ann.get(e.name) or {}).get("mistake_intervals") or []:
            tl.create_rectangle(X(a), 46, X(b) + 1, 60, fill=MI_COLOR, outline="")
        m_ = self.ann.get(e.name) or {}
        if m_.get("auto_mistake_intervals") and not m_.get("mistake_intervals"):
            for a, b in m_["auto_mistake_intervals"]: tl.create_rectangle(X(a), 46, X(b) + 1, 60, outline=MI_COLOR, dash=(2, 2))
        if m_.get("auto_k_fail") is not None and m_.get("k_fail") is None: tl.create_line(X(m_["auto_k_fail"]), 4, X(m_["auto_k_fail"]), 62, fill=KFAIL_COLOR, width=2, dash=(4, 3))
        if self.pend is not None: tl.create_line(X(self.pend), 44, X(self.pend), 62, fill="#ff9", width=2, dash=(3, 2))
        kf = (self.ann.get(e.name) or {}).get("k_fail")
        if kf is not None:
            tl.create_line(X(kf), 4, X(kf), 62, fill=KFAIL_COLOR, width=4); tl.create_text(X(kf) + 4, 10, anchor="w", text="K_FAIL", fill=KFAIL_COLOR, font=("TkDefaultFont", 9, "bold"))
        x = X(self.idx); tl.create_line(x, 14, x, 50, fill="white", width=2); tl.create_polygon(x - 5, 14, x + 5, 14, x, 22, fill="white")
        tl.create_text(2, 72, anchor="w", fill="#aaa", text="橙色 = 人工接管(DAgger)  暗褐色 = 已去除  红条 = 失误区间  粉线 = k_fail", font=("TkDefaultFont", 8))

    def tick(self):
        if self.playing and self.cur.frames is not None:
            target = self.play_t + (time.time() - self.play_wall) * self.speed
            j = min(bisect.bisect_left(self.cur.t, target), self.cur.n - 1)
            if j != self.idx: self.idx = j; self.render()
            if j >= self.cur.n - 1: self.playing = False; self.pbtn.config(text="▶ 播放")
        self.root.after(15, self.tick)


def find_episodes(archives, date, include_short, include_all, ann):
    out = []
    for a in archives:
        tag = os.path.basename(a.rstrip("/"))
        for f in sorted(glob.glob(f"{a}/episode_*.npz")):
            if date and time.strftime("%Y-%m-%d", time.localtime(os.path.getmtime(f))) != date: continue
            z = np.load(f, allow_pickle=True); meta = json.loads(str(z["meta"]))
            if meta["steps"] < 100 and not include_short: continue
            name = f"{tag}/{os.path.basename(f)}"
            a = ann.get(name) or {}
            if FAIL_MODE:
                if (a.get("outcome_confirmed") or meta.get("outcome")) != "failure" and not INCLUDE_SUCCESS: continue
                if not include_all and fail_done(a, meta.get("outcome")): continue
            elif not include_all and a.get("outcome_confirmed") is not None: continue
            out.append(Episode(name, Path(f), meta.get("outcome", "unlabeled"), meta["steps"]))
    return out


def find_video_episodes(root, video_name, date, include_all, ann, only=None):
    root = os.path.abspath(os.path.expanduser(root)); tag = os.path.basename(root.rstrip("/"))
    out = []
    for f in sorted(glob.glob(f"{root}/**/{video_name}", recursive=True)):
        if date and time.strftime("%Y-%m-%d", time.localtime(os.path.getmtime(f))) != date: continue
        rel = os.path.relpath(f, root)
        if only is not None and os.path.dirname(rel) not in only: continue
        name = f"{tag}/{rel}"
        if not include_all and (ann.get(name) or {}).get("outcome_confirmed") is not None: continue
        out.append(Episode(name, Path(f), "unlabeled", 0, kind="video", short=os.path.dirname(rel)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None, help="only episodes recorded (file mtime) on this date, e.g. 2026-10-19")
    ap.add_argument("--all", action="store_true", help="also list already-annotated episodes (to review/redo)")
    ap.add_argument("--include-short", action="store_true", help="include episodes shorter than 100 steps")
    ap.add_argument("--out", default=None, help=f"annotation json (default: {OUT_PATH}; in --video-root mode: {VIDEO_OUT_PATH})")
    ap.add_argument("--video-root", default=None, help="annotate single composite preview mp4s found under this dir instead of the rl_record npz archives")
    ap.add_argument("--video-name", default="preview_with_traj.mp4", help="file name to look for under --video-root")
    ap.add_argument("--list", default=None, help="with --video-root: text file of episode dirs (e.g. shucai/0-26-08-07/episode202), one per line; only those are annotated (used to split the data between machines)")
    ap.add_argument("--failures", action="store_true", help="只列失败的 episode, 已标 k_fail 的默认隐藏 (加 --all 全显示)")
    ap.add_argument("--include-success", action="store_true", help="与 --failures 合用: 成功的 episode 也列出(可只标失误区间)")
    ap.add_argument("--selftest", default=None, help="screenshot path: run a scripted session, save a screenshot, exit")
    args = ap.parse_args()
    global FAIL_MODE, INCLUDE_SUCCESS
    FAIL_MODE, INCLUDE_SUCCESS = args.failures, args.include_success
    if args.out is None: args.out = VIDEO_OUT_PATH if args.video_root else OUT_PATH
    ann = json.load(open(args.out)) if os.path.exists(args.out) else {}
    if os.path.exists(args.out):
        shutil.copy(args.out, f"{args.out}.bak_{time.strftime('%Y%m%d_%H%M%S')}")
    if args.video_root:
        global MS, VIDEO_MODE
        MS = VIDEO_MS; VIDEO_MODE = True
        only = {l.strip() for l in open(os.path.expanduser(args.list)) if l.strip()} if args.list else None
        eps = find_video_episodes(args.video_root, args.video_name, args.date, args.all, ann, only)
    else:
        eps = find_episodes(ARCHIVES, args.date, args.include_short, args.all, ann)
    if not eps: raise SystemExit("没有需要标注的 episode（可加 --all 查看已标注的）")
    print(f"{len(eps)} 个 episode 待标注", flush=True)
    rescan = (lambda: find_video_episodes(args.video_root, args.video_name, args.date, args.all, ann, only)) if args.video_root else None
    root = tk.Tk(); app = App(root, eps, ann, args.out, rescan)
    if args.selftest: root.after(100, lambda: selftest(root, app, args.selftest))
    root.mainloop()


def selftest(root, app, shot):
    if app.cur.frames is None: root.after(300, lambda: selftest(root, app, shot)); return
    n = app.cur.n
    app.seek(int(n * 0.2)); app.mark("m1"); app.seek(int(n * 0.35)); app.mark("m2"); app.seek(int(n * 0.6)); app.mark("m3")
    app.set_outcome(app.cur.raw_outcome if app.cur.raw_outcome in ("success", "failure") else "failure")
    app.seek(int(n * 0.45)); i0 = app.idx; app.toggle(); app.speed = 4.0; app.play_wall, app.play_t = time.time(), app.cur.t[app.idx]
    def finish():
        played = app.idx - i0; app.toggle()
        root.update(); root.update_idletasks()
        from PIL import ImageGrab
        x, y, w, h = root.winfo_rootx(), root.winfo_rooty(), root.winfo_width(), root.winfo_height()
        try: ImageGrab.grab(bbox=(x, y, x + w, y + h), xdisplay=os.environ.get("DISPLAY")).save(shot)
        except OSError as ex: print(f"SELFTEST screenshot failed (Wayland?): {ex}", flush=True)
        print(f"SELFTEST ok: episode={app.cur.name} n={n} played_frames_in_0.6s@4x={played} marks={app.ann[app.cur.name]} shot={shot}", flush=True)
        root.destroy()
    root.after(600, finish)


if __name__ == "__main__":
    main()
