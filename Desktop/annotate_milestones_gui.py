#!/usr/bin/env python3
"""Video-player style milestone annotation tool for real rollout episodes (Tk GUI).

Shows the three cameras side by side, plays in REAL time (uses the recorded timestamps), and has a
draggable timeline with the DAgger-intervention stretches and your milestone marks drawn on it.
Output is the SAME file/format as annotate_milestones.py (milestone_annotations.json):
  "<archive>/<episode>.npz": {"m1","m2","m3","m4": video frame index or null, "outcome_confirmed": "success"|"failure"|null}
Every change is auto-saved (atomic write); a timestamped backup of the file is made at startup.

Keys: space play/pause | a/d or Left/Right +-1 | A/D or Shift+Left/Right +-10 | b/f +-50 | Home/End
      1..4 mark M1..M4 at current frame | y confirm recorded outcome | n flip outcome | u clear this episode
      x remove the DAgger label of the whole intervention run under the cursor | c cut the DAgger label from the run start up to the
      current frame (the run then starts here) | z restore the removed DAgger label stretch(es) under the cursor only  (stored as "dagger_drop": [[a,b],...],
      inclusive video-frame indices; the npz is NOT modified - the dataset builder must subtract these ranges from is_intervention)
      Delete or k  PERMANENTLY delete the WHOLE episode (npz + 3 mp4 files + its annotation entry); press twice within 5 s to confirm.
      Deleted episodes are appended to deleted_episodes.log next to the annotation file.
      s/Enter next episode | p previous | [ ] slower/faster | q/Esc quit
Usage: python3 annotate_milestones_gui.py [--date 2026-10-19] [--all] [--include-short]
"""
from __future__ import annotations

import argparse, bisect, glob, json, os, shutil, threading, time
import tkinter as tk
from tkinter import ttk
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageTk

ARCHIVES = ["/home/ubuntu/rl_record_round2_006000", "/home/ubuntu/rl_record_absolute_fixed_020000", "/home/ubuntu/rl_record_round3_004000"]
OUT_PATH = os.path.expanduser("~/vjepa2_srpo_validation/milestone_annotations.json")
CAMS = ("global", "left_wrist", "right_wrist")
CAM_LABEL = {"global": "global", "left_wrist": "left wrist", "right_wrist": "right wrist"}
MS = [("m1", "M1 抓取"), ("m2", "M2 提起"), ("m3", "M3 拉开"), ("m4", "M4 松开")]
MS_COLOR = {"m1": "#e6194b", "m2": "#f58231", "m3": "#3cb44b", "m4": "#4363d8"}
VIEW = 336          # each camera shown at VIEW x VIEW (recordings are 224x224)
TL_W, TL_H = VIEW * 3, 64
SPEEDS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
EMPTY = {"m1": None, "m2": None, "m3": None, "m4": None, "outcome_confirmed": None}


def decode(path: Path) -> np.ndarray:
    c = av.open(str(path))
    fr = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    c.close()
    return np.stack(fr)


class Episode:
    def __init__(self, name: str, path: Path, raw_outcome: str, steps: int):
        self.name, self.path, self.raw_outcome, self.steps = name, path, raw_outcome, steps
        self.frames = None      # dict cam -> (T,H,W,3)
        self.t = None           # seconds from start, per frame
        self.interv = None      # bool per frame
        self.error = None
        self.loading = False

    def load(self):
        try:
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
    def __init__(self, root, episodes, ann, out_path):
        self.root, self.eps, self.ann, self.out_path = root, episodes, ann, out_path
        self.cur = None; self.idx = 0; self.playing = False; self.speed = 1.0
        self.play_wall = self.play_t = 0.0; self.photo = None; self.cache = {}
        root.title("Milestone 标注")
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
            self.canvas.create_text(i * VIEW + 6, 9, anchor="w", fill="#ddd", text=CAM_LABEL[cam])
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
        ttk.Button(orow, text="确认为 成功", command=lambda: self.set_outcome("success")).pack(side="left")
        ttk.Button(orow, text="确认为 失败", command=lambda: self.set_outcome("failure")).pack(side="left", padx=4)
        ttk.Button(orow, text="清空本条 [u]", command=self.clear_all).pack(side="left", padx=(16, 4))
        drow = ttk.Frame(main); drow.pack(anchor="w", pady=2)
        ttk.Label(drow, text="DAgger 标签:").pack(side="left", padx=(0, 6))
        ttk.Button(drow, text="去掉当前整段 [x]", command=lambda: self.drop_dagger("all")).pack(side="left")
        ttk.Button(drow, text="去掉片段开头到当前帧 [c]", command=lambda: self.drop_dagger("head")).pack(side="left", padx=4)
        ttk.Button(drow, text="恢复当前帧所在片段 [z]", command=self.restore_dagger).pack(side="left")
        ttk.Button(drow, text="删除整条数据 [Del]", command=self.delete_episode).pack(side="left", padx=(24, 0))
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
        b(["<Delete>", "<KeyPress-k>"], self.delete_episode)
        b(["<KeyPress-s>", "<Return>"], lambda: self.nav(1)); b(["<KeyPress-p>"], lambda: self.nav(-1))
        b(["<KeyPress-bracketleft>"], lambda: self.bump_speed(-1)); b(["<KeyPress-bracketright>"], lambda: self.bump_speed(1))
        b(["<KeyPress-q>", "<Escape>"], self.quit)

    # ---------------- data ----------------
    def done(self, name):
        a = self.ann.get(name) or {}
        return a.get("outcome_confirmed") is not None or bool(a.get("excluded"))

    def delete_episode(self):
        """Hard-delete the current episode (npz + the three mp4) and its annotation entry. Needs a second press within 5 s."""
        e = self.cur
        if e is None: return
        now = time.time()
        if getattr(self, "_del_armed", (None, 0))[0] != e.name or now - self._del_armed[1] > 5:
            self._del_armed = (e.name, now)
            self.status.config(text=f"⚠ 将永久删除 {e.name}（npz+3个视频），5 秒内再按一次 Delete/k 确认"); return
        self._del_armed = (None, 0)
        files = [e.path] + [e.path.with_name(e.path.stem + f".{cam}.mp4") for cam in CAMS]
        removed = []
        for f in files:
            try:
                if f.exists(): f.unlink(); removed.append(f.name)
            except OSError as ex:
                self.status.config(text=f"删除失败 {f}: {ex}"); return
        self.ann.pop(e.name, None)
        with open(os.path.join(os.path.dirname(self.out_path), "deleted_episodes.log"), "a") as lg:
            lg.write(f"{time.strftime('%F %T')} {e.name} steps={e.steps} outcome={e.raw_outcome} files={len(removed)}\n")
        i = self.eps.index(e); self.eps.pop(i); e.frames = None
        self.save()
        if not self.eps: self.root.destroy(); return
        self.open_episode(min(i, len(self.eps) - 1))
        self.status.config(text=f"已永久删除 {e.name}（{len(removed)} 个文件）  " + self.status.cget("text"))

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
        """restore only the removed DAgger stretch(es) that contain the current frame (not the whole episode)"""
        a = self.ann.get(self.cur.name)
        lst = (a or {}).get("dagger_drop") or []
        hit = [r for r in lst if r[0] <= self.idx <= r[1]]
        if not hit:
            self.status.config(text="当前帧不在已去除的 DAgger 片段内（把光标移到暗褐色区域再按 z）"); return
        a["dagger_drop"] = [r for r in lst if r not in hit]
        if not a["dagger_drop"]: a.pop("dagger_drop")
        self.save(); self.refresh_list(); self.refresh_panel(); self.render()
        self.status.config(text=f"已恢复 DAgger 标签 帧 {', '.join(f'{r[0]}-{r[1]}' for r in hit)}  " + self.status.cget("text"))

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
        if a.get("excluded"): return f"✗ {e.name.replace('rl_record_', '')}  [{e.raw_outcome[:4]}] 已排除(旧标记)"
        return f"{'✓' if oc else '·'} {e.name.replace('rl_record_', '')}  [{e.raw_outcome[:4]}{conf}] M{nm}/4" + (f" D-{nd}" if nd else "")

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
    def nav(self, d):
        self.open_episode(self.eps.index(self.cur) + d)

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

    def quit(self):
        self.save() if self.cur is not None and self.cur.name in self.ann else None
        self.root.destroy()

    # ---------------- drawing ----------------
    def refresh_panel(self):
        e = self.cur; m = self.ann.get(e.name) or EMPTY
        n = e.n or e.steps
        self.title.config(text=f"{e.name}   录制结果: {e.raw_outcome}   {n} 帧" + (f"   ⚠ 加载失败 {e.error}" if e.error else ""))
        for k, _ in MS: self.mval[k].config(text="—" if m.get(k) is None else f"帧 {m[k]}")
        oc = m.get("outcome_confirmed")
        if m.get("excluded"): self.title.config(text=self.title.cget("text") + "   ✗ 已排除（不参与训练）")
        self.olabel.config(text=f"结局: 录制={e.raw_outcome} → 确认={oc or '未确认'}", foreground="#0a0" if oc else "#c60")

    def render(self):
        e = self.cur
        if e.frames is None: return
        i = self.idx
        img = np.concatenate([e.frames[c][i] for c in CAMS], axis=1)
        self.photo = ImageTk.PhotoImage(Image.fromarray(img).resize((VIEW * 3, VIEW), Image.BILINEAR))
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
                x = X(v); tl.create_line(x, 6, x, 58, fill=MS_COLOR[k], width=3); tl.create_text(x + 3, 10, anchor="w", text=k.upper(), fill=MS_COLOR[k], font=("TkDefaultFont", 9, "bold"))
        x = X(self.idx); tl.create_line(x, 14, x, 50, fill="white", width=2); tl.create_polygon(x - 5, 14, x + 5, 14, x, 22, fill="white")
        tl.create_text(2, 56, anchor="w", fill="#aaa", text="橙色 = 人工接管(DAgger)  暗褐色 = 已去除的 DAgger 标签", font=("TkDefaultFont", 8))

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
            if not include_all and (ann.get(name) or {}).get("outcome_confirmed") is not None: continue
            out.append(Episode(name, Path(f), meta.get("outcome", "unlabeled"), meta["steps"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None, help="only episodes recorded (file mtime) on this date, e.g. 2026-10-19")
    ap.add_argument("--all", action="store_true", help="also list already-annotated episodes (to review/redo)")
    ap.add_argument("--include-short", action="store_true", help="include episodes shorter than 100 steps")
    ap.add_argument("--archive", action="append", default=[], help="extra episode directory to scan (repeatable), added to the default ARCHIVES")
    ap.add_argument("--skip-list", default=None, help="json list of episode names (tag/episode_xxx.npz) to leave out")
    ap.add_argument("--out", default=OUT_PATH, help="annotation json (default: the real milestone_annotations.json)")
    ap.add_argument("--selftest", default=None, help="screenshot path: run a scripted session, save a screenshot, exit")
    args = ap.parse_args()
    ann = json.load(open(args.out)) if os.path.exists(args.out) else {}
    if os.path.exists(args.out):
        shutil.copy(args.out, f"{args.out}.bak_{time.strftime('%Y%m%d_%H%M%S')}")
    eps = find_episodes(ARCHIVES + [os.path.expanduser(x) for x in args.archive], args.date, args.include_short, args.all, ann)
    if args.skip_list:
        skip = set(json.load(open(args.skip_list))); eps = [e for e in eps if e.name not in skip]
    if not eps: raise SystemExit("没有需要标注的 episode（可加 --all 查看已标注的）")
    print(f"{len(eps)} 个 episode 待标注", flush=True)
    root = tk.Tk(); app = App(root, eps, ann, args.out)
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
        ImageGrab.grab(bbox=(x, y, x + w, y + h), xdisplay=os.environ.get("DISPLAY")).save(shot)
        print(f"SELFTEST ok: episode={app.cur.name} n={n} played_frames_in_0.6s@4x={played} marks={app.ann[app.cur.name]} shot={shot}", flush=True)
        root.destroy()
    root.after(600, finish)


if __name__ == "__main__":
    main()
