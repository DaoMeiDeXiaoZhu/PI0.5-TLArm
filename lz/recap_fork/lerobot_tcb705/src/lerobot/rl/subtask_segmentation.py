"""Rule-based subtask segmentation of a fold-shorts episode from gripper state only.

Structure seen in the 200 VR-teleop demos (see tools/segment_demos.py): both grippers close (grasp) and stay closed
while the shorts are lifted and aligned; both release together; the left gripper then does further close/release
cycles (the fold); after the last release the arms retreat.

    approach        [0, t_grasp)        no gripper closed yet
    grasp_align     [t_grasp, t_release) both grippers closed together              -> subtask 1 completes at t_release
    fold            [t_release, t_fold_end]  further close/release cycles           -> subtask 2 completes at t_fold_end
    retreat         (t_fold_end, T)

Inputs are gripper openings normalised to [0, 1] (1 = fully open), one value per step: joint[:,7]/1000 and
joint[:,15]/1000 for the raw HDF5 demos, state[:,7] and state[:,15] for online-recorded episodes.

Limitation: this reads only WHEN the grippers close/open. It cannot tell a grasp that holds cloth from one that closes on
nothing, so on failed online episodes the marks show that the gripper cycle happened, not that it worked.
"""
from __future__ import annotations

import numpy as np


def closed_segments(g: np.ndarray, close_thresh: float = 0.5, open_thresh: float = 0.7, min_len: int = 15,
                    merge_gap: int = 15) -> list[tuple[int, int]]:
    """[start, end) runs where the gripper is closed. Hysteresis (close < close_thresh, reopen > open_thresh) avoids
    chatter; runs shorter than min_len are dropped and runs separated by < merge_gap steps are merged."""
    segs, start, closed = [], 0, False
    for i, v in enumerate(g):
        if not closed and v < close_thresh:
            closed, start = True, i
        elif closed and v > open_thresh:
            closed = False
            segs.append((start, i))
    if closed:
        segs.append((start, len(g)))
    merged: list[list[int]] = []
    for a, b in segs:
        if merged and a - merged[-1][1] < merge_gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged if b - a >= min_len]


def segment_episode(left: np.ndarray, right: np.ndarray, min_both: int = 30) -> dict | None:
    """Returns dict(t_grasp, t_release, t_fold_end, n_fold_cycles, n_both_runs, n_steps) or None if the both-grippers-closed phase is
    not found (episode does not follow the demo structure)."""
    ls, rs = closed_segments(left), closed_segments(right)
    n = len(left)
    both = np.zeros(n, bool)
    lm, rm = np.zeros(n, bool), np.zeros(n, bool)
    for a, b in ls:
        lm[a:b] = True
    for a, b in rs:
        rm[a:b] = True
    both = lm & rm
    # runs of "both grippers closed" lasting >= min_both steps; the demo batches have one (9/3) or two (8/28) such runs
    runs, start = [], None
    for i, v in enumerate(list(both) + [False]):
        if v and start is None: start = i
        if not v and start is not None:
            if i - start >= min_both: runs.append((start, i))
            start = None
    if not runs:
        return None
    grasp, t_release = runs[0][0], runs[-1][1]          # first grasp; subtask 1 completes when the LAST joint grasp ends
    after = [(a, b) for a, b in ls + rs if a >= t_release - 5]
    t_fold_end = max((b for _, b in after), default=t_release)
    n_cycles = len(after)
    n_both = len(runs)
    return dict(t_grasp=int(grasp), t_release=int(t_release), t_fold_end=int(min(t_fold_end, n - 1)),
                n_fold_cycles=int(n_cycles), n_both_runs=int(n_both), n_steps=int(n))


def subtask_marks(seg: dict | None) -> list[list[int]]:
    """[[step, subtask_id], ...] in the format reward_shaping.dense_shaping / the .subtasks.json sidecar use."""
    if seg is None:
        return []
    return [[seg["t_release"], 1], [seg["t_fold_end"], 2]]
