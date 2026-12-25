"""Dense reward shaping for the TCB705 fold-shorts task, computed learner-side from a recorded episode.

Two per-step signals (both in units of "one chunk step cost", i.e. the -1 every non-terminal chunk pays; the buffer
divides by reward_normalization_constant like the step cost):

* cloth-area progress: dark shorts on a light table -> foreground area in the global camera shrinks as the shorts
  are folded. progress p in [0, 1] (0 = start area, 1 = area reduced to `goal_ratio` of it, "folded in half");
  shaping = weight * (p[t+1] - p[t]), so the episode total is weight * (p_end - p_start).
* subtask bonus: `subtask_marks` = [[step, subtask_id], ...] stored by the recorder (operator key presses); each mark
  adds `bonus[subtask_id]` at that step.

Both are folded into the Monte-Carlo return by ReplayBuffer (chunk-level discounted sum), not TD-bootstrapped.
"""
from __future__ import annotations

import os

import cv2
import numpy as np


def cloth_area_fraction(rgb: np.ndarray, dark_thresh: int = 70) -> float:
    """Fraction of the (letterbox-free) image covered by the largest dark blob. rgb: uint8 [H,W,3]."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    rows = np.where((gray > 3).any(axis=1))[0]
    if len(rows) == 0:
        return 0.0
    crop = gray[rows[0]: rows[-1] + 1]
    mask = (crop < dark_thresh).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return 0.0
    return float(stats[1:, cv2.CC_STAT_AREA].max()) / crop.size


def _rolling_median(x: np.ndarray, window: int) -> np.ndarray:
    half = window // 2
    pad = np.pad(x, (half, half), mode="edge")
    return np.array([np.median(pad[i: i + window]) for i in range(len(x))])


def area_progress(frames: np.ndarray, goal_ratio: float = 0.5, stride: int = 10, median_window: int = 15,
                  start_samples: int = 5) -> np.ndarray:
    """Per-step fold progress in [0, 1] from global-camera frames uint8 [T,H,W,3].

    The median filter (default 15 samples = 5 s at 30 Hz / stride 10) suppresses arms briefly occluding the cloth."""
    n = len(frames)
    idx = np.arange(0, n, stride)
    if idx[-1] != n - 1:
        idx = np.append(idx, n - 1)
    area = np.array([cloth_area_fraction(frames[i]) for i in idx])
    area = _rolling_median(area, median_window)
    a0 = float(np.median(area[:start_samples]))
    if a0 <= 1e-6:
        return np.zeros(n)
    p = np.clip((a0 - area) / (a0 * (1.0 - goal_ratio)), 0.0, 1.0)
    return np.interp(np.arange(n), idx, p)


def dense_shaping(frames: np.ndarray | None, n_steps: int, subtask_marks: list | None = None,
                  area_weight: float | None = None, goal_ratio: float | None = None,
                  subtask_bonus: dict[int, float] | float | None = None) -> np.ndarray:
    """Per-step shaping reward [n_steps] float64. Weights default to env RL_AREA_REWARD_WEIGHT (5.0),
    RL_AREA_GOAL_RATIO (0.5), RL_SUBTASK_BONUS (2.0); a weight of 0 disables that signal."""
    if area_weight is None:
        area_weight = float(os.environ.get("RL_AREA_REWARD_WEIGHT", "5.0"))
    if goal_ratio is None:
        goal_ratio = float(os.environ.get("RL_AREA_GOAL_RATIO", "0.5"))
    if subtask_bonus is None:
        subtask_bonus = float(os.environ.get("RL_SUBTASK_BONUS", "2.0"))
    s = np.zeros(n_steps, dtype=np.float64)
    if area_weight != 0.0 and frames is not None and n_steps > 1:
        p = area_progress(frames, goal_ratio=goal_ratio)
        s[:-1] += area_weight * np.diff(p)
    for step, sub_id in (subtask_marks or []):
        step = int(min(max(step, 0), n_steps - 1))
        bonus = subtask_bonus.get(int(sub_id), 0.0) if isinstance(subtask_bonus, dict) else float(subtask_bonus)
        s[step] += bonus
    return s
