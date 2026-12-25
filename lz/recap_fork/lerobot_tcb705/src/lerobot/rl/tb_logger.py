"""TensorBoard logger with the same surface as WandBLogger (log_dict / log_policy / log_video), for runs without wandb.

Local files only (nothing leaves the machine): <output_dir>/tensorboard. View with
    tensorboard --logdir <output_dir>/tensorboard --bind_all
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

_HIST_KEYS = (
    "advantage_histogram", "critic_histogram", "target_value_histogram", "critic_histogram_from_critic",
    "actor_loss_histogram", "flow_loss_raw", "loss_critic_raw",
)


class TensorBoardLogger:
    is_tensorboard = True

    def __init__(self, log_dir: str | Path):
        from torch.utils.tensorboard import SummaryWriter

        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._w = SummaryWriter(str(self.log_dir))
        self._auto_step = 0

    @staticmethod
    def _as_float(v):
        if isinstance(v, bool):
            return float(v)
        if isinstance(v, (int, float)):
            return float(v)
        if isinstance(v, torch.Tensor) and v.numel() == 1:
            return float(v.detach().float().cpu())
        return None

    def log_dict(self, d: dict, step: int | None = None, mode: str = "train", custom_step_key: str | None = None):
        if custom_step_key is not None and custom_step_key in d:
            step = int(d[custom_step_key])
        if step is None:
            self._auto_step += 1
            step = self._auto_step
        for k, v in d.items():
            if k == custom_step_key:
                continue
            f = self._as_float(v)
            if f is not None and np.isfinite(f):
                self._w.add_scalar(f"{mode}/{k}", f, step)
        self._w.flush()

    def log_training(self, training_infos: dict, optimization_step: int):
        """Scalars + the histograms fork's wandb path logs (advantage, critic values, per-sample losses)."""
        infos = dict(training_infos)
        for key in _HIST_KEYS:
            arr = infos.pop(key, None)
            if arr is None:
                continue
            if isinstance(arr, torch.Tensor):
                arr = arr.detach().float().cpu().numpy()
            arr = np.asarray(arr, dtype=np.float32).ravel()
            arr = arr[np.isfinite(arr)]
            if arr.size:
                self._w.add_histogram(f"train/{key}", arr, optimization_step)
        self.log_dict(infos, mode="train", custom_step_key="Optimization step", step=optimization_step)

    def log_policy(self, checkpoint_dir: Path):  # checkpoints stay on disk
        logging.info(f"[TB] checkpoint at {checkpoint_dir} (not uploaded)")

    def log_video(self, video_path: str, step: int, mode: str = "train"):
        logging.info(f"[TB] video at {video_path} (not uploaded)")

    def close(self):
        self._w.close()
