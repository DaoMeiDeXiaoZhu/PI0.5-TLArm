#!/home/shujn/miniconda3/envs/lerobot/bin/python
"""Runtime-compatible launcher for LeRobot PI0.5 training.

LeRobot multi-GPU startup has a race: one rank creates output_dir before a
slower rank calls TrainPipelineConfig.validate(), which then raises
FileExistsError. We only bypass that check when the existing directory has no
checkpoints and no user data, so a real completed training is never overwritten.
"""

import sys
from pathlib import Path

from lerobot.configs.train import TrainPipelineConfig
from lerobot.scripts.lerobot_train import main

_original_validate = TrainPipelineConfig.validate


def _validate_with_race_workaround(self: TrainPipelineConfig) -> None:
    output_dir = self.output_dir
    if output_dir is not None and not self.resume and output_dir.is_dir():
        has_checkpoints = any((output_dir / "checkpoints").iterdir()) if (output_dir / "checkpoints").is_dir() else False
        has_other_files = [p for p in output_dir.iterdir() if p.name not in ("train.log", "checkpoints")]
        if not has_checkpoints and not has_other_files:
            placeholder = Path("/tmp/lerobot_output_dir_race_safe_placeholder")
            original_output_dir = self.output_dir
            self.output_dir = placeholder
            try:
                _original_validate(self)
            finally:
                self.output_dir = original_output_dir
            return
    _original_validate(self)


TrainPipelineConfig.validate = _validate_with_race_workaround

if __name__ == "__main__":
    sys.exit(main())
