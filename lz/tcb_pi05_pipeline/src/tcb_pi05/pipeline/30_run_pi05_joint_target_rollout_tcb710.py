#!/usr/bin/env python3
"""Joint-target PI0.5 rollout entrypoint.

The implementation lives in 30_run_pi05_eef_delta_rollout_tcb710.py because that
script now auto-detects the dataset contract and keeps the legacy EEF path.
"""

from __future__ import annotations

from pathlib import Path
import runpy


if __name__ == "__main__":
    runpy.run_path(
        str(Path(__file__).with_name("30_run_pi05_eef_delta_rollout_tcb710.py")),
        run_name="__main__",
    )
