"""Executed-action dimensionality for the RL path. The original fork hard-coded 6 (SO-101 joints);
TCB705 dual-arm EEF actions are 16-D. Override with env RL_ACTION_DIM."""
import os

ACTION_DIM = int(os.environ.get("RL_ACTION_DIM", "16"))
