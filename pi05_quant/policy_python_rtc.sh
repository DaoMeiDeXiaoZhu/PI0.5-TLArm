#!/usr/bin/env bash
# POLICY_PYTHON shim: only rtc_policy_server.py goes through the patch runner; every other call is passed straight through.
PY=/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python
case "${1:-}" in
  *rtc_policy_server.py) exec "$PY" /home/ubuntu/pi05_quant/rtc_server_runner.py "$@" ;;
  *) exec "$PY" "$@" ;;
esac
