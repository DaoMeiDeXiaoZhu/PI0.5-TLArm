#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${CONFIG:-${BASE_DIR}/config/default.json}"
POLICY_PYTHON="${POLICY_PYTHON:-/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python}"
BRIDGE_PYTHON="${BRIDGE_PYTHON:-/usr/bin/python3}"
SDK_PYTHON="${SDK_PYTHON:-/home/ubuntu/miniconda3/envs/xrobotoolkit310/bin/python}"
export PYTHONPATH="${BASE_DIR}/.python_bridge:${BASE_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

"$POLICY_PYTHON" -c 'import torch, zmq; print("policy python: torch/zmq OK")'
"$BRIDGE_PYTHON" -c 'import cv2, zmq, pyrealsense2; print("bridge python: cv2/zmq/pyrealsense2 OK")'
"$SDK_PYTHON" -c 'import serial; print("SDK python: pyserial OK")'
"$POLICY_PYTHON" - "$CONFIG" <<'PY'
import json, sys
from pathlib import Path
c = json.load(open(sys.argv[1]))
for key in ('checkpoint', 'dataset_root', 'tokenizer_path'):
    p = Path(c['policy'][key])
    print(f'{key}: {p} -> {p.exists()}')
    if not p.exists(): raise SystemExit(2)
serials = [x['serial'] for x in c['cameras']]
if len(set(serials)) != 3 or any(x.startswith('REPLACE_') for x in serials):
    raise SystemExit('fill three distinct camera serials in config/default.json')
print('config camera serials: OK')
PY
