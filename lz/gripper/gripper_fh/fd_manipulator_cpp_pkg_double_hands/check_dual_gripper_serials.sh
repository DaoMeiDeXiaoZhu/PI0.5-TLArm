#!/usr/bin/env bash
# Diagnose serial device names and permissions for the dual gripper nodes.

set -euo pipefail

echo "User: $(id -un)"
echo "Groups: $(id -Gn)"
echo

echo "Candidate serial devices:"
devices=(/dev/ttyACM* /dev/ttyUSB*)
existing=()
for dev in "${devices[@]}"; do
  [[ -e "${dev}" ]] && existing+=("${dev}")
done
if ((${#existing[@]})); then
  ls -l "${existing[@]}"
else
  echo "  none under /dev/ttyACM* or /dev/ttyUSB*"
fi
echo

if [[ -d /dev/serial/by-id ]]; then
  echo "Stable serial device names:"
  ls -l /dev/serial/by-id/* 2>/dev/null || true
  echo
fi

if [[ -d /dev/serial/by-path ]]; then
  echo "Stable serial physical paths:"
  ls -l /dev/serial/by-path/* 2>/dev/null || true
  echo
fi

echo "Busy serial devices:"
for dev in /dev/ttyACM* /dev/ttyUSB*; do
  [[ -e "${dev}" ]] || continue
  echo "${dev}:"
  if command -v fuser >/dev/null 2>&1; then
    fuser -v "${dev}" 2>&1 || true
  else
    echo "  fuser not found"
  fi
done

echo
echo "If devices exist but are not readable/writable, add the user to dialout:"
echo "  sudo usermod -a -G dialout $(id -un)"
echo "Then log out and back in, or reboot."
echo
echo "After identifying devices, start with:"
echo "  LEFT_GRIPPER_DEV=/dev/serial/by-path/... RIGHT_GRIPPER_DEV=/dev/serial/by-path/... ./start_dual_grippers.sh"
echo
echo "For a persistent mapping, create gripper_ports.env next to start_dual_grippers.sh:"
echo "  LEFT_GRIPPER_DEV=\"/dev/serial/by-path/...\""
echo "  RIGHT_GRIPPER_DEV=\"/dev/serial/by-path/...\""
