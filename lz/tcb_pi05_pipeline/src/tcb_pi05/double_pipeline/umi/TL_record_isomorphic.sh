#!/usr/bin/env bash
# Record the isomorphic-teleop tl_driver topic set while keeping the HDF5 schema
# identical to the VR/direct-SDK collection flow.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TCB705_CAPTURE_CONFIG="${TCB705_CAPTURE_CONFIG:-${SCRIPT_DIR}/datatools/capture_config_isomorphic.yaml}"

exec "${SCRIPT_DIR}/TL_record.sh" "${1:-double}"
