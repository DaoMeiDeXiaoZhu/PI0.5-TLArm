#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec bash scripts/pi05_pipeline.sh offline-train
