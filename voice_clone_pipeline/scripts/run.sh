#!/usr/bin/env bash
# 统一 pipeline 入口
# 用法:
#   bash scripts/run.sh run --project gravity_field --stages infer --start 1 --end 1
#   bash scripts/run.sh run --project principal --stages validate,prepare --dry-run
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
PYTHON="${PYTHON:-/222042021/hehongkai/venv/bin/python}"
if [[ ! -x "${PYTHON}" ]]; then
  PYTHON="$(command -v python3)"
fi
exec "${PYTHON}" -m pipeline.cli "$@"
