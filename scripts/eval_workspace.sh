#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ $# -lt 1 ]]; then
  echo "Usage: $(basename "$0") r0,r1,r2,r3,r4 [samples] [voxel]"
  echo "Example: $(basename "$0") 0,90,180,270,0 5000 0.02"
  exit 2
fi

ROTATIONS="$1"
SAMPLES="${2:-2000}"
VOXEL="${3:-0.02}"

PYTHON_BIN=""
if [[ -n "${VENV:-}" && -x "${VENV}/bin/python" ]]; then
  PYTHON_BIN="${VENV}/bin/python"
elif [[ -x "${ROOT_DIR}/.venv/bin/python" ]]; then
  PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
elif [[ -x "${ROOT_DIR}/venv/bin/python" ]]; then
  PYTHON_BIN="${ROOT_DIR}/venv/bin/python"
elif [[ -x "${ROOT_DIR}/env/bin/python" ]]; then
  PYTHON_BIN="${ROOT_DIR}/env/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
else
  echo "Could not find python. Set VENV=/path/to/venv or create .venv in repo root."
  exit 1
fi

export PYTHONPATH="${ROOT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

exec "${PYTHON_BIN}" -m zbot_arm_design eval-workspace \
  --scene "${ROOT_DIR}/models/zbot/scene.xml" \
  --rotations "${ROTATIONS}" \
  --samples "${SAMPLES}" \
  --voxel "${VOXEL}"
