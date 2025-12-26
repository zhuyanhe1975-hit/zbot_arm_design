#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ $# -lt 1 ]]; then
  echo "Usage: $(basename "$0") r0,r1,r2,r3,r4 [samples] [handoff_radius]"
  echo "Example: $(basename "$0") 180,180,180,180,180 8000 0.15"
  exit 2
fi

ROTATIONS="$1"
SAMPLES="${2:-8000}"
RADIUS="${3:-0.15}"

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
  echo "Could not find python. Set VENV=/path/to/venv or create .venv/env in repo root."
  exit 1
fi

export PYTHONPATH="${ROOT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

exec "${PYTHON_BIN}" "${ROOT_DIR}/scripts/eval_backpack_handoff.py" \
  --rotations "${ROTATIONS}" \
  --samples "${SAMPLES}" \
  --handoff-only \
  --handoff-radius "${RADIUS}" \
  --scene-out "${ROOT_DIR}/generated/task_scene_${ROTATIONS//,/__}.xml"

