#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ $# -lt 1 ]]; then
  echo "Usage: $(basename "$0") r0,r1,r2,r3,r4 [samples]"
  echo "Example: $(basename "$0") 180,180,180,180,180 12000"
  exit 2
fi

ROTATIONS="$1"
SAMPLES="${2:-12000}"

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

exec "${PYTHON_BIN}" "${ROOT_DIR}/scripts/animate_workspace_trajectory.py" \
  --scene "${ROOT_DIR}/models/zbot/scene.xml" \
  --rotations "${ROTATIONS}" \
  --samples "${SAMPLES}" \
  --out-mjcf "${ROOT_DIR}/generated/ws_traj_${ROTATIONS//,/__}.xml" \
  --out-points "${ROOT_DIR}/generated/ws_points_${ROTATIONS//,/__}.csv" \
  --out-waypoints "${ROOT_DIR}/generated/ws_waypoints_${ROTATIONS//,/__}.csv"

