#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ $# -lt 1 ]]; then
  echo "Usage: $(basename "$0") path/to/reach_config.json"
  echo "Example: $(basename "$0") configs/reach_handoff_example.json"
  exit 2
fi

CONFIG_PATH="$1"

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

# Ensure astronaut body fragment is up to date (mount sites & task sites).
${PYTHON_BIN} "${ROOT_DIR}/scripts/gen_astronaut_mjcf.py" \
  --config "${ROOT_DIR}/models/human/astronaut_default.json" \
  --body-only \
  --out "${ROOT_DIR}/models/human/astronaut_body.xml" >/dev/null

exec "${PYTHON_BIN}" "${ROOT_DIR}/scripts/animate_reach_handoff.py" --config "${ROOT_DIR}/${CONFIG_PATH}"
