#!/usr/bin/env bash
set -euo pipefail

CFG="${1:-configs/demo_surface_targets_8.json}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"

echo "[1/2] Generating 12 near-surface targets + collision-checked IK path (config: $CFG)"
./env/bin/python scripts/demo_surface_targets_8.py --config "$CFG"

echo "[2/2] Viewer playback (set FORCE_VIEWER=1 to open viewer)"
PATH_JSON="$(./env/bin/python -c "import json; print(json.load(open('$CFG'))['output']['path_json'])")"
if [[ "${FORCE_VIEWER:-0}" == "1" ]]; then
  ./env/bin/python scripts/play_path_mujoco.py --path "$PATH_JSON" --segment-seconds 0.6
else
  echo "Skipping viewer (FORCE_VIEWER=0)."
  echo "Run: FORCE_VIEWER=1 ./scripts/demo_surface_targets_8.sh $CFG"
fi
