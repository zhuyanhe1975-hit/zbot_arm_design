#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CONFIG_PATH="${1:-configs/ompl_plan_example.json}"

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

echo "[1/2] Planning with OMPL (config: ${CONFIG_PATH})"
set +e
"${PYTHON_BIN}" "${ROOT_DIR}/scripts/plan_ompl_handoff.py" --config "${ROOT_DIR}/${CONFIG_PATH}"
PLAN_RC=$?
set -e

PATH_JSON="$("${PYTHON_BIN}" - <<PY
import json
cfg=json.load(open("${ROOT_DIR}/${CONFIG_PATH}", "r", encoding="utf-8"))
print(cfg.get("output", {}).get("path_json", "generated/ompl_path.json"))
PY
)"

if [[ ! -f "${ROOT_DIR}/${PATH_JSON}" ]]; then
  echo "Planner exit code: ${PLAN_RC}"
  echo "Path file not found: ${PATH_JSON}"
  echo "If planning failed, inspect the output above (often OMPL import/installation)."
  exit 2
fi
if [[ "${PLAN_RC}" -ne 0 ]]; then
  echo "Planner exited with code ${PLAN_RC}, but a path file exists; continuing to playback."
fi

PLAY_ARGS=()
if [[ "${FORCE_OFFSCREEN:-0}" == "1" ]]; then
  echo "[2/2] FORCE_OFFSCREEN=1; rendering offscreen frames."
  PLAY_ARGS+=(--offscreen --egl --out-frames generated/ompl_play_frames --segment-seconds 2.0)
elif [[ "${FORCE_VIEWER:-0}" == "1" ]]; then
  echo "[2/2] FORCE_VIEWER=1; attempting MuJoCo viewer playback."
  PLAY_ARGS+=(--segment-seconds 2.0)
elif [[ -z "${DISPLAY:-}" ]]; then
  echo "[2/2] No DISPLAY detected; rendering offscreen frames."
  PLAY_ARGS+=(--offscreen --egl --out-frames generated/ompl_play_frames --segment-seconds 2.0)
else
  # DISPLAY can be set but unusable (e.g. no X11 access). Probe GLFW; fall back to offscreen if it can't init.
  if "${PYTHON_BIN}" - <<'PY' >/dev/null 2>&1
import glfw
ok = glfw.init()
if ok:
  glfw.terminate()
raise SystemExit(0 if ok else 1)
PY
  then
    echo "[2/2] DISPLAY detected; using MuJoCo viewer playback (set FORCE_OFFSCREEN=1 to render frames)."
    PLAY_ARGS+=(--segment-seconds 2.0)
  else
    echo "[2/2] DISPLAY unusable (GLFW init failed); rendering offscreen frames."
    PLAY_ARGS+=(--offscreen --egl --out-frames generated/ompl_play_frames --segment-seconds 2.0)
  fi
fi

"${PYTHON_BIN}" "${ROOT_DIR}/scripts/play_path_mujoco.py" --path "${ROOT_DIR}/${PATH_JSON}" "${PLAY_ARGS[@]}"
