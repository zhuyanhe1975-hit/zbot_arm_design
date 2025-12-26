#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $(basename "$0") path/to/frames_dir output.mp4 [fps]"
  echo "Example: $(basename "$0") generated/ompl_play_frames generated/ompl_play.mp4 30"
  exit 2
fi

FRAMES_DIR="$1"
OUT_MP4="$2"
FPS="${3:-30}"

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ffmpeg not found; install ffmpeg or convert frames manually."
  exit 1
fi

if [[ ! -d "${FRAMES_DIR}" ]]; then
  echo "Frames directory not found: ${FRAMES_DIR}"
  exit 1
fi

mkdir -p "$(dirname "${OUT_MP4}")"

ffmpeg -y \
  -framerate "${FPS}" \
  -i "${FRAMES_DIR}/frame_%05d.ppm" \
  -c:v libx264 \
  -pix_fmt yuv420p \
  -movflags +faststart \
  "${OUT_MP4}"

echo "Wrote: ${OUT_MP4}"

