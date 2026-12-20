#!/usr/bin/env bash
set -euo pipefail

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "Error: ffmpeg is required to generate the negative noise benchmark clip." >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_WAV="$SCRIPT_DIR/input.wav"

# Generate 20s of deterministic 16kHz mono audio: 10s silence + 10s low-level pink noise.
ffmpeg -y -hide_banner -loglevel error \
  -f lavfi -i "anullsrc=r=16000:cl=mono:d=10" \
  -f lavfi -i "anoisesrc=d=10:c=pink:r=16000:a=0.02:s=42" \
  -filter_complex "[0:a][1:a]concat=n=2:v=0:a=1[out]" \
  -map "[out]" -ac 1 -ar 16000 -c:a pcm_s16le "$OUT_WAV"

echo "Generated $OUT_WAV"
