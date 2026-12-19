#!/usr/bin/env bash
# Rebuild the narrated demo video, its README cut, GIF, poster and contact
# sheet in deliverables/ from the running app.
#
#   scripts/video/build.sh MODELS_DIR [APP_URL]
#
# MODELS_DIR holds kokoro-v1.0.onnx and voices-v1.0.bin (kokoro-onnx GitHub
# releases, model-files-v1.0). APP_URL defaults to http://localhost:8501: start
# the app with no LLM configured, so the advisory shows the offline composer.
# Needs Python with kokoro-onnx, soundfile and Pillow, Node with Playwright,
# and ffmpeg. Work files go to build/video/ (git-ignored).
set -euo pipefail
cd "$(dirname "$0")/../.."
MODELS=${1:?usage: scripts/video/build.sh MODELS_DIR [APP_URL]}
URL=${2:-http://localhost:8501}
B=build/video
mkdir -p "$B"

python scripts/video/narrate.py --models "$MODELS" --build "$B"  # narration, timeline, subtitles
node scripts/video/capture.js --url "$URL" --out "$B/cap"         # app screenshots and box positions
rm -rf "$B/frames"
node scripts/video/render.js --cap "$B/cap" --build "$B"           # one JPEG per frame
python scripts/video/encode.py --build "$B"                        # videos, GIF, poster, contact sheet
