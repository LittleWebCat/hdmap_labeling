#!/usr/bin/env bash
# Old entry point, kept for existing scripts: builds the map of the recording that contains this folder,
# or of the recording given as the first argument. New: python3 hdmap.py run <recording>
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
exec python3 "$HERE/hdmap.py" run "${1:-$(dirname "$HERE")}"
