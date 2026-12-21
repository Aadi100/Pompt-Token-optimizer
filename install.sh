#!/usr/bin/env sh
# macOS / Linux / WSL / Git Bash:  ./install.sh [PROJECT_DIR] [options]   (see install.py for options)
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
PY="$(command -v python3 || command -v python || true)"
[ -n "$PY" ] || { echo "Python 3.9+ is needed: https://www.python.org/downloads/" >&2; exit 1; }
exec "$PY" "$DIR/install.py" "$@"
