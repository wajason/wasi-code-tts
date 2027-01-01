#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$ROOT/src:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="${PYTHON:-python3}"

echo "=== WASI-Code-TTS Clean-Room Verification Suite ==="
echo "Working directory : $ROOT"
echo "Python executable : $($PYTHON --version) ($(command -v "$PYTHON"))"
echo ""

"$PYTHON" "$ROOT/reproduce.py"
echo ""
"$PYTHON" -m unittest discover -s "$ROOT/tests" -p "test_*.py" -v

echo ""
echo "ALL CLEAN-ROOM CHECKS PASSED."
