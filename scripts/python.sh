#!/usr/bin/env bash
set -euo pipefail
RACE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
RACE_INTERPRETER="${RACE_PYTHON:-$RACE_ROOT/.venv/bin/python}"
export PYTHONPATH="$RACE_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$RACE_INTERPRETER" "$@"
