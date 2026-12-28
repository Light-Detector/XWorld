#!/usr/bin/env bash
# Start exo_daemon.py in the foreground after stopping any existing XWorlds process.
set -u

REAL_SCRIPT="$(readlink -f "${BASH_SOURCE[0]:-$0}")"
SCRIPT_DIR="$(cd "$(dirname "$REAL_SCRIPT")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

"$SCRIPT_DIR/stop_exo.sh" >/dev/null 2>&1 || true

echo "Starting XWorlds at http://127.0.0.1:8080/ (foreground mode)..."
PY="$SCRIPT_DIR/.venv/bin/python"
[ -x "$PY" ] || PY="python3"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export MPLBACKEND="${MPLBACKEND:-Agg}"
export EXO_IDLE_TIMEOUT_SEC="${EXO_IDLE_TIMEOUT_SEC:-0}"
exec "$PY" "$SCRIPT_DIR/server/exo_daemon.py" --foreground "$@"
