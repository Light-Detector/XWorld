#!/usr/bin/env bash
# Start exo_daemon.py in the foreground after stopping any existing XWorlds process.
set -u

REAL_SCRIPT="$(readlink -f "${BASH_SOURCE[0]:-$0}")"
SCRIPT_DIR="$(cd "$(dirname "$REAL_SCRIPT")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

"$SCRIPT_DIR/stop_exo.sh" >/dev/null 2>&1 || true

echo "Starting XWorlds at http://127.0.0.1:8080/ (foreground mode)..."
export EXO_IDLE_TIMEOUT_SEC="${EXO_IDLE_TIMEOUT_SEC:-0}"
exec python3 "$SCRIPT_DIR/server/exo_daemon.py" --foreground "$@"
