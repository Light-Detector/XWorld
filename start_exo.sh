#!/usr/bin/env bash
# Start exo_daemon.py detached in the background so the terminal stays free for tests and Git.
# Stop exo_daemon.py automatically after idle timeout to save RAM under the 3.50 GiB PRoot limit.

set -u

REAL_SCRIPT="$(readlink -f "${BASH_SOURCE[0]:-$0}")"
SCRIPT_DIR="$(cd "$(dirname "$REAL_SCRIPT")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

PORT="${EXO_PORT:-8080}"
BASE_URL="http://127.0.0.1:${PORT}"
STATUS_URL="${BASE_URL}/api/status"
ROOT_URL="${BASE_URL}/"

check_status_code() {
  curl -s -o /dev/null -w "%{http_code}" --max-time 1 "$STATUS_URL" 2>/dev/null || true
}

check_root_health() {
  local meta code bytes
  meta="$(curl -s -o /dev/null -w "%{http_code} %{size_download}" --max-time 2 "$ROOT_URL" 2>/dev/null || true)"
  code="${meta%% *}"
  bytes="${meta##* }"
  if [ "$code" = "200" ] && [ -n "$bytes" ] && [ "$bytes" -gt 1024 ] 2>/dev/null; then
    return 0
  fi
  return 1
}

is_daemon_healthy() {
  [ "$(check_status_code)" = "200" ] && check_root_health
}

if is_daemon_healthy; then
  echo "XWorlds already running on ${BASE_URL}/"
  exit 0
fi

if [ "$(check_status_code)" = "200" ]; then
  echo "Detected unhealthy XWorlds daemon serving fallback HTML; restarting..."
fi
"$SCRIPT_DIR/stop_exo.sh" >/dev/null 2>&1 || true

PY="$SCRIPT_DIR/.venv/bin/python"
[ -x "$PY" ] || PY="python3"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export MPLBACKEND="${MPLBACKEND:-Agg}"
"$PY" "$SCRIPT_DIR/server/exo_daemon.py" </dev/null >/tmp/exo_daemon.log 2>&1 &

WAIT_STEP=0
while [ "$WAIT_STEP" -lt 25 ]; do
  if is_daemon_healthy; then
    echo "XWorlds ready at ${BASE_URL}/ (auto-stops after 120s idle)"
    exit 0
  fi
  sleep 0.2
  WAIT_STEP=$((WAIT_STEP + 1))
done

echo "Failed to start exo_daemon.py within 5 seconds. Check /tmp/exo_daemon.log." >&2
exit 1
