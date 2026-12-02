#!/usr/bin/env bash
# Start exo_daemon.py detached in the background so the terminal stays free for tests and Git.
# Stop exo_daemon.py automatically after idle timeout to save RAM under the 3.50 GiB PRoot limit.

set -u

REAL_SCRIPT="$(readlink -f "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(cd "$(dirname "$REAL_SCRIPT")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

BASE_URL="http://127.0.0.1:8080"
STATUS_URL="${BASE_URL}/api/status"

check_status_code() {
  curl -sS -o /dev/null -w "%{http_code}" --max-time 1 "$STATUS_URL" 2>/dev/null || true
}

if [ "$(check_status_code)" = "200" ]; then
  echo "XWorlds already running on http://127.0.0.1:8080/"
  exit 0
fi

python3 "$SCRIPT_DIR/server/exo_daemon.py" </dev/null >/tmp/exo_daemon.log 2>&1 &

WAIT_STEP=0
while [ "$WAIT_STEP" -lt 25 ]; do
  if [ "$(check_status_code)" = "200" ]; then
    echo "XWorlds ready at http://127.0.0.1:8080/ (auto-stops after 120s idle)"
    exit 0
  fi
  sleep 0.2
  WAIT_STEP=$((WAIT_STEP + 1))
done

echo "Failed to start exo_daemon.py within 5 seconds. Check /tmp/exo_daemon.log." >&2
exit 1
