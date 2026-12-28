#!/usr/bin/env bash
# Stop all XWorlds daemon and worker processes and clean PID files.
set -eu

REAL_SCRIPT="$(readlink -f "${BASH_SOURCE[0]:-$0}")"
SCRIPT_DIR="$(cd "$(dirname "$REAL_SCRIPT")" && pwd)"
PORT="${EXO_PORT:-8080}"

SHUTDOWN_CODE="$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 -X POST "http://127.0.0.1:${PORT}/api/shutdown" 2>/dev/null || true)"

PY="$SCRIPT_DIR/.venv/bin/python"
[ -x "$PY" ] || PY="python3"
"$PY" - "$SCRIPT_DIR" "$SHUTDOWN_CODE" <<'PY'
import os
import signal
import sys
import time

script_dir = os.path.abspath(sys.argv[1])
shutdown_code = sys.argv[2] if len(sys.argv) > 2 else ""
targets = ("exo_worker.py", "exo_daemon.py")
ignore_pids = {os.getpid(), os.getppid()}


def find_pids():
    found = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        pid = int(name)
        if pid in ignore_pids:
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as fh:
                raw = fh.read().decode("utf-8", errors="ignore")
        except OSError:
            continue
        parts = [part for part in raw.split("\x00") if part]
        if any(os.path.basename(part) in targets for part in parts):
            found.append(pid)
    return found


if shutdown_code == "200":
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if not find_pids():
            break
        time.sleep(0.1)

pids = find_pids()
for pid in pids:
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass

if pids:
    deadline = time.monotonic() + 1.5
    while time.monotonic() < deadline:
        if not find_pids():
            break
        time.sleep(0.1)
    for pid in find_pids():
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass

pid_files = (
    "/tmp/exo_daemon.pid",
    "/tmp/exo_worker.pid",
    os.path.join(script_dir, "data", ".exo_daemon.pid"),
    os.path.join(script_dir, "data", ".exo_worker.pid"),
)
for pid_file in pid_files:
    if os.path.exists(pid_file):
        try:
            os.remove(pid_file)
        except OSError:
            pass
PY

echo "XWorlds stopped."
