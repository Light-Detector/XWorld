#!/usr/bin/env bash
set -e

curl -sS --max-time 3 -X POST http://127.0.0.1:8080/api/shutdown >/dev/null 2>&1 || true
sleep 1

python3 - <<'PY'
import os
import signal
import time

targets = ("exo_worker.py", "exo_daemon.py")
my_pid = os.getpid()

def find_pids():
    found = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        pid = int(name)
        if pid == my_pid:
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as fh:
                cmd = fh.read().decode("utf-8", errors="ignore")
        except OSError:
            continue
        if any(t in cmd for t in targets):
            found.append(pid)
    return found

pids = find_pids()
for pid in pids:
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass

if pids:
    time.sleep(1)
    for pid in find_pids():
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass

pid_file = "/workspace/swift-curie/data/.exo_daemon.pid"
if os.path.exists(pid_file):
    try:
        os.remove(pid_file)
    except OSError:
        pass
PY

echo "XWorlds stopped."
