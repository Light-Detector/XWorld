#!/usr/bin/env bash
# Idempotent installer for XWorlds CLI shortcuts (/usr/local/bin/exo, /usr/local/bin/exoend)
# and low-RAM PRoot shell environment exports in ~/.bashrc and ~/.profile.
set -euo pipefail

REAL_SCRIPT="$(readlink -f "${BASH_SOURCE[0]:-$0}")"
REPO_DIR="$(cd "$(dirname "$REAL_SCRIPT")/.." && pwd)"
BIN_DIR="${XWORLDS_BIN_DIR:-/usr/local/bin}"

mkdir -p "$BIN_DIR"

cat > "${BIN_DIR}/exo" << 'EXOEOF'
#!/bin/bash
set -e

if [ -f /workspace/XWorlds/server/exo_daemon.py ]; then
    PROJECT_DIR="/workspace/XWorlds"
elif [ -f /workspace/swift-curie/server/exo_daemon.py ]; then
    PROJECT_DIR="/workspace/swift-curie"
else
    echo "Error: exo_daemon.py not found" >&2
    exit 1
fi

VENV_BIN="$PROJECT_DIR/.venv/bin"
export PATH="$VENV_BIN:$HOME/.local/bin:/usr/local/bin:$PATH"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
export EXO_IDLE_TIMEOUT_SEC="${EXO_IDLE_TIMEOUT_SEC:-0}"

PORT="${EXO_PORT:-8080}"
BASE_URL="http://127.0.0.1:${PORT}"
PY="$VENV_BIN/python"
[ -x "$PY" ] || PY="python3"
DAEMON="$PROJECT_DIR/server/exo_daemon.py"
LOG_FILE="/tmp/exo_daemon.log"

if [ "${1:-}" = "--restart" ]; then
    shift
    /usr/local/bin/exoend >/dev/null 2>&1 || true
fi

if [ "$#" -eq 0 ] && curl -fsS --max-time 1 "${BASE_URL}/api/state" >/dev/null 2>&1; then
    echo "XWorlds daemon is already running -> ${BASE_URL}/ (stop with: exoend)"
    exit 0
fi

"$PY" "$DAEMON" "$@" </dev/null >>"$LOG_FILE" 2>&1

for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do
    if curl -fsS --max-time 1 "${BASE_URL}/api/state" >/dev/null 2>&1; then
        echo "XWorlds daemon started -> ${BASE_URL}/ (log: $LOG_FILE | stop with: exoend)"
        exit 0
    fi
    sleep 0.3
done

echo "Warning: exo started but port ${PORT} did not respond yet. Check: tail -n 20 $LOG_FILE" >&2
exit 1
EXOEOF
chmod 0755 "${BIN_DIR}/exo"

cat > "${BIN_DIR}/exoend" << 'EXONDEOF'
#!/bin/bash
set -e

if [ -f /workspace/XWorlds/server/exo_daemon.py ]; then
    PROJECT_DIR="/workspace/XWorlds"
elif [ -f /workspace/swift-curie/server/exo_daemon.py ]; then
    PROJECT_DIR="/workspace/swift-curie"
else
    echo "Error: project directory not found" >&2
    exit 1
fi

PY="$PROJECT_DIR/.venv/bin/python"
[ -x "$PY" ] || PY="python3"

"$PY" - "$PROJECT_DIR" << 'PYEOF'
import os
import signal
import sys
import time

project_dir = sys.argv[1]
sys.path.insert(0, project_dir)

pid_files = [
    "/tmp/exo_daemon.pid",
    "/tmp/exo_worker.pid",
    os.path.join(project_dir, "data", ".exo_daemon.pid"),
    os.path.join(project_dir, "data", ".exo_worker.pid"),
]
try:
    from xworlds import config
    for attr in ("PID_WORKER", "LOCAL_PID_WORKER", "PID_DAEMON", "LOCAL_PID_DAEMON"):
        p = getattr(config, attr, None)
        if p and p not in pid_files:
            pid_files.append(p)
except Exception:
    pass


def is_alive(pid):
    if pid <= 1:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        with open(f"/proc/{pid}/stat", "r", encoding="utf-8", errors="ignore") as f:
            parts = f.read().rsplit(")", 1)[-1].split()
            if parts and parts[0] in ("Z", "X"):
                return False
    except OSError:
        pass
    return True


def cleanup_pid_files():
    for pf in pid_files:
        try:
            os.unlink(pf)
        except OSError:
            pass


me = {os.getpid(), os.getppid()}
targets = []
target_scripts = ("exo_worker.py", "exo_daemon.py")

for pf in pid_files:
    try:
        with open(pf, "r", encoding="utf-8") as f:
            pid = int(f.read().strip())
        if pid > 1 and pid not in me and pid not in targets and is_alive(pid):
            targets.append(pid)
    except Exception:
        pass

for entry in os.listdir("/proc"):
    if not entry.isdigit():
        continue
    pid = int(entry)
    if pid <= 1 or pid in me or pid in targets:
        continue
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            raw = f.read().decode("utf-8", errors="ignore")
        parts = [part for part in raw.split("\x00") if part]
        if any(os.path.basename(part) in target_scripts for part in parts):
            if is_alive(pid):
                targets.append(pid)
    except OSError:
        pass

if not targets:
    cleanup_pid_files()
    print("XWorlds daemon is not running.")
    sys.exit(0)

for pid in targets:
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass

deadline = time.monotonic() + 3.0
while time.monotonic() < deadline:
    if not any(is_alive(p) for p in targets):
        break
    time.sleep(0.15)

for pid in targets:
    if is_alive(pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass

cleanup_pid_files()
print(f"XWorlds daemon stopped ({len(targets)} process(es) terminated).")
PYEOF
EXONDEOF
chmod 0755 "${BIN_DIR}/exoend"

# Idempotently ensure low-RAM environment exports exist in ~/.bashrc and ~/.profile
MARKER_BEGIN="# >>> XWorlds low-RAM environment >>>"
MARKER_END="# <<< XWorlds low-RAM environment <<<"
VENV_PATH_LINE="export PATH=\"${REPO_DIR}/.venv/bin:\$HOME/.local/bin:/usr/local/bin:\$PATH\""

REQUIRED_EXPORTS=(
    "$VENV_PATH_LINE"
    "export OMP_NUM_THREADS=1"
    "export OPENBLAS_NUM_THREADS=1"
    "export MKL_NUM_THREADS=1"
    "export NUMEXPR_NUM_THREADS=1"
    "export MPLBACKEND=Agg"
)

ensure_profile_exports() {
    local rc_file="$1"
    touch "$rc_file"

    if grep -Fq "$MARKER_BEGIN" "$rc_file"; then
        return 0
    fi

    local missing=()
    local line
    for line in "${REQUIRED_EXPORTS[@]}"; do
        if ! grep -Fqx "$line" "$rc_file"; then
            missing+=("$line")
        fi
    done

    if [ "${#missing[@]}" -eq 0 ]; then
        return 0
    fi

    {
        echo ""
        echo "$MARKER_BEGIN"
        for line in "${missing[@]}"; do
            echo "$line"
        done
        echo "$MARKER_END"
    } >> "$rc_file"
}

ensure_profile_exports "${HOME}/.bashrc"
ensure_profile_exports "${HOME}/.profile"

echo "Installed ${BIN_DIR}/exo, ${BIN_DIR}/exoend, and verified low-RAM shell exports."
