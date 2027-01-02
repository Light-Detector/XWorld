# =====================================================================
# FILE: exo_daemon.py
# WHAT IT IS: Standard library HTTP server and background daemon manager
# WHAT IT DOES: Serves dashboard UI, REST APIs, offline reports, and ZIP bundles
# HOW IT HELPS: Runs lightweight web control center without scientific library RAM
# =====================================================================

import os
import sys
import json
import time
import signal
import secrets
import threading
import io
import zipfile
import csv
import base64
import html
import shutil
import datetime
import subprocess
from concurrent.futures import ThreadPoolExecutor
from http.server import HTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse, parse_qs, unquote

# Base project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from xworlds import config, catalog_index, vetting

# Data and catalog paths
CANDIDATES_CSV = config.CANDIDATES_CSV
CANDIDATES_BACKUP_CSV = os.path.join(config.DATA_DIR, "candidates_backup.csv")
STATE_JSON = config.STATE_JSON
ECSV_FILE = config.CANDIDATES_ECSV
INDEX_HTML = config.INDEX_HTML
LOG_FILE = config.LOG_FILE
WORKER_TELEMETRY_LOG = os.path.join(config.DATA_DIR, "worker_telemetry.log")
CATALOG_CACHE_FILE = os.path.join(config.DATA_DIR, "catalog_index.json")
SCAN_PROGRESS_JSON = config.SCAN_PROGRESS_JSON
TOI_CACHE_CSV = config.TOI_CACHE_CSV
MICROLENSING_META_JSON = os.path.join(config.DATA_DIR, "microlensing_meta.json")
_DEFAULT_MICROLENSING_META_JSON = MICROLENSING_META_JSON

# Process management PID and token paths
PID_DAEMON = config.PID_DAEMON
LOCAL_PID_DAEMON = config.LOCAL_PID_DAEMON
PID_WORKER = config.PID_WORKER
LOCAL_PID_WORKER = config.LOCAL_PID_WORKER
AUTH_TOKEN_FILE = os.path.join(config.DATA_DIR, ".exo_daemon.token")

_CUSTOM_DATA_DIR = os.environ.get("EXO_DATA_DIR", "").strip()
if len(_CUSTOM_DATA_DIR) > 0:
    _ACTIVE_DATA_DIR = os.path.abspath(_CUSTOM_DATA_DIR)
    os.makedirs(_ACTIVE_DATA_DIR, exist_ok=True)
    CANDIDATES_CSV = os.path.join(_ACTIVE_DATA_DIR, "candidates.csv")
    CANDIDATES_BACKUP_CSV = os.path.join(_ACTIVE_DATA_DIR, "candidates_backup.csv")
    STATE_JSON = os.path.join(_ACTIVE_DATA_DIR, "state.json")
    ECSV_FILE = os.path.join(_ACTIVE_DATA_DIR, "candidates_scientific.ecsv")
    LOG_FILE = os.path.join(_ACTIVE_DATA_DIR, "pipeline.log")
    WORKER_TELEMETRY_LOG = os.path.join(_ACTIVE_DATA_DIR, "worker_telemetry.log")
    CATALOG_CACHE_FILE = os.path.join(_ACTIVE_DATA_DIR, "catalog_index.json")
    SCAN_PROGRESS_JSON = os.path.join(_ACTIVE_DATA_DIR, "scan_progress.json")
    TOI_CACHE_CSV = os.path.join(_ACTIVE_DATA_DIR, "toi_cache.csv")
    MICROLENSING_META_JSON = os.path.join(_ACTIVE_DATA_DIR, "microlensing_meta.json")
    PID_DAEMON = os.path.join(_ACTIVE_DATA_DIR, "tmp_exo_daemon.pid")
    LOCAL_PID_DAEMON = os.path.join(_ACTIVE_DATA_DIR, ".exo_daemon.pid")
    PID_WORKER = os.path.join(_ACTIVE_DATA_DIR, "tmp_exo_worker.pid")
    LOCAL_PID_WORKER = os.path.join(_ACTIVE_DATA_DIR, ".exo_worker.pid")
    AUTH_TOKEN_FILE = os.path.join(_ACTIVE_DATA_DIR, ".exo_daemon.token")

_ACTIVE_WORKER_PROCS = []
LAST_ACTIVITY_TIME = time.monotonic()
_ACTIVITY_LOCK = threading.Lock()
_SHUTDOWN_LOCK = threading.Lock()
_IDLE_WATCHDOG_CHECK_SEC = 10.0
_IDLE_TIMEOUT_OVERRIDE = None


# ---------------------------------------------------------------------
# NAME: Active Worker Process State Check
# FORMULA: active = (status == "running") and is_pid_alive(pid)
# WHAT IT DOES: Checks whether a worker process PID is currently running
# HOW IT HELPS: Prevents concurrent worker scans from corrupting catalogs
# QUANTITIES:
#   pid_val : Candidate process identifier value (int or None)
#   alive   : True when process exists and is not a zombie (boolean)
# ---------------------------------------------------------------------
def is_pid_alive(pid_val):
    if pid_val is None or isinstance(pid_val, bool):
        return False
    try:
        pid_int = int(pid_val)
    except Exception:
        return False
    if pid_int <= 1:
        return False

    try:
        os.kill(pid_int, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False

    stat_path = "/proc/" + str(pid_int) + "/stat"
    if os.path.exists(stat_path):
        try:
            f_st = open(stat_path, "r", encoding="utf-8", errors="replace")
            stat_txt = f_st.read()
            f_st.close()
            rp_idx = stat_txt.rfind(")")
            if rp_idx >= 0:
                rest = stat_txt[(rp_idx + 1):].strip()
                if len(rest) > 0 and rest[0] in ("Z", "X"):
                    return False
        except Exception:
            pass

    return True


def _reap_finished_workers():
    kept = []
    for proc_obj in _ACTIVE_WORKER_PROCS:
        try:
            if proc_obj.poll() is None:
                kept.append(proc_obj)
        except Exception:
            pass
    _ACTIVE_WORKER_PROCS[:] = kept


# ---------------------------------------------------------------------
# NAME: Worker Telemetry Log Path Resolver
# FORMULA: paths = [WORKER_TELEMETRY_LOG, LOG_FILE]
# WHAT IT DOES: Resolves telemetry log file paths with test directory isolation
# HOW IT HELPS: Keeps watchdog warnings in the active log without test leaks
# QUANTITIES:
#   targets : Deduplicated telemetry file path list (list of strings)
# ---------------------------------------------------------------------
def _resolve_worker_telemetry_log_paths():
    default_telem = os.path.abspath(os.path.join(config.DATA_DIR, "worker_telemetry.log"))
    cur_telem = os.path.abspath(WORKER_TELEMETRY_LOG)
    cur_state = os.path.abspath(STATE_JSON)
    default_state = os.path.abspath(config.STATE_JSON)
    targets = []
    if cur_state != default_state:
        if cur_telem != default_telem:
            targets.append(cur_telem)
        else:
            state_dir = os.path.dirname(cur_state)
            targets.append(os.path.join(state_dir, "worker_telemetry.log"))
        cur_log = os.path.abspath(LOG_FILE)
        default_log = os.path.abspath(config.LOG_FILE)
        if cur_log != default_log and cur_log not in targets:
            targets.append(cur_log)
    else:
        targets.append(cur_telem)
        if LOG_FILE and len(str(LOG_FILE).strip()) > 0:
            cur_log = os.path.abspath(LOG_FILE)
            if cur_log not in targets:
                targets.append(cur_log)
    return targets


# ---------------------------------------------------------------------
# NAME: Dead Worker Telemetry Warning Writer
# FORMULA: append("[HH:MM:SS IST] Warning: Worker process exited unexpectedly; state reset to idle.")
# WHAT IT DOES: Appends an IST warning line when a crashed worker PID resets
# HOW IT HELPS: Explains automatic idle recovery in the dashboard telemetry log
# QUANTITIES:
#   warn_line : Formatted IST warning log string (string)
# ---------------------------------------------------------------------
def _append_watchdog_warning():
    ist_tz = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    now_ist = datetime.datetime.now(ist_tz)
    warn_line = (
        "["
        + now_ist.strftime("%H:%M:%S IST")
        + "] Warning: Worker process exited unexpectedly; state reset to idle.\n"
    )
    for out_path in _resolve_worker_telemetry_log_paths():
        try:
            parent_dir = os.path.dirname(out_path)
            if len(parent_dir) > 0:
                os.makedirs(parent_dir, exist_ok=True)
            f_out = open(out_path, "a", encoding="utf-8")
            f_out.write(warn_line)
            f_out.flush()
            f_out.close()
        except Exception:
            pass


# ---------------------------------------------------------------------
# NAME: Live Dead-PID Worker State Reconciler
# FORMULA: if status == "running" and not is_pid_alive(pid): status = "idle"
# WHAT IT DOES: Checks active worker PID liveness and resets stale running state
# HOW IT HELPS: Prevents ghost running state when a worker dies unexpectedly
# QUANTITIES:
#   st           : Synchronized state dictionary with worker_alive (dict)
#   worker_alive : True when worker status is running and PID is alive (bool)
# ---------------------------------------------------------------------
def _reconcile_worker_state():
    _reap_finished_workers()
    st = load_synchronized_state()
    raw_status = str(st.get("status", "")).strip()
    pid_val = st.get("pid")
    worker_alive = False
    if raw_status == "running" and pid_val is not None and (not isinstance(pid_val, bool)):
        worker_alive = is_pid_alive(pid_val)
        if not worker_alive:
            st["status"] = "idle"
            st["pid"] = None
            st["current_target"] = "none"
            st["last_update"] = get_ist_iso_timestamp()
            state_dir = os.path.dirname(os.path.abspath(STATE_JSON))
            if len(state_dir) > 0:
                os.makedirs(state_dir, exist_ok=True)
            tmp_path = STATE_JSON + ".watchdog.tmp"
            f_out = open(tmp_path, "w", encoding="utf-8")
            json.dump(st, f_out, indent=2)
            f_out.close()
            os.replace(tmp_path, STATE_JSON)
            _append_watchdog_warning()

    is_running_now = str(st.get("status", "")).strip() == "running"
    st["worker_alive"] = bool(is_running_now and worker_alive)
    return st


def is_worker_scan_active():
    st = _reconcile_worker_state()
    if str(st.get("status", "")).strip() != "running":
        return False
    return bool(st.get("worker_alive", False))


# ---------------------------------------------------------------------
# NAME: Daemon Activity Timestamp Helpers
# FORMULA: elapsed = time.monotonic() - LAST_ACTIVITY_TIME
# WHAT IT DOES: Updates and reads the latest HTTP request monotonic timestamp
# HOW IT HELPS: Tracks idle duration accurately without system clock jumps
# QUANTITIES:
#   LAST_ACTIVITY_TIME : Monotonic timestamp of latest HTTP request (seconds)
# ---------------------------------------------------------------------
def touch_activity_timestamp():
    global LAST_ACTIVITY_TIME
    with _ACTIVITY_LOCK:
        LAST_ACTIVITY_TIME = time.monotonic()


def get_last_activity_time():
    with _ACTIVITY_LOCK:
        return LAST_ACTIVITY_TIME


# ---------------------------------------------------------------------
# NAME: Idle Timeout CLI and Environment Reader
# FORMULA: timeout_sec = cli(--idle-timeout) or XWORLDS_IDLE_TIMEOUT or EXO_IDLE_TIMEOUT_SEC or 0
# WHAT IT DOES: Parses idle shutdown timeout from CLI flags or env vars
# HOW IT HELPS: Disables idle exit by default (0) while keeping opt-in timeouts
# QUANTITIES:
#   timeout_val : Configured idle timeout in seconds, 0.0 when disabled (float)
# ---------------------------------------------------------------------
def _parse_timeout_value(raw_val):
    if raw_val is None or isinstance(raw_val, bool):
        return None
    clean_val = str(raw_val).strip()
    if len(clean_val) == 0:
        return None
    try:
        timeout_val = float(clean_val)
    except Exception:
        return None
    if not _is_finite_float(timeout_val):
        return None
    if timeout_val <= 0.0:
        return 0.0
    return timeout_val


def parse_cli_idle_timeout(argv=None):
    args = argv
    if args is None:
        args = sys.argv[1:]
    idx = 0
    result = None
    while idx < len(args):
        tok = str(args[idx])
        if tok == "--idle-timeout" and (idx + 1) < len(args):
            parsed = _parse_timeout_value(args[idx + 1])
            if parsed is not None:
                result = parsed
            idx = idx + 2
            continue
        if tok.startswith("--idle-timeout="):
            raw_part = tok[len("--idle-timeout="):]
            parsed = _parse_timeout_value(raw_part)
            if parsed is not None:
                result = parsed
        idx = idx + 1
    return result


def get_idle_timeout_seconds():
    if _IDLE_TIMEOUT_OVERRIDE is not None:
        if _IDLE_TIMEOUT_OVERRIDE <= 0.0:
            return 0.0
        return float(_IDLE_TIMEOUT_OVERRIDE)
    for env_name in ("XWORLDS_IDLE_TIMEOUT", "EXO_IDLE_TIMEOUT_SEC"):
        raw_val = os.environ.get(env_name, "").strip()
        if len(raw_val) > 0:
            parsed = _parse_timeout_value(raw_val)
            if parsed is not None:
                return parsed
    return 0.0


# ---------------------------------------------------------------------
# NAME: Daemon Port Environment Reader
# FORMULA: port = int(EXO_PORT or 8080)
# WHAT IT DOES: Parses TCP port from EXO_PORT with fallback to 8080
# HOW IT HELPS: Keeps port 8080 in production and isolates test processes
# QUANTITIES:
#   port_val : Validated local TCP port integer (integer)
# ---------------------------------------------------------------------
def get_daemon_port():
    raw_port = os.environ.get("EXO_PORT", "8080").strip()
    if len(raw_port) == 0:
        return 8080
    try:
        port_val = int(raw_port)
    except Exception:
        return 8080
    if port_val < 1 or port_val > 65535:
        return 8080
    return port_val


# ---------------------------------------------------------------------
# NAME: Daemon Event Log Writer
# FORMULA: log_line = "[HH:MM:SS IST] " + message
# WHAT IT DOES: Writes an IST event line to stderr and active daemon logs
# HOW IT HELPS: Records watchdog shutdowns in /tmp/exo_daemon.log and test logs
# QUANTITIES:
#   message : Plain text event string (string)
# ---------------------------------------------------------------------
def log_daemon_message(message):
    ist_tz = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    now_ist = datetime.datetime.now(ist_tz)
    log_line = "[" + now_ist.strftime("%H:%M:%S IST") + "] " + str(message)
    try:
        sys.stderr.write(log_line + "\n")
        sys.stderr.flush()
    except Exception:
        pass
    base_abs = os.path.abspath(BASE_DIR)
    base_mounted = os.path.isdir(base_abs)
    for out_path in _resolve_worker_telemetry_log_paths():
        try:
            abs_out = os.path.abspath(out_path)
            if (not base_mounted) and (abs_out == base_abs or abs_out.startswith(base_abs + os.sep)):
                continue
            parent_dir = os.path.dirname(abs_out)
            if len(parent_dir) > 0:
                os.makedirs(parent_dir, exist_ok=True)
            f_out = open(abs_out, "a", encoding="utf-8")
            f_out.write(log_line + "\n")
            f_out.flush()
            f_out.close()
        except Exception:
            pass


# ---------------------------------------------------------------------
# NAME: Daemon PID File Cleanup Helper
# FORMULA: unlink(PID_DAEMON), unlink(LOCAL_PID_DAEMON)
# WHAT IT DOES: Removes active daemon PID files safely on shutdown
# HOW IT HELPS: Prevents stale PID references after idle or API shutdown
# QUANTITIES:
#   pf : Daemon PID file path (string)
# ---------------------------------------------------------------------
def remove_daemon_pid_files():
    for pf in (PID_DAEMON, LOCAL_PID_DAEMON):
        if os.path.exists(pf):
            try:
                os.unlink(pf)
            except Exception:
                pass


# ---------------------------------------------------------------------
# NAME: Active Worker Guard Check
# FORMULA: active = is_worker_scan_active() or live_proc or live_worker_pid
# WHAT IT DOES: Checks whether any exo_worker.py scan process is alive
# HOW IT HELPS: Prevents idle watchdog from stopping an active science scan
# QUANTITIES:
#   active : True when a worker scan is currently running (boolean)
# ---------------------------------------------------------------------
def has_active_worker():
    if is_worker_scan_active():
        return True
    _reap_finished_workers()
    if len(_ACTIVE_WORKER_PROCS) > 0:
        return True
    for pf in (PID_WORKER, LOCAL_PID_WORKER):
        if os.path.exists(pf):
            try:
                f_p = open(pf, "r", encoding="utf-8")
                raw_val = f_p.read().strip()
                f_p.close()
                if is_pid_alive(raw_val):
                    return True
            except Exception:
                pass
    return False


# ---------------------------------------------------------------------
# NAME: Worker Process Stop Helper
# FORMULA: terminate(worker_procs + worker_pids) + save_state(idle)
# WHAT IT DOES: Stops active worker scan processes and resets state to idle
# HOW IT HELPS: Shares clean worker termination across stop_scan and shutdown
# QUANTITIES:
#   killed_count : Number of worker processes signaled (integer)
# ---------------------------------------------------------------------
def stop_active_worker_processes():
    killed_count = 0
    cur_daemon_pid = os.getpid()
    signaled_pids = []

    for proc_obj in list(_ACTIVE_WORKER_PROCS):
        try:
            if proc_obj.poll() is None:
                proc_obj.terminate()
                try:
                    proc_obj.wait(timeout=2.0)
                except Exception:
                    proc_obj.kill()
                    proc_obj.wait(timeout=1.0)
                killed_count = (killed_count + 1)
                proc_pid = getattr(proc_obj, "pid", None)
                if isinstance(proc_pid, int):
                    signaled_pids.append(proc_pid)
        except Exception:
            pass

    _reap_finished_workers()

    pids_to_stop = []
    for pf in (PID_WORKER, LOCAL_PID_WORKER):
        if os.path.exists(pf):
            try:
                f_p = open(pf, "r", encoding="utf-8")
                val = int(f_p.read().strip())
                f_p.close()
                if val > 1 and val not in pids_to_stop:
                    pids_to_stop.append(val)
                os.unlink(pf)
            except Exception:
                pass

    st = load_synchronized_state()
    state_pid = st.get("pid")
    if isinstance(state_pid, int) and state_pid > 1 and state_pid not in pids_to_stop:
        pids_to_stop.append(state_pid)

    for wpid in pids_to_stop:
        if wpid != cur_daemon_pid and wpid not in signaled_pids:
            if is_pid_alive(wpid):
                try:
                    os.kill(wpid, signal.SIGTERM)
                    killed_count = (killed_count + 1)
                except Exception:
                    pass

    save_state_updates({"status": "idle", "pid": None, "current_target": "none"})
    return killed_count


# ---------------------------------------------------------------------
# NAME: Deferred Server Shutdown Callback
# FORMULA: remove_daemon_pid_files() + httpd.shutdown()
# WHAT IT DOES: Cleans PID files and shuts down HTTPServer from timer thread
# HOW IT HELPS: Lets POST /api/shutdown finish its HTTP 200 write cleanly
# QUANTITIES:
#   httpd : Active HTTPServer instance
# ---------------------------------------------------------------------
def trigger_server_shutdown(httpd):
    with _SHUTDOWN_LOCK:
        remove_daemon_pid_files()
    if httpd is not None:
        try:
            httpd.shutdown()
        except Exception:
            pass


# ---------------------------------------------------------------------
# NAME: Idle Shutdown Watchdog Starter
# FORMULA: idle_elapsed >= EXO_IDLE_TIMEOUT_SEC and not worker_alive
# WHAT IT DOES: Runs a daemon thread that shuts down idle servers cleanly
# HOW IT HELPS: Frees PRoot RAM automatically when XWorlds is inactive
# QUANTITIES:
#   httpd      : Active HTTPServer instance
#   stop_event : Threading event to cancel watchdog on shutdown (Event or None)
# ---------------------------------------------------------------------
def start_idle_watchdog(httpd, idle_timeout=None):
    if idle_timeout is not None:
        parsed_explicit = _parse_timeout_value(idle_timeout)
        if parsed_explicit is None:
            idle_timeout_sec = 0.0
        else:
            idle_timeout_sec = parsed_explicit
    else:
        idle_timeout_sec = get_idle_timeout_seconds()
    if idle_timeout_sec <= 0.0:
        return None

    stop_event = threading.Event()
    base_dir_existed = os.path.isdir(BASE_DIR)
    if idle_timeout_sec >= _IDLE_WATCHDOG_CHECK_SEC:
        poll_sec = _IDLE_WATCHDOG_CHECK_SEC
    else:
        poll_sec = max(0.25, idle_timeout_sec / 2.0)

    def _watchdog_loop():
        while not stop_event.is_set():
            if stop_event.wait(poll_sec):
                return
            # Stop orphaned daemon outside PRoot if project directory vanished.
            if base_dir_existed and (not os.path.isdir(BASE_DIR)):
                with _SHUTDOWN_LOCK:
                    if stop_event.is_set():
                        return
                    log_daemon_message("Project directory vanished; shutting down orphaned exo_daemon.")
                    remove_daemon_pid_files()
                    stop_event.set()
                try:
                    httpd.shutdown()
                except Exception:
                    pass
                return
            if idle_timeout is not None:
                current_timeout = idle_timeout_sec
            else:
                current_timeout = get_idle_timeout_seconds()
            if current_timeout <= 0.0:
                return
            if has_active_worker():
                touch_activity_timestamp()
                continue
            elapsed = (time.monotonic() - get_last_activity_time())
            if elapsed >= current_timeout:
                with _SHUTDOWN_LOCK:
                    if stop_event.is_set():
                        return
                    log_daemon_message("Idle timeout reached; shutting down exo_daemon.")
                    remove_daemon_pid_files()
                    stop_event.set()
                try:
                    httpd.shutdown()
                except Exception:
                    pass
                return

    watchdog_thread = threading.Thread(target=_watchdog_loop, daemon=True)
    watchdog_thread.start()
    return stop_event


# ---------------------------------------------------------------------
# NAME: Indian Standard Time ISO String Builder
# FORMULA: ist_now = utc_now + timedelta(hours=5, minutes=30)
# WHAT IT DOES: Returns current Indian Standard Time timestamp string
# HOW IT HELPS: Keeps state.json timestamps strictly consistent in +05:30 IST
# QUANTITIES:
#   iso_ist : ISO-8601 IST datetime string (string)
# ---------------------------------------------------------------------
def get_ist_iso_timestamp():
    # Step 1: Compute UTC+05:30 offset cleanly with standard library
    ist_tz = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    now_ist = datetime.datetime.now(ist_tz)
    iso_ist = now_ist.strftime("%Y-%m-%dT%H:%M:%S+05:30")
    return iso_ist


# ---------------------------------------------------------------------
# NAME: Security Authentication Token Management
# FORMULA: token = secrets.token_hex(16)
# WHAT IT DOES: Reads existing token from disk or creates a new 16-byte token
# HOW IT HELPS: Secures administrative shutdown endpoint access
# QUANTITIES:
#   token : Hexadecimal authentication token string (string)
# ---------------------------------------------------------------------
def get_or_create_token():
    # Step 1: Return existing token when present
    if os.path.exists(AUTH_TOKEN_FILE):
        try:
            f = open(AUTH_TOKEN_FILE, "r")
            token = f.read().strip()
            f.close()
            if len(token) > 0:
                return token
        except Exception:
            pass

    # Step 2: Generate new token and restrict file permissions
    token = secrets.token_hex(16)
    try:
        f = open(AUTH_TOKEN_FILE, "w")
        f.write(token)
        f.close()
        os.chmod(AUTH_TOKEN_FILE, 0o600)
    except Exception:
        pass

    return token


# ---------------------------------------------------------------------
# NAME: Stale Daemon Process Cleanup
# FORMULA: kill(old_pid, SIGTERM)
# WHAT IT DOES: Terminates older daemon instances before binding port 8080
# HOW IT HELPS: Prevents address-in-use conflicts during daemon startup
# QUANTITIES:
#   pf      : PID file path (string)
#   old_pid : Integer PID of previous instance (integer)
# ---------------------------------------------------------------------
def stop_previous_daemon_instances():
    # Step 1: Scan both /tmp and local data PID files
    pid_files = [PID_DAEMON, LOCAL_PID_DAEMON]
    cur_pid = os.getpid()

    for pf in pid_files:
        if os.path.exists(pf):
            try:
                f = open(pf, "r")
                raw_pid = f.read().strip()
                f.close()
                if raw_pid:
                    old_pid = int(raw_pid)
                    if old_pid > 1 and old_pid != cur_pid:
                        os.kill(old_pid, signal.SIGTERM)
                        time.sleep(0.2)
                        os.kill(old_pid, signal.SIGKILL)
            except Exception:
                pass


# ---------------------------------------------------------------------
# NAME: Candidate CSV Standard Parser
# FORMULA: records = parse(candidates.csv)
# WHAT IT DOES: Parses candidates.csv into normalized 26-field dictionaries
# HOW IT HELPS: Unifies JSON API, offline HTML report, and ZIP index generation
# QUANTITIES:
#   records : List of normalized candidate dictionaries (list)
# ---------------------------------------------------------------------
def _resolve_active_microlensing_meta_path():
    if MICROLENSING_META_JSON != _DEFAULT_MICROLENSING_META_JSON:
        return MICROLENSING_META_JSON
    if CANDIDATES_CSV != config.CANDIDATES_CSV:
        return os.path.join(os.path.dirname(os.path.abspath(CANDIDATES_CSV)), "microlensing_meta.json")
    return MICROLENSING_META_JSON


def parse_candidates_dicts():
    # Step 1: Return empty list if catalog file is missing
    if not os.path.exists(CANDIDATES_CSV):
        return []

    records = []
    seen_targets = []
    f_in = open(CANDIDATES_CSV, "r", newline="", encoding="utf-8")
    reader = csv.reader(f_in)
    is_header = True

    for row in reader:
        if is_header and len(row) > 0 and row[0] == "target":
            is_header = False
            continue
        is_header = False
        if len(row) == 0:
            continue

        # Step 2: Normalize 26, 22, 17, 11, and 9-column rows uniformly
        n_cols = len(row)
        if n_cols >= 22:
            rcomp_s = row[17].strip()
            if len(rcomp_s) == 0:
                rcomp_s = "0.0"
            secsnr_s = row[18].strip()
            if len(secsnr_s) == 0:
                secsnr_s = "0.0"
            centsig_s = row[19].strip()
            if len(centsig_s) == 0:
                centsig_s = "0.0"
            simbad_s = row[20].strip()
            if len(simbad_s) == 0:
                simbad_s = "none"
            vsx_s = row[21].strip()
            if len(vsx_s) == 0:
                vsx_s = "none"
            if n_cols >= 26:
                exofop_s = row[22].strip()
                if len(exofop_s) == 0:
                    exofop_s = "none"
                msec_s = row[23].strip()
                if len(msec_s) == 0:
                    msec_s = "none"
                xsec_raw = row[24].strip()
                try:
                    xsec_s = str(int(float(xsec_raw)))
                except Exception:
                    xsec_s = "0"
                hlsp_s = row[25].strip()
                if len(hlsp_s) == 0:
                    hlsp_s = "none"
            else:
                exofop_s = "none"
                msec_s = "none"
                xsec_s = "0"
                hlsp_s = "none"
            teff_clean = str(row[11]).strip()
            if vetting.sanitize_teff_k(teff_clean) <= 0.0:
                teff_clean = "0.0"
            rstar_clean = str(row[12]).strip()
            if vetting.sanitize_stellar_radius(rstar_clean) <= 0.0:
                rstar_clean = "0.0"
            rec = {
                "target": row[0],
                "ra": row[1],
                "dec": row[2],
                "t0_days": row[3],
                "period_days": row[4],
                "depth": row[5],
                "duration_days": row[6],
                "sde": row[7],
                "oe_ratio": row[8],
                "box_sharpness": row[9],
                "mono_snr": row[10],
                "teff_k": teff_clean,
                "rstar_rsun": rstar_clean,
                "scan_mode": row[13],
                "decision": row[14],
                "image_path": row[15],
                "fits_path": row[16],
                "r_comp_rjup": rcomp_s,
                "secondary_snr": secsnr_s,
                "centroid_sigma": centsig_s,
                "simbad_type": simbad_s,
                "vsx_type": vsx_s,
                "exofop_status": exofop_s,
                "multisector_status": msec_s,
                "extra_sectors_checked": xsec_s,
                "hlsp_source": hlsp_s
            }
        elif n_cols >= 17:
            teff_clean = str(row[11]).strip()
            if vetting.sanitize_teff_k(teff_clean) <= 0.0:
                teff_clean = "0.0"
            rstar_clean = str(row[12]).strip()
            if vetting.sanitize_stellar_radius(rstar_clean) <= 0.0:
                rstar_clean = "0.0"
            rec = {
                "target": row[0],
                "ra": row[1],
                "dec": row[2],
                "t0_days": row[3],
                "period_days": row[4],
                "depth": row[5],
                "duration_days": row[6],
                "sde": row[7],
                "oe_ratio": row[8],
                "box_sharpness": row[9],
                "mono_snr": row[10],
                "teff_k": teff_clean,
                "rstar_rsun": rstar_clean,
                "scan_mode": row[13],
                "decision": row[14],
                "image_path": row[15],
                "fits_path": row[16],
                "r_comp_rjup": "0.0",
                "secondary_snr": "0.0",
                "centroid_sigma": "0.0",
                "simbad_type": "none",
                "vsx_type": "none",
                "exofop_status": "none",
                "multisector_status": "none",
                "extra_sectors_checked": "0",
                "hlsp_source": "none"
            }
        elif n_cols == 11:
            mode_val = "transit"
            if "TOI_" in row[0]:
                mode_val = "sibling"
            elif "ROMAN" in row[0] or "microlensing" in row[8]:
                mode_val = "microlensing"
            elif row[0].startswith("TIC_"):
                mode_val = "sector"

            rec = {
                "target": row[0],
                "ra": row[1],
                "dec": row[2],
                "t0_days": row[3],
                "period_days": row[4],
                "depth": row[5],
                "duration_days": row[6],
                "sde": row[7],
                "oe_ratio": "1.0",
                "box_sharpness": "1.0",
                "mono_snr": "0.0",
                "teff_k": "0.0",
                "rstar_rsun": "0.0",
                "scan_mode": mode_val,
                "decision": row[8],
                "image_path": row[9],
                "fits_path": row[10],
                "r_comp_rjup": "0.0",
                "secondary_snr": "0.0",
                "centroid_sigma": "0.0",
                "simbad_type": "none",
                "vsx_type": "none",
                "exofop_status": "none",
                "multisector_status": "none",
                "extra_sectors_checked": "0",
                "hlsp_source": "none"
            }
        elif n_cols == 9:
            rec = {
                "target": row[0],
                "ra": row[1],
                "dec": row[2],
                "t0_days": row[3],
                "period_days": row[5],
                "depth": row[4],
                "duration_days": "0.0",
                "sde": "0.0",
                "oe_ratio": "1.0",
                "box_sharpness": "1.0",
                "mono_snr": "0.0",
                "teff_k": "0.0",
                "rstar_rsun": "0.0",
                "scan_mode": "legacy",
                "decision": row[6],
                "image_path": row[7],
                "fits_path": row[8],
                "r_comp_rjup": "0.0",
                "secondary_snr": "0.0",
                "centroid_sigma": "0.0",
                "simbad_type": "none",
                "vsx_type": "none",
                "exofop_status": "none",
                "multisector_status": "none",
                "extra_sectors_checked": "0",
                "hlsp_source": "none"
            }
        else:
            continue

        t_key = rec["target"].strip()
        if t_key in seen_targets:
            # Replace older row with newest row in place
            new_list = []
            for old_item in records:
                if old_item["target"].strip() != t_key:
                    new_list.append(old_item)
            records = new_list
        else:
            seen_targets.append(t_key)
        records.append(rec)

    f_in.close()

    meta_map = vetting.load_microlensing_meta_map(_resolve_active_microlensing_meta_path())
    for rec in records:
        t_clean = str(rec.get("target", "")).strip().replace(" ", "_")
        m_entry = meta_map.get(t_clean, {})
        if not isinstance(m_entry, dict):
            m_entry = {}
        raw_corner = str(m_entry.get("corner_path", "")).strip()
        corner_rel = vetting.normalize_export_relpath(raw_corner)
        if len(corner_rel) > 0:
            resolved_c = vetting.resolve_safe_export_file(config.EXPORTS_DIR, corner_rel)
            if len(resolved_c) == 0:
                corner_rel = ""
        if len(corner_rel) == 0:
            img_rel = vetting.normalize_export_relpath(rec.get("image_path", ""))
            if len(img_rel) > 0 and img_rel.lower().endswith(".png"):
                probe_rel = img_rel[:-4] + "_corner.png"
                if len(vetting.resolve_safe_export_file(config.EXPORTS_DIR, probe_rel)) > 0:
                    corner_rel = probe_rel
        rec["corner_path"] = corner_rel
        rec["sampler_used"] = str(m_entry.get("sampler_used", "")).strip()
        rec["logz"] = str(m_entry.get("logz", "")).strip()
        rec["logz_err"] = str(m_entry.get("logz_err", "")).strip()
        rec["reduced_chi2"] = str(m_entry.get("reduced_chi2", "")).strip()
        rec["auto_z"] = str(m_entry.get("auto_z", "")).strip()
        rec["dchi2_pie"] = str(m_entry.get("dchi2_pie", "")).strip()
        rec["pien"] = str(m_entry.get("pien", "")).strip()
        rec["piee"] = str(m_entry.get("piee", "")).strip()
        for phys_str_key in (
            "binary_topology", "u_c", "s_mirror", "s_w", "binary_warning",
            "theta_E_mas", "pi_E", "M_Msun", "D_l_kpc", "r_E_AU", "r_perp_AU",
            "M_p_Mearth", "bs_1l2s_delta_chi2", "short_ffp_decision",
            "short_ffp_rho", "fspl_peak_mag"
        ):
            raw_pv = m_entry.get(phys_str_key, "")
            if raw_pv is None:
                rec[phys_str_key] = ""
            else:
                rec[phys_str_key] = str(raw_pv).strip()
        for phys_bool_key in ("blend_warning", "bs_1l2s_fp", "short_ffp_flag", "short_ffp_is_finite_source"):
            if phys_bool_key in m_entry and m_entry.get(phys_bool_key) is not None:
                rec[phys_bool_key] = bool(m_entry.get(phys_bool_key))
            else:
                rec[phys_bool_key] = None

    return records


def _resolve_permanent_fits_path(raw_rel_path):
    """Validate and resolve a permanent FITS path strictly inside permanent/{ogle,tess,simulated}/."""
    if raw_rel_path is None:
        return "", "", "", "invalid"
    clean = str(raw_rel_path).strip().replace("\\", "/")
    while clean.startswith("/"):
        clean = clean[1:]
    if len(clean) == 0 or ("\x00" in clean):
        return "", "", "", "invalid"
    if clean.startswith("exports/"):
        clean = clean[len("exports/"):]
    if clean.startswith("permanent/"):
        clean = clean[len("permanent/"):]

    parts = clean.split("/")
    for seg in parts:
        if len(seg) == 0 or seg == "." or seg == ".." or (".." in seg):
            return "", "", "", "forbidden"

    if len(parts) != 2:
        return "", "", "", "forbidden"
    cat_name = parts[0]
    file_name = parts[1]
    if cat_name not in config.PERMANENT_SUBDIRS:
        return "", "", "", "forbidden"
    if not file_name.lower().endswith(".fits"):
        return "", "", "", "forbidden"

    perm_root = os.path.realpath(os.path.abspath(os.path.join(config.EXPORTS_DIR, "permanent")))
    cand_abs = os.path.join(perm_root, cat_name, file_name)
    if os.path.islink(cand_abs):
        cand_real_chk = os.path.realpath(cand_abs)
        if not cand_real_chk.startswith(perm_root + os.sep):
            return "", "", "", "forbidden"
    cand_real = os.path.realpath(cand_abs)
    if not cand_real.startswith(perm_root + os.sep):
        return "", "", "", "forbidden"
    if not os.path.isfile(cand_real):
        return cand_real, cat_name, file_name, "not_found"
    return cand_real, cat_name, file_name, "ok"


def list_permanent_fits_files():
    """List saved permanent FITS files grouped by ogle, tess, and simulated categories."""
    perm_dir = os.path.join(config.EXPORTS_DIR, "permanent")
    perm_root = os.path.realpath(os.path.abspath(perm_dir))

    csv_lookup = {}
    for rec in parse_candidates_dicts():
        f_rel = vetting.normalize_export_relpath(rec.get("fits_path", ""))
        if len(f_rel) > 0:
            csv_lookup[f_rel.lower()] = {
                "image_path": vetting.normalize_export_relpath(rec.get("image_path", "")),
                "corner_path": vetting.normalize_export_relpath(rec.get("corner_path", ""))
            }

    grouped = {}
    all_items = []
    for cat in config.PERMANENT_SUBDIRS:
        grouped[cat] = []
        cat_dir = os.path.join(perm_dir, cat)
        if not os.path.isdir(cat_dir):
            continue
        entries = sorted(os.listdir(cat_dir))
        png_map = {}
        for entry in entries:
            if entry.lower().endswith(".png"):
                png_abs = os.path.join(cat_dir, entry)
                if (not os.path.islink(png_abs)) or os.path.realpath(png_abs).startswith(perm_root + os.sep):
                    if os.path.isfile(png_abs):
                        png_map[entry.lower()] = "permanent/" + cat + "/" + entry

        for fname in entries:
            if not fname.lower().endswith(".fits"):
                continue
            abs_f = os.path.join(cat_dir, fname)
            if os.path.islink(abs_f) and (not os.path.realpath(abs_f).startswith(perm_root + os.sep)):
                continue
            if not os.path.realpath(abs_f).startswith(perm_root + os.sep):
                continue
            if not os.path.isfile(abs_f):
                continue

            low_stem = fname.lower()[:-5]
            if low_stem.startswith("hlsp_exo_"):
                stem = low_stem[len("hlsp_exo_"):]
            else:
                stem = low_stem

            img_rel = png_map.get(stem + ".png", "")
            corner_rel = png_map.get(stem + "_corner.png", "")
            dl_rel = "permanent/" + cat + "/" + fname
            if (len(img_rel) == 0 or len(corner_rel) == 0) and (dl_rel.lower() in csv_lookup):
                fb = csv_lookup[dl_rel.lower()]
                if len(img_rel) == 0 and len(fb["image_path"]) > 0:
                    if len(vetting.resolve_safe_export_file(config.EXPORTS_DIR, fb["image_path"])) > 0:
                        img_rel = fb["image_path"]
                if len(corner_rel) == 0 and len(fb["corner_path"]) > 0:
                    if len(vetting.resolve_safe_export_file(config.EXPORTS_DIR, fb["corner_path"])) > 0:
                        corner_rel = fb["corner_path"]

            size_kb = round(float(os.path.getsize(abs_f)) / 1024.0, 2)
            item_obj = {
                "rel_path": cat + "/" + fname,
                "download_path": dl_rel,
                "filename": fname,
                "category": cat,
                "size_kb": size_kb,
                "image_path": img_rel,
                "corner_path": corner_rel
            }
            grouped[cat].append(item_obj)
            all_items.append(item_obj)

    return {
        "categories": grouped,
        "ogle": grouped.get("ogle", []),
        "tess": grouped.get("tess", []),
        "roman": grouped.get("roman", []),
        "simulated": grouped.get("simulated", []),
        "items": all_items,
        "total": len(all_items)
    }


# ---------------------------------------------------------------------
# NAME: Runtime State Dictionary Loader
# FORMULA: st["candidates_count"] = len(parse_candidates_dicts())
# WHAT IT DOES: Reads state.json and keeps candidates_count synchronized
# HOW IT HELPS: Ensures dashboard status and unique catalog counts always match
# QUANTITIES:
#   st : Validated pipeline state dictionary (dict)
# ---------------------------------------------------------------------
def load_synchronized_state():
    # Step 1: Load existing JSON file or build default idle state
    st = {}
    if os.path.exists(STATE_JSON):
        try:
            f = open(STATE_JSON, "r", encoding="utf-8")
            st = json.load(f)
            f.close()
        except Exception:
            st = {}

    # Step 2: Populate required default keys cleanly
    if "project" not in st:
        st["project"] = config.PROJECT_NAME
    if "status" not in st:
        st["status"] = "idle"
    if "mode" not in st:
        st["mode"] = "sibling"
    if "current_target" not in st:
        st["current_target"] = "none"
    if "sector" not in st:
        st["sector"] = 108
    if "offset" not in st:
        st["offset"] = 0
    if "targets" not in st:
        st["targets"] = 15
    if "custom_url" not in st:
        st["custom_url"] = ""
    if "offline" not in st:
        st["offline"] = False
    if "active_url" not in st:
        st["active_url"] = ""
    if "dataset_url" not in st:
        st["dataset_url"] = ""
    if "dataset_source" not in st:
        st["dataset_source"] = ""
    if "dataset_label" not in st:
        st["dataset_label"] = ""
    if "order" not in st:
        st["order"] = "reverse"
    if "skip_scanned" not in st:
        st["skip_scanned"] = True
    if "candidate_type" not in st or str(st.get("candidate_type", "")).strip().lower() not in ("ogle", "tess", "simulated"):
        st["candidate_type"] = "ogle"
    if "roman_mast_status" not in st:
        st["roman_mast_status"] = "idle"
    if "roman_mast_datasets_count" not in st:
        st["roman_mast_datasets_count"] = 0
    if "roman_mast_safe_products_count" not in st:
        st["roman_mast_safe_products_count"] = 0
    if "roman_mast_downloaded_count" not in st:
        st["roman_mast_downloaded_count"] = 0
    if "roman_mast_multivisit_curves" not in st:
        st["roman_mast_multivisit_curves"] = 0
    if "roman_mast_last_query" not in st:
        st["roman_mast_last_query"] = ""
    if "roman_ra" not in st:
        st["roman_ra"] = catalog_index.ROMAN_MAST_DEFAULT_RA
    if "roman_dec" not in st:
        st["roman_dec"] = catalog_index.ROMAN_MAST_DEFAULT_DEC
    if "roman_radius_arcmin" not in st:
        st["roman_radius_arcmin"] = catalog_index.ROMAN_MAST_DEFAULT_RADIUS_ARCMIN
    if "roman_filters" not in st:
        st["roman_filters"] = catalog_index.ROMAN_MAST_DEFAULT_FILTERS
    if "download_roman" not in st:
        st["download_roman"] = True
    if "roman_max_mb" not in st:
        st["roman_max_mb"] = catalog_index.ROMAN_MAST_DEFAULT_MAX_MB
    if "roman_cache_dir" not in st:
        st["roman_cache_dir"] = catalog_index.ROMAN_MAST_DEFAULT_CACHE_DIR
    if "doh_url" not in st:
        st["doh_url"] = ""
    else:
        raw_val = st.get("doh_url", "")
        if raw_val is None:
            raw_doh = ""
        else:
            raw_doh = str(raw_val)
        if not catalog_index.is_valid_doh_url(raw_doh):
            st["doh_url"] = ""
        else:
            st["doh_url"] = raw_doh

    iso_ist = get_ist_iso_timestamp()
    if "last_update" not in st or str(st["last_update"]).endswith("Z"):
        st["last_update"] = iso_ist
    if "last_scan" not in st or str(st["last_scan"]).endswith("Z"):
        st["last_scan"] = st["last_update"]

    if os.path.exists(CANDIDATES_CSV):
        records = parse_candidates_dicts()
        st["candidates_count"] = len(records)
    else:
        try:
            st["candidates_count"] = max(0, int(st.get("candidates_count", 0)))
        except Exception:
            st["candidates_count"] = 0
    st["base_path"] = config.BASE_DIR

    return st


# ---------------------------------------------------------------------
# NAME: Worker Telemetry File Reader
# FORMULA: log_text = read(LOG_FILE) if exists else fallback
# WHAT IT DOES: Reads full worker telemetry log content into a UTF-8 string
# HOW IT HELPS: Supplies complete logs to ZIP bundles, HTML exports, and /api/export_log
# QUANTITIES:
#   log_text : Complete worker telemetry log text (string)
# ---------------------------------------------------------------------
def read_worker_telemetry_text():
    # Step 1: Read active worker log file safely if present on disk
    if LOG_FILE and os.path.exists(LOG_FILE):
        try:
            f_log = open(LOG_FILE, "r", encoding="utf-8", errors="replace")
            log_text = f_log.read()
            f_log.close()
            if len(log_text.strip()) > 0:
                return log_text
        except Exception:
            pass
    return "No worker telemetry recorded yet.\n"


# ---------------------------------------------------------------------
# NAME: Worker Telemetry Log Clear Utility
# FORMULA: truncate(log_file, 0) + write("[HH:MM:SS IST] Telemetry log cleared by user.")
# WHAT IT DOES: Empties worker telemetry log files and writes a single IST marker
# HOW IT HELPS: Clears log noise cleanly without touching science CSV/ECSV/PNG/FITS
# QUANTITIES:
#   clear_line : Single IST confirmation line written to telemetry log (string)
# ---------------------------------------------------------------------
def clear_telemetry_log():
    # Step 1: Build single Indian Standard Time confirmation line
    ist_tz = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    now_ist = datetime.datetime.now(ist_tz)
    clear_line = "[" + now_ist.strftime("%H:%M:%S IST") + "] Telemetry log cleared by user."

    # Step 2: Truncate worker telemetry log files cleanly to empty and write line
    target_paths = []
    for cand_path in (WORKER_TELEMETRY_LOG, LOG_FILE):
        if cand_path and len(str(cand_path).strip()) > 0:
            abs_path = os.path.abspath(str(cand_path).strip())
            if abs_path not in target_paths:
                target_paths.append(abs_path)

    for out_path in target_paths:
        parent_dir = os.path.dirname(out_path)
        if len(parent_dir) > 0:
            os.makedirs(parent_dir, exist_ok=True)
        f_out = open(out_path, "w", encoding="utf-8")
        f_out.write(clear_line + "\n")
        f_out.flush()
        f_out.close()

    return clear_line


# ---------------------------------------------------------------------
# NAME: Export Filename IST Timestamp Slug Builder
# FORMULA: slug = YYYYMMDD_HHMMSS_IST from last_scan or current IST clock
# WHAT IT DOES: Builds deterministic IST timestamp suffixes for file downloads
# HOW IT HELPS: Prevents browser overwrite collisions like results (4).zip
# QUANTITIES:
#   slug : Formatted IST filename timestamp suffix (string)
# ---------------------------------------------------------------------
def build_run_timestamp_slug():
    # Step 1: Resolve IST timezone and read last_scan or last_update timestamp
    ist_tz = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    st = load_synchronized_state()
    raw_ts = str(st.get("last_scan", "")).strip()
    if len(raw_ts) == 0:
        raw_ts = str(st.get("last_update", "")).strip()

    # Step 2: Parse ISO-8601 string and convert to IST YYYYMMDD_HHMMSS_IST
    if len(raw_ts) > 0:
        clean_ts = raw_ts
        if clean_ts.endswith("Z"):
            clean_ts = clean_ts[:-1] + "+00:00"
        if clean_ts.endswith(" IST"):
            clean_ts = clean_ts[:-4].strip() + "+05:30"
        try:
            dt_obj = datetime.datetime.fromisoformat(clean_ts)
            if dt_obj.tzinfo is not None:
                dt_ist = dt_obj.astimezone(ist_tz)
            else:
                dt_ist = dt_obj.replace(tzinfo=ist_tz)
            return dt_ist.strftime("%Y%m%d_%H%M%S_IST")
        except Exception:
            pass

    now_ist = datetime.datetime.now(ist_tz)
    return now_ist.strftime("%Y%m%d_%H%M%S_IST")


# ---------------------------------------------------------------------
# NAME: Runtime State File Updater
# FORMULA: state_json = merge(existing_state, updates)
# WHAT IT DOES: Merges updates into state.json using consistent IST timestamps
# HOW IT HELPS: Saves UI parameters and worker status cleanly from daemon calls
# QUANTITIES:
#   updates : Dictionary of fields to write to state.json (dict)
# ---------------------------------------------------------------------
def save_state_updates(updates):
    # Step 1: Read current state
    st = load_synchronized_state()
    for k, v in updates.items():
        st[k] = v

    st["last_update"] = get_ist_iso_timestamp()

    # Step 2: Persist updated state safely
    f_out = open(STATE_JSON, "w", encoding="utf-8")
    json.dump(st, f_out, indent=2)
    f_out.close()


# ---------------------------------------------------------------------
# NAME: Startup State Reconciler
# FORMULA: if status == "running" and not is_pid_alive(pid): status = "idle"
# WHAT IT DOES: Loads persisted state.json on daemon boot without overwriting prefs
# HOW IT HELPS: Keeps targets, mode, doh_url, and counts intact across restarts
# QUANTITIES:
#   st : Reconciled startup pipeline state dictionary (dict)
# ---------------------------------------------------------------------
def reconcile_startup_state():
    raw_disk_doh = ""
    if os.path.exists(STATE_JSON):
        try:
            f_raw = open(STATE_JSON, "r", encoding="utf-8")
            raw_obj = json.load(f_raw)
            f_raw.close()
            if isinstance(raw_obj, dict):
                raw_disk_val = raw_obj.get("doh_url", "")
                if raw_disk_val is None:
                    raw_disk_doh = ""
                else:
                    raw_disk_doh = str(raw_disk_val)
        except Exception:
            raw_disk_doh = ""

    st = load_synchronized_state()
    changed = (not os.path.exists(STATE_JSON)) or (st.get("doh_url", "") != raw_disk_doh)
    if str(st.get("status", "")).strip() == "running":
        if not is_pid_alive(st.get("pid")):
            st["status"] = "idle"
            st["pid"] = None
            st["current_target"] = "none"
            changed = True

    raw_pref = st.get("doh_url", "")
    if raw_pref is None:
        pref_doh = ""
    else:
        pref_doh = str(raw_pref)
    if not catalog_index.is_valid_doh_url(pref_doh):
        st["doh_url"] = ""
        pref_doh = ""
        changed = True
    elif raw_pref is None:
        st["doh_url"] = ""
        changed = True
    catalog_index.set_preferred_doh_url(pref_doh)

    if changed:
        state_dir = os.path.dirname(os.path.abspath(STATE_JSON))
        if len(state_dir) > 0:
            os.makedirs(state_dir, exist_ok=True)
        tmp_path = STATE_JSON + ".boot.tmp"
        f_out = open(tmp_path, "w", encoding="utf-8")
        json.dump(st, f_out, indent=2)
        f_out.close()
        os.replace(tmp_path, STATE_JSON)

    return st


def _is_finite_float(val):
    return (val == val) and (val != float("inf")) and (val != float("-inf"))


def _parse_optional_bool(raw_val, default_val=False):
    if raw_val is None:
        return bool(default_val)
    if isinstance(raw_val, bool):
        return raw_val
    clean = str(raw_val).strip().lower()
    if len(clean) == 0:
        return bool(default_val)
    if clean in ("1", "true", "yes", "on"):
        return True
    if clean in ("0", "false", "no", "off"):
        return False
    return bool(default_val)


# ---------------------------------------------------------------------
# NAME: Concurrent Release Index Prefetcher
# FORMULA: Executor(max_workers=N).submit(fetch_text_with_doh, url, 5)
# WHAT IT DOES: Probes only the release URLs required for the selected sync mode
# HOW IT HELPS: Keeps Sync Releases fast on mobile and skips local:// modes immediately
# QUANTITIES:
#   sync_mode  : Target discovery mode or "all" (string)
#   prefetched : Dictionary mapping index URL to downloaded text (dict)
# ---------------------------------------------------------------------
def prefetch_sync_catalog_texts(sync_mode="all"):
    eff_mode = catalog_index.normalize_sync_mode(sync_mode)
    if len(eff_mode) == 0:
        eff_mode = "all"

    if eff_mode in catalog_index.LOCAL_ONLY_MODES:
        return {}

    if eff_mode == "sector":
        sync_urls = (catalog_index.SPOC_INDEX_URL,)
    elif eff_mode == "faint":
        sync_urls = (catalog_index.QLP_INDEX_URL, catalog_index.TGLC_INDEX_URL)
    elif eff_mode == "sibling":
        sync_urls = (
            catalog_index.SPOC_INDEX_URL,
            catalog_index.NASA_TAP_TOI_CSV_URL,
            catalog_index.EXOFOP_TOI_CSV_URL
        )
    elif eff_mode == "ogle":
        sync_urls = (catalog_index.OGLE_EWS_URL,)
    else:
        sync_urls = (
            catalog_index.SPOC_INDEX_URL,
            catalog_index.QLP_INDEX_URL,
            catalog_index.TGLC_INDEX_URL,
            catalog_index.OGLE_EWS_URL,
            catalog_index.NASA_TAP_TOI_CSV_URL,
            catalog_index.EXOFOP_TOI_CSV_URL
        )

    if len(sync_urls) == 0:
        return {}

    st = load_synchronized_state()
    pref_doh = str(st.get("doh_url", "")).strip()
    catalog_index.set_preferred_doh_url(pref_doh)

    if eff_mode == "all":
        budget_sec = 10.0
    else:
        budget_sec = 8.0

    max_workers = min(6, max(1, len(sync_urls)))
    prefetched = {}
    executor = ThreadPoolExecutor(max_workers=max_workers)
    try:
        future_map = {}
        for probe_url in sync_urls:
            fut = executor.submit(catalog_index.fetch_text_with_doh, probe_url, 5)
            future_map[probe_url] = fut

        deadline = time.time() + budget_sec
        for probe_url in sync_urls:
            fut = future_map[probe_url]
            rem_s = max(0.2, deadline - time.time())
            try:
                txt_val = fut.result(timeout=rem_s)
                prefetched[probe_url] = str(txt_val)
            except Exception:
                prefetched[probe_url] = ""
    finally:
        executor.shutdown(wait=False)

    any_live = False
    for val in prefetched.values():
        if len(str(val).strip()) > 0:
            any_live = True
            break

    working_doh = str(catalog_index.get_last_working_doh_url()).strip()
    if working_doh != pref_doh:
        if any_live or (len(working_doh) == 0 and len(pref_doh) > 0):
            save_state_updates({"doh_url": working_doh})

    return prefetched


# ---------------------------------------------------------------------
# NAME: Static Offline HTML Discovery Report Generator
# FORMULA: html_doc = static_template + embedded_cards
# WHAT IT DOES: Builds standalone HTML with embedded Base64 plots or ZIP links
# HOW IT HELPS: Eliminates broken fetch calls when opened offline on phone or PC
# QUANTITIES:
#   relative_paths : True for ZIP relative exports/ paths, False for Base64 PNGs
#   html_bytes     : Encoded UTF-8 HTML document bytes (bytes)
# ---------------------------------------------------------------------
def build_offline_report_html(relative_paths=False):
    # Step 1: Load normalized candidates and telemetry text then delegate HTML builder
    records = parse_candidates_dicts()
    gen_time = get_ist_iso_timestamp()
    telemetry_text = read_worker_telemetry_text()
    html_bytes = vetting.build_offline_report_html_from_records(
        records,
        telemetry_text,
        gen_time,
        config.EXPORTS_DIR,
        relative_paths=relative_paths
    )
    return html_bytes


# ---------------------------------------------------------------------
# NAME: In-Memory Results Archive Generator
# FORMULA: total_files = 5 + (2 * len(records))
# WHAT IT DOES: Packages catalogs, state, offline HTML, telemetry log, and exports
# HOW IT HELPS: Ensures unzipped bundles match candidates.csv with zero orphans
# QUANTITIES:
#   buf       : In-memory byte buffer (io.BytesIO)
#   zip_bytes : Compressed zip archive bytes containing 5 + 2*N files (bytes)
# ---------------------------------------------------------------------
def build_dynamic_zip_export():
    buf = io.BytesIO()
    zf = zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED)

    # Step 1: Write cumulative CSV, ECSV, and synchronized state JSON (3 root files)
    files_map = {
        "candidates.csv": CANDIDATES_CSV,
        "state.json": STATE_JSON,
        "candidates_scientific.ecsv": ECSV_FILE,
    }
    for fn, fp in files_map.items():
        if os.path.exists(fp):
            zf.write(fp, arcname=fn)
        else:
            zf.writestr(fn, "# Data file: " + fn + "\n")

    # Step 2: Generate self-contained offline index.html and worker_telemetry.log (4th and 5th root files)
    offline_zip_html = build_offline_report_html(relative_paths=True)
    zf.writestr("index.html", offline_zip_html)
    if LOG_FILE and os.path.exists(LOG_FILE):
        zf.write(LOG_FILE, arcname="worker_telemetry.log")
    else:
        zf.writestr("worker_telemetry.log", read_worker_telemetry_text())

    # Step 3: Add exported PNG/FITS files referenced by candidates.csv (including permanent/ and temp/)
    records = parse_candidates_dicts()
    added_arcs = []
    for rec in records:
        img_rel = vetting.normalize_export_relpath(rec["image_path"])
        fits_rel = vetting.normalize_export_relpath(rec["fits_path"])

        if len(img_rel) > 0:
            img_src = vetting.resolve_safe_export_file(config.EXPORTS_DIR, img_rel)
            img_arc = "exports/" + img_rel
            if len(img_src) > 0 and img_arc not in added_arcs:
                zf.write(img_src, arcname=img_arc)
                added_arcs.append(img_arc)

        if len(fits_rel) > 0:
            fits_src = vetting.resolve_safe_export_file(config.EXPORTS_DIR, fits_rel)
            fits_arc = "exports/" + fits_rel
            if len(fits_src) > 0 and fits_arc not in added_arcs:
                zf.write(fits_src, arcname=fits_arc)
                added_arcs.append(fits_arc)

        corner_rel = vetting.normalize_export_relpath(rec.get("corner_path", ""))
        if len(corner_rel) > 0:
            corner_src = vetting.resolve_safe_export_file(config.EXPORTS_DIR, corner_rel)
            corner_arc = "exports/" + corner_rel
            if len(corner_src) > 0 and corner_arc not in added_arcs:
                zf.write(corner_src, arcname=corner_arc)
                added_arcs.append(corner_arc)

    zf.close()
    zip_bytes = buf.getvalue()
    return zip_bytes


# ---------------------------------------------------------------------
# NAME: HTTP Response Write Helper
# FORMULA: headers + body -> socket
# WHAT IT DOES: Sends status code, content headers, and byte payload cleanly
# HOW IT HELPS: Eliminates repetitive header boilerplate across API routes
# QUANTITIES:
#   handler      : Active BaseHTTPRequestHandler instance
#   content_type : MIME Content-Type string (string)
#   body_bytes   : Response payload bytes (bytes)
#   status_code  : HTTP status integer (integer)
#   disposition  : Optional Content-Disposition header value or None
# ---------------------------------------------------------------------
def send_bytes_response(handler, content_type, body_bytes, status_code=200, disposition=None):
    handler.send_response(status_code)
    handler.send_header("Content-Type", content_type)
    if disposition is not None:
        handler.send_header("Content-Disposition", disposition)
    handler.send_header("Content-Length", str(len(body_bytes)))
    handler.end_headers()
    handler.wfile.write(body_bytes)


# ---------------------------------------------------------------------
# NAME: HTTP Request Handler for Exoplanet Discovery Pipeline
# FORMULA: request_path = urlparse(self.path).path
# WHAT IT DOES: Serves dashboard HTML, JSON state, CSV catalogs, and exports
# HOW IT HELPS: Provides full REST control interface over localhost
# QUANTITIES:
#   p : Cleaned request URL path (string)
# ---------------------------------------------------------------------
class ExoHandler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=config.WEB_DIR, **kw)

    def log_message(self, *a):
        pass

    def parse_request(self):
        ok = super().parse_request()
        if ok:
            touch_activity_timestamp()
        return ok

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "default-src 'self' 'unsafe-inline'; img-src 'self' data:")
        super().end_headers()

    def _parse_post_params(self, query_str):
        params = parse_qs(query_str)
        try:
            raw_len = int(self.headers.get("Content-Length", "0"))
        except Exception:
            raw_len = 0
        if raw_len <= 0 or raw_len > 65536:
            return params

        body_bytes = self.rfile.read(raw_len)
        body_txt = body_bytes.decode("utf-8", errors="replace").strip()
        if len(body_txt) == 0:
            return params

        ctype = str(self.headers.get("Content-Type", "")).lower()
        if ("application/json" in ctype) or body_txt.startswith("{"):
            try:
                obj = json.loads(body_txt)
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        key_str = str(k)
                        if isinstance(v, bool):
                            if v:
                                params[key_str] = ["1"]
                            else:
                                params[key_str] = ["0"]
                        elif v is not None:
                            params[key_str] = [str(v)]
            except Exception:
                pass
        else:
            form_qs = parse_qs(body_txt)
            for k, v_list in form_qs.items():
                params[k] = v_list
        return params

    def _validate_and_resolve_scan(self, params):
        raw_mode = str(params.get("mode", ["sibling"])[0]).strip()
        if raw_mode not in ("sibling", "sector", "faint", "microlensing", "ogle", "candidates", "roman_mast", "roman_transit"):
            return None, ("Error: Unsupported discovery mode: " + raw_mode + "\n")

        raw_sampler = str(params.get("ml_sampler", ["emcee"])[0]).strip().lower()
        if len(raw_sampler) == 0:
            raw_sampler = "emcee"
        if raw_sampler not in ("emcee", "nested"):
            return None, ("Error: Unsupported ml_sampler: " + raw_sampler + "\n")

        raw_ctype = str(params.get("candidate_type", ["ogle"])[0]).strip().lower()
        if len(raw_ctype) == 0:
            raw_ctype = "ogle"
        if raw_ctype not in ("ogle", "tess", "simulated"):
            return None, ("Error: Unsupported candidate_type: " + raw_ctype + "\n")

        raw_filter = str(params.get("target_filter", [""])[0]).strip()
        if ("\x00" in raw_filter) or ("\r" in raw_filter) or ("\n" in raw_filter) or (len(raw_filter) > 512):
            return None, "Error: Invalid target_filter value.\n"

        raw_sector = str(params.get("sector", [""])[0]).strip()
        dataset_url = str(params.get("dataset_url", [""])[0]).strip()
        dataset_source = str(params.get("dataset_source", [""])[0]).strip()
        dataset_label = str(params.get("dataset_label", [""])[0]).strip()
        custom_url = str(params.get("custom_url", [""])[0]).strip()
        use_offline = str(params.get("offline", ["0"])[0]).strip().lower() in ("1", "true")
        raw_order = str(params.get("order", ["reverse"])[0]).strip().lower()
        if raw_order not in ("reverse", "forward"):
            raw_order = "reverse"

        raw_skip_val = params.get("skip_scanned", ["1"])[0]
        if isinstance(raw_skip_val, bool):
            skip_scanned = raw_skip_val
        else:
            low_skip = str(raw_skip_val).strip().lower()
            skip_scanned = low_skip not in ("0", "false", "no", "off")

        try:
            scan_offset = max(0, int(params.get("offset", ["0"])[0]))
        except Exception:
            scan_offset = 0

        max_targets_cap = 50
        if raw_mode == "candidates":
            max_targets_cap = 200
        try:
            scan_targets = max(1, min(max_targets_cap, int(params.get("targets", ["15"])[0])))
        except Exception:
            scan_targets = 15

        scan_sector = 108
        if (not use_offline) and (len(custom_url) == 0) and (raw_mode not in ("candidates", "roman_mast", "roman_transit")):
            catalog_data = catalog_index.discover_live_catalog_options(
                CATALOG_CACHE_FILE,
                force_refresh=False,
                ttl_hours=6
            )
            mode_options = catalog_data.get(raw_mode, [])
            matched_opt = None

            if len(dataset_url) > 0:
                req_sec = None
                if len(raw_sector) > 0:
                    try:
                        req_sec = int(raw_sector)
                    except Exception:
                        req_sec = None
                for opt in mode_options:
                    if str(opt.get("url", "")).strip() == dataset_url:
                        if req_sec is None or int(opt.get("sector", -1)) == req_sec:
                            matched_opt = opt
                            break
                if matched_opt is None:
                    for opt in mode_options:
                        if str(opt.get("url", "")).strip() == dataset_url:
                            matched_opt = opt
                            break
                if matched_opt is None:
                    return None, (
                        "Error: Invalid or unreleased dataset_url for mode="
                        + raw_mode
                        + ".\n"
                    )
            elif len(raw_sector) > 0:
                try:
                    req_sec = int(raw_sector)
                except Exception:
                    return None, ("Error: Invalid sector value: " + raw_sector + ".\n")
                for opt in mode_options:
                    if int(opt.get("sector", -1)) == req_sec:
                        if len(dataset_source) == 0 or str(opt.get("source", "")).upper() == dataset_source.upper():
                            matched_opt = opt
                            break
                if matched_opt is None:
                    for opt in mode_options:
                        if int(opt.get("sector", -1)) == req_sec:
                            matched_opt = opt
                            break
                if matched_opt is None:
                    return None, (
                        "Error: Sector "
                        + str(req_sec)
                        + " is not in live released options for mode="
                        + raw_mode
                        + ".\n"
                    )
            else:
                if len(mode_options) > 0:
                    matched_opt = mode_options[0]

            if matched_opt is not None:
                scan_sector = int(matched_opt.get("sector", 0))
                dataset_url = str(matched_opt.get("url", "")).strip()
                dataset_source = str(matched_opt.get("source", "")).strip()
                dataset_label = str(matched_opt.get("label", "")).strip()
        else:
            if len(raw_sector) > 0:
                try:
                    scan_sector = max(0, min(9999, int(raw_sector)))
                except Exception:
                    scan_sector = 108

        dataset_id = catalog_index.resolve_dataset_id(
            raw_mode,
            sector=scan_sector,
            dataset_url=dataset_url,
            dataset_source=dataset_source
        )
        raw_ra = str(params.get("ra", [""])[0]).strip()
        raw_dec = str(params.get("dec", [""])[0]).strip()
        raw_rad = str(params.get("radius_arcmin", [""])[0]).strip()
        raw_filters = str(params.get("filters", [""])[0]).strip()
        raw_dl_roman = params.get("download_roman", [""])[0]
        raw_roman_max_mb = str(params.get("roman_max_mb", [""])[0]).strip()
        raw_roman_cache_dir = str(params.get("roman_cache_dir", [""])[0]).strip()
        download_roman = False

        if raw_mode in ("roman_mast", "roman_transit"):
            if len(raw_ra) == 0:
                raw_ra = str(catalog_index.ROMAN_MAST_DEFAULT_RA)
            if len(raw_dec) == 0:
                raw_dec = str(catalog_index.ROMAN_MAST_DEFAULT_DEC)
            if len(raw_rad) == 0:
                raw_rad = str(catalog_index.ROMAN_MAST_DEFAULT_RADIUS_ARCMIN)
            if len(raw_filters) == 0:
                raw_filters = catalog_index.ROMAN_MAST_DEFAULT_FILTERS
            download_roman = _parse_optional_bool(raw_dl_roman, default_val=True)
            if len(raw_roman_max_mb) == 0:
                raw_roman_max_mb = str(catalog_index.ROMAN_MAST_DEFAULT_MAX_MB)
            if len(raw_roman_cache_dir) == 0:
                raw_roman_cache_dir = catalog_index.ROMAN_MAST_DEFAULT_CACHE_DIR

            try:
                ra_f = float(raw_ra)
            except Exception:
                return None, "Error: Invalid ra value for roman_mast.\n"
            if (not _is_finite_float(ra_f)) or ra_f < 0.0 or ra_f > 360.0:
                return None, "Error: ra must be between 0 and 360 degrees.\n"
            raw_ra = str(ra_f)

            try:
                dec_f = float(raw_dec)
            except Exception:
                return None, "Error: Invalid dec value for roman_mast.\n"
            if (not _is_finite_float(dec_f)) or dec_f < -90.0 or dec_f > 90.0:
                return None, "Error: dec must be between -90 and 90 degrees.\n"
            raw_dec = str(dec_f)

            try:
                rad_f = float(raw_rad)
            except Exception:
                return None, "Error: Invalid radius_arcmin value for roman_mast.\n"
            if (not _is_finite_float(rad_f)) or rad_f <= 0.0 or rad_f > 60.0:
                return None, "Error: radius_arcmin must be between 0 and 60.\n"
            raw_rad = str(rad_f)

            if ("\x00" in raw_filters) or ("\r" in raw_filters) or ("\n" in raw_filters) or (len(raw_filters) > 64):
                return None, "Error: Invalid filters value for roman_mast.\n"

            try:
                max_mb_f = float(raw_roman_max_mb)
            except Exception:
                return None, "Error: Invalid roman_max_mb value for roman_mast.\n"
            if (not _is_finite_float(max_mb_f)) or max_mb_f <= 0.0 or max_mb_f > 1000.0:
                return None, "Error: roman_max_mb must be between 0 and 1000 MB.\n"
            raw_roman_max_mb = str(max_mb_f)

            if ("\x00" in raw_roman_cache_dir) or ("\r" in raw_roman_cache_dir) or ("\n" in raw_roman_cache_dir) or (len(raw_roman_cache_dir) > 512):
                return None, "Error: Invalid roman_cache_dir value for roman_mast.\n"
        else:
            download_roman = _parse_optional_bool(raw_dl_roman, default_val=False)

        resolved = {
            "mode": raw_mode,
            "sector": scan_sector,
            "offset": scan_offset,
            "targets": scan_targets,
            "custom_url": custom_url,
            "offline": use_offline,
            "order": raw_order,
            "skip_scanned": skip_scanned,
            "ml_sampler": raw_sampler,
            "candidate_type": raw_ctype,
            "target_filter": raw_filter,
            "dataset_id": dataset_id,
            "dataset_url": dataset_url,
            "dataset_source": dataset_source,
            "dataset_label": dataset_label,
            "ra": raw_ra,
            "dec": raw_dec,
            "radius_arcmin": raw_rad,
            "filters": raw_filters,
            "download_roman": download_roman,
            "roman_max_mb": raw_roman_max_mb,
            "roman_cache_dir": raw_roman_cache_dir
        }
        return resolved, ""

    def _resolve_roman_sync_context(self, params=None):
        st = load_synchronized_state()
        explicit_dir = ""
        if isinstance(params, dict):
            raw_param_dir = str(params.get("roman_cache_dir", [""])[0]).strip()
            if len(raw_param_dir) > 0 and ("\x00" not in raw_param_dir) and ("\r" not in raw_param_dir) and ("\n" not in raw_param_dir) and (len(raw_param_dir) <= 512):
                explicit_dir = raw_param_dir

        state_dir = str(st.get("roman_cache_dir", "")).strip()
        if len(explicit_dir) > 0:
            cache_dir = explicit_dir
        elif len(state_dir) > 0:
            cache_dir = state_dir
        else:
            cache_dir = catalog_index.ROMAN_MAST_DEFAULT_CACHE_DIR

        roman_state_meta = {}
        if len(explicit_dir) == 0 or (len(state_dir) > 0 and os.path.abspath(explicit_dir) == os.path.abspath(state_dir)):
            roman_state_meta = {
                "roman_mast_safe_products_count": st.get("roman_mast_safe_products_count", 0),
                "roman_mast_datasets_count": st.get("roman_mast_datasets_count", 0)
            }
        return cache_dir, roman_state_meta

    def _resolve_sync_mode_param(self, params):
        if isinstance(params, dict):
            all_flag = _parse_optional_bool(params.get("all", [""])[0], default_val=False)
            sync_all_flag = _parse_optional_bool(params.get("sync_all", [""])[0], default_val=False)
            if all_flag or sync_all_flag:
                return "all", ""
            raw_mode = str(params.get("mode", [""])[0]).strip()
        else:
            raw_mode = ""
        norm_mode = catalog_index.normalize_sync_mode(raw_mode)
        if len(norm_mode) == 0:
            return "", ("Unsupported sync mode: " + raw_mode)
        return norm_mode, ""

    def _resolve_progress_file(self):
        if SCAN_PROGRESS_JSON != config.SCAN_PROGRESS_JSON:
            return SCAN_PROGRESS_JSON
        if STATE_JSON != config.STATE_JSON:
            return os.path.join(os.path.dirname(os.path.abspath(STATE_JSON)), "scan_progress.json")
        return SCAN_PROGRESS_JSON

    def _resolve_toi_cache_file(self):
        if TOI_CACHE_CSV != config.TOI_CACHE_CSV:
            return TOI_CACHE_CSV
        if STATE_JSON != config.STATE_JSON:
            return os.path.join(os.path.dirname(os.path.abspath(STATE_JSON)), "toi_cache.csv")
        return TOI_CACHE_CSV

    def _execute_scan_request(self, params):
        if is_worker_scan_active():
            err_obj = {
                "error": "A discovery scan is already running. Wait for it to finish or click Stop Scan."
            }
            err_bytes = json.dumps(err_obj).encode("utf-8")
            send_bytes_response(self, "application/json", err_bytes, status_code=409)
            return

        resolved, err_msg = self._validate_and_resolve_scan(params)
        if resolved is None:
            send_bytes_response(self, "text/plain; charset=utf-8", err_msg.encode("utf-8"), status_code=400)
            return

        state_payload = {
            "mode": resolved["mode"],
            "sector": resolved["sector"],
            "offset": resolved["offset"],
            "targets": resolved["targets"],
            "order": resolved["order"],
            "skip_scanned": resolved["skip_scanned"],
            "ml_sampler": resolved["ml_sampler"],
            "candidate_type": resolved["candidate_type"],
            "target_filter": resolved["target_filter"],
            "custom_url": resolved["custom_url"],
            "offline": resolved["offline"],
            "dataset_url": resolved["dataset_url"],
            "dataset_source": resolved["dataset_source"],
            "dataset_label": resolved["dataset_label"],
            "status": "running"
        }
        if resolved["mode"] in ("roman_mast", "roman_transit"):
            state_payload["roman_ra"] = float(resolved["ra"])
            state_payload["roman_dec"] = float(resolved["dec"])
            state_payload["roman_radius_arcmin"] = float(resolved["radius_arcmin"])
            state_payload["roman_filters"] = resolved["filters"]
            state_payload["download_roman"] = bool(resolved["download_roman"])
            state_payload["roman_max_mb"] = float(resolved["roman_max_mb"])
            state_payload["roman_cache_dir"] = resolved["roman_cache_dir"]
        save_state_updates(state_payload)

        worker_script = os.path.join(config.SERVER_DIR, "exo_worker.py")
        cmd = [
            sys.executable,
            worker_script,
            "--mode",
            resolved["mode"],
            "--sector",
            str(resolved["sector"]),
            "--offset",
            str(resolved["offset"]),
            "--targets",
            str(resolved["targets"]),
            "--order",
            resolved["order"],
            "--ml-sampler",
            resolved["ml_sampler"],
            "--candidate-type",
            resolved["candidate_type"]
        ]
        if len(resolved["target_filter"]) > 0:
            cmd.extend(["--target-filter", resolved["target_filter"]])
        if resolved["skip_scanned"]:
            cmd.append("--skip-scanned")
        else:
            cmd.append("--no-skip-scanned")
        if len(resolved["dataset_id"]) > 0:
            cmd.extend(["--dataset-id", resolved["dataset_id"]])
        if resolved["custom_url"].startswith("https://"):
            cmd.extend(["--custom-url", resolved["custom_url"]])
        if len(resolved["dataset_url"]) > 0:
            cmd.extend(["--dataset-url", resolved["dataset_url"]])
        if len(resolved["dataset_label"]) > 0:
            cmd.extend(["--dataset-label", resolved["dataset_label"]])
        if len(resolved["dataset_source"]) > 0:
            cmd.extend(["--dataset-source", resolved["dataset_source"]])
        if len(resolved.get("ra", "")) > 0:
            cmd.extend(["--ra", str(resolved["ra"])])
        if len(resolved.get("dec", "")) > 0:
            cmd.extend(["--dec", str(resolved["dec"])])
        if len(resolved.get("radius_arcmin", "")) > 0:
            cmd.extend(["--radius-arcmin", str(resolved["radius_arcmin"])])
        if len(resolved.get("filters", "")) > 0:
            cmd.extend(["--filters", str(resolved["filters"])])
        if resolved.get("download_roman", False):
            cmd.append("--download-roman")
        if len(resolved.get("roman_max_mb", "")) > 0:
            cmd.extend(["--roman-max-mb", str(resolved["roman_max_mb"])])
        if len(resolved.get("roman_cache_dir", "")) > 0:
            cmd.extend(["--roman-cache-dir", str(resolved["roman_cache_dir"])])
        if resolved["offline"]:
            cmd.append("--offline")

        proc = subprocess.Popen(cmd, start_new_session=True)
        worker_pid = getattr(proc, "pid", None)
        if isinstance(worker_pid, int) and (not isinstance(worker_pid, bool)) and worker_pid > 1:
            _ACTIVE_WORKER_PROCS.append(proc)
            save_state_updates({"pid": worker_pid})

        msg = "OK: Worker scan launched (mode=" + resolved["mode"] + ", targets=" + str(resolved["targets"]) + ")\n"
        send_bytes_response(self, "text/plain; charset=utf-8", msg.encode("utf-8"))

    def do_POST(self):
        touch_activity_timestamp()
        u = urlparse(self.path)
        p = u.path
        if p in ("/api/scan", "/api/start"):
            params = self._parse_post_params(u.query)
            self._execute_scan_request(params)
        elif p == "/api/sync-catalog":
            params = self._parse_post_params(u.query)
            sync_mode, mode_err = self._resolve_sync_mode_param(params)
            if len(mode_err) > 0:
                err_b = json.dumps({"error": mode_err}).encode("utf-8")
                send_bytes_response(self, "application/json", err_b, status_code=400)
                return
            prefetched = prefetch_sync_catalog_texts(sync_mode=sync_mode)
            roman_cache_dir, roman_state_meta = self._resolve_roman_sync_context(params)
            sync_data = catalog_index.sync_catalog_and_progress(
                cache_path=CATALOG_CACHE_FILE,
                progress_path=self._resolve_progress_file(),
                toi_cache_path=self._resolve_toi_cache_file(),
                force_refresh=True,
                ttl_hours=6,
                prefetched_texts=prefetched,
                sync_mode=sync_mode,
                roman_cache_dir=roman_cache_dir,
                roman_state_meta=roman_state_meta,
                exports_dir=config.EXPORTS_DIR,
                request_timeout_sec=5
            )
            cat_bytes = json.dumps(sync_data, indent=2).encode("utf-8")
            send_bytes_response(self, "application/json", cat_bytes)
        elif p == "/api/clear-log":
            clear_msg = clear_telemetry_log()
            payload = json.dumps({"ok": True, "message": clear_msg}).encode("utf-8")
            send_bytes_response(self, "application/json", payload)
        elif p == "/api/shutdown":
            if has_active_worker():
                stop_active_worker_processes()
            payload = json.dumps({"status": "shutting_down"}).encode("utf-8")
            send_bytes_response(self, "application/json", payload)
            try:
                self.wfile.flush()
            except Exception:
                pass
            timer = threading.Timer(0.15, trigger_server_shutdown, args=(self.server,))
            timer.daemon = True
            timer.start()
        else:
            send_bytes_response(self, "text/plain; charset=utf-8", b"Not Found\n", status_code=404)

    def do_GET(self):
        touch_activity_timestamp()
        u = urlparse(self.path)
        p = u.path

        # Route 1: Live Web Dashboard HTML
        if p in ("/", "/index.html"):
            repo_web_index = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "web",
                "index.html",
            )
            index_path = None
            for cand in (INDEX_HTML, os.path.join(config.WEB_DIR, "index.html"), repo_web_index):
                if cand and os.path.isfile(cand):
                    index_path = cand
                    break
            if index_path:
                f = open(index_path, "rb")
                html_bytes = f.read()
                f.close()
            else:
                html_bytes = b"<html><body><h2>XWorlds</h2></body></html>"
            send_bytes_response(self, "text/html; charset=utf-8", html_bytes)

        # Route 1b: Android PWA Web Manifest, Service Worker, and App Icon
        elif p == "/manifest.json":
            man_path = None
            for cand in (os.path.join(config.WEB_DIR, "manifest.json"), os.path.join(BASE_DIR, "web", "manifest.json")):
                if cand and os.path.isfile(cand):
                    man_path = cand
                    break
            if man_path:
                f = open(man_path, "rb")
                man_bytes = f.read()
                f.close()
            else:
                man_bytes = b'{"name":"XWorlds","display":"standalone","start_url":"/"}'
            send_bytes_response(self, "application/manifest+json; charset=utf-8", man_bytes)

        elif p == "/sw.js":
            sw_path = None
            for cand in (os.path.join(config.WEB_DIR, "sw.js"), os.path.join(BASE_DIR, "web", "sw.js")):
                if cand and os.path.isfile(cand):
                    sw_path = cand
                    break
            if sw_path:
                f = open(sw_path, "rb")
                sw_bytes = f.read()
                f.close()
            else:
                sw_bytes = b""
            send_bytes_response(self, "application/javascript; charset=utf-8", sw_bytes)

        elif p == "/icon.svg":
            icon_path = None
            for cand in (os.path.join(config.WEB_DIR, "icon.svg"), os.path.join(BASE_DIR, "web", "icon.svg")):
                if cand and os.path.isfile(cand):
                    icon_path = cand
                    break
            if icon_path:
                f = open(icon_path, "rb")
                icon_bytes = f.read()
                f.close()
            else:
                icon_bytes = b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"></svg>'
            send_bytes_response(self, "image/svg+xml", icon_bytes)

        # Route 2: Synchronized State and Status JSON endpoint
        elif p in ("/api/state", "/api/status"):
            st = _reconcile_worker_state()
            state_bytes = json.dumps(st, indent=2).encode("utf-8")
            send_bytes_response(self, "application/json", state_bytes)

        # Route 2b: Auto-Updating Live Catalog Releases Index
        elif p in ("/api/catalog", "/api/catalog_options"):
            params = parse_qs(u.query)
            force_ref = params.get("refresh", ["0"])[0] in ("1", "true")
            sync_mode, mode_err = self._resolve_sync_mode_param(params)
            if len(mode_err) > 0:
                err_b = json.dumps({"error": mode_err}).encode("utf-8")
                send_bytes_response(self, "application/json", err_b, status_code=400)
                return
            prefetched = None
            if force_ref:
                prefetched = prefetch_sync_catalog_texts(sync_mode=sync_mode)
            roman_cache_dir, roman_state_meta = self._resolve_roman_sync_context(params)
            catalog_data = catalog_index.sync_catalog_and_progress(
                cache_path=CATALOG_CACHE_FILE,
                progress_path=self._resolve_progress_file(),
                toi_cache_path=self._resolve_toi_cache_file(),
                force_refresh=force_ref,
                ttl_hours=6,
                prefetched_texts=prefetched,
                sync_mode=sync_mode,
                roman_cache_dir=roman_cache_dir,
                roman_state_meta=roman_state_meta,
                exports_dir=config.EXPORTS_DIR,
                request_timeout_sec=5
            )
            cat_bytes = json.dumps(catalog_data, indent=2).encode("utf-8")
            send_bytes_response(self, "application/json", cat_bytes)

        # Route 3: Normalized Candidate Catalog JSON endpoint
        elif p == "/api/candidates_json":
            records = parse_candidates_dicts()
            json_bytes = json.dumps(records).encode("utf-8")
            send_bytes_response(self, "application/json", json_bytes)

        # Route 4: Raw Candidates CSV endpoint
        elif p == "/api/candidates":
            if os.path.exists(CANDIDATES_CSV):
                f = open(CANDIDATES_CSV, "rb")
                csv_bytes = f.read()
                f.close()
            else:
                csv_bytes = b"target,decision\n"
            send_bytes_response(self, "text/csv; charset=utf-8", csv_bytes)

        # Route 5: ECSV Scientific Catalog Download
        elif p == "/api/export_ecsv":
            if os.path.exists(ECSV_FILE):
                f = open(ECSV_FILE, "rb")
                ecsv_bytes = f.read()
                f.close()
            else:
                ecsv_bytes = b"# %ECSV 1.0\n# ---\ntarget decision\n"
            slug = build_run_timestamp_slug()
            send_bytes_response(
                self,
                "text/plain; charset=utf-8",
                ecsv_bytes,
                disposition='attachment; filename="xworlds_catalog_' + slug + '.ecsv"'
            )

        # Route 6: Self-Contained Offline HTML Report (Base64 plots, zero fetch)
        elif p == "/api/export_html":
            offline_bytes = build_offline_report_html(relative_paths=False)
            slug = build_run_timestamp_slug()
            send_bytes_response(
                self,
                "text/html; charset=utf-8",
                offline_bytes,
                disposition='attachment; filename="xworlds_report_' + slug + '.html"'
            )

        # Route 7: Complete Discovery ZIP Bundle
        elif p == "/api/export_zip":
            zip_bytes = build_dynamic_zip_export()
            slug = build_run_timestamp_slug()
            send_bytes_response(
                self,
                "application/zip",
                zip_bytes,
                disposition='attachment; filename="xworlds_results_' + slug + '.zip"'
            )

        # Route 7b: Full Worker Telemetry Log Download
        elif p == "/api/export_log":
            log_bytes = read_worker_telemetry_text().encode("utf-8")
            slug = build_run_timestamp_slug()
            send_bytes_response(
                self,
                "text/plain; charset=utf-8",
                log_bytes,
                disposition='attachment; filename="xworlds_telemetry_' + slug + '.log"'
            )

        # Route 8: Launch Worker Discovery Scan
        elif p in ("/api/scan", "/api/start"):
            params = parse_qs(u.query)
            self._execute_scan_request(params)

        # Route 9: Stop Active Worker Scan Only (Daemon Remains Running)
        elif p == "/api/stop_scan":
            killed_count = stop_active_worker_processes()
            msg = "OK: Stopped active worker scan processes (" + str(killed_count) + ")\n"
            send_bytes_response(self, "text/plain; charset=utf-8", msg.encode("utf-8"))

        # Route 10: Clear Candidate Cards, Backup CSV, and Empty temp/ Without Touching permanent/
        elif p == "/api/clear":
            if os.path.exists(CANDIDATES_CSV):
                try:
                    shutil.copy2(CANDIDATES_CSV, CANDIDATES_BACKUP_CSV)
                except Exception:
                    pass
                header_line = (
                    "target,ra,dec,t0_days,period_days,depth,duration_days,sde,"
                    + "oe_ratio,box_sharpness,mono_snr,teff_k,rstar_rsun,"
                    + "scan_mode,decision,image_path,fits_path,"
                    + "r_comp_rjup,secondary_snr,centroid_sigma,simbad_type,vsx_type,"
                    + "exofop_status,multisector_status,extra_sectors_checked,hlsp_source\n"
                )
                f_c = open(CANDIDATES_CSV, "w", encoding="utf-8")
                f_c.write(header_line)
                f_c.close()

            temp_dir = os.path.join(config.EXPORTS_DIR, "temp")
            os.makedirs(temp_dir, exist_ok=True)
            for tmp_entry in os.listdir(temp_dir):
                tmp_path = os.path.join(temp_dir, tmp_entry)
                if os.path.islink(tmp_path) or os.path.isfile(tmp_path):
                    try:
                        os.unlink(tmp_path)
                    except Exception:
                        pass
                elif os.path.isdir(tmp_path):
                    try:
                        shutil.rmtree(tmp_path)
                    except Exception:
                        pass

            save_state_updates({"candidates_count": 0})
            send_bytes_response(self, "text/plain; charset=utf-8", b"OK: Cards cleared (backup saved)\n")

        # Route 10b: Clear Only Negative Candidate Cards, Backup CSV, and Remove Unreferenced temp/ Files
        elif p == "/api/clear_negatives":
            kept_records = []
            removed_records = []
            if os.path.exists(CANDIDATES_CSV):
                try:
                    shutil.copy2(CANDIDATES_CSV, CANDIDATES_BACKUP_CSV)
                except Exception:
                    pass
                all_records = parse_candidates_dicts()
                for rec in all_records:
                    if vetting.classify_candidate_bucket(rec) == "negative":
                        removed_records.append(rec)
                    else:
                        kept_records.append(rec)

                csv_cols = [
                    "target", "ra", "dec", "t0_days", "period_days", "depth", "duration_days", "sde",
                    "oe_ratio", "box_sharpness", "mono_snr", "teff_k", "rstar_rsun",
                    "scan_mode", "decision", "image_path", "fits_path",
                    "r_comp_rjup", "secondary_snr", "centroid_sigma", "simbad_type", "vsx_type",
                    "exofop_status", "multisector_status", "extra_sectors_checked", "hlsp_source"
                ]
                with open(CANDIDATES_CSV, "w", newline="", encoding="utf-8") as f_c:
                    writer = csv.writer(f_c)
                    writer.writerow(csv_cols)
                    for rec in kept_records:
                        row_vals = []
                        for col in csv_cols:
                            row_vals.append(rec.get(col, ""))
                        writer.writerow(row_vals)

            kept_relpaths = set()
            for rec in kept_records:
                for path_key in ("image_path", "fits_path"):
                    rel = vetting.normalize_export_relpath(rec.get(path_key, ""))
                    if rel:
                        kept_relpaths.add(rel)

            temp_root = os.path.realpath(os.path.join(config.EXPORTS_DIR, "temp"))
            for rec in removed_records:
                for path_key in ("image_path", "fits_path"):
                    rel = vetting.normalize_export_relpath(rec.get(path_key, ""))
                    if not rel or not rel.startswith("temp/") or rel in kept_relpaths:
                        continue
                    target_path = os.path.join(config.EXPORTS_DIR, rel)
                    parent_real = os.path.realpath(os.path.dirname(target_path))
                    if parent_real == temp_root or parent_real.startswith(temp_root + os.sep):
                        if os.path.islink(target_path) or os.path.isfile(target_path):
                            try:
                                os.unlink(target_path)
                            except Exception:
                                pass

            save_state_updates({"candidates_count": len(kept_records)})
            msg = "OK: Cleared " + str(len(removed_records)) + " negative cards (kept " + str(len(kept_records)) + ")\n"
            send_bytes_response(self, "text/plain; charset=utf-8", msg.encode("utf-8"))

        # Route 11: Restore Previous Candidate Cards From Backup CSV
        elif p == "/api/restore":
            if os.path.exists(CANDIDATES_BACKUP_CSV):
                shutil.copy2(CANDIDATES_BACKUP_CSV, CANDIDATES_CSV)
                restored_count = len(parse_candidates_dicts())
                save_state_updates({"candidates_count": restored_count})
                msg = "OK: Restored " + str(restored_count) + " candidate rows\n"
            else:
                msg = "No backup file available to restore.\n"
            send_bytes_response(self, "text/plain; charset=utf-8", msg.encode("utf-8"))

        # Route 12: Stream Live Worker IST Logs
        elif p == "/api/logs":
            if os.path.exists(LOG_FILE):
                try:
                    f_log = open(LOG_FILE, "r", encoding="utf-8")
                    all_lines = f_log.readlines()
                    f_log.close()
                    tail_lines = all_lines[-80:]
                    log_text = "".join(tail_lines)
                except Exception:
                    log_text = "Log read error.\n"
            else:
                log_text = "No worker logs recorded. Start a scan to view IST telemetry.\n"
            send_bytes_response(self, "text/plain; charset=utf-8", log_text.encode("utf-8"))

        # Route 12b: Read-Only Saved FITS List and Inspection APIs
        elif p == "/api/fits/list":
            payload = json.dumps(list_permanent_fits_files()).encode("utf-8")
            send_bytes_response(self, "application/json; charset=utf-8", payload)

        elif p == "/api/fits/inspect":
            params = parse_qs(u.query)
            raw_path = params.get("path", [""])[0]
            if len(str(raw_path).strip()) == 0:
                err_b = json.dumps({"error": "Missing path query parameter."}).encode("utf-8")
                send_bytes_response(self, "application/json; charset=utf-8", err_b, status_code=400)
                return

            abs_path, cat_name, file_name, status_tag = _resolve_permanent_fits_path(raw_path)
            if status_tag in ("invalid", "forbidden"):
                err_b = json.dumps({"error": "Forbidden FITS path."}).encode("utf-8")
                send_bytes_response(self, "application/json; charset=utf-8", err_b, status_code=403)
                return
            if status_tag == "not_found":
                err_b = json.dumps({"error": "FITS file not found."}).encode("utf-8")
                send_bytes_response(self, "application/json; charset=utf-8", err_b, status_code=404)
                return

            try:
                from xworlds import export_tools
                insp_data = export_tools.inspect_fits_file(abs_path)
            except Exception as exc_fits:
                err_b = json.dumps({"error": "Failed to inspect FITS file: " + str(exc_fits)}).encode("utf-8")
                send_bytes_response(self, "application/json; charset=utf-8", err_b, status_code=500)
                return

            insp_data["rel_path"] = cat_name + "/" + file_name
            insp_data["download_path"] = "permanent/" + cat_name + "/" + file_name
            insp_data["filename"] = file_name
            insp_data["category"] = cat_name
            payload = json.dumps(insp_data).encode("utf-8")
            send_bytes_response(self, "application/json; charset=utf-8", payload)

        # Route 13: Graceful Daemon Shutdown
        elif p == "/api/stop":
            params = parse_qs(u.query)
            token = params.get("token", [None])[0]
            if not token:
                token = self.headers.get("X-Auth-Token")

            expected_token = get_or_create_token()
            if token and not secrets.compare_digest(token, expected_token):
                send_bytes_response(self, "text/plain", b"Unauthorized: Invalid token.", status_code=401)
                return

            send_bytes_response(self, "text/plain", b"OK: Daemon shutting down cleanly\n")
            remove_daemon_pid_files()
            os.kill(os.getpid(), signal.SIGTERM)

        # Route 14: Serve Static Plots, FITS Files, and Web Assets Safely
        else:
            raw_norm = p.replace("\\", "/")
            decoded_path = unquote(raw_norm)
            if ".." in raw_norm or ".." in decoded_path or "\x00" in decoded_path:
                if raw_norm.startswith("/exports/") or decoded_path.startswith("/exports/"):
                    send_bytes_response(self, "text/plain; charset=utf-8", b"Forbidden\n", status_code=403)
                else:
                    send_bytes_response(self, "text/plain; charset=utf-8", b"Not Found\n", status_code=404)
                return

            filename = decoded_path.lstrip("/")
            if filename == "":
                filename = "index.html"

            target_path = None
            if filename.startswith("exports/"):
                rel_exp = vetting.normalize_export_relpath(filename)
                if len(rel_exp) == 0:
                    send_bytes_response(self, "text/plain; charset=utf-8", b"Forbidden\n", status_code=403)
                    return
                safe_exp = vetting.resolve_safe_export_file(config.EXPORTS_DIR, rel_exp)
                if len(safe_exp) == 0:
                    raw_probe = os.path.join(os.path.abspath(config.EXPORTS_DIR), rel_exp)
                    if os.path.islink(raw_probe) or os.path.exists(raw_probe):
                        send_bytes_response(self, "text/plain; charset=utf-8", b"Forbidden\n", status_code=403)
                        return
                    send_bytes_response(self, "text/plain; charset=utf-8", b"Not Found\n", status_code=404)
                    return
                target_path = safe_exp
                filename = rel_exp
            else:
                for base_dir_cand in (config.EXPORTS_DIR, config.DATA_DIR, config.WEB_DIR):
                    root_real = os.path.realpath(os.path.abspath(base_dir_cand))
                    cand_real = os.path.realpath(os.path.join(root_real, filename))
                    if cand_real.startswith(root_real + os.sep) and os.path.isfile(cand_real):
                        target_path = cand_real
                        break

            if target_path:
                if filename.endswith(".png"):
                    ctype = "image/png"
                elif filename.endswith(".fits"):
                    ctype = "application/fits"
                elif filename.endswith(".csv"):
                    ctype = "text/csv"
                elif filename.endswith(".html"):
                    ctype = "text/html; charset=utf-8"
                elif filename.endswith(".js"):
                    ctype = "application/javascript; charset=utf-8"
                elif filename.endswith(".json"):
                    ctype = "application/json; charset=utf-8"
                elif filename.endswith(".svg"):
                    ctype = "image/svg+xml"
                else:
                    ctype = "application/octet-stream"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(os.path.getsize(target_path)))
                self.end_headers()
                with open(target_path, "rb") as f:
                    self.copyfile(f, self.wfile)
                return

            super().do_GET()


# ---------------------------------------------------------------------
# NAME: Daemon HTTP Server Runner
# FORMULA: write_pids() + start_idle_watchdog(server) + server.serve_forever()
# WHAT IT DOES: Writes PID files, starts idle watchdog, and runs HTTP loop
# HOW IT HELPS: Shares clean lifecycle and shutdown cleanup across modes
# QUANTITIES:
#   port_val : Local TCP port integer for HTTPServer (integer)
# ---------------------------------------------------------------------
def run_daemon_server():
    pid_str = str(os.getpid())
    try:
        f = open(PID_DAEMON, "w")
        f.write(pid_str)
        f.close()
    except Exception:
        pass

    try:
        local_dir = os.path.dirname(os.path.abspath(LOCAL_PID_DAEMON))
        if len(local_dir) > 0:
            os.makedirs(local_dir, exist_ok=True)
        f = open(LOCAL_PID_DAEMON, "w")
        f.write(pid_str)
        f.close()
        os.chmod(LOCAL_PID_DAEMON, 0o600)
    except Exception:
        pass

    port_val = get_daemon_port()
    server = HTTPServer(("127.0.0.1", port_val), ExoHandler)
    touch_activity_timestamp()
    stop_event = start_idle_watchdog(server)

    def _handle_sigterm(signum, frame):
        raise SystemExit(0)

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _handle_sigterm)
    try:
        server.serve_forever()
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        if stop_event is not None:
            stop_event.set()
        try:
            server.server_close()
        except Exception:
            pass
        remove_daemon_pid_files()
    sys.exit(0)


# ---------------------------------------------------------------------
# NAME: POSIX Double-Fork Process Detachment
# FORMULA: child_pid = os.fork()
# WHAT IT DOES: Double-forks current process and runs daemon HTTP server
# HOW IT HELPS: Runs HTTP server independently in mobile PRoot background
# QUANTITIES:
#   run_fg : True when foreground test mode is requested (boolean)
# ---------------------------------------------------------------------
def run_double_fork_daemon():
    global _IDLE_TIMEOUT_OVERRIDE
    cli_timeout = parse_cli_idle_timeout()
    if cli_timeout is not None:
        _IDLE_TIMEOUT_OVERRIDE = cli_timeout
    get_or_create_token()
    stop_previous_daemon_instances()
    reconcile_startup_state()

    fg_flag = os.environ.get("EXO_FOREGROUND", "0").strip().lower()
    run_fg = (fg_flag in ("1", "true", "yes")) or ("--foreground" in sys.argv)
    if run_fg:
        run_daemon_server()
        return

    first_pid = os.fork()
    if first_pid > 0:
        sys.exit(0)

    os.setsid()

    second_pid = os.fork()
    if second_pid > 0:
        sys.exit(0)

    devnull_fd = os.open(os.devnull, os.O_RDWR)
    os.dup2(devnull_fd, 0)
    for fd_num in (1, 2):
        keep_file = False
        try:
            fd_mode = os.fstat(fd_num).st_mode
            # Keep standard file redirections (S_IFREG 0o100000), such as /tmp/exo_daemon.log.
            if (fd_mode & 0o170000) == 0o100000:
                keep_file = True
        except Exception:
            keep_file = False
        if not keep_file:
            os.dup2(devnull_fd, fd_num)
    if devnull_fd > 2:
        os.close(devnull_fd)

    run_daemon_server()


if __name__ == "__main__":
    run_double_fork_daemon()
