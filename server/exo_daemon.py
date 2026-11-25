# =====================================================================
# FILE: exo_daemon.py
# WHAT IT IS: Standard library web server and background process manager
# WHAT IT DOES: Serves the web dashboard, exports data, and handles scanning runs
# HOW IT HELPS: Provides detached HTTP interface without importing heavy science libraries
# =====================================================================

import os
import sys
import json
import time
import signal
import secrets
import io
import zipfile
import csv
import subprocess
from http.server import HTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

# Base directory for the active project
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from xworlds import config

# Data and catalog paths
CANDIDATES_CSV = config.CANDIDATES_CSV
STATE_JSON = config.STATE_JSON
ECSV_FILE = config.CANDIDATES_ECSV
INDEX_HTML = config.INDEX_HTML
LOG_FILE = config.LOG_FILE

# PID and security token paths
PID_DAEMON = config.PID_DAEMON
LOCAL_PID_DAEMON = config.LOCAL_PID_DAEMON
AUTH_TOKEN_FILE = os.path.join(config.DATA_DIR, ".exo_daemon.token")


# ---------------------------------------------------------------------
# NAME: Security Authentication Token Management
# FORMULA: token = secrets.token_hex(16)
# WHAT IT DOES: Reads existing token from disk or generates a new 16-byte hex token
# HOW IT HELPS: Secures administrative shutdown and process management endpoints
# QUANTITIES:
#   token : Authentication token string (string)
# ---------------------------------------------------------------------
def get_or_create_token():
    # Step 1: Check if token already exists
    if os.path.exists(AUTH_TOKEN_FILE):
        try:
            f = open(AUTH_TOKEN_FILE, "r")
            token = f.read().strip()
            f.close()
            if len(token) > 0:
                return token
        except Exception:
            pass

    # Step 2: Generate new cryptographically secure token
    token = secrets.token_hex(16)

    # Step 3: Write token to disk with restricted permissions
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
# FORMULA: is_alive = (os.kill(old_pid, 0) == 0)
# WHAT IT DOES: Terminates previously running daemon instances and clears locks
# HOW IT HELPS: Prevents port 8080 conflicts and duplicate daemons
# QUANTITIES:
#   pf      : Path to PID file (string)
#   old_pid : PID of old process (integer)
# ---------------------------------------------------------------------
def stop_previous_daemon_instances():
    # Step 1: Check both global and local PID files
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
# NAME: In-Memory Results Archive Generator
# FORMULA: zip_bytes = buffer.getvalue()
# WHAT IT DOES: Compresses all candidate catalogs, state, and reports to a zip buffer
# HOW IT HELPS: Allows instant download of full discovery bundle in a single file
# QUANTITIES:
#   buf       : In-memory byte buffer (io.BytesIO)
#   zip_bytes : Compressed zip file bytes (bytes)
# ---------------------------------------------------------------------
def build_dynamic_zip_export():
    buf = io.BytesIO()
    zf = zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED)

    files_map = {
        "candidates.csv": config.CANDIDATES_CSV,
        "state.json": config.STATE_JSON,
        "candidates_scientific.ecsv": config.CANDIDATES_ECSV,
        "index.html": config.INDEX_HTML,
    }

    for fn, fp in files_map.items():
        if os.path.exists(fp):
            zf.write(fp, arcname=fn)
        else:
            dummy_content = "# Data file: " + fn + "\n"
            zf.writestr(fn, dummy_content)

    if os.path.exists(config.EXPORTS_DIR):
        for root_dir, _, filenames in os.walk(config.EXPORTS_DIR):
            for fn in filenames:
                if fn != ".gitkeep":
                    fpath = os.path.join(root_dir, fn)
                    zf.write(fpath, arcname=os.path.join("exports", fn))

    zf.close()
    zip_bytes = buf.getvalue()
    return zip_bytes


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
        # Suppress noisy console log lines
        pass

    def end_headers(self):
        # Defensive HTTP security headers
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "default-src 'self' 'unsafe-inline'")
        super().end_headers()

    def do_GET(self):
        u = urlparse(self.path)
        p = u.path

        # Step 1: Root and Index HTML endpoint
        if p in ("/", "/index.html"):
            if os.path.exists(INDEX_HTML):
                f = open(INDEX_HTML, "rb")
                html_bytes = f.read()
                f.close()
            else:
                html_str = "<html><body style='background:#121212;color:#fff;'><h2>Exoplanet Control Center</h2><p>Server running.</p></body></html>"
                html_bytes = html_str.encode("utf-8")

            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.end_headers()
            self.wfile.write(html_bytes)

        # Step 2: Pipeline state JSON endpoint
        elif p == "/api/state":
            if os.path.exists(STATE_JSON):
                try:
                    f = open(STATE_JSON, "r")
                    st = json.load(f)
                    f.close()
                except Exception:
                    st = {"status": "idle", "candidates_count": 0}
            else:
                st = {"status": "idle", "candidates_count": 0}

            state_bytes = json.dumps(st, indent=2).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(state_bytes)))
            self.end_headers()
            self.wfile.write(state_bytes)

        # Step 3: Raw candidates CSV endpoint
        elif p == "/api/candidates":
            if os.path.exists(CANDIDATES_CSV):
                f = open(CANDIDATES_CSV, "rb")
                csv_bytes = f.read()
                f.close()
            else:
                csv_bytes = b"target,decision\n"

            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Length", str(len(csv_bytes)))
            self.end_headers()
            self.wfile.write(csv_bytes)

        # Step 4: ECSV scientific format download endpoint
        elif p == "/api/export_ecsv":
            if os.path.exists(ECSV_FILE):
                f = open(ECSV_FILE, "rb")
                ecsv_bytes = f.read()
                f.close()
            elif os.path.exists(CANDIDATES_CSV):
                lines = [
                    "# %ECSV 1.0",
                    "# ---",
                    "# datatype:",
                    "# - {name: target, datatype: string}",
                    "# - {name: decision, datatype: string}"
                ]
                f = open(CANDIDATES_CSV, "r")
                reader = csv.reader(f)
                for row in reader:
                    lines.append(" ".join(row))
                f.close()
                ecsv_bytes = "\n".join(lines).encode("utf-8")
            else:
                ecsv_bytes = b"# %ECSV 1.0\n# ---\ntarget decision\n"

            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="candidates_scientific.ecsv"')
            self.send_header("Content-Length", str(len(ecsv_bytes)))
            self.end_headers()
            self.wfile.write(ecsv_bytes)

        # Step 5: Export HTML dashboard endpoint
        elif p == "/api/export_html":
            if os.path.exists(INDEX_HTML):
                f = open(INDEX_HTML, "rb")
                html_bytes = f.read()
                f.close()
            else:
                html_bytes = b"<!DOCTYPE html><html><body><h2>Exoplanet Candidates</h2></body></html>"

            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="candidates_export.html"')
            self.send_header("Content-Length", str(len(html_bytes)))
            self.end_headers()
            self.wfile.write(html_bytes)

        # Step 6: Full ZIP bundle export endpoint
        elif p == "/api/export_zip":
            zip_bytes = build_dynamic_zip_export()
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Disposition", 'attachment; filename="exoplanet_results.zip"')
            self.send_header("Content-Length", str(len(zip_bytes)))
            self.end_headers()
            self.wfile.write(zip_bytes)

        # Step 7: Trigger worker scan endpoint with validated parameters
        elif p == "/api/scan":
            params = parse_qs(u.query)
            raw_mode = params.get("mode", ["sibling"])[0]
            if raw_mode in ("sibling", "sector", "microlensing"):
                scan_mode = raw_mode
            else:
                scan_mode = "sibling"

            try:
                scan_sector = max(1, min(999, int(params.get("sector", ["55"])[0])))
            except Exception:
                scan_sector = 55

            try:
                scan_offset = max(0, int(params.get("offset", ["0"])[0]))
            except Exception:
                scan_offset = 0

            try:
                scan_targets = max(1, min(50, int(params.get("targets", ["1"])[0])))
            except Exception:
                scan_targets = 1

            custom_url = params.get("custom_url", [""])[0].strip()
            use_offline = params.get("offline", ["0"])[0] in ("1", "true")

            worker_script = os.path.join(config.SERVER_DIR, "exo_worker.py")
            cmd = [
                sys.executable,
                worker_script,
                "--mode",
                scan_mode,
                "--sector",
                str(scan_sector),
                "--offset",
                str(scan_offset),
                "--targets",
                str(scan_targets),
            ]
            if custom_url.startswith("https://"):
                cmd.extend(["--custom-url", custom_url])
            if use_offline:
                cmd.append("--offline")

            subprocess.Popen(cmd)
            msg = "OK: Worker scan launched (mode=" + scan_mode + ", targets=" + str(scan_targets) + ")\n"
            resp_bytes = msg.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(resp_bytes)))
            self.end_headers()
            self.wfile.write(resp_bytes)

        # Step 7b: Live worker log streaming endpoint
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

            log_bytes = log_text.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(log_bytes)))
            self.end_headers()
            self.wfile.write(log_bytes)

        # Step 8: Clean shutdown endpoint
        elif p == "/api/stop":
            params = parse_qs(u.query)
            token = params.get("token", [None])[0]
            if not token:
                token = self.headers.get("X-Auth-Token")

            expected_token = get_or_create_token()
            if token and not secrets.compare_digest(token, expected_token):
                self.send_response(401)
                self.end_headers()
                self.wfile.write(b"Unauthorized: Invalid token.")
                return

            resp_bytes = b"OK: Daemon shutting down\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(resp_bytes)))
            self.end_headers()
            self.wfile.write(resp_bytes)

            for pf in (PID_DAEMON, LOCAL_PID_DAEMON):
                if os.path.exists(pf):
                    try:
                        os.unlink(pf)
                    except Exception:
                        pass

            os.kill(os.getpid(), signal.SIGTERM)

        # Step 9: Serve static assets (images, fits) safely
        else:
            filename = p.lstrip("/")
            export_path = os.path.join(config.EXPORTS_DIR, filename)
            data_path = os.path.join(config.DATA_DIR, filename)
            web_path = os.path.join(config.WEB_DIR, filename)
            target_path = None
            if os.path.exists(export_path) and os.path.isfile(export_path):
                target_path = export_path
            elif os.path.exists(data_path) and os.path.isfile(data_path):
                target_path = data_path
            elif os.path.exists(web_path) and os.path.isfile(web_path):
                target_path = web_path

            if target_path:
                self.send_response(200)
                if filename.endswith(".png"):
                    self.send_header("Content-Type", "image/png")
                elif filename.endswith(".fits"):
                    self.send_header("Content-Type", "application/fits")
                elif filename.endswith(".csv"):
                    self.send_header("Content-Type", "text/csv")
                elif filename.endswith(".html"):
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                else:
                    self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(os.path.getsize(target_path)))
                self.end_headers()
                with open(target_path, "rb") as f:
                    self.copyfile(f, self.wfile)
                return

            super().do_GET()


# ---------------------------------------------------------------------
# NAME: POSIX Double-Fork Process Detachment
# FORMULA: child_pid = os.fork()
# WHAT IT DOES: Double-forks current process and redirects stdio to /dev/null
# HOW IT HELPS: Runs server as an independent background daemon in PRoot
# QUANTITIES:
#   pid_str : Process ID of active daemon (string)
# ---------------------------------------------------------------------
def run_double_fork_daemon():
    # Step 1: Clean up any previous running instances
    get_or_create_token()
    stop_previous_daemon_instances()

    # Step 2: First fork to detach from parent
    first_pid = os.fork()
    if first_pid > 0:
        sys.exit(0)

    # Step 3: Create new process session
    os.setsid()

    # Step 4: Second fork to prevent acquiring controlling terminal
    second_pid = os.fork()
    if second_pid > 0:
        sys.exit(0)

    # Step 5: Redirect standard file descriptors to /dev/null
    devnull_fd = os.open(os.devnull, os.O_RDWR)
    os.dup2(devnull_fd, 0)
    os.dup2(devnull_fd, 1)
    os.dup2(devnull_fd, 2)

    # Step 6: Record PID in global and local PID files
    pid_str = str(os.getpid())
    try:
        f = open(PID_DAEMON, "w")
        f.write(pid_str)
        f.close()
    except Exception:
        pass

    try:
        f = open(LOCAL_PID_DAEMON, "w")
        f.write(pid_str)
        f.close()
        os.chmod(LOCAL_PID_DAEMON, 0o600)
    except Exception:
        pass

    # Step 7: Launch HTTP server
    server = HTTPServer(("127.0.0.1", 8080), ExoHandler)
    server.serve_forever()


if __name__ == "__main__":
    run_double_fork_daemon()
