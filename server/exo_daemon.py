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
import io
import zipfile
import csv
import base64
import html
import shutil
import datetime
import subprocess
from http.server import HTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

# Base project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from xworlds import config, catalog_index

# Data and catalog paths
CANDIDATES_CSV = config.CANDIDATES_CSV
CANDIDATES_BACKUP_CSV = os.path.join(config.DATA_DIR, "candidates_backup.csv")
STATE_JSON = config.STATE_JSON
ECSV_FILE = config.CANDIDATES_ECSV
INDEX_HTML = config.INDEX_HTML
LOG_FILE = config.LOG_FILE
CATALOG_CACHE_FILE = os.path.join(config.DATA_DIR, "catalog_index.json")

# Process management PID and token paths
PID_DAEMON = config.PID_DAEMON
LOCAL_PID_DAEMON = config.LOCAL_PID_DAEMON
PID_WORKER = config.PID_WORKER
LOCAL_PID_WORKER = config.LOCAL_PID_WORKER
AUTH_TOKEN_FILE = os.path.join(config.DATA_DIR, ".exo_daemon.token")
_ACTIVE_WORKER_PROCS = []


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


def is_worker_scan_active():
    _reap_finished_workers()
    st = load_synchronized_state()
    if str(st.get("status", "")).strip() != "running":
        return False
    return is_pid_alive(st.get("pid"))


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
                "teff_k": row[11],
                "rstar_rsun": row[12],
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
                "teff_k": row[11],
                "rstar_rsun": row[12],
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
    return records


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

    iso_ist = get_ist_iso_timestamp()
    if "last_update" not in st or str(st["last_update"]).endswith("Z"):
        st["last_update"] = iso_ist
    if "last_scan" not in st or str(st["last_scan"]).endswith("Z"):
        st["last_scan"] = st["last_update"]

    records = parse_candidates_dicts()
    st["candidates_count"] = len(records)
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
# NAME: Static Offline HTML Discovery Report Generator
# FORMULA: html_doc = static_template + embedded_cards
# WHAT IT DOES: Builds standalone HTML with embedded Base64 plots or ZIP links
# HOW IT HELPS: Eliminates broken fetch calls when opened offline on phone or PC
# QUANTITIES:
#   relative_paths : True for ZIP relative exports/ paths, False for Base64 PNGs
#   html_bytes     : Encoded UTF-8 HTML document bytes (bytes)
# ---------------------------------------------------------------------
def build_offline_report_html(relative_paths=False):
    # Step 1: Load normalized candidates newest-first
    records = parse_candidates_dicts()
    reversed_records = []
    idx = len(records) - 1
    while idx >= 0:
        reversed_records.append(records[idx])
        idx = (idx - 1)

    gen_time = get_ist_iso_timestamp()
    cards_html = []

    for rec in reversed_records:
        target_esc = html.escape(rec["target"])
        dec_raw = rec["decision"]
        dec_esc = html.escape(dec_raw)
        mode_raw = rec["scan_mode"]

        # Choose left stripe and tag color class
        card_cls = "card"
        tag_cls = "tag"
        if "planet" in dec_raw or "sibling" in dec_raw or "monotransit" in dec_raw or "ctoi" in dec_raw or "ffp" in dec_raw:
            card_cls = "card card-planet"
            tag_cls = "tag tag-planet"
        elif "microlensing" in dec_raw or "anomaly" in dec_raw:
            card_cls = "card card-anomaly"
            tag_cls = "tag tag-anomaly"
        elif "rejected" in dec_raw:
            card_cls = "card card-rejected"
            tag_cls = "tag tag-rejected"

        is_micro = False
        if "microlensing" in dec_raw or mode_raw in ("microlensing", "ogle") or "ffp" in dec_raw or "pspl" in dec_raw:
            is_micro = True
        elif "anomaly" in dec_raw and mode_raw not in ("sibling", "sector", "faint"):
            is_micro = True

        # Format metric cells appropriately for transit vs microlensing
        if is_micro:
            try:
                amp_val = float(rec["depth"])
                peak_mag = (1.0 + amp_val)
                amp_text = str(round(peak_mag, 2)) + "x Peak (+" + str(round(amp_val, 2)) + "x Amp)"
            except Exception:
                amp_text = html.escape(rec["depth"])
            try:
                anom_hr = (float(rec["duration_days"]) * 24.0)
                dur_text = str(round(anom_hr, 2)) + " h"
            except Exception:
                dur_text = html.escape(rec["duration_days"])

            lbl_p = "Timescale tE (d)"
            lbl_d = "Magnification Peak"
            lbl_dur = "Anomaly Duration"
            lbl_sig = "Peak Deviation"
            sig_val = html.escape(rec["sde"]) + " sigma"
        else:
            try:
                dep_val = float(rec["depth"])
                pct_val = round(dep_val * 100.0, 3)
                ppm_val = int(round(dep_val * 1000000.0))
                amp_text = str(pct_val) + "% (" + str(ppm_val) + " ppm)"
            except Exception:
                amp_text = html.escape(rec["depth"])
            try:
                dur_hr = (float(rec["duration_days"]) * 24.0)
                dur_text = str(round(dur_hr, 2)) + " h"
            except Exception:
                dur_text = html.escape(rec["duration_days"])

            lbl_p = "Period (d)"
            lbl_d = "Transit Depth"
            lbl_dur = "Duration"
            lbl_sig = "BLS SDE"
            sig_val = html.escape(rec["sde"])

        # Resolve image source: Base64 inline or relative exports/ path
        img_name = os.path.basename(rec["image_path"])
        fits_name = os.path.basename(rec["fits_path"])
        img_html = ""
        fits_html = ""

        if relative_paths:
            if len(img_name) > 0 and img_name != "none.png":
                rel_img = "exports/" + html.escape(img_name)
                img_html = "<img class='plot-img' src='" + rel_img + "' alt='Diagnostic Plot'>"
            if len(fits_name) > 0 and fits_name != "none.fits":
                rel_fits = "exports/" + html.escape(fits_name)
                fits_html = "<a class='file-link' href='" + rel_fits + "'>Download HLSP FITS</a>"
        else:
            full_img_path = os.path.join(config.EXPORTS_DIR, img_name)
            if len(img_name) > 0 and os.path.exists(full_img_path):
                f_img = open(full_img_path, "rb")
                img_b64 = base64.b64encode(f_img.read()).decode("ascii")
                f_img.close()
                img_html = "<img class='plot-img' src='data:image/png;base64," + img_b64 + "' alt='Diagnostic Plot'>"
            if len(fits_name) > 0:
                fits_html = "<span class='file-link'>HLSP FITS: " + html.escape(fits_name) + "</span>"

        src_esc = html.escape(rec.get("hlsp_source", "none"))
        if is_micro:
            extra_metrics_html = ""
        else:
            rcomp_esc = html.escape(rec.get("r_comp_rjup", "0.0"))
            simbad_esc = html.escape(rec.get("simbad_type", "none"))
            vsx_esc = html.escape(rec.get("vsx_type", "none"))
            exofop_esc = html.escape(rec.get("exofop_status", "none"))
            msec_raw = rec.get("multisector_status", "none")
            xsec_raw = rec.get("extra_sectors_checked", "0")
            try:
                xsec_n = int(float(xsec_raw))
            except Exception:
                xsec_n = 0
            if xsec_n > 0:
                msec_disp = msec_raw + " (" + str(xsec_n) + ")"
            else:
                msec_disp = msec_raw
            msec_esc = html.escape(msec_disp)
            extra_metrics_html = (
                "<div class='metric-item'><span class='metric-label'>R_comp (Rjup)</span><span class='metric-val'>"
                + rcomp_esc
                + "</span></div>"
                + "<div class='metric-item'><span class='metric-label'>SIMBAD / VSX</span><span class='metric-val'>"
                + simbad_esc
                + " / "
                + vsx_esc
                + "</span></div>"
                + "<div class='metric-item'><span class='metric-label'>ExoFOP</span><span class='metric-val'>"
                + exofop_esc
                + "</span></div>"
                + "<div class='metric-item'><span class='metric-label'>Multi-Sector</span><span class='metric-val'>"
                + msec_esc
                + "</span></div>"
            )

        card_block = (
            "<div class='" + card_cls + "'>"
            + "<div class='card-header'>"
            + "<div class='card-title'>" + target_esc + "</div>"
            + "<span class='" + tag_cls + "'>" + dec_esc + "</span>"
            + "</div>"
            + "<div class='metrics-grid'>"
            + "<div class='metric-item'><span class='metric-label'>" + lbl_p + "</span><span class='metric-val'>" + html.escape(rec["period_days"]) + "</span></div>"
            + "<div class='metric-item'><span class='metric-label'>Epoch t0 (d)</span><span class='metric-val'>" + html.escape(rec["t0_days"]) + "</span></div>"
            + "<div class='metric-item'><span class='metric-label'>" + lbl_d + "</span><span class='metric-val'>" + amp_text + "</span></div>"
            + "<div class='metric-item'><span class='metric-label'>" + lbl_dur + "</span><span class='metric-val'>" + dur_text + "</span></div>"
            + "<div class='metric-item'><span class='metric-label'>" + lbl_sig + "</span><span class='metric-val'>" + sig_val + "</span></div>"
            + "<div class='metric-item'><span class='metric-label'>O/E Ratio | Sharp</span><span class='metric-val'>" + html.escape(rec["oe_ratio"]) + " | " + html.escape(rec["box_sharpness"]) + "</span></div>"
            + extra_metrics_html
            + "<div class='metric-item'><span class='metric-label'>Source</span><span class='metric-val'>" + src_esc + "</span></div>"
            + "<div class='metric-item'><span class='metric-label'>RA / Dec (deg)</span><span class='metric-val'>" + html.escape(rec["ra"]) + ", " + html.escape(rec["dec"]) + "</span></div>"
            + "<div class='metric-item'><span class='metric-label'>Mode | Teff (K)</span><span class='metric-val'>" + html.escape(mode_raw) + " | " + html.escape(rec["teff_k"]) + "</span></div>"
            + "</div>"
            + img_html
            + "<div class='card-links'>" + fits_html + "</div>"
            + "</div>"
        )
        cards_html.append(card_block)

    if len(cards_html) == 0:
        cards_body = "<p class='subtitle'>No candidate rows in catalog.</p>"
    else:
        cards_body = "\n".join(cards_html)

    full_html = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>XWorlds Offline Discovery Report</title>
  <style>
    * { box-sizing: border-box; }
    body { background: #0d1117; color: #c9d1d9; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; padding: 12px; line-height: 1.4; }
    .container { max-width: 960px; margin: 0 auto; }
    h1 { color: #58a6ff; font-size: 20px; margin: 0 0 4px 0; }
    .subtitle { color: #8b949e; font-size: 13px; margin: 0 0 12px 0; }
    .card { background: #161b22; border: 1px solid #30363d; border-left: 4px solid #8b949e; border-radius: 8px; padding: 12px; margin-bottom: 14px; }
    .card-planet { border-left-color: #3fb950; }
    .card-anomaly { border-left-color: #f0883e; }
    .card-rejected { border-left-color: #f85149; }
    .card-header { display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; margin-bottom: 8px; }
    .card-title { font-size: 15px; font-weight: 700; color: #f0f6fc; word-break: break-word; }
    .tag { display: inline-block; padding: 2px 7px; border-radius: 4px; font-size: 11px; font-weight: 700; background: #30363d; color: #c9d1d9; white-space: nowrap; }
    .tag-planet { background: #23863633; color: #3fb950; }
    .tag-anomaly { background: #f0883e33; color: #f0883e; }
    .tag-rejected { background: #da363333; color: #f85149; }
    .metrics-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px; font-size: 12px; margin-bottom: 10px; }
    .metric-item { background: #0d1117; border: 1px solid #21262d; border-radius: 4px; padding: 5px 7px; }
    .metric-label { color: #8b949e; font-size: 10px; display: block; }
    .metric-val { color: #f0f6fc; font-weight: 600; word-break: break-word; }
    .plot-img { width: 100%; height: auto; border-radius: 6px; border: 1px solid #30363d; display: block; margin-bottom: 8px; }
    .file-link { color: #58a6ff; font-size: 12px; font-weight: 600; text-decoration: none; }
    .log-details { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 12px; margin-top: 16px; }
    .log-details summary { cursor: pointer; font-weight: 700; color: #58a6ff; font-size: 14px; }
    .log-pre { background: #010409; border: 1px solid #30363d; border-radius: 6px; color: #8b949e; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; padding: 10px; margin-top: 10px; max-height: 360px; overflow-y: auto; white-space: pre-wrap; word-break: break-word; }
  </style>
</head>
<body>
  <div class="container">
    <h1>XWorlds Scientific Discovery Report</h1>
    <p class="subtitle">Static Offline Export | Candidates: """ + str(len(reversed_records)) + """ | Generated: """ + html.escape(gen_time) + """</p>
    """ + cards_body + """
    <details class='log-details'>
      <summary>Worker Telemetry Log</summary>
      <pre class='log-pre'>""" + html.escape(read_worker_telemetry_text()) + """</pre>
    </details>
  </div>
</body>
</html>
"""
    html_bytes = full_html.encode("utf-8")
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

    # Step 3: Add ONLY the PNG and FITS files referenced by candidates.csv (2*N files)
    records = parse_candidates_dicts()
    added_arcs = []
    for rec in records:
        img_name = os.path.basename(rec["image_path"])
        fits_name = os.path.basename(rec["fits_path"])

        if len(img_name) > 0 and img_name != "none.png":
            img_src = os.path.join(config.EXPORTS_DIR, img_name)
            img_arc = "exports/" + img_name
            if os.path.exists(img_src) and img_arc not in added_arcs:
                zf.write(img_src, arcname=img_arc)
                added_arcs.append(img_arc)

        if len(fits_name) > 0 and fits_name != "none.fits":
            fits_src = os.path.join(config.EXPORTS_DIR, fits_name)
            fits_arc = "exports/" + fits_name
            if os.path.exists(fits_src) and fits_arc not in added_arcs:
                zf.write(fits_src, arcname=fits_arc)
                added_arcs.append(fits_arc)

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
        if raw_mode not in ("sibling", "sector", "faint", "microlensing", "ogle"):
            return None, ("Error: Unsupported discovery mode: " + raw_mode + "\n")

        raw_sector = str(params.get("sector", [""])[0]).strip()
        dataset_url = str(params.get("dataset_url", [""])[0]).strip()
        dataset_source = str(params.get("dataset_source", [""])[0]).strip()
        dataset_label = str(params.get("dataset_label", [""])[0]).strip()
        custom_url = str(params.get("custom_url", [""])[0]).strip()
        use_offline = str(params.get("offline", ["0"])[0]).strip().lower() in ("1", "true")

        try:
            scan_offset = max(0, int(params.get("offset", ["0"])[0]))
        except Exception:
            scan_offset = 0

        try:
            scan_targets = max(1, min(50, int(params.get("targets", ["15"])[0])))
        except Exception:
            scan_targets = 15

        scan_sector = 108
        if (not use_offline) and (len(custom_url) == 0):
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

        resolved = {
            "mode": raw_mode,
            "sector": scan_sector,
            "offset": scan_offset,
            "targets": scan_targets,
            "custom_url": custom_url,
            "offline": use_offline,
            "dataset_url": dataset_url,
            "dataset_source": dataset_source,
            "dataset_label": dataset_label
        }
        return resolved, ""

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

        save_state_updates(
            {
                "mode": resolved["mode"],
                "sector": resolved["sector"],
                "offset": resolved["offset"],
                "targets": resolved["targets"],
                "custom_url": resolved["custom_url"],
                "offline": resolved["offline"],
                "dataset_url": resolved["dataset_url"],
                "dataset_source": resolved["dataset_source"],
                "dataset_label": resolved["dataset_label"],
                "status": "running"
            }
        )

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
            str(resolved["targets"])
        ]
        if resolved["custom_url"].startswith("https://"):
            cmd.extend(["--custom-url", resolved["custom_url"]])
        if len(resolved["dataset_url"]) > 0:
            cmd.extend(["--dataset-url", resolved["dataset_url"]])
        if len(resolved["dataset_label"]) > 0:
            cmd.extend(["--dataset-label", resolved["dataset_label"]])
        if len(resolved["dataset_source"]) > 0:
            cmd.extend(["--dataset-source", resolved["dataset_source"]])
        if resolved["offline"]:
            cmd.append("--offline")

        proc = subprocess.Popen(cmd)
        worker_pid = getattr(proc, "pid", None)
        if isinstance(worker_pid, int) and (not isinstance(worker_pid, bool)) and worker_pid > 1:
            _ACTIVE_WORKER_PROCS.append(proc)
            save_state_updates({"pid": worker_pid})

        msg = "OK: Worker scan launched (mode=" + resolved["mode"] + ", targets=" + str(resolved["targets"]) + ")\n"
        send_bytes_response(self, "text/plain; charset=utf-8", msg.encode("utf-8"))

    def do_POST(self):
        u = urlparse(self.path)
        p = u.path
        if p == "/api/scan":
            params = self._parse_post_params(u.query)
            self._execute_scan_request(params)
        else:
            send_bytes_response(self, "text/plain; charset=utf-8", b"Not Found\n", status_code=404)

    def do_GET(self):
        u = urlparse(self.path)
        p = u.path

        # Route 1: Live Web Dashboard HTML
        if p in ("/", "/index.html"):
            if os.path.exists(INDEX_HTML):
                f = open(INDEX_HTML, "rb")
                html_bytes = f.read()
                f.close()
            else:
                html_bytes = b"<html><body><h2>XWorlds</h2></body></html>"
            send_bytes_response(self, "text/html; charset=utf-8", html_bytes)

        # Route 1b: Android PWA Web Manifest, Service Worker, and App Icon
        elif p == "/manifest.json":
            man_path = os.path.join(config.WEB_DIR, "manifest.json")
            if os.path.exists(man_path):
                f = open(man_path, "rb")
                man_bytes = f.read()
                f.close()
            else:
                man_bytes = b'{"name":"XWorlds","display":"standalone","start_url":"/"}'
            send_bytes_response(self, "application/manifest+json; charset=utf-8", man_bytes)

        elif p == "/sw.js":
            sw_path = os.path.join(config.WEB_DIR, "sw.js")
            if os.path.exists(sw_path):
                f = open(sw_path, "rb")
                sw_bytes = f.read()
                f.close()
            else:
                sw_bytes = b""
            send_bytes_response(self, "application/javascript; charset=utf-8", sw_bytes)

        elif p == "/icon.svg":
            icon_path = os.path.join(config.WEB_DIR, "icon.svg")
            if os.path.exists(icon_path):
                f = open(icon_path, "rb")
                icon_bytes = f.read()
                f.close()
            else:
                icon_bytes = b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"></svg>'
            send_bytes_response(self, "image/svg+xml", icon_bytes)

        # Route 2: Synchronized State and Status JSON endpoint
        elif p in ("/api/state", "/api/status"):
            st = load_synchronized_state()
            state_bytes = json.dumps(st, indent=2).encode("utf-8")
            send_bytes_response(self, "application/json", state_bytes)

        # Route 2b: Auto-Updating Live Catalog Releases Index
        elif p == "/api/catalog_options":
            params = parse_qs(u.query)
            force_ref = params.get("refresh", ["0"])[0] in ("1", "true")
            catalog_data = catalog_index.discover_live_catalog_options(
                CATALOG_CACHE_FILE,
                force_refresh=force_ref,
                ttl_hours=6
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
        elif p == "/api/scan":
            params = parse_qs(u.query)
            self._execute_scan_request(params)

        # Route 9: Stop Active Worker Scan Only (Daemon Remains Running)
        elif p == "/api/stop_scan":
            killed_count = 0
            pids_to_stop = []
            for pf in (PID_WORKER, LOCAL_PID_WORKER):
                if os.path.exists(pf):
                    try:
                        f_p = open(pf, "r")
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

            cur_daemon_pid = os.getpid()
            for wpid in pids_to_stop:
                if wpid != cur_daemon_pid:
                    try:
                        os.kill(wpid, signal.SIGTERM)
                        killed_count = (killed_count + 1)
                    except Exception:
                        pass

            save_state_updates({"status": "idle", "pid": None, "current_target": "none"})
            msg = "OK: Stopped active worker scan processes (" + str(killed_count) + ")\n"
            send_bytes_response(self, "text/plain; charset=utf-8", msg.encode("utf-8"))

        # Route 10: Clear Candidate Cards With Automatic CSV Backup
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

            save_state_updates({"candidates_count": 0})
            send_bytes_response(self, "text/plain; charset=utf-8", b"OK: Cards cleared (backup saved)\n")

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
            for pf in (PID_DAEMON, LOCAL_PID_DAEMON):
                if os.path.exists(pf):
                    try:
                        os.unlink(pf)
                    except Exception:
                        pass
            os.kill(os.getpid(), signal.SIGTERM)

        # Route 14: Serve Static Plots, FITS Files, and Web Assets Safely
        else:
            filename = p.lstrip("/")
            if filename.startswith("exports/"):
                filename = filename[len("exports/"):]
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
                if filename.endswith(".png"):
                    ctype = "image/png"
                elif filename.endswith(".fits"):
                    ctype = "application/fits"
                elif filename.endswith(".csv"):
                    ctype = "text/csv"
                elif filename.endswith(".html"):
                    ctype = "text/html; charset=utf-8"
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
# NAME: POSIX Double-Fork Process Detachment
# FORMULA: child_pid = os.fork()
# WHAT IT DOES: Double-forks current process and redirects stdio to /dev/null
# HOW IT HELPS: Runs HTTP server independently in mobile PRoot background
# QUANTITIES:
#   pid_str : Process ID of active daemon (string)
# ---------------------------------------------------------------------
def run_double_fork_daemon():
    get_or_create_token()
    stop_previous_daemon_instances()

    first_pid = os.fork()
    if first_pid > 0:
        sys.exit(0)

    os.setsid()

    second_pid = os.fork()
    if second_pid > 0:
        sys.exit(0)

    devnull_fd = os.open(os.devnull, os.O_RDWR)
    os.dup2(devnull_fd, 0)
    os.dup2(devnull_fd, 1)
    os.dup2(devnull_fd, 2)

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

    server = HTTPServer(("127.0.0.1", 8080), ExoHandler)
    server.serve_forever()


if __name__ == "__main__":
    run_double_fork_daemon()
