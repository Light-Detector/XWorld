# =====================================================================
# FILE: data_fetch.py
# WHAT IT IS: NASA data retrieval and TAP archive integration module
# WHAT IT DOES: Slices manifests, queries TOI catalogs, and streams FITS to RAM
# HOW IT HELPS: Acquires real telescope observations safely over mobile links
# =====================================================================

import os
import sys
import io
import re
import csv
import json
import math
import time
import socket
import datetime
import subprocess
import urllib.parse
import astropy.io.fits as fits
from astropy.table import Table
import numpy as np

try:
    from xworlds import config, vetting, catalog_index
except ImportError:
    import config
    import vetting
    import catalog_index

LAST_OGLE_ERROR = ""
LAST_MAST_ERROR = ""
_LAST_PARSED_MAG_REF = None
LAST_OGLE_QUALITY = {"seeing": None, "sky": None, "mag_ref": None}

EXOFOP_TOI_CSV_URL = "https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=csv"
NASA_TAP_TOI_CSV_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
    "query=select+tid,toi,pl_orbper,pl_tranmid,pl_trandurh,pl_trandep,"
    "tfopwg_disp,ra,dec,st_teff,st_rad+from+toi+where+pl_orbper+is+not+null+"
    "order+by+toi+desc&format=csv"
)
_DEFAULT_DATA_DIR = config.DATA_DIR
_DEFAULT_TOI_CACHE_FILE = os.path.join(_DEFAULT_DATA_DIR, "toi_cache.csv")
_DEFAULT_STATE_JSON = config.STATE_JSON
TOI_CACHE_FILE = _DEFAULT_TOI_CACHE_FILE
TOI_CACHE_TTL_HOURS = 24.0

CF_IPV4_DOH = "https://1.1.1.1/dns-query"
GOOGLE_IPV4_DOH = "https://8.8.8.8/dns-query"
CF_IPV6_DOH = "https://[2606:4700:4700::1111]/dns-query"
GOOGLE_IPV6_DOH = "https://[2001:4860:4860::8888]/dns-query"
DIRECT_IPV4_DNS_SERVERS = "1.1.1.1,8.8.8.8"

DOH_RESOLVER_CANDIDATES = [
    "",
    CF_IPV4_DOH,
    GOOGLE_IPV4_DOH,
    CF_IPV6_DOH,
    GOOGLE_IPV6_DOH,
]

DOH_RESOLVER_LABELS = {
    "": "System DNS (Dual-Stack Happy Eyeballs)",
    CF_IPV4_DOH: "Cloudflare IPv4 DoH (https://1.1.1.1/dns-query)",
    GOOGLE_IPV4_DOH: "Google IPv4 DoH (https://8.8.8.8/dns-query)",
    CF_IPV6_DOH: "Cloudflare IPv6 DoH (https://[2606:4700:4700::1111]/dns-query)",
    GOOGLE_IPV6_DOH: "Google IPv6 DoH (https://[2001:4860:4860::8888]/dns-query)",
}

_ACTIVE_DOH_URL = ""
_TELEMETRY_LOG_PATH = None
_STATE_JSON_PATH = config.STATE_JSON
_PERSIST_DOH_ENABLED = False
_LOGGED_ROUTE_LABEL = ""
_HOST_IPV4_CACHE = {}
_HOST_IPV4_CACHE_TTL_SEC = 900.0
_MIRROR_HOST_PAIRS = {
    "ogle.astrouw.edu.pl": "www.astrouw.edu.pl",
    "www.astrouw.edu.pl": "ogle.astrouw.edu.pl",
}


def clear_host_ipv4_cache():
    # Clear cached IPv4 host addresses.
    _HOST_IPV4_CACHE.clear()


def _is_valid_ipv4_addr(ip_str):
    if not ip_str:
        return False
    clean = str(ip_str).strip()
    parts = clean.split(".")
    if len(parts) != 4:
        return False
    for part in parts:
        if not part.isdigit():
            return False
        val = int(part)
        if val < 0 or val > 255:
            return False
    return True


def _is_safe_hostname(host):
    if not host:
        return False
    clean = str(host).strip()
    if len(clean) == 0 or len(clean) > 253:
        return False
    for ch in clean:
        if not (ch.isalnum() or ch in (".", "-")):
            return False
    return True


def _extract_url_from_curl_args(cmd_args):
    idx = len(cmd_args) - 1
    while idx >= 0:
        tok = str(cmd_args[idx]).strip()
        if tok.startswith("https://") or tok.startswith("http://"):
            if idx == 0 or str(cmd_args[idx - 1]).strip() != "--doh-url":
                return tok
        idx = idx - 1
    return ""


def _extract_host_port_from_url(url_str):
    clean = str(url_str or "").strip()
    if len(clean) == 0:
        return "", 0
    try:
        parsed = urllib.parse.urlsplit(clean)
    except Exception:
        return "", 0
    host = str(parsed.hostname or "").strip().lower()
    if len(host) == 0 or host == "localhost" or _is_valid_ipv4_addr(host):
        return "", 0
    if parsed.port is not None:
        port = int(parsed.port)
    elif str(parsed.scheme).lower() == "https":
        port = 443
    else:
        port = 80
    return host, port


def _get_cached_host_ipv4(host):
    clean = str(host or "").strip().lower()
    if len(clean) == 0:
        return ""
    entry = _HOST_IPV4_CACHE.get(clean)
    if entry is None:
        return ""
    ip_val, ts_val = entry
    if (time.time() - float(ts_val)) >= _HOST_IPV4_CACHE_TTL_SEC:
        _HOST_IPV4_CACHE.pop(clean, None)
        return ""
    return ip_val


def _cache_host_ipv4(host, ip_str):
    clean = str(host or "").strip().lower()
    if len(clean) == 0 or clean == "localhost" or _is_valid_ipv4_addr(clean):
        return
    if _is_valid_ipv4_addr(ip_str):
        _HOST_IPV4_CACHE[clean] = (str(ip_str).strip(), time.time())


def _evict_cached_host_ipv4(host):
    clean = str(host or "").strip().lower()
    if len(clean) > 0:
        _HOST_IPV4_CACHE.pop(clean, None)


def _build_resolve_entries_for_url(url_str):
    host, port = _extract_host_port_from_url(url_str)
    if len(host) == 0 or port <= 0:
        return []
    entries = []
    ip_main = _get_cached_host_ipv4(host)
    if len(ip_main) > 0:
        entries.append(host + ":" + str(port) + ":" + ip_main)
    mirror_host = _MIRROR_HOST_PAIRS.get(host, "")
    if len(mirror_host) > 0:
        ip_mir = _get_cached_host_ipv4(mirror_host)
        if len(ip_mir) > 0:
            entries.append(mirror_host + ":" + str(port) + ":" + ip_mir)
    return entries


def _extract_ipv4_from_doh_json(raw_val):
    txt = _decode_proc_text(raw_val).strip()
    if len(txt) == 0:
        return ""
    try:
        payload = json.loads(txt)
    except Exception:
        return ""
    if not isinstance(payload, dict):
        return ""
    answers = payload.get("Answer", [])
    if not isinstance(answers, list):
        return ""
    for ans in answers:
        if not isinstance(ans, dict):
            continue
        try:
            rec_type = int(ans.get("type", 0))
        except Exception:
            rec_type = 0
        if rec_type == 1:
            cand_ip = str(ans.get("data", "")).strip()
            if _is_valid_ipv4_addr(cand_ip):
                return cand_ip
    return ""


def _resolve_host_ipv4_a_only(host):
    # Resolve only IPv4 A records to avoid curl 7.68 DoH AAAA stalls.
    clean = str(host or "").strip().lower()
    if (not _is_safe_hostname(clean)) or clean == "localhost" or _is_valid_ipv4_addr(clean):
        return ""
    cached = _get_cached_host_ipv4(clean)
    if len(cached) > 0:
        return cached

    doh_queries = [
        [
            "curl", "-4", "-s", "-S", "--connect-timeout", "4", "--max-time", "5",
            "https://8.8.8.8/resolve?name=" + clean + "&type=A"
        ],
        [
            "curl", "-4", "-s", "-S", "--connect-timeout", "4", "--max-time", "5",
            "-H", "accept: application/dns-json",
            "https://1.1.1.1/dns-query?name=" + clean + "&type=A"
        ],
    ]
    for q_cmd in doh_queries:
        try:
            proc_q = subprocess.run(
                q_cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=7.0
            )
            if int(proc_q.returncode) == 0:
                ip_found = _extract_ipv4_from_doh_json(getattr(proc_q, "stdout", b""))
                if len(ip_found) > 0:
                    _cache_host_ipv4(clean, ip_found)
                    return ip_found
        except Exception:
            pass

    # Fall back to system AF_INET lookup only when subprocess.run is unmocked.
    is_real_subproc = (
        getattr(subprocess.run, "__module__", "") == "subprocess"
        and getattr(subprocess.run, "__name__", "") == "run"
    )
    if is_real_subproc:
        try:
            infos = socket.getaddrinfo(clean, None, socket.AF_INET, socket.SOCK_STREAM)
            for info in infos:
                if len(info) >= 5 and len(info[4]) >= 1:
                    ip_sock = str(info[4][0]).strip()
                    if _is_valid_ipv4_addr(ip_sock):
                        _cache_host_ipv4(clean, ip_sock)
                        return ip_sock
        except Exception:
            pass
    return ""


def set_toi_cache_path(path=None):
    global TOI_CACHE_FILE
    if path is not None and len(str(path).strip()) > 0:
        TOI_CACHE_FILE = str(path).strip()
    else:
        TOI_CACHE_FILE = _DEFAULT_TOI_CACHE_FILE


def reset_network_route_log():
    global _LOGGED_ROUTE_LABEL
    _LOGGED_ROUTE_LABEL = ""


def _is_valid_doh_url(doh_url):
    return catalog_index.is_valid_doh_url(doh_url)


def _is_valid_ipv4_doh_url(doh_url):
    return _is_valid_doh_url(doh_url)


def set_state_json_path(state_path):
    global _STATE_JSON_PATH
    global _PERSIST_DOH_ENABLED
    if state_path and len(str(state_path).strip()) > 0:
        _STATE_JSON_PATH = str(state_path).strip()
        _PERSIST_DOH_ENABLED = True
    else:
        _STATE_JSON_PATH = config.STATE_JSON
        _PERSIST_DOH_ENABLED = False


def get_persisted_doh_url(state_path=None):
    target_path = _STATE_JSON_PATH
    if state_path and len(str(state_path).strip()) > 0:
        target_path = str(state_path).strip()
    elif _STATE_JSON_PATH == _DEFAULT_STATE_JSON and config.STATE_JSON != _DEFAULT_STATE_JSON:
        target_path = config.STATE_JSON
    if not os.path.exists(target_path):
        return ""
    try:
        f_st = open(target_path, "r", encoding="utf-8")
        st_obj = json.load(f_st)
        f_st.close()
        if isinstance(st_obj, dict) and "doh_url" in st_obj:
            raw_cand = st_obj.get("doh_url", "")
            if raw_cand is None:
                cand = ""
            else:
                cand = str(raw_cand)
            if _is_valid_doh_url(cand):
                return cand
    except Exception:
        pass
    return ""


def load_persisted_doh_url(state_path=None):
    global _ACTIVE_DOH_URL
    doh_val = get_persisted_doh_url(state_path=state_path)
    if len(doh_val) > 0 and _is_valid_doh_url(doh_val):
        _ACTIVE_DOH_URL = doh_val
    elif not _is_valid_doh_url(_ACTIVE_DOH_URL):
        _ACTIVE_DOH_URL = ""
    return str(_ACTIVE_DOH_URL)


def _persist_working_doh_url(doh_url, state_path=None):
    target_path = _STATE_JSON_PATH
    if state_path and len(str(state_path).strip()) > 0:
        target_path = str(state_path).strip()
    elif (not _PERSIST_DOH_ENABLED) and (config.STATE_JSON != _DEFAULT_STATE_JSON):
        target_path = config.STATE_JSON
    elif not _PERSIST_DOH_ENABLED:
        return
    clean_doh = str(doh_url or "").strip()
    if not _is_valid_doh_url(clean_doh):
        clean_doh = ""
    if not os.path.exists(target_path):
        return
    try:
        f_in = open(target_path, "r", encoding="utf-8")
        st_obj = json.load(f_in)
        f_in.close()
        if not isinstance(st_obj, dict):
            return
        st_obj["doh_url"] = clean_doh
        tmp_path = target_path + ".doh.tmp"
        f_out = open(tmp_path, "w", encoding="utf-8")
        json.dump(st_obj, f_out, indent=2)
        f_out.close()
        os.replace(tmp_path, target_path)
    except Exception:
        pass


def set_telemetry_log_path(log_path):
    global _TELEMETRY_LOG_PATH
    if log_path is not None and len(str(log_path).strip()) > 0:
        _TELEMETRY_LOG_PATH = str(log_path).strip()
    else:
        _TELEMETRY_LOG_PATH = None


def _get_resolver_label(resolver_url):
    key = str(resolver_url)
    if key in DOH_RESOLVER_LABELS:
        return DOH_RESOLVER_LABELS[key]
    if len(key) == 0:
        return "system DNS"
    return key


# ---------------------------------------------------------------------
# NAME: Telemetry Log Writer
# FORMULA: line = "[" + hms_ist + "] " + message
# WHAT IT DOES: Prints IST log lines and appends them to active telemetry log
# HOW IT HELPS: Surfaces DNS switches, cache hits, and curl error codes in UI
# QUANTITIES:
#   message : Event or error text to record (string)
# ---------------------------------------------------------------------
def _log_telemetry(message):
    # Step 1: Format IST log line matching worker telemetry format
    ist_tz = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    hms_str = datetime.datetime.now(ist_tz).strftime("%H:%M:%S IST")
    formatted_line = "[" + hms_str + "] " + str(message)
    print(formatted_line, flush=True)

    # Step 2: Append message only when telemetry log path is explicitly enabled
    target_log = _TELEMETRY_LOG_PATH
    if target_log is not None:
        clean_target = str(target_log).strip()
        if len(clean_target) > 0:
            try:
                log_dir = os.path.dirname(clean_target)
                if len(log_dir) > 0:
                    os.makedirs(log_dir, exist_ok=True)
                f_log = open(clean_target, "a", encoding="utf-8")
                f_log.write(formatted_line + "\n")
                f_log.close()
            except Exception as log_err:
                print("Telemetry log write failed:", log_err, flush=True)


def _log_dns_switch(resolver_url):
    label = _get_resolver_label(resolver_url)
    _log_telemetry("Network DNS switched to: " + label)


def _log_selected_route(resolver_url, custom_label=""):
    global _LOGGED_ROUTE_LABEL
    if custom_label and len(str(custom_label).strip()) > 0:
        label = str(custom_label).strip()
    else:
        label = _get_resolver_label(resolver_url)
    if _LOGGED_ROUTE_LABEL != label:
        _LOGGED_ROUTE_LABEL = label
        _log_telemetry("Network route selected: " + label)


def _build_curl_cmd_for_resolver(
    cmd_args,
    doh_url,
    timeout_sec,
    resolve_entries=None,
    dns_servers=None,
    ip_family=""
):
    base_args = list(cmd_args)
    if len(base_args) == 0 or base_args[0] != "curl":
        base_args.insert(0, "curl")

    clean_args = ["curl"]
    if ip_family == "-4":
        clean_args.append("-4")
    elif ip_family == "-6":
        clean_args.append("-6")
    else:
        clean_args.extend(["--happy-eyeballs-timeout-ms", "200"])
    clean_args.append("-L")

    idx = 1
    while idx < len(base_args):
        tok = str(base_args[idx])
        if tok in ("-4", "--ipv4", "-6", "--ipv6", "-L", "--location"):
            idx = (idx + 1)
            continue
        if tok in ("--doh-url", "--resolve", "--dns-servers", "--happy-eyeballs-timeout-ms"):
            idx = (idx + 2)
            continue
        if (
            tok.startswith("--doh-url=")
            or tok.startswith("--resolve=")
            or tok.startswith("--dns-servers=")
            or tok.startswith("--happy-eyeballs-timeout-ms=")
        ):
            idx = (idx + 1)
            continue
        clean_args.append(tok)
        idx = (idx + 1)

    has_max_time = False
    has_connect_timeout = False
    for tok in clean_args[1:]:
        if tok == "--max-time" or tok == "-m" or tok.startswith("--max-time="):
            has_max_time = True
        elif tok == "--connect-timeout" or tok.startswith("--connect-timeout="):
            has_connect_timeout = True

    insert_pos = len(clean_args)
    if "-L" in clean_args:
        insert_pos = clean_args.index("-L") + 1

    if resolve_entries:
        for res_entry in resolve_entries:
            clean_args.insert(insert_pos, "--resolve")
            clean_args.insert(insert_pos + 1, str(res_entry))
            insert_pos = (insert_pos + 2)
    elif dns_servers and len(str(dns_servers).strip()) > 0:
        clean_args.insert(insert_pos, "--dns-servers")
        clean_args.insert(insert_pos + 1, str(dns_servers).strip())
        insert_pos = (insert_pos + 2)
    elif doh_url and len(doh_url) > 0 and _is_valid_doh_url(doh_url):
        clean_args.insert(insert_pos, "--doh-url")
        clean_args.insert(insert_pos + 1, doh_url)
        insert_pos = (insert_pos + 2)

    if timeout_sec is not None:
        safe_t = max(1, int(timeout_sec))
    else:
        safe_t = 15

    if not has_connect_timeout:
        safe_conn = max(2, min(safe_t, 6))
        if safe_t < 2:
            safe_conn = 1
        clean_args.insert(insert_pos, "--connect-timeout")
        clean_args.insert(insert_pos + 1, str(safe_conn))
        insert_pos = (insert_pos + 2)

    if (not has_max_time) and (timeout_sec is not None):
        clean_args.insert(insert_pos, "--max-time")
        clean_args.insert(insert_pos + 1, str(safe_t))

    return clean_args


_NON_RETRYABLE_LOCAL_CURL_RCS = (1, 2, 3, 4, 23, 26, 27, 37, 43)


def _execute_single_curl(attempt_cmd, timeout_sec, text_mode):
    if timeout_sec is not None:
        proc_timeout = max(2.0, float(timeout_sec) + 5.0)
    else:
        proc_timeout = 20.0

    try:
        # Close child stdin with DEVNULL to prevent curl reads from daemon pipes.
        if text_mode:
            proc = subprocess.run(
                attempt_cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=proc_timeout
            )
        else:
            proc = subprocess.run(
                attempt_cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=proc_timeout
            )
        return proc
    except subprocess.TimeoutExpired:
        if text_mode:
            empty_out = ""
            err_txt = "curl subprocess timeout"
        else:
            empty_out = b""
            err_txt = b"curl subprocess timeout"
        return subprocess.CompletedProcess(attempt_cmd, 28, empty_out, err_txt)


def _extract_proc_http_code(proc_obj, check_stdout=False):
    if proc_obj is None:
        return 0
    http_code = _extract_http_status_from_headers(getattr(proc_obj, "stderr", b""))
    if http_code == 0 and check_stdout:
        http_code = _extract_http_status_from_headers(getattr(proc_obj, "stdout", b""))
    return http_code


def _is_retryable_curl_failure(proc_obj, retry_http0=False, check_stdout=False):
    if proc_obj is None:
        return True
    rc = int(proc_obj.returncode)
    # Stop retries on local CLI, argument, read, or write errors.
    if rc in _NON_RETRYABLE_LOCAL_CURL_RCS:
        return False
    if rc in (6, 7, 28, 35, 56):
        return True
    if retry_http0:
        http_code = _extract_proc_http_code(proc_obj, check_stdout=check_stdout)
        if http_code == 0:
            return True
    return False


def _compute_budget_timeout(t_start, budget_sec, timeout_sec, min_rem_sec=1.0):
    if budget_sec is None:
        return True, timeout_sec
    rem_s = float(budget_sec) - (time.time() - t_start)
    if rem_s <= float(min_rem_sec):
        return False, 0
    if timeout_sec is not None:
        return True, max(2, min(int(timeout_sec), int(math.ceil(rem_s))))
    return True, max(2, int(math.ceil(rem_s)))


# ---------------------------------------------------------------------
# NAME: Centralized Dual-Stack Happy Eyeballs & Multi-DoH Curl Runner
# FORMULA: system DNS -> 1.1.1.1 -> 8.8.8.8 -> [2606:4700:4700::1111] -> [2001:4860:4860::8888] -> -4/-6 fallbacks
# WHAT IT DOES: Runs dual-stack curl with Happy Eyeballs, multi-DoH failover, and route invalidation
# HOW IT HELPS: Keeps NASA, MAST, and OGLE online across Wi-Fi, 5G, and mobile hotspots
# QUANTITIES:
#   cmd_args    : Base curl command argument list (list)
#   timeout_sec : Request timeout bound in seconds (integer, s)
#   text_mode   : Decode stdout/stderr as text when True, bytes when False (boolean)
#   proc        : CompletedProcess object returned by curl execution
# ---------------------------------------------------------------------
def run_curl_with_dns_fallback(cmd_args, timeout_sec=15, text_mode=True, budget_sec=None):
    global _ACTIVE_DOH_URL

    # Step 1: Build resolver list starting with cached route, then system DNS and DoH chain
    t_budget_start = time.time()
    current_active = str(_ACTIVE_DOH_URL).strip()
    if not _is_valid_doh_url(current_active):
        current_active = ""
        _ACTIVE_DOH_URL = ""

    candidates = [current_active]
    for cand in DOH_RESOLVER_CANDIDATES:
        if cand not in candidates:
            candidates.append(cand)

    has_header_dump = ("-D" in cmd_args) or ("-I" in cmd_args) or ("-sI" in cmd_args)
    is_head_cmd = ("-I" in cmd_args) or ("-sI" in cmd_args)
    target_url = _extract_url_from_curl_args(cmd_args)
    target_host, _ = _extract_host_port_from_url(target_url)

    # Step 1b: Reuse cached IPv4 A-record mapping when available
    if len(target_host) > 0 and len(_get_cached_host_ipv4(target_host)) > 0:
        cached_entries = _build_resolve_entries_for_url(target_url)
        if len(cached_entries) > 0:
            _, cached_timeout = _compute_budget_timeout(
                t_budget_start,
                budget_sec,
                timeout_sec,
                min_rem_sec=-999999.0
            )
            cached_cmd = _build_curl_cmd_for_resolver(
                cmd_args,
                "",
                cached_timeout,
                resolve_entries=cached_entries
            )
            cached_proc = _execute_single_curl(cached_cmd, cached_timeout, text_mode)
            cached_retryable = _is_retryable_curl_failure(
                cached_proc,
                retry_http0=has_header_dump,
                check_stdout=is_head_cmd
            )
            if not cached_retryable:
                return cached_proc
            _evict_cached_host_ipv4(target_host)
            if int(cached_proc.returncode) in _NON_RETRYABLE_LOCAL_CURL_RCS:
                return cached_proc

    # Step 2: Try dual-stack Happy Eyeballs across system DNS and multi-DoH chain
    last_proc = None
    best_rc0_proc = None
    for idx_cand, cand_doh in enumerate(candidates):
        if idx_cand > 0:
            has_budget, eff_timeout = _compute_budget_timeout(
                t_budget_start,
                budget_sec,
                timeout_sec,
                min_rem_sec=1.0
            )
            if not has_budget:
                break
        else:
            _, eff_timeout = _compute_budget_timeout(
                t_budget_start,
                budget_sec,
                timeout_sec,
                min_rem_sec=-999999.0
            )

        attempt_cmd = _build_curl_cmd_for_resolver(cmd_args, cand_doh, eff_timeout)
        proc = _execute_single_curl(attempt_cmd, eff_timeout, text_mode)
        last_proc = proc
        rc = int(proc.returncode)
        raw_out = getattr(proc, "stdout", None)
        has_body = (raw_out is not None) and (len(raw_out) > 0)
        if rc == 0 and has_body and best_rc0_proc is None:
            best_rc0_proc = proc

        retryable = _is_retryable_curl_failure(
            proc,
            retry_http0=has_header_dump,
            check_stdout=is_head_cmd
        )
        if not retryable:
            if rc == 0 and idx_cand > 0:
                _ACTIVE_DOH_URL = cand_doh
                _persist_working_doh_url(cand_doh)
                _log_dns_switch(cand_doh)
            return proc

        is_retry_code = (rc in (6, 7, 28, 35, 56))
        is_local_error = (rc in _NON_RETRYABLE_LOCAL_CURL_RCS)
        http_val = _extract_proc_http_code(proc, check_stdout=is_head_cmd)
        is_retryable_hdr0 = (has_header_dump and http_val == 0)

        if idx_cand == 0 and len(current_active) > 0 and (is_retry_code or is_retryable_hdr0) and (not is_local_error):
            # Invalidate stale cached route immediately after network error.
            _ACTIVE_DOH_URL = ""
            _persist_working_doh_url("")
            current_active = ""
            if len(target_host) > 0:
                _evict_cached_host_ipv4(target_host)

        if is_local_error or ((not is_retry_code) and (not is_retryable_hdr0)):
            return proc

    if best_rc0_proc is not None:
        return best_rc0_proc

    # Step 3: Run explicit -4 and -6 last-resort fallbacks after dual-stack fails
    fallback_specs = [
        ("-4", "", None),
        ("-4", CF_IPV4_DOH, None),
        ("-4", GOOGLE_IPV4_DOH, None),
    ]
    if len(target_host) > 0:
        fallback_specs.append(("-4", "", DIRECT_IPV4_DNS_SERVERS))
    fallback_specs.extend([
        ("-6", "", None),
        ("-6", CF_IPV6_DOH, None),
        ("-6", GOOGLE_IPV6_DOH, None),
    ])

    for fb_family, fb_doh, fb_dns in fallback_specs:
        can_fb, fb_timeout = _compute_budget_timeout(
            t_budget_start,
            budget_sec,
            timeout_sec,
            min_rem_sec=1.5
        )
        if not can_fb:
            break
        fb_cmd = _build_curl_cmd_for_resolver(
            cmd_args,
            fb_doh,
            fb_timeout,
            dns_servers=fb_dns,
            ip_family=fb_family
        )
        fb_proc = _execute_single_curl(fb_cmd, fb_timeout, text_mode)
        fb_rc = int(fb_proc.returncode)
        if fb_dns is not None and fb_rc == 2:
            continue
        last_proc = fb_proc
        fb_retryable = _is_retryable_curl_failure(
            fb_proc,
            retry_http0=has_header_dump,
            check_stdout=is_head_cmd
        )
        if not fb_retryable:
            if fb_rc == 0:
                if fb_doh and len(fb_doh) > 0:
                    _ACTIVE_DOH_URL = fb_doh
                    _persist_working_doh_url(fb_doh)
                    _log_dns_switch(fb_doh)
                else:
                    _ACTIVE_DOH_URL = ""
                    _persist_working_doh_url("")
            return fb_proc
        fb_is_retry = (fb_rc in (6, 7, 28, 35, 56))
        fb_is_local = (fb_rc in _NON_RETRYABLE_LOCAL_CURL_RCS)
        fb_http = _extract_proc_http_code(fb_proc, check_stdout=is_head_cmd)
        if fb_is_local or ((not fb_is_retry) and (not (has_header_dump and fb_http == 0))):
            return fb_proc

    if len(target_host) > 0:
        can_resolve_a, resolve_timeout = _compute_budget_timeout(
            t_budget_start,
            budget_sec,
            timeout_sec,
            min_rem_sec=1.5
        )
        if can_resolve_a:
            resolved_ip = _resolve_host_ipv4_a_only(target_host)
            if len(resolved_ip) > 0:
                mirror_host = _MIRROR_HOST_PAIRS.get(target_host, "")
                if len(mirror_host) > 0 and len(_get_cached_host_ipv4(mirror_host)) == 0:
                    _resolve_host_ipv4_a_only(mirror_host)
                res_entries = _build_resolve_entries_for_url(target_url)
                if len(res_entries) > 0:
                    res_cmd = _build_curl_cmd_for_resolver(
                        cmd_args,
                        "",
                        resolve_timeout,
                        resolve_entries=res_entries,
                        ip_family="-4"
                    )
                    res_proc = _execute_single_curl(res_cmd, resolve_timeout, text_mode)
                    if int(res_proc.returncode) != 2:
                        last_proc = res_proc
                        res_retryable = _is_retryable_curl_failure(
                            res_proc,
                            retry_http0=has_header_dump,
                            check_stdout=is_head_cmd
                        )
                        if not res_retryable:
                            if int(res_proc.returncode) == 0:
                                _ACTIVE_DOH_URL = ""
                                _persist_working_doh_url("")
                            return res_proc
                    _evict_cached_host_ipv4(target_host)

    return last_proc


# ---------------------------------------------------------------------
# NAME: Unified Dual-Stack Resilient Curl Transport
# FORMULA: fetch_url_resilient -> curl --happy-eyeballs-timeout-ms 200 [multi-DoH failover] -> dict
# WHAT IT DOES: Executes GET, POST, HEAD, or range requests over dual-stack and fallback routes
# HOW IT HELPS: Keeps MAST, ExoFOP, TAP, and OGLE working across Wi-Fi, 5G, and mobile hotspots
# QUANTITIES:
#   url             : Target HTTP or HTTPS URL (string)
#   output_path     : Optional file path to save downloaded payload (string or None)
#   connect_timeout : TCP/TLS connect timeout in seconds (integer, s)
#   max_time        : Total transfer timeout in seconds (integer, s)
#   head_only       : Perform HTTP HEAD request when True (boolean)
#   post_data       : Optional POST request payload (str, bytes, dict, or None)
#   headers         : Optional HTTP headers list or dict (list, dict, or None)
#   result          : Dictionary with ok, rc, http_code, text, bytes, route, error
# ---------------------------------------------------------------------
def fetch_url_resilient(
    url,
    output_path=None,
    connect_timeout=6,
    max_time=15,
    head_only=False,
    post_data=None,
    headers=None,
    byte_range=None,
    text_mode=True,
    budget_sec=None
):
    global _ACTIVE_DOH_URL

    target_url = str(url or "").strip()
    if (not target_url.startswith("https://")) and (not target_url.startswith("http://")):
        return {
            "ok": False,
            "rc": -1,
            "http_code": 0,
            "text": "",
            "bytes": b"",
            "headers": "",
            "route": "",
            "doh_url": "",
            "stderr_error": "",
            "error": "rc=-1, http=0, invalid URL scheme"
        }

    safe_conn = max(1, int(connect_timeout))
    safe_max = max(safe_conn, int(max_time))
    # Enable -S with -s so curl reports short error details to stderr.
    cmd = [
        "curl",
        "--happy-eyeballs-timeout-ms",
        "200",
        "-s",
        "-S",
        "-L",
        "--connect-timeout",
        str(safe_conn),
        "--max-time",
        str(safe_max)
    ]

    if head_only:
        cmd.append("-I")
    else:
        cmd.extend(["-D", "/dev/stderr"])

    if byte_range and len(str(byte_range).strip()) > 0:
        cmd.extend(["-r", str(byte_range).strip()])

    if headers is not None:
        if isinstance(headers, dict):
            for hk, hv in headers.items():
                cmd.extend(["-H", str(hk) + ": " + str(hv)])
        elif isinstance(headers, (list, tuple)):
            for h_line in headers:
                cmd.extend(["-H", str(h_line)])

    if post_data is not None:
        if isinstance(post_data, dict):
            post_str = urllib.parse.urlencode(post_data)
        elif isinstance(post_data, bytes):
            post_str = post_data.decode("utf-8", errors="replace")
        else:
            post_str = str(post_data)
        # Use --data-raw so leading @ characters send literal bytes instead of reading files.
        cmd.extend(["-X", "POST", "--data-raw", post_str])

    if output_path and len(str(output_path).strip()) > 0:
        out_p = str(output_path).strip()
        out_dir = os.path.dirname(os.path.abspath(out_p))
        if len(out_dir) > 0:
            os.makedirs(out_dir, exist_ok=True)
        cmd.extend(["-o", out_p])
    else:
        out_p = ""

    cmd.append(target_url)

    eff_budget = budget_sec
    if eff_budget is None:
        # Cap total fallback wall time so unreachable hosts do not stall for minutes.
        eff_budget = max(20.0, float(safe_max) * 2.0)

    try:
        proc = run_curl_with_dns_fallback(cmd, safe_max, text_mode=text_mode, budget_sec=eff_budget)
    except Exception as exc_curl:
        return {
            "ok": False,
            "rc": -1,
            "http_code": 0,
            "text": "",
            "bytes": b"",
            "headers": "",
            "route": "",
            "doh_url": "",
            "stderr_error": "",
            "error": "rc=-1, http=0, exception=" + str(exc_curl)
        }

    rc = int(proc.returncode)
    hdr_text = _decode_proc_text(getattr(proc, "stderr", b""))
    http_code = _extract_http_status_from_headers(hdr_text)

    raw_out = getattr(proc, "stdout", b"")
    if raw_out is None:
        raw_bytes = b""
    elif isinstance(raw_out, bytes):
        raw_bytes = raw_out
    else:
        raw_bytes = str(raw_out).encode("latin1", errors="replace")

    if isinstance(raw_out, str):
        out_text = raw_out
    else:
        out_text = raw_bytes.decode("utf-8", errors="replace")

    if head_only and http_code == 0:
        http_code = _extract_http_status_from_headers(out_text)
        if len(hdr_text.strip()) == 0:
            hdr_text = out_text

    used_doh = str(_ACTIVE_DOH_URL).strip()
    if not _is_valid_doh_url(used_doh):
        used_doh = ""
    used_args = getattr(proc, "args", None)
    profile_override = ""
    family_suffix = ""
    if isinstance(used_args, (list, tuple)):
        if "-4" in used_args:
            family_suffix = " [IPv4 Fallback]"
        elif "-6" in used_args:
            family_suffix = " [IPv6 Fallback]"

        if "--resolve" in used_args:
            used_doh = ""
            profile_override = "IPv4 A-Record Cache (--resolve)"
        elif "--dns-servers" in used_args:
            used_doh = ""
            profile_override = "Direct IPv4 DNS (" + DIRECT_IPV4_DNS_SERVERS + ")"
        elif "--doh-url" in used_args:
            d_idx = used_args.index("--doh-url")
            if (d_idx + 1) < len(used_args):
                cand_used = str(used_args[d_idx + 1]).strip()
                if _is_valid_doh_url(cand_used):
                    used_doh = cand_used
        else:
            used_doh = ""

    if len(profile_override) > 0:
        profile_label = profile_override
    else:
        profile_label = _get_resolver_label(used_doh)
        if len(family_suffix) > 0:
            if len(used_doh) == 0:
                profile_label = "System DNS" + family_suffix
            else:
                profile_label = profile_label + family_suffix
    has_file_out = (len(out_p) > 0) and os.path.exists(out_p) and (os.path.getsize(out_p) > 0)
    has_payload = has_file_out or (len(raw_bytes) > 0)

    route_reached = (rc == 0) and (http_code > 0 or has_payload)
    if route_reached:
        _ACTIVE_DOH_URL = used_doh
        _persist_working_doh_url(used_doh)
        _log_selected_route(used_doh, custom_label=profile_label)

    if len(out_p) > 0:
        ok = (rc == 0) and (http_code == 0 or http_code < 400) and has_file_out
    elif head_only:
        ok = (rc == 0) and (0 < http_code < 400)
    else:
        ok = (rc == 0) and ((0 < http_code < 400) or (http_code == 0 and len(raw_bytes) > 0))

    stderr_reason = ""
    if rc != 0:
        stderr_reason = _extract_curl_stderr_reason(hdr_text)

    err_msg = ""
    if not ok:
        err_msg = "rc=" + str(rc) + ", http=" + str(http_code)
        if len(stderr_reason) > 0:
            err_msg = err_msg + " | " + stderr_reason

    return {
        "ok": ok,
        "rc": rc,
        "http_code": http_code,
        "text": out_text,
        "bytes": raw_bytes,
        "headers": hdr_text,
        "route": profile_label,
        "doh_url": used_doh,
        "stderr_error": stderr_reason,
        "error": err_msg
    }


def get_last_ogle_error():
    return str(LAST_OGLE_ERROR)


def clear_last_ogle_quality():
    # Clear cached OGLE seeing, sky, and reference magnitude before a new target fetch.
    global LAST_OGLE_QUALITY
    global _LAST_PARSED_MAG_REF
    _LAST_PARSED_MAG_REF = None
    LAST_OGLE_QUALITY = {"seeing": None, "sky": None, "mag_ref": None}


def get_last_ogle_quality():
    # Return a shallow copy of the last fetched OGLE quality arrays.
    return dict(LAST_OGLE_QUALITY)


def get_last_mast_error():
    return str(LAST_MAST_ERROR)


def _decode_proc_text(raw_val):
    if raw_val is None:
        return ""
    if isinstance(raw_val, bytes):
        return raw_val.decode("utf-8", errors="replace")
    return str(raw_val)


def _extract_curl_stderr_reason(stderr_val, max_len=160):
    # Extract short curl error lines from stderr and skip HTTP headers.
    txt = _decode_proc_text(stderr_val)
    if len(txt.strip()) == 0:
        return ""
    curl_lines = []
    other_lines = []
    in_headers = False
    for raw_line in txt.splitlines():
        ln = raw_line.strip()
        if len(ln) == 0:
            in_headers = False
            continue
        low = ln.lower()
        if low.startswith("curl: try "):
            continue
        if low.startswith("curl: (") or ("curl subprocess timeout" in low):
            in_headers = False
            if ln not in curl_lines:
                curl_lines.append(ln)
            continue
        if ln.startswith("HTTP/"):
            in_headers = True
            continue
        if low.startswith("curl:") or low.startswith("warning:"):
            in_headers = False
            if ln not in other_lines:
                other_lines.append(ln)
            continue
        if in_headers:
            continue
        if ln not in other_lines:
            other_lines.append(ln)

    combined = []
    for item in curl_lines:
        combined.append(item)
    for item in other_lines:
        combined.append(item)
    if len(combined) == 0:
        return ""
    joined = " | ".join(combined)
    clean = " ".join(joined.split())
    if len(clean) > int(max_len):
        return clean[:int(max_len)]
    return clean


def _extract_http_status_from_headers(hdr_bytes):
    if not hdr_bytes:
        return 0
    if isinstance(hdr_bytes, bytes):
        txt = hdr_bytes.decode("latin1", errors="replace")
    else:
        txt = str(hdr_bytes)
    last_code = 0
    for line in txt.splitlines():
        clean = line.strip()
        if clean.upper().startswith("HTTP/"):
            parts = clean.split()
            if len(parts) >= 2 and parts[1].isdigit():
                last_code = int(parts[1])
    return last_code


# ---------------------------------------------------------------------
# NAME: Byte-Range Manifest Slicing
# FORMULA: span = (end_byte - start_byte) + 1
# WHAT IT DOES: Downloads a specific byte slice of a remote manifest via curl
# HOW IT HELPS: Avoids downloading multi-megabyte sector files over mobile links
# QUANTITIES:
#   url        : Target manifest URL (string)
#   start_byte : Starting byte position (integer)
#   end_byte   : Ending byte position (integer)
#   span       : Number of bytes requested (integer)
#   output     : Downloaded manifest chunk text (string)
# ---------------------------------------------------------------------
def slice_manifest_range(url, start_byte, end_byte):
    # Step 1: Compute the byte span for safety verification
    span = (end_byte - start_byte) + 1
    if span <= 0:
        print("Invalid byte range specified")
        return ""

    # Step 2: Format byte range argument for curl
    range_str = str(start_byte) + "-" + str(end_byte)

    # Step 3: Execute range request via IPv4 resilient transport
    res = fetch_url_resilient(
        url,
        connect_timeout=6,
        max_time=20,
        byte_range=range_str,
        text_mode=True
    )
    if res["ok"]:
        output = res["text"]
    else:
        _log_telemetry("Failed to slice manifest via curl: " + str(res.get("error", "")))
        output = ""

    return output


# ---------------------------------------------------------------------
# NAME: NASA Exoplanet Archive Query Helper
# FORMULA: row_count = len(result_tab)
# WHAT IT DOES: Queries NASA Exoplanet Archive tables via astroquery API
# HOW IT HELPS: Centralizes archive requests and removes duplicate query code
# QUANTITIES:
#   table_name : Archive table identifier such as "ps" or "toi" (string)
#   select_str : Comma-separated SQL column list (string)
#   where_str  : ADQL filter condition (string)
#   result_tab : Astropy Table returned by archive or None
# ---------------------------------------------------------------------
def query_exoplanet_archive(table_name, select_str, where_str):
    # Step 1: Build NASA Exoplanet Archive TAP CSV query URL
    adql = "SELECT " + str(select_str).strip() + " FROM " + str(table_name).strip()
    if where_str is not None and len(str(where_str).strip()) > 0:
        adql = adql + " WHERE " + str(where_str).strip()

    encoded_q = urllib.parse.quote(adql, safe="")
    full_url = config.NASA_TAP_URL + "?query=" + encoded_q + "&format=csv"

    # Step 2: Execute via IPv4 resilient curl helper and parse CSV as Astropy Table
    try:
        res = fetch_url_resilient(full_url, connect_timeout=6, max_time=15, text_mode=True)
        out_txt = str(res.get("text", "")).strip()
        if res["ok"] and len(out_txt) > 0:
            result_tab = Table.read(io.BytesIO(out_txt.encode("utf-8")), format="ascii.csv")
            return result_tab
        snippet = out_txt.replace("\r", " ").replace("\n", " ")[:160]
        if len(snippet) == 0 and int(res.get("rc", -1)) != 0:
            snippet = str(res.get("stderr_error", "")).strip()
        _log_telemetry(
            "NASA Archive TAP failed (rc="
            + str(res.get("rc", -1))
            + ", http="
            + str(res.get("http_code", 0))
            + "): "
            + snippet
        )
        return None
    except Exception as err:
        _log_telemetry("NASA Archive query skipped (offline or timeout): " + str(err))
        return None


# ---------------------------------------------------------------------
# NAME: NASA Exoplanet Archive TAP Novelty Check
# FORMULA: is_novel = (match_count == 0)
# WHAT IT DOES: Queries NASA Archive to check whether a star has known planets
# HOW IT HELPS: Prioritizes uncataloged stars for new exoplanet discoveries
# QUANTITIES:
#   tic_id      : Target TESS Input Catalog identifier (string)
#   match_count : Number of confirmed or TOI records returned (integer)
#   is_novel    : True when star is absent from confirmed and TOI catalogs (bool)
# ---------------------------------------------------------------------
def check_nasa_tap_novelty(tic_id):
    # Step 1: Extract numeric TIC identifier
    clean_id = str(tic_id).strip().replace("TIC", "").replace("_", "")
    match_count = 0

    # Step 2: Check confirmed planetary systems table
    if clean_id.isdigit():
        where_ps = "tic_id = 'TIC " + clean_id + "'"
        tab_ps = query_exoplanet_archive("ps", "pl_name", where_ps)
        if tab_ps is not None:
            match_count = (match_count + len(tab_ps))

    # Step 3: Check TESS Objects of Interest table
    if match_count == 0 and clean_id.isdigit():
        where_toi = "tid = " + clean_id
        tab_toi = query_exoplanet_archive("toi", "tid", where_toi)
        if tab_toi is not None:
            match_count = (match_count + len(tab_toi))

    # Step 4: Set novelty verdict
    if match_count > 0:
        is_novel = False
    else:
        is_novel = True

    return is_novel


# ---------------------------------------------------------------------
# NAME: In-Memory FITS Acquisition With HTTP Status
# FORMULA: stream, err_info = curl(url) -> check SIMPLE header
# WHAT IT DOES: Streams a remote or local FITS file and captures HTTP error codes
# HOW IT HELPS: Logs exact 404/timeout failures cleanly instead of synthesizing data
# QUANTITIES:
#   url_or_path : Local file path or HTTPS download link (string)
#   stream      : In-memory BytesIO stream or None on failure
#   err_info    : Empty string on success or HTTP/curl diagnostic text
# ---------------------------------------------------------------------
def fetch_fits_to_ram_with_status(url_or_path):
    # Step 1: Read bytes from local path or HTTPS endpoint via IPv4 resilient curl
    raw_bytes = b""
    err_info = ""
    http_code = 0
    if os.path.exists(url_or_path):
        f = open(url_or_path, "rb")
        raw_bytes = f.read()
        f.close()
    elif url_or_path.startswith("http://") or url_or_path.startswith("https://"):
        res = fetch_url_resilient(
            url_or_path,
            connect_timeout=6,
            max_time=30,
            text_mode=False
        )
        http_code = int(res.get("http_code", 0))
        raw_bytes = res.get("bytes", b"")
        if not res["ok"]:
            err_info = str(res.get("error", ""))
    else:
        err_info = "rc=-1, http=0, invalid URL scheme"

    # Step 2: Verify standard FITS header magic before wrapping in BytesIO
    buf_size = len(raw_bytes)
    if buf_size > 0 and raw_bytes.startswith(b"SIMPLE"):
        return io.BytesIO(raw_bytes), ""

    if len(err_info) == 0:
        err_info = "rc=0, http=" + str(http_code) + ", invalid FITS payload (" + str(buf_size) + " bytes)"
    return None, err_info


# ---------------------------------------------------------------------
# NAME: In-Memory FITS Acquisition
# FORMULA: buf_size = len(raw_bytes)
# WHAT IT DOES: Streams a remote or local FITS file into io.BytesIO RAM buffer
# HOW IT HELPS: Prevents disk wear and maintains bounded PRoot memory footprint
# QUANTITIES:
#   url_or_path : Local file path or HTTPS download link (string)
#   stream      : In-memory BytesIO stream or None on failure
# ---------------------------------------------------------------------
def fetch_fits_to_ram(url_or_path):
    stream, err_info = fetch_fits_to_ram_with_status(url_or_path)
    if stream is None and len(err_info) > 0:
        print("Failed to download FITS via curl:", err_info, url_or_path)
    return stream


# ---------------------------------------------------------------------
# NAME: FITS Header Numeric Value Unpacker
# FORMULA: val = float(hdr[key]) if finite else default_val
# WHAT IT DOES: Extracts finite numeric values safely from FITS headers
# HOW IT HELPS: Prevents missing or undefined FITS keywords from raising errors
# QUANTITIES:
#   hdr0        : Primary HDU header dictionary
#   hdr1        : Table HDU header dictionary
#   key         : FITS keyword string
#   default_val : Fallback float when key is missing or non-finite (float64)
#   val         : Validated finite floating-point number (float64)
# ---------------------------------------------------------------------
def read_header_float(hdr0, hdr1, key, default_val):
    # Step 1: Look up key in Primary HDU first, then Table HDU
    raw_val = None
    if hdr0 is not None and key in hdr0:
        raw_val = hdr0[key]
    elif hdr1 is not None and key in hdr1:
        raw_val = hdr1[key]

    if raw_val is None:
        return default_val

    # Step 2: Convert numeric value and check finiteness
    try:
        val = float(raw_val)
        if not math.isfinite(val):
            return default_val
        return val
    except Exception:
        return default_val


# ---------------------------------------------------------------------
# NAME: FITS Light Curve and Stellar Metadata Reader
# FORMULA: valid = (~isnan(t)) & (~isnan(f)) & (f > 0) & (err > 0)
# WHAT IT DOES: Extracts arrays plus RA, Dec, Teff, radius, and sector headers
# HOW IT HELPS: Supplies true sky coordinates and stellar values for catalogs
# QUANTITIES:
#   stream : In-memory byte stream of the FITS file (io.BytesIO)
#   t      : Time values array (NumPy 1D array of float64, d)
#   f      : Flux values array (NumPy 1D array of float64, e-/s)
#   err    : Flux uncertainty array (NumPy 1D array of float64, e-/s)
#   meta   : Dictionary with ra, dec, teff, rad, sector, ticid keys (dict)
# ---------------------------------------------------------------------
def read_fits_light_curve_with_meta(stream):
    # Step 1: Verify input stream exists
    if stream is None:
        return None, None, None, {}

    # Step 2: Open FITS HDUs directly from RAM
    stream.seek(0)
    hdulist = fits.open(stream)
    hdr0 = hdulist[0].header
    hdr1 = hdulist[1].header
    data_table = hdulist[1].data

    # Step 3: Read stellar metadata from headers
    ra_obj = read_header_float(hdr0, hdr1, "RA_OBJ", 0.0)
    dec_obj = read_header_float(hdr0, hdr1, "DEC_OBJ", 0.0)
    teff_obj = vetting.sanitize_teff_k(read_header_float(hdr0, hdr1, "TEFF", 0.0))
    rad_obj = read_header_float(hdr0, hdr1, "RAD", 0.0)
    if rad_obj <= 0.0:
        rad_obj = read_header_float(hdr0, hdr1, "RADIUS", 0.0)
    rad_obj = vetting.sanitize_stellar_radius(rad_obj)
    sec_float = read_header_float(hdr0, hdr1, "SECTOR", 0.0)
    sector_num = int(round(sec_float))
    tic_float = read_header_float(hdr0, hdr1, "TICID", 0.0)
    tic_num = int(round(tic_float))

    meta = {
        "ra": ra_obj,
        "dec": dec_obj,
        "teff": teff_obj,
        "rstar": rad_obj,
        "sector": sector_num,
        "ticid": tic_num
    }

    # Step 4: Extract TIME, FLUX, FLUX_ERR, and optional MOM_CENTR columns
    t_col = None
    f_col = None
    e_col = None
    c1_col = None
    c2_col = None

    col_names = data_table.columns.names
    for name in col_names:
        upper_name = name.upper()
        if upper_name in ("TIME", "TIME_BTJD"):
            t_col = data_table[name]
        elif upper_name in ("PDCSAP_FLUX", "SAP_FLUX", "FLUX", "FLUX_NORM"):
            if f_col is None:
                f_col = data_table[name]
        elif upper_name in ("PDCSAP_FLUX_ERR", "SAP_FLUX_ERR", "FLUX_ERR", "FLUX_ERR_NORM"):
            if e_col is None:
                e_col = data_table[name]
        elif upper_name == "MOM_CENTR1":
            c1_col = data_table[name]
        elif upper_name == "MOM_CENTR2":
            c2_col = data_table[name]

    hdulist.close()

    if t_col is None or f_col is None:
        return None, None, None, meta

    # Step 5: Convert to clean 1D float64 arrays and filter NaNs
    t = np.array(t_col, dtype=np.float64)
    f = np.array(f_col, dtype=np.float64)
    if e_col is not None:
        err = np.array(e_col, dtype=np.float64)
    else:
        err = np.full_like(f, 0.001, dtype=np.float64)

    valid_mask = (~np.isnan(t)) & (~np.isnan(f)) & (~np.isnan(err)) & (f > 0.0) & (err > 0.0)
    t = t[valid_mask]
    f = f[valid_mask]
    err = err[valid_mask]

    if c1_col is not None and c2_col is not None:
        c1_arr = np.array(c1_col, dtype=np.float64)[valid_mask]
        c2_arr = np.array(c2_col, dtype=np.float64)[valid_mask]
        meta["mom_centr1"] = c1_arr
        meta["mom_centr2"] = c2_arr
    else:
        meta["mom_centr1"] = None
        meta["mom_centr2"] = None

    return t, f, err, meta


# ---------------------------------------------------------------------
# NAME: FITS Light Curve In-Memory Reader
# FORMULA: time_len = len(t)
# WHAT IT DOES: Reads time, flux, and error arrays directly from RAM stream
# HOW IT HELPS: Keeps three-tuple interface intact for existing pipeline callers
# QUANTITIES:
#   stream : In-memory byte stream of the FITS file (io.BytesIO)
#   t      : Time values array (NumPy 1D array of float64, d)
#   f      : Flux values array (NumPy 1D array of float64, e-/s)
#   err    : Flux uncertainty array (NumPy 1D array of float64, e-/s)
# ---------------------------------------------------------------------
def read_fits_light_curve(stream):
    # Step 1: Delegate to full metadata reader and return three data arrays
    t, f, err, _ = read_fits_light_curve_with_meta(stream)
    return t, f, err


# ---------------------------------------------------------------------
# NAME: Table Numeric Value Unpacker
# FORMULA: val = float(raw_cell) if finite else default_val
# WHAT IT DOES: Converts Astropy table cells to finite floats safely
# HOW IT HELPS: Prevents masked or NaN values from crashing archive parsing
# QUANTITIES:
#   raw_cell    : Value extracted from an Astropy table row
#   default_val : Fallback float value when cell is masked or NaN (float64)
#   clean_val   : Validated finite floating-point number (float64)
# ---------------------------------------------------------------------
def safe_float_cell(raw_cell, default_val):
    # Step 1: Reject None and masked Astropy values
    if raw_cell is None or np.ma.is_masked(raw_cell):
        return default_val

    # Step 2: Convert to float and check finiteness
    try:
        clean_val = float(raw_cell)
        if not math.isfinite(clean_val):
            return default_val
        return clean_val
    except Exception:
        return default_val


# ---------------------------------------------------------------------
# NAME: TOI Row Parser Helper
# FORMULA: epoch_btjd = epoch_raw - 2457000.0; dur_days = dur_hr / 24.0
# WHAT IT DOES: Converts an Astropy TOI row into a standardized target dictionary
# HOW IT HELPS: Guarantees TIC ID and orbital ephemeris originate from the same row
# QUANTITIES:
#   row   : Astropy Table row from NASA Exoplanet Archive toi table
#   entry : Standardized target dictionary or None when fields are invalid
# ---------------------------------------------------------------------
def parse_toi_archive_row(row):
    # Step 1: Read TIC ID and required transit parameters
    tid_raw = row["tid"]
    if tid_raw is None or np.ma.is_masked(tid_raw):
        return None

    period_val = safe_float_cell(row["pl_orbper"], -1.0)
    mid_val = safe_float_cell(row["pl_tranmid"], -1.0)
    durh_val = safe_float_cell(row["pl_trandurh"], -1.0)
    if period_val <= config.TOLERANCE_ZERO or durh_val <= config.TOLERANCE_ZERO or mid_val < 0.0:
        return None

    # Step 2: Convert BJD epoch to TESS BTJD
    if mid_val > 2450000.0:
        epoch_btjd = (mid_val - 2457000.0)
    else:
        epoch_btjd = mid_val

    # Step 3: Convert transit duration to days and depth to fraction
    dur_days = (durh_val / 24.0)
    dep_ppm = safe_float_cell(row["pl_trandep"], 1000.0)
    dep_frac = (dep_ppm / 1000000.0)
    ra_deg = safe_float_cell(row["ra"], 0.0)
    dec_deg = safe_float_cell(row["dec"], 0.0)

    teff_k = 0.0
    if "st_teff" in row.colnames:
        teff_k = safe_float_cell(row["st_teff"], 0.0)
    teff_k = vetting.sanitize_teff_k(teff_k)

    rstar_sun = 0.0
    if "st_rad" in row.colnames:
        rstar_sun = safe_float_cell(row["st_rad"], 0.0)
    rstar_sun = vetting.sanitize_stellar_radius(rstar_sun)

    disp_str = "PC"
    if "tfopwg_disp" in row.colnames:
        disp_str = str(row["tfopwg_disp"])

    entry = {
        "tic_id": "TIC_" + str(int(tid_raw)),
        "tid": int(tid_raw),
        "toi": str(row["toi"]),
        "period": period_val,
        "epoch": epoch_btjd,
        "duration": dur_days,
        "depth": dep_frac,
        "ra": ra_deg,
        "dec": dec_deg,
        "teff": teff_k,
        "rstar": rstar_sun,
        "disposition": disp_str,
        "source": "nasa_archive"
    }
    return entry


# ---------------------------------------------------------------------
# NAME: Verified Offline Fallback TOI Catalog
# FORMULA: returns fixed verified TOI dictionary list
# WHAT IT DOES: Supplies vetted multi-planet fallback targets with true TIC IDs
# HOW IT HELPS: Ensures TOI-1233 points to TIC 260647166 and works offline
# QUANTITIES:
#   fallback_list : List of verified TOI dictionaries (list)
# ---------------------------------------------------------------------
def get_verified_toi_fallback():
    # Step 1: Construct exact matched TIC IDs and ephemerides in BTJD and days
    fallback_list = [
        {
            "tic_id": "TIC_260647166",
            "tid": 260647166,
            "toi": "1233.01",
            "period": 14.1756,
            "epoch": 1574.273,
            "duration": 0.145,
            "depth": 0.0012,
            "ra": 186.574,
            "dec": -51.363,
            "teff": 5703.0,
            "rstar": 0.88,
            "disposition": "CP",
            "source": "offline_fallback"
        },
        {
            "tic_id": "TIC_307210830",
            "tid": 307210830,
            "toi": "175.01",
            "period": 3.6906,
            "epoch": 1326.271,
            "duration": 0.052,
            "depth": 0.0016,
            "ra": 124.532,
            "dec": -68.313,
            "teff": 3415.0,
            "rstar": 0.31,
            "disposition": "CP",
            "source": "offline_fallback"
        },
        {
            "tic_id": "TIC_259377017",
            "tid": 259377017,
            "toi": "270.01",
            "period": 5.6601,
            "epoch": 1358.955,
            "duration": 0.089,
            "depth": 0.0029,
            "ra": 68.416,
            "dec": -51.956,
            "teff": 3506.0,
            "rstar": 0.38,
            "disposition": "CP",
            "source": "offline_fallback"
        }
    ]
    return fallback_list


# ---------------------------------------------------------------------
# NAME: All Known Sibling TOIs Lookup per Host Star
# FORMULA: filter_query = "tid = " + str(tid)
# WHAT IT DOES: Fetches every known TOI transit ephemeris sharing a host TIC ID
# HOW IT HELPS: Ensures all known planets are masked before searching for new ones
# QUANTITIES:
#   tid     : Numeric TESS Input Catalog star ID (integer)
#   offline : Use local fallback table without HTTP requests (boolean)
#   planets : List of known TOI dictionaries for the target star (list)
# ---------------------------------------------------------------------
def fetch_all_tois_for_tic(tid, offline=False):
    # Step 1: Parse integer TIC ID
    clean_tid = int(str(tid).strip().replace("TIC", "").replace("_", ""))
    planets = []

    # Step 2: Query NASA Exoplanet Archive for all TOIs on this TIC ID
    if not offline:
        select_cols = "tid,toi,ra,dec,pl_orbper,pl_tranmid,pl_trandurh,pl_trandep,st_teff,st_rad,tfopwg_disp"
        where_clause = "tid=" + str(clean_tid)
        tab = query_exoplanet_archive("toi", select_cols, where_clause)
        if tab is not None and len(tab) > 0:
            for row in tab:
                parsed = parse_toi_archive_row(row)
                if parsed is not None:
                    planets.append(parsed)

    # Step 3: Supply complete known multi-planet fallback sets when offline or empty
    if len(planets) == 0:
        known_multi = {
            307210830: [
                {"tic_id": "TIC_307210830", "tid": 307210830, "toi": "175.01", "period": 3.690677, "epoch": 1326.271, "duration": 0.052, "depth": 0.0016, "ra": 124.532, "dec": -68.313},
                {"tic_id": "TIC_307210830", "tid": 307210830, "toi": "175.02", "period": 7.450724, "epoch": 1329.365, "duration": 0.068, "depth": 0.0019, "ra": 124.532, "dec": -68.313},
                {"tic_id": "TIC_307210830", "tid": 307210830, "toi": "175.03", "period": 2.253113, "epoch": 1325.445, "duration": 0.042, "depth": 0.0005, "ra": 124.532, "dec": -68.313}
            ],
            259377017: [
                {"tic_id": "TIC_259377017", "tid": 259377017, "toi": "270.01", "period": 5.660573, "epoch": 1358.955, "duration": 0.089, "depth": 0.0029, "ra": 68.416, "dec": -51.956},
                {"tic_id": "TIC_259377017", "tid": 259377017, "toi": "270.02", "period": 11.37957, "epoch": 1363.260, "duration": 0.112, "depth": 0.0020, "ra": 68.416, "dec": -51.956},
                {"tic_id": "TIC_259377017", "tid": 259377017, "toi": "270.03", "period": 3.360154, "epoch": 1359.354, "duration": 0.067, "depth": 0.0010, "ra": 68.416, "dec": -51.956}
            ],
            260647166: [
                {"tic_id": "TIC_260647166", "tid": 260647166, "toi": "1233.01", "period": 14.1756, "epoch": 1574.273, "duration": 0.145, "depth": 0.0012, "ra": 186.574, "dec": -51.363},
                {"tic_id": "TIC_260647166", "tid": 260647166, "toi": "1233.02", "period": 19.5917, "epoch": 1586.565, "duration": 0.165, "depth": 0.0015, "ra": 186.574, "dec": -51.363},
                {"tic_id": "TIC_260647166", "tid": 260647166, "toi": "1233.03", "period": 6.2037, "epoch": 1572.110, "duration": 0.118, "depth": 0.0007, "ra": 186.574, "dec": -51.363},
                {"tic_id": "TIC_260647166", "tid": 260647166, "toi": "1233.04", "period": 3.7952, "epoch": 1572.390, "duration": 0.095, "depth": 0.0005, "ra": 186.574, "dec": -51.363}
            ]
        }
        if clean_tid in known_multi:
            planets = known_multi[clean_tid]

    return planets


# ---------------------------------------------------------------------
# NAME: Specific TOI Identifier Lookup Helper
# FORMULA: where = "toi = " + str(numeric_toi)
# WHAT IT DOES: Fetches exact star and ephemeris data for one named TOI ID
# HOW IT HELPS: Enables direct validation of specific targets like TOI_175.01
# QUANTITIES:
#   toi_label : Named TOI label such as "TOI_175.01" or "175.01" (string)
#   offline   : Use fallback catalog when True (boolean)
#   target    : Matched target dictionary or None
# ---------------------------------------------------------------------
def fetch_single_toi_by_name(toi_label, offline=False):
    # Step 1: Extract numeric TOI string
    clean_toi = str(toi_label).upper().replace("TOI", "").replace("_", "").strip()
    if len(clean_toi) == 0:
        return None

    # Step 2: Query NASA Archive TOI table when online
    if not offline:
        select_cols = "tid,toi,ra,dec,pl_orbper,pl_tranmid,pl_trandurh,pl_trandep,st_teff,st_rad,tfopwg_disp"
        where_clause = "toi=" + clean_toi
        tab = query_exoplanet_archive("toi", select_cols, where_clause)
        if tab is not None and len(tab) > 0:
            parsed = parse_toi_archive_row(tab[0])
            if parsed is not None:
                return parsed

    # Step 3: Check curated fallback targets
    fallback_items = get_verified_toi_fallback()
    for item in fallback_items:
        if item["toi"] == clean_toi:
            return item

    return None


def _resolve_toi_cache_path(cache_path=None):
    if cache_path and len(str(cache_path).strip()) > 0:
        return str(cache_path).strip()
    if TOI_CACHE_FILE != _DEFAULT_TOI_CACHE_FILE:
        return TOI_CACHE_FILE
    if config.DATA_DIR != _DEFAULT_DATA_DIR:
        return os.path.join(config.DATA_DIR, "toi_cache.csv")
    return TOI_CACHE_FILE


# ---------------------------------------------------------------------
# NAME: Scanned Target ECSV Set Loader
# FORMULA: scanned = {row["target"] for row in candidates_scientific.ecsv}
# WHAT IT DOES: Reads existing target identifiers from ECSV into a fast set
# HOW IT HELPS: Skips already-analyzed stars and alerts before FITS downloads
# QUANTITIES:
#   ecsv_path : Path to candidates_scientific.ecsv catalog file (string)
#   scanned   : Set of scanned target ID strings (set)
# ---------------------------------------------------------------------
def load_scanned_targets_from_ecsv(ecsv_path):
    scanned = set()
    if not ecsv_path or (not os.path.isfile(ecsv_path)):
        return scanned

    try:
        f_in = open(ecsv_path, "r", encoding="utf-8", errors="replace")
        raw_lines = f_in.readlines()
        f_in.close()
    except Exception:
        return scanned

    data_lines = []
    for line in raw_lines:
        stripped = line.strip()
        if len(stripped) == 0 or stripped.startswith("#"):
            continue
        data_lines.append(stripped)

    if len(data_lines) < 2:
        return scanned

    hdr_reader = csv.reader([data_lines[0]], delimiter=" ")
    hdr_cols = next(hdr_reader, [])
    target_idx = 0
    col_i = 0
    while col_i < len(hdr_cols):
        if hdr_cols[col_i].strip().lower() == "target":
            target_idx = col_i
            break
        col_i = (col_i + 1)

    row_reader = csv.reader(data_lines[1:], delimiter=" ")
    for cols in row_reader:
        if target_idx < len(cols):
            t_val = cols[target_idx].strip()
            if len(t_val) > 0:
                scanned.add(t_val)

    return scanned


def _is_target_in_scanned(item_dict, skip_targets):
    if not skip_targets or (not isinstance(item_dict, dict)):
        return False

    for key_name in ("target", "event_id", "tic_id"):
        val_s = str(item_dict.get(key_name, "")).strip()
        if len(val_s) > 0 and val_s in skip_targets:
            return True

    tic_val = str(item_dict.get("tic_id", "")).strip()
    toi_val = str(item_dict.get("toi", "")).strip()
    if len(tic_val) > 0 and len(toi_val) > 0:
        combo = tic_val + "_TOI_" + toi_val
        if combo in skip_targets:
            return True

    return False


def _head_content_length(url_str, timeout_sec=8):
    clean_u = str(url_str).strip()
    if (not clean_u.startswith("https://")) and (not clean_u.startswith("http://")):
        return 0

    safe_t = max(2, int(timeout_sec))
    res = fetch_url_resilient(
        clean_u,
        connect_timeout=min(6, safe_t),
        max_time=safe_t,
        head_only=True,
        text_mode=True
    )
    if int(res.get("rc", -1)) != 0:
        return 0
    hdr_txt = str(res.get("headers", ""))
    if len(hdr_txt.strip()) == 0:
        hdr_txt = str(res.get("text", ""))
    cl_val = 0
    for h_line in hdr_txt.splitlines():
        if ":" in h_line:
            h_k, h_v = h_line.split(":", 1)
            if h_k.strip().lower() == "content-length":
                raw_num = h_v.strip()
                if raw_num.isdigit():
                    cl_val = int(raw_num)
    return cl_val


def _save_toi_cache_atomic(cache_file, csv_text):
    try:
        abs_path = os.path.abspath(cache_file)
        cache_dir = os.path.dirname(abs_path)
        if len(cache_dir) > 0:
            os.makedirs(cache_dir, exist_ok=True)
        tmp_path = abs_path + ".tmp." + str(os.getpid())
        f_out = open(tmp_path, "w", encoding="utf-8")
        f_out.write(csv_text)
        f_out.close()
        os.replace(tmp_path, abs_path)
        return True
    except Exception as cache_err:
        _log_telemetry("Failed to save TOI cache (" + str(cache_file) + "): " + str(cache_err))
        return False


def _load_toi_cache_rows(cache_file, limit=None, max_age_hours=TOI_CACHE_TTL_HOURS):
    if not cache_file or (not os.path.isfile(cache_file)):
        return []
    try:
        if max_age_hours is not None:
            age_sec = time.time() - os.path.getmtime(cache_file)
            ttl_sec = max(0.0, float(max_age_hours) * 3600.0)
            if age_sec >= ttl_sec:
                return []
        f_in = open(cache_file, "r", encoding="utf-8", errors="replace")
        csv_text = f_in.read()
        f_in.close()
        parsed = _parse_exofop_toi_csv_rows(csv_text, limit=limit, source_tag="cache")
        return parsed
    except Exception as read_err:
        _log_telemetry("Failed to read TOI cache (" + str(cache_file) + "): " + str(read_err))
        return []


def _load_fresh_toi_cache(cache_file, limit, ttl_hours=TOI_CACHE_TTL_HOURS):
    return _load_toi_cache_rows(cache_file, limit=limit, max_age_hours=ttl_hours)


def _select_toi_rows_with_order(all_rows, safe_limit, offset=0, order="forward", skip_targets=None, scan_meta=None):
    total_cnt = len(all_rows)
    best_num = -1.0
    best_str = ""
    for row in all_rows:
        toi_s = str(row.get("toi", "")).strip()
        try:
            toi_f = float(toi_s)
        except Exception:
            toi_f = -1.0
        if toi_f > best_num:
            best_num = toi_f
            best_str = toi_s
        elif len(best_str) == 0 and len(toi_s) > 0:
            best_str = toi_s

    clean_order = str(order).strip().lower()
    if clean_order == "reverse":
        indexed = []
        r_idx = 0
        while r_idx < len(all_rows):
            r_obj = all_rows[r_idx]
            try:
                t_key = float(str(r_obj.get("toi", "")).strip())
            except Exception:
                t_key = -1.0
            indexed.append((t_key, r_idx, r_obj))
            r_idx = (r_idx + 1)
        indexed.sort(key=lambda pair: (pair[0], pair[1]), reverse=True)
        ordered_rows = []
        for pair in indexed:
            ordered_rows.append(pair[2])
    else:
        ordered_rows = list(all_rows)

    cur_idx = max(0, int(offset))
    selected = []
    skipped_n = 0
    while cur_idx < len(ordered_rows) and len(selected) < safe_limit:
        cand = ordered_rows[cur_idx]
        cur_idx = (cur_idx + 1)
        if _is_target_in_scanned(cand, skip_targets):
            skipped_n = (skipped_n + 1)
            continue
        selected.append(cand)

    if isinstance(scan_meta, dict):
        scan_meta["skipped_count"] = skipped_n
        scan_meta["next_offset"] = cur_idx
        scan_meta["total_count"] = total_cnt
        scan_meta["latest_release_id"] = best_str

    return selected


# ---------------------------------------------------------------------
# NAME: Primary NASA TAP + Secondary ExoFOP TOI Catalog Loader
# FORMULA: fresh cache (>=20) -> NASA TAP (6s/15s) -> ExoFOP (5s/10s) -> local cache (>=20) -> []
# WHAT IT DOES: Loads live TOI host targets from NASA TAP first, ExoFOP second, or local cache
# HOW IT HELPS: Fixes ExoFOP exit 28 timeouts and blocks fake 3-TIC fallback on live scans
# QUANTITIES:
#   limit      : Maximum number of TOI rows to return (integer)
#   offline    : Use vetted 3-TIC benchmark catalog ONLY when True (boolean)
#   cache_path : Optional override path for TOI CSV cache (string or None)
#   targets    : List of TOI dictionaries or empty list when live sources and cache fail
# ---------------------------------------------------------------------
def fetch_toi_catalog(
    limit=20,
    offline=False,
    cache_path=None,
    offset=0,
    order="forward",
    skip_targets=None,
    scan_meta=None,
    exofop_url=""
):
    safe_limit = int(limit)
    if safe_limit <= 0:
        safe_limit = 1

    if offline:
        fallback_catalog = get_verified_toi_fallback()
        targets = _select_toi_rows_with_order(
            fallback_catalog,
            safe_limit,
            offset=offset,
            order=order,
            skip_targets=skip_targets,
            scan_meta=scan_meta
        )
        _log_telemetry("TOI catalog loaded: " + str(len(targets)) + " targets (source=fallback)")
        return targets

    cache_file = _resolve_toi_cache_path(cache_path)

    # Step 1: Use fresh (<24h) local cache when it contains >= 20 valid TOIs
    fresh_rows = _load_toi_cache_rows(cache_file, limit=None, max_age_hours=TOI_CACHE_TTL_HOURS)
    if len(fresh_rows) >= 20:
        selected = _select_toi_rows_with_order(
            fresh_rows,
            safe_limit,
            offset=offset,
            order=order,
            skip_targets=skip_targets,
            scan_meta=scan_meta
        )
        _log_telemetry("TOI catalog loaded: " + str(len(selected)) + " targets (source=cache)")
        return selected

    # Step 2: Query NASA Exoplanet Archive TAP FIRST using IPv4 resilient transport
    res_tap = fetch_url_resilient(
        NASA_TAP_TOI_CSV_URL,
        connect_timeout=6,
        max_time=15,
        text_mode=True
    )
    if res_tap.get("ok"):
        tap_csv = str(res_tap.get("text", ""))
        tap_rows = _parse_exofop_toi_csv_rows(tap_csv, limit=None, source_tag="nasa_tap")
        if len(tap_rows) > 0:
            _save_toi_cache_atomic(cache_file, tap_csv)
            selected = _select_toi_rows_with_order(
                tap_rows,
                safe_limit,
                offset=offset,
                order=order,
                skip_targets=skip_targets,
                scan_meta=scan_meta
            )
            _log_telemetry("TOI catalog loaded: " + str(len(selected)) + " targets (source=live)")
            return selected
        _log_telemetry("NASA TAP TOI fetch failed (empty or invalid CSV)")
    else:
        _log_telemetry("NASA TAP TOI fetch failed (" + str(res_tap.get("error", "")) + ")")

    # Step 3: Try ExoFOP ONLY when NASA TAP fails
    target_exo = str(exofop_url or "").strip()
    if (not target_exo.startswith("https://")) and (not target_exo.startswith("http://")):
        target_exo = EXOFOP_TOI_CSV_URL
    res_exo = fetch_url_resilient(
        target_exo,
        connect_timeout=5,
        max_time=10,
        text_mode=True
    )
    if res_exo.get("ok"):
        exo_csv = str(res_exo.get("text", ""))
        exo_rows = _parse_exofop_toi_csv_rows(exo_csv, limit=None, source_tag="exofop_csv")
        if len(exo_rows) > 0:
            _save_toi_cache_atomic(cache_file, exo_csv)
            selected = _select_toi_rows_with_order(
                exo_rows,
                safe_limit,
                offset=offset,
                order=order,
                skip_targets=skip_targets,
                scan_meta=scan_meta
            )
            _log_telemetry("TOI catalog loaded: " + str(len(selected)) + " targets (source=live)")
            return selected
        _log_telemetry("ExoFOP TOI fetch failed (empty or invalid CSV)")
    else:
        _log_telemetry("ExoFOP TOI fetch failed (" + str(res_exo.get("error", "")) + ")")

    # Step 4: If both live sources fail, load local cache regardless of age if >= 20 targets
    local_rows = _load_toi_cache_rows(cache_file, limit=None, max_age_hours=None)
    if len(local_rows) >= 20:
        selected = _select_toi_rows_with_order(
            local_rows,
            safe_limit,
            offset=offset,
            order=order,
            skip_targets=skip_targets,
            scan_meta=scan_meta
        )
        _log_telemetry("TOI catalog loaded from local cache (" + str(len(selected)) + " targets)")
        return selected

    # Step 5: Never use the 3 hardcoded fallback TICs when offline=False
    _log_telemetry("Error: Live TOI catalogs unreachable; scan stopped without fallback.")
    return []


def _fetch_exofop_toi_catalog(
    limit=20,
    source_url="",
    cache_path=None,
    ttl_hours=TOI_CACHE_TTL_HOURS,
    offset=0,
    order="forward",
    skip_targets=None,
    scan_meta=None
):
    return fetch_toi_catalog(
        limit=limit,
        offline=False,
        cache_path=cache_path,
        offset=offset,
        order=order,
        skip_targets=skip_targets,
        scan_meta=scan_meta,
        exofop_url=source_url
    )


def fetch_toi_target_catalog(
    limit=20,
    offline=False,
    cache_path=None,
    offset=0,
    order="forward",
    skip_targets=None,
    scan_meta=None
):
    return fetch_toi_catalog(
        limit=limit,
        offline=offline,
        cache_path=cache_path,
        offset=offset,
        order=order,
        skip_targets=skip_targets,
        scan_meta=scan_meta
    )


def _reverse_dedup_tail_rows(parsed_fwd):
    """Reverse forward manifest rows and deduplicate by URL preserving tail order."""
    tail_rows = []
    seen_urls = set()
    idx = (len(parsed_fwd) - 1)
    while idx >= 0:
        cand = parsed_fwd[idx]
        idx = (idx - 1)
        u_key = str(cand.get("url", ""))
        if len(u_key) > 0:
            if u_key in seen_urls:
                continue
            seen_urls.add(u_key)
        tail_rows.append(cand)
    return tail_rows


def _fetch_reverse_manifest_tail(
    manifest_url,
    avg_line_bytes,
    parse_kind,
    safe_sector,
    source_tag,
    safe_offset,
    safe_count,
    skip_targets
):
    """Fetch exact manifest tail bytes backward from EOF, slice [offset:offset+count] with skips."""
    total_bytes = _head_content_length(manifest_url, timeout_sec=8)
    tail_rows = []
    manifest_loaded = False
    est_total = 0

    if total_bytes > 0:
        skip_cushion = 0
        if skip_targets:
            skip_cushion = min(2000, len(skip_targets))
        target_lines = (safe_offset + safe_count + skip_cushion + 16)
        span_bytes = max(65536, (target_lines * int(avg_line_bytes)))
        cur_end = (total_bytes - 1)
        cur_start = total_bytes
        acc_text = ""
        chunk_iter = 0

        while cur_start > 0 and chunk_iter < 12:
            next_start = max(0, (cur_end - span_bytes) + 1)
            raw_chunk = slice_manifest_range(manifest_url, next_start, cur_end)
            if len(raw_chunk) == 0:
                break
            manifest_loaded = True
            acc_text = (raw_chunk + acc_text)
            cur_start = next_start
            cur_end = (cur_start - 1)
            chunk_iter = (chunk_iter + 1)

            skip_first = (cur_start > 0)
            if parse_kind == "spoc":
                parsed_fwd = _parse_spoc_manifest_chunk(acc_text, safe_sector, skip_first, False)
            else:
                parsed_fwd = _parse_hlsp_manifest_slice(acc_text, source_tag, safe_sector, skip_first)
            tail_rows = _reverse_dedup_tail_rows(parsed_fwd)

            if safe_offset < len(tail_rows):
                avail = 0
                for cand in tail_rows[safe_offset:]:
                    if not _is_target_in_scanned(cand, skip_targets):
                        avail = (avail + 1)
                        if avail >= safe_count:
                            break
                if avail >= safe_count:
                    break
            elif cur_start == 0:
                break

            span_bytes = min(2097152, max(65536, (span_bytes * 2)))

        if len(tail_rows) > 0 and cur_start == 0:
            est_total = len(tail_rows)
        elif len(tail_rows) > 0:
            est_total = max(len(tail_rows), int(total_bytes // max(1, int(avg_line_bytes))))
        else:
            est_total = max(1, int(total_bytes // max(1, int(avg_line_bytes))))
    else:
        raw_slice = slice_manifest_range(manifest_url, 0, 65536)
        if len(raw_slice) > 0:
            manifest_loaded = True
            if parse_kind == "spoc":
                parsed_fwd = _parse_spoc_manifest_chunk(raw_slice, safe_sector, False, False)
            else:
                parsed_fwd = _parse_hlsp_manifest_slice(raw_slice, source_tag, safe_sector, False)
            tail_rows = _reverse_dedup_tail_rows(parsed_fwd)
            est_total = len(tail_rows)

    if len(tail_rows) == 0:
        manifest_loaded = False

    selected = []
    skipped_n = 0
    consumed_n = 0
    if safe_offset < len(tail_rows):
        for cand in tail_rows[safe_offset:]:
            consumed_n = (consumed_n + 1)
            if _is_target_in_scanned(cand, skip_targets):
                skipped_n = (skipped_n + 1)
                continue
            selected.append(cand)
            if len(selected) >= safe_count:
                break

    return selected, skipped_n, consumed_n, est_total, manifest_loaded


def _parse_spoc_manifest_chunk(raw_slice, safe_sector, skip_first_partial, skip_last_partial=False):
    parsed_rows = []
    if len(raw_slice) == 0:
        return parsed_rows

    lines = raw_slice.splitlines()
    if skip_first_partial and len(lines) > 1:
        lines = lines[1:]
    if skip_last_partial and len(lines) > 1 and (not raw_slice.endswith("\n")):
        lines = lines[:-1]

    for line in lines:
        if "_lc.fits" in line and "https://" in line:
            tokens = line.split()
            fits_url = ""
            filename = ""
            for raw_tok in tokens:
                tok = raw_tok.strip("'\"")
                if tok.startswith("https://"):
                    fits_url = tok
                elif tok.endswith("_lc.fits"):
                    filename = tok

            if len(fits_url) > 0:
                tic_id = "TIC_UNKNOWN"
                if len(filename) > 0:
                    parts = filename.split("-")
                    if len(parts) >= 3:
                        raw_tid = parts[2].lstrip("0")
                        if len(raw_tid) == 0:
                            raw_tid = "0"
                        tic_id = "TIC_" + raw_tid
                parsed_rows.append(
                    {
                        "tic_id": tic_id,
                        "filename": filename,
                        "url": fits_url,
                        "sector": safe_sector,
                        "source": "mast_manifest"
                    }
                )
    return parsed_rows


# ---------------------------------------------------------------------
# NAME: MAST Sector Manifest Byte-Range Slicer
# FORMULA: start_byte = max(0, (offset * 185) - 512)
# WHAT IT DOES: Fetches a bounded slice of a TESS sector curl manifest
# HOW IT HELPS: Selects unvetted star FITS URLs without downloading whole files
# QUANTITIES:
#   sector  : TESS sector integer number (integer)
#   offset  : Target row offset inside sector manifest (integer)
#   count   : Number of target entries to extract (integer)
#   offline : Return deterministic fallback item when True (boolean)
#   items   : List of dictionaries containing tic_id and MAST URL (list)
# ---------------------------------------------------------------------
def fetch_sector_manifest_slice(
    sector,
    offset=0,
    count=15,
    offline=False,
    dataset_url="",
    order="forward",
    skip_targets=None,
    scan_meta=None
):
    # Step 1: Compute byte-range bounds and resolve manifest URL
    safe_sector = int(sector)
    safe_offset = max(0, int(offset))
    safe_count = max(1, int(count))
    clean_order = str(order).strip().lower()

    clean_ds = str(dataset_url).strip()
    if clean_ds.startswith("https://") or clean_ds.startswith("http://"):
        manifest_url = clean_ds
    else:
        sector_padded = str(safe_sector)
        manifest_url = (
            "https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_"
            + sector_padded
            + "_lc.sh"
        )

    items = []
    skipped_n = 0
    consumed_n = 0
    est_total = 0
    manifest_loaded = False

    # Step 2: Slice manifest in reverse or forward order with skip-scanned advance
    if not offline:
        seen_urls = set()
        if clean_order == "reverse":
            items, skipped_n, consumed_n, est_total, manifest_loaded = _fetch_reverse_manifest_tail(
                manifest_url,
                185,
                "spoc",
                safe_sector,
                "",
                safe_offset,
                safe_count,
                skip_targets
            )
        else:
            cur_byte = 0
            span_bytes = 63000
            chunk_iter = 0
            while len(items) < safe_count and chunk_iter < 6:
                if chunk_iter == 0:
                    if safe_offset < 250:
                        cur_byte = 0
                        span_bytes = 63000
                        slice_start_index = safe_offset
                        skip_first = False
                    else:
                        cur_byte = max(0, (safe_offset * 185) - 512)
                        span_bytes = max(32768, (safe_count * 400))
                        slice_start_index = 0
                        skip_first = True
                else:
                    slice_start_index = 0
                    skip_first = True
                    span_bytes = max(32768, (safe_count * 400))

                end_byte = (cur_byte + span_bytes)
                raw_slice = slice_manifest_range(manifest_url, cur_byte, end_byte)
                if len(raw_slice) == 0:
                    break
                raw_rows = _parse_spoc_manifest_chunk(raw_slice, safe_sector, skip_first, False)
                if len(raw_rows) > 0:
                    manifest_loaded = True
                if slice_start_index > 0:
                    cand_rows = raw_rows[slice_start_index:]
                else:
                    cand_rows = raw_rows

                for cand in cand_rows:
                    u_key = str(cand.get("url", ""))
                    if u_key in seen_urls:
                        continue
                    seen_urls.add(u_key)
                    consumed_n = (consumed_n + 1)
                    if _is_target_in_scanned(cand, skip_targets):
                        skipped_n = (skipped_n + 1)
                        continue
                    items.append(cand)
                    if len(items) >= safe_count:
                        break

                if len(raw_slice.encode("utf-8", errors="replace")) < (span_bytes - 512) or len(cand_rows) == 0:
                    break
                cur_byte = (end_byte + 1)
                chunk_iter = (chunk_iter + 1)

    # Step 3: Fall back to MAST CAOM API if live .sh sector manifest fails or yields nothing without skips
    if (not offline) and (not manifest_loaded) and len(items) == 0 and skipped_n == 0:
        req_obj = {
            "service": "Mast.Caom.Filtered",
            "format": "json",
            "pagesize": max(10, (safe_offset + safe_count) * 4),
            "page": 1,
            "params": {
                "columns": "obs_id,target_name,sequence_number,dataURL,dataproduct_type",
                "filters": [
                    {"paramName": "obs_collection", "values": ["TESS"]},
                    {"paramName": "dataproduct_type", "values": ["timeseries"]},
                    {"paramName": "sequence_number", "values": [safe_sector]}
                ]
            }
        }
        post_body = "request=" + urllib.parse.quote(json.dumps(req_obj))
        try:
            res_caom = fetch_url_resilient(
                "https://mast.stsci.edu/api/v0/invoke",
                connect_timeout=6,
                max_time=12,
                post_data=post_body,
                text_mode=True
            )
            caom_txt = str(res_caom.get("text", "")).strip()
            if res_caom.get("ok") and len(caom_txt) > 0:
                payload = json.loads(caom_txt)
                caom_rows = payload.get("data", [])
                caom_parsed = []
                seen_tics = set()
                for crow in caom_rows:
                    if not isinstance(crow, dict):
                        continue
                    data_uri = str(crow.get("dataURL", "")).strip()
                    low_uri = data_uri.lower()
                    if (not low_uri.endswith("_lc.fits")) or low_uri.endswith("fast-lc.fits"):
                        continue
                    t_num = _extract_tic_number(crow.get("target_name", ""))
                    if t_num <= 0:
                        continue
                    tic_id = "TIC_" + str(t_num)
                    if tic_id in seen_tics:
                        continue
                    seen_tics.add(tic_id)
                    fname = data_uri.split("/")[-1]
                    dl_url = "https://mast.stsci.edu/api/v0.1/Download/file?uri=" + urllib.parse.quote(data_uri)
                    caom_parsed.append(
                        {
                            "tic_id": tic_id,
                            "filename": fname,
                            "url": dl_url,
                            "sector": safe_sector,
                            "source": "mast_caom_api"
                        }
                    )
                if clean_order == "reverse":
                    caom_parsed.reverse()
                est_total = max(est_total, len(caom_parsed))
                if len(caom_parsed) > safe_offset:
                    caom_window = caom_parsed[safe_offset:]
                else:
                    caom_window = caom_parsed
                for c_row in caom_window:
                    consumed_n = (consumed_n + 1)
                    if _is_target_in_scanned(c_row, skip_targets):
                        skipped_n = (skipped_n + 1)
                        continue
                    items.append(c_row)
                    if len(items) >= safe_count:
                        break
                if len(items) > 0:
                    print("Sector", safe_sector, "target list acquired via MAST CAOM API:", len(items))
        except Exception as err_caom:
            print("MAST CAOM Sector fallback failed:", err_caom)

    # Step 4: Return synthetic fallback ONLY when offline=True (never fake live data)
    if offline and len(items) == 0:
        sec_str = str(safe_sector).zfill(4)
        fallback_items = [
            {
                "tic_id": "TIC_16654317",
                "filename": "tess2022217014003-s" + sec_str + "-0000000016654317-0242-s_lc.fits",
                "url": "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:TESS/product/tess2022217014003-s"
                + sec_str
                + "-0000000016654317-0242-s_lc.fits",
                "sector": safe_sector,
                "source": "offline_fallback"
            }
        ]
        items = fallback_items[:safe_count]
        consumed_n = len(items)

    if isinstance(scan_meta, dict):
        scan_meta["skipped_count"] = skipped_n
        scan_meta["next_offset"] = (safe_offset + consumed_n)
        scan_meta["latest_release_id"] = safe_sector
        scan_meta["total_count"] = est_total

    return items


# ---------------------------------------------------------------------
# NAME: TESS Sector URL List Alias
# FORMULA: items = fetch_sector_manifest_slice(sector, offset, count, offline)
# WHAT IT DOES: Exposes fetch_sector_manifest_urls alias for sector discovery
# HOW IT HELPS: Supports callers expecting fetch_sector_manifest_urls directly
# QUANTITIES:
#   sector  : TESS observation sector integer
#   offset  : Zero-based offset inside manifest
#   count   : Maximum items to return
#   offline : Use synthetic offline fallback only when True
#   items   : List of target dictionaries
# ---------------------------------------------------------------------
def fetch_sector_manifest_urls(sector, offset=0, count=15, offline=False, dataset_url=""):
    return fetch_sector_manifest_slice(
        sector=sector,
        offset=offset,
        count=count,
        offline=offline,
        dataset_url=dataset_url
    )


# ---------------------------------------------------------------------
# NAME: MAST CAOM TESS Light Curve Row Query Helper
# FORMULA: Mast.Caom.Filtered(target_name=tic, obs_collection=TESS, timeseries)
# WHAT IT DOES: Queries MAST CAOM JSON API via DoH curl and logs failures
# HOW IT HELPS: Shares DoH-enabled MAST lookup across TOI and multi-sector tools
# QUANTITIES:
#   tic_num     : Numeric TESS Input Catalog star ID (integer)
#   timeout_sec : Request timeout in seconds (integer, s)
#   rows        : List of CAOM data row dicts or None on failure
# ---------------------------------------------------------------------
def _query_mast_caom_tess_lc_rows(tic_num, timeout_sec=15):
    global LAST_MAST_ERROR
    LAST_MAST_ERROR = ""

    req_obj = {
        "service": "Mast.Caom.Filtered",
        "format": "json",
        "params": {
            "columns": "obs_id,sequence_number,dataURL,dataproduct_type,dataRights",
            "filters": [
                {"paramName": "target_name", "values": [str(tic_num)]},
                {"paramName": "obs_collection", "values": ["TESS"]},
                {"paramName": "dataproduct_type", "values": ["timeseries"]}
            ]
        }
    }
    post_body = "request=" + urllib.parse.quote(json.dumps(req_obj))
    safe_t = max(2, int(timeout_sec))

    res = fetch_url_resilient(
        "https://mast.stsci.edu/api/v0/invoke",
        connect_timeout=min(6, safe_t),
        max_time=safe_t,
        post_data=post_body,
        text_mode=False
    )
    rc = int(res.get("rc", -1))
    http_code = int(res.get("http_code", 0))
    raw_txt = str(res.get("text", "")).strip()

    if rc != 0 or http_code >= 400:
        err_msg = "MAST lookup failed for TIC_" + str(tic_num) + " (rc=" + str(rc) + ", http=" + str(http_code) + ")"
        stderr_err = str(res.get("stderr_error", "")).strip()
        if rc != 0 and len(stderr_err) > 0:
            err_msg = err_msg + " | " + stderr_err
        LAST_MAST_ERROR = err_msg
        _log_telemetry(err_msg)
        return None

    if len(raw_txt) == 0:
        err_msg = "MAST lookup failed for TIC_" + str(tic_num) + " (rc=" + str(rc) + ", http=" + str(http_code) + ", empty body)"
        LAST_MAST_ERROR = err_msg
        _log_telemetry(err_msg)
        return None

    try:
        payload = json.loads(raw_txt)
    except Exception as json_err:
        err_msg = (
            "MAST lookup failed for TIC_"
            + str(tic_num)
            + " (rc="
            + str(rc)
            + ", http="
            + str(http_code)
            + ", JSON error: "
            + str(json_err)
            + ")"
        )
        LAST_MAST_ERROR = err_msg
        _log_telemetry(err_msg)
        return None

    if not isinstance(payload, dict) or "data" not in payload or not isinstance(payload.get("data"), list):
        err_msg = "MAST lookup failed for TIC_" + str(tic_num) + " (rc=" + str(rc) + ", http=" + str(http_code) + ", invalid payload)"
        LAST_MAST_ERROR = err_msg
        _log_telemetry(err_msg)
        return None

    return payload.get("data", [])


# ---------------------------------------------------------------------
# NAME: MAST Single-Star FITS URL Resolver
# FORMULA: uri = product["dataURL"]
# WHAT IT DOES: Finds one public TESS 1D light curve FITS URL for a TIC ID
# HOW IT HELPS: Streams real NASA TOI light curves into RAM for sibling search
# QUANTITIES:
#   tic_id   : Target TIC identifier string (string)
#   fits_url : Direct HTTPS download link for light curve FITS or empty string
# ---------------------------------------------------------------------
def resolve_tic_fits_url(tic_id, preferred_sector=0):
    global LAST_MAST_ERROR
    LAST_MAST_ERROR = ""

    # Step 1: Extract numeric TIC identifier
    tic_num = _extract_tic_number(tic_id)
    if tic_num <= 0:
        err_msg = "MAST lookup failed for " + str(tic_id) + " (invalid TIC ID)"
        LAST_MAST_ERROR = err_msg
        _log_telemetry(err_msg)
        return ""

    try:
        pref_sec = int(preferred_sector)
    except Exception:
        pref_sec = 0

    # Step 2: Query MAST CAOM API via DoH-enabled curl helper
    rows = _query_mast_caom_tess_lc_rows(tic_num, timeout_sec=15)
    if rows is None:
        return ""

    # Step 3: Select public SPOC _lc.fits matching preferred sector or newest sector
    best_url = ""
    best_sec = -1
    for row in rows:
        if not isinstance(row, dict):
            continue
        rights = str(row.get("dataRights", "")).strip().upper()
        if len(rights) > 0 and rights != "PUBLIC":
            continue
        data_uri = str(row.get("dataURL", "")).strip()
        low_uri = data_uri.lower()
        if not low_uri.endswith("_lc.fits"):
            continue
        if low_uri.endswith("fast-lc.fits"):
            continue

        try:
            sec_num = int(row.get("sequence_number", 0))
        except Exception:
            sec_num = 0

        if data_uri.startswith("http://") or data_uri.startswith("https://"):
            cand_url = data_uri
        else:
            cand_url = "https://mast.stsci.edu/api/v0.1/Download/file?uri=" + urllib.parse.quote(data_uri)

        if pref_sec > 0 and sec_num == pref_sec:
            return cand_url

        if len(best_url) == 0 or sec_num > best_sec:
            best_url = cand_url
            best_sec = sec_num

    if len(best_url) == 0:
        err_msg = "MAST lookup failed for TIC_" + str(tic_num) + " (rc=0, http=200, no public _lc.fits)"
        LAST_MAST_ERROR = err_msg
        _log_telemetry(err_msg)

    return best_url


def _first_nonempty_csv_cell(row, keys):
    for key_name in keys:
        if key_name in row:
            val = row.get(key_name)
            if val is not None and len(str(val).strip()) > 0:
                return val
    return None


def _parse_exofop_toi_csv_rows(csv_text, limit=20, source_tag="exofop_csv"):
    targets = []
    if not csv_text or len(csv_text.strip()) == 0:
        return targets

    clean_lines = []
    for raw_line in csv_text.splitlines():
        if raw_line.startswith("#"):
            continue
        clean_lines.append(raw_line)
    if len(clean_lines) < 2:
        return targets

    reader = csv.DictReader(clean_lines)
    for row in reader:
        if not isinstance(row, dict):
            continue
        tid_cell = _first_nonempty_csv_cell(row, ("TIC ID", "tid", "tic_id"))
        if tid_cell is None:
            continue
        tid_raw = str(tid_cell).strip().replace("TIC", "").replace("_", "").strip()
        if tid_raw.endswith(".0"):
            tid_raw = tid_raw[:-2]
        if not tid_raw.isdigit():
            continue
        period_val = safe_float_cell(_first_nonempty_csv_cell(row, ("Period (days)", "pl_orbper")), -1.0)
        mid_val = safe_float_cell(_first_nonempty_csv_cell(row, ("Epoch (BJD)", "pl_tranmid")), -1.0)
        durh_val = safe_float_cell(_first_nonempty_csv_cell(row, ("Duration (hours)", "pl_trandurh")), -1.0)
        if period_val <= config.TOLERANCE_ZERO or durh_val <= config.TOLERANCE_ZERO or mid_val < 0.0:
            continue
        if mid_val > 2450000.0:
            epoch_btjd = (mid_val - 2457000.0)
        else:
            epoch_btjd = mid_val

        dep_ppm = safe_float_cell(_first_nonempty_csv_cell(row, ("Depth (ppm)", "pl_trandep")), 1000.0)
        raw_ra = _first_nonempty_csv_cell(row, ("RA", "ra"))
        raw_dec = _first_nonempty_csv_cell(row, ("Dec", "dec"))
        if raw_ra is not None and ":" in str(raw_ra):
            ra_deg = _hms_to_deg(raw_ra)
        else:
            ra_deg = safe_float_cell(raw_ra, 0.0)
        if raw_dec is not None and ":" in str(raw_dec):
            dec_deg = _dms_to_deg(raw_dec)
        else:
            dec_deg = safe_float_cell(raw_dec, 0.0)
        teff_k = vetting.sanitize_teff_k(
            safe_float_cell(_first_nonempty_csv_cell(row, ("Stellar Eff Temp (K)", "st_teff")), 0.0)
        )
        rstar_sun = vetting.sanitize_stellar_radius(
            safe_float_cell(_first_nonempty_csv_cell(row, ("Stellar Radius (R_Sun)", "st_rad")), 0.0)
        )
        disp_cell = _first_nonempty_csv_cell(row, ("TFOPWG Disposition", "tfopwg_disp"))
        if disp_cell is not None:
            disp_str = str(disp_cell).strip()
        else:
            disp_str = "PC"
        if len(disp_str) == 0:
            disp_str = "PC"
        toi_cell = _first_nonempty_csv_cell(row, ("TOI", "toi"))
        if toi_cell is None:
            continue
        toi_val = str(toi_cell).strip()
        if len(toi_val) == 0:
            continue

        targets.append(
            {
                "tic_id": "TIC_" + tid_raw,
                "tid": int(tid_raw),
                "toi": toi_val,
                "period": period_val,
                "epoch": epoch_btjd,
                "duration": (durh_val / 24.0),
                "depth": (dep_ppm / 1000000.0),
                "ra": ra_deg,
                "dec": dec_deg,
                "teff": teff_k,
                "rstar": rstar_sun,
                "disposition": disp_str,
                "source": source_tag
            }
        )
        if (limit is not None) and (len(targets) >= int(limit)):
            break

    return targets


# ---------------------------------------------------------------------
# NAME: Dataset-Aware Sibling TOI Catalog Resolver
# FORMULA: sector_url -> slice TICs -> match TOIs, or ExoFOP CSV -> NASA TAP
# WHAT IT DOES: Fetches TOI host targets using the selected sibling dataset URL
# HOW IT HELPS: Binds sibling mode to live ExoFOP CSV or selected SPOC sector
# QUANTITIES:
#   limit       : Maximum number of TOI host targets to return (integer)
#   sector      : Selected SPOC sector integer or 0 for global TOI list
#   dataset_url : Attached ExoFOP CSV URL or SPOC sector .sh URL (string)
#   offline     : Use vetted offline fallback catalog when True (boolean)
#   targets     : List of TOI target dictionaries (list)
# ---------------------------------------------------------------------
def fetch_toi_targets_for_dataset(
    limit=20,
    sector=0,
    dataset_url="",
    offline=False,
    cache_path=None,
    offset=0,
    order="forward",
    skip_targets=None,
    scan_meta=None
):
    safe_limit = max(1, int(limit))
    if offline:
        return fetch_toi_target_catalog(
            limit=safe_limit,
            offline=True,
            cache_path=cache_path,
            offset=offset,
            order=order,
            skip_targets=skip_targets,
            scan_meta=scan_meta
        )

    clean_ds = str(dataset_url).strip()

    # Step 1: Resolve TOI hosts present in an attached SPOC sector manifest
    if clean_ds.endswith("_lc.sh") and int(sector) > 0:
        sec_meta = {}
        sec_items = fetch_sector_manifest_slice(
            sector=int(sector),
            offset=offset,
            count=80,
            offline=False,
            dataset_url=clean_ds,
            order=order,
            skip_targets=None,
            scan_meta=sec_meta
        )
        url_by_tid = {}
        tid_strs = []
        for it in sec_items:
            t_num = _extract_tic_number(it.get("tic_id", ""))
            if t_num > 0 and t_num not in url_by_tid:
                url_by_tid[t_num] = str(it.get("url", ""))
                tid_strs.append(str(t_num))

        if len(tid_strs) > 0:
            cache_file = _resolve_toi_cache_path(cache_path)
            cached_all = _load_fresh_toi_cache(cache_file, limit=None)
            matched = []
            skipped_n = 0
            if len(cached_all) > 0:
                for c_item in cached_all:
                    tid_int = int(c_item.get("tid", 0))
                    if tid_int in url_by_tid:
                        if _is_target_in_scanned(c_item, skip_targets):
                            skipped_n = (skipped_n + 1)
                            continue
                        c_copy = dict(c_item)
                        c_copy["fits_url"] = url_by_tid[tid_int]
                        matched.append(c_copy)
                        if len(matched) >= safe_limit:
                            break
                if len(matched) > 0 or skipped_n > 0:
                    if isinstance(scan_meta, dict):
                        scan_meta["skipped_count"] = skipped_n
                        scan_meta["next_offset"] = sec_meta.get("next_offset", max(0, int(offset)))
                        scan_meta["total_count"] = sec_meta.get("total_count", len(tid_strs))
                        scan_meta["latest_release_id"] = int(sector)
                    _log_telemetry("TOI catalog loaded: " + str(len(matched)) + " targets (source=cache)")
                    return matched
            else:
                select_cols = "tid,toi,ra,dec,pl_orbper,pl_tranmid,pl_trandurh,pl_trandep,st_teff,st_rad,tfopwg_disp"
                where_in = "tid in (" + ",".join(tid_strs[:60]) + ")"
                tab = query_exoplanet_archive("toi", select_cols, where_in)
                if tab is not None and len(tab) > 0:
                    for row in tab:
                        parsed = parse_toi_archive_row(row)
                        if parsed is not None:
                            if _is_target_in_scanned(parsed, skip_targets):
                                skipped_n = (skipped_n + 1)
                                continue
                            tid_int = int(parsed.get("tid", 0))
                            if tid_int in url_by_tid:
                                parsed["fits_url"] = url_by_tid[tid_int]
                            matched.append(parsed)
                            if len(matched) >= safe_limit:
                                break
                if len(matched) > 0 or skipped_n > 0:
                    if isinstance(scan_meta, dict):
                        scan_meta["skipped_count"] = skipped_n
                        scan_meta["next_offset"] = sec_meta.get("next_offset", max(0, int(offset)))
                        scan_meta["total_count"] = sec_meta.get("total_count", len(tid_strs))
                        scan_meta["latest_release_id"] = int(sector)
                    _log_telemetry("TOI catalog loaded: " + str(len(matched)) + " targets (source=live)")
                    return matched

    # Step 2: Query NASA TAP first with ExoFOP fallback and 24h local cache
    if "exofop.ipac.caltech.edu" in clean_ds and "download_toi.php" in clean_ds:
        return fetch_toi_catalog(
            limit=safe_limit,
            offline=False,
            cache_path=cache_path,
            offset=offset,
            order=order,
            skip_targets=skip_targets,
            scan_meta=scan_meta,
            exofop_url=clean_ds
        )

    # Step 3: Fall back to NASA TAP primary -> ExoFOP -> local TOI cache
    return fetch_toi_catalog(
        limit=safe_limit,
        offline=False,
        cache_path=cache_path,
        offset=offset,
        order=order,
        skip_targets=skip_targets,
        scan_meta=scan_meta
    )


# ---------------------------------------------------------------------
# NAME: Remote TAP JSON Fetcher via Curl
# FORMULA: url = endpoint + "?request=doQuery&lang=ADQL&format=json&query=" + q
# WHAT IT DOES: Fetches ADQL query JSON responses via curl with bounded timeout
# HOW IT HELPS: Cross-matches candidates against SIMBAD and VSX with zero disk DBs
# QUANTITIES:
#   endpoint_url : TAP /sync HTTP endpoint URL (string)
#   adql_query   : ADQL SQL query string (string)
#   timeout_s    : Request timeout in seconds (integer, s)
#   max_retries  : Maximum total curl query attempts on failure (integer)
#   payload      : Parsed JSON response dictionary or None on network error
# ---------------------------------------------------------------------
def fetch_tap_json_via_curl(endpoint_url, adql_query, timeout_s=10, max_retries=2):
    # Step 1: Format ADQL query parameters cleanly via HTTP GET
    encoded_q = urllib.parse.quote(adql_query, safe="")
    full_url = (
        endpoint_url
        + "?request=doQuery&lang=adql&format=json&query="
        + encoded_q
    )
    safe_t = max(2, int(timeout_s))

    # Step 2: Execute bounded resilient curl call with retries on network timeout
    attempts = max(1, int(max_retries))
    last_err = ""
    body_snippet = ""
    for _ in range(attempts):
        try:
            res = fetch_url_resilient(
                full_url,
                connect_timeout=min(6, safe_t),
                max_time=safe_t,
                text_mode=True
            )
            rc = int(res.get("rc", -1))
            http_code = int(res.get("http_code", 0))
            out_txt = str(res.get("text", "")).strip()
            body_snippet = out_txt.replace("\r", " ").replace("\n", " ")[:160]
            if res.get("ok") and len(out_txt) > 0:
                payload = json.loads(out_txt)
                if isinstance(payload, dict) and "data" in payload:
                    return payload
                last_err = "missing data key (rc=" + str(rc) + ", http=" + str(http_code) + ")"
            else:
                last_err = "rc=" + str(rc) + ", http=" + str(http_code)
                stderr_err = str(res.get("stderr_error", "")).strip()
                if rc != 0 and len(stderr_err) > 0:
                    last_err = last_err + " | " + stderr_err
                if http_code >= 400 and http_code < 500:
                    break
        except Exception as tap_err:
            last_err = str(tap_err)

    err_msg = "TAP JSON query failed for " + str(endpoint_url) + " (" + last_err + ")"
    if len(body_snippet) > 0:
        err_msg = err_msg + " | body: " + body_snippet
    _log_telemetry(err_msg)
    return None


# ---------------------------------------------------------------------
# NAME: TAP JSON Column Index Resolver
# FORMULA: col_idx = idx where metadata[idx]["name"].lower() == target_lower
# WHAT IT DOES: Finds target column index inside IVOA TAP JSON metadata blocks
# HOW IT HELPS: Reads TAP result columns safely even if column order varies
# QUANTITIES:
#   payload      : Parsed IVOA TAP JSON dictionary (dict)
#   target_name  : Case-insensitive column name to locate (string)
#   default_idx  : Fallback column index when metadata is omitted (integer)
#   resolved_idx : Resolved integer column index (integer)
# ---------------------------------------------------------------------
def resolve_tap_column_index(payload, target_name, default_idx):
    # Step 1: Search metadata descriptors case-insensitively
    meta_list = payload.get("metadata", [])
    target_low = str(target_name).strip().lower()
    if isinstance(meta_list, list):
        for idx, col_meta in enumerate(meta_list):
            if isinstance(col_meta, dict):
                raw_name = str(col_meta.get("name", "")).strip().lower()
                if raw_name == target_low:
                    return idx

    return int(default_idx)


# ---------------------------------------------------------------------
# NAME: SIMBAD Remote TAP Cone Search
# FORMULA: CIRCLE('ICRS', ra, dec, radius_deg) over basic table
# WHAT IT DOES: Queries CDS SIMBAD TAP service for object type near candidate sky coord
# HOW IT HELPS: Flags known eclipsing binaries and variables on diskless queries
# QUANTITIES:
#   ra         : Right ascension in degrees (float64, deg)
#   dec        : Declination in degrees (float64, deg)
#   radius_deg : Search cone radius in degrees (float64, deg)
#   otype_str  : Matched SIMBAD otype, "none", or "catalog_offline" (string)
# ---------------------------------------------------------------------
def query_simbad_otype(ra, dec, radius_deg=0.004167):
    # Step 1: Format ADQL query across 15-arcsecond cone around candidate
    ra_s = format(float(ra), ".6f")
    dec_s = format(float(dec), ".6f")
    rad_s = format(float(radius_deg), ".6f")
    adql = (
        "SELECT TOP 3 main_id, otype, otype_txt FROM basic "
        + "WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', "
        + ra_s
        + ", "
        + dec_s
        + ", "
        + rad_s
        + "))"
    )
    simbad_endpoints = [
        "https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
        "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync",
        "https://simbad.idia.ac.za/simbad/sim-tap/sync"
    ]

    # Step 2: Fetch remote JSON via bounded curl helper across CDS mirrors
    payload = None
    for endpoint in simbad_endpoints:
        payload = fetch_tap_json_via_curl(endpoint, adql, timeout_s=15, max_retries=1)
        if payload is not None:
            break
    if payload is None:
        return "catalog_offline"

    rows = payload.get("data", [])
    if not isinstance(rows, list) or len(rows) == 0:
        return "none"

    # Step 3: Extract best object type across returned top rows
    otype_idx = resolve_tap_column_index(payload, "otype", 1)
    bin_codes = {"EB*", "AL*", "BL*", "WU*", "SB*", "EL*", "ECLBIN"}
    var_codes = {"V*", "RR*", "DS*", "BY*", "RS*", "RO*", "CE*", "MI*", "PU*", "CV*", "PULSV*", "ROTV*"}

    first_val = ""
    best_var = ""
    for row in rows:
        if isinstance(row, list) and len(row) > otype_idx and row[otype_idx] is not None:
            val_str = str(row[otype_idx]).strip()
            if len(val_str) > 0:
                if len(first_val) == 0:
                    first_val = val_str
                up_val = val_str.upper()
                if up_val in bin_codes:
                    return val_str
                if up_val in var_codes and len(best_var) == 0:
                    best_var = val_str

    if len(best_var) > 0:
        return best_var
    if len(first_val) > 0:
        return first_val
    return "none"


# ---------------------------------------------------------------------
# NAME: AAVSO VSX Remote VizieR TAP Cone Search
# FORMULA: CIRCLE('ICRS', RAJ2000, DEJ2000, radius_deg) over "B/vsx/vsx"
# WHAT IT DOES: Queries VizieR AAVSO VSX variable index near candidate coordinates
# HOW IT HELPS: Identifies known eclipsing binaries, variables, and EP exoplanets
# QUANTITIES:
#   ra         : Right ascension in degrees (float64, deg)
#   dec        : Declination in degrees (float64, deg)
#   radius_deg : Search cone radius in degrees (float64, deg)
#   vsx_str    : Matched VSX Type code, "none", or "catalog_offline" (string)
# ---------------------------------------------------------------------
def query_vsx_type(ra, dec, radius_deg=0.004167):
    # Step 1: Format ADQL query across 15-arcsecond cone around candidate
    ra_s = format(float(ra), ".6f")
    dec_s = format(float(dec), ".6f")
    rad_s = format(float(radius_deg), ".6f")
    adql = (
        'SELECT TOP 3 Name, Type, Period FROM "B/vsx/vsx" '
        + "WHERE 1=CONTAINS(POINT('ICRS', RAJ2000, DEJ2000), CIRCLE('ICRS', "
        + ra_s
        + ", "
        + dec_s
        + ", "
        + rad_s
        + "))"
    )
    vizier_endpoints = [
        "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync",
        "https://tapvizier.u-strasbg.fr/TAPVizieR/tap/sync"
    ]

    # Step 2: Fetch remote JSON via bounded 20s DoH curl helper and mirror fallback
    payload = None
    for endpoint in vizier_endpoints:
        payload = fetch_tap_json_via_curl(endpoint, adql, timeout_s=20, max_retries=1)
        if payload is not None:
            break
    if payload is None:
        return "catalog_offline"

    rows = payload.get("data", [])
    if not isinstance(rows, list) or len(rows) == 0:
        return "none"

    # Step 3: Extract variability Type prioritizing binaries, EP, and variables
    type_idx = resolve_tap_column_index(payload, "type", 1)
    bin_codes = {"EA", "EB", "EW", "EC", "ED", "ESD", "E"}
    var_codes = {"BY", "RS", "ROT", "ELL", "DSCT", "GDOR", "RR", "RRAB", "RRC", "CEP", "SR", "M", "CV", "VAR"}

    first_val = ""
    best_ep = ""
    best_var = ""
    for row in rows:
        if isinstance(row, list) and len(row) > type_idx and row[type_idx] is not None:
            val_str = str(row[type_idx]).strip()
            if len(val_str) > 0:
                if len(first_val) == 0:
                    first_val = val_str
                cleaned = val_str.replace("/", " ").replace("+", " ").replace("|", " ").replace(",", " ").replace(";", " ")
                tokens = cleaned.split()
                for raw_tok in tokens:
                    up_tok = raw_tok.strip().upper()
                    if up_tok in bin_codes:
                        return val_str
                    if up_tok == "EP" and len(best_ep) == 0:
                        best_ep = val_str
                    if up_tok in var_codes and len(best_var) == 0:
                        best_var = val_str

    if len(best_ep) > 0:
        return best_ep
    if len(best_var) > 0:
        return best_var
    if len(first_val) > 0:
        return first_val
    return "none"


def _parse_pos_float(val):
    try:
        num = float(val)
        if num > 0.0:
            return num
    except Exception:
        return -1.0
    return -1.0


def _extract_tic_number(tic_id):
    raw_txt = str(tic_id).strip().upper()
    digits = []
    for ch in raw_txt:
        if ch.isdigit():
            digits.append(ch)
        elif len(digits) > 0:
            break
    if len(digits) == 0:
        return 0
    try:
        return int("".join(digits))
    except Exception:
        return 0


def _extract_exofop_js_array(raw_html, var_name):
    markers = (
        "var " + var_name + " =",
        "var " + var_name + "="
    )
    start_idx = -1
    marker_len = 0
    for marker in markers:
        pos = raw_html.find(marker)
        if pos >= 0:
            start_idx = pos + len(marker)
            marker_len = len(marker)
            break
    if start_idx < 0 or marker_len <= 0:
        return []

    html_len = len(raw_html)
    while start_idx < html_len and raw_html[start_idx].isspace():
        start_idx += 1
    if start_idx >= html_len or raw_html[start_idx] != "[":
        return []

    try:
        decoder = json.JSONDecoder()
        parsed_obj, _ = decoder.raw_decode(raw_html, start_idx)
        if isinstance(parsed_obj, list):
            return parsed_obj
    except Exception as js_err:
        _log_telemetry("ExoFOP JS array parse failed for " + str(var_name) + ": " + str(js_err))
        return []
    return []


def _exofop_period_matches(cand_p, cat_p):
    if cand_p <= 0.0 or cat_p <= 0.0:
        return True
    ratios = (1.0, 2.0, 0.5)
    for mult in ratios:
        scaled_cand = cand_p * mult
        denom = max(cat_p, scaled_cand)
        if denom > 0.0 and (abs(cat_p - scaled_cand) / denom) <= 0.05:
            return True
    return False


# ---------------------------------------------------------------------
# NAME: ExoFOP-TESS Candidate Cross-Match Query
# FORMULA: target.php?id=<TIC> -> rowData (TOI), rowData2 (CTOI), rowData3 (P)
# WHAT IT DOES: Queries ExoFOP-TESS for TOIs, CTOIs, and TFOPWG false positives
# HOW IT HELPS: Flags known false positives, CTOIs, and TOIs at candidate periods
# QUANTITIES:
#   tic_id        : TESS Input Catalog identifier string or integer
#   period_d      : Detected candidate orbital period in days (float64, d)
#   exofop_status : Status token in {known_fp, known_ctoi, known_toi, clear_novel, catalog_offline}
# ---------------------------------------------------------------------
def query_exofop_tess(tic_id, period_d=0.0):
    # Step 1: Parse TIC integer cleanly and validate target ID
    tic_num = _extract_tic_number(tic_id)
    if tic_num <= 0:
        return "clear_novel"

    cand_p = _parse_pos_float(period_d)
    url = "https://exofop.ipac.caltech.edu/tess/target.php?id=" + str(tic_num)

    # Step 2: Fetch ExoFOP target page via resilient IPv4 transport
    raw_text = ""
    last_exo_err = ""
    for _ in range(2):
        try:
            res_exo = fetch_url_resilient(
                url,
                connect_timeout=6,
                max_time=10,
                text_mode=True
            )
            out_txt = str(res_exo.get("text", ""))
            if res_exo.get("ok") and len(out_txt.strip()) > 0:
                raw_text = out_txt
                break
            last_exo_err = "rc=" + str(res_exo.get("rc", -1)) + ", http=" + str(res_exo.get("http_code", 0))
            exo_stderr = str(res_exo.get("stderr_error", "")).strip()
            if int(res_exo.get("rc", -1)) != 0 and len(exo_stderr) > 0:
                last_exo_err = last_exo_err + " | " + exo_stderr
        except Exception as exo_err:
            last_exo_err = str(exo_err)

    if len(raw_text) == 0:
        _log_telemetry("ExoFOP target query failed for TIC_" + str(tic_num) + " (" + last_exo_err + ")")
        return "catalog_offline"

    # Step 3: Decode JSON or ExoFOP embedded AG-Grid rowData payloads
    toi_rows = []
    ctoi_rows = []
    param_rows = []
    stripped = raw_text.lstrip()
    parsed_json = False

    if stripped.startswith("{") or stripped.startswith("["):
        try:
            payload = json.loads(stripped)
            parsed_json = True
            if isinstance(payload, dict):
                if isinstance(payload.get("tois"), list):
                    toi_rows = payload.get("tois")
                if isinstance(payload.get("ctois"), list):
                    ctoi_rows = payload.get("ctois")
                if isinstance(payload.get("params"), list):
                    param_rows = payload.get("params")
            elif isinstance(payload, list):
                toi_rows = payload
        except Exception:
            parsed_json = False

    if not parsed_json:
        has_row_marker = ("var rowData" in raw_text)
        low_text = raw_text.lower()
        has_exofop_banner = ("exofop" in low_text) and (("tic" in low_text) or ("not found" in low_text))
        if (not has_row_marker) and (not has_exofop_banner):
            return "catalog_offline"
        toi_rows = _extract_exofop_js_array(raw_text, "rowData")
        ctoi_rows = _extract_exofop_js_array(raw_text, "rowData2")
        param_rows = _extract_exofop_js_array(raw_text, "rowData3")

    # Step 4: Index orbital periods by catalog section and signal name
    period_map = {}
    cur_prov = ""
    for prow in param_rows:
        if not isinstance(prow, dict):
            continue
        if "prov" in prow:
            cur_prov = str(prow.get("prov", "")).strip().lower()
            continue
        per_val = _parse_pos_float(prow.get("per", prow.get("pl_orbper", -1.0)))
        if per_val > 0.0:
            toi_key = str(prow.get("toi", "")).strip().upper()
            name_key = str(prow.get("name", "")).strip().upper()
            if len(toi_key) > 0:
                period_map[(cur_prov, toi_key)] = per_val
                period_map[("", toi_key)] = per_val
            if len(name_key) > 0:
                period_map[(cur_prov, name_key)] = per_val
                period_map[("", name_key)] = per_val

    # Step 5: Match candidate period against TOI and CTOI records
    fp_codes = {"FP", "FA", "EB", "NEB", "BEB"}
    keep_codes = {"CP", "KP", "PC"}
    matched_fp = False
    matched_toi = False
    matched_ctoi = False

    for trow in toi_rows:
        if not isinstance(trow, dict):
            continue
        toi_key = str(trow.get("toi", "")).strip().upper()
        ctoi_key = str(trow.get("ctoi", "")).strip().upper()
        row_p = _parse_pos_float(trow.get("per", trow.get("pl_orbper", -1.0)))
        if row_p <= 0.0 and len(toi_key) > 0:
            row_p = period_map.get(("toi", toi_key), period_map.get(("", toi_key), -1.0))
        if row_p <= 0.0 and len(ctoi_key) > 0:
            row_p = period_map.get(("toi", ctoi_key), period_map.get(("", ctoi_key), -1.0))

        if not _exofop_period_matches(cand_p, row_p):
            continue

        disp_tfop = str(trow.get("disp_tfop", trow.get("tfopwg_disp", ""))).strip().upper()
        disp_tess = str(trow.get("disp_tess", trow.get("tess_disp", ""))).strip().upper()
        if disp_tfop in fp_codes:
            matched_fp = True
        elif (disp_tfop not in keep_codes) and (disp_tess in fp_codes):
            matched_fp = True
        else:
            matched_toi = True

    if matched_fp:
        return "known_fp"
    if matched_toi:
        return "known_toi"

    for crow in ctoi_rows:
        if not isinstance(crow, dict):
            continue
        ctoi_key = str(crow.get("ctoi", "")).strip().upper()
        row_p = _parse_pos_float(crow.get("per", -1.0))
        if row_p <= 0.0 and len(ctoi_key) > 0:
            row_p = period_map.get(("ctoi", ctoi_key), period_map.get(("", ctoi_key), -1.0))

        if not _exofop_period_matches(cand_p, row_p):
            continue

        cdisp = str(crow.get("cdisp", "")).strip().upper()
        tdisp = str(crow.get("tdisp", "")).strip().upper()
        if tdisp in fp_codes or ((tdisp not in keep_codes) and (cdisp in fp_codes)):
            matched_fp = True
        else:
            matched_ctoi = True

    if matched_fp:
        return "known_fp"
    if matched_ctoi:
        return "known_ctoi"
    return "clear_novel"


# ---------------------------------------------------------------------
# NAME: MAST Multi-Sector TESS Light Curve URL Discovery
# FORMULA: Mast.Caom.Filtered(obs_collection=TESS, target_name=TIC) -> _lc.fits
# WHAT IT DOES: Fetches other TESS sector SPOC light curve URLs for one TIC star
# HOW IT HELPS: Enables selective Stage E2 cross-sector validation in RAM
# QUANTITIES:
#   tic_id         : Target TIC identifier string or integer
#   current_sector : Sector number already analyzed (integer)
#   max_sectors    : Maximum number of extra sectors to return (integer)
#   sector_items   : List of sector and FITS URL dicts sorted newest first
# ---------------------------------------------------------------------
def fetch_other_tess_sector_urls(tic_id, current_sector, max_sectors=3):
    # Step 1: Parse TIC integer and guard inputs
    tic_num = _extract_tic_number(tic_id)
    if tic_num <= 0:
        return []

    try:
        cur_sec = int(current_sector)
    except Exception:
        cur_sec = 0

    try:
        lim = max(1, int(max_sectors))
    except Exception:
        lim = 3

    # Step 2: Query MAST CAOM JSON API for TESS time-series observations
    rows = _query_mast_caom_tess_lc_rows(tic_num, timeout_sec=12)
    if rows is None or len(rows) == 0:
        return []

    # Step 3: Filter distinct non-current SPOC 2-minute _lc.fits sectors
    by_sector = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        rights = str(row.get("dataRights", "")).strip().upper()
        if len(rights) > 0 and rights != "PUBLIC":
            continue
        try:
            sec_num = int(row.get("sequence_number", 0))
        except Exception:
            sec_num = 0
        if sec_num <= 0 or sec_num == cur_sec:
            continue

        data_uri = str(row.get("dataURL", "")).strip()
        low_uri = data_uri.lower()
        if not low_uri.endswith("_lc.fits"):
            continue
        if low_uri.endswith("fast-lc.fits"):
            continue

        if sec_num not in by_sector:
            dl_url = "https://mast.stsci.edu/api/v0.1/Download/file?uri=" + urllib.parse.quote(data_uri)
            by_sector[sec_num] = {
                "sector": sec_num,
                "url": dl_url,
                "data_uri": data_uri,
                "tic_id": "TIC_" + str(tic_num)
            }

    sec_keys = sorted(by_sector.keys(), reverse=True)
    sector_items = []
    for sk in sec_keys[:lim]:
        sector_items.append(by_sector[sk])

    return sector_items


def _parse_hlsp_manifest_slice(raw_slice, source_tag, safe_sector, skip_first_partial):
    rows = []
    if len(raw_slice) == 0:
        return rows
    lines = raw_slice.splitlines()
    if skip_first_partial and len(lines) > 1:
        lines = lines[1:]

    for raw_line in lines:
        low_line = raw_line.lower()
        if "<html" in low_line:
            continue
        if "_llc.fits" not in low_line or "https://" not in raw_line:
            continue

        tokens = raw_line.split()
        fits_url = ""
        filename = ""
        for raw_tok in tokens:
            tok = raw_tok.strip().strip("'\"")
            if tok.startswith("https://") and ".fits" in tok.lower():
                fits_url = tok
            elif tok.lower().endswith("_llc.fits"):
                filename = tok

        if len(fits_url) == 0:
            continue

        if len(filename) == 0:
            filename = fits_url.split("/")[-1].split("?")[0]

        tic_id = "TIC_UNKNOWN"
        low_fn = filename.lower()
        if "gaiaid-" in low_fn:
            gaia_part = low_fn.split("gaiaid-", 1)[1]
            gaia_digits = []
            for ch in gaia_part:
                if ch.isdigit():
                    gaia_digits.append(ch)
                else:
                    break
            if len(gaia_digits) > 0:
                tic_id = "GAIA_" + "".join(gaia_digits)
        else:
            parts = filename.split("-")
            if len(parts) >= 2:
                raw_tid = parts[1].split("_")[0].lstrip("0")
                if raw_tid.isdigit():
                    tic_id = "TIC_" + raw_tid

        rows.append(
            {
                "tic_id": tic_id,
                "filename": filename,
                "url": fits_url,
                "sector": safe_sector,
                "hlsp_source": source_tag,
                "source": "hlsp_manifest"
            }
        )
    return rows


def _query_hlsp_caom_api(safe_sector, safe_offset, safe_count, provenance_list=None):
    prov_values = []
    if provenance_list:
        for p_item in provenance_list:
            clean_p = str(p_item).strip().upper()
            if len(clean_p) > 0 and clean_p not in prov_values:
                prov_values.append(clean_p)
    if len(prov_values) == 0:
        prov_values = ["QLP", "TGLC"]

    req_obj = {
        "service": "Mast.Caom.Filtered",
        "format": "json",
        "pagesize": max(6, min(50, (safe_offset + safe_count) * 2)),
        "page": 1,
        "params": {
            "columns": "obs_id,target_name,provenance_name,sequence_number,dataURL,dataproduct_type",
            "filters": [
                {"paramName": "obs_collection", "values": ["HLSP"]},
                {"paramName": "provenance_name", "values": prov_values},
                {"paramName": "sequence_number", "values": [int(safe_sector)]},
                {"paramName": "dataproduct_type", "values": ["timeseries"]}
            ]
        }
    }
    post_body = "request=" + urllib.parse.quote(json.dumps(req_obj))
    rows_out = []
    try:
        res_hlsp = fetch_url_resilient(
            "https://mast.stsci.edu/api/v0/invoke",
            connect_timeout=6,
            max_time=12,
            post_data=post_body,
            text_mode=True
        )
        out_txt = str(res_hlsp.get("text", "")).strip()
        if not res_hlsp.get("ok"):
            hlsp_err = (
                "MAST HLSP CAOM query failed (rc="
                + str(res_hlsp.get("rc", -1))
                + ", http="
                + str(res_hlsp.get("http_code", 0))
                + ")"
            )
            hlsp_stderr = str(res_hlsp.get("stderr_error", "")).strip()
            if int(res_hlsp.get("rc", -1)) != 0 and len(hlsp_stderr) > 0:
                hlsp_err = hlsp_err + " | " + hlsp_stderr
            _log_telemetry(hlsp_err)
            return []
        if len(out_txt) > 0:
            payload = json.loads(out_txt)
            raw_data = payload.get("data", [])
            if isinstance(raw_data, list):
                for row in raw_data:
                    if not isinstance(row, dict):
                        continue
                    data_uri = str(row.get("dataURL", "")).strip()
                    low_uri = data_uri.lower()
                    if (".fits" not in low_uri) or ("_lc" not in low_uri and "_llc" not in low_uri):
                        continue
                    prov = str(row.get("provenance_name", "")).strip().upper()
                    if "TGLC" in prov or "tglc" in low_uri:
                        hlsp_src = "TGLC"
                    else:
                        hlsp_src = "QLP"
                    t_num = _extract_tic_number(row.get("target_name", ""))
                    if t_num > 0:
                        tic_id = "TIC_" + str(t_num)
                    else:
                        tic_id = "TIC_UNKNOWN"
                    if data_uri.startswith("http"):
                        dl_url = data_uri
                    else:
                        dl_url = "https://mast.stsci.edu/api/v0.1/Download/file?uri=" + urllib.parse.quote(data_uri)
                    rows_out.append(
                        {
                            "tic_id": tic_id,
                            "filename": data_uri.split("/")[-1],
                            "url": dl_url,
                            "sector": safe_sector,
                            "hlsp_source": hlsp_src,
                            "source": "hlsp_caom_api"
                        }
                    )
    except Exception as hlsp_err:
        _log_telemetry("MAST HLSP CAOM query failed: " + str(hlsp_err))
        return []
    return rows_out


def _query_hlsp_sector_urls(sec_num, off_num, cnt_num):
    caom_rows = _query_hlsp_caom_api(sec_num, off_num, cnt_num)
    if len(caom_rows) > 0:
        if off_num > 0 and len(caom_rows) > off_num:
            return caom_rows[off_num:(off_num + cnt_num)]
        return caom_rows[:cnt_num]

    sec4 = str(sec_num).zfill(4)
    qlp_url = (
        "https://archive.stsci.edu/hlsps/qlp/download_scripts/hlsp_qlp_tess_ffi_s"
        + sec4
        + "_tess_v01_llc-fits.sh"
    )
    tglc_url = (
        "https://archive.stsci.edu/hlsps/tglc/download_scripts/hlsp_tglc_tess_ffi_s"
        + sec4
        + "_tess_v1_llc.sh"
    )

    if off_num < 150:
        start_byte = 0
        span_bytes = 65536
        slice_start = off_num
        skip_first = False
    else:
        start_byte = max(0, (off_num * 280) - 512)
        span_bytes = max(32768, (cnt_num * 700))
        slice_start = 0
        skip_first = True

    end_byte = start_byte + span_bytes
    qlp_slice = slice_manifest_range(qlp_url, start_byte, end_byte)
    tglc_slice = slice_manifest_range(tglc_url, start_byte, end_byte)

    qlp_rows = _parse_hlsp_manifest_slice(qlp_slice, "QLP", sec_num, skip_first)
    tglc_rows = _parse_hlsp_manifest_slice(tglc_slice, "TGLC", sec_num, skip_first)

    if slice_start > 0:
        qlp_rows = qlp_rows[slice_start:]
        tglc_rows = tglc_rows[slice_start:]

    merged = []
    q_idx = 0
    t_idx = 0
    while len(merged) < cnt_num and (q_idx < len(qlp_rows) or t_idx < len(tglc_rows)):
        if q_idx < len(qlp_rows):
            merged.append(qlp_rows[q_idx])
            q_idx += 1
        if len(merged) >= cnt_num:
            break
        if t_idx < len(tglc_rows):
            merged.append(tglc_rows[t_idx])
            t_idx += 1
    return merged


# ---------------------------------------------------------------------
# NAME: Faint Star HLSP Manifest Slicer (QLP / TGLC)
# FORMULA: items = CAOM_HLSP(sector) or STScI_HLSP(sector) -> fallback Sector 55
# WHAT IT DOES: Fetches real QLP and TGLC URLs via MAST CAOM API or STScI scripts
# HOW IT HELPS: Searches faint magnitude stars (Tmag 13-16) without synthetic fakes
# QUANTITIES:
#   sector  : TESS Sector number (integer)
#   offset  : Zero-based target index offset inside manifest (integer)
#   count   : Maximum number of faint star URLs to return (integer)
#   offline : Return synthetic offline benchmark targets ONLY when True (boolean)
#   items   : List of target dictionaries containing url and hlsp_source
# ---------------------------------------------------------------------
def _slice_caom_rows_with_skip(caom_rows, safe_offset, safe_count, order="forward", skip_targets=None):
    rows = list(caom_rows)
    if str(order).strip().lower() == "reverse":
        rows.reverse()
    total_cnt = len(rows)
    cur_idx = max(0, int(safe_offset))
    selected = []
    skipped_n = 0
    while cur_idx < len(rows) and len(selected) < safe_count:
        cand = rows[cur_idx]
        cur_idx = (cur_idx + 1)
        if _is_target_in_scanned(cand, skip_targets):
            skipped_n = (skipped_n + 1)
            continue
        selected.append(cand)
    return selected, skipped_n, cur_idx, total_cnt


def _slice_single_hlsp_script(
    script_url,
    source_tag,
    safe_sector,
    safe_offset,
    safe_count,
    order="forward",
    skip_targets=None,
    scan_meta=None
):
    clean_order = str(order).strip().lower()
    selected = []
    skipped_n = 0
    consumed_n = 0
    est_total = 0
    manifest_loaded = False
    seen_urls = set()

    if clean_order == "reverse":
        selected, skipped_n, consumed_n, est_total, manifest_loaded = _fetch_reverse_manifest_tail(
            script_url,
            280,
            "hlsp",
            safe_sector,
            source_tag,
            safe_offset,
            safe_count,
            skip_targets
        )
    else:
        cur_byte = 0
        span_bytes = 65536
        chunk_iter = 0
        while len(selected) < safe_count and chunk_iter < 6:
            if chunk_iter == 0:
                if safe_offset < 150:
                    cur_byte = 0
                    span_bytes = 65536
                    slice_start = safe_offset
                    skip_first = False
                else:
                    cur_byte = max(0, (safe_offset * 280) - 512)
                    span_bytes = max(32768, (safe_count * 700))
                    slice_start = 0
                    skip_first = True
            else:
                slice_start = 0
                skip_first = True
                span_bytes = max(32768, (safe_count * 700))

            end_byte = (cur_byte + span_bytes)
            raw_slice = slice_manifest_range(script_url, cur_byte, end_byte)
            if len(raw_slice) == 0:
                break
            parsed_rows = _parse_hlsp_manifest_slice(raw_slice, source_tag, safe_sector, skip_first)
            if len(parsed_rows) > 0:
                manifest_loaded = True
            if slice_start > 0:
                cand_rows = parsed_rows[slice_start:]
            else:
                cand_rows = parsed_rows

            for cand in cand_rows:
                u_key = str(cand.get("url", ""))
                if u_key in seen_urls:
                    continue
                seen_urls.add(u_key)
                consumed_n = (consumed_n + 1)
                if _is_target_in_scanned(cand, skip_targets):
                    skipped_n = (skipped_n + 1)
                    continue
                selected.append(cand)
                if len(selected) >= safe_count:
                    break

            if len(raw_slice.encode("utf-8", errors="replace")) < (span_bytes - 512) or len(cand_rows) == 0:
                break
            cur_byte = (end_byte + 1)
            chunk_iter = (chunk_iter + 1)

    if isinstance(scan_meta, dict):
        scan_meta["skipped_count"] = skipped_n
        scan_meta["next_offset"] = (safe_offset + consumed_n)
        scan_meta["latest_release_id"] = safe_sector
        scan_meta["total_count"] = est_total
        scan_meta["manifest_loaded"] = manifest_loaded

    return selected


def fetch_faint_hlsp_targets(
    sector,
    offset=0,
    count=15,
    offline=False,
    dataset_url="",
    order="forward",
    skip_targets=None,
    scan_meta=None
):
    # Step 1: Normalize bounds and return offline synthetic targets only if offline=True
    safe_sector = int(sector)
    safe_offset = max(0, int(offset))
    safe_count = max(1, int(count))

    if offline:
        sec4 = str(safe_sector).zfill(4)
        fallback_items = [
            {
                "tic_id": "TIC_5114860",
                "filename": "hlsp_qlp_tess_ffi_s" + sec4 + "-0000000005114860_tess_v01_llc.fits",
                "url": (
                    "https://mast.stsci.edu/api/v0.1/Download/file/?uri=mast:HLSP/qlp/s"
                    + sec4
                    + "/0000/0000/0511/4860/hlsp_qlp_tess_ffi_s"
                    + sec4
                    + "-0000000005114860_tess_v01_llc.fits"
                ),
                "sector": safe_sector,
                "hlsp_source": "QLP",
                "source": "offline_fallback"
            },
            {
                "tic_id": "TIC_352626643",
                "filename": "hlsp_tglc_tess_ffi_gaiaid-1738568371618586752-s" + sec4 + "-cam1-ccd1_tess_v1_llc.fits",
                "url": (
                    "https://archive.stsci.edu/hlsps/tglc/s"
                    + sec4
                    + "/cam1-ccd1/0017/3856/8371/6185/hlsp_tglc_tess_ffi_gaiaid-1738568371618586752-s"
                    + sec4
                    + "-cam1-ccd1_tess_v1_llc.fits"
                ),
                "sector": safe_sector,
                "hlsp_source": "TGLC",
                "source": "offline_fallback"
            }
        ]
        items_off = fallback_items[:safe_count]
        if isinstance(scan_meta, dict):
            scan_meta["skipped_count"] = 0
            scan_meta["next_offset"] = (safe_offset + len(items_off))
            scan_meta["latest_release_id"] = safe_sector
            scan_meta["total_count"] = len(fallback_items)
        return items_off

    # Step 2: Use attached dataset_url directly when provided (.sh script or mast_caom://)
    clean_ds = str(dataset_url).strip()
    if len(clean_ds) > 0:
        low_ds = clean_ds.lower()
        if low_ds.startswith("mast_caom://"):
            caom_parts = clean_ds[len("mast_caom://"):].strip("/").split("/")
            prov_tag = "QLP"
            caom_sec = safe_sector
            for cp in caom_parts:
                up_cp = cp.strip().upper()
                if up_cp in ("QLP", "TGLC"):
                    prov_tag = up_cp
                elif cp.strip().isdigit():
                    caom_sec = int(cp.strip())
            caom_rows = _query_hlsp_caom_api(
                caom_sec,
                safe_offset,
                safe_count,
                provenance_list=[prov_tag]
            )
            items, sk_n, nx_off, tot_n = _slice_caom_rows_with_skip(
                caom_rows,
                safe_offset,
                safe_count,
                order=order,
                skip_targets=skip_targets
            )
            if isinstance(scan_meta, dict):
                scan_meta["skipped_count"] = sk_n
                scan_meta["next_offset"] = nx_off
                scan_meta["latest_release_id"] = caom_sec
                scan_meta["total_count"] = tot_n
            return items

        if low_ds.endswith(".sh") and (low_ds.startswith("https://") or low_ds.startswith("http://")):
            if "tglc" in low_ds:
                src_tag = "TGLC"
            else:
                src_tag = "QLP"
            sh_meta = {}
            items = _slice_single_hlsp_script(
                clean_ds,
                src_tag,
                safe_sector,
                safe_offset,
                safe_count,
                order=order,
                skip_targets=skip_targets,
                scan_meta=sh_meta
            )
            if (not sh_meta.get("manifest_loaded", False)) and len(items) == 0 and int(sh_meta.get("skipped_count", 0)) == 0:
                caom_rows = _query_hlsp_caom_api(
                    safe_sector,
                    safe_offset,
                    safe_count,
                    provenance_list=[src_tag]
                )
                items, sk_n, nx_off, tot_n = _slice_caom_rows_with_skip(
                    caom_rows,
                    safe_offset,
                    safe_count,
                    order=order,
                    skip_targets=skip_targets
                )
                if isinstance(scan_meta, dict):
                    scan_meta["skipped_count"] = sk_n
                    scan_meta["next_offset"] = nx_off
                    scan_meta["latest_release_id"] = safe_sector
                    scan_meta["total_count"] = tot_n
            else:
                if isinstance(scan_meta, dict):
                    scan_meta.update(sh_meta)
            return items

    # Step 3: Legacy sector lookup when no explicit dataset_url is passed
    legacy_rows = _query_hlsp_sector_urls(safe_sector, 0, max(safe_count * 4, safe_offset + safe_count))
    if len(legacy_rows) == 0 and safe_sector != 55:
        print(
            "No QLP/TGLC HLSP files released for Sector "
            + str(safe_sector)
            + "; auto-querying latest released HLSP sector (Sector 55)"
        )
        legacy_rows = _query_hlsp_sector_urls(55, 0, max(safe_count * 4, safe_offset + safe_count))
        for it in legacy_rows:
            it["fallback_from_sector"] = safe_sector

    items, sk_n, nx_off, tot_n = _slice_caom_rows_with_skip(
        legacy_rows,
        safe_offset,
        safe_count,
        order=order,
        skip_targets=skip_targets
    )
    if isinstance(scan_meta, dict):
        scan_meta["skipped_count"] = sk_n
        scan_meta["next_offset"] = nx_off
        scan_meta["latest_release_id"] = safe_sector
        scan_meta["total_count"] = tot_n

    return items


# ---------------------------------------------------------------------
# NAME: HLSP FITS Light Curve Unpacker (QLP / TGLC)
# FORMULA: sigma_est = 1.4826 * median(|diff(f)|) / sqrt(2)
# WHAT IT DOES: Parses QLP or TGLC FITS bytes into arrays and estimates missing errors
# HOW IT HELPS: Enables uniform BLS transit vetting across heterogeneous faint HLSP files
# QUANTITIES:
#   raw_bytes : FITS file raw bytes or io.BytesIO stream
#   t         : Sorted BTJD timestamps array (NumPy 1D array of float64, d)
#   f         : Flux array (NumPy 1D array of float64)
#   err       : Photometric flux uncertainty array (NumPy 1D array of float64)
#   meta      : Dictionary containing ra, dec, teff, rstar, sector, ticid, hlsp_source
# ---------------------------------------------------------------------
def parse_hlsp_lightcurve(raw_bytes):
    # Step 1: Normalize bytes or stream object into seekable BytesIO
    if raw_bytes is None:
        return None, None, None, {}

    if hasattr(raw_bytes, "seek"):
        stream = raw_bytes
        stream.seek(0)
    else:
        raw_buf = bytes(raw_bytes)
        if len(raw_buf) == 0:
            return None, None, None, {}
        stream = io.BytesIO(raw_buf)

    try:
        hdulist = fits.open(stream)
    except Exception as fits_err:
        _log_telemetry("HLSP FITS open failed: " + str(fits_err))
        return None, None, None, {}

    if len(hdulist) < 2 or hdulist[1].data is None:
        hdulist.close()
        return None, None, None, {}

    hdr0 = hdulist[0].header
    hdr1 = hdulist[1].header
    data_table = hdulist[1].data

    # Step 2: Detect HLSP provenance and extract stellar metadata
    origin_txt = (
        str(hdr0.get("ORIGIN", ""))
        + " "
        + str(hdr1.get("ORIGIN", ""))
        + " "
        + str(hdr0.get("CREATOR", ""))
    ).upper()
    col_map = {}
    for orig_name in data_table.columns.names:
        col_map[orig_name.upper()] = orig_name

    if "QLP" in origin_txt:
        hlsp_source = "QLP"
    elif "TGLC" in origin_txt:
        hlsp_source = "TGLC"
    elif "KSPSAP_FLUX" in col_map:
        hlsp_source = "QLP"
    elif ("CAL_PSF_FLUX" in col_map) or ("CAL_APER_FLUX" in col_map) or ("PSF_FLUX" in col_map):
        hlsp_source = "TGLC"
    else:
        hlsp_source = "SPOC"

    ra_obj = read_header_float(hdr0, hdr1, "RA_OBJ", 0.0)
    dec_obj = read_header_float(hdr0, hdr1, "DEC_OBJ", 0.0)
    teff_obj = vetting.sanitize_teff_k(read_header_float(hdr0, hdr1, "TEFF", 0.0))
    rad_obj = read_header_float(hdr0, hdr1, "RAD", 0.0)
    if rad_obj <= 0.0:
        rad_obj = read_header_float(hdr0, hdr1, "RADIUS", 0.0)
    rad_obj = vetting.sanitize_stellar_radius(rad_obj)
    sector_num = int(round(read_header_float(hdr0, hdr1, "SECTOR", 0.0)))
    tic_num = int(round(read_header_float(hdr0, hdr1, "TICID", 0.0)))
    if tic_num <= 0:
        raw_tic_kw = hdr0.get("TICID", hdr1.get("TICID", hdr0.get("TIC_ID", "")))
        tic_num = _extract_tic_number(raw_tic_kw)
    tmag_val = read_header_float(hdr0, hdr1, "TESSMAG", 0.0)

    meta = {
        "ra": ra_obj,
        "dec": dec_obj,
        "teff": teff_obj,
        "rstar": rad_obj,
        "sector": sector_num,
        "ticid": tic_num,
        "tmag": tmag_val,
        "hlsp_source": hlsp_source,
        "mom_centr1": None,
        "mom_centr2": None
    }

    # Step 3: Select time, best clean flux column, error column, and optional flags
    t_col = None
    for t_key in ("TIME", "TIME_BTJD", "BTJD", "TBJD"):
        if t_key in col_map:
            t_col = np.array(data_table[col_map[t_key]], dtype=np.float64)
            break

    flux_order = (
        "KSPSAP_FLUX",
        "CAL_PSF_FLUX",
        "CAL_APER_FLUX",
        "SAP_FLUX",
        "PSF_FLUX",
        "APERTURE_FLUX",
        "APER_FLUX",
        "PDCSAP_FLUX",
        "FLUX",
        "FLUX_NORM"
    )
    f_col = None
    for f_key in flux_order:
        if f_key in col_map:
            cand_arr = np.array(data_table[col_map[f_key]], dtype=np.float64)
            n_ok = int(np.sum(np.isfinite(cand_arr) & (cand_arr > 0.0)))
            if n_ok >= 30:
                f_col = cand_arr
                break
            if f_col is None and n_ok > 0:
                f_col = cand_arr

    err_order = (
        "KSPSAP_FLUX_ERR",
        "SAP_FLUX_ERR",
        "PDCSAP_FLUX_ERR",
        "PSF_FLUX_ERR",
        "APERTURE_FLUX_ERR",
        "FLUX_ERR",
        "FLUX_ERR_NORM"
    )
    e_col = None
    for e_key in err_order:
        if e_key in col_map:
            cand_err = np.array(data_table[col_map[e_key]], dtype=np.float64)
            if int(np.sum(np.isfinite(cand_err) & (cand_err > 0.0))) >= 30:
                e_col = cand_err
                break

    q_col = None
    for q_key in ("QUALITY", "TESS_FLAGS", "QLP_FLAG", "TGLC_FLAGS"):
        if q_key in col_map:
            q_col = np.array(data_table[col_map[q_key]], dtype=np.int64)
            break

    hdulist.close()

    if t_col is None or f_col is None:
        return None, None, None, meta

    # Step 4: Mask invalid points, sort timestamps, and estimate scatter error if absent
    base_mask = np.isfinite(t_col) & np.isfinite(f_col) & (f_col > 0.0)
    if e_col is not None:
        base_mask = base_mask & np.isfinite(e_col) & (e_col > 0.0)

    if q_col is not None:
        q_mask = base_mask & (q_col == 0)
        if int(np.sum(q_mask)) >= 60:
            base_mask = q_mask

    t_out = t_col[base_mask]
    f_out = f_col[base_mask]
    if len(t_out) < 30:
        return None, None, None, meta

    order = np.argsort(t_out)
    t_out = t_out[order]
    f_out = f_out[order]

    if e_col is not None:
        err_out = e_col[base_mask][order]
    else:
        if len(f_out) >= 10:
            diffs = np.diff(f_out)
            med_abs_diff = float(np.median(np.abs(diffs)))
            sigma_est = (1.4826 * med_abs_diff) / float(np.sqrt(2.0))
        else:
            med_val = float(np.median(f_out))
            sigma_est = 1.4826 * float(np.median(np.abs(f_out - med_val)))
        flux_scale = max(abs(float(np.median(f_out))), 1.0)
        sigma_floor = 1e-5 * flux_scale
        if sigma_est < sigma_floor:
            sigma_est = sigma_floor
        err_out = np.full_like(f_out, sigma_est, dtype=np.float64)

    return t_out, f_out, err_out, meta


def _hms_to_deg(hms_str):
    parts = str(hms_str).strip().split(":")
    if len(parts) != 3:
        return 0.0
    try:
        hrs = float(parts[0])
        mins = float(parts[1])
        secs = float(parts[2])
        return (hrs + (mins / 60.0) + (secs / 3600.0)) * 15.0
    except Exception:
        return 0.0


def _dms_to_deg(dms_str):
    raw = str(dms_str).strip()
    if len(raw) == 0:
        return 0.0
    sign = 1.0
    if raw[0] == "-":
        sign = -1.0
        raw = raw[1:]
    elif raw[0] == "+":
        raw = raw[1:]
    parts = raw.split(":")
    if len(parts) != 3:
        return 0.0
    try:
        degs = float(parts[0])
        mins = float(parts[1])
        secs = float(parts[2])
        return sign * (degs + (mins / 60.0) + (secs / 3600.0))
    except Exception:
        return 0.0


def _strip_html_tags(text_chunk):
    out_chars = []
    in_tag = False
    for ch in text_chunk:
        if ch == "<":
            in_tag = True
        elif ch == ">":
            in_tag = False
        elif not in_tag:
            out_chars.append(ch)
    return "".join(out_chars).strip()


def _extract_attr_href(raw_chunk):
    low_c = raw_chunk.lower()
    h_idx = low_c.find("href=")
    if h_idx < 0:
        return ""
    rest = raw_chunk[(h_idx + 5):].lstrip()
    if len(rest) == 0:
        return ""
    q_ch = rest[0]
    if q_ch in ('"', "'"):
        end_q = rest.find(q_ch, 1)
        if end_q > 1:
            return rest[1:end_q].strip()
    parts = rest.split()
    if len(parts) > 0:
        return parts[0].strip()
    return ""


# ---------------------------------------------------------------------
# NAME: OGLE-IV Early Warning System Alert Fetcher
# FORMULA: try ews.html first -> fallback {year}/ews.html -> relative phot.dat
# WHAT IT DOES: Fetches active OGLE bulge microlensing alerts and phot.dat URLs
# HOW IT HELPS: Streams real Galactic Bulge lensing photometry with error tracking
# QUANTITIES:
#   year   : Optional season year integer (default None uses active EWS season)
#   count  : Maximum number of OGLE alert dicts to return (integer)
#   alerts : List of alert metadata dicts containing phot_url and PSPL priors
# ---------------------------------------------------------------------
def fetch_ogle_ews_alerts(year=None, count=3, dataset_url="", offset=0, order=None, skip_targets=None, scan_meta=None):
    global LAST_OGLE_ERROR
    LAST_OGLE_ERROR = ""

    # Step 1: Build candidate EWS URLs using attached dataset_url when provided
    try:
        lim = max(1, int(count))
    except Exception:
        lim = 3

    ist_tz = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    now_year = str(datetime.datetime.now(ist_tz).year)
    if year is not None:
        year_str = str(int(year))
    else:
        year_str = now_year

    clean_ds = str(dataset_url).strip()
    candidate_urls = []
    yr_match = None
    if clean_ds.startswith("https://") or clean_ds.startswith("http://"):
        yr_match = re.search(r"/(\d{4})/ews\.html", clean_ds)
        if yr_match:
            year_str = yr_match.group(1)
        candidate_urls.append(clean_ds)
        if "ogle.astrouw.edu.pl/ogle4/" in clean_ds:
            mirror_ds = clean_ds.replace("://ogle.astrouw.edu.pl/ogle4/", "://www.astrouw.edu.pl/~ogle/ogle4/")
            if mirror_ds not in candidate_urls:
                candidate_urls.append(mirror_ds)
        elif "www.astrouw.edu.pl/~ogle/ogle4/" in clean_ds:
            mirror_ds = clean_ds.replace("://www.astrouw.edu.pl/~ogle/ogle4/", "://ogle.astrouw.edu.pl/ogle4/")
            if mirror_ds not in candidate_urls:
                candidate_urls.append(mirror_ds)

    if yr_match:
        fallback_urls = [
            "https://ogle.astrouw.edu.pl/ogle4/ews/" + year_str + "/ews.html",
            "https://www.astrouw.edu.pl/~ogle/ogle4/ews/" + year_str + "/ews.html",
            "https://ogle.astrouw.edu.pl/ogle4/ews/ews.html",
            "https://www.astrouw.edu.pl/~ogle/ogle4/ews/ews.html"
        ]
    else:
        fallback_urls = [
            "https://ogle.astrouw.edu.pl/ogle4/ews/ews.html",
            "https://www.astrouw.edu.pl/~ogle/ogle4/ews/ews.html",
            "https://ogle.astrouw.edu.pl/ogle4/ews/" + year_str + "/ews.html",
            "https://www.astrouw.edu.pl/~ogle/ogle4/ews/" + year_str + "/ews.html"
        ]

    for fb_url in fallback_urls:
        if fb_url not in candidate_urls:
            candidate_urls.append(fb_url)

    raw_html = ""
    used_ews_url = candidate_urls[0]
    err_msgs = []
    for cand_url in candidate_urls:
        try:
            res_ews = fetch_url_resilient(
                cand_url,
                connect_timeout=10,
                max_time=25,
                text_mode=False
            )
            rc_ews = int(res_ews.get("rc", -1))
            http_code = int(res_ews.get("http_code", 0))
            raw_bytes = res_ews.get("bytes", b"")
            out_str = raw_bytes.decode("latin1", errors="replace")
            if rc_ews == 0 and len(out_str) > 0 and ("-BLG-" in out_str or "-blg-" in out_str):
                raw_html = out_str
                used_ews_url = cand_url
                break
            err_tag = cand_url + " -> rc=" + str(rc_ews)
            if http_code > 0:
                err_tag = err_tag + ", HTTP " + str(http_code)
            ews_stderr = str(res_ews.get("stderr_error", "")).strip()
            if rc_ews != 0 and len(ews_stderr) > 0:
                err_tag = err_tag + " (" + ews_stderr + ")"
            err_msgs.append(err_tag)
        except Exception as exc_ogle:
            err_msgs.append(cand_url + " -> " + str(exc_ogle))

    if len(raw_html) == 0:
        LAST_OGLE_ERROR = "; ".join(err_msgs)
        return []

    # Step 2: Parse HTML TR rows for BLG-\\d+ links and relative phot.dat paths
    alerts = []
    chunks = raw_html.split("<TR")
    if len(chunks) <= 1:
        chunks = raw_html.split("<tr")

    for raw_row in chunks[1:]:
        row_low = raw_row.lower()
        if ("blg-" not in row_low) or (".html" not in row_low):
            continue
        end_pos = row_low.find("</tr")
        if end_pos > 0:
            row_body = raw_row[:end_pos]
        else:
            row_body = raw_row

        raw_href = _extract_attr_href(row_body)
        if len(raw_href) == 0 or ("blg-" not in raw_href.lower()):
            h_pos = row_low.find("blg-")
            slug_raw = row_low[h_pos:(h_pos + 16)]
            slug_dot = slug_raw.find(".html")
            if slug_dot > 4:
                raw_href = slug_raw[:slug_dot] + ".html"
        if len(raw_href) == 0:
            continue

        href_low = raw_href.lower()
        h_blg = href_low.find("blg-")
        h_dot = href_low.find(".html", h_blg)
        if h_blg < 0 or h_dot <= (h_blg + 4):
            continue
        slug = href_low[h_blg:h_dot]

        cells = row_body.split("<TD")
        if len(cells) <= 1:
            cells = row_body.split("<td")
        tokens = []
        for raw_c in cells[1:]:
            gt_idx = raw_c.find(">")
            if gt_idx >= 0:
                cell_txt = _strip_html_tags(raw_c[(gt_idx + 1):])
                if len(cell_txt) > 0:
                    for piece in cell_txt.split():
                        tokens.append(piece)

        ev_label = ""
        ra_hms = ""
        dec_dms = ""
        t0_guess = 0.0
        tE_guess = 0.0
        u0_guess = 0.0
        amax_guess = 0.0
        ut_idx = -1

        for idx, tok in enumerate(tokens):
            up_t = tok.upper()
            if "-BLG-" in up_t and len(ev_label) == 0:
                ev_label = up_t
            elif (":" in tok) and len(ra_hms) == 0 and (tok[0] not in ("+", "-")):
                ra_hms = tok
            elif (":" in tok) and len(ra_hms) > 0 and len(dec_dms) == 0:
                dec_dms = tok
            elif (len(tok) >= 10) and ("-" in tok) and tok[:4].isdigit() and tok[4] == "-":
                ut_idx = idx
                if idx > 0:
                    try:
                        t0_guess = float(tokens[idx - 1])
                    except Exception:
                        t0_guess = 0.0

        if len(ev_label) == 0:
            continue
        ev_year = ev_label.split("-", 1)[0]
        if (not ev_year.isdigit()) and len(year_str) == 4:
            ev_year = year_str
        if not ev_year.isdigit():
            continue

        if ut_idx >= 0 and (ut_idx + 3) < len(tokens):
            try:
                tE_guess = float(tokens[ut_idx + 1])
                u0_guess = float(tokens[ut_idx + 2])
                amax_guess = float(tokens[ut_idx + 3])
            except Exception:
                pass

        ra_deg = _hms_to_deg(ra_hms)
        dec_deg = _dms_to_deg(dec_dms)

        if raw_href.startswith("http"):
            ev_page_url = raw_href
        elif raw_href.startswith("/"):
            ev_page_url = urllib.parse.urljoin(used_ews_url, raw_href)
        else:
            ev_page_url = "https://ogle.astrouw.edu.pl/ogle4/ews/" + ev_year + "/" + raw_href

        phot_rel_url = urllib.parse.urljoin(ev_page_url, slug + "/phot.dat")
        phot_data_url = "https://ogle.astrouw.edu.pl/ogle4/ews/data/" + ev_year + "/" + slug + "/phot.dat"
        alt_phot_url = "https://www.astrouw.edu.pl/~ogle/ogle4/ews/data/" + ev_year + "/" + slug + "/phot.dat"

        alerts.append(
            {
                "event_id": "OGLE-" + ev_label,
                "slug": slug,
                "year": ev_year,
                "ra": round(ra_deg, 6),
                "dec": round(dec_deg, 6),
                "t0_guess": t0_guess,
                "tE_guess": tE_guess,
                "u0_guess": u0_guess,
                "amax_guess": amax_guess,
                "event_page_url": ev_page_url,
                "phot_url": phot_data_url,
                "rel_phot_url": phot_rel_url,
                "alt_phot_url": alt_phot_url,
                "source": "ogle_ews"
            }
        )

    if len(alerts) == 0:
        LAST_OGLE_ERROR = "No BLG event links found in OGLE EWS table"
        if isinstance(scan_meta, dict):
            scan_meta["skipped_count"] = 0
            scan_meta["next_offset"] = max(0, int(offset))
            scan_meta["total_count"] = 0
            scan_meta["latest_release_id"] = ""
        return []

    best_key = (0, 0)
    best_id_str = ""
    indexed_alerts = []
    idx_pos = 0
    while idx_pos < len(alerts):
        al_obj = alerts[idx_pos]
        try:
            al_yr = int(al_obj.get("year", 0))
        except Exception:
            al_yr = 0
        m_num = re.search(r"blg-(\d+)", str(al_obj.get("slug", "")), re.IGNORECASE)
        if m_num:
            al_num = int(m_num.group(1))
        else:
            al_num = 0
        pair_key = (al_yr, al_num)
        if pair_key > best_key:
            best_key = pair_key
            best_id_str = str(al_obj.get("event_id", ""))
        indexed_alerts.append((pair_key, idx_pos, al_obj))
        idx_pos = (idx_pos + 1)

    if order is not None:
        clean_ord = str(order).strip().lower()
        if clean_ord == "reverse":
            indexed_alerts.sort(key=lambda pair: (pair[0], pair[1]), reverse=True)
        elif clean_ord == "forward":
            indexed_alerts.sort(key=lambda pair: (pair[0], pair[1]), reverse=False)

    ordered_alerts = []
    for pair in indexed_alerts:
        ordered_alerts.append(pair[2])

    cur_idx = max(0, int(offset))
    selected = []
    skipped_n = 0
    while cur_idx < len(ordered_alerts) and len(selected) < lim:
        cand = ordered_alerts[cur_idx]
        cur_idx = (cur_idx + 1)
        if _is_target_in_scanned(cand, skip_targets):
            skipped_n = (skipped_n + 1)
            continue
        selected.append(cand)

    if isinstance(scan_meta, dict):
        scan_meta["skipped_count"] = skipped_n
        scan_meta["next_offset"] = cur_idx
        scan_meta["total_count"] = len(ordered_alerts)
        scan_meta["latest_release_id"] = best_id_str

    return selected


# ---------------------------------------------------------------------
# NAME: OGLE ASCII Photometry Unpacker
# FORMULA: flux = 10^(-0.4 * (I_mag - I_ref)); err = flux * 0.921034 * mag_err
# WHAT IT DOES: Converts OGLE EWS I-band magnitude rows into relative linear fluxes
# HOW IT HELPS: Supplies uniform flux units for VBMicrolensing PSPL fitting
# QUANTITIES:
#   raw_text : Raw ASCII contents of an OGLE phot.dat file (string)
#   hjd      : Heliocentric Julian Date array sorted chronologically (float64, d)
#   flux     : Relative linear flux array normalized near median baseline (float64)
#   flux_err : Linear flux uncertainty array (float64)
# ---------------------------------------------------------------------
def parse_ogle_photometry_with_quality(raw_text):
    # Step 1: Reject HTML error bodies and extract phot.dat mag, err, seeing, and sky columns
    if not raw_text:
        return None, None, None, None, None
    low_head = raw_text[:400].lower()
    if "<html" in low_head or "not found" in low_head:
        return None, None, None, None, None

    hjd_list = []
    mag_list = []
    merr_list = []
    see_list = []
    sky_list = []
    has_quality_cols = False

    for raw_line in raw_text.splitlines():
        line_s = raw_line.strip()
        if len(line_s) == 0 or line_s.startswith("#"):
            continue
        cols = line_s.split()
        if len(cols) < 3:
            continue
        try:
            hjd_val = float(cols[0])
            mag_val = float(cols[1])
            merr_val = float(cols[2])
        except Exception:
            continue
        if not (math.isfinite(hjd_val) and math.isfinite(mag_val) and math.isfinite(merr_val)):
            continue
        if merr_val <= 0.0 or merr_val > 0.50 or mag_val < 9.0 or mag_val > 23.5:
            continue

        see_val = float("nan")
        sky_val = float("nan")
        if len(cols) >= 5:
            try:
                cand_see = float(cols[3])
                cand_sky = float(cols[4])
                if math.isfinite(cand_see) and math.isfinite(cand_sky):
                    see_val = cand_see
                    sky_val = cand_sky
                    has_quality_cols = True
            except Exception:
                pass
        elif len(cols) >= 4:
            try:
                cand_see = float(cols[3])
                if math.isfinite(cand_see):
                    see_val = cand_see
                    has_quality_cols = True
            except Exception:
                pass

        hjd_list.append(hjd_val)
        mag_list.append(mag_val)
        merr_list.append(merr_val)
        see_list.append(see_val)
        sky_list.append(sky_val)

    if len(hjd_list) < 20:
        return None, None, None, None, None

    # Step 2: Sort chronologically and convert I-band magnitudes into relative flux
    hjd_arr = np.array(hjd_list, dtype=np.float64)
    mag_arr = np.array(mag_list, dtype=np.float64)
    merr_arr = np.array(merr_list, dtype=np.float64)
    order = np.argsort(hjd_arr)
    hjd_arr = hjd_arr[order]
    mag_arr = mag_arr[order]
    merr_arr = merr_arr[order]

    global _LAST_PARSED_MAG_REF
    mag_ref = float(np.median(mag_arr))
    _LAST_PARSED_MAG_REF = mag_ref
    flux_arr = np.power(10.0, (-0.4 * (mag_arr - mag_ref)))
    flux_err = flux_arr * 0.921034 * merr_arr

    if has_quality_cols:
        see_arr = np.array(see_list, dtype=np.float64)[order]
        sky_arr = np.array(sky_list, dtype=np.float64)[order]
    else:
        see_arr = None
        sky_arr = None

    return hjd_arr, flux_arr, flux_err, see_arr, sky_arr


def parse_ogle_photometry(raw_text):
    hjd_arr, flux_arr, flux_err, _, _ = parse_ogle_photometry_with_quality(raw_text)
    return hjd_arr, flux_arr, flux_err


# ---------------------------------------------------------------------
# NAME: OGLE EWS Photometry Downloader
# FORMULA: curl(phot_url) -> parse_ogle_photometry
# WHAT IT DOES: Downloads OGLE EWS phot.dat into memory with fallback mirror support
# HOW IT HELPS: Streams real bulge microlensing photometry without disk clutter
# QUANTITIES:
#   phot_url     : Primary OGLE phot.dat HTTPS URL (string)
#   alt_phot_url : Optional mirror OGLE phot.dat URL (string)
#   offline      : Skip network calls and return None triple when True (boolean)
#   hjd          : Time stamps array in HJD days or None
#   flux         : Linear flux array or None
#   flux_err     : Linear flux uncertainty array or None
# ---------------------------------------------------------------------
def fetch_ogle_photometry_with_quality(phot_url, alt_phot_url="", offline=False, extra_urls=None):
    global LAST_OGLE_ERROR
    global LAST_OGLE_QUALITY
    global _LAST_PARSED_MAG_REF
    _LAST_PARSED_MAG_REF = None
    LAST_OGLE_QUALITY = {"seeing": None, "sky": None, "mag_ref": None}
    if offline:
        return None, None, None, None, None
    urls_to_try = []
    if phot_url and len(str(phot_url).strip()) > 0:
        urls_to_try.append(str(phot_url).strip())
    if extra_urls:
        for eu in extra_urls:
            s_eu = str(eu).strip()
            if len(s_eu) > 0 and s_eu not in urls_to_try:
                urls_to_try.append(s_eu)
    if alt_phot_url and len(str(alt_phot_url).strip()) > 0:
        s_alt = str(alt_phot_url).strip()
        if s_alt not in urls_to_try:
            urls_to_try.append(s_alt)

    err_list = []
    t_fetch_start = time.time()
    max_total_s = 28.0
    for url_idx, url in enumerate(urls_to_try):
        elapsed_s = time.time() - t_fetch_start
        if url_idx > 0 and elapsed_s >= 25.0:
            break
        rem_budget = max(2.0, max_total_s - elapsed_s)
        req_max = min(15, max(2, int(rem_budget)))
        req_conn = min(10, req_max)
        try:
            res_phot = fetch_url_resilient(
                url,
                connect_timeout=req_conn,
                max_time=req_max,
                text_mode=False,
                budget_sec=rem_budget
            )
            rc_phot = int(res_phot.get("rc", -1))
            http_code = int(res_phot.get("http_code", 0))
            raw_bytes = res_phot.get("bytes", b"")
            out_txt = raw_bytes.decode("latin1", errors="replace")
            if rc_phot == 0 and len(out_txt.strip()) > 0:
                hjd, flx, ferr, see_arr, sky_arr = parse_ogle_photometry_with_quality(out_txt)
                if hjd is not None:
                    LAST_OGLE_ERROR = ""
                    LAST_OGLE_QUALITY = {"seeing": see_arr, "sky": sky_arr, "mag_ref": _LAST_PARSED_MAG_REF}
                    return hjd, flx, ferr, see_arr, sky_arr
            err_msg = "rc=" + str(rc_phot) + ", http=" + str(http_code)
            phot_stderr = str(res_phot.get("stderr_error", "")).strip()
            if rc_phot != 0 and len(phot_stderr) > 0:
                err_msg = err_msg + " (" + phot_stderr + ")"
            err_msg = err_msg + " | " + url
            err_list.append(err_msg)
        except Exception as err_p:
            err_list.append(url + " -> " + str(err_p))

    if len(err_list) > 0:
        LAST_OGLE_ERROR = "; ".join(err_list)
    return None, None, None, None, None


def fetch_ogle_photometry(phot_url, alt_phot_url="", offline=False, extra_urls=None):
    hjd, flx, ferr, _, _ = fetch_ogle_photometry_with_quality(
        phot_url,
        alt_phot_url=alt_phot_url,
        offline=offline,
        extra_urls=extra_urls
    )
    return hjd, flx, ferr


ROMAN_MAST_MAX_RADIUS_ARCMIN = 30.0
ROMAN_SAFE_MAX_BYTES = 100_000_000
ROMAN_SAFE_DEFAULT_EXT = (".parquet", ".ecsv", ".csv", ".txt")
_ROMAN_PRODUCT_NAME_KEYS = (
    "productFilename",
    "filename",
    "file_name",
    "name",
    "dataURI",
    "data_uri",
    "dataURL",
    "url",
    "uri",
    "fileSetName",
)
_ROMAN_PRODUCT_SIZE_KEYS = (
    "size",
    "file_size",
    "filesize",
    "size_bytes",
    "bytes",
    "content_length",
    "productSize",
)
_PARQUET_TIME_CANDIDATES = (
    "bjd",
    "hjd",
    "mjd",
    "jd",
    "btjd",
    "time",
    "time_days",
    "time_rel_d",
    "t",
    "epoch",
    "obs_time",
)
_PARQUET_FLUX_CANDIDATES = (
    "flux",
    "psf_flux",
    "cal_psf_flux",
    "aper_flux",
    "aperture_flux",
    "flux_norm",
    "relative_flux",
    "f",
)
_PARQUET_MAG_CANDIDATES = (
    "mag",
    "magnitude",
    "ab_mag",
    "vega_mag",
    "f146_mag",
    "f146",
    "w149_mag",
    "i_mag",
    "m",
)
_PARQUET_FLUX_ERR_CANDIDATES = (
    "flux_err",
    "flux_error",
    "psf_flux_err",
    "aper_flux_err",
    "aperture_flux_err",
    "flux_err_norm",
    "err",
    "error",
    "ferr",
    "sigma",
)
_PARQUET_MAG_ERR_CANDIDATES = (
    "mag_err",
    "mag_error",
    "merr",
    "err",
    "error",
    "sigma",
)
_PARQUET_ID_CANDIDATES = (
    "target_id",
    "source_id",
    "object_id",
    "object",
    "star_id",
    "event_id",
    "id",
    "ticid",
    "epic_id",
)
_ROMAN_L4_CATALOG_CORE_COLS = (
    "label",
    "ra",
    "dec",
    "ra_psf",
    "dec_psf",
    "ra_psf_err",
    "dec_psf_err",
    "fwhm",
    "psf_flux",
    "psf_flux_err",
    "psf_flags",
    "psf_gof",
    "psf_cfit",
    "kron_abmag",
    "kron_abmag_err",
    "kron_flux",
    "kron_flux_err",
    "aper_bkg_flux",
    "nn_label",
    "nn_distance",
    "is_extended",
    "det_significance",
    "dust_ebv",
    "warning_flags",
    "image_flags",
    "image_flags2",
)


def _clean_mast_scalar(raw_val):
    if raw_val is None or np.ma.is_masked(raw_val):
        return None
    val = raw_val
    if isinstance(val, np.generic):
        val = val.item()
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            return None
        return val
    if isinstance(val, str):
        return val
    return str(val)


def _strip_url_query_path(raw_name):
    txt = str(raw_name or "").strip().lower()
    if len(txt) == 0:
        return ""
    # Strip URL query strings and fragments before checking file extensions.
    txt = txt.split("?", 1)[0].split("#", 1)[0]
    return txt


def _is_blocked_asdf_name(raw_name):
    clean = _strip_url_query_path(raw_name)
    if len(clean) == 0:
        return False
    base = clean.rsplit("/", 1)[-1]
    if base.endswith(".asdf"):
        return True
    if ".asdf." in base:
        return True
    return False


def _extract_product_field(row_obj, keys):
    is_dict = isinstance(row_obj, dict)
    for key in keys:
        val = None
        if is_dict:
            if key in row_obj:
                val = row_obj.get(key)
        else:
            colnames = getattr(row_obj, "colnames", None)
            if colnames is not None and key in colnames:
                val = row_obj[key]
        cleaned = _clean_mast_scalar(val)
        if cleaned is not None and str(cleaned).strip() != "":
            return cleaned
    return None


def _parse_product_size_bytes(raw_val):
    if raw_val is None:
        return None
    if isinstance(raw_val, bool):
        return None
    try:
        size_f = float(raw_val)
    except Exception:
        return None
    if not math.isfinite(size_f):
        return None
    return size_f


def _resolve_parquet_col(explicit_name, candidates, schema_names, col_lookup, label):
    if explicit_name is not None:
        raw_name = str(explicit_name).strip()
        if raw_name in schema_names:
            return raw_name
        low_match = col_lookup.get(raw_name.lower())
        if low_match is not None:
            return low_match
        raise ValueError(
            "Column '" + raw_name + "' for " + str(label) + " not found in Parquet schema: " + str(schema_names)
        )
    for cand in candidates:
        matched = col_lookup.get(cand.lower())
        if matched is not None:
            return matched
    return None


def _estimate_scatter_error(values):
    n_pts = len(values)
    if n_pts == 0:
        return np.array([], dtype=np.float64)
    if n_pts >= 10:
        diffs = np.diff(values)
        med_abs_diff = float(np.median(np.abs(diffs)))
        sigma_est = (1.4826 * med_abs_diff) / float(np.sqrt(2.0))
    else:
        med_val = float(np.median(values))
        sigma_est = 1.4826 * float(np.median(np.abs(values - med_val)))
    scale = max(abs(float(np.median(values))), 1.0)
    sigma_floor = 1e-5 * scale
    if (not math.isfinite(sigma_est)) or sigma_est < sigma_floor:
        sigma_est = sigma_floor
    return np.full_like(values, sigma_est, dtype=np.float64)


def _extract_roman_batch_arrays(
    arrow_obj,
    resolved_time,
    resolved_val,
    resolved_err,
    resolved_id,
    target_id,
    use_mag,
    pa,
    pc
):
    if arrow_obj.num_rows == 0:
        return None, None, None

    work_obj = arrow_obj
    if resolved_id is not None and target_id is not None:
        id_col_data = work_obj.column(resolved_id)
        if pa.types.is_string(id_col_data.type) or pa.types.is_large_string(id_col_data.type):
            id_str = id_col_data
        else:
            id_str = pc.cast(id_col_data, pa.string())
        mask = pc.equal(id_str, str(target_id))
        mask = pc.fill_null(mask, False)
        work_obj = work_obj.filter(mask)
        if work_obj.num_rows == 0:
            return None, None, None

    t_arr = np.asarray(work_obj.column(resolved_time).to_numpy(zero_copy_only=False), dtype=np.float64)
    v_arr = np.asarray(work_obj.column(resolved_val).to_numpy(zero_copy_only=False), dtype=np.float64)
    if resolved_err is not None:
        e_arr = np.asarray(work_obj.column(resolved_err).to_numpy(zero_copy_only=False), dtype=np.float64)
    else:
        e_arr = None

    valid_mask = np.isfinite(t_arr) & np.isfinite(v_arr)
    if not use_mag:
        valid_mask = valid_mask & (v_arr > 0.0)
    if e_arr is not None:
        valid_mask = valid_mask & np.isfinite(e_arr) & (e_arr > 0.0)

    if not bool(np.any(valid_mask)):
        return None, None, None

    t_keep = np.array(t_arr[valid_mask], dtype=np.float64, copy=True)
    v_keep = np.array(v_arr[valid_mask], dtype=np.float64, copy=True)
    if e_arr is not None:
        e_keep = np.array(e_arr[valid_mask], dtype=np.float64, copy=True)
    else:
        e_keep = None
    return t_keep, v_keep, e_keep


# ---------------------------------------------------------------------
# NAME: Roman MAST Mission Metadata Query
# FORMULA: radius_arcmin = min(float(radius_arcmin), 30.0)
# WHAT IT DOES: Queries Roman MAST metadata via astroquery MastMissions safely
# HOW IT HELPS: Discovers Roman WFI datasets without downloading large ASDF files
# QUANTITIES:
#   ra_deg        : Right ascension search center in degrees (float, deg)
#   dec_deg       : Declination search center in degrees (float, deg)
#   radius_arcmin : Search radius in arcminutes, clamped to <= 30.0 (float, arcmin)
#   mission       : MastMissions mission identifier (default "roman_wfi") (string)
#   filters       : Optional optical_element filter string or iterable
#   max_rows      : Maximum number of dataset metadata records to return (integer)
#   criteria      : Extra MastMissions column criteria forwarded to query_criteria
#   records       : List of clean JSON-friendly metadata dictionaries (list)
# ---------------------------------------------------------------------
def query_roman_mast(
    ra_deg,
    dec_deg,
    radius_arcmin=12.0,
    mission="roman_wfi",
    filters=None,
    max_rows=200,
    **criteria
):
    # Step 1: Validate coordinates, search radius cap, and row limit
    ra_val = float(ra_deg)
    dec_val = float(dec_deg)
    if (not math.isfinite(ra_val)) or (not math.isfinite(dec_val)):
        raise ValueError("ra_deg and dec_deg must be finite numbers.")
    if ra_val < -360.0 or ra_val > 360.0 or dec_val < -90.0 or dec_val > 90.0:
        raise ValueError("Coordinates out of range: ra_deg in [-360, 360], dec_deg in [-90, 90].")
    ra_norm = ra_val % 360.0

    raw_radius = float(radius_arcmin)
    if (not math.isfinite(raw_radius)) or raw_radius <= 0.0:
        raise ValueError("radius_arcmin must be finite and positive.")
    safe_radius = min(raw_radius, ROMAN_MAST_MAX_RADIUS_ARCMIN)
    if raw_radius > ROMAN_MAST_MAX_RADIUS_ARCMIN:
        _log_telemetry(
            "Roman MAST radius clamped from "
            + str(raw_radius)
            + " to "
            + str(ROMAN_MAST_MAX_RADIUS_ARCMIN)
            + " arcmin."
        )

    safe_limit = max(1, int(max_rows))
    clean_mission = str(mission or "roman_wfi").strip() or "roman_wfi"

    # Step 2: Import astroquery lazily and build MastMissions query criteria
    from astropy import units as u
    from astroquery.mast import MastMissions

    query_kwargs = dict(criteria)
    query_kwargs["coordinates"] = format(ra_norm, ".6f") + " " + format(dec_val, "+.6f")
    query_kwargs["radius"] = safe_radius * u.arcmin
    query_kwargs["limit"] = safe_limit

    if filters is not None and "optical_element" not in query_kwargs:
        if isinstance(filters, str):
            norm_filters = filters.strip()
        else:
            norm_filters = []
            for f_item in filters:
                clean_f = str(f_item).strip()
                if len(clean_f) > 0:
                    norm_filters.append(clean_f)
        if norm_filters:
            query_kwargs["optical_element"] = norm_filters

    # Step 3: Execute metadata query and unpack Astropy Table into clean dicts
    client = MastMissions(mission=clean_mission)
    result_table = client.query_criteria(**query_kwargs)
    if result_table is None or len(result_table) == 0:
        return []

    records = []
    if hasattr(result_table, "colnames"):
        col_names = list(result_table.colnames)
        for row in result_table[:safe_limit]:
            rec = {}
            for col_name in col_names:
                rec[str(col_name)] = _clean_mast_scalar(row[col_name])
            records.append(rec)
    else:
        for row in list(result_table)[:safe_limit]:
            if isinstance(row, dict):
                clean_rec = {}
                for k, v in row.items():
                    clean_rec[str(k)] = _clean_mast_scalar(v)
                records.append(clean_rec)
            else:
                records.append({"value": _clean_mast_scalar(row)})

    return records


# ---------------------------------------------------------------------
# NAME: Safe Roman Product Filter
# FORMULA: keep = (not .asdf) and (ext in allowed_ext) and (0 < size <= max_bytes)
# WHAT IT DOES: Blocks ASDF pixel products and oversized files before download
# HOW IT HELPS: Protects mobile PRoot RAM and disk from multi-GB Roman products
# QUANTITIES:
#   products    : Astropy Table or iterable of product metadata dicts
#   max_bytes   : Maximum permitted product size in bytes (default 100 MB)
#   allowed_ext : Tuple of permitted lowercase file extensions (excludes .asdf)
#   filtered    : Filtered Table (if input was Table) or list of safe product dicts
# ---------------------------------------------------------------------
def filter_safe_roman_products(
    products,
    max_bytes=ROMAN_SAFE_MAX_BYTES,
    allowed_ext=ROMAN_SAFE_DEFAULT_EXT
):
    # Step 1: Validate size threshold and build normalized non-ASDF extension allowlist
    if products is None:
        return []
    safe_max = int(max_bytes)
    if safe_max <= 0:
        raise ValueError("max_bytes must be a positive integer.")

    norm_ext = []
    for raw_ext in allowed_ext:
        ext_s = str(raw_ext or "").strip().lower()
        if len(ext_s) == 0:
            continue
        if not ext_s.startswith("."):
            ext_s = "." + ext_s
        # Never permit ASDF pixel files even if passed explicitly.
        if ext_s == ".asdf" or ext_s.startswith(".asdf."):
            continue
        if ext_s not in norm_ext:
            norm_ext.append(ext_s)
    allowed_tuple = tuple(norm_ext)

    is_table = isinstance(products, Table)
    keep_indices = []
    kept_rows = []

    # Step 2: Inspect every product name, URI, and byte size (fail closed on missing size)
    for idx, row_obj in enumerate(products):
        # Reject if any filename or URI field references an ASDF product.
        has_asdf = False
        for name_key in _ROMAN_PRODUCT_NAME_KEYS:
            cand_val = _extract_product_field(row_obj, (name_key,))
            if cand_val is not None and _is_blocked_asdf_name(cand_val):
                has_asdf = True
                break
        if has_asdf:
            continue

        primary_name = _extract_product_field(row_obj, _ROMAN_PRODUCT_NAME_KEYS)
        if primary_name is None:
            continue
        clean_path = _strip_url_query_path(primary_name)
        ext_ok = False
        for ext in allowed_tuple:
            if clean_path.endswith(ext):
                ext_ok = True
                break
        if len(allowed_tuple) == 0 or (not ext_ok):
            continue

        raw_size = _extract_product_field(row_obj, _ROMAN_PRODUCT_SIZE_KEYS)
        size_val = _parse_product_size_bytes(raw_size)
        if size_val is None or size_val <= 0.0 or size_val > float(safe_max):
            continue

        keep_indices.append(idx)
        if not is_table:
            kept_rows.append(row_obj)

    if is_table:
        return products[keep_indices]
    return kept_rows


# ---------------------------------------------------------------------
# NAME: Roman MAST Product List Helper
# FORMULA: products = filter_safe_roman_products(get_product_list(file_sets))
# WHAT IT DOES: Lists product metadata for Roman datasets and filters unsafe files
# HOW IT HELPS: Exposes safe Parquet/CSV/ECSV/TXT products while blocking ASDF dumps
# QUANTITIES:
#   datasets    : List of fileSetName strings, dataset dicts, or Astropy Table
#   mission     : MastMissions mission identifier (default "roman_wfi") (string)
#   safe_only   : Filter out .asdf, disallowed, and oversized files when True (bool)
#   max_bytes   : Maximum permitted file size in bytes when safe_only=True (int)
#   allowed_ext : Tuple of permitted lowercase extensions when safe_only=True
#   records     : List of clean product metadata dictionaries (list)
# ---------------------------------------------------------------------
def list_roman_products(
    datasets,
    mission="roman_wfi",
    safe_only=True,
    max_bytes=ROMAN_SAFE_MAX_BYTES,
    allowed_ext=ROMAN_SAFE_DEFAULT_EXT
):
    # Step 1: Extract deduplicated non-empty fileSetName values
    if datasets is None:
        return []

    raw_items = []
    if isinstance(datasets, str):
        raw_items.append(datasets)
    elif isinstance(datasets, Table):
        if "fileSetName" in datasets.colnames:
            for row in datasets:
                raw_items.append(row["fileSetName"])
    else:
        for item in datasets:
            if isinstance(item, dict):
                raw_items.append(item.get("fileSetName"))
            else:
                colnames = getattr(item, "colnames", None)
                if colnames is not None and "fileSetName" in colnames:
                    raw_items.append(item["fileSetName"])
                else:
                    raw_items.append(item)

    file_sets = []
    seen_sets = set()
    for raw_fs in raw_items:
        clean_val = _clean_mast_scalar(raw_fs)
        if clean_val is None:
            continue
        fs_str = str(clean_val).strip()
        if len(fs_str) == 0:
            continue
        if fs_str not in seen_sets:
            seen_sets.add(fs_str)
            file_sets.append(fs_str)

    if len(file_sets) == 0:
        return []

    clean_mission = str(mission or "roman_wfi").strip()
    if len(clean_mission) == 0:
        clean_mission = "roman_wfi"

    # Step 2: Query MastMissions product list lazily and unpack clean dicts
    from astroquery.mast import MastMissions

    client = MastMissions(mission=clean_mission)
    product_table = client.get_product_list(file_sets)
    if product_table is None or len(product_table) == 0:
        return []

    records = []
    if hasattr(product_table, "colnames"):
        col_names = list(product_table.colnames)
        for row in product_table:
            rec = {}
            for col_name in col_names:
                rec[str(col_name)] = _clean_mast_scalar(row[col_name])
            records.append(rec)
    else:
        for row in list(product_table):
            if isinstance(row, dict):
                clean_rec = {}
                for k, v in row.items():
                    clean_rec[str(k)] = _clean_mast_scalar(v)
                records.append(clean_rec)
            else:
                records.append({"value": _clean_mast_scalar(row)})

    # Step 3: Optionally filter out .asdf and oversized products before returning
    if safe_only:
        return filter_safe_roman_products(
            records,
            max_bytes=max_bytes,
            allowed_ext=allowed_ext
        )
    return records


def _roman_product_basename(row_obj):
    raw_name = _extract_product_field(row_obj, _ROMAN_PRODUCT_NAME_KEYS)
    if raw_name is None:
        return ""
    clean_raw = str(raw_name).strip().split("?", 1)[0].split("#", 1)[0]
    if len(clean_raw) == 0:
        return ""
    normalized = clean_raw.replace("\\", "/")
    base_name = normalized.rsplit("/", 1)[-1].strip()
    return base_name


def _product_row_to_clean_dict(row_obj):
    if isinstance(row_obj, dict):
        return dict(row_obj)
    clean_rec = {}
    colnames = getattr(row_obj, "colnames", None)
    if colnames is not None:
        for col_name in colnames:
            clean_rec[str(col_name)] = _clean_mast_scalar(row_obj[col_name])
    return clean_rec


# ---------------------------------------------------------------------
# NAME: Bounded Safe Roman Parquet Downloader
# FORMULA: keep = (.parquet and not .asdf and 0 < size <= max_bytes_per_file)
#          and count <= max_files and cumulative_bytes <= max_total_bytes
# WHAT IT DOES: Re-filters Roman products, reuses local cache, downloads bounded set
# HOW IT HELPS: Enables safe multi-visit Roman photometry under PRoot RAM/disk caps
# QUANTITIES:
#   products           : Astropy Table or iterable of product metadata dicts
#   download_dir       : Local directory for cached and downloaded .parquet files
#   mission            : MastMissions mission identifier (default "roman_wfi")
#   max_files          : Maximum total cached + downloaded files returned (default 15)
#   max_bytes_per_file : Maximum permitted size per file in bytes (default 100 MB)
#   max_total_bytes    : Maximum cumulative byte budget across files (default 150 MB)
#   resolved           : List of product dicts with local_path set for ready files
# ---------------------------------------------------------------------
def download_safe_roman_products(
    products,
    download_dir,
    mission="roman_wfi",
    max_files=15,
    max_bytes_per_file=100_000_000,
    max_total_bytes=150_000_000
):
    # Step 1: Validate bounds and prepare local download directory
    if products is None:
        return []
    safe_max_files = int(max_files)
    if safe_max_files <= 0:
        raise ValueError("max_files must be a positive integer.")
    safe_max_per_file = int(max_bytes_per_file)
    if safe_max_per_file <= 0:
        raise ValueError("max_bytes_per_file must be a positive integer.")
    safe_max_total = int(max_total_bytes)
    if safe_max_total <= 0:
        raise ValueError("max_total_bytes must be a positive integer.")

    target_dir = os.path.abspath(str(os.fspath(download_dir)))
    os.makedirs(target_dir, exist_ok=True)
    clean_mission = str(mission or "roman_wfi").strip()
    if len(clean_mission) == 0:
        clean_mission = "roman_wfi"

    # Step 2: Re-filter products strictly to non-ASDF .parquet files within size cap
    safe_filtered = filter_safe_roman_products(
        products,
        max_bytes=safe_max_per_file,
        allowed_ext=(".parquet",)
    )
    if len(safe_filtered) == 0:
        return []

    # Step 3: Index existing non-empty local .parquet files inside download_dir
    existing_by_name = {}
    for walk_root, _, walk_files in os.walk(target_dir):
        for w_file in walk_files:
            if w_file.lower().endswith(".parquet"):
                full_w = os.path.join(walk_root, w_file)
                try:
                    if os.path.isfile(full_w) and os.path.getsize(full_w) > 0:
                        if w_file not in existing_by_name or walk_root == target_dir:
                            existing_by_name[w_file] = os.path.abspath(full_w)
                except OSError:
                    pass

    # Step 4: Enforce max_files and cumulative max_total_bytes, splitting cache vs download
    ordered_selected = []
    cached_count = 0
    to_download_dicts = []
    pending_by_name = {}
    seen_names = set()
    cumulative_bytes = 0

    for row_obj in safe_filtered:
        if len(ordered_selected) >= safe_max_files:
            break
        prod_dict = _product_row_to_clean_dict(row_obj)
        base_name = _roman_product_basename(prod_dict)
        if len(base_name) == 0:
            continue
        if _is_blocked_asdf_name(base_name):
            continue
        if not base_name.lower().endswith(".parquet"):
            continue
        if base_name in seen_names:
            continue

        raw_size = _extract_product_field(prod_dict, _ROMAN_PRODUCT_SIZE_KEYS)
        size_val = _parse_product_size_bytes(raw_size)
        if size_val is None or size_val <= 0.0 or size_val > float(safe_max_per_file):
            continue
        size_int = int(size_val)
        if (cumulative_bytes + size_int) > safe_max_total:
            break

        seen_names.add(base_name)
        cumulative_bytes = cumulative_bytes + size_int

        cached_path = existing_by_name.get(base_name)
        if cached_path is not None:
            prod_dict["local_path"] = cached_path
            ordered_selected.append((base_name, prod_dict, True))
            cached_count = cached_count + 1
        else:
            dl_dict = dict(prod_dict)
            raw_fn = _extract_product_field(dl_dict, ("filename",))
            if raw_fn is None or str(raw_fn).strip() == "":
                prod_fn = _extract_product_field(dl_dict, ("productFilename",))
                if prod_fn is not None and str(prod_fn).strip() != "":
                    dl_dict["filename"] = str(prod_fn).strip()
                else:
                    dl_dict["filename"] = base_name
            raw_uri = _extract_product_field(dl_dict, ("uri",))
            if raw_uri is None or str(raw_uri).strip() == "":
                data_uri = _extract_product_field(dl_dict, ("dataURI", "data_uri"))
                if data_uri is not None and str(data_uri).strip() != "":
                    dl_dict["uri"] = str(data_uri).strip()
            to_download_dicts.append(dl_dict)
            pending_by_name[base_name] = prod_dict
            ordered_selected.append((base_name, prod_dict, False))

    # Step 5: Download only uncached files via MastMissions and attach verified local paths
    downloaded_count = 0
    if len(to_download_dicts) > 0:
        from astroquery.mast import MastMissions

        client = MastMissions(mission=clean_mission)
        manifest = client.download_products(
            to_download_dicts,
            download_dir=target_dir,
            flat=True,
            cache=True,
            verbose=False
        )
        config.check_ram_limit()

        if manifest is not None:
            for m_row in manifest:
                raw_local = _extract_product_field(m_row, ("Local Path", "local_path", "path"))
                if raw_local is None:
                    continue
                loc_str = str(raw_local).strip()
                if len(loc_str) == 0:
                    continue
                raw_status = _extract_product_field(m_row, ("Status", "status"))
                if raw_status is not None and str(raw_status).strip().upper() == "ERROR":
                    continue
                if _is_blocked_asdf_name(loc_str):
                    continue
                if not loc_str.lower().endswith(".parquet"):
                    continue
                abs_loc = os.path.abspath(loc_str)
                try:
                    if (not os.path.isfile(abs_loc)) or os.path.getsize(abs_loc) <= 0:
                        continue
                except OSError:
                    continue
                loc_base = os.path.basename(abs_loc)
                matched_prod = pending_by_name.get(loc_base)
                if matched_prod is not None:
                    matched_prod["local_path"] = abs_loc
                    downloaded_count = downloaded_count + 1

    # Step 6: Return product dicts that have a verified local_path populated
    resolved = []
    for _, prod_item, _ in ordered_selected:
        loc_val = prod_item.get("local_path")
        if loc_val is not None and str(loc_val).strip() != "":
            resolved.append(prod_item)

    _log_telemetry(
        "Roman safe Parquet download complete: cached="
        + str(cached_count)
        + " | downloaded="
        + str(downloaded_count)
        + " | ready="
        + str(len(resolved))
        + " | budget_bytes="
        + str(cumulative_bytes)
    )
    return resolved


# ---------------------------------------------------------------------
# NAME: Roman Parquet Projected / Streaming Light-Curve Reader
# FORMULA: F = 10^(-0.4*(mag - mag_ref)) when loading magnitude columns
# WHAT IT DOES: Reads only required Parquet columns, streaming large files in batches
# HOW IT HELPS: Loads Roman catalogs and light curves under the 3.50 GiB RAM cap
# QUANTITIES:
#   path                : Local path to a .parquet light-curve file (string/Path)
#   time_col            : Optional explicit timestamp column name (string or None)
#   flux_col            : Optional explicit linear flux column name (string or None)
#   err_col             : Optional explicit flux/mag error column name (string or None)
#   mag_col             : Optional explicit magnitude column name (string or None)
#   max_full_load_bytes : Size threshold above which iter_batches streaming runs (int)
#   batch_size          : Row count per Arrow batch when streaming (int)
#   id_col              : Optional target identifier column name (string or None)
#   target_id           : Optional target ID value to filter rows on (scalar or None)
#   t, flux, err, meta  : Standard XWorlds float64 arrays and provenance dictionary
# ---------------------------------------------------------------------
def load_roman_parquet_lightcurve(
    path,
    time_col=None,
    flux_col=None,
    err_col=None,
    mag_col=None,
    max_full_load_bytes=ROMAN_SAFE_MAX_BYTES,
    batch_size=50_000,
    id_col=None,
    target_id=None
):
    # Step 1: Validate local file path and streaming thresholds
    file_path = os.fspath(path)
    if not os.path.isfile(file_path):
        raise FileNotFoundError("Parquet file not found: " + str(file_path))
    file_size = int(os.path.getsize(file_path))
    safe_threshold = int(max_full_load_bytes)
    if safe_threshold < 0:
        raise ValueError("max_full_load_bytes must be non-negative.")
    safe_batch_size = int(batch_size)
    if safe_batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    # Step 2: Inspect schema metadata only and resolve projected columns
    pf = pq.ParquetFile(file_path)
    schema_names = list(pf.schema_arrow.names)
    col_lookup = {}
    for name in schema_names:
        col_lookup[name.lower()] = name

    resolved_time = _resolve_parquet_col(time_col, _PARQUET_TIME_CANDIDATES, schema_names, col_lookup, "time")
    if resolved_time is None:
        raise ValueError("No time column found in Parquet schema: " + str(schema_names))

    resolved_flux = None
    resolved_mag = None
    if flux_col is not None:
        resolved_flux = _resolve_parquet_col(flux_col, _PARQUET_FLUX_CANDIDATES, schema_names, col_lookup, "flux")
    elif mag_col is not None:
        resolved_mag = _resolve_parquet_col(mag_col, _PARQUET_MAG_CANDIDATES, schema_names, col_lookup, "mag")
    else:
        resolved_flux = _resolve_parquet_col(None, _PARQUET_FLUX_CANDIDATES, schema_names, col_lookup, "flux")
        if resolved_flux is None:
            resolved_mag = _resolve_parquet_col(None, _PARQUET_MAG_CANDIDATES, schema_names, col_lookup, "mag")

    if resolved_flux is None and resolved_mag is None:
        raise ValueError("No flux or magnitude column found in Parquet schema: " + str(schema_names))

    use_mag = resolved_flux is None
    if use_mag:
        resolved_val = resolved_mag
        err_candidates = _PARQUET_MAG_ERR_CANDIDATES
    else:
        resolved_val = resolved_flux
        err_candidates = _PARQUET_FLUX_ERR_CANDIDATES
    resolved_err = _resolve_parquet_col(err_col, err_candidates, schema_names, col_lookup, "error")

    resolved_id = None
    if target_id is not None:
        resolved_id = _resolve_parquet_col(id_col, _PARQUET_ID_CANDIDATES, schema_names, col_lookup, "target_id")
        if resolved_id is None:
            raise ValueError("target_id was specified, but no ID column was found in schema: " + str(schema_names))

    projected_cols = []
    for cname in (resolved_time, resolved_val, resolved_err, resolved_id):
        if cname is not None and cname not in projected_cols:
            projected_cols.append(cname)

    # Step 3: Read projected columns directly or stream via iter_batches above threshold
    should_stream = file_size > safe_threshold
    t_chunks = []
    v_chunks = []
    e_chunks = []
    batches_read = 0

    if not should_stream:
        table = pq.read_table(file_path, columns=projected_cols)
        t_c, v_c, e_c = _extract_roman_batch_arrays(
            table,
            resolved_time,
            resolved_val,
            resolved_err,
            resolved_id,
            target_id,
            use_mag,
            pa,
            pc
        )
        del table
        if t_c is not None:
            t_chunks.append(t_c)
            v_chunks.append(v_c)
            if e_c is not None:
                e_chunks.append(e_c)
    else:
        for batch in pf.iter_batches(batch_size=safe_batch_size, columns=projected_cols):
            batches_read = (batches_read + 1)
            t_c, v_c, e_c = _extract_roman_batch_arrays(
                batch,
                resolved_time,
                resolved_val,
                resolved_err,
                resolved_id,
                target_id,
                use_mag,
                pa,
                pc
            )
            # Release Arrow batch immediately so memory stays bounded.
            del batch
            if t_c is not None:
                t_chunks.append(t_c)
                v_chunks.append(v_c)
                if e_c is not None:
                    e_chunks.append(e_c)
        config.check_ram_limit()

    # Step 4: Combine filtered chunks, convert magnitudes globally if needed, and sort by time
    if target_id is None:
        target_id_meta = None
    else:
        target_id_meta = str(target_id)
    meta = {
        "source": "roman_parquet",
        "path": str(file_path),
        "file_size_bytes": file_size,
        "streamed": bool(should_stream),
        "batches_read": int(batches_read),
        "projected_columns": list(projected_cols),
        "time_col": resolved_time,
        "flux_col": resolved_flux,
        "err_col": resolved_err,
        "mag_col": resolved_mag,
        "id_col": resolved_id,
        "target_id": target_id_meta,
        "mag_ref": None,
        "n_points": 0,
    }

    if len(t_chunks) == 0:
        empty = np.array([], dtype=np.float64)
        return empty, empty.copy(), empty.copy(), meta

    t_all = np.concatenate(t_chunks)
    v_all = np.concatenate(v_chunks)
    if len(e_chunks) > 0:
        e_all = np.concatenate(e_chunks)
    else:
        e_all = None
    del t_chunks, v_chunks, e_chunks

    order = np.argsort(t_all)
    t_out = t_all[order]
    v_out = v_all[order]
    if e_all is not None:
        e_sorted = e_all[order]
    else:
        e_sorted = None

    if use_mag:
        mag_ref = float(np.median(v_out))
        meta["mag_ref"] = mag_ref
        f_out = np.power(10.0, (-0.4 * (v_out - mag_ref)))
        if e_sorted is not None:
            err_out = f_out * 0.921034 * e_sorted
        else:
            err_out = _estimate_scatter_error(f_out)
        post_mask = np.isfinite(f_out) & (f_out > 0.0) & np.isfinite(err_out) & (err_out > 0.0)
        t_out = t_out[post_mask]
        f_out = f_out[post_mask]
        err_out = err_out[post_mask]
    else:
        f_out = v_out
        if e_sorted is not None:
            err_out = e_sorted
        else:
            err_out = _estimate_scatter_error(f_out)

    meta["n_points"] = int(len(t_out))
    return t_out, f_out, err_out, meta


def _arrow_col_to_float_array(arrow_obj, col_name):
    raw_arr = arrow_obj.column(col_name).to_numpy(zero_copy_only=False)
    out = np.full(len(raw_arr), np.nan, dtype=np.float64)
    idx = 0
    while idx < len(raw_arr):
        val = raw_arr[idx]
        if val is not None and (not np.ma.is_masked(val)):
            try:
                parsed = float(val)
                if math.isfinite(parsed):
                    out[idx] = parsed
            except Exception:
                pass
        idx = idx + 1
    return out


def _compute_sep_arcsec(ra_arr, dec_arr, ra0_deg, dec0_deg):
    ra0_rad = math.radians(ra0_deg)
    dec0_rad = math.radians(dec0_deg)
    ra_rad = np.radians(ra_arr)
    dec_rad = np.radians(dec_arr)
    dra = ra_rad - ra0_rad
    ddec = dec_rad - dec0_rad
    sin_ddec = np.sin(0.5 * ddec)
    sin_dra = np.sin(0.5 * dra)
    haversine_a = (sin_ddec * sin_ddec) + (math.cos(dec0_rad) * np.cos(dec_rad) * sin_dra * sin_dra)
    haversine_a = np.clip(haversine_a, 0.0, 1.0)
    sep_rad = 2.0 * np.arcsin(np.sqrt(haversine_a))
    return np.degrees(sep_rad) * 3600.0


def _filter_roman_catalog_chunk(
    arrow_obj,
    projected_cols,
    col_lookup,
    cone_cfg,
    point_sources_only,
    pa,
    pc
):
    n_rows = int(arrow_obj.num_rows)
    if n_rows == 0:
        return [], 0

    keep = np.ones(n_rows, dtype=bool)
    if point_sources_only:
        ext_col_name = col_lookup.get("is_extended")
        if ext_col_name is not None:
            ext_col = arrow_obj.column(ext_col_name)
            if pa.types.is_boolean(ext_col.type):
                ext_filled = pc.fill_null(ext_col, True)
                ext_mask = np.asarray(ext_filled.to_numpy(zero_copy_only=False), dtype=bool)
                keep = keep & (~ext_mask)
            else:
                ext_eq_zero = pc.fill_null(pc.equal(ext_col, 0), False)
                keep = keep & np.asarray(ext_eq_zero.to_numpy(zero_copy_only=False), dtype=bool)
        psf_flag_col = col_lookup.get("psf_flags")
        if psf_flag_col is not None:
            flag_col = arrow_obj.column(psf_flag_col)
            flag_eq_zero = pc.fill_null(pc.equal(flag_col, 0), False)
            keep = keep & np.asarray(flag_eq_zero.to_numpy(zero_copy_only=False), dtype=bool)

    if not bool(np.any(keep)):
        return [], 0

    sep_arr = None
    if cone_cfg is not None:
        ra_psf_name = col_lookup.get("ra_psf")
        dec_psf_name = col_lookup.get("dec_psf")
        ra_fb_name = col_lookup.get("ra")
        dec_fb_name = col_lookup.get("dec")

        ra_use = None
        if ra_psf_name is not None:
            ra_use = _arrow_col_to_float_array(arrow_obj, ra_psf_name)
            if ra_fb_name is not None:
                ra_fb = _arrow_col_to_float_array(arrow_obj, ra_fb_name)
                bad_ra = ~np.isfinite(ra_use)
                ra_use[bad_ra] = ra_fb[bad_ra]
        elif ra_fb_name is not None:
            ra_use = _arrow_col_to_float_array(arrow_obj, ra_fb_name)

        dec_use = None
        if dec_psf_name is not None:
            dec_use = _arrow_col_to_float_array(arrow_obj, dec_psf_name)
            if dec_fb_name is not None:
                dec_fb = _arrow_col_to_float_array(arrow_obj, dec_fb_name)
                bad_dec = ~np.isfinite(dec_use)
                dec_use[bad_dec] = dec_fb[bad_dec]
        elif dec_fb_name is not None:
            dec_use = _arrow_col_to_float_array(arrow_obj, dec_fb_name)

        if ra_use is None or dec_use is None:
            raise ValueError("Cone filter requested, but neither (ra_psf, dec_psf) nor (ra, dec) exist in schema.")

        sep_arr = _compute_sep_arcsec(ra_use, dec_use, cone_cfg["ra_deg"], cone_cfg["dec_deg"])
        in_cone = np.isfinite(sep_arr) & (sep_arr <= cone_cfg["radius_arcsec"])
        keep = keep & in_cone

    match_indices = np.nonzero(keep)[0]
    matched_count = int(len(match_indices))
    if matched_count == 0:
        return [], 0

    col_py_lists = {}
    for cname in projected_cols:
        col_py_lists[cname] = arrow_obj.column(cname).to_pylist()

    out_rows = []
    for raw_idx in match_indices:
        row_i = int(raw_idx)
        rec = {}
        for cname in projected_cols:
            rec[cname] = _clean_mast_scalar(col_py_lists[cname][row_i])
        if sep_arr is not None:
            rec["sep_arcsec"] = float(sep_arr[row_i])
        out_rows.append(rec)
    return out_rows, matched_count


def _sort_and_cap_catalog_rows(rows, max_rows, has_cone, has_det_sig):
    if len(rows) == 0:
        return []
    if has_cone:
        def _sep_key(item):
            val = item.get("sep_arcsec")
            if val is None:
                return float("inf")
            return float(val)
        rows.sort(key=_sep_key)
    elif has_det_sig:
        def _sig_key(item):
            val = item.get("det_significance")
            if val is None:
                return float("-inf")
            try:
                parsed = float(val)
                if math.isfinite(parsed):
                    return parsed
            except Exception:
                pass
            return float("-inf")
        rows.sort(key=_sig_key, reverse=True)
    if len(rows) > max_rows:
        return rows[:max_rows]
    return rows


# ---------------------------------------------------------------------
# NAME: Roman Level 4 Source Catalog Reader
# FORMULA: sep_arcsec = 2 * arcsin(sqrt(hav)) * 180/pi * 3600 <= radius_arcsec
# WHAT IT DOES: Projects core L4 _cat.parquet columns and optionally streams batches
# HOW IT HELPS: Queries crowded Roman WFI source catalogs within 3.50 GiB RAM cap
# QUANTITIES:
#   path                : Local path to a Roman L4 _cat.parquet file (string/Path)
#   ra_deg              : Optional cone center RA in degrees (float or None)
#   dec_deg             : Optional cone center Dec in degrees (float or None)
#   radius_arcsec       : Optional cone radius in arcseconds (float or None)
#   point_sources_only  : Keep is_extended == False and psf_flags == 0 when True
#   max_rows            : Maximum rows to return after sorting (integer)
#   max_full_load_bytes : Size threshold above which iter_batches streaming runs (int)
#   batch_size          : Row count per Arrow batch when streaming (int)
#   rows, meta          : Filtered list of source dicts and provenance dictionary
# ---------------------------------------------------------------------
def load_roman_source_catalog(
    path,
    ra_deg=None,
    dec_deg=None,
    radius_arcsec=None,
    point_sources_only=False,
    max_rows=500,
    max_full_load_bytes=ROMAN_SAFE_MAX_BYTES,
    batch_size=50_000
):
    # Step 1: Validate local file, row/batch bounds, and optional cone parameters
    file_path = os.fspath(path)
    if not os.path.isfile(file_path):
        raise FileNotFoundError("Roman catalog Parquet file not found: " + str(file_path))
    file_size = int(os.path.getsize(file_path))
    safe_max_rows = int(max_rows)
    if safe_max_rows <= 0:
        raise ValueError("max_rows must be a positive integer.")
    safe_threshold = int(max_full_load_bytes)
    if safe_threshold < 0:
        raise ValueError("max_full_load_bytes must be non-negative.")
    safe_batch_size = int(batch_size)
    if safe_batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    has_any_cone = (ra_deg is not None) or (dec_deg is not None) or (radius_arcsec is not None)
    cone_cfg = None
    if has_any_cone:
        if ra_deg is None or dec_deg is None or radius_arcsec is None:
            raise ValueError("Cone filter requires ra_deg, dec_deg, and radius_arcsec together.")
        ra0 = float(ra_deg)
        dec0 = float(dec_deg)
        rad0 = float(radius_arcsec)
        if (not math.isfinite(ra0)) or (not math.isfinite(dec0)) or (not math.isfinite(rad0)):
            raise ValueError("Cone filter parameters must be finite numbers.")
        if dec0 < -90.0 or dec0 > 90.0:
            raise ValueError("dec_deg must be in [-90, 90].")
        if rad0 <= 0.0:
            raise ValueError("radius_arcsec must be positive.")
        cone_cfg = {
            "ra_deg": ra0 % 360.0,
            "dec_deg": dec0,
            "radius_arcsec": rad0,
        }

    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    # Step 2: Inspect schema metadata only and project existing core L4 columns
    pf = pq.ParquetFile(file_path)
    schema_names = list(pf.schema_arrow.names)
    col_lookup = {}
    for name in schema_names:
        col_lookup[name.lower()] = name

    projected_cols = []
    for core_col in _ROMAN_L4_CATALOG_CORE_COLS:
        matched_name = col_lookup.get(core_col.lower())
        if matched_name is not None and matched_name not in projected_cols:
            projected_cols.append(matched_name)

    if len(projected_cols) == 0:
        raise ValueError("No recognized Roman L4 catalog columns found in Parquet schema: " + str(schema_names))

    has_det_sig = "det_significance" in col_lookup
    has_cone = cone_cfg is not None

    # Step 3: Read projected columns directly or stream via iter_batches above threshold
    should_stream = file_size > safe_threshold
    kept_rows = []
    total_matched = 0
    batches_read = 0

    if not should_stream:
        table = pq.read_table(file_path, columns=projected_cols)
        chunk_rows, chunk_matched = _filter_roman_catalog_chunk(
            table,
            projected_cols,
            col_lookup,
            cone_cfg,
            bool(point_sources_only),
            pa,
            pc
        )
        del table
        total_matched = chunk_matched
        kept_rows = _sort_and_cap_catalog_rows(chunk_rows, safe_max_rows, has_cone, has_det_sig)
    else:
        for batch in pf.iter_batches(batch_size=safe_batch_size, columns=projected_cols):
            batches_read = batches_read + 1
            chunk_rows, chunk_matched = _filter_roman_catalog_chunk(
                batch,
                projected_cols,
                col_lookup,
                cone_cfg,
                bool(point_sources_only),
                pa,
                pc
            )
            del batch
            total_matched = total_matched + chunk_matched
            if len(chunk_rows) > 0:
                if has_cone or has_det_sig:
                    kept_rows.extend(chunk_rows)
                    kept_rows = _sort_and_cap_catalog_rows(kept_rows, safe_max_rows, has_cone, has_det_sig)
                elif len(kept_rows) < safe_max_rows:
                    rem = safe_max_rows - len(kept_rows)
                    kept_rows.extend(chunk_rows[:rem])
            config.check_ram_limit()

    meta = {
        "source": "roman_l4_catalog",
        "path": str(file_path),
        "file_size_bytes": file_size,
        "streamed": bool(should_stream),
        "batches_read": int(batches_read),
        "projected_columns": list(projected_cols),
        "total_matched": int(total_matched),
        "returned_rows": int(len(kept_rows)),
        "max_rows": int(safe_max_rows),
        "point_sources_only": bool(point_sources_only),
        "cone_filter": cone_cfg,
    }
    return kept_rows, meta


def _extract_catalog_row_coords(row_obj):
    ra_out = None
    dec_out = None
    for ra_key in ("ra_psf", "ra"):
        raw_ra = row_obj.get(ra_key)
        if raw_ra is not None:
            try:
                parsed_ra = float(raw_ra)
                if math.isfinite(parsed_ra):
                    ra_out = parsed_ra % 360.0
                    break
            except Exception:
                pass
    for dec_key in ("dec_psf", "dec"):
        raw_dec = row_obj.get(dec_key)
        if raw_dec is not None:
            try:
                parsed_dec = float(raw_dec)
                if math.isfinite(parsed_dec) and -90.0 <= parsed_dec <= 90.0:
                    dec_out = parsed_dec
                    break
            except Exception:
                pass
    return ra_out, dec_out


def _extract_catalog_row_photometry(row_obj):
    raw_f = row_obj.get("psf_flux")
    raw_e = row_obj.get("psf_flux_err")
    if raw_f is None or raw_e is None:
        return None, None
    try:
        flux_v = float(raw_f)
        err_v = float(raw_e)
    except Exception:
        return None, None
    if (not math.isfinite(flux_v)) or (not math.isfinite(err_v)):
        return None, None
    if flux_v <= 0.0 or err_v <= 0.0:
        return None, None
    return flux_v, err_v


def _is_catalog_row_flagged(row_obj):
    if "psf_flags" not in row_obj:
        return False
    raw_flag = row_obj.get("psf_flags")
    if raw_flag is None:
        return True
    try:
        flag_num = float(raw_flag)
    except Exception:
        return True
    if not math.isfinite(flag_num):
        return True
    return flag_num != 0.0


def _is_catalog_row_extended(row_obj):
    if "is_extended" not in row_obj:
        return False
    raw_ext = row_obj.get("is_extended")
    if raw_ext is None:
        return True
    if isinstance(raw_ext, (bool, np.bool_)):
        return bool(raw_ext)
    if isinstance(raw_ext, (int, float)):
        ext_num = float(raw_ext)
        if not math.isfinite(ext_num):
            return True
        return ext_num != 0.0
    clean_ext = str(raw_ext).strip().lower()
    if clean_ext in ("true", "1", "t", "yes", "y"):
        return True
    if clean_ext in ("false", "0", "f", "no", "n", ""):
        return False
    return True


# ---------------------------------------------------------------------
# NAME: Multi-Visit Roman Level 4 Star Matcher & Light-Curve Builder
# FORMULA: sep_arcsec(anchor, visit) <= match_radius_arcsec (dec-band prefilter)
#          s_k = median_i(F_{i,k} / F_{i,ref}) across >= 5 common stars; F' = F / s_k
# WHAT IT DOES: Matches stars across separate _cat.parquet visits one visit at a time
# HOW IT HELPS: Builds calibrated XWorlds (t, flux, err, meta) curves under 3.50 GiB RAM
# QUANTITIES:
#   visit_entries             : List of dicts with path, time_mjd, optional fileSetName/optical_element
#   match_radius_arcsec       : Maximum angular match radius in arcseconds (default 0.15)
#   point_sources_only        : Filter anchor visit to is_extended == False and psf_flags == 0
#   min_visits                : Minimum matched epochs required to emit a light curve (default 2)
#   max_stars                 : Maximum anchor stars read from the reference catalog (default 500)
#   ra_deg                    : Optional cone center RA in degrees (float or None)
#   dec_deg                   : Optional cone center Dec in degrees (float or None)
#   radius_arcsec             : Optional cone radius in arcseconds (float or None)
#   visit_point_sources_only  : Filter subsequent visits to point sources when True (default False)
#   visit_max_rows            : Maximum rows read per subsequent visit catalog (default 50000)
#   ensemble_calibrate         : Apply per-visit median zero-point scaling when True (default True)
#   drop_flagged_visit_points  : Drop matched epochs with non-zero psf_flags when True (default True)
#   drop_extended_visit_points : Drop matched epochs with truthy is_extended (defaults to point_sources_only)
#   lightcurves                : List of (t, flux, err, meta) tuples sorted chronologically
# ---------------------------------------------------------------------
def build_roman_multivisit_lightcurves(
    visit_entries,
    match_radius_arcsec=0.15,
    point_sources_only=True,
    min_visits=2,
    max_stars=500,
    ra_deg=None,
    dec_deg=None,
    radius_arcsec=None,
    visit_point_sources_only=False,
    visit_max_rows=50000,
    ensemble_calibrate=True,
    drop_flagged_visit_points=True,
    drop_extended_visit_points=None
):
    # Step 1: Validate parameters and sort visit entries chronologically by time_mjd
    safe_radius = float(match_radius_arcsec)
    if (not math.isfinite(safe_radius)) or safe_radius <= 0.0:
        raise ValueError("match_radius_arcsec must be finite and positive.")
    safe_min_visits = int(min_visits)
    if safe_min_visits < 1:
        raise ValueError("min_visits must be at least 1.")
    safe_max_stars = int(max_stars)
    if safe_max_stars < 1:
        raise ValueError("max_stars must be at least 1.")
    safe_visit_max_rows = int(visit_max_rows)
    if safe_visit_max_rows < 1:
        raise ValueError("visit_max_rows must be at least 1.")
    anchor_pso = bool(point_sources_only)
    visit_pso = bool(visit_point_sources_only)
    do_ensemble = bool(ensemble_calibrate)
    drop_flagged = bool(drop_flagged_visit_points)
    if drop_extended_visit_points is None:
        drop_extended = anchor_pso
    else:
        drop_extended = bool(drop_extended_visit_points)

    if visit_entries is None:
        return []

    norm_visits = []
    for raw_entry in visit_entries:
        if not isinstance(raw_entry, dict):
            continue
        raw_path = raw_entry.get("path")
        raw_time = raw_entry.get("time_mjd")
        if raw_path is None or raw_time is None:
            continue
        path_str = str(os.fspath(raw_path)).strip()
        if len(path_str) == 0:
            continue
        try:
            time_val = float(raw_time)
        except Exception:
            continue
        if not math.isfinite(time_val):
            continue
        raw_fs = raw_entry.get("fileSetName")
        if raw_fs is None:
            fs_name = ""
        else:
            fs_name = str(raw_fs).strip()
        raw_oe = raw_entry.get("optical_element")
        if raw_oe is None:
            oe_name = ""
        else:
            oe_name = str(raw_oe).strip()
        norm_visits.append(
            {
                "path": path_str,
                "time_mjd": time_val,
                "fileSetName": fs_name,
                "optical_element": oe_name,
            }
        )

    if len(norm_visits) < safe_min_visits:
        return []

    def _visit_time_key(item):
        return float(item["time_mjd"])

    norm_visits.sort(key=_visit_time_key)

    # Step 2: Load the first visit as the reference anchor catalog and release raw rows
    anchor_visit = norm_visits[0]
    anchor_rows, _ = load_roman_source_catalog(
        anchor_visit["path"],
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        radius_arcsec=radius_arcsec,
        point_sources_only=anchor_pso,
        max_rows=safe_max_stars
    )

    anchors = []
    anchor_ra_list = []
    anchor_dec_list = []
    for a_row in anchor_rows:
        a_ra, a_dec = _extract_catalog_row_coords(a_row)
        if a_ra is None or a_dec is None:
            continue
        raw_lbl = a_row.get("label")
        if raw_lbl is None or str(raw_lbl).strip() == "":
            lbl_val = "STAR_" + str(len(anchors)).zfill(4)
        else:
            lbl_val = str(raw_lbl).strip()
        t_series = []
        f_series = []
        e_series = []
        fs_series = []
        oe_series = []
        v_pos_series = []
        skip_anchor_phot = False
        if drop_flagged and _is_catalog_row_flagged(a_row):
            skip_anchor_phot = True
        if drop_extended and _is_catalog_row_extended(a_row):
            skip_anchor_phot = True
        if not skip_anchor_phot:
            f_v, e_v = _extract_catalog_row_photometry(a_row)
            if f_v is not None and e_v is not None:
                t_series.append(anchor_visit["time_mjd"])
                f_series.append(f_v)
                e_series.append(e_v)
                fs_series.append(anchor_visit["fileSetName"])
                oe_series.append(anchor_visit["optical_element"])
                v_pos_series.append(0)
        anchors.append(
            {
                "label": lbl_val,
                "ra_psf": a_ra,
                "dec_psf": a_dec,
                "dust_ebv": a_row.get("dust_ebv"),
                "nn_distance": a_row.get("nn_distance"),
                "t": t_series,
                "flux": f_series,
                "err": e_series,
                "fileSetName": fs_series,
                "optical_element": oe_series,
                "v_pos": v_pos_series,
            }
        )
        anchor_ra_list.append(a_ra)
        anchor_dec_list.append(a_dec)

    del anchor_rows
    config.check_ram_limit()

    if len(anchors) == 0:
        return []

    anchor_ra_arr = np.asarray(anchor_ra_list, dtype=np.float64)
    anchor_dec_arr = np.asarray(anchor_dec_list, dtype=np.float64)
    anchor_order = np.argsort(anchor_dec_arr)
    anchor_dec_sorted = anchor_dec_arr[anchor_order]
    anchor_ra_sorted = anchor_ra_arr[anchor_order]
    dec_tol_deg = (safe_radius / 3600.0) + 1e-9

    # Step 3: Stream subsequent visits one at a time and keep closest unique match per anchor
    v_idx = 1
    while v_idx < len(norm_visits):
        cur_visit = norm_visits[v_idx]
        visit_rows, _ = load_roman_source_catalog(
            cur_visit["path"],
            ra_deg=ra_deg,
            dec_deg=dec_deg,
            radius_arcsec=radius_arcsec,
            point_sources_only=visit_pso,
            max_rows=safe_visit_max_rows
        )

        best_for_anchor = {}
        for v_row in visit_rows:
            if drop_flagged and _is_catalog_row_flagged(v_row):
                continue
            if drop_extended and _is_catalog_row_extended(v_row):
                continue
            v_ra, v_dec = _extract_catalog_row_coords(v_row)
            if v_ra is None or v_dec is None:
                continue
            f_v, e_v = _extract_catalog_row_photometry(v_row)
            if f_v is None or e_v is None:
                continue

            lo_idx = int(np.searchsorted(anchor_dec_sorted, v_dec - dec_tol_deg, side="left"))
            hi_idx = int(np.searchsorted(anchor_dec_sorted, v_dec + dec_tol_deg, side="right"))
            if hi_idx <= lo_idx:
                continue

            cand_seps = _compute_sep_arcsec(
                anchor_ra_sorted[lo_idx:hi_idx],
                anchor_dec_sorted[lo_idx:hi_idx],
                v_ra,
                v_dec
            )
            min_pos = int(np.argmin(cand_seps))
            best_sep = float(cand_seps[min_pos])
            if (not math.isfinite(best_sep)) or best_sep > safe_radius:
                continue

            anchor_idx = int(anchor_order[lo_idx + min_pos])
            prev_match = best_for_anchor.get(anchor_idx)
            if prev_match is None or best_sep < prev_match[0]:
                best_for_anchor[anchor_idx] = (best_sep, f_v, e_v)

        for matched_idx, match_tuple in best_for_anchor.items():
            target_anchor = anchors[matched_idx]
            target_anchor["t"].append(cur_visit["time_mjd"])
            target_anchor["flux"].append(match_tuple[1])
            target_anchor["err"].append(match_tuple[2])
            target_anchor["fileSetName"].append(cur_visit["fileSetName"])
            target_anchor["optical_element"].append(cur_visit["optical_element"])
            target_anchor["v_pos"].append(v_idx)

        del visit_rows
        del best_for_anchor
        config.check_ram_limit()
        v_idx = v_idx + 1

    # Step 3b: Compute optional per-visit ensemble zero-point scales against richest/median-matched visit
    n_visits = len(norm_visits)
    visit_scales = []
    for _ in range(n_visits):
        visit_scales.append(1.0)
    ensemble_calibrated = False
    if do_ensemble and n_visits >= 2:
        visit_flux_maps = []
        for _ in range(n_visits):
            visit_flux_maps.append({})
        for anc_idx, anc in enumerate(anchors):
            obs_i = 0
            n_anc_obs = len(anc["v_pos"])
            while obs_i < n_anc_obs:
                v_pos_i = anc["v_pos"][obs_i]
                f_obs = float(anc["flux"][obs_i])
                if math.isfinite(f_obs) and f_obs > 0.0:
                    visit_flux_maps[v_pos_i][anc_idx] = f_obs
                obs_i = obs_i + 1

        max_matched = 0
        for v_pos_i in range(n_visits):
            c_len = len(visit_flux_maps[v_pos_i])
            if c_len > max_matched:
                max_matched = c_len

        if max_matched >= 5:
            richest_visits = []
            richest_meds = []
            for v_pos_i in range(n_visits):
                if len(visit_flux_maps[v_pos_i]) == max_matched:
                    f_vals = np.asarray(list(visit_flux_maps[v_pos_i].values()), dtype=np.float64)
                    med_v = float(np.median(f_vals))
                    if math.isfinite(med_v) and med_v > 0.0:
                        richest_visits.append(v_pos_i)
                        richest_meds.append(med_v)
            ref_visit_idx = 0
            if len(richest_visits) > 0:
                target_med = float(np.median(np.asarray(richest_meds, dtype=np.float64)))
                ref_visit_idx = richest_visits[0]
                best_diff = abs(richest_meds[0] - target_med)
                best_med = richest_meds[0]
                tie_tol = 1e-9 * max(abs(target_med), 1.0)
                r_idx = 1
                while r_idx < len(richest_visits):
                    cur_med = richest_meds[r_idx]
                    cur_diff = abs(cur_med - target_med)
                    if (cur_diff + tie_tol) < best_diff:
                        best_diff = cur_diff
                        best_med = cur_med
                        ref_visit_idx = richest_visits[r_idx]
                    elif abs(cur_diff - best_diff) <= tie_tol and cur_med > best_med:
                        best_diff = cur_diff
                        best_med = cur_med
                        ref_visit_idx = richest_visits[r_idx]
                    r_idx = r_idx + 1

            ref_map = visit_flux_maps[ref_visit_idx]
            for v_pos_i in range(n_visits):
                if v_pos_i == ref_visit_idx:
                    visit_scales[v_pos_i] = 1.0
                    continue
                ratios = []
                for anc_idx, f_k in visit_flux_maps[v_pos_i].items():
                    if anc_idx in ref_map:
                        f_ref = ref_map[anc_idx]
                        if math.isfinite(f_k) and f_k > 0.0 and math.isfinite(f_ref) and f_ref > 0.0:
                            ratios.append(f_k / f_ref)
                if len(ratios) >= 5:
                    s_k = float(np.median(np.asarray(ratios, dtype=np.float64)))
                    if math.isfinite(s_k) and s_k > 0.0:
                        visit_scales[v_pos_i] = s_k
                        ensemble_calibrated = True

    visit_scale_min = float(min(visit_scales))
    visit_scale_max = float(max(visit_scales))

    # Step 4: Assemble chronologically sorted XWorlds (t, flux, err, meta) light curves
    lightcurves = []
    for anc in anchors:
        n_obs = len(anc["t"])
        if n_obs < safe_min_visits:
            continue
        t_arr = np.asarray(anc["t"], dtype=np.float64)
        scaled_f = []
        scaled_e = []
        obs_i = 0
        while obs_i < n_obs:
            s_val = visit_scales[anc["v_pos"][obs_i]]
            scaled_f.append(float(anc["flux"][obs_i]) / s_val)
            scaled_e.append(float(anc["err"][obs_i]) / s_val)
            obs_i = obs_i + 1
        f_arr = np.asarray(scaled_f, dtype=np.float64)
        e_arr = np.asarray(scaled_e, dtype=np.float64)
        order = np.argsort(t_arr)
        t_sorted = t_arr[order]
        f_sorted = f_arr[order]
        e_sorted = e_arr[order]
        fs_sorted = []
        oe_sorted = []
        for idx_o in order:
            pos = int(idx_o)
            fs_sorted.append(anc["fileSetName"][pos])
            oe_sorted.append(anc["optical_element"][pos])
        meta = {
            "source": "roman_l4_multivisit",
            "label": anc["label"],
            "ra_psf": anc["ra_psf"],
            "dec_psf": anc["dec_psf"],
            "dust_ebv": anc["dust_ebv"],
            "nn_distance": anc["nn_distance"],
            "visit_count": int(n_obs),
            "match_radius_arcsec": safe_radius,
            "anchor_point_sources_only": anchor_pso,
            "visit_point_sources_only": visit_pso,
            "drop_flagged_visit_points": drop_flagged,
            "drop_extended_visit_points": drop_extended,
            "ensemble_calibrated": bool(ensemble_calibrated),
            "visit_scale_min": visit_scale_min,
            "visit_scale_max": visit_scale_max,
            "fileSetName": fs_sorted,
            "optical_element": oe_sorted,
        }
        lightcurves.append((t_sorted, f_sorted, e_sorted, meta))

    return lightcurves


# Roman GBTDS synthetic transit benchmark defaults (15-min cadence, 72-day season)
ROMAN_GBDTS_DEFAULT_CADENCE_MIN = 15.0
ROMAN_GBDTS_DEFAULT_SEASON_DAYS = 72.0
ROMAN_GBDTS_MAX_SEASON_DAYS = 72.0
ROMAN_GBDTS_MAX_POINTS = 10000
ROMAN_GBDTS_CASES = ("planet", "odd_even_eb", "blended_bulge")


def _inject_trapezoid_transit(t_arr, flux_arr, period_d, t0_d, dur_d, depth_even, depth_odd=None):
    """Subtract periodic trapezoidal transits with optional alternating odd/even depths."""
    if period_d <= config.TOLERANCE_ZERO or dur_d <= config.TOLERANCE_ZERO:
        return
    if depth_odd is None:
        d_odd = float(depth_even)
    else:
        d_odd = float(depth_odd)
    d_even = float(depth_even)

    transit_num = np.round((t_arr - t0_d) / period_d)
    phase_offset = np.abs(t_arr - (t0_d + (transit_num * period_d)))
    half_dur = 0.5 * dur_d
    core_half = 0.25 * dur_d
    wing_span = half_dur - core_half

    is_even = (np.mod(transit_num, 2.0) == 0.0)
    depth_vec = np.where(is_even, d_even, d_odd)

    core_mask = (phase_offset <= core_half)
    wing_mask = (phase_offset > core_half) & (phase_offset <= half_dur)
    flux_arr[core_mask] = flux_arr[core_mask] - depth_vec[core_mask]
    if wing_span > config.TOLERANCE_ZERO:
        wing_frac = (half_dur - phase_offset[wing_mask]) / wing_span
        flux_arr[wing_mask] = flux_arr[wing_mask] - (depth_vec[wing_mask] * wing_frac)


# ---------------------------------------------------------------------
# NAME: Deterministic Low-RAM Roman GBTDS Synthetic Transit Generator
# FORMULA: F_obs(t) = (F_star(t) + g) / (1 + g),  g = F_blend / F_star
# WHAT IT DOES: Synthesizes 15-min, up to 72-day Roman WFI transit light curves
# HOW IT HELPS: Tests planet, odd-even EB, and crowded bulge blend vetting offline
# QUANTITIES:
#   case            : "planet", "odd_even_eb", or "blended_bulge" (string)
#   seed            : Deterministic NumPy RNG seed (int)
#   season_days     : Season length capped at 72.0 days (float, d)
#   cadence_minutes : Sampling cadence >= 1.0 minute (float, min)
#   blend_ratio     : Optional flux blend ratio g = F_blend / F_star (float >= 0)
#   max_points      : Hard epoch cap protecting mobile PRoot RAM (int)
# ---------------------------------------------------------------------
def generate_roman_gbtds_transit_lightcurve(
    case="planet",
    seed=42,
    season_days=ROMAN_GBDTS_DEFAULT_SEASON_DAYS,
    cadence_minutes=ROMAN_GBDTS_DEFAULT_CADENCE_MIN,
    blend_ratio=None,
    max_points=ROMAN_GBDTS_MAX_POINTS
):
    case_key = str(case or "planet").strip().lower()
    if case_key in ("eb", "eclipsing_binary", "odd_even"):
        case_key = "odd_even_eb"
    elif case_key in ("blend", "blended", "bulge_blend", "crowded"):
        case_key = "blended_bulge"
    elif case_key not in ROMAN_GBDTS_CASES:
        raise ValueError("Unsupported Roman GBTDS synthetic case: " + str(case))

    safe_season = float(season_days)
    if (not math.isfinite(safe_season)) or safe_season <= 0.0:
        raise ValueError("season_days must be finite and positive.")
    if safe_season > ROMAN_GBDTS_MAX_SEASON_DAYS:
        safe_season = ROMAN_GBDTS_MAX_SEASON_DAYS

    safe_cadence = float(cadence_minutes)
    if (not math.isfinite(safe_cadence)) or safe_cadence < 1.0:
        raise ValueError("cadence_minutes must be finite and >= 1.0.")

    safe_cap = max(100, min(ROMAN_GBDTS_MAX_POINTS, int(max_points)))
    dt_days = safe_cadence / 1440.0
    n_points = int(round(safe_season / dt_days))
    if n_points < 100:
        n_points = 100
    if n_points > safe_cap:
        n_points = safe_cap
        safe_season = float(n_points) * dt_days

    rng = np.random.default_rng(int(seed))
    t_arr = np.linspace(0.0, safe_season, n_points, endpoint=False, dtype=np.float64)
    f_star = np.ones(n_points, dtype=np.float64)
    noise_rms = 0.0010

    # Gentle low-frequency baseline drift mimicking Roman thermal/stellar variation
    drift_amp = 0.0006
    drift_period = 23.0
    drift = drift_amp * np.sin((2.0 * math.pi * t_arr) / drift_period)
    f_star = f_star + drift

    mom_c1 = None
    mom_c2 = None
    if case_key == "planet":
        p_inj = 4.25
        t0_inj = 1.85
        dur_inj = 0.16
        depth_true = 0.0090
        depth_odd_true = 0.0090
        default_g = 0.0
        ra_deg = 266.4168
        dec_deg = -29.0078
        teff_k = 5600.0
        rstar_rsun = 1.0
        _inject_trapezoid_transit(t_arr, f_star, p_inj, t0_inj, dur_inj, depth_true, depth_odd_true)
    elif case_key == "odd_even_eb":
        # Ratio 0.0115 / 0.0220 = 0.523 sits cleanly between sqrt(2)-1 (0.414) and 0.65,
        # so BLS locks onto P=3.10 d while odd-even rejects it as an eclipsing binary.
        p_inj = 3.10
        t0_inj = 1.40
        dur_inj = 0.18
        depth_true = 0.0220
        depth_odd_true = 0.0115
        default_g = 0.0
        ra_deg = 266.4521
        dec_deg = -29.0245
        teff_k = 5950.0
        rstar_rsun = 1.0
        _inject_trapezoid_transit(t_arr, f_star, p_inj, t0_inj, dur_inj, depth_true, depth_odd_true)
    else:
        p_inj = 3.85
        t0_inj = 2.10
        dur_inj = 0.17
        depth_true = 0.0800
        depth_odd_true = 0.0800
        default_g = 3.0
        ra_deg = 266.3894
        dec_deg = -28.9912
        teff_k = 5200.0
        rstar_rsun = 1.0
        _inject_trapezoid_transit(t_arr, f_star, p_inj, t0_inj, dur_inj, depth_true, depth_odd_true)

    if blend_ratio is None:
        g_val = float(default_g)
    else:
        g_val = float(blend_ratio)
        if (not math.isfinite(g_val)) or g_val < 0.0:
            raise ValueError("blend_ratio g = F_blend / F_star must be finite and >= 0.0.")

    # Apply exact flux dilution F_obs = (F_star + g * F_star_0) / (1 + g)
    f_obs = (f_star + g_val) / (1.0 + g_val)
    noise = rng.normal(0.0, noise_rms, n_points)
    f_obs = f_obs + noise
    err_arr = np.full(n_points, noise_rms, dtype=np.float64)
    depth_obs = depth_true / (1.0 + g_val)

    # For crowded bulge blend, compute center-of-light centroid shift from a neighbor at 1.5 px
    if case_key == "blended_bulge" and g_val > 0.0:
        neighbor_dx = 1.5
        neighbor_dy = 0.6
        c_noise_px = 0.004
        # Star flux without drift (relative to unit baseline) drives true center of light
        f_star_rel = np.ones(n_points, dtype=np.float64)
        _inject_trapezoid_transit(t_arr, f_star_rel, p_inj, t0_inj, dur_inj, depth_true, depth_odd_true)
        total_rel = np.maximum(f_star_rel + g_val, 1e-6)
        mom_c1 = 100.0 + ((g_val * neighbor_dx) / total_rel) + rng.normal(0.0, c_noise_px, n_points)
        mom_c2 = 100.0 + ((g_val * neighbor_dy) / total_rel) + rng.normal(0.0, c_noise_px, n_points)

    meta = {
        "source": "roman_gbtds_synthetic",
        "case": case_key,
        "ra": ra_deg,
        "dec": dec_deg,
        "teff": teff_k,
        "rstar": rstar_rsun,
        "sector": 0,
        "ticid": 0,
        "telescop": "ROMAN",
        "hlsp_source": "ROMAN_SIM",
        "is_simulated": True,
        "cadence_minutes": safe_cadence,
        "season_days": safe_season,
        "n_points": int(n_points),
        "period_injected_d": p_inj,
        "t0_injected_d": t0_inj,
        "duration_injected_d": dur_inj,
        "depth_true": depth_true,
        "depth_odd_true": depth_odd_true,
        "depth_observed": depth_obs,
        "blend_ratio": g_val,
        "mom_centr1": mom_c1,
        "mom_centr2": mom_c2,
    }
    return t_arr, f_obs, err_arr, meta


def generate_roman_gbtds_benchmark_suite(
    count=3,
    seed=42,
    season_days=ROMAN_GBDTS_DEFAULT_SEASON_DAYS,
    cadence_minutes=ROMAN_GBDTS_DEFAULT_CADENCE_MIN,
    max_points=ROMAN_GBDTS_MAX_POINTS
):
    """Build deterministic Roman GBTDS synthetic transit test cases cycling planet, odd-even EB, and bulge blend."""
    safe_count = max(1, min(50, int(count)))
    suite = []
    idx = 0
    while idx < safe_count:
        case_name = ROMAN_GBDTS_CASES[idx % len(ROMAN_GBDTS_CASES)]
        event_id = "ROMAN_SIM_TRANSIT_" + str(idx + 1).zfill(3)
        t_arr, f_arr, e_arr, meta = generate_roman_gbtds_transit_lightcurve(
            case=case_name,
            seed=(int(seed) + idx),
            season_days=season_days,
            cadence_minutes=cadence_minutes,
            max_points=max_points
        )
        suite.append((event_id, t_arr, f_arr, e_arr, meta))
        idx = idx + 1
    return suite


load_persisted_doh_url()
