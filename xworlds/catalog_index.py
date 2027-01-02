# =====================================================================
# FILE: catalog_index.py
# WHAT IT IS: Auto-updating live astronomical release index module
# WHAT IT DOES: Scrapes SPOC, QLP, TGLC, and OGLE indexes with DoH and cache
# HOW IT HELPS: Supplies exact validated dataset URLs to daemon and worker UI
# =====================================================================

import datetime
import json
import os
import re
import subprocess
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CACHE_PATH = os.path.join(BASE_DIR, "data", "catalog_index.json")
DEFAULT_PROGRESS_PATH = os.path.join(BASE_DIR, "data", "scan_progress.json")
DEFAULT_TOI_CACHE_PATH = os.path.join(BASE_DIR, "data", "toi_cache.csv")

SPOC_INDEX_URL = "https://archive.stsci.edu/tess/bulk_downloads/bulk_downloads_ffi-tp-lc-dv.html"
QLP_INDEX_URL = "https://archive.stsci.edu/hlsp/qlp"
TGLC_INDEX_URL = "https://archive.stsci.edu/hlsp/tglc"
OGLE_EWS_URL = "https://ogle.astrouw.edu.pl/ogle4/ews/ews.html"
EXOFOP_TOI_CSV_URL = "https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=csv"
NASA_TAP_TOI_CSV_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
    "query=select+tid,toi,pl_orbper,pl_tranmid,pl_trandurh,pl_trandep,"
    "tfopwg_disp,ra,dec,st_teff,st_rad+from+toi+where+pl_orbper+is+not+null+"
    "order+by+toi+desc&format=csv"
)
ROMAN_BENCH_URL = "local://MulensModel/VBBL_Roman"
ROMAN_MAST_URL = "mast://roman_wfi?ra=266.4168&dec=-29.0078&radius_arcmin=30.0&filters=F146"
ROMAN_TRANSIT_URL = "mast://roman_wfi?mode=roman_transit&ra=266.4168&dec=-29.0078&radius_arcmin=30.0&filters=F146"
ROMAN_TRANSIT_MIN_EPOCHS = 100
ROMAN_TRANSIT_DEFAULT_CADENCE_MIN = 15
ROMAN_TRANSIT_DEFAULT_SEASON_DAYS = 72
ROMAN_MAST_DEFAULT_RA = 266.4168
ROMAN_MAST_DEFAULT_DEC = -29.0078
ROMAN_MAST_DEFAULT_RADIUS_ARCMIN = 30.0
ROMAN_MAST_DEFAULT_FILTERS = "F146"
ROMAN_MAST_DEFAULT_MAX_MB = 130.0
ROMAN_MAST_DEFAULT_CACHE_DIR = "/tmp/roman_live_15/roman_cache"
ROMAN_MAST_DEFAULT_TARGETS = 50
SYNC_MODES = ("sector", "faint", "sibling", "ogle", "microlensing", "candidates", "roman_mast", "roman_transit", "all")
LOCAL_ONLY_MODES = ("microlensing", "candidates", "roman_mast", "roman_transit")

DOH_FALLBACK_URLS = [
    "",
    "https://1.1.1.1/dns-query",
    "https://8.8.8.8/dns-query",
    "https://[2606:4700:4700::1111]/dns-query",
    "https://[2001:4860:4860::8888]/dns-query",
]
DIRECT_IPV4_DNS_SERVERS = "1.1.1.1,8.8.8.8"
_CF_IPV4_DOH = "https://1.1.1.1/dns-query"
_GOOGLE_IPV4_DOH = "https://8.8.8.8/dns-query"
_CF_IPV6_DOH = "https://[2606:4700:4700::1111]/dns-query"
_GOOGLE_IPV6_DOH = "https://[2001:4860:4860::8888]/dns-query"

_PREFERRED_DOH_URL = ""
_LAST_WORKING_DOH_URL = ""
_LAST_FETCH_ERROR = ""
_HOST_IPV4_CACHE = {}
_HOST_IPV4_CACHE_TTL_SEC = 900.0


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


def _extract_host_port_from_url(url_str):
    clean = str(url_str or "").strip()
    m = re.match(r"^(https?)://([^/:?#]+)(?::(\d+))?", clean, re.IGNORECASE)
    if not m:
        return "", 0
    scheme = str(m.group(1)).lower()
    host = str(m.group(2)).strip().lower()
    if len(host) == 0 or host == "localhost" or _is_valid_ipv4_addr(host) or ("[" in host) or ("]" in host):
        return "", 0
    if m.group(3):
        port = int(m.group(3))
    elif scheme == "https":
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


def _extract_ipv4_from_doh_json(raw_bytes):
    if not raw_bytes:
        return ""
    if isinstance(raw_bytes, bytes):
        txt = raw_bytes.decode("utf-8", errors="replace").strip()
    else:
        txt = str(raw_bytes).strip()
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
    return ""


def _is_valid_ipv6_literal(addr):
    if not addr:
        return False
    clean = str(addr).strip()
    if ":" not in clean or ":::" in clean:
        return False
    for ch in clean:
        if ch not in "0123456789abcdefABCDEF:":
            return False
    if "::" in clean:
        parts = clean.split("::")
        if len(parts) != 2:
            return False
        left_groups = []
        if len(parts[0]) > 0:
            left_groups = parts[0].split(":")
        right_groups = []
        if len(parts[1]) > 0:
            right_groups = parts[1].split(":")
        all_groups = left_groups + right_groups
        if len(all_groups) > 7:
            return False
        for grp in all_groups:
            if len(grp) < 1 or len(grp) > 4:
                return False
        return True
    groups = clean.split(":")
    if len(groups) != 8:
        return False
    for grp in groups:
        if len(grp) < 1 or len(grp) > 4:
            return False
    return True


def is_valid_doh_url(doh_url):
    # Validate empty string or strict HTTPS URL with hostname, IPv4, or IPv6 literal.
    if doh_url is None:
        return True
    raw_str = str(doh_url)
    clean = raw_str.strip()
    if len(clean) == 0:
        return True
    if clean != raw_str:
        return False
    for ch in clean:
        if ch.isspace():
            return False
        if ch in ";|&$`<>(){}\\'\"!*?@":
            return False
    if not clean.startswith("https://"):
        return False
    rest = clean[len("https://"):]
    if len(rest) == 0:
        return False
    if "/" in rest:
        authority, path_part = rest.split("/", 1)
        if not re.match(r"^[A-Za-z0-9._~/%+=-]*$", path_part):
            return False
    else:
        authority = rest
    if len(authority) == 0:
        return False
    if authority.startswith("["):
        m_v6 = re.match(r"^\[([^\[\]]+)\](?::(\d{1,5}))?$", authority)
        if not m_v6:
            return False
        if not _is_valid_ipv6_literal(m_v6.group(1)):
            return False
        if m_v6.group(2):
            port_v6 = int(m_v6.group(2))
            if port_v6 < 1 or port_v6 > 65535:
                return False
        return True
    if "[" in clean or "]" in clean:
        return False
    if ":" in authority:
        host_parts = authority.split(":")
        if len(host_parts) != 2:
            return False
        host_part = host_parts[0]
        port_str = host_parts[1]
        if (not port_str.isdigit()) or int(port_str) < 1 or int(port_str) > 65535:
            return False
    else:
        host_part = authority
    if _is_valid_ipv4_addr(host_part):
        return True
    if len(host_part) == 0 or len(host_part) > 253:
        return False
    if host_part.startswith(".") or host_part.endswith("."):
        return False
    has_alpha = False
    for ch in host_part:
        if ch.isalpha():
            has_alpha = True
            break
    if not has_alpha:
        return False
    labels = host_part.split(".")
    for lbl in labels:
        if len(lbl) < 1 or len(lbl) > 63:
            return False
        if not re.match(r"^[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?$", lbl):
            return False
    return True


def _is_valid_ipv4_doh_url(doh_url):
    return is_valid_doh_url(doh_url)


def set_preferred_doh_url(doh_url):
    global _PREFERRED_DOH_URL
    if doh_url is None:
        _PREFERRED_DOH_URL = ""
        return
    clean = str(doh_url).strip()
    if is_valid_doh_url(clean):
        _PREFERRED_DOH_URL = clean
    else:
        _PREFERRED_DOH_URL = ""


def get_last_working_doh_url():
    return str(_LAST_WORKING_DOH_URL)


def get_last_fetch_error():
    return str(_LAST_FETCH_ERROR)


def _extract_short_curl_stderr(stderr_val, max_len=160):
    # Return concise curl stderr lines for non-zero exit codes.
    if stderr_val is None:
        return ""
    if isinstance(stderr_val, bytes):
        raw_txt = stderr_val.decode("utf-8", errors="replace")
    else:
        raw_txt = str(stderr_val)
    if len(raw_txt.strip()) == 0:
        return ""
    kept = []
    for raw_line in raw_txt.splitlines():
        ln = raw_line.strip()
        if len(ln) == 0:
            continue
        if ln.lower().startswith("curl: try "):
            continue
        if ln not in kept:
            kept.append(ln)
    if len(kept) == 0:
        return ""
    clean = " ".join(" | ".join(kept).split())
    if len(clean) > int(max_len):
        return clean[:int(max_len)]
    return clean


# ---------------------------------------------------------------------
# NAME: IST Timestamp Formatter for Catalog Sync
# FORMULA: now_ist = utc_now + timedelta(hours=5, minutes=30)
# WHAT IT DOES: Formats current Indian Standard Time as YYYY-MM-DD HH:MM IST
# HOW IT HELPS: Displays consistent release sync timestamps in UI and JSON
# QUANTITIES:
#   ts_str : Formatted IST timestamp string (string)
# ---------------------------------------------------------------------
def get_ist_sync_timestamp():
    ist_tz = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    now_ist = datetime.datetime.now(ist_tz)
    ts_str = now_ist.strftime("%Y-%m-%d %H:%M IST")
    return ts_str


# ---------------------------------------------------------------------
# NAME: Stdlib Curl Text Fetcher With Dual-Stack Happy Eyeballs & Multi-DoH
# FORMULA: try system DNS (dual-stack) -> 1.1.1.1 -> 8.8.8.8 -> [2606:4700:4700::1111] -> [2001:4860:4860::8888] -> -4/-6 fallbacks
# WHAT IT DOES: Downloads HTML index text via dual-stack curl with multi-DoH failover
# HOW IT HELPS: Keeps release index sync working across Wi-Fi, 5G, and mobile hotspots
# QUANTITIES:
#   url         : Target HTTP or HTTPS page URL (string)
#   timeout_sec : Maximum curl request timeout in seconds (integer, s)
#   out_text    : Decoded HTML text on success or empty string on failure
# ---------------------------------------------------------------------
def fetch_text_with_doh(url, timeout_sec=8):
    # Step 1: Normalize timeout bounds, host cache, and resolver priority
    global _LAST_WORKING_DOH_URL
    global _PREFERRED_DOH_URL
    global _LAST_FETCH_ERROR
    _LAST_FETCH_ERROR = ""
    target_url = str(url or "").strip()
    if (not target_url.startswith("https://")) and (not target_url.startswith("http://")):
        _LAST_FETCH_ERROR = "rc=-1 | invalid URL scheme"
        return ""

    safe_timeout = max(2, min(15, int(timeout_sec)))
    if safe_timeout <= 6:
        conn_timeout = max(2, min(3, safe_timeout))
    else:
        conn_timeout = max(2, min(10, safe_timeout))
    timeout_str = str(safe_timeout)
    conn_str = str(conn_timeout)
    proc_timeout = float(safe_timeout) + 2.0
    target_host, target_port = _extract_host_port_from_url(target_url)

    def _run_cat_curl(cmd_list):
        try:
            proc_c = subprocess.run(
                cmd_list,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=proc_timeout
            )
            return proc_c, int(proc_c.returncode)
        except subprocess.TimeoutExpired:
            _LAST_FETCH_ERROR = "rc=28 | curl subprocess timeout"
            return None, 28
        except OSError as exc_os:
            _LAST_FETCH_ERROR = "rc=-1 | " + str(exc_os)[:160]
            return None, -1

    def _decode_cat_stdout(proc_c):
        if proc_c is None or not proc_c.stdout:
            return ""
        raw_bytes = proc_c.stdout
        if isinstance(raw_bytes, bytes):
            return raw_bytes.decode("utf-8", errors="replace")
        return str(raw_bytes)

    def _build_cat_cmd(doh_val, ip_family="", resolve_entry="", dns_servers=""):
        out_c = ["curl"]
        if ip_family == "-4":
            out_c.append("-4")
        elif ip_family == "-6":
            out_c.append("-6")
        else:
            out_c.extend(["--happy-eyeballs-timeout-ms", "200"])
        out_c.append("-fsSL")
        if len(resolve_entry) > 0:
            out_c.extend(["--resolve", resolve_entry])
        elif len(dns_servers) > 0:
            out_c.extend(["--dns-servers", dns_servers])
        elif len(doh_val) > 0:
            out_c.extend(["--doh-url", doh_val])
        out_c.extend(["--connect-timeout", conn_str, "--max-time", timeout_str, target_url])
        return out_c

    # Step 1b: Reuse cached IPv4 A-record mapping when available
    if len(target_host) > 0 and target_port > 0:
        cached_ip = _get_cached_host_ipv4(target_host)
        if len(cached_ip) > 0:
            res_entry = target_host + ":" + str(target_port) + ":" + cached_ip
            c_cmd = _build_cat_cmd("", resolve_entry=res_entry)
            c_proc, c_rc = _run_cat_curl(c_cmd)
            if c_rc == -1:
                return ""
            if c_proc is not None and c_rc == 0:
                c_text = _decode_cat_stdout(c_proc)
                if len(c_text.strip()) > 0:
                    _LAST_FETCH_ERROR = ""
                    return c_text
            _evict_cached_host_ipv4(target_host)
            if c_rc not in (6, 7, 28, 35, 56):
                if c_proc is not None:
                    short_err = _extract_short_curl_stderr(getattr(c_proc, "stderr", b""))
                    if len(short_err) > 0:
                        _LAST_FETCH_ERROR = "rc=" + str(c_rc) + " | " + short_err
                    else:
                        _LAST_FETCH_ERROR = "rc=" + str(c_rc)
                return ""

    cached_route = ""
    if len(_LAST_WORKING_DOH_URL) > 0 and is_valid_doh_url(_LAST_WORKING_DOH_URL):
        cached_route = _LAST_WORKING_DOH_URL
    elif len(_PREFERRED_DOH_URL) > 0 and is_valid_doh_url(_PREFERRED_DOH_URL):
        cached_route = _PREFERRED_DOH_URL

    resolvers = []
    if len(cached_route) > 0:
        resolvers.append(cached_route)
    for cand_doh in DOH_FALLBACK_URLS:
        if cand_doh not in resolvers:
            resolvers.append(cand_doh)

    # Step 2: Execute dual-stack curl with Happy Eyeballs and raw IP DoH failover
    t_start = time.time()
    if safe_timeout <= 6:
        max_wall = max(6.0, float(safe_timeout) * 1.6)
        extra_fb_wall = min(4.0, float(safe_timeout))
    else:
        max_wall = max(12.0, float(safe_timeout) * 2.0)
        extra_fb_wall = min(8.0, float(safe_timeout))
    last_retryable = False
    for idx_r, doh_url in enumerate(resolvers):
        if idx_r > 0 and (time.time() - t_start) >= max_wall:
            break
        cmd = _build_cat_cmd(doh_url)
        proc, rc = _run_cat_curl(cmd)
        if rc == -1:
            return ""

        if proc is not None and rc == 0:
            out_text = _decode_cat_stdout(proc)
            if len(out_text.strip()) > 0:
                _LAST_WORKING_DOH_URL = doh_url
                _PREFERRED_DOH_URL = doh_url
                _LAST_FETCH_ERROR = ""
                return out_text

        if proc is not None and rc != 0:
            short_err = _extract_short_curl_stderr(getattr(proc, "stderr", b""))
            if len(short_err) > 0:
                _LAST_FETCH_ERROR = "rc=" + str(rc) + " | " + short_err
            else:
                _LAST_FETCH_ERROR = "rc=" + str(rc)

        if idx_r == 0 and len(cached_route) > 0 and rc in (6, 7, 28, 35, 56):
            # Invalidate stale cached route immediately on network failure.
            _LAST_WORKING_DOH_URL = ""
            _PREFERRED_DOH_URL = ""
            if len(target_host) > 0:
                _evict_cached_host_ipv4(target_host)

        if rc not in (6, 7, 28, 35, 56):
            return ""
        last_retryable = True

    # Step 3: Try explicit -4 and -6 last-resort fallbacks after dual-stack fails
    if last_retryable:
        fallback_specs = [
            ("-4", "", ""),
            ("-4", _CF_IPV4_DOH, ""),
            ("-4", _GOOGLE_IPV4_DOH, ""),
        ]
        if len(target_host) > 0 and target_port > 0:
            fallback_specs.append(("-4", "", DIRECT_IPV4_DNS_SERVERS))
        fallback_specs.extend([
            ("-6", "", ""),
            ("-6", _CF_IPV6_DOH, ""),
            ("-6", _GOOGLE_IPV6_DOH, ""),
        ])
        for fb_family, fb_doh, fb_dns in fallback_specs:
            if (time.time() - t_start) >= (max_wall + extra_fb_wall):
                break
            fb_cmd = _build_cat_cmd(fb_doh, ip_family=fb_family, dns_servers=fb_dns)
            fb_proc, fb_rc = _run_cat_curl(fb_cmd)
            if fb_rc == -1:
                return ""
            if fb_rc == 2 and len(fb_dns) > 0:
                continue
            if fb_proc is not None and fb_rc == 0:
                fb_text = _decode_cat_stdout(fb_proc)
                if len(fb_text.strip()) > 0:
                    _LAST_WORKING_DOH_URL = fb_doh
                    _PREFERRED_DOH_URL = fb_doh
                    _LAST_FETCH_ERROR = ""
                    return fb_text
            if fb_proc is not None and fb_rc != 0:
                short_err = _extract_short_curl_stderr(getattr(fb_proc, "stderr", b""))
                if len(short_err) > 0:
                    _LAST_FETCH_ERROR = "rc=" + str(fb_rc) + " | " + short_err
                else:
                    _LAST_FETCH_ERROR = "rc=" + str(fb_rc)

        if len(target_host) > 0 and target_port > 0:
            resolved_ip = _resolve_host_ipv4_a_only(target_host)
            if len(resolved_ip) > 0:
                res_entry = target_host + ":" + str(target_port) + ":" + resolved_ip
                res_cmd = _build_cat_cmd("", ip_family="-4", resolve_entry=res_entry)
                res_proc, res_rc = _run_cat_curl(res_cmd)
                if res_rc == -1:
                    return ""
                if res_proc is not None and res_rc == 0:
                    res_text = _decode_cat_stdout(res_proc)
                    if len(res_text.strip()) > 0:
                        _LAST_WORKING_DOH_URL = ""
                        _PREFERRED_DOH_URL = ""
                        _LAST_FETCH_ERROR = ""
                        return res_text
                _evict_cached_host_ipv4(target_host)

    return ""


# ---------------------------------------------------------------------
# NAME: SPOC 2-Minute Sector Index Parser
# FORMULA: sector = int(match("tesscurl_sector_(\\d+)_lc\\.sh"))
# WHAT IT DOES: Parses TESS SPOC sector scripts and sorts newest first
# HOW IT HELPS: Attaches exact bulk download script URLs without manual typing
# QUANTITIES:
#   html_text : Raw MAST bulk download HTML page (string)
#   entries   : Descending list of SPOC dataset dictionaries (list)
# ---------------------------------------------------------------------
def parse_spoc_sectors_from_html(html_text):
    if not html_text:
        return []

    raw_matches = re.findall(r"tesscurl_sector_(\d+)_lc\.sh", str(html_text))
    sectors_seen = set()
    for m in raw_matches:
        try:
            sec_num = int(m)
        except Exception:
            continue
        # Ignore special comet or non-standard sectors above 999
        if 1 <= sec_num <= 999:
            sectors_seen.add(sec_num)

    sorted_secs = sorted(sectors_seen, reverse=True)
    entries = []
    for sec in sorted_secs:
        url = (
            "https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_"
            + str(sec)
            + "_lc.sh"
        )
        entries.append(
            {
                "id": "spoc_" + str(sec),
                "label": "TESS SPOC Sector " + str(sec),
                "sector": sec,
                "source": "SPOC",
                "url": url
            }
        )
    return entries


# ---------------------------------------------------------------------
# NAME: QLP Faint HLSP Sector Index Parser
# FORMULA: script = hlsp_qlp_tess_ffi_s{N:04d}_tess_v{V}_llc(-fits).sh
# WHAT IT DOES: Extracts QLP FITS script URLs or CAOM fallback URIs newest first
# HOW IT HELPS: Auto-discovers Sector 105+ QLP releases as MAST publishes them
# QUANTITIES:
#   html_text : Raw MAST QLP HLSP HTML page (string)
#   entries   : Descending list of QLP dataset dictionaries (list)
# ---------------------------------------------------------------------
def parse_qlp_sectors_from_html(html_text):
    if not html_text:
        return []

    txt = str(html_text)
    by_sector = {}

    # Step 1: Parse full or relative QLP FITS download script URLs
    abs_pattern = r"(https?://[^\s'\"<>]*hlsp_qlp_tess_ffi_s(\d{4})_tess_v(\d+)_llc(?:-fits)?\.sh)"
    for full_url, sec_str, ver_str in re.findall(abs_pattern, txt, re.IGNORECASE):
        try:
            sec_num = int(sec_str)
            ver_num = int(ver_str)
        except Exception:
            continue
        if not (1 <= sec_num <= 999):
            continue
        is_fits = "-fits.sh" in full_url.lower()
        prev = by_sector.get(sec_num)
        if prev is None:
            by_sector[sec_num] = (ver_num, is_fits, full_url)
        else:
            if (is_fits and not prev[1]) or (is_fits == prev[1] and ver_num > prev[0]):
                by_sector[sec_num] = (ver_num, is_fits, full_url)

    rel_pattern = r"(?<![A-Za-z0-9_./-])(hlsp_qlp_tess_ffi_s(\d{4})_tess_v(\d+)_llc(?:-fits)?\.sh)"
    for rel_name, sec_str, ver_str in re.findall(rel_pattern, txt, re.IGNORECASE):
        try:
            sec_num = int(sec_str)
            ver_num = int(ver_str)
        except Exception:
            continue
        if not (1 <= sec_num <= 999):
            continue
        if sec_num not in by_sector:
            full_url = "https://archive.stsci.edu/hlsps/qlp/download_scripts/" + rel_name
            is_fits = "-fits.sh" in rel_name.lower()
            by_sector[sec_num] = (ver_num, is_fits, full_url)

    # Step 2: Capture any sector table lines lacking explicit .sh script links
    for sec_str in re.findall(r"(?:^|[>\n])\s*\*?\s*Sector\s+(\d{1,3})\b", txt):
        try:
            sec_num = int(sec_str)
        except Exception:
            continue
        if 1 <= sec_num <= 999 and sec_num not in by_sector:
            caom_uri = "mast_caom://HLSP/QLP/" + str(sec_num)
            by_sector[sec_num] = (0, False, caom_uri)

    sorted_secs = sorted(by_sector.keys(), reverse=True)
    entries = []
    for sec in sorted_secs:
        entries.append(
            {
                "id": "qlp_" + str(sec),
                "label": "QLP Sector " + str(sec) + " (Faint HLSP)",
                "sector": sec,
                "source": "QLP",
                "url": by_sector[sec][2]
            }
        )
    return entries


# ---------------------------------------------------------------------
# NAME: TGLC Faint HLSP Sector Index Parser
# FORMULA: script = hlsp_tglc_tess_ffi_s{N:04d}_tess_v{V}_llc.sh
# WHAT IT DOES: Extracts TGLC script URLs or CAOM fallback URIs newest first
# HOW IT HELPS: Auto-discovers Sector 56+ TGLC releases as MAST publishes them
# QUANTITIES:
#   html_text : Raw MAST TGLC HLSP HTML page (string)
#   entries   : Descending list of TGLC dataset dictionaries (list)
# ---------------------------------------------------------------------
def parse_tglc_sectors_from_html(html_text):
    if not html_text:
        return []

    txt = str(html_text)
    by_sector = {}

    # Step 1: Parse full or relative TGLC download script URLs
    abs_pattern = r"(https?://[^\s'\"<>]*hlsp_tglc_tess_ffi_s(\d{4})_tess_v(\d+)_llc\.sh)"
    for full_url, sec_str, ver_str in re.findall(abs_pattern, txt, re.IGNORECASE):
        try:
            sec_num = int(sec_str)
            ver_num = int(ver_str)
        except Exception:
            continue
        if not (1 <= sec_num <= 999):
            continue
        prev = by_sector.get(sec_num)
        if prev is None or ver_num > prev[0]:
            by_sector[sec_num] = (ver_num, full_url)

    rel_pattern = r"(?<![A-Za-z0-9_./-])(hlsp_tglc_tess_ffi_s(\d{4})_tess_v(\d+)_llc\.sh)"
    for rel_name, sec_str, ver_str in re.findall(rel_pattern, txt, re.IGNORECASE):
        try:
            sec_num = int(sec_str)
            ver_num = int(ver_str)
        except Exception:
            continue
        if not (1 <= sec_num <= 999):
            continue
        if sec_num not in by_sector:
            full_url = "https://archive.stsci.edu/hlsps/tglc/download_scripts/" + rel_name
            by_sector[sec_num] = (ver_num, full_url)

    # Step 2: Attach CAOM URI for released sectors without direct .sh links
    for sec_str in re.findall(r"(?:^|[>\n])\s*\*?\s*Sector\s+(\d{1,3})\b", txt):
        try:
            sec_num = int(sec_str)
        except Exception:
            continue
        if 1 <= sec_num <= 999 and sec_num not in by_sector:
            caom_uri = "mast_caom://HLSP/TGLC/" + str(sec_num)
            by_sector[sec_num] = (0, caom_uri)

    sorted_secs = sorted(by_sector.keys(), reverse=True)
    entries = []
    for sec in sorted_secs:
        entries.append(
            {
                "id": "tglc_" + str(sec),
                "label": "TGLC Sector " + str(sec) + " (Faint HLSP)",
                "sector": sec,
                "source": "TGLC",
                "url": by_sector[sec][1]
            }
        )
    return entries


# ---------------------------------------------------------------------
# NAME: OGLE-IV EWS Season Index Parser
# FORMULA: active_year from header + archive years from {YYYY}/ews.html links
# WHAT IT DOES: Parses active OGLE-IV season and archived yearly EWS pages
# HOW IT HELPS: Auto-detects 2027+ OGLE seasons and exposes past archive tables
# QUANTITIES:
#   html_text     : Raw OGLE EWS HTML page (string)
#   fallback_year : Default integer year when header year is absent (integer)
#   entries       : Live-first descending list of OGLE season dictionaries
# ---------------------------------------------------------------------
def parse_ogle_seasons_from_html(html_text, fallback_year=None):
    if not html_text:
        return []

    txt = str(html_text)
    if fallback_year is None:
        ist_tz = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
        default_yr = int(datetime.datetime.now(ist_tz).year)
    else:
        default_yr = int(fallback_year)

    # Step 1: Detect active season year from page title or H1 header
    active_year = default_yr
    hdr_matches = re.findall(r"OGLE-IV[^\n<]*?(\d{4})\s+SEASON", txt, re.IGNORECASE)
    if len(hdr_matches) == 0:
        hdr_matches = re.findall(r"(\d{4})\s+SEASON", txt, re.IGNORECASE)
    if len(hdr_matches) > 0:
        try:
            cand_yr = int(hdr_matches[0])
            if 2011 <= cand_yr <= 2100:
                active_year = cand_yr
        except Exception:
            active_year = default_yr

    # Step 2: Parse OGLE-IV season archive links (ignore ogle2 and ogle3 links)
    archive_years = set()
    link_matches = re.findall(r"([^\s'\"<>]*?(\d{4})/ews\.html)", txt, re.IGNORECASE)
    for raw_href, yr_str in link_matches:
        low_href = raw_href.lower()
        if "/ogle2/" in low_href or "/ogle3/" in low_href:
            continue
        try:
            yr_num = int(yr_str)
        except Exception:
            continue
        if 2011 <= yr_num <= 2100 and yr_num != active_year:
            archive_years.add(yr_num)

    entries = [
        {
            "id": "ogle_live_" + str(active_year),
            "label": "OGLE-IV Active Season (" + str(active_year) + " Live)",
            "sector": active_year,
            "source": "OGLE",
            "url": OGLE_EWS_URL
        }
    ]

    sorted_years = sorted(archive_years, reverse=True)
    for yr in sorted_years:
        entries.append(
            {
                "id": "ogle_" + str(yr),
                "label": "OGLE-IV Season " + str(yr) + " (Archive)",
                "sector": yr,
                "source": "OGLE",
                "url": "https://ogle.astrouw.edu.pl/ogle4/ews/" + str(yr) + "/ews.html"
            }
        )
    return entries


def _build_seed_spoc_entries():
    entries = []
    sec = 108
    while sec >= 1:
        url = (
            "https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_"
            + str(sec)
            + "_lc.sh"
        )
        entries.append(
            {
                "id": "spoc_" + str(sec),
                "label": "TESS SPOC Sector " + str(sec),
                "sector": sec,
                "source": "SPOC",
                "url": url
            }
        )
        sec = (sec - 1)
    return entries


def _build_seed_qlp_entries():
    entries = []
    sec = 104
    while sec >= 1:
        if 74 <= sec <= 79:
            ver_tag = "v02"
        else:
            ver_tag = "v01"
        url = (
            "https://archive.stsci.edu/hlsps/qlp/download_scripts/hlsp_qlp_tess_ffi_s"
            + str(sec).zfill(4)
            + "_tess_"
            + ver_tag
            + "_llc-fits.sh"
        )
        entries.append(
            {
                "id": "qlp_" + str(sec),
                "label": "QLP Sector " + str(sec) + " (Faint HLSP)",
                "sector": sec,
                "source": "QLP",
                "url": url
            }
        )
        sec = (sec - 1)
    return entries


def _build_seed_tglc_entries():
    entries = []
    sec = 55
    while sec >= 1:
        url = (
            "https://archive.stsci.edu/hlsps/tglc/download_scripts/hlsp_tglc_tess_ffi_s"
            + str(sec).zfill(4)
            + "_tess_v1_llc.sh"
        )
        entries.append(
            {
                "id": "tglc_" + str(sec),
                "label": "TGLC Sector " + str(sec) + " (Faint HLSP)",
                "sector": sec,
                "source": "TGLC",
                "url": url
            }
        )
        sec = (sec - 1)
    return entries


def _build_seed_ogle_entries():
    entries = [
        {
            "id": "ogle_live_2026",
            "label": "OGLE-IV Active Season (2026 Live)",
            "sector": 2026,
            "source": "OGLE",
            "url": OGLE_EWS_URL
        }
    ]
    archive_years = [
        2025, 2024, 2023, 2022,
        2019, 2018, 2017, 2016, 2015, 2014, 2013, 2012, 2011
    ]
    for yr in archive_years:
        entries.append(
            {
                "id": "ogle_" + str(yr),
                "label": "OGLE-IV Season " + str(yr) + " (Archive)",
                "sector": yr,
                "source": "OGLE",
                "url": "https://ogle.astrouw.edu.pl/ogle4/ews/" + str(yr) + "/ews.html"
            }
        )
    return entries


def _build_sibling_entries(spoc_entries):
    entries = [
        {
            "id": "exofop_all_tois",
            "label": "All Live TESS TOIs (ExoFOP-TESS)",
            "sector": 0,
            "source": "ExoFOP-TESS",
            "url": EXOFOP_TOI_CSV_URL
        }
    ]
    for item in spoc_entries:
        sec_val = int(item.get("sector", 0))
        entries.append(
            {
                "id": "sibling_spoc_" + str(sec_val),
                "label": "TESS SPOC Sector " + str(sec_val) + " (TOI Targets)",
                "sector": sec_val,
                "source": "SPOC",
                "url": str(item.get("url", ""))
            }
        )
    return entries


def _build_microlensing_entries():
    return [
        {
            "id": "roman_vbbl_bench",
            "label": "Roman-Cadence Synthetic Benchmark (VBBL — local://)",
            "sector": 0,
            "source": "ROMAN",
            "url": ROMAN_BENCH_URL
        }
    ]


def _build_roman_mast_entries():
    return [
        {
            "id": "roman_mast_f146_gc",
            "label": "Roman WFI Live Bulge/GC (F146, r=30', v4 defaults)",
            "sector": 0,
            "source": "ROMAN_MAST",
            "url": ROMAN_MAST_URL,
            "defaults": {
                "ra": ROMAN_MAST_DEFAULT_RA,
                "dec": ROMAN_MAST_DEFAULT_DEC,
                "radius_arcmin": ROMAN_MAST_DEFAULT_RADIUS_ARCMIN,
                "filters": ROMAN_MAST_DEFAULT_FILTERS,
                "download_roman": True,
                "roman_max_mb": ROMAN_MAST_DEFAULT_MAX_MB,
                "roman_cache_dir": ROMAN_MAST_DEFAULT_CACHE_DIR,
                "targets": ROMAN_MAST_DEFAULT_TARGETS
            }
        }
    ]


def _build_roman_transit_entries():
    return [
        {
            "id": "roman_transit_f146_gc",
            "label": "Roman WFI Transits — GBTDS/MAST (F146, N>=100)",
            "sector": 0,
            "source": "ROMAN_TRANSIT",
            "url": ROMAN_TRANSIT_URL,
            "min_epochs": ROMAN_TRANSIT_MIN_EPOCHS,
            "cadence_minutes": ROMAN_TRANSIT_DEFAULT_CADENCE_MIN,
            "season_days": ROMAN_TRANSIT_DEFAULT_SEASON_DAYS,
            "defaults": {
                "ra": ROMAN_MAST_DEFAULT_RA,
                "dec": ROMAN_MAST_DEFAULT_DEC,
                "radius_arcmin": ROMAN_MAST_DEFAULT_RADIUS_ARCMIN,
                "filters": ROMAN_MAST_DEFAULT_FILTERS,
                "download_roman": True,
                "roman_max_mb": ROMAN_MAST_DEFAULT_MAX_MB,
                "roman_cache_dir": ROMAN_MAST_DEFAULT_CACHE_DIR,
                "targets": 15
            }
        }
    ]


def _build_candidates_entries():
    return [
        {
            "id": "saved_candidates",
            "label": "Saved Permanent Exports & ECSV/CSV Archive",
            "sector": 0,
            "source": "LOCAL",
            "url": "local://data/exports/permanent"
        }
    ]


def normalize_sync_mode(mode_val):
    if mode_val is None:
        return "all"
    raw = str(mode_val).strip().lower()
    if len(raw) == 0:
        return "all"
    if raw in SYNC_MODES:
        return raw
    return ""


def _safe_int_nonneg(raw_val):
    try:
        return max(0, int(raw_val))
    except Exception:
        return 0


def _read_json_dict_safe(file_path):
    if not file_path or not os.path.isfile(file_path):
        return {}
    try:
        f_in = open(file_path, "r", encoding="utf-8")
        obj = json.load(f_in)
        f_in.close()
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    return {}


def inspect_roman_cache_counts(cache_dir="", state_meta=None):
    clean_dir = str(cache_dir or "").strip()
    if ("\x00" in clean_dir) or ("\r" in clean_dir) or ("\n" in clean_dir):
        clean_dir = ""
    if len(clean_dir) == 0:
        clean_dir = ROMAN_MAST_DEFAULT_CACHE_DIR

    cached_visits = 0
    cached_parquets = 0
    if os.path.isdir(clean_dir):
        try:
            entries = os.listdir(clean_dir)
        except Exception:
            entries = []
        for fname in entries:
            low_f = str(fname).lower()
            if not low_f.endswith(".parquet"):
                continue
            fpath = os.path.join(clean_dir, fname)
            if not os.path.isfile(fpath):
                continue
            cached_parquets = (cached_parquets + 1)
            is_visit_cat = ("_cat.parquet" in low_f) and (
                ("_p_v" in low_f) or (re.search(r"_v\d{8,}", low_f) is not None)
            )
            if is_visit_cat:
                cached_visits = (cached_visits + 1)
    if cached_visits == 0 and cached_parquets > 0:
        cached_visits = cached_parquets

    safe_products = 0
    datasets_count = 0
    if isinstance(state_meta, dict):
        safe_products = _safe_int_nonneg(state_meta.get("roman_mast_safe_products_count", 0))
        datasets_count = _safe_int_nonneg(state_meta.get("roman_mast_datasets_count", 0))

    if safe_products == 0 and datasets_count == 0:
        parent_state_path = os.path.join(os.path.dirname(os.path.abspath(clean_dir)), "state.json")
        parent_state = _read_json_dict_safe(parent_state_path)
        if parent_state:
            safe_products = _safe_int_nonneg(parent_state.get("roman_mast_safe_products_count", 0))
            datasets_count = _safe_int_nonneg(parent_state.get("roman_mast_datasets_count", 0))

    return {
        "cache_dir": clean_dir,
        "cached_visits": cached_visits,
        "cached_parquets": cached_parquets,
        "safe_products_count": safe_products,
        "datasets_count": datasets_count
    }


def inspect_saved_candidates_counts(exports_dir=""):
    counts = {
        "total": 0,
        "ogle": 0,
        "tess": 0,
        "simulated": 0,
        "roman": 0
    }
    clean_exp = str(exports_dir or "").strip()
    if len(clean_exp) == 0:
        return counts
    perm_dir = os.path.join(clean_exp, "permanent")
    if not os.path.isdir(perm_dir):
        return counts
    for sub in ("ogle", "tess", "simulated", "roman"):
        sub_dir = os.path.join(perm_dir, sub)
        if not os.path.isdir(sub_dir):
            continue
        try:
            names = os.listdir(sub_dir)
        except Exception:
            names = []
        sub_cnt = 0
        for fname in names:
            if not str(fname).lower().endswith(".fits"):
                continue
            fpath = os.path.join(sub_dir, fname)
            if os.path.isfile(fpath) and (not os.path.islink(fpath)):
                sub_cnt = (sub_cnt + 1)
        counts[sub] = sub_cnt
        counts["total"] = (counts["total"] + sub_cnt)

    try:
        root_names = os.listdir(perm_dir)
    except Exception:
        root_names = []
    for fname in root_names:
        if not str(fname).lower().endswith(".fits"):
            continue
        fpath = os.path.join(perm_dir, fname)
        if os.path.isfile(fpath) and (not os.path.islink(fpath)):
            counts["total"] = (counts["total"] + 1)
    return counts


def _lookup_progress_total_count(raw_prog, mode_name, dataset_id):
    best_cnt = 0
    for ord_name in ("reverse", "forward"):
        key = make_progress_key(mode_name, dataset_id, ord_name)
        rec = raw_prog.get(key)
        if isinstance(rec, dict):
            cand = _safe_int_nonneg(rec.get("total_count", 0))
            if cand > best_cnt:
                best_cnt = cand
    return best_cnt


def _enrich_catalog_counts(
    catalog_obj,
    raw_prog,
    toi_total_cnt,
    ogle_live_cnt,
    ogle_active_yr,
    roman_counts,
    cand_counts
):
    prog_map = raw_prog
    if not isinstance(prog_map, dict):
        prog_map = {}
    meta_map = prog_map.get("_meta")
    if not isinstance(meta_map, dict):
        meta_map = {}

    eff_toi_cnt = _safe_int_nonneg(toi_total_cnt)
    if eff_toi_cnt == 0:
        eff_toi_cnt = _safe_int_nonneg(meta_map.get("toi_total_count", 0))

    eff_ogle_cnt = _safe_int_nonneg(ogle_live_cnt)
    if eff_ogle_cnt == 0:
        eff_ogle_cnt = _safe_int_nonneg(meta_map.get("ogle_total_count", 0))

    eff_ogle_yr = _safe_int_nonneg(ogle_active_yr)
    if eff_ogle_yr == 0:
        eff_ogle_yr = _safe_int_nonneg(meta_map.get("ogle_year", 0))

    r_info = roman_counts
    if not isinstance(r_info, dict):
        r_info = inspect_roman_cache_counts()
    r_visits = _safe_int_nonneg(r_info.get("cached_visits", 0))
    r_parquets = _safe_int_nonneg(r_info.get("cached_parquets", 0))
    r_safe = _safe_int_nonneg(r_info.get("safe_products_count", 0))
    r_ds = _safe_int_nonneg(r_info.get("datasets_count", 0))

    c_info = cand_counts
    if not isinstance(c_info, dict):
        c_info = {"total": 0, "ogle": 0, "tess": 0, "simulated": 0, "roman": 0}
    c_total = _safe_int_nonneg(c_info.get("total", 0))
    if c_total == 0:
        c_total = _lookup_progress_total_count(prog_map, "candidates", "saved_candidates")

    if r_visits > 0 and r_safe > 0:
        roman_avail = r_safe
        roman_lbl = format(r_visits, ",") + " cached visits / " + format(r_safe, ",") + " safe MAST products"
    elif r_visits > 0:
        roman_avail = r_visits
        roman_lbl = format(r_visits, ",") + " cached visits (" + format(r_parquets, ",") + " Parquet files)"
    elif r_safe > 0:
        roman_avail = r_safe
        roman_lbl = format(r_safe, ",") + " safe MAST products (live query on launch)"
    else:
        roman_avail = None
        roman_lbl = "Live MAST query on launch (0 cached visits)"

    cand_parts = []
    for k_sub, k_lbl in (("ogle", "OGLE"), ("tess", "TESS"), ("roman", "Roman"), ("simulated", "sim")):
        sub_v = _safe_int_nonneg(c_info.get(k_sub, 0))
        if sub_v > 0:
            cand_parts.append(format(sub_v, ",") + " " + k_lbl)
    if len(cand_parts) > 0:
        cand_lbl = format(c_total, ",") + " saved FITS (" + ", ".join(cand_parts) + ")"
    elif c_total > 0:
        cand_lbl = format(c_total, ",") + " saved FITS files"
    else:
        cand_lbl = "0 saved FITS files"

    out_cat = dict(catalog_obj)

    sec_out = []
    for item in catalog_obj.get("sector", []):
        if not isinstance(item, dict):
            continue
        ent = dict(item)
        ds_id = str(ent.get("id", ""))
        cnt = _lookup_progress_total_count(prog_map, "sector", ds_id)
        if cnt > 0:
            ent["available_count"] = cnt
            ent["count_label"] = format(cnt, ",") + " light curves"
        else:
            ent["available_count"] = None
            ent["count_label"] = "Counted from sector manifest on launch"
        ent["safe_targets_hint"] = "Suggested safe Targets: 15-30 (RAM < 3.50 GiB)"
        sec_out.append(ent)
    out_cat["sector"] = sec_out

    faint_out = []
    for item in catalog_obj.get("faint", []):
        if not isinstance(item, dict):
            continue
        ent = dict(item)
        ds_id = str(ent.get("id", ""))
        cnt = _lookup_progress_total_count(prog_map, "faint", ds_id)
        if cnt > 0:
            ent["available_count"] = cnt
            ent["count_label"] = format(cnt, ",") + " light curves"
        else:
            ent["available_count"] = None
            ent["count_label"] = "Counted from HLSP manifest on launch"
        ent["safe_targets_hint"] = "Suggested safe Targets: 10-25 (RAM < 3.50 GiB)"
        faint_out.append(ent)
    out_cat["faint"] = faint_out

    sib_out = []
    for item in catalog_obj.get("sibling", []):
        if not isinstance(item, dict):
            continue
        ent = dict(item)
        ds_id = str(ent.get("id", ""))
        cnt = _lookup_progress_total_count(prog_map, "sibling", ds_id)
        if ds_id == "exofop_all_tois":
            if eff_toi_cnt > 0:
                cnt = eff_toi_cnt
            if cnt > 0:
                ent["available_count"] = cnt
                ent["count_label"] = format(cnt, ",") + " TOIs"
            else:
                ent["available_count"] = None
                ent["count_label"] = "TOI count pending (click Sync Releases)"
        else:
            if cnt > 0:
                ent["available_count"] = cnt
                ent["count_label"] = format(cnt, ",") + " TOIs"
            elif eff_toi_cnt > 0:
                ent["available_count"] = eff_toi_cnt
                ent["count_label"] = "Filtered from " + format(eff_toi_cnt, ",") + " TOIs"
            else:
                ent["available_count"] = None
                ent["count_label"] = "Counted from sector TOIs on launch"
        ent["safe_targets_hint"] = "Suggested safe Targets: 10-25 (RAM < 3.50 GiB)"
        sib_out.append(ent)
    out_cat["sibling"] = sib_out

    ogle_out = []
    ogle_list = catalog_obj.get("ogle", [])
    for idx_o, item in enumerate(ogle_list):
        if not isinstance(item, dict):
            continue
        ent = dict(item)
        ds_id = str(ent.get("id", ""))
        yr_val = _safe_int_nonneg(ent.get("sector", 0))
        cnt = _lookup_progress_total_count(prog_map, "ogle", ds_id)
        is_active = (idx_o == 0) or (eff_ogle_yr > 0 and yr_val == eff_ogle_yr) or ds_id.startswith("ogle_live_")
        if is_active and eff_ogle_cnt > cnt:
            cnt = eff_ogle_cnt
        if cnt > 0:
            ent["available_count"] = cnt
            ent["count_label"] = format(cnt, ",") + " EWS events"
        elif is_active:
            ent["available_count"] = None
            ent["count_label"] = "Live EWS count pending (click Sync Releases)"
        else:
            ent["available_count"] = None
            ent["count_label"] = "Archive count loaded on launch"
        ent["safe_targets_hint"] = "Suggested safe Targets: 10-25 (emcee) or 5-10 (dynesty), RAM < 3.50 GiB"
        ogle_out.append(ent)
    out_cat["ogle"] = ogle_out

    micro_out = []
    micro_src = catalog_obj.get("microlensing", [])
    if not isinstance(micro_src, list) or len(micro_src) == 0:
        micro_src = _build_microlensing_entries()
    for item in micro_src:
        if not isinstance(item, dict):
            continue
        ent = dict(item)
        ent["available_count"] = None
        ent["count_label"] = "Synthetic (generated on demand)"
        ent["safe_targets_hint"] = "Suggested safe Targets: 5-15 (synthetic, RAM < 3.50 GiB)"
        micro_out.append(ent)
    out_cat["microlensing"] = micro_out

    roman_out = []
    roman_src = catalog_obj.get("roman_mast", [])
    if not isinstance(roman_src, list) or len(roman_src) == 0:
        roman_src = _build_roman_mast_entries()
    for item in roman_src:
        if not isinstance(item, dict):
            continue
        ent = dict(item)
        if "defaults" not in ent or not isinstance(ent.get("defaults"), dict):
            ent["defaults"] = _build_roman_mast_entries()[0]["defaults"]
        ent["available_count"] = roman_avail
        ent["count_label"] = roman_lbl
        ent["cached_visits"] = r_visits
        ent["cached_parquets"] = r_parquets
        ent["safe_products_count"] = r_safe
        ent["datasets_count"] = r_ds
        ent["safe_targets_hint"] = "Suggested safe Targets: 15-50 (bounded 130 MB cache, RAM < 3.50 GiB)"
        roman_out.append(ent)
    out_cat["roman_mast"] = roman_out

    roman_tr_out = []
    roman_tr_src = catalog_obj.get("roman_transit", [])
    if not isinstance(roman_tr_src, list) or len(roman_tr_src) == 0:
        roman_tr_src = _build_roman_transit_entries()
    for item in roman_tr_src:
        if not isinstance(item, dict):
            continue
        ent = dict(item)
        if "defaults" not in ent or not isinstance(ent.get("defaults"), dict):
            ent["defaults"] = _build_roman_transit_entries()[0]["defaults"]
        ent["min_epochs"] = ROMAN_TRANSIT_MIN_EPOCHS
        ent["cadence_minutes"] = ROMAN_TRANSIT_DEFAULT_CADENCE_MIN
        ent["season_days"] = ROMAN_TRANSIT_DEFAULT_SEASON_DAYS
        ent["available_count"] = roman_avail
        ent["count_label"] = roman_lbl + " (N_epochs >= 100 gate; offline: 3-case 72d GBTDS)"
        ent["cached_visits"] = r_visits
        ent["cached_parquets"] = r_parquets
        ent["safe_products_count"] = r_safe
        ent["datasets_count"] = r_ds
        ent["safe_targets_hint"] = "Suggested safe Targets: 3-50 (N_epochs >= 100 gate, RAM < 3.50 GiB)"
        roman_tr_out.append(ent)
    out_cat["roman_transit"] = roman_tr_out

    cand_out = []
    cand_src = catalog_obj.get("candidates", [])
    if not isinstance(cand_src, list) or len(cand_src) == 0:
        cand_src = _build_candidates_entries()
    for item in cand_src:
        if not isinstance(item, dict):
            continue
        ent = dict(item)
        ent["available_count"] = c_total
        ent["count_label"] = cand_lbl
        ent["category_counts"] = {
            "ogle": _safe_int_nonneg(c_info.get("ogle", 0)),
            "tess": _safe_int_nonneg(c_info.get("tess", 0)),
            "roman": _safe_int_nonneg(c_info.get("roman", 0)),
            "simulated": _safe_int_nonneg(c_info.get("simulated", 0)),
            "total": c_total
        }
        ent["safe_targets_hint"] = "Suggested safe Targets: 5-20 (dynesty) or 15-50 (emcee), RAM < 3.50 GiB"
        cand_out.append(ent)
    out_cat["candidates"] = cand_out

    return out_cat, roman_avail, roman_lbl, c_total, cand_lbl


def _filter_entries_by_source(entries, source_name):
    matched = []
    target_src = str(source_name).upper()
    if isinstance(entries, list):
        for item in entries:
            if isinstance(item, dict) and str(item.get("source", "")).upper() == target_src:
                matched.append(item)
    return matched


def _load_valid_cache_dict(cache_path):
    if not cache_path or not os.path.isfile(cache_path):
        return None
    try:
        f_in = open(cache_path, "r", encoding="utf-8")
        data = json.load(f_in)
        f_in.close()
    except Exception:
        return None

    if not isinstance(data, dict):
        return None
    for req_mode in ("sector", "faint", "sibling", "ogle", "microlensing"):
        if req_mode not in data or not isinstance(data[req_mode], list):
            return None
    return data


def _save_text_atomic(file_path, text_body):
    try:
        abs_path = os.path.abspath(file_path)
        parent_dir = os.path.dirname(abs_path)
        if len(parent_dir) > 0:
            os.makedirs(parent_dir, exist_ok=True)
        tmp_path = abs_path + ".tmp." + str(os.getpid())
        f_out = open(tmp_path, "w", encoding="utf-8")
        f_out.write(text_body)
        f_out.close()
        os.replace(tmp_path, abs_path)
        return True
    except Exception:
        return False


def _save_cache_atomic(cache_path, payload):
    try:
        json_text = json.dumps(payload, indent=2)
    except Exception:
        return False
    return _save_text_atomic(cache_path, json_text)


def get_ist_iso_timestamp():
    ist_tz = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    now_ist = datetime.datetime.now(ist_tz)
    return now_ist.strftime("%Y-%m-%dT%H:%M:%S+05:30")


def normalize_scan_order(order_val):
    raw = str(order_val).strip().lower()
    if raw == "forward":
        return "forward"
    return "reverse"


def make_progress_key(mode, dataset_id, order):
    clean_mode = str(mode).strip().lower()
    clean_ds = str(dataset_id).strip()
    clean_order = normalize_scan_order(order)
    return clean_mode + "|" + clean_ds + "|" + clean_order


def resolve_dataset_id(mode, sector=0, dataset_url="", dataset_source="", dataset_id=""):
    explicit = str(dataset_id).strip()
    if len(explicit) > 0:
        return explicit

    clean_mode = str(mode).strip().lower()
    clean_url = str(dataset_url).strip()
    clean_src = str(dataset_source).strip().upper()
    try:
        sec_int = max(0, int(sector))
    except Exception:
        sec_int = 0

    if clean_mode == "microlensing":
        return "roman_vbbl_bench"

    if clean_mode == "roman_mast":
        return "roman_mast_f146_gc"

    if clean_mode == "roman_transit":
        return "roman_transit_f146_gc"

    if clean_mode == "candidates":
        return "saved_candidates"

    if clean_mode == "ogle":
        yr_m = re.search(r"/(\d{4})/ews\.html", clean_url, re.IGNORECASE)
        if yr_m:
            return "ogle_" + str(int(yr_m.group(1)))
        if sec_int >= 2011:
            return "ogle_live_" + str(sec_int)
        ist_tz = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
        cur_yr = int(datetime.datetime.now(ist_tz).year)
        return "ogle_live_" + str(cur_yr)

    if clean_mode == "sibling":
        if clean_url.endswith("_lc.sh") and sec_int > 0:
            return "sibling_spoc_" + str(sec_int)
        return "exofop_all_tois"

    if clean_mode == "faint":
        low_url = clean_url.lower()
        if "tglc" in clean_src.lower() or "tglc" in low_url:
            return "tglc_" + str(sec_int)
        return "qlp_" + str(sec_int)

    return "spoc_" + str(sec_int)


def _load_scan_progress_raw(progress_path=None):
    if progress_path and len(str(progress_path).strip()) > 0:
        target = str(progress_path).strip()
    else:
        target = DEFAULT_PROGRESS_PATH
    if not os.path.isfile(target):
        return {}
    try:
        f_in = open(target, "r", encoding="utf-8")
        loaded = json.load(f_in)
        f_in.close()
        if isinstance(loaded, dict):
            return loaded
    except Exception:
        pass
    return {}


def load_scan_progress(progress_path=None):
    raw_obj = _load_scan_progress_raw(progress_path=progress_path)
    entries = {}
    for k, v in raw_obj.items():
        if str(k).startswith("_"):
            continue
        if isinstance(v, dict):
            entries[str(k)] = dict(v)
    return entries


def get_saved_next_offset(mode, dataset_id, order="reverse", progress_path=None):
    entries = load_scan_progress(progress_path=progress_path)
    key = make_progress_key(mode, dataset_id, order)
    rec = entries.get(key)
    if not isinstance(rec, dict):
        return 0
    try:
        return max(0, int(rec.get("next_offset", 0)))
    except Exception:
        return 0


def update_scan_progress_record(
    mode,
    dataset_id,
    order,
    last_offset,
    next_offset,
    latest_release_id=None,
    total_count=None,
    new_items_detected=None,
    progress_path=None
):
    if progress_path and len(str(progress_path).strip()) > 0:
        target = str(progress_path).strip()
    else:
        target = DEFAULT_PROGRESS_PATH

    raw_obj = _load_scan_progress_raw(progress_path=target)
    key = make_progress_key(mode, dataset_id, order)
    prev = raw_obj.get(key)
    if not isinstance(prev, dict):
        prev = {}

    if latest_release_id is None:
        rel_val = prev.get("latest_release_id", "")
    else:
        rel_val = latest_release_id

    if total_count is None:
        cnt_val = int(prev.get("total_count", 0))
    else:
        cnt_val = max(0, int(total_count))

    if new_items_detected is None:
        new_val = int(prev.get("new_items_detected", 0))
    else:
        new_val = max(0, int(new_items_detected))

    entry = {
        "mode": str(mode).strip().lower(),
        "dataset_id": str(dataset_id).strip(),
        "order": normalize_scan_order(order),
        "last_offset": max(0, int(last_offset)),
        "next_offset": max(0, int(next_offset)),
        "latest_release_id": rel_val,
        "total_count": cnt_val,
        "new_items_detected": new_val,
        "updated_at": get_ist_iso_timestamp()
    }
    raw_obj[key] = entry
    _save_cache_atomic(target, raw_obj)
    return entry


def _split_csv_line(line_text):
    fields = []
    buf = []
    in_quotes = False
    idx = 0
    n = len(line_text)
    while idx < n:
        ch = line_text[idx]
        if ch == '"':
            if in_quotes and (idx + 1) < n and line_text[idx + 1] == '"':
                buf.append('"')
                idx = (idx + 2)
                continue
            in_quotes = not in_quotes
        elif ch == "," and not in_quotes:
            fields.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
        idx = (idx + 1)
    fields.append("".join(buf))
    return fields


def _parse_toi_float(toi_val):
    try:
        return float(str(toi_val).strip())
    except Exception:
        return -1.0


def extract_toi_stats_from_csv(csv_text):
    if not csv_text or len(str(csv_text).strip()) == 0:
        return "", 0

    clean_lines = []
    for raw_line in str(csv_text).splitlines():
        if raw_line.startswith("#") or len(raw_line.strip()) == 0:
            continue
        clean_lines.append(raw_line)
    if len(clean_lines) < 2:
        return "", 0

    hdr_cols = _split_csv_line(clean_lines[0])
    toi_idx = -1
    tid_idx = -1
    col_i = 0
    while col_i < len(hdr_cols):
        low_col = hdr_cols[col_i].strip().lower()
        if low_col in ("toi", "toi_id") and toi_idx < 0:
            toi_idx = col_i
        elif low_col in ("tic id", "tid", "tic_id") and tid_idx < 0:
            tid_idx = col_i
        col_i = (col_i + 1)

    if toi_idx < 0:
        return "", 0

    valid_count = 0
    max_num = -1.0
    max_str = ""
    row_i = 1
    while row_i < len(clean_lines):
        cols = _split_csv_line(clean_lines[row_i])
        if toi_idx < len(cols):
            toi_s = cols[toi_idx].strip()
            tid_ok = True
            if tid_idx >= 0:
                if tid_idx >= len(cols) or not cols[tid_idx].strip().isdigit():
                    tid_ok = False
            if tid_ok and len(toi_s) > 0:
                valid_count = (valid_count + 1)
                t_num = _parse_toi_float(toi_s)
                if t_num > max_num:
                    max_num = t_num
                    max_str = toi_s
                elif len(max_str) == 0:
                    max_str = toi_s
        row_i = (row_i + 1)

    return max_str, valid_count


def refresh_exofop_toi_cache(toi_cache_path=None, timeout_sec=8, prefetched_text=None):
    if toi_cache_path and len(str(toi_cache_path).strip()) > 0:
        target_cache = str(toi_cache_path).strip()
    else:
        target_cache = DEFAULT_TOI_CACHE_PATH

    if prefetched_text is not None:
        csv_text = str(prefetched_text)
    else:
        csv_text = fetch_text_with_doh(NASA_TAP_TOI_CSV_URL, timeout_sec=timeout_sec)
        if len(csv_text.strip()) == 0:
            csv_text = fetch_text_with_doh(EXOFOP_TOI_CSV_URL, timeout_sec=timeout_sec)
    if len(csv_text.strip()) > 0:
        max_toi, total_cnt = extract_toi_stats_from_csv(csv_text)
        if total_cnt > 0:
            _save_text_atomic(target_cache, csv_text)
            return {
                "source": "live",
                "latest_release_id": max_toi,
                "total_count": total_cnt
            }

    if os.path.isfile(target_cache):
        try:
            f_in = open(target_cache, "r", encoding="utf-8", errors="replace")
            cached_txt = f_in.read()
            f_in.close()
            max_toi, total_cnt = extract_toi_stats_from_csv(cached_txt)
            if total_cnt > 0:
                return {
                    "source": "cache",
                    "latest_release_id": max_toi,
                    "total_count": total_cnt
                }
        except Exception:
            pass

    return {"source": "offline", "latest_release_id": "", "total_count": 0}


def _ogle_id_sort_key(event_id_str):
    m = re.search(r"(\d{4})-BLG-(\d+)", str(event_id_str), re.IGNORECASE)
    if m:
        return (int(m.group(1)), int(m.group(2)))
    return (0, 0)


def extract_ogle_alert_stats_from_html(html_text, fallback_year=None):
    if not html_text or len(str(html_text).strip()) == 0:
        return "", 0

    txt = str(html_text)
    ist_tz = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    if fallback_year is not None:
        default_yr = int(fallback_year)
    else:
        default_yr = int(datetime.datetime.now(ist_tz).year)

    hdr_m = re.findall(r"(\d{4})\s+SEASON", txt, re.IGNORECASE)
    active_yr = default_yr
    if len(hdr_m) > 0:
        try:
            yr_cand = int(hdr_m[0])
            if 2011 <= yr_cand <= 2100:
                active_yr = yr_cand
        except Exception:
            active_yr = default_yr

    seen_keys = set()
    best_key = (0, 0)
    best_label = ""

    for yr_s, num_s in re.findall(r"(?:OGLE-)?(\d{4})-BLG-(\d+)", txt, re.IGNORECASE):
        yr_v = int(yr_s)
        num_v = int(num_s)
        k_pair = (yr_v, num_v)
        if k_pair not in seen_keys:
            seen_keys.add(k_pair)
            if k_pair > best_key:
                best_key = k_pair
                best_label = "OGLE-" + str(yr_v) + "-BLG-" + str(num_v).zfill(len(num_s))

    for num_s in re.findall(r"blg-(\d+)\.html", txt, re.IGNORECASE):
        num_v = int(num_s)
        k_pair = (active_yr, num_v)
        if k_pair not in seen_keys:
            seen_keys.add(k_pair)
            if k_pair > best_key:
                best_key = k_pair
                best_label = "OGLE-" + str(active_yr) + "-BLG-" + str(num_v).zfill(len(num_s))

    return best_label, len(seen_keys)


# ---------------------------------------------------------------------
# NAME: Live Release Index Discoverer and Cache Manager
# FORMULA: if cache_age < ttl_hours and not force_refresh: return cache
# WHAT IT DOES: Syncs live SPOC, QLP, TGLC, and OGLE options with atomic cache
# HOW IT HELPS: Keeps UI dataset dropdowns live, valid, and resilient offline
# QUANTITIES:
#   cache_path    : Path to JSON release cache file (string)
#   force_refresh : Bypass cache TTL and re-query live indexes when True (bool)
#   ttl_hours     : Maximum cache age in hours before automatic refresh (float, h)
#   catalog_obj   : Dictionary keyed by discovery mode with attached URLs (dict)
# ---------------------------------------------------------------------
def _ensure_local_modes_in_catalog(cat_obj):
    if not isinstance(cat_obj, dict):
        return cat_obj
    out_cat = dict(cat_obj)
    if "roman_mast" not in out_cat or not isinstance(out_cat.get("roman_mast"), list) or len(out_cat.get("roman_mast")) == 0:
        out_cat["roman_mast"] = _build_roman_mast_entries()
    if "roman_transit" not in out_cat or not isinstance(out_cat.get("roman_transit"), list) or len(out_cat.get("roman_transit")) == 0:
        out_cat["roman_transit"] = _build_roman_transit_entries()
    if "candidates" not in out_cat or not isinstance(out_cat.get("candidates"), list) or len(out_cat.get("candidates")) == 0:
        out_cat["candidates"] = _build_candidates_entries()
    return out_cat


def _discover_catalog_internal(
    cache_path=None,
    force_refresh=False,
    ttl_hours=6,
    prefetched_texts=None,
    sync_mode="all",
    request_timeout_sec=8
):
    # Step 1: Resolve cache file path and return fresh cache if within TTL
    if cache_path and len(str(cache_path).strip()) > 0:
        target_cache = str(cache_path).strip()
    else:
        target_cache = DEFAULT_CACHE_PATH

    eff_mode = normalize_sync_mode(sync_mode)
    if len(eff_mode) == 0:
        eff_mode = "all"
    req_timeout = max(2, min(15, int(request_timeout_sec)))

    prev_cache = _load_valid_cache_dict(target_cache)
    if (not force_refresh) and (prev_cache is not None):
        try:
            age_sec = time.time() - os.path.getmtime(target_cache)
            ttl_sec = max(0.0, float(ttl_hours) * 3600.0)
            if age_sec < ttl_sec:
                ensured = _ensure_local_modes_in_catalog(prev_cache)
                return ensured, prev_cache, ""
        except Exception:
            pass

    if force_refresh and eff_mode in LOCAL_ONLY_MODES:
        if prev_cache is not None:
            local_cat = _ensure_local_modes_in_catalog(prev_cache)
        else:
            seed_spoc = _build_seed_spoc_entries()
            seed_faint = []
            for item in _build_seed_qlp_entries():
                seed_faint.append(item)
            for item in _build_seed_tglc_entries():
                seed_faint.append(item)
            local_cat = {
                "sector": seed_spoc,
                "faint": seed_faint,
                "sibling": _build_sibling_entries(seed_spoc),
                "ogle": _build_seed_ogle_entries(),
                "microlensing": _build_microlensing_entries(),
                "roman_mast": _build_roman_mast_entries(),
                "roman_transit": _build_roman_transit_entries(),
                "candidates": _build_candidates_entries(),
                "sync_status": "local_only",
                "updated_at_ist": get_ist_sync_timestamp()
            }
            _save_cache_atomic(target_cache, local_cat)
        return local_cat, prev_cache, ""

    used_fallback = False
    pre_map = prefetched_texts
    if not isinstance(pre_map, dict):
        pre_map = {}

    fetch_spoc = (eff_mode in ("all", "sector", "sibling"))
    fetch_faint = (eff_mode in ("all", "faint"))
    fetch_ogle = (eff_mode in ("all", "ogle"))

    # Step 2: Fetch and parse live TESS SPOC sectors (only when requested)
    spoc_entries = []
    if fetch_spoc:
        if SPOC_INDEX_URL in pre_map:
            spoc_html = str(pre_map.get(SPOC_INDEX_URL, ""))
        else:
            spoc_html = fetch_text_with_doh(SPOC_INDEX_URL, timeout_sec=req_timeout)
        spoc_entries = parse_spoc_sectors_from_html(spoc_html)
        if len(spoc_entries) == 0:
            used_fallback = True
            if prev_cache is not None and len(prev_cache.get("sector", [])) > 0:
                spoc_entries = prev_cache["sector"]
            else:
                spoc_entries = _build_seed_spoc_entries()
    else:
        if prev_cache is not None and len(prev_cache.get("sector", [])) > 0:
            spoc_entries = prev_cache["sector"]
        else:
            spoc_entries = _build_seed_spoc_entries()

    # Step 3: Fetch and parse live QLP and TGLC HLSP sectors (only when requested)
    if fetch_faint:
        if QLP_INDEX_URL in pre_map:
            qlp_html = str(pre_map.get(QLP_INDEX_URL, ""))
        else:
            qlp_html = fetch_text_with_doh(QLP_INDEX_URL, timeout_sec=req_timeout)
        qlp_entries = parse_qlp_sectors_from_html(qlp_html)
        if len(qlp_entries) == 0:
            used_fallback = True
            prev_qlp = []
            if prev_cache is not None:
                prev_qlp = _filter_entries_by_source(prev_cache.get("faint", []), "QLP")
            if len(prev_qlp) > 0:
                qlp_entries = prev_qlp
            else:
                qlp_entries = _build_seed_qlp_entries()

        if TGLC_INDEX_URL in pre_map:
            tglc_html = str(pre_map.get(TGLC_INDEX_URL, ""))
        else:
            tglc_html = fetch_text_with_doh(TGLC_INDEX_URL, timeout_sec=req_timeout)
        tglc_entries = parse_tglc_sectors_from_html(tglc_html)
        if len(tglc_entries) == 0:
            used_fallback = True
            prev_tglc = []
            if prev_cache is not None:
                prev_tglc = _filter_entries_by_source(prev_cache.get("faint", []), "TGLC")
            if len(prev_tglc) > 0:
                tglc_entries = prev_tglc
            else:
                tglc_entries = _build_seed_tglc_entries()

        faint_entries = []
        for item in qlp_entries:
            faint_entries.append(item)
        for item in tglc_entries:
            faint_entries.append(item)
    else:
        if prev_cache is not None and len(prev_cache.get("faint", [])) > 0:
            faint_entries = prev_cache["faint"]
        else:
            faint_entries = []
            for item in _build_seed_qlp_entries():
                faint_entries.append(item)
            for item in _build_seed_tglc_entries():
                faint_entries.append(item)

    # Step 4: Build sibling, microlensing, roman_mast, and candidates mode options
    if fetch_spoc or prev_cache is None or len(prev_cache.get("sibling", [])) == 0:
        sibling_entries = _build_sibling_entries(spoc_entries)
    else:
        sibling_entries = prev_cache["sibling"]
    micro_entries = _build_microlensing_entries()
    roman_entries = _build_roman_mast_entries()
    roman_transit_entries = _build_roman_transit_entries()
    cand_entries = _build_candidates_entries()

    # Step 5: Fetch and parse live OGLE-IV EWS seasons (only when requested)
    ogle_html = ""
    if fetch_ogle:
        if OGLE_EWS_URL in pre_map:
            ogle_html = str(pre_map.get(OGLE_EWS_URL, ""))
        else:
            ogle_html = fetch_text_with_doh(OGLE_EWS_URL, timeout_sec=req_timeout)
        ogle_entries = parse_ogle_seasons_from_html(ogle_html)
        if len(ogle_entries) == 0:
            used_fallback = True
            if prev_cache is not None and len(prev_cache.get("ogle", [])) > 0:
                ogle_entries = prev_cache["ogle"]
            else:
                ogle_entries = _build_seed_ogle_entries()
    else:
        if prev_cache is not None and len(prev_cache.get("ogle", [])) > 0:
            ogle_entries = prev_cache["ogle"]
        else:
            ogle_entries = _build_seed_ogle_entries()

    if used_fallback:
        sync_status = "cached_fallback"
    else:
        sync_status = "live"

    catalog_obj = {
        "sector": spoc_entries,
        "faint": faint_entries,
        "sibling": sibling_entries,
        "ogle": ogle_entries,
        "microlensing": micro_entries,
        "roman_mast": roman_entries,
        "roman_transit": roman_transit_entries,
        "candidates": cand_entries,
        "sync_status": sync_status,
        "updated_at_ist": get_ist_sync_timestamp()
    }

    # Step 6: Persist merged catalog index atomically to disk
    _save_cache_atomic(target_cache, catalog_obj)

    return catalog_obj, prev_cache, ogle_html


def discover_live_catalog_options(cache_path=None, force_refresh=False, ttl_hours=6):
    catalog_obj, _, _ = _discover_catalog_internal(
        cache_path=cache_path,
        force_refresh=force_refresh,
        ttl_hours=ttl_hours
    )
    return catalog_obj


# ---------------------------------------------------------------------
# NAME: Release Sync and Scan Offset Progress Coordinator
# FORMULA: new_release -> reset reverse next_offset = 0; unchanged -> preserve next_offset
# WHAT IT DOES: Syncs SPOC, QLP, TGLC, ExoFOP TOI, and OGLE indexes and updates scan_progress.json
# HOW IT HELPS: Prevents rescanning old targets while auto-scanning newly published releases first
# QUANTITIES:
#   cache_path     : Path to JSON release cache file (string)
#   progress_path  : Path to JSON scan progress tracking file (string)
#   toi_cache_path : Path to ExoFOP TOI CSV cache file (string)
#   force_refresh  : True to fetch live indexes (Sync Releases) (bool)
#   ttl_hours      : Cache TTL hours when force_refresh is False (float, h)
#   result_obj     : Merged catalog dict with scan_progress and new_releases_summary (dict)
# ---------------------------------------------------------------------
def sync_catalog_and_progress(
    cache_path=None,
    progress_path=None,
    toi_cache_path=None,
    force_refresh=True,
    ttl_hours=6,
    prefetched_texts=None,
    sync_mode="all",
    roman_cache_dir="",
    roman_state_meta=None,
    exports_dir="",
    request_timeout_sec=8
):
    if progress_path and len(str(progress_path).strip()) > 0:
        prog_file = str(progress_path).strip()
    else:
        prog_file = DEFAULT_PROGRESS_PATH

    if toi_cache_path and len(str(toi_cache_path).strip()) > 0:
        toi_file = str(toi_cache_path).strip()
    else:
        toi_file = DEFAULT_TOI_CACHE_PATH

    eff_mode = normalize_sync_mode(sync_mode)
    if len(eff_mode) == 0:
        eff_mode = "all"
    req_timeout = max(2, min(15, int(request_timeout_sec)))
    skipped_network = bool(force_refresh and (eff_mode in LOCAL_ONLY_MODES))

    # Step 1: Load prior progress snapshots before discovering live releases
    raw_prog = _load_scan_progress_raw(progress_path=prog_file)
    prev_meta = raw_prog.get("_meta")
    if not isinstance(prev_meta, dict):
        prev_meta = {}
    else:
        prev_meta = dict(prev_meta)

    catalog_obj, prev_cache, live_ogle_html = _discover_catalog_internal(
        cache_path=cache_path,
        force_refresh=force_refresh,
        ttl_hours=ttl_hours,
        prefetched_texts=prefetched_texts,
        sync_mode=eff_mode,
        request_timeout_sec=req_timeout
    )

    check_sector = (eff_mode in ("all", "sector"))
    check_faint = (eff_mode in ("all", "faint"))
    check_sibling = (eff_mode in ("all", "sibling"))
    check_ogle = (eff_mode in ("all", "ogle"))

    if force_refresh and check_sibling:
        pre_toi = None
        if isinstance(prefetched_texts, dict):
            if NASA_TAP_TOI_CSV_URL in prefetched_texts and len(str(prefetched_texts.get(NASA_TAP_TOI_CSV_URL, "")).strip()) > 0:
                pre_toi = prefetched_texts.get(NASA_TAP_TOI_CSV_URL, "")
            elif EXOFOP_TOI_CSV_URL in prefetched_texts:
                pre_toi = prefetched_texts.get(EXOFOP_TOI_CSV_URL, "")
        toi_stats = refresh_exofop_toi_cache(
            toi_cache_path=toi_file,
            timeout_sec=req_timeout,
            prefetched_text=pre_toi
        )
    else:
        if os.path.isfile(toi_file):
            try:
                f_t = open(toi_file, "r", encoding="utf-8", errors="replace")
                toi_txt = f_t.read()
                f_t.close()
                t_max, t_cnt = extract_toi_stats_from_csv(toi_txt)
                toi_stats = {"source": "cache", "latest_release_id": t_max, "total_count": t_cnt}
            except Exception:
                toi_stats = {"source": "offline", "latest_release_id": "", "total_count": 0}
        else:
            toi_stats = {"source": "offline", "latest_release_id": "", "total_count": 0}

    ogle_latest_id = ""
    ogle_total_cnt = 0
    if len(live_ogle_html.strip()) > 0:
        ogle_latest_id, ogle_total_cnt = extract_ogle_alert_stats_from_html(live_ogle_html)

    now_iso = get_ist_iso_timestamp()
    mode_summaries = {}
    changed_banners = []

    # Step 2: Check SPOC sector releases (sector mode)
    spoc_entries = catalog_obj.get("sector", [])
    spoc_def_id = "spoc_108"
    spoc_new_sec = 0
    if len(spoc_entries) > 0:
        spoc_def_id = str(spoc_entries[0].get("id", "spoc_0"))
        spoc_new_sec = int(spoc_entries[0].get("sector", 0))

    prev_spoc_sec = int(prev_meta.get("sector_latest_id", 0))
    if prev_spoc_sec <= 0 and prev_cache is not None and len(prev_cache.get("sector", [])) > 0:
        prev_spoc_sec = int(prev_cache["sector"][0].get("sector", 0))
    if prev_spoc_sec <= 0:
        for pk, pv in raw_prog.items():
            if str(pk).startswith("sector|") and isinstance(pv, dict):
                try:
                    cand_s = int(pv.get("latest_release_id", 0))
                except Exception:
                    cand_s = 0
                if cand_s > prev_spoc_sec:
                    prev_spoc_sec = cand_s

    spoc_key = make_progress_key("sector", spoc_def_id, "reverse")
    spoc_fwd_key = make_progress_key("sector", spoc_def_id, "forward")
    spoc_prev_rec = raw_prog.get(spoc_key)
    if not isinstance(spoc_prev_rec, dict):
        spoc_prev_rec = {}

    if check_sector and prev_spoc_sec > 0 and spoc_new_sec > prev_spoc_sec:
        spoc_delta = (spoc_new_sec - prev_spoc_sec)
        raw_prog[spoc_key] = {
            "mode": "sector",
            "dataset_id": spoc_def_id,
            "order": "reverse",
            "last_offset": 0,
            "next_offset": 0,
            "latest_release_id": spoc_new_sec,
            "total_count": int(spoc_prev_rec.get("total_count", 0)),
            "new_items_detected": spoc_delta,
            "updated_at": now_iso
        }
        raw_prog[spoc_fwd_key] = {
            "mode": "sector",
            "dataset_id": spoc_def_id,
            "order": "forward",
            "last_offset": 0,
            "next_offset": 0,
            "latest_release_id": spoc_new_sec,
            "total_count": 0,
            "new_items_detected": spoc_delta,
            "updated_at": now_iso
        }
        spoc_msg = "New SPOC Sector " + str(spoc_new_sec) + " found — offset reset to 0"
        changed_banners.append(spoc_msg)
        mode_summaries["sector"] = {
            "changed": True,
            "synced": True,
            "default_dataset_id": spoc_def_id,
            "latest_release_id": spoc_new_sec,
            "previous_release_id": prev_spoc_sec,
            "total_count": int(spoc_prev_rec.get("total_count", 0)),
            "new_items_detected": spoc_delta,
            "offset_reset": True,
            "next_offset": 0,
            "message": spoc_msg
        }
    else:
        kept_off = max(0, int(spoc_prev_rec.get("next_offset", 0)))
        if check_sector and (spoc_key not in raw_prog or spoc_prev_rec.get("latest_release_id") != spoc_new_sec):
            raw_prog[spoc_key] = {
                "mode": "sector",
                "dataset_id": spoc_def_id,
                "order": "reverse",
                "last_offset": max(0, int(spoc_prev_rec.get("last_offset", 0))),
                "next_offset": kept_off,
                "latest_release_id": spoc_new_sec,
                "total_count": int(spoc_prev_rec.get("total_count", 0)),
                "new_items_detected": 0,
                "updated_at": now_iso
            }
        spoc_msg = "Sector " + str(spoc_new_sec) + " unchanged — resuming at offset " + str(kept_off)
        mode_summaries["sector"] = {
            "changed": False,
            "synced": bool(check_sector),
            "default_dataset_id": spoc_def_id,
            "latest_release_id": spoc_new_sec,
            "previous_release_id": spoc_new_sec,
            "total_count": int(spoc_prev_rec.get("total_count", 0)),
            "new_items_detected": 0,
            "offset_reset": False,
            "next_offset": kept_off,
            "message": spoc_msg
        }

    # Step 3: Check Faint HLSP sector releases (QLP / TGLC)
    faint_entries = catalog_obj.get("faint", [])
    qlp_entries = _filter_entries_by_source(faint_entries, "QLP")
    tglc_entries = _filter_entries_by_source(faint_entries, "TGLC")
    qlp_new_sec = 0
    if len(qlp_entries) > 0:
        qlp_new_sec = int(qlp_entries[0].get("sector", 0))
    tglc_new_sec = 0
    if len(tglc_entries) > 0:
        tglc_new_sec = int(tglc_entries[0].get("sector", 0))

    faint_def_id = "qlp_104"
    faint_new_sec = 0
    if len(faint_entries) > 0:
        faint_def_id = str(faint_entries[0].get("id", "qlp_0"))
        faint_new_sec = int(faint_entries[0].get("sector", 0))
    if tglc_new_sec > faint_new_sec and len(tglc_entries) > 0:
        faint_new_sec = tglc_new_sec
        faint_def_id = str(tglc_entries[0].get("id", faint_def_id))

    prev_faint_sec = int(prev_meta.get("faint_latest_id", 0))
    if prev_faint_sec <= 0 and prev_cache is not None and len(prev_cache.get("faint", [])) > 0:
        prev_faint_sec = int(prev_cache["faint"][0].get("sector", 0))
    if prev_faint_sec <= 0:
        for pk, pv in raw_prog.items():
            if str(pk).startswith("faint|") and isinstance(pv, dict):
                try:
                    cand_fs = int(pv.get("latest_release_id", 0))
                except Exception:
                    cand_fs = 0
                if cand_fs > prev_faint_sec:
                    prev_faint_sec = cand_fs

    faint_key = make_progress_key("faint", faint_def_id, "reverse")
    faint_fwd_key = make_progress_key("faint", faint_def_id, "forward")
    faint_prev_rec = raw_prog.get(faint_key)
    if not isinstance(faint_prev_rec, dict):
        faint_prev_rec = {}

    if check_faint and prev_faint_sec > 0 and faint_new_sec > prev_faint_sec:
        faint_delta = (faint_new_sec - prev_faint_sec)
        raw_prog[faint_key] = {
            "mode": "faint",
            "dataset_id": faint_def_id,
            "order": "reverse",
            "last_offset": 0,
            "next_offset": 0,
            "latest_release_id": faint_new_sec,
            "total_count": int(faint_prev_rec.get("total_count", 0)),
            "new_items_detected": faint_delta,
            "updated_at": now_iso
        }
        raw_prog[faint_fwd_key] = {
            "mode": "faint",
            "dataset_id": faint_def_id,
            "order": "forward",
            "last_offset": 0,
            "next_offset": 0,
            "latest_release_id": faint_new_sec,
            "total_count": 0,
            "new_items_detected": faint_delta,
            "updated_at": now_iso
        }
        faint_msg = "New HLSP Sector " + str(faint_new_sec) + " found — offset reset to 0"
        changed_banners.append(faint_msg)
        mode_summaries["faint"] = {
            "changed": True,
            "synced": True,
            "default_dataset_id": faint_def_id,
            "latest_release_id": faint_new_sec,
            "previous_release_id": prev_faint_sec,
            "total_count": int(faint_prev_rec.get("total_count", 0)),
            "new_items_detected": faint_delta,
            "offset_reset": True,
            "next_offset": 0,
            "message": faint_msg
        }
    else:
        kept_foff = max(0, int(faint_prev_rec.get("next_offset", 0)))
        if check_faint and (faint_key not in raw_prog or faint_prev_rec.get("latest_release_id") != faint_new_sec):
            raw_prog[faint_key] = {
                "mode": "faint",
                "dataset_id": faint_def_id,
                "order": "reverse",
                "last_offset": max(0, int(faint_prev_rec.get("last_offset", 0))),
                "next_offset": kept_foff,
                "latest_release_id": faint_new_sec,
                "total_count": int(faint_prev_rec.get("total_count", 0)),
                "new_items_detected": 0,
                "updated_at": now_iso
            }
        faint_msg = "HLSP Sector " + str(faint_new_sec) + " unchanged — resuming at offset " + str(kept_foff)
        mode_summaries["faint"] = {
            "changed": False,
            "synced": bool(check_faint),
            "default_dataset_id": faint_def_id,
            "latest_release_id": faint_new_sec,
            "previous_release_id": faint_new_sec,
            "total_count": int(faint_prev_rec.get("total_count", 0)),
            "new_items_detected": 0,
            "offset_reset": False,
            "next_offset": kept_foff,
            "message": faint_msg
        }

    # Step 4: Check ExoFOP TOI catalog updates (sibling mode)
    sib_entries = catalog_obj.get("sibling", [])
    sib_def_id = "exofop_all_tois"
    if len(sib_entries) > 0:
        sib_def_id = str(sib_entries[0].get("id", "exofop_all_tois"))

    sib_rev_key = make_progress_key("sibling", sib_def_id, "reverse")
    sib_fwd_key = make_progress_key("sibling", sib_def_id, "forward")
    sib_prev_rec = raw_prog.get(sib_rev_key)
    if not isinstance(sib_prev_rec, dict):
        sib_prev_rec = {}

    new_toi_id = str(toi_stats.get("latest_release_id", ""))
    new_toi_cnt = int(toi_stats.get("total_count", 0))
    prev_toi_id = str(prev_meta.get("toi_latest_id", ""))
    if len(prev_toi_id) == 0:
        prev_toi_id = str(sib_prev_rec.get("latest_release_id", ""))
    prev_toi_cnt = int(prev_meta.get("toi_total_count", 0))
    if prev_toi_cnt <= 0:
        prev_toi_cnt = int(sib_prev_rec.get("total_count", 0))

    toi_id_grew = (len(prev_toi_id) > 0 and _parse_toi_float(new_toi_id) > _parse_toi_float(prev_toi_id))
    toi_cnt_grew = (prev_toi_cnt > 0 and new_toi_cnt > prev_toi_cnt)
    if check_sibling and (toi_id_grew or toi_cnt_grew):
        toi_delta = max(0, new_toi_cnt - prev_toi_cnt)
        if toi_delta == 0:
            toi_delta = 1
        raw_prog[sib_rev_key] = {
            "mode": "sibling",
            "dataset_id": sib_def_id,
            "order": "reverse",
            "last_offset": max(0, int(sib_prev_rec.get("last_offset", 0))),
            "next_offset": 0,
            "latest_release_id": new_toi_id,
            "total_count": new_toi_cnt,
            "new_items_detected": toi_delta,
            "updated_at": now_iso
        }
        if sib_fwd_key in raw_prog and isinstance(raw_prog[sib_fwd_key], dict):
            raw_prog[sib_fwd_key]["latest_release_id"] = new_toi_id
            raw_prog[sib_fwd_key]["total_count"] = new_toi_cnt
            raw_prog[sib_fwd_key]["updated_at"] = now_iso
        sib_msg = str(toi_delta) + " new TOIs found — offset reset to 0"
        changed_banners.append(sib_msg)
        mode_summaries["sibling"] = {
            "changed": True,
            "synced": True,
            "default_dataset_id": sib_def_id,
            "latest_release_id": new_toi_id,
            "previous_release_id": prev_toi_id,
            "total_count": new_toi_cnt,
            "new_items_detected": toi_delta,
            "offset_reset": True,
            "next_offset": 0,
            "message": sib_msg
        }
    else:
        kept_soff = max(0, int(sib_prev_rec.get("next_offset", 0)))
        if len(new_toi_id) > 0:
            eff_toi_id = new_toi_id
        else:
            eff_toi_id = prev_toi_id
        if new_toi_cnt > 0:
            eff_toi_cnt = new_toi_cnt
        else:
            eff_toi_cnt = prev_toi_cnt
        if check_sibling:
            raw_prog[sib_rev_key] = {
                "mode": "sibling",
                "dataset_id": sib_def_id,
                "order": "reverse",
                "last_offset": max(0, int(sib_prev_rec.get("last_offset", 0))),
                "next_offset": kept_soff,
                "latest_release_id": eff_toi_id,
                "total_count": eff_toi_cnt,
                "new_items_detected": 0,
                "updated_at": now_iso
            }
        sib_msg = "TOI catalog unchanged (" + format(eff_toi_cnt, ",") + ") — resuming at offset " + str(kept_soff)
        mode_summaries["sibling"] = {
            "changed": False,
            "synced": bool(check_sibling),
            "default_dataset_id": sib_def_id,
            "latest_release_id": eff_toi_id,
            "previous_release_id": eff_toi_id,
            "total_count": eff_toi_cnt,
            "new_items_detected": 0,
            "offset_reset": False,
            "next_offset": kept_soff,
            "message": sib_msg
        }

    # Step 5: Check OGLE-IV active season alert updates (ogle mode)
    ogle_entries = catalog_obj.get("ogle", [])
    ogle_def_id = "ogle_live_2026"
    ogle_yr = 2026
    if len(ogle_entries) > 0:
        ogle_def_id = str(ogle_entries[0].get("id", "ogle_live_2026"))
        ogle_yr = int(ogle_entries[0].get("sector", 2026))

    ogle_rev_key = make_progress_key("ogle", ogle_def_id, "reverse")
    ogle_fwd_key = make_progress_key("ogle", ogle_def_id, "forward")
    ogle_prev_rec = raw_prog.get(ogle_rev_key)
    if not isinstance(ogle_prev_rec, dict):
        ogle_prev_rec = {}

    prev_ogle_yr = int(prev_meta.get("ogle_year", 0))
    if prev_ogle_yr <= 0 and prev_cache is not None and len(prev_cache.get("ogle", [])) > 0:
        prev_ogle_yr = int(prev_cache["ogle"][0].get("sector", 0))

    prev_ogle_id = str(prev_meta.get("ogle_latest_id", ""))
    if len(prev_ogle_id) == 0:
        prev_ogle_id = str(ogle_prev_rec.get("latest_release_id", ""))
    prev_ogle_cnt = int(prev_meta.get("ogle_total_count", 0))
    if prev_ogle_cnt <= 0:
        prev_ogle_cnt = int(ogle_prev_rec.get("total_count", 0))

    ogle_yr_grew = (prev_ogle_yr > 0 and ogle_yr > prev_ogle_yr)
    ogle_id_grew = (len(prev_ogle_id) > 0 and _ogle_id_sort_key(ogle_latest_id) > _ogle_id_sort_key(prev_ogle_id))
    ogle_cnt_grew = (prev_ogle_cnt > 0 and ogle_total_cnt > prev_ogle_cnt)

    if check_ogle and (ogle_yr_grew or ogle_id_grew or ogle_cnt_grew):
        ogle_delta = max(0, ogle_total_cnt - prev_ogle_cnt)
        if ogle_yr_grew:
            ogle_delta = max(1, ogle_total_cnt)
        elif ogle_delta == 0:
            ogle_delta = 1
        raw_prog[ogle_rev_key] = {
            "mode": "ogle",
            "dataset_id": ogle_def_id,
            "order": "reverse",
            "last_offset": max(0, int(ogle_prev_rec.get("last_offset", 0))),
            "next_offset": 0,
            "latest_release_id": ogle_latest_id,
            "total_count": ogle_total_cnt,
            "new_items_detected": ogle_delta,
            "updated_at": now_iso
        }
        if ogle_fwd_key in raw_prog and isinstance(raw_prog[ogle_fwd_key], dict):
            raw_prog[ogle_fwd_key]["latest_release_id"] = ogle_latest_id
            raw_prog[ogle_fwd_key]["total_count"] = ogle_total_cnt
            if ogle_yr_grew:
                raw_prog[ogle_fwd_key]["next_offset"] = 0
            raw_prog[ogle_fwd_key]["updated_at"] = now_iso
        ogle_msg = str(ogle_delta) + " new OGLE alerts found — offset reset to 0"
        changed_banners.append(ogle_msg)
        mode_summaries["ogle"] = {
            "changed": True,
            "synced": True,
            "default_dataset_id": ogle_def_id,
            "latest_release_id": ogle_latest_id,
            "previous_release_id": prev_ogle_id,
            "total_count": ogle_total_cnt,
            "new_items_detected": ogle_delta,
            "offset_reset": True,
            "next_offset": 0,
            "message": ogle_msg
        }
    else:
        kept_ooff = max(0, int(ogle_prev_rec.get("next_offset", 0)))
        if len(ogle_latest_id) > 0:
            eff_ogle_id = ogle_latest_id
        else:
            eff_ogle_id = prev_ogle_id
        if ogle_total_cnt > 0:
            eff_ogle_cnt = ogle_total_cnt
        else:
            eff_ogle_cnt = prev_ogle_cnt
        if check_ogle:
            raw_prog[ogle_rev_key] = {
                "mode": "ogle",
                "dataset_id": ogle_def_id,
                "order": "reverse",
                "last_offset": max(0, int(ogle_prev_rec.get("last_offset", 0))),
                "next_offset": kept_ooff,
                "latest_release_id": eff_ogle_id,
                "total_count": eff_ogle_cnt,
                "new_items_detected": 0,
                "updated_at": now_iso
            }
        ogle_msg = "OGLE " + str(ogle_yr) + " unchanged — resuming at offset " + str(kept_ooff)
        mode_summaries["ogle"] = {
            "changed": False,
            "synced": bool(check_ogle),
            "default_dataset_id": ogle_def_id,
            "latest_release_id": eff_ogle_id,
            "previous_release_id": eff_ogle_id,
            "total_count": eff_ogle_cnt,
            "new_items_detected": 0,
            "offset_reset": False,
            "next_offset": kept_ooff,
            "message": ogle_msg
        }

    # Step 6: Save updated release snapshot metadata (skip write on local-only checks)
    if check_sibling:
        if len(new_toi_id) > 0:
            snap_toi_id = new_toi_id
        else:
            snap_toi_id = prev_toi_id
        if new_toi_cnt > 0:
            snap_toi_cnt = new_toi_cnt
        else:
            snap_toi_cnt = prev_toi_cnt
    else:
        snap_toi_id = prev_toi_id
        snap_toi_cnt = prev_toi_cnt

    if check_ogle:
        if len(ogle_latest_id) > 0:
            snap_ogle_id = ogle_latest_id
        else:
            snap_ogle_id = prev_ogle_id
        if ogle_total_cnt > 0:
            snap_ogle_cnt = ogle_total_cnt
        else:
            snap_ogle_cnt = prev_ogle_cnt
        snap_ogle_yr = ogle_yr
    else:
        snap_ogle_id = prev_ogle_id
        snap_ogle_cnt = prev_ogle_cnt
        snap_ogle_yr = prev_ogle_yr

    if check_sector:
        snap_sec_id = spoc_new_sec
    else:
        snap_sec_id = prev_spoc_sec

    if check_faint:
        snap_faint_id = faint_new_sec
        snap_qlp_id = qlp_new_sec
        snap_tglc_id = tglc_new_sec
    else:
        snap_faint_id = prev_faint_sec
        snap_qlp_id = _safe_int_nonneg(prev_meta.get("qlp_latest_id", qlp_new_sec))
        snap_tglc_id = _safe_int_nonneg(prev_meta.get("tglc_latest_id", tglc_new_sec))

    if not skipped_network:
        raw_prog["_meta"] = {
            "sector_latest_id": snap_sec_id,
            "faint_latest_id": snap_faint_id,
            "qlp_latest_id": snap_qlp_id,
            "tglc_latest_id": snap_tglc_id,
            "toi_latest_id": snap_toi_id,
            "toi_total_count": snap_toi_cnt,
            "ogle_latest_id": snap_ogle_id,
            "ogle_total_count": snap_ogle_cnt,
            "ogle_year": snap_ogle_yr,
            "updated_at": now_iso
        }
        _save_cache_atomic(prog_file, raw_prog)

    roman_counts = inspect_roman_cache_counts(roman_cache_dir, state_meta=roman_state_meta)
    cand_counts = inspect_saved_candidates_counts(exports_dir)
    display_toi_cnt = max(_safe_int_nonneg(snap_toi_cnt), _safe_int_nonneg(new_toi_cnt))
    enriched_cat, roman_avail, roman_lbl, cand_total, cand_lbl = _enrich_catalog_counts(
        catalog_obj,
        raw_prog,
        display_toi_cnt,
        snap_ogle_cnt,
        snap_ogle_yr,
        roman_counts,
        cand_counts
    )

    if roman_avail is None:
        roman_summary_cnt = 0
    else:
        roman_summary_cnt = int(roman_avail)

    mode_summaries["microlensing"] = {
        "changed": False,
        "synced": (eff_mode in ("all", "microlensing")),
        "default_dataset_id": "roman_vbbl_bench",
        "latest_release_id": "local://MulensModel/VBBL_Roman",
        "previous_release_id": "local://MulensModel/VBBL_Roman",
        "total_count": 0,
        "new_items_detected": 0,
        "offset_reset": False,
        "next_offset": get_saved_next_offset("microlensing", "roman_vbbl_bench", "reverse", progress_path=prog_file),
        "message": "Synthetic (generated on demand) — skipped remote network calls."
    }
    mode_summaries["roman_mast"] = {
        "changed": False,
        "synced": (eff_mode in ("all", "roman_mast")),
        "default_dataset_id": "roman_mast_f146_gc",
        "latest_release_id": "F146",
        "previous_release_id": "F146",
        "total_count": roman_summary_cnt,
        "new_items_detected": 0,
        "offset_reset": False,
        "next_offset": 0,
        "message": roman_lbl + " (local cache check, no remote HTML sync)."
    }
    mode_summaries["roman_transit"] = {
        "changed": False,
        "synced": (eff_mode in ("all", "roman_transit")),
        "default_dataset_id": "roman_transit_f146_gc",
        "latest_release_id": "F146",
        "previous_release_id": "F146",
        "total_count": roman_summary_cnt,
        "new_items_detected": 0,
        "offset_reset": False,
        "next_offset": 0,
        "message": roman_lbl + " (N_epochs >= 100 gate; offline: 72d synthetic GBTDS)."
    }
    mode_summaries["candidates"] = {
        "changed": False,
        "synced": (eff_mode in ("all", "candidates")),
        "default_dataset_id": "saved_candidates",
        "latest_release_id": "local://data/exports/permanent",
        "previous_release_id": "local://data/exports/permanent",
        "total_count": cand_total,
        "new_items_detected": 0,
        "offset_reset": False,
        "next_offset": 0,
        "message": cand_lbl + " — local archive, skipped remote network calls."
    }

    clean_entries = {}
    for pk, pv in raw_prog.items():
        if not str(pk).startswith("_") and isinstance(pv, dict):
            clean_entries[str(pk)] = dict(pv)

    micro_entries = enriched_cat.get("microlensing", [])
    micro_def_id = "roman_vbbl_bench"
    if len(micro_entries) > 0:
        micro_def_id = str(micro_entries[0].get("id", "roman_vbbl_bench"))

    default_datasets = {
        "sector": spoc_def_id,
        "faint": faint_def_id,
        "sibling": sib_def_id,
        "ogle": ogle_def_id,
        "microlensing": micro_def_id,
        "roman_mast": "roman_mast_f146_gc",
        "roman_transit": "roman_transit_f146_gc",
        "candidates": "saved_candidates"
    }

    if len(changed_banners) > 0:
        banner_txt = "Synced: " + "; ".join(changed_banners)
        has_updates = True
    elif eff_mode != "all" and eff_mode in mode_summaries:
        banner_txt = "Synced: " + mode_summaries[eff_mode]["message"]
        has_updates = False
    else:
        banner_txt = "Synced: " + mode_summaries["sector"]["message"]
        has_updates = False

    out_payload = dict(enriched_cat)
    out_payload["default_datasets"] = default_datasets
    out_payload["scan_progress"] = clean_entries
    out_payload["new_releases_summary"] = {
        "has_updates": has_updates,
        "synced_mode": eff_mode,
        "skipped_network": skipped_network,
        "banner": banner_txt,
        "modes": mode_summaries,
        "toi_source": str(toi_stats.get("source", "offline")),
        "updated_at_ist": get_ist_sync_timestamp()
    }
    return out_payload
