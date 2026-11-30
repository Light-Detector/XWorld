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

DOH_FALLBACK_URLS = [
    "",
    "https://8.8.8.8/dns-query",
    "https://1.1.1.1/dns-query",
]

_PREFERRED_DOH_URL = ""
_LAST_WORKING_DOH_URL = ""


def _is_valid_ipv4_doh_url(doh_url):
    if doh_url is None:
        return True
    clean = str(doh_url).strip()
    if len(clean) == 0:
        return True
    if not clean.startswith("https://"):
        return False
    if "[" in clean or "]" in clean:
        return False
    host_part = clean[len("https://"):].split("/", 1)[0]
    if ":" in host_part:
        return False
    return True


def set_preferred_doh_url(doh_url):
    global _PREFERRED_DOH_URL
    if doh_url is None:
        _PREFERRED_DOH_URL = ""
        return
    clean = str(doh_url).strip()
    if _is_valid_ipv4_doh_url(clean):
        _PREFERRED_DOH_URL = clean
    else:
        _PREFERRED_DOH_URL = ""


def get_last_working_doh_url():
    return str(_LAST_WORKING_DOH_URL)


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
# NAME: Stdlib Curl Text Fetcher With DoH Fallback
# FORMULA: try system DNS -> on rc in {6,7,28} retry 1.1.1.1 and 8.8.8.8 DoH
# WHAT IT DOES: Downloads HTML index text via curl -fsSL with DNS fallback
# HOW IT HELPS: Keeps release index sync functional across roaming mobile DNS
# QUANTITIES:
#   url         : Target HTTP or HTTPS page URL (string)
#   timeout_sec : Maximum curl request timeout in seconds (integer, s)
#   out_text    : Decoded HTML text on success or empty string on failure
# ---------------------------------------------------------------------
def fetch_text_with_doh(url, timeout_sec=8):
    # Step 1: Normalize fast timeout bounds and resolver priority
    global _LAST_WORKING_DOH_URL
    safe_timeout = max(2, min(8, int(timeout_sec)))
    conn_timeout = max(2, min(5, safe_timeout))
    timeout_str = str(safe_timeout)
    conn_str = str(conn_timeout)
    proc_timeout = float(safe_timeout) + 3.0

    resolvers = []
    if len(_LAST_WORKING_DOH_URL) > 0 and _is_valid_ipv4_doh_url(_LAST_WORKING_DOH_URL):
        resolvers.append(_LAST_WORKING_DOH_URL)
    elif len(_PREFERRED_DOH_URL) > 0 and _is_valid_ipv4_doh_url(_PREFERRED_DOH_URL):
        resolvers.append(_PREFERRED_DOH_URL)
    for cand_doh in DOH_FALLBACK_URLS:
        if cand_doh not in resolvers:
            resolvers.append(cand_doh)

    # Step 2: Execute curl -4 -fsSL with automatic IPv4 DoH fallback
    t_start = time.time()
    for doh_url in resolvers:
        if len(resolvers) > 1 and (time.time() - t_start) >= 13.0:
            break
        cmd = ["curl", "-4", "-fsSL"]
        if len(doh_url) > 0:
            cmd.append("--doh-url")
            cmd.append(doh_url)
        cmd.extend(["--connect-timeout", conn_str, "--max-time", timeout_str, str(url)])

        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=proc_timeout
            )
            rc = int(proc.returncode)
        except subprocess.TimeoutExpired:
            rc = 28
            proc = None
        except OSError:
            return ""

        if proc is not None and rc == 0 and proc.stdout:
            raw_bytes = proc.stdout
            if isinstance(raw_bytes, bytes):
                out_text = raw_bytes.decode("utf-8", errors="replace")
            else:
                out_text = str(raw_bytes)
            if len(out_text.strip()) > 0:
                _LAST_WORKING_DOH_URL = doh_url
                return out_text

        if rc not in (6, 7, 28, 35, 56):
            return ""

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
            "label": "Roman-Cadence Synthetic Benchmark (VBBL)",
            "sector": 0,
            "source": "ROMAN",
            "url": ROMAN_BENCH_URL
        }
    ]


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
def _discover_catalog_internal(cache_path=None, force_refresh=False, ttl_hours=6, prefetched_texts=None):
    # Step 1: Resolve cache file path and return fresh cache if within TTL
    if cache_path and len(str(cache_path).strip()) > 0:
        target_cache = str(cache_path).strip()
    else:
        target_cache = DEFAULT_CACHE_PATH

    prev_cache = _load_valid_cache_dict(target_cache)
    if (not force_refresh) and (prev_cache is not None):
        try:
            age_sec = time.time() - os.path.getmtime(target_cache)
            ttl_sec = max(0.0, float(ttl_hours) * 3600.0)
            if age_sec < ttl_sec:
                return prev_cache, prev_cache, ""
        except Exception:
            pass

    used_fallback = False
    pre_map = prefetched_texts
    if not isinstance(pre_map, dict):
        pre_map = {}

    # Step 2: Fetch and parse live TESS SPOC sectors
    if SPOC_INDEX_URL in pre_map:
        spoc_html = str(pre_map.get(SPOC_INDEX_URL, ""))
    else:
        spoc_html = fetch_text_with_doh(SPOC_INDEX_URL, timeout_sec=8)
    spoc_entries = parse_spoc_sectors_from_html(spoc_html)
    if len(spoc_entries) == 0:
        used_fallback = True
        if prev_cache is not None and len(prev_cache.get("sector", [])) > 0:
            spoc_entries = prev_cache["sector"]
        else:
            spoc_entries = _build_seed_spoc_entries()

    # Step 3: Fetch and parse live QLP and TGLC HLSP sectors
    if QLP_INDEX_URL in pre_map:
        qlp_html = str(pre_map.get(QLP_INDEX_URL, ""))
    else:
        qlp_html = fetch_text_with_doh(QLP_INDEX_URL, timeout_sec=8)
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
        tglc_html = fetch_text_with_doh(TGLC_INDEX_URL, timeout_sec=8)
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

    # Step 4: Build sibling and microlensing mode options
    sibling_entries = _build_sibling_entries(spoc_entries)
    micro_entries = _build_microlensing_entries()

    # Step 5: Fetch and parse live OGLE-IV EWS seasons
    if OGLE_EWS_URL in pre_map:
        ogle_html = str(pre_map.get(OGLE_EWS_URL, ""))
    else:
        ogle_html = fetch_text_with_doh(OGLE_EWS_URL, timeout_sec=8)
    ogle_entries = parse_ogle_seasons_from_html(ogle_html)
    if len(ogle_entries) == 0:
        used_fallback = True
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
    prefetched_texts=None
):
    if progress_path and len(str(progress_path).strip()) > 0:
        prog_file = str(progress_path).strip()
    else:
        prog_file = DEFAULT_PROGRESS_PATH

    if toi_cache_path and len(str(toi_cache_path).strip()) > 0:
        toi_file = str(toi_cache_path).strip()
    else:
        toi_file = DEFAULT_TOI_CACHE_PATH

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
        prefetched_texts=prefetched_texts
    )

    if force_refresh:
        pre_toi = None
        if isinstance(prefetched_texts, dict):
            if NASA_TAP_TOI_CSV_URL in prefetched_texts and len(str(prefetched_texts.get(NASA_TAP_TOI_CSV_URL, "")).strip()) > 0:
                pre_toi = prefetched_texts.get(NASA_TAP_TOI_CSV_URL, "")
            elif EXOFOP_TOI_CSV_URL in prefetched_texts:
                pre_toi = prefetched_texts.get(EXOFOP_TOI_CSV_URL, "")
        toi_stats = refresh_exofop_toi_cache(
            toi_cache_path=toi_file,
            timeout_sec=8,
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

    if prev_spoc_sec > 0 and spoc_new_sec > prev_spoc_sec:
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
        if spoc_key not in raw_prog or spoc_prev_rec.get("latest_release_id") != spoc_new_sec:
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

    if prev_faint_sec > 0 and faint_new_sec > prev_faint_sec:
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
        if faint_key not in raw_prog or faint_prev_rec.get("latest_release_id") != faint_new_sec:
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
    if toi_id_grew or toi_cnt_grew:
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
        sib_msg = "TOI catalog unchanged (" + str(eff_toi_cnt) + ") — resuming at offset " + str(kept_soff)
        mode_summaries["sibling"] = {
            "changed": False,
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

    if ogle_yr_grew or ogle_id_grew or ogle_cnt_grew:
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
            "default_dataset_id": ogle_def_id,
            "latest_release_id": eff_ogle_id,
            "previous_release_id": eff_ogle_id,
            "total_count": eff_ogle_cnt,
            "new_items_detected": 0,
            "offset_reset": False,
            "next_offset": kept_ooff,
            "message": ogle_msg
        }

    # Step 6: Save updated release snapshot metadata and return unified response payload
    if len(new_toi_id) > 0:
        snap_toi_id = new_toi_id
    else:
        snap_toi_id = prev_toi_id
    if new_toi_cnt > 0:
        snap_toi_cnt = new_toi_cnt
    else:
        snap_toi_cnt = prev_toi_cnt
    if len(ogle_latest_id) > 0:
        snap_ogle_id = ogle_latest_id
    else:
        snap_ogle_id = prev_ogle_id
    if ogle_total_cnt > 0:
        snap_ogle_cnt = ogle_total_cnt
    else:
        snap_ogle_cnt = prev_ogle_cnt

    raw_prog["_meta"] = {
        "sector_latest_id": spoc_new_sec,
        "faint_latest_id": faint_new_sec,
        "qlp_latest_id": qlp_new_sec,
        "tglc_latest_id": tglc_new_sec,
        "toi_latest_id": snap_toi_id,
        "toi_total_count": snap_toi_cnt,
        "ogle_latest_id": snap_ogle_id,
        "ogle_total_count": snap_ogle_cnt,
        "ogle_year": ogle_yr,
        "updated_at": now_iso
    }
    _save_cache_atomic(prog_file, raw_prog)

    clean_entries = {}
    for pk, pv in raw_prog.items():
        if not str(pk).startswith("_") and isinstance(pv, dict):
            clean_entries[str(pk)] = dict(pv)

    micro_entries = catalog_obj.get("microlensing", [])
    micro_def_id = "roman_vbbl_bench"
    if len(micro_entries) > 0:
        micro_def_id = str(micro_entries[0].get("id", "roman_vbbl_bench"))

    default_datasets = {
        "sector": spoc_def_id,
        "faint": faint_def_id,
        "sibling": sib_def_id,
        "ogle": ogle_def_id,
        "microlensing": micro_def_id
    }

    if len(changed_banners) > 0:
        banner_txt = "Synced: " + "; ".join(changed_banners)
        has_updates = True
    else:
        banner_txt = "Synced: " + mode_summaries["sector"]["message"]
        has_updates = False

    out_payload = dict(catalog_obj)
    out_payload["default_datasets"] = default_datasets
    out_payload["scan_progress"] = clean_entries
    out_payload["new_releases_summary"] = {
        "has_updates": has_updates,
        "banner": banner_txt,
        "modes": mode_summaries,
        "toi_source": str(toi_stats.get("source", "offline")),
        "updated_at_ist": get_ist_sync_timestamp()
    }
    return out_payload
