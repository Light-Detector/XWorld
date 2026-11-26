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

SPOC_INDEX_URL = "https://archive.stsci.edu/tess/bulk_downloads/bulk_downloads_ffi-tp-lc-dv.html"
QLP_INDEX_URL = "https://archive.stsci.edu/hlsp/qlp"
TGLC_INDEX_URL = "https://archive.stsci.edu/hlsp/tglc"
OGLE_EWS_URL = "https://ogle.astrouw.edu.pl/ogle4/ews/ews.html"
EXOFOP_TOI_CSV_URL = "https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=id&output=csv"
ROMAN_BENCH_URL = "local://MulensModel/VBBL_Roman"

DOH_FALLBACK_URLS = [
    "",
    "https://1.1.1.1/dns-query",
    "https://8.8.8.8/dns-query",
]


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
def fetch_text_with_doh(url, timeout_sec=12):
    # Step 1: Normalize timeout bounds
    safe_timeout = max(2, int(timeout_sec))
    timeout_str = str(safe_timeout)
    proc_timeout = float(safe_timeout) + 5.0

    # Step 2: Execute curl -fsSL with automatic DoH fallback on exit codes 6, 7, 28
    for doh_url in DOH_FALLBACK_URLS:
        cmd = ["curl", "-fsSL"]
        if len(doh_url) > 0:
            cmd.append("--doh-url")
            cmd.append(doh_url)
        cmd.extend(["--connect-timeout", timeout_str, "--max-time", timeout_str, str(url)])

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
                return out_text

        if rc not in (6, 7, 28):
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


def _save_cache_atomic(cache_path, payload):
    try:
        abs_path = os.path.abspath(cache_path)
        cache_dir = os.path.dirname(abs_path)
        if len(cache_dir) > 0:
            os.makedirs(cache_dir, exist_ok=True)
        tmp_path = abs_path + ".tmp." + str(os.getpid())
        f_out = open(tmp_path, "w", encoding="utf-8")
        json.dump(payload, f_out, indent=2)
        f_out.close()
        os.replace(tmp_path, abs_path)
    except Exception:
        pass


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
def discover_live_catalog_options(cache_path=None, force_refresh=False, ttl_hours=6):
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
                return prev_cache
        except Exception:
            pass

    used_fallback = False

    # Step 2: Fetch and parse live TESS SPOC sectors
    spoc_html = fetch_text_with_doh(SPOC_INDEX_URL, timeout_sec=12)
    spoc_entries = parse_spoc_sectors_from_html(spoc_html)
    if len(spoc_entries) == 0:
        used_fallback = True
        if prev_cache is not None and len(prev_cache.get("sector", [])) > 0:
            spoc_entries = prev_cache["sector"]
        else:
            spoc_entries = _build_seed_spoc_entries()

    # Step 3: Fetch and parse live QLP and TGLC HLSP sectors
    qlp_html = fetch_text_with_doh(QLP_INDEX_URL, timeout_sec=12)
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

    tglc_html = fetch_text_with_doh(TGLC_INDEX_URL, timeout_sec=12)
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
    ogle_html = fetch_text_with_doh(OGLE_EWS_URL, timeout_sec=12)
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

    return catalog_obj
