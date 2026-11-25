# =====================================================================
# FILE: data_fetch.py
# WHAT IT IS: NASA data retrieval and TAP archive integration module
# WHAT IT DOES: Slices manifests, queries TOI catalogs, and streams FITS to RAM
# HOW IT HELPS: Acquires real telescope observations safely over mobile links
# =====================================================================

import os
import sys
import io
import json
import math
import subprocess
import urllib.parse
import astropy.io.fits as fits
import numpy as np

try:
    from xworlds import config
except ImportError:
    import config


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

    # Step 3: Execute range request with redirect follow and mobile timeouts
    cmd = [
        "curl",
        "-s",
        "-L",
        "--connect-timeout",
        "10",
        "--max-time",
        "20",
        "-r",
        range_str,
        url
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        output = proc.stdout
    except Exception as err:
        print("Failed to slice manifest via curl:", err)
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
    # Step 1: Import astroquery archive client lazily for fast daemon start
    try:
        from astroquery.ipac.nexsci.nasa_exoplanet_archive import NasaExoplanetArchive
        NasaExoplanetArchive.TIMEOUT = 10
        result_tab = NasaExoplanetArchive.query_criteria(
            table=table_name,
            select=select_str,
            where=where_str
        )
        return result_tab
    except Exception as err:
        print("NASA Archive query skipped (offline or timeout):", err)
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
# NAME: In-Memory FITS Acquisition
# FORMULA: buf_size = len(raw_bytes)
# WHAT IT DOES: Streams a remote or local FITS file into io.BytesIO RAM buffer
# HOW IT HELPS: Prevents disk wear and maintains bounded PRoot memory footprint
# QUANTITIES:
#   url_or_path : Local file path or HTTPS download link (string)
#   raw_bytes   : Binary payload of downloaded FITS file (bytes)
#   buf_size    : Payload byte length (integer)
#   stream      : In-memory BytesIO stream or None on failure
# ---------------------------------------------------------------------
def fetch_fits_to_ram(url_or_path):
    # Step 1: Read bytes from local path or HTTPS endpoint via curl -L
    if os.path.exists(url_or_path):
        f = open(url_or_path, "rb")
        raw_bytes = f.read()
        f.close()
    elif url_or_path.startswith("http://") or url_or_path.startswith("https://"):
        cmd = [
            "curl",
            "-s",
            "-L",
            "--connect-timeout",
            "10",
            "--max-time",
            "30",
            url_or_path
        ]
        try:
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            raw_bytes = proc.stdout
        except Exception as err:
            print("Failed to download FITS via curl:", err)
            raw_bytes = b""
    else:
        raw_bytes = b""

    # Step 2: Verify standard FITS header magic before wrapping in BytesIO
    buf_size = len(raw_bytes)
    if buf_size > 0 and raw_bytes.startswith(b"SIMPLE"):
        stream = io.BytesIO(raw_bytes)
    else:
        stream = None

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
    teff_obj = read_header_float(hdr0, hdr1, "TEFF", 0.0)
    rad_obj = read_header_float(hdr0, hdr1, "RAD", 0.0)
    if rad_obj <= 0.0:
        rad_obj = read_header_float(hdr0, hdr1, "RADIUS", 0.0)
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

    rstar_sun = 0.0
    if "st_rad" in row.colnames:
        rstar_sun = safe_float_cell(row["st_rad"], 0.0)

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


# ---------------------------------------------------------------------
# NAME: NASA TOI Single-Planet Catalog Query
# FORMULA: epoch_btjd = bjd_epoch - 2457000.0; dur_days = dur_hours / 24.0
# WHAT IT DOES: Fetches TESS Objects of Interest with primary orbit parameters
# HOW IT HELPS: Supplies real host stars and transit windows for sibling hunting
# QUANTITIES:
#   limit   : Maximum number of TOI rows to return (integer)
#   offline : Use vetted fallback catalog when True (boolean)
#   targets : List of TOI dictionaries with consistent TIC and orbit values
# ---------------------------------------------------------------------
def fetch_toi_target_catalog(limit=20, offline=False):
    # Step 1: Validate target limit count
    safe_limit = int(limit)
    if safe_limit <= 0:
        safe_limit = 1

    # Step 2: Query NASA Exoplanet Archive TOI table when online
    targets = []
    if not offline:
        select_limit = (safe_limit * 2)
        select_cols = (
            "top "
            + str(select_limit)
            + " tid,toi,ra,dec,pl_orbper,pl_tranmid,pl_trandurh,pl_trandep,st_teff,st_rad,tfopwg_disp"
        )
        where_clause = "tfopwg_disp='PC'"
        tab = query_exoplanet_archive("toi", select_cols, where_clause)
    else:
        tab = None

    # Step 3: Parse rows ensuring TIC ID and orbital parameters stay coupled
    if tab is not None and len(tab) > 0:
        for row in tab:
            parsed = parse_toi_archive_row(row)
            if parsed is not None:
                targets.append(parsed)

    # Step 4: Use verified fallback catalog when offline or empty
    if len(targets) == 0:
        fallback_catalog = get_verified_toi_fallback()
        targets = fallback_catalog[:safe_limit]

    return targets[:safe_limit]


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
def fetch_sector_manifest_slice(sector, offset=0, count=15, offline=False):
    # Step 1: Compute byte-range bounds to cover requested lines
    safe_sector = int(sector)
    safe_offset = max(0, int(offset))
    safe_count = max(1, int(count))

    sector_padded = str(safe_sector)
    manifest_url = (
        "https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_"
        + sector_padded
        + "_lc.sh"
    )

    if safe_offset < 250:
        start_byte = 0
        span_bytes = 63000
        slice_start_index = safe_offset
        skip_first_partial = False
    else:
        approx_bytes = (safe_offset * 185)
        start_byte = max(0, approx_bytes - 512)
        span_bytes = max(16384, (safe_count * 350))
        slice_start_index = 0
        skip_first_partial = True

    end_byte = (start_byte + span_bytes)

    # Step 2: Retrieve byte slice via curl range request when online
    if not offline:
        raw_slice = slice_manifest_range(manifest_url, start_byte, end_byte)
    else:
        raw_slice = ""

    items = []
    if len(raw_slice) > 0:
        lines = raw_slice.splitlines()
        if skip_first_partial and len(lines) > 1:
            lines = lines[1:]

        parsed_rows = []
        for line in lines:
            if "_lc.fits" in line and "https://" in line:
                tokens = line.split()
                fits_url = ""
                filename = ""
                for tok in tokens:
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

        end_idx = (slice_start_index + safe_count)
        items = parsed_rows[slice_start_index:end_idx]

    # Step 3: Return safe fallback item when offline or unreachable
    if len(items) == 0:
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

    return items


# ---------------------------------------------------------------------
# NAME: MAST Single-Star FITS URL Resolver
# FORMULA: uri = product["dataURI"]
# WHAT IT DOES: Finds one public TESS 1D light curve FITS URL for a TIC ID
# HOW IT HELPS: Streams real NASA TOI light curves into RAM for sibling search
# QUANTITIES:
#   tic_id   : Target TIC identifier string (string)
#   fits_url : Direct HTTPS download link for light curve FITS or empty string
# ---------------------------------------------------------------------
def resolve_tic_fits_url(tic_id):
    # Step 1: Extract numeric TIC identifier
    clean_id = str(tic_id).strip().replace("TIC", "").replace("_", "")
    if not clean_id.isdigit():
        return ""

    # Step 2: Query MAST observations with bounded timeout
    fits_url = ""
    try:
        from astroquery.mast import Observations
        Observations.TIMEOUT = 10
        obs = Observations.query_criteria(
            obs_collection="TESS",
            target_name=clean_id,
            dataproduct_type="timeseries"
        )
        if len(obs) > 0:
            products = Observations.get_product_list(obs[:3])
            for row in products:
                fname = str(row["productFilename"])
                rights = str(row["dataRights"])
                if fname.endswith("_lc.fits") and rights == "PUBLIC":
                    data_uri = str(row["dataURI"])
                    fits_url = (
                        "https://mast.stsci.edu/api/v0.1/Download/file?uri="
                        + urllib.parse.quote(data_uri)
                    )
                    break
    except Exception as err:
        print("MAST URL resolve skipped (offline or timeout):", err)

    return fits_url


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
    # Step 1: Format ADQL query parameters cleanly
    encoded_q = urllib.parse.quote(adql_query)
    full_url = (
        endpoint_url
        + "?request=doQuery&lang=ADQL&format=json&query="
        + encoded_q
    )
    timeout_str = str(int(timeout_s))
    cmd = [
        "curl",
        "-s",
        "-L",
        "--connect-timeout",
        timeout_str,
        "--max-time",
        timeout_str,
        full_url
    ]

    # Step 2: Execute bounded curl call with bounded retries on network timeout
    attempts = max(1, int(max_retries))
    for _ in range(attempts):
        try:
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if proc.returncode == 0 and proc.stdout and len(proc.stdout.strip()) > 0:
                payload = json.loads(proc.stdout)
                if isinstance(payload, dict) and "data" in payload:
                    return payload
        except Exception:
            pass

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
    endpoint = "https://simbad.cds.unistra.fr/simbad/sim-tap/sync"

    # Step 2: Fetch remote JSON via bounded curl helper
    payload = fetch_tap_json_via_curl(endpoint, adql, timeout_s=10, max_retries=2)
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
    endpoint = "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync"

    # Step 2: Fetch remote JSON via bounded curl helper
    payload = fetch_tap_json_via_curl(endpoint, adql, timeout_s=10, max_retries=2)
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
