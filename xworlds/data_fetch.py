# =====================================================================
# FILE: data_fetch.py
# WHAT IT IS: NASA data retrieval and TAP archive integration module
# WHAT IT DOES: Slices manifests with curl, checks novelty, and loads FITS to RAM
# HOW IT HELPS: Fetches observations reliably on mobile connections without disk wear
# =====================================================================

import os
import sys
import io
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
# WHAT IT DOES: Downloads a specific byte slice of a remote manifest file using curl
# HOW IT HELPS: Avoids downloading multi-megabyte sector files over mobile networks
# QUANTITIES:
#   url        : Target manifest URL (string)
#   start_byte : Starting byte position (integer)
#   end_byte   : Ending byte position (integer)
#   span       : Number of bytes requested (integer)
#   output     : Downloaded manifest chunk text (string)
# ---------------------------------------------------------------------
def slice_manifest_range(url, start_byte, end_byte):
    # Step 1: Compute the byte span for logging and verification
    span = (end_byte - start_byte) + 1
    if span <= 0:
        print("Invalid byte range specified")
        return ""

    # Step 2: Format the range argument string for curl
    range_str = str(start_byte) + "-" + str(end_byte)

    # Step 3: Run curl with timeout, redirect follow, and range arguments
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
# FORMULA: row_count = len(result_table)
# WHAT IT DOES: Queries NASA Exoplanet Archive tables via astroquery API
# HOW IT HELPS: Centralizes archive access and avoids duplicate query logic
# QUANTITIES:
#   table_name : Archive table identifier such as "ps" or "toi" (string)
#   select_str : Comma-separated SQL column list (string)
#   where_str  : ADQL filter condition (string)
#   result_tab : Astropy Table returned by archive or None
# ---------------------------------------------------------------------
def query_exoplanet_archive(table_name, select_str, where_str):
    # Step 1: Import astroquery archive client lazily for worker startup speed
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
# WHAT IT DOES: Queries the NASA Archive to check if the star has known planets
# HOW IT HELPS: Skips already discovered planetary systems to prioritize new discoveries
# QUANTITIES:
#   tic_id      : Target TESS Input Catalog identifier (string)
#   match_count : Number of confirmed or TOI records returned (integer)
#   is_novel    : True if star is not yet in the confirmed catalog (boolean)
# ---------------------------------------------------------------------
def check_nasa_tap_novelty(tic_id):
    # Step 1: Clean and format the target identifier
    clean_id = str(tic_id).strip().replace("TIC", "").replace("_", "")
    match_count = 0

    # Step 2: Check confirmed planetary systems table
    if clean_id.isdigit():
        where_ps = "tic_id = 'TIC " + clean_id + "'"
        tab_ps = query_exoplanet_archive("ps", "pl_name", where_ps)
        if tab_ps is not None:
            match_count = (match_count + len(tab_ps))

    # Step 3: Check TESS Objects of Interest table if still novel
    if match_count == 0 and clean_id.isdigit():
        where_toi = "tid = " + clean_id
        tab_toi = query_exoplanet_archive("toi", "tid", where_toi)
        if tab_toi is not None:
            match_count = (match_count + len(tab_toi))

    # Step 4: Determine novelty flag
    if match_count > 0:
        is_novel = False
    else:
        is_novel = True

    return is_novel


# ---------------------------------------------------------------------
# NAME: In-Memory FITS Acquisition
# FORMULA: buf_size = len(raw_bytes)
# WHAT IT DOES: Loads a FITS light curve into an io.BytesIO stream in RAM
# HOW IT HELPS: Avoids flash storage wear in PRoot and keeps RAM usage strictly bounded
# QUANTITIES:
#   url_or_path : Source location of the FITS file (string)
#   raw_bytes   : Binary content of the FITS file (bytes)
#   buf_size    : Length of binary buffer in bytes (integer)
#   stream      : Memory stream containing FITS data (io.BytesIO)
# ---------------------------------------------------------------------
def fetch_fits_to_ram(url_or_path):
    # Step 1: Check if input is a local file
    if os.path.exists(url_or_path):
        f = open(url_or_path, "rb")
        raw_bytes = f.read()
        f.close()
    elif url_or_path.startswith("http://") or url_or_path.startswith("https://"):
        # Step 2: Download remote FITS file via curl with redirect support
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

    # Step 3: Verify FITS header signature and wrap bytes into io.BytesIO
    buf_size = len(raw_bytes)
    if buf_size > 0 and raw_bytes.startswith(b"SIMPLE"):
        stream = io.BytesIO(raw_bytes)
    else:
        stream = None

    return stream


# ---------------------------------------------------------------------
# NAME: FITS Light Curve In-Memory Reader
# FORMULA: time_len = len(time_array)
# WHAT IT DOES: Reads time, flux, and error arrays directly from an in-memory stream
# HOW IT HELPS: Parses NASA HLSP light curves without leaving temporary files on disk
# QUANTITIES:
#   stream : In-memory byte stream of the FITS file (io.BytesIO)
#   t      : Time values array (NumPy 1D array of float64, days)
#   f      : Flux values array (NumPy 1D array of float64, e-/s)
#   err    : Flux uncertainty array (NumPy 1D array of float64, e-/s)
# ---------------------------------------------------------------------
def read_fits_light_curve(stream):
    # Step 1: Verify valid stream
    if stream is None:
        return None, None, None

    # Step 2: Open FITS HDU list directly from RAM
    stream.seek(0)
    hdulist = fits.open(stream)

    # Step 3: Extract light curve table (HDU 1 for standard Kepler/TESS HLSP)
    data_table = hdulist[1].data
    hdulist.close()

    # Step 4: Extract time, flux, and uncertainty columns
    t_col = None
    f_col = None
    e_col = None

    col_names = data_table.columns.names
    for name in col_names:
        upper_name = name.upper()
        if upper_name == "TIME":
            t_col = data_table[name]
        elif upper_name in ("PDCSAP_FLUX", "SAP_FLUX", "FLUX"):
            if f_col is None:
                f_col = data_table[name]
        elif upper_name in ("PDCSAP_FLUX_ERR", "SAP_FLUX_ERR", "FLUX_ERR"):
            if e_col is None:
                e_col = data_table[name]

    # Fallback default arrays if columns missing
    if t_col is None or f_col is None:
        return None, None, None

    # Step 5: Convert to clean 1D float arrays and filter NaNs
    t = np.array(t_col, dtype=np.float64)
    f = np.array(f_col, dtype=np.float64)
    if e_col is not None:
        err = np.array(e_col, dtype=np.float64)
    else:
        err = np.full_like(f, 0.001, dtype=np.float64)

    valid_mask = (~np.isnan(t)) & (~np.isnan(f)) & (f > 0.0)
    t = t[valid_mask]
    f = f[valid_mask]
    err = err[valid_mask]

    return t, f, err


# ---------------------------------------------------------------------
# NAME: Table Numeric Value Unpacker
# FORMULA: val = float(raw_cell) if valid else default_val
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
# NAME: NASA TOI Single-Planet Catalog Query
# FORMULA: epoch_btjd = bjd_epoch - 2457000.0; dur_days = dur_hours / 24.0
# WHAT IT DOES: Fetches TESS Objects of Interest with primary orbit parameters
# HOW IT HELPS: Supplies real host stars and transit windows for sibling hunting
# QUANTITIES:
#   limit       : Maximum number of TOI rows to return (integer)
#   targets     : List of TOI dictionaries with period, epoch, duration (list)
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
            + " tid,toi,pl_orbper,pl_tranmid,pl_trandurh,pl_trandep,ra,dec,tfopwg_disp"
        )
        where_clause = "tfopwg_disp='PC'"
        tab = query_exoplanet_archive("toi", select_cols, where_clause)
    else:
        tab = None

    # Step 3: Parse Astropy Table rows into standardized dictionaries
    if tab is not None and len(tab) > 0:
        for row in tab:
            tid_raw = row["tid"]
            if tid_raw is None or np.ma.is_masked(tid_raw):
                continue

            period_val = safe_float_cell(row["pl_orbper"], -1.0)
            mid_val = safe_float_cell(row["pl_tranmid"], -1.0)
            durh_val = safe_float_cell(row["pl_trandurh"], -1.0)
            if period_val <= config.TOLERANCE_ZERO or durh_val <= config.TOLERANCE_ZERO or mid_val < 0.0:
                continue

            # Convert BJD epoch to TESS BTJD when full BJD is returned
            if mid_val > 2400000.0:
                epoch_btjd = (mid_val - 2457000.0)
            else:
                epoch_btjd = mid_val

            # Convert duration in hours to days and depth in ppm to fraction
            dur_days = (durh_val / 24.0)
            dep_ppm = safe_float_cell(row["pl_trandep"], 1000.0)
            dep_frac = (dep_ppm / 1000000.0)
            ra_deg = safe_float_cell(row["ra"], 0.0)
            dec_deg = safe_float_cell(row["dec"], 0.0)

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
                "disposition": str(row["tfopwg_disp"]),
                "source": "nasa_archive"
            }
            targets.append(entry)

    # Step 4: Use vetted fallback catalog when offline or empty
    if len(targets) == 0:
        fallback_catalog = [
            {
                "tic_id": "TIC_260128333",
                "tid": 260128333,
                "toi": "1233.01",
                "period": 14.1755,
                "epoch": 1574.273,
                "duration": 0.145,
                "depth": 0.0012,
                "ra": 186.574,
                "dec": -51.363,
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
                "disposition": "CP",
                "source": "offline_fallback"
            }
        ]
        targets = fallback_catalog[:safe_limit]

    return targets[:safe_limit]


# ---------------------------------------------------------------------
# NAME: MAST Sector Manifest Byte-Range Slicer
# FORMULA: start_byte = max(0, (offset * 180) - 512)
# WHAT IT DOES: Fetches a bounded slice of a TESS sector curl manifest
# HOW IT HELPS: Selects unvetted star FITS URLs without downloading whole manifests
# QUANTITIES:
#   sector : TESS sector integer number (integer)
#   offset : Target row offset inside sector manifest (integer)
#   count  : Number of target entries to extract (integer)
#   items  : List of dictionaries containing tic_id and MAST URL (list)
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

    # Step 2: Retrieve byte slice using curl range request when online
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
# HOW IT HELPS: Enables targeted in-memory streaming of known TOIs for sibling search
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
