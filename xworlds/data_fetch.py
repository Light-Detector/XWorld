# =====================================================================
# FILE: data_fetch.py
# WHAT IT IS: NASA data retrieval and TAP archive integration module
# WHAT IT DOES: Slices manifests with curl, checks novelty, and loads FITS to RAM
# HOW IT HELPS: Fetches observations reliably on mobile connections without disk wear
# =====================================================================

import os
import sys
import io
import subprocess
import urllib.parse
import urllib.request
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

    # Step 3: Run curl with timeout and range arguments
    cmd = [
        "curl",
        "-s",
        "--connect-timeout",
        "10",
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
# NAME: NASA Exoplanet Archive TAP Novelty Check
# FORMULA: is_novel = (match_count == 0)
# WHAT IT DOES: Queries the NASA TAP service to check if the star has known planets
# HOW IT HELPS: Skips already discovered planetary systems to prioritize new discoveries
# QUANTITIES:
#   tic_id      : Target TESS Input Catalog identifier (string)
#   query       : ADQL SQL query string (string)
#   match_count : Number of confirmed records returned (integer)
#   is_novel    : True if star is not yet in the confirmed catalog (boolean)
# ---------------------------------------------------------------------
def check_nasa_tap_novelty(tic_id):
    # Step 1: Clean and format the target identifier
    clean_id = str(tic_id).strip().replace("TIC", "").replace("_", "")

    # Step 2: Create secure SSL context with certifi CA bundle if available
    ssl_context = None
    try:
        import ssl
        import certifi
        ssl_context = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ssl_context = None

    # Step 3: Initialize default count
    match_count = 0

    # Step 4: Construct ADQL query checking planetary systems table
    query_ps = "select count(pl_name) as cnt from ps where tic_id = 'TIC " + clean_id + "'"
    encoded_query = urllib.parse.quote(query_ps)
    full_url = config.NASA_TAP_URL + "?query=" + encoded_query + "&format=json"

    # Step 5: Execute HTTP request with short mobile timeout
    req = urllib.request.Request(full_url, headers={"User-Agent": "ExoHunter/2.0"})
    try:
        if ssl_context is not None:
            resp = urllib.request.urlopen(req, timeout=5, context=ssl_context)
        else:
            resp = urllib.request.urlopen(req, timeout=5)
        raw_body = resp.read().decode("utf-8")
        if '"cnt":' in raw_body:
            parts = raw_body.split('"cnt":')
            val_str = parts[1].split("}")[0].strip()
            match_count = match_count + int(val_str)
        resp.close()
    except Exception as err:
        print("TAP ps query skipped (offline or timeout):", err)

    # Step 6: If clean numeric ID, also query TESS Objects of Interest table
    if match_count == 0 and clean_id.isdigit():
        query_toi = "select count(tid) as cnt from toi where tid = " + clean_id
        encoded_toi = urllib.parse.quote(query_toi)
        full_url_toi = config.NASA_TAP_URL + "?query=" + encoded_toi + "&format=json"
        req_toi = urllib.request.Request(full_url_toi, headers={"User-Agent": "ExoHunter/2.0"})
        try:
            if ssl_context is not None:
                resp_toi = urllib.request.urlopen(req_toi, timeout=5, context=ssl_context)
            else:
                resp_toi = urllib.request.urlopen(req_toi, timeout=5)
            raw_body_toi = resp_toi.read().decode("utf-8")
            if '"cnt":' in raw_body_toi:
                parts_toi = raw_body_toi.split('"cnt":')
                val_str_toi = parts_toi[1].split("}")[0].strip()
                match_count = match_count + int(val_str_toi)
            resp_toi.close()
        except Exception as err_toi:
            print("TAP toi query skipped (offline or timeout):", err_toi)

    # Step 7: Check if any confirmed planets or TOIs exist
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
        # Step 2: Download remote FITS file via curl
        cmd = ["curl", "-s", "--connect-timeout", "10", url_or_path]
        try:
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            raw_bytes = proc.stdout
        except Exception as err:
            print("Failed to download FITS via curl:", err)
            raw_bytes = b""
    else:
        raw_bytes = b""

    # Step 3: Wrap bytes into io.BytesIO
    buf_size = len(raw_bytes)
    if buf_size > 0:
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
