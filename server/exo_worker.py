# =====================================================================
# FILE: exo_worker.py
# WHAT IT IS: Dual-mode exoplanet discovery and vetting worker process
# WHAT IT DOES: Scans TOI siblings, MAST sectors, and Roman microlensing alerts
# HOW IT HELPS: Runs transit and lensing science cleanly under bounded mobile RAM
# =====================================================================

import os
import sys
import gc
import csv
import math
import re
import json
import time
import shutil
import resource
import datetime
import argparse
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from xworlds import config, data_fetch, transit_math, microlensing_math, microlensing_physics, export_tools, vetting, catalog_index


# ---------------------------------------------------------------------
# NAME: Indian Standard Time Formatter
# FORMULA: ist_now = utc_now + timedelta(hours=5, minutes=30)
# WHAT IT DOES: Builds IST timestamp strings in ISO and display clock formats
# HOW IT HELPS: Keeps state.json timestamps uniform across scan updates
# QUANTITIES:
#   iso_str : Full ISO-8601 IST string with +05:30 offset (string)
#   hms_str : Short HH:MM:SS IST clock string (string)
# ---------------------------------------------------------------------
def get_ist_timestamps():
    # Step 1: Build UTC+05:30 timezone offset
    ist_tz = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    now_ist = datetime.datetime.now(ist_tz)

    # Step 2: Format display clock and ISO-8601 timestamp strings
    hms_str = now_ist.strftime("%H:%M:%S IST")
    iso_str = now_ist.strftime("%Y-%m-%dT%H:%M:%S+05:30")

    return iso_str, hms_str


# ---------------------------------------------------------------------
# NAME: Output Directory Paths Builder
# FORMULA: paths["exports_dir"] = os.path.join(root_dir, "exports")
# WHAT IT DOES: Resolves catalog, log, state, and export artifact file paths
# HOW IT HELPS: Keeps worker runs modular and isolates automated test outputs
# QUANTITIES:
#   output_dir : Optional base directory override or empty string (string)
#   paths      : Dictionary of resolved output file paths (dict)
# ---------------------------------------------------------------------
def build_output_paths(output_dir):
    # Step 1: Select config DATA_DIR or explicit custom directory
    if output_dir and len(str(output_dir).strip()) > 0:
        data_root = os.path.abspath(str(output_dir).strip())
        exports_root = os.path.join(data_root, "exports")
        paths = {
            "data_dir": data_root,
            "exports_dir": exports_root,
            "candidates_csv": os.path.join(data_root, "candidates.csv"),
            "candidates_ecsv": os.path.join(data_root, "candidates_scientific.ecsv"),
            "state_json": os.path.join(data_root, "state.json"),
            "log_file": os.path.join(data_root, "pipeline.log"),
        }
    else:
        paths = {
            "data_dir": config.DATA_DIR,
            "exports_dir": config.EXPORTS_DIR,
            "candidates_csv": config.CANDIDATES_CSV,
            "candidates_ecsv": config.CANDIDATES_ECSV,
            "state_json": config.STATE_JSON,
            "log_file": config.LOG_FILE,
        }

    # Step 2: Create output and export tier directories safely
    paths["permanent_dir"] = os.path.join(paths["exports_dir"], "permanent")
    paths["permanent_ogle_dir"] = os.path.join(paths["permanent_dir"], "ogle")
    paths["permanent_tess_dir"] = os.path.join(paths["permanent_dir"], "tess")
    paths["permanent_roman_dir"] = os.path.join(paths["permanent_dir"], "roman")
    paths["permanent_simulated_dir"] = os.path.join(paths["permanent_dir"], "simulated")
    paths["temp_dir"] = os.path.join(paths["exports_dir"], "temp")
    paths["microlensing_meta_json"] = os.path.join(paths["data_dir"], "microlensing_meta.json")
    os.makedirs(paths["data_dir"], exist_ok=True)
    os.makedirs(paths["exports_dir"], exist_ok=True)
    os.makedirs(paths["permanent_dir"], exist_ok=True)
    os.makedirs(paths["permanent_ogle_dir"], exist_ok=True)
    os.makedirs(paths["permanent_tess_dir"], exist_ok=True)
    os.makedirs(paths["permanent_roman_dir"], exist_ok=True)
    os.makedirs(paths["permanent_simulated_dir"], exist_ok=True)
    os.makedirs(paths["temp_dir"], exist_ok=True)

    return paths


# ---------------------------------------------------------------------
# NAME: Worker Pipeline Event Logger
# FORMULA: line = "[" + hms_str + "] " + message
# WHAT IT DOES: Appends timestamped IST messages to stdout and pipeline.log
# HOW IT HELPS: Streams real-time scan diagnostics to the web dashboard
# QUANTITIES:
#   log_path : Path to persistent pipeline log file (string)
#   message  : Status text to record (string)
# ---------------------------------------------------------------------
def log_worker_event(log_path, message):
    # Step 1: Prefix message with IST clock timestamp
    _, hms_str = get_ist_timestamps()
    formatted_line = "[" + hms_str + "] " + str(message)

    # Step 2: Print to console and write to disk log
    print(formatted_line, flush=True)
    try:
        f_log = open(log_path, "a", encoding="utf-8")
        f_log.write(formatted_line + "\n")
        f_log.close()
    except Exception:
        pass


# ---------------------------------------------------------------------
# NAME: Pipeline Runtime State Serialization
# FORMULA: state_dict = {"status": status, "candidates_count": count, ...}
# WHAT IT DOES: Saves worker status, active PID, mode, and exact count to JSON
# HOW IT HELPS: Synchronizes live controls, MAST URLs, and counts in web UI
# QUANTITIES:
#   status         : Active state string ("idle", "running") (string)
#   current_target : Target star currently being scanned (string)
#   csv_path       : Path to candidates CSV for exact unique row count (string)
#   state_path     : Target state.json file path (string)
#   mode           : Discovery scan mode string (string)
#   extra_fields   : Optional dictionary of UI form and active URL metadata
# ---------------------------------------------------------------------
def update_pipeline_state(status, current_target, csv_path, state_path, mode, extra_fields=None):
    # Step 1: Load existing state dictionary if available
    if state_path:
        target_state_file = state_path
    else:
        target_state_file = config.STATE_JSON

    st = {}
    if os.path.exists(target_state_file):
        try:
            f_in = open(target_state_file, "r")
            st = json.load(f_in)
            f_in.close()
        except Exception:
            st = {}

    # Step 2: Synchronize candidates count directly from deduplicated CSV
    exact_count = export_tools.count_unique_candidates(csv_path)
    iso_ist, _ = get_ist_timestamps()

    st["project"] = config.PROJECT_NAME
    st["status"] = status
    st["mode"] = mode
    if status == "running":
        st["pid"] = os.getpid()
    else:
        st["pid"] = None

    st["current_target"] = current_target
    st["candidates_count"] = exact_count
    st["last_update"] = iso_ist
    st["last_scan"] = iso_ist
    st["base_path"] = config.BASE_DIR

    # Step 3: Merge extra UI parameter state cleanly
    if extra_fields is not None:
        for k, v in extra_fields.items():
            st[k] = v

    # Step 4: Save state.json safely
    f_out = open(target_state_file, "w")
    json.dump(st, f_out, indent=2)
    f_out.close()


# ---------------------------------------------------------------------
# NAME: Process Resident Memory Reader
# FORMULA: ram_mb = ru_maxrss / 1024.0
# WHAT IT DOES: Queries peak resident memory used by the worker in megabytes
# HOW IT HELPS: Confirms memory stays well below the 3.50 GiB PRoot ceiling
# QUANTITIES:
#   ram_mb : Peak worker resident set size in megabytes (float64, MB)
# ---------------------------------------------------------------------
def get_worker_ram_mb():
    # Step 1: Query ru_maxrss in kibibytes and convert to megabytes
    rss_kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    ram_mb = (rss_kb / 1024.0)
    return ram_mb


# ---------------------------------------------------------------------
# NAME: Physical Exoplanet Transit Light Curve Generator
# FORMULA: flux = 1.0 - transit_trapezoid + (gaussian_noise * rms)
# WHAT IT DOES: Generates a realistic synthetic light curve with transit dips
# HOW IT HELPS: Validates period recovery, detrending, and plots offline
# QUANTITIES:
#   t         : Time array spanning 27 days (NumPy 1D array of float64, d)
#   p_inj     : Injected orbital period in days (float64, d)
#   t0_inj    : Injected transit center epoch in days (float64, d)
#   depth_inj : Injected transit fractional depth (float64)
#   dur_inj   : Injected transit duration in days (float64, d)
#   noise_rms : Photometric Gaussian noise standard deviation (float64)
#   f         : Simulated observed flux array (NumPy 1D array of float64)
# ---------------------------------------------------------------------
def generate_simulated_star(p_inj, t0_inj, depth_inj, dur_inj, noise_rms):
    # Step 1: Generate 27-day observation grid at 10-minute cadence
    total_days = 27.0
    points_per_day = 144
    n_points = int(total_days * points_per_day)
    t = np.linspace(0.0, total_days, n_points)

    # Step 2: Create unit baseline flux array
    f = np.ones(n_points, dtype=np.float64)

    # Step 3: Inject realistic trapezoidal transits with ingress/egress slopes
    transit_num = np.round((t - t0_inj) / p_inj)
    phase_offset = np.abs(t - (t0_inj + (transit_num * p_inj)))
    half_dur = (dur_inj / 2.0)
    core_half = (dur_inj * 0.25)

    core_mask = (phase_offset <= core_half)
    wing_mask = (phase_offset > core_half) & (phase_offset <= half_dur)

    f[core_mask] = (1.0 - depth_inj)
    wing_span = (half_dur - core_half)
    if wing_span > config.TOLERANCE_ZERO:
        wing_frac = ((half_dur - phase_offset[wing_mask]) / wing_span)
        f[wing_mask] = (1.0 - (depth_inj * wing_frac))

    # Step 4: Add zero-mean Gaussian photometric noise
    np.random.seed(42)
    noise = np.random.normal(0.0, noise_rms, n_points)
    f = (f + noise)

    return t, f


# ---------------------------------------------------------------------
# NAME: Multi-Planet Synthetic Light Curve Generator
# FORMULA: f = 1.0 - depth_b - depth_c + noise
# WHAT IT DOES: Creates a 2-planet synthetic star to validate primary masking
# HOW IT HELPS: Tests residual companion detection when primary dip dominates
# QUANTITIES:
#   p_b       : Inner primary orbital period (float64, d)
#   t0_b      : Inner primary epoch (float64, d)
#   dur_b     : Inner primary duration (float64, d)
#   p_c       : Outer sibling orbital period (float64, d)
#   t0_c      : Outer sibling epoch (float64, d)
#   depth_c   : Outer sibling depth (float64)
#   dur_c     : Outer sibling duration (float64, d)
#   noise_rms : Photometric noise rms (float64)
#   t         : Time array (NumPy 1D array, d)
#   f         : Flux array containing both planetary signals (NumPy 1D array)
# ---------------------------------------------------------------------
def generate_simulated_two_planet_star(p_b, t0_b, dur_b, p_c, t0_c, depth_c, dur_c, noise_rms):
    # Step 1: Generate inner primary planet baseline with deeper 1.8% transit
    t, f = generate_simulated_star(p_b, t0_b, 0.018, dur_b, noise_rms)

    # Step 2: Superimpose shallower outer sibling transit
    trans_c = np.round((t - t0_c) / p_c)
    phase_c = np.abs(t - (t0_c + (trans_c * p_c)))
    half_c = (dur_c / 2.0)
    core_c = (dur_c * 0.25)

    core_mask_c = (phase_c <= core_c)
    wing_mask_c = (phase_c > core_c) & (phase_c <= half_c)
    f[core_mask_c] = (f[core_mask_c] - depth_c)

    wing_span_c = (half_c - core_c)
    if wing_span_c > config.TOLERANCE_ZERO:
        wing_frac_c = ((half_c - phase_c[wing_mask_c]) / wing_span_c)
        f[wing_mask_c] = (f[wing_mask_c] - (depth_c * wing_frac_c))

    return t, f


# ---------------------------------------------------------------------
# NAME: Centroid Timestamp Aligner
# FORMULA: best_idx = argmin(|t_orig - t_work|) when diff < 1e-6 d
# WHAT IT DOES: Maps original centroid vectors onto cleaned working timestamps
# HOW IT HELPS: Keeps photocenter checks exact after gap trimming and TOI masking
# QUANTITIES:
#   t_orig  : Original timestamp array before cleaning (NumPy 1D array, d)
#   c1_orig : Original MOM_CENTR1 array or None (NumPy 1D array, px)
#   c2_orig : Original MOM_CENTR2 array or None (NumPy 1D array, px)
#   t_work  : Cleaned and masked working timestamp array (NumPy 1D array, d)
#   c1_out  : Aligned column centroid array or None (NumPy 1D array, px)
#   c2_out  : Aligned row centroid array or None (NumPy 1D array, px)
# ---------------------------------------------------------------------
def align_centroids_to_time(t_orig, c1_orig, c2_orig, t_work):
    # Step 1: Validate centroid inputs and length parity
    if c1_orig is None or c2_orig is None:
        return None, None

    if len(t_orig) == 0 or len(t_work) == 0:
        return None, None

    if len(c1_orig) != len(t_orig) or len(c2_orig) != len(t_orig):
        return None, None

    # Step 2: Return directly when arrays already match one-to-one
    if len(t_work) == len(t_orig) and np.allclose(t_orig, t_work, atol=1e-7):
        return c1_orig, c2_orig

    # Step 3: Binary-search nearest timestamps within micro-day tolerance
    order = np.argsort(t_orig)
    t_sorted = t_orig[order]
    c1_sorted = c1_orig[order]
    c2_sorted = c2_orig[order]

    n_sorted = len(t_sorted)
    idx_right = np.searchsorted(t_sorted, t_work, side="left")
    idx_left = np.clip((idx_right - 1), 0, (n_sorted - 1))
    idx_right_clip = np.clip(idx_right, 0, (n_sorted - 1))

    diff_left = np.abs(t_work - t_sorted[idx_left])
    diff_right = np.abs(t_sorted[idx_right_clip] - t_work)
    pick_right = (diff_right <= diff_left)

    best_idx = np.where(pick_right, idx_right_clip, idx_left)
    best_diff = np.where(pick_right, diff_right, diff_left)
    matched = (best_diff < 1e-6)

    c1_out = np.full(len(t_work), np.nan, dtype=np.float64)
    c2_out = np.full(len(t_work), np.nan, dtype=np.float64)
    c1_out[matched] = c1_sorted[best_idx[matched]]
    c2_out[matched] = c2_sorted[best_idx[matched]]

    return c1_out, c2_out


# ---------------------------------------------------------------------
# NAME: Gap-Preserving Segmented Median Trend Builder
# FORMULA: trend_seg = compute_median_trend(t_seg, f_seg, window_days)
# WHAT IT DOES: Recomputes running median trend strictly inside orbit boundaries
# HOW IT HELPS: Prevents median smoothing across downlink gaps after TOI masking
# QUANTITIES:
#   t_work      : Masked time array in days (NumPy 1D array of float64, d)
#   f_work      : Per-orbit normalized flux array (NumPy 1D array of float64)
#   gap_mids    : Pre-mask downlink gap midpoint epochs (list of float, d)
#   window_days : Sliding median boxcar window width (float64, d)
#   trend_out   : Combined continuous baseline trend array (NumPy 1D array)
# ---------------------------------------------------------------------
def recompute_segmented_trend(t_work, f_work, gap_mids, window_days=0.50):
    # Step 1: Compute unified median trend directly when no downlink gaps exist
    n = len(t_work)
    if n == 0:
        return np.array([], dtype=np.float64)

    if len(gap_mids) == 0:
        trend_single = transit_math.compute_median_trend(t_work, f_work, window_days)
        return trend_single

    # Step 2: Partition flux at preserved downlink midpoints and detrend each segment
    trend_out = np.ones(n, dtype=np.float64)
    boundaries = [0]
    for mid_t in gap_mids:
        split_idx = int(np.searchsorted(t_work, mid_t, side="left"))
        if split_idx > boundaries[-1] and split_idx < n:
            boundaries.append(split_idx)
    boundaries.append(n)

    for seg_i in range(len(boundaries) - 1):
        idx_a = boundaries[seg_i]
        idx_b = boundaries[seg_i + 1]
        if idx_b <= idx_a:
            continue
        seg_trend = transit_math.compute_median_trend(
            t_work[idx_a:idx_b],
            f_work[idx_a:idx_b],
            window_days
        )
        trend_out[idx_a:idx_b] = seg_trend

    return trend_out


# ---------------------------------------------------------------------
# NAME: Batch Shared-Epoch Monotransit Reclassifier
# FORMULA: if |epoch_a - epoch_b| <= 1.0 d: decision = "rejected_instrumental"
# WHAT IT DOES: Demotes prior sector monotransit matching a batch glitch epoch
# HOW IT HELPS: Blocks Camera 1 scattered-light flares appearing across stars
# QUANTITIES:
#   rec          : Prior monotransit metadata dictionary (dict)
#   output_paths : Resolved output directory paths dictionary (dict)
#   log_path     : Worker pipeline log file path (string)
#   epoch_diff_d : Time separation between matching monotransits (float, d)
# ---------------------------------------------------------------------
def is_candidate_export_decision(decision):
    """Return True when disposition writes disk PNG and FITS files."""
    return str(decision or "").strip() in config.CANDIDATE_EXPORT_DECISIONS


def is_permanent_export_decision(decision):
    """Return True when disposition routes to permanent/ PNG and FITS storage."""
    return str(decision or "").strip().lower() in config.PERMANENT_EXPORT_DECISIONS


def _remove_export_file_if_present(file_path):
    """Remove an exported file from disk when present."""
    if file_path and os.path.exists(file_path):
        try:
            os.remove(file_path)
        except OSError:
            pass


def _resolve_tier_dirs(output_paths):
    """Return ensured permanent/ (with ogle, tess, simulated subdirs) and temp/ paths."""
    exports_dir = output_paths["exports_dir"]
    perm_dir = output_paths.get("permanent_dir", os.path.join(exports_dir, "permanent"))
    temp_dir = output_paths.get("temp_dir", os.path.join(exports_dir, "temp"))
    os.makedirs(exports_dir, exist_ok=True)
    os.makedirs(perm_dir, exist_ok=True)
    for sub_name in config.PERMANENT_SUBDIRS:
        os.makedirs(os.path.join(perm_dir, sub_name), exist_ok=True)
    os.makedirs(temp_dir, exist_ok=True)
    return exports_dir, perm_dir, temp_dir


def _is_truthy_sim_card(raw_val):
    if isinstance(raw_val, bool):
        return raw_val
    clean_s = str(raw_val or "").strip().upper()
    return clean_s in ("1", "TRUE", "T", "YES", "Y", "SIMULATED", "SYNTHETIC", "SIM", "MOCK")


def classify_saved_target(target_id, fits_path=None, row_meta=None):
    """Classify target into permanent category ('ogle'|'tess'|'simulated'), data_kind, and is_simulated."""
    tid = str(target_id or "").strip()
    upper_tid = tid.upper()
    if isinstance(row_meta, dict):
        meta_dict = row_meta
    else:
        meta_dict = {}

    tel_vals = []
    mission_vals = []
    scanmode_vals = []
    hlsp_vals = []
    creator_vals = []
    dispos_vals = []
    col_names = set()
    hdr_sim_flag = False

    def _collect_meta_tokens(src_dict):
        nonlocal hdr_sim_flag
        if not isinstance(src_dict, dict):
            return
        for k_tel in ("telescop", "TELESCOP"):
            v = str(src_dict.get(k_tel, "")).strip().upper()
            if v:
                tel_vals.append(v)
        for k_mis in ("mission", "MISSION"):
            v = str(src_dict.get(k_mis, "")).strip().upper()
            if v:
                mission_vals.append(v)
        for k_sm in ("scan_mode", "scanmode", "SCANMODE"):
            v = str(src_dict.get(k_sm, "")).strip().upper()
            if v:
                scanmode_vals.append(v)
        for k_hl in ("hlsp_source", "HLSP_SRC", "HLSPSRC"):
            v = str(src_dict.get(k_hl, "")).strip().upper()
            if v:
                hlsp_vals.append(v)
        for k_cr in ("creator", "CREATOR"):
            v = str(src_dict.get(k_cr, "")).strip().upper()
            if v:
                creator_vals.append(v)
        for k_dp in ("decision", "dispos", "DISPOS"):
            v = str(src_dict.get(k_dp, "")).strip().upper()
            if v:
                dispos_vals.append(v)
        for k_sim in ("is_simulated", "simulated", "SIMULATED", "SIMULAT", "SIMULATE", "SYNTHETIC", "SYNTH", "IS_SIM"):
            if k_sim in src_dict and _is_truthy_sim_card(src_dict.get(k_sim)):
                hdr_sim_flag = True

    _collect_meta_tokens(meta_dict)
    if isinstance(meta_dict.get("fits_info"), dict):
        _collect_meta_tokens(meta_dict.get("fits_info"))

    if fits_path and isinstance(fits_path, str) and os.path.isfile(fits_path):
        try:
            import astropy.io.fits as fits
            with fits.open(fits_path) as hdul:
                hdrs = [hdul[0].header]
                if len(hdul) > 1:
                    hdrs.append(hdul[1].header)
                    if hdul[1].data is not None and hdul[1].data.names:
                        for cname in hdul[1].data.names:
                            col_names.add(str(cname).strip().upper())
                for hdr in hdrs:
                    for key_n in ("TELESCOP", "MISSION", "SCANMODE", "HLSP_SRC", "HLSPSRC", "CREATOR", "DISPOS"):
                        val_s = str(hdr.get(key_n, "")).strip().upper()
                        if val_s:
                            if key_n == "TELESCOP":
                                tel_vals.append(val_s)
                            elif key_n == "MISSION":
                                mission_vals.append(val_s)
                            elif key_n == "SCANMODE":
                                scanmode_vals.append(val_s)
                            elif key_n in ("HLSP_SRC", "HLSPSRC"):
                                hlsp_vals.append(val_s)
                            elif key_n == "CREATOR":
                                creator_vals.append(val_s)
                            elif key_n == "DISPOS":
                                dispos_vals.append(val_s)
                    for sim_key in ("SIMULATED", "SIMULAT", "SIMULATE", "SYNTHETIC", "SYNTH", "IS_SIM"):
                        if sim_key in hdr and _is_truthy_sim_card(hdr.get(sim_key)):
                            hdr_sim_flag = True
                    if not upper_tid:
                        obj_s = str(hdr.get("OBJECT", "")).strip().upper()
                        if obj_s and obj_s != "UNKNOWN":
                            upper_tid = obj_s.replace(" ", "_")
        except Exception:
            pass

    all_tokens = tel_vals + mission_vals + scanmode_vals + hlsp_vals + creator_vals
    is_sim_id = (
        upper_tid.startswith("ROMAN_SIM")
        or upper_tid.startswith("SIM_")
        or upper_tid.startswith("SYNTH_")
        or ("_SIM_" in upper_tid)
        or (upper_tid in ("TIC_987654321", "987654321"))
        or upper_tid.startswith("TIC_987654321_")
    )
    is_sim_hdr_tok = False
    for tok in all_tokens:
        if (
            ("SIMULAT" in tok)
            or ("SYNTH" in tok)
            or ("MOCK" in tok)
            or ("ROMAN_SIM" in tok)
            or (tok in ("OFFLINE", "SIMULATED", "SYNTHETIC"))
        ):
            is_sim_hdr_tok = True
            break

    is_simulated = bool(hdr_sim_flag or is_sim_id or is_sim_hdr_tok)
    is_roman_live = (
        (not is_simulated)
        and (
            ("ROMAN" in tel_vals)
            or ("ROMAN" in mission_vals)
            or ("ROMAN" in hlsp_vals)
            or ("ROMAN_MAST" in scanmode_vals)
            or ("ROMAN_TRANSIT" in scanmode_vals)
            or upper_tid.startswith("ROMAN_")
        )
    )

    # Derive data_kind ('microlensing' or 'transit') from headers, columns, and ID prefix
    micro_tokens = ("OGLE", "ROMAN", "MICROLENSING", "KMTNET", "MOA", "PRIME")
    transit_tokens = ("TESS", "SPOC", "QLP", "TGLC", "KEPLER", "K2", "SIBLING", "SECTOR", "FAINT", "TRANSIT")
    hdr_only_tokens = tel_vals + mission_vals + scanmode_vals + hlsp_vals

    has_micro_hdr = False
    has_transit_hdr = False
    for tok in hdr_only_tokens:
        for mt in micro_tokens:
            if mt in tok:
                has_micro_hdr = True
                break
        for tt in transit_tokens:
            if tt in tok:
                has_transit_hdr = True
                break

    has_micro_cols = bool({"TIME_REL_D", "MAGNIFICATION", "PSPL_MODEL"} & col_names)
    has_transit_cols = bool({"TIME_BTJD", "FLUX_NORM", "FLUX_DETRENDED"} & col_names)
    has_micro_disp = False
    has_transit_disp = False
    for d in dispos_vals:
        if ("MICROLENS" in d) or ("PSPL" in d) or ("FFP" in d):
            has_micro_disp = True
        if ("PLANET" in d) or ("SIBLING" in d) or ("TRANSIT" in d):
            has_transit_disp = True

    if "ROMAN_TRANSIT" in scanmode_vals:
        data_kind = "transit"
    elif has_micro_cols or (has_micro_hdr and not has_transit_hdr):
        data_kind = "microlensing"
    elif has_transit_cols or (has_transit_hdr and not has_micro_hdr):
        data_kind = "transit"
    elif upper_tid.startswith("OGLE") or upper_tid.startswith("ROMAN"):
        data_kind = "microlensing"
    elif upper_tid.startswith("TIC_") or upper_tid.startswith("GAIA_"):
        data_kind = "transit"
    elif has_micro_disp:
        data_kind = "microlensing"
    elif has_transit_disp:
        data_kind = "transit"
    else:
        data_kind = "transit"

    if is_simulated:
        category = "simulated"
    elif is_roman_live:
        category = "roman"
    elif data_kind == "microlensing":
        category = "ogle"
    else:
        category = "tess"

    return {
        "category": category,
        "data_kind": data_kind,
        "is_simulated": is_simulated,
    }


def reclassify_batch_instrumental(rec, output_paths, log_path, epoch_diff_d, protect_permanent=False):
    # Step 1: Skip records already demoted or non-permanent/non-candidate
    if rec.get("demoted", False):
        return
    cur_dec = str(rec.get("decision", "")).strip()
    if cur_dec == "rejected_instrumental":
        return
    if (not is_permanent_export_decision(cur_dec)) and (not is_candidate_export_decision(cur_dec)):
        return

    # Step 2: Move PNG from permanent/ to temp/, remove FITS, and update record
    rec["decision"] = "rejected_instrumental"
    rec["demoted"] = True
    exports_dir, _, temp_dir = _resolve_tier_dirs(output_paths)
    old_png_name = str(rec.get("png_name", "")).strip()
    old_fits_name = str(rec.get("fits_name", "")).strip()
    old_png_path = str(rec.get("png_path", "")).strip()
    if (not old_png_path) and old_png_name and old_png_name != "none.png":
        old_png_path = os.path.join(exports_dir, old_png_name.lstrip("/"))
    old_fits_path = str(rec.get("fits_path", "")).strip()
    if (not old_fits_path) and old_fits_name and old_fits_name != "none.fits":
        old_fits_path = os.path.join(exports_dir, old_fits_name.lstrip("/"))

    new_png_rel = "none.png"
    new_png_path = ""
    if old_png_path and os.path.isfile(old_png_path):
        png_base = os.path.basename(old_png_path)
        temp_png_path = os.path.join(temp_dir, png_base)
        try:
            if os.path.abspath(old_png_path) != os.path.abspath(temp_png_path):
                if protect_permanent:
                    shutil.copy2(old_png_path, temp_png_path)
                else:
                    shutil.move(old_png_path, temp_png_path)
            new_png_rel = "temp/" + png_base
            new_png_path = temp_png_path
        except OSError:
            new_png_rel = old_png_name
            new_png_path = old_png_path
    if not protect_permanent:
        _remove_export_file_if_present(old_fits_path)
    rec["png_name"] = new_png_rel
    rec["fits_name"] = "none.fits"
    rec["png_path"] = new_png_path
    rec["fits_path"] = ""

    # Step 3: Rewrite deduplicated catalog CSV and ECSV with updated verdict
    export_tools.save_candidates_csv_row(
        output_paths["candidates_csv"],
        rec["target_id"],
        rec["ra"],
        rec["dec"],
        rec["best_t0"],
        rec["best_p"],
        rec["best_depth"],
        rec["best_dur"],
        rec["best_sde"],
        "rejected_instrumental",
        rec["png_name"],
        rec["fits_name"],
        oe_ratio=rec["oe_ratio"],
        box_sharpness=rec["sharpness"],
        mono_snr=rec["mono_snr"],
        teff_k=vetting.sanitize_teff_k(rec.get("teff_k", 0.0)),
        rstar_rsun=vetting.sanitize_stellar_radius(rec.get("rstar_sun", 0.0)),
        scan_mode=rec["scan_mode"],
        r_comp_rjup=rec.get("r_comp_rjup", 0.0),
        secondary_snr=rec.get("secondary_snr", 0.0),
        centroid_sigma=rec.get("centroid_sigma", 0.0),
        simbad_type=rec.get("simbad_type", "skipped"),
        vsx_type=rec.get("vsx_type", "skipped"),
        exofop_status=rec.get("exofop_status", "skipped"),
        multisector_status=rec.get("multisector_status", "skipped"),
        extra_sectors_checked=rec.get("extra_sectors_checked", 0),
        hlsp_source=rec.get("hlsp_source", "SPOC")
    )
    export_tools.export_ecsv_catalog(
        output_paths["candidates_csv"],
        output_paths["candidates_ecsv"]
    )
    log_worker_event(
        log_path,
        "Shared-epoch scattered-light demotion (dt="
        + str(round(epoch_diff_d, 3))
        + "d <= 1.0d): "
        + rec["target_id"]
        + " -> rejected_instrumental"
    )


def enforce_batch_synchronous_epoch_guard(
    batch_records,
    output_paths,
    log_path,
    tol_days=0.05,
    min_targets=3
):
    """Demote positive candidates sharing t0 or t0+P within +/-tol_days across >=min_targets."""
    if not batch_records:
        return 0

    active_entries = []
    for rec in batch_records:
        if rec.get("demoted", False):
            continue
        dec = str(rec.get("decision", "")).strip()
        if (not is_permanent_export_decision(dec)) and (not is_candidate_export_decision(dec)):
            continue
        root_id = str(rec.get("target_id", "")).split("_TOI_")[0].strip()
        if len(root_id) == 0:
            continue
        markers = []
        best_t0_v = float(rec.get("best_t0", 0.0))
        best_p_v = float(rec.get("best_p", 0.0))
        mono_ep_v = float(rec.get("epoch", 0.0))
        if best_t0_v > 0.0:
            markers.append(best_t0_v)
            if best_p_v > config.TOLERANCE_ZERO:
                markers.append(best_t0_v + best_p_v)
        if mono_ep_v > 0.0:
            markers.append(mono_ep_v)
        if len(markers) > 0:
            active_entries.append((rec, root_id, markers))

    if len(active_entries) < int(min_targets):
        return 0

    anchors = []
    for _, _, mk_list in active_entries:
        for mk_val in mk_list:
            anchors.append(mk_val)

    demote_indices = set()
    tol_f = float(tol_days)
    for anc in anchors:
        matched_indices = []
        matched_roots = set()
        for e_idx in range(len(active_entries)):
            _, r_id, mk_list = active_entries[e_idx]
            hit = False
            for mk_val in mk_list:
                if abs(mk_val - anc) <= tol_f:
                    hit = True
                    break
            if hit:
                matched_indices.append(e_idx)
                matched_roots.add(r_id)
        if len(matched_roots) >= int(min_targets):
            for m_i in matched_indices:
                demote_indices.add(m_i)

    demoted_count = 0
    for d_idx in sorted(demote_indices):
        target_rec = active_entries[d_idx][0]
        if not target_rec.get("demoted", False):
            reclassify_batch_instrumental(target_rec, output_paths, log_path, 0.0)
            demoted_count = (demoted_count + 1)

    return demoted_count


# Expose Stage D vetting rule function at worker module namespace as well
apply_stage_d_catalog_vetting = transit_math.apply_stage_d_catalog_vetting


def _has_valid_sky_coords(ra_val, dec_val):
    if not (math.isfinite(ra_val) and math.isfinite(dec_val)):
        return False
    return (abs(ra_val) > 1e-6) or (abs(dec_val) > 1e-6)


def _extract_fits_sector_card(fits_path):
    if not fits_path or (not os.path.exists(fits_path)):
        return 0
    try:
        import astropy.io.fits as fits
        hdr0 = fits.getheader(fits_path, 0)
        if "SECTOR" in hdr0:
            return max(0, int(round(float(hdr0["SECTOR"]))))
        hdr1 = fits.getheader(fits_path, 1)
        if "SECTOR" in hdr1:
            return max(0, int(round(float(hdr1["SECTOR"]))))
    except Exception:
        pass
    return 0


def _load_tess_pixel_seen_list(output_paths, scan_mode, active_sector=0):
    clean_mode = str(scan_mode).strip().lower()
    if clean_mode not in ("faint", "sector", "sibling"):
        return []
    csv_path = output_paths.get("candidates_csv", "")
    exports_dir = output_paths.get("exports_dir", "")
    if not csv_path or (not os.path.exists(csv_path)):
        return []

    seen_stars = []
    try:
        active_sec_int = max(0, int(active_sector))
    except Exception:
        active_sec_int = 0

    try:
        f_csv = open(csv_path, "r", newline="", encoding="utf-8")
        reader = csv.reader(f_csv)
        is_hdr = True
        for row in reader:
            if is_hdr and len(row) > 0 and row[0] == "target":
                is_hdr = False
                continue
            is_hdr = False
            if len(row) < 17:
                continue
            row_target = str(row[0]).strip()
            row_mode = str(row[13]).strip().lower()
            if row_mode not in ("faint", "sector", "sibling"):
                continue
            if row_mode != clean_mode:
                continue
            try:
                row_ra = float(row[1])
                row_dec = float(row[2])
            except Exception:
                continue
            if not _has_valid_sky_coords(row_ra, row_dec):
                continue

            fits_name = os.path.basename(str(row[16]).strip())
            if len(fits_name) > 0 and fits_name != "none.fits" and active_sec_int > 0:
                fits_sec = _extract_fits_sector_card(os.path.join(exports_dir, fits_name))
                if fits_sec > 0 and fits_sec != active_sec_int:
                    continue

            seen_stars.append((row_target, row_ra, row_dec))
        f_csv.close()
    except Exception:
        pass
    return seen_stars


def _find_tess_pixel_duplicate(target_id, ra_val, dec_val, seen_stars, max_sep_arcsec=21.0):
    if not _has_valid_sky_coords(ra_val, dec_val):
        return None, 0.0
    clean_id = str(target_id).strip()
    for prev_target, prev_ra, prev_dec in seen_stars:
        if prev_target == clean_id:
            continue
        dx = (ra_val - prev_ra) * math.cos(math.radians(prev_dec))
        dy = dec_val - prev_dec
        sep_arcsec = math.hypot(dx, dy) * 3600.0
        if sep_arcsec <= float(max_sep_arcsec):
            return prev_target, sep_arcsec
    return None, 0.0


# ---------------------------------------------------------------------
# NAME: TESS Pixel Dedup Seen-List Initializer
# FORMULA: seen = _load_tess_pixel_seen_list(...) if skip_scanned else []
# WHAT IT DOES: Seeds same-run blended-pixel list from catalog only when skipping
# HOW IT HELPS: Ensures skip_scanned=False never drops stars present in CSV
# QUANTITIES:
#   seen_stars : List of (target_label, ra_deg, dec_deg) tuples (list)
# ---------------------------------------------------------------------
def _init_tess_pixel_seen_list(output_paths, scan_mode, active_sector=0, skip_scanned=True):
    if not bool(skip_scanned):
        return []
    return _load_tess_pixel_seen_list(output_paths, scan_mode, active_sector=active_sector)


# ---------------------------------------------------------------------
# NAME: TESS Same-Run Blended Pixel Guard
# FORMULA: sep_arcsec <= 21.0 -> log same-run duplicate and return True
# WHAT IT DOES: Checks sky separation against seen targets and logs same-run blends
# HOW IT HELPS: Prevents re-scanning blended aperture stars in one batch cleanly
# QUANTITIES:
#   is_dup : True when target blends within 21 arcsec of a seen star (bool)
# ---------------------------------------------------------------------
def _check_and_log_pixel_duplicate(log_path, target_label, meta, seen_stars):
    ra_chk = float(meta.get("ra", 0.0))
    dec_chk = float(meta.get("dec", 0.0))
    dup_target, dup_sep = _find_tess_pixel_duplicate(target_label, ra_chk, dec_chk, seen_stars)
    if dup_target is not None:
        log_worker_event(
            log_path,
            "Skipped blended TESS pixel duplicate (current run): "
            + target_label
            + " (sep="
            + format(dup_sep, ".2f")
            + "\" from "
            + dup_target
            + ")"
        )
        return True
    if _has_valid_sky_coords(ra_chk, dec_chk):
        seen_stars.append((target_label, ra_chk, dec_chk))
    return False


# ---------------------------------------------------------------------
# NAME: Scan Queue Summary Telemetry Logger
# FORMULA: log skipped count when skip_scanned=True else log forced queue count
# WHAT IT DOES: Logs distinct queue telemetry matching skip_scanned state
# HOW IT HELPS: Stops confusing "Skipped 0 already-scanned" messages when unchecked
# QUANTITIES:
#   msg : Formatted telemetry summary string (string)
# ---------------------------------------------------------------------
def _log_queue_summary(log_path, skip_scanned, skipped_n, queued_n, offset=0):
    if bool(skip_scanned):
        msg = (
            "Skipped "
            + str(int(skipped_n))
            + " already-scanned targets; queued "
            + str(int(queued_n))
            + " fresh targets."
        )
    else:
        msg = (
            "Queued "
            + str(int(queued_n))
            + " fresh targets (skip_scanned=False, offset="
            + str(max(0, int(offset)))
            + ")."
        )
    log_worker_event(log_path, msg)


# ---------------------------------------------------------------------
# NAME: Shared Transit Analysis & Vetting Runner
# FORMULA: is_candidate = (sde >= 7.0) and (oe_ratio >= 0.65) and is_box and is_flat
# WHAT IT DOES: Detrends per orbit, masks TOIs, vets v4.0 + Stage D, and exports
# HOW IT HELPS: Runs unified science vetting across sibling, sector, and offline modes
# QUANTITIES:
#   target_id          : Target TIC star label (string)
#   meta               : Dictionary with ra, dec, teff, rstar, sector, ticid, centroids
#   t                  : Observed timestamps array (NumPy 1D array, d)
#   f                  : Raw observed flux array (NumPy 1D array, e-/s)
#   err                : Raw observed error array (NumPy 1D array, e-/s)
#   output_paths       : Resolved output directory paths dictionary (dict)
#   primary_mask_list  : List of known TOI dicts to align and mask (list or None)
#   scan_mode          : Scan mode name ("sibling", "sector", "faint", "offline")
#   batch_mono_records : Optional batch monotransit tracker list (list or None)
#   offline            : Skip remote Stage D queries when True (boolean)
#   hlsp_source        : Pipeline source identifier ("SPOC", "QLP", "TGLC")
#   decision           : Scientific vetting classification string (string)
# ---------------------------------------------------------------------
def evaluate_transit_signal(
    target_id,
    meta,
    t,
    f,
    err,
    output_paths,
    primary_mask_list=None,
    scan_mode="transit",
    batch_mono_records=None,
    offline=False,
    hlsp_source="SPOC",
    protect_permanent=False
):
    # Step 1: Detrend and normalize each continuous orbit segment independently
    t_start = time.time()
    log_path = output_paths["log_file"]
    norm_scan_mode = str(scan_mode or "").strip().lower()
    is_roman_transit = (norm_scan_mode == "roman_transit")
    roman_min_epochs = max(transit_math.ROMAN_MIN_EPOCHS, int(config.MIN_POINTS_REQUIRED))
    if is_roman_transit:
        gate_ok_raw, n_ep_raw = transit_math.check_min_epoch_gate(t, min_epochs=roman_min_epochs)
        if not gate_ok_raw:
            log_worker_event(
                log_path,
                target_id
                + " -> insufficient_epochs | N_epochs="
                + str(n_ep_raw)
                + " < "
                + str(roman_min_epochs)
                + " | skipping periodic BLS (roman_transit)"
            )
            return "insufficient_epochs"

    k_adapt = 101
    if len(t) > 10:
        t_sorted_tmp = np.sort(t)
        dt_arr = np.diff(t_sorted_tmp)
        pos_dt = dt_arr[dt_arr > config.TOLERANCE_ZERO]
        if len(pos_dt) > 0:
            dt_med = float(np.median(pos_dt))
            k_cand = int(round(0.50 / dt_med))
            if k_cand > 101:
                if (k_cand % 2) == 0:
                    k_cand = (k_cand + 1)
                k_adapt = k_cand
        del t_sorted_tmp

    gap_edges = transit_math.extract_orbit_gap_edges(t, gap_days=0.3)
    t_work, f_work, e_work, trend_work, detrended_work = transit_math.detrend_tess_orbit_segments(
        t,
        f,
        err,
        gap_days=0.3,
        trim_days=0.35,
        min_trim_dur=1.2,
        kernel_size=k_adapt
    )

    # Step 2: Record downlink gap midpoints before masking primary TOIs
    gap_mids = []
    if len(t_work) > 1:
        dt_work = np.diff(t_work)
        gap_indices = np.where(dt_work > 0.3)[0]
        for g_i in gap_indices:
            mid_val = (0.5 * (float(t_work[g_i]) + float(t_work[g_i + 1])))
            gap_mids.append(mid_val)

    # Step 3: Refine local epochs and mask all known TOIs when searching siblings
    masked_periods = []
    if primary_mask_list is not None and len(primary_mask_list) > 0:
        tmp_det = np.copy(detrended_work)

        for p_entry in primary_mask_list:
            cat_p = float(p_entry["period"])
            cat_t0 = float(p_entry["epoch"])
            cat_dur = float(p_entry["duration"])

            aligned_p, aligned_t0, shift_d, dip_found = transit_math.refine_local_ephemeris(
                t_work,
                tmp_det,
                cat_p,
                cat_t0,
                cat_dur
            )
            log_worker_event(
                log_path,
                "Masking TOI "
                + str(p_entry.get("toi", "primary"))
                + " | P="
                + str(round(aligned_p, 5))
                + "d | t0="
                + str(round(aligned_t0, 4))
                + "d (shift="
                + str(round(shift_d, 4))
                + "d, dip="
                + str(dip_found)
                + ")"
            )

            t_next, f_next, e_next = transit_math.mask_primary_transits_with_error(
                t_work,
                f_work,
                e_work,
                aligned_p,
                aligned_t0,
                cat_dur,
                width_multiplier=1.5
            )
            _, det_next, _ = transit_math.mask_primary_transits_with_error(
                t_work,
                tmp_det,
                e_work,
                aligned_p,
                aligned_t0,
                cat_dur,
                width_multiplier=1.5
            )
            if len(t_next) >= config.MIN_POINTS_REQUIRED:
                t_work = t_next
                f_work = f_next
                e_work = e_next
                tmp_det = det_next
            masked_periods.append(aligned_p)

        del tmp_det

        # Recompute gap-preserving per-orbit trend on residual points after TOI masking
        trend_work = recompute_segmented_trend(t_work, f_work, gap_mids, window_days=0.50)
        detrended_work = (f_work - trend_work) + 1.0

    # Step 4: Trim 0.15d edge and >0.25d gap borders on >=10d curves before raw_var and BLS
    bls_mask = transit_math.trim_pre_bls_edges_and_gaps(
        t_work,
        trim_days=0.15,
        gap_days=0.25,
        min_span_days=10.0,
        min_points=config.MIN_POINTS_REQUIRED
    )
    if int(np.sum(bls_mask)) < len(t_work):
        t_work = t_work[bls_mask]
        f_work = f_work[bls_mask]
        e_work = e_work[bls_mask]
        trend_work = trend_work[bls_mask]
        detrended_work = detrended_work[bls_mask]

    # Step 4b: Compute variability ratio on final per-orbit detrended residual flux
    if is_roman_transit:
        gate_ok_work, n_ep_work = transit_math.check_min_epoch_gate(t_work, min_epochs=roman_min_epochs)
        if not gate_ok_work:
            log_worker_event(
                log_path,
                target_id
                + " -> insufficient_epochs | N_epochs="
                + str(n_ep_work)
                + " < "
                + str(roman_min_epochs)
                + " after detrend/trim | skipping periodic BLS (roman_transit)"
            )
            del t_work
            del f_work
            del e_work
            del trend_work
            del detrended_work
            gc.collect()
            return "insufficient_epochs"

    raw_var = transit_math.compute_raw_variability_ratio(detrended_work)

    # Step 5: Compute extended BLS spectrum from PERIOD_MIN (0.60 d) up to min(15.0, 0.55 * span)
    time_span = float(t_work[-1] - t_work[0])
    p_max_req = min(15.0, (0.55 * time_span))
    if p_max_req <= config.PERIOD_MIN:
        p_max_req = (config.PERIOD_MIN + 1.0)

    periods, sdes, best_p, best_t0, best_depth, best_dur, best_sde = transit_math.box_least_squares_spectrum(
        t_work,
        detrended_work,
        config.PERIOD_MIN,
        p_max_req
    )
    is_gap_artifact, gap_veto_reason = transit_math.check_gap_artifact_vetoes(
        t_work,
        best_p,
        best_t0,
        gap_edges
    )

    # Step 6: Execute Odd/Even parity, Box Sharpness, Flatness, Monotransit, EB, and Centroid checks
    oe_ratio, diff_sigma, has_both_parities, is_oe_valid = transit_math.check_odd_even_metrics(
        t_work,
        detrended_work,
        best_p,
        best_t0,
        best_dur
    )
    sharpness, is_box = transit_math.calc_box_sharpness(
        t_work,
        detrended_work,
        best_p,
        best_t0,
        best_dur
    )
    mono_depth, mono_snr, is_mono, is_inst_mono, mono_epoch = transit_math.check_monotransit_vetted(
        t_work,
        detrended_work,
        err=e_work
    )
    flat_snr, is_flat = transit_math.check_baseline_flatness(
        t_work,
        detrended_work,
        best_p,
        best_t0,
        best_dur,
        best_depth
    )

    ra_deg = float(meta.get("ra", 0.0))
    dec_deg = float(meta.get("dec", 0.0))
    teff_k = vetting.sanitize_teff_k(meta.get("teff", 0.0))
    rstar_sun = vetting.sanitize_stellar_radius(meta.get("rstar", 0.0))
    sector_num = int(meta.get("sector", 0))
    tic_num = int(meta.get("ticid", 0))

    r_comp_rjup = transit_math.calc_companion_radius_rjup(best_depth, rstar_sun)
    mono_rcomp_rjup = transit_math.calc_companion_radius_rjup(mono_depth, rstar_sun)
    sec_depth, sec_snr = transit_math.calc_secondary_eclipse_snr(
        t_work,
        detrended_work,
        best_p,
        best_t0,
        best_dur
    )

    c1_raw = meta.get("mom_centr1", None)
    c2_raw = meta.get("mom_centr2", None)
    c1_work, c2_work = align_centroids_to_time(t, c1_raw, c2_raw, t_work)

    in_transit_mask = np.zeros(len(t_work), dtype=bool)
    has_transit_sig = False
    if best_sde >= config.SDE_THRESHOLD and best_p > config.TOLERANCE_ZERO and best_dur > config.TOLERANCE_ZERO:
        has_transit_sig = True
        shifted_tr = (t_work - best_t0) + (0.5 * best_p)
        phase_tr = np.mod(shifted_tr, best_p) - (0.5 * best_p)
        in_transit_mask = (np.abs(phase_tr) <= (0.5 * best_dur))
    elif is_mono and mono_epoch > 0.0:
        has_transit_sig = True
        in_transit_mask = (np.abs(t_work - mono_epoch) <= 0.15)

    shift_sig, shift_px = transit_math.calc_centroid_shift_sigma(
        c1_work,
        c2_work,
        in_transit_mask
    )
    if ((not has_transit_sig) or (shift_sig <= 5.0)) and is_mono and mono_epoch > 0.0:
        mono_tr_mask = (np.abs(t_work - mono_epoch) <= 0.15)
        mono_sig, mono_px = transit_math.calc_centroid_shift_sigma(
            c1_work,
            c2_work,
            mono_tr_mask
        )
        if mono_sig > shift_sig:
            shift_sig = mono_sig
            shift_px = mono_px
            has_transit_sig = True

    is_strong_signal = ((best_sde > 7.2) or (best_depth > config.ECLIPSE_DEPTH_MAX))
    is_bg_eb_raw = (shift_sig > 5.0)
    is_bg_eb = (has_transit_sig and is_bg_eb_raw)

    # Step 7: Check masked TOI period aliases and shared batch monotransit epochs
    is_alias = False
    for m_p in masked_periods:
        if m_p > config.TOLERANCE_ZERO:
            rel_diff = (abs(best_p - m_p) / m_p)
            if abs(best_p - m_p) < 0.08 or rel_diff < 0.015:
                is_alias = True

    shared_epoch_glitch = False
    if batch_mono_records is not None and (is_mono or is_inst_mono) and mono_epoch > 0.0:
        for prior_rec in batch_mono_records:
            if not prior_rec.get("is_mono_signal", False):
                continue
            epoch_diff = abs(mono_epoch - prior_rec["epoch"])
            if epoch_diff <= 1.0:
                shared_epoch_glitch = True
                if prior_rec["decision"] == "monotransit_candidate":
                    reclassify_batch_instrumental(prior_rec, output_paths, log_path, epoch_diff)

    # Step 8: Apply strict hierarchical Vetting Engine v4.0 false-positive gates
    is_eb_rejected = False
    if has_both_parities and best_sde >= config.SDE_THRESHOLD and oe_ratio < 0.65:
        is_eb_rejected = True
    if best_depth > config.ECLIPSE_DEPTH_MAX:
        if best_sde >= config.SDE_THRESHOLD or (is_mono and not is_inst_mono):
            is_eb_rejected = True
    if is_strong_signal and rstar_sun > 0.0 and r_comp_rjup > config.COMPANION_RJUP_MAX:
        is_eb_rejected = True
    if is_strong_signal and sec_snr > 5.0 and sec_depth > (0.10 * best_depth):
        is_eb_rejected = True
    if is_mono and not is_inst_mono:
        if mono_depth > config.ECLIPSE_DEPTH_MAX:
            is_eb_rejected = True
        if best_sde > 7.2 and rstar_sun > 0.0 and mono_rcomp_rjup > config.COMPANION_RJUP_MAX:
            is_eb_rejected = True

    if is_alias:
        decision = "rejected_alias"
    elif is_gap_artifact:
        decision = "no_transit"
    elif is_eb_rejected:
        decision = "rejected_eclipsing_binary"
    elif is_bg_eb:
        decision = "rejected_background_eb"
    elif is_inst_mono and (not has_both_parities or best_sde < config.SDE_THRESHOLD or not is_box or not is_flat):
        decision = "rejected_instrumental"
    elif shared_epoch_glitch and (is_mono or best_sde < config.SDE_THRESHOLD):
        decision = "rejected_instrumental"
    elif best_sde >= config.SDE_THRESHOLD and is_oe_valid and oe_ratio >= 0.65 and is_box and is_flat:
        if best_depth >= config.DEPTH_MIN and best_depth <= config.DEPTH_MAX:
            if primary_mask_list is not None and len(primary_mask_list) > 0:
                decision = "sibling_candidate"
            else:
                decision = "planet_candidate"
        else:
            decision = "anomaly_candidate"
    elif is_mono and not is_inst_mono and not shared_epoch_glitch and ((raw_var <= 1.5 and sharpness >= 1.2) or raw_var < 1.3 or sharpness > 2.4):
        decision = "monotransit_candidate"
    elif is_inst_mono:
        decision = "rejected_instrumental"
    elif best_sde <= 7.2 and raw_var <= 1.5:
        decision = "no_transit"
    elif raw_var > 1.5 or (best_sde > 7.2 and sharpness < 1.2):
        decision = "rejected_variable"
    else:
        decision = "no_transit"

    # Step 8b: Stage D remote SIMBAD and AAVSO VSX cross-matching on positive candidates only
    is_offline_run = (bool(offline) or (scan_mode == "offline"))
    simbad_type = "skipped"
    vsx_type = "skipped"
    exofop_status = "skipped"
    multisector_status = "skipped"
    extra_sectors_checked = 0
    positive_decisions = (
        "planet_candidate",
        "sibling_candidate",
        "monotransit_candidate",
        "anomaly_candidate"
    )
    has_sky_coords = ((abs(ra_deg) > 0.0001) or (abs(dec_deg) > 0.0001))
    if (not is_offline_run) and has_sky_coords and (decision in positive_decisions):
        simbad_type = data_fetch.query_simbad_otype(ra_deg, dec_deg, radius_deg=0.004167)
        vsx_type = data_fetch.query_vsx_type(ra_deg, dec_deg, radius_deg=0.004167)
        if simbad_type == "catalog_offline" or vsx_type == "catalog_offline":
            log_worker_event(
                log_path,
                "Warning: Stage D offline for "
                + target_id
                + " (SIMBAD="
                + simbad_type
                + ", VSX="
                + vsx_type
                + "); preserving Vetting Engine v4.0 verdict"
            )
        decision, simbad_type, vsx_type = transit_math.apply_stage_d_catalog_vetting(
            decision,
            simbad_type,
            vsx_type
        )

    # Step 8c: Stage E1 selective ExoFOP-TESS FP/CTOI/TOI check on surviving candidates
    if is_roman_transit and (not is_offline_run) and (decision in positive_decisions):
        log_worker_event(
            log_path,
            "Skipping TESS-only Stage E1 (ExoFOP-TESS) and Stage E2 (extra TESS sectors) for roman_transit: "
            + target_id
        )
    if (not is_offline_run) and (not is_roman_transit) and (tic_num > 0) and (decision in positive_decisions):
        exofop_status = data_fetch.query_exofop_tess(tic_num, best_p)
        if exofop_status == "catalog_offline":
            log_worker_event(
                log_path,
                "Warning: Stage E1 ExoFOP offline for "
                + target_id
                + "; preserving candidate verdict"
            )
        decision = transit_math.apply_exofop_vetting(decision, exofop_status)

    # Step 8d: Stage E2 selective multi-sector TESS verification streamed one sector at a time
    stage_e2_decisions = (
        "planet_candidate",
        "sibling_candidate",
        "known_ctoi_match",
        "monotransit_candidate",
        "anomaly_candidate"
    )
    if (not is_offline_run) and (not is_roman_transit) and (tic_num > 0) and (decision in stage_e2_decisions):
        if not config.check_ram_limit():
            gc.collect()
        extra_items = data_fetch.fetch_other_tess_sector_urls(tic_num, sector_num, max_sectors=3)
        if len(extra_items) == 0:
            multisector_status = "single_sector_only"
            extra_sectors_checked = 0
        else:
            sector_checks = []
            for sec_item in extra_items:
                if not config.check_ram_limit():
                    gc.collect()
                    if not config.check_ram_limit():
                        log_worker_event(
                            log_path,
                            "Warning: Stage E2 RAM limit near threshold for " + target_id
                        )
                        break

                if isinstance(sec_item, dict):
                    sec_url = str(sec_item.get("url", "")).strip()
                else:
                    sec_url = str(sec_item).strip()
                if len(sec_url) == 0:
                    continue

                fits_buf = data_fetch.fetch_fits_to_ram(sec_url)
                if fits_buf is None:
                    gc.collect()
                    continue

                t_ext, f_ext, _, _ = data_fetch.read_fits_light_curve_with_meta(fits_buf)
                del fits_buf
                gc.collect()

                if t_ext is None or f_ext is None:
                    continue

                if decision == "monotransit_candidate":
                    chk_p = 0.0
                    chk_t0 = mono_epoch
                    if chk_t0 <= 0.0:
                        chk_t0 = best_t0
                    chk_dur = 0.20
                    chk_dep = max(mono_depth, best_depth)
                else:
                    chk_p = best_p
                    chk_t0 = best_t0
                    chk_dur = best_dur
                    chk_dep = best_depth

                res_chk = transit_math.check_periodic_repeat_in_sector(
                    t_ext, f_ext, chk_p, chk_t0, chk_dur, chk_dep
                )
                sector_checks.append(res_chk)
                del t_ext, f_ext
                gc.collect()

                st_now = str(res_chk.get("status", ""))
                if st_now == "repeat_confirmed" or st_now.startswith("second_dip_Pmax_"):
                    break

            decision, multisector_status, extra_sectors_checked = transit_math.evaluate_multisector_candidate(
                decision,
                sector_checks
            )

    # Step 8e: Resolve pipeline provenance label for logging and export tagging
    if is_roman_transit:
        if is_offline_run or bool(meta.get("is_simulated", False)):
            default_src_lbl = "ROMAN_SIM"
        else:
            default_src_lbl = "ROMAN"
    else:
        default_src_lbl = "SPOC"
    src_hlsp = str(meta.get("hlsp_source", hlsp_source)).strip()
    if len(src_hlsp) == 0:
        src_hlsp = str(hlsp_source).strip()
    if len(src_hlsp) == 0:
        src_hlsp = default_src_lbl

    elapsed_s = round(time.time() - t_start, 2)
    ram_mb = round(get_worker_ram_mb(), 2)
    log_worker_event(
        log_path,
        target_id
        + " -> "
        + decision
        + " | P="
        + str(round(best_p, 4))
        + "d | SDE="
        + str(round(best_sde, 2))
        + " | Depth="
        + str(round(best_depth * 100.0, 4))
        + "% | Rcomp="
        + str(round(r_comp_rjup, 2))
        + "Rj | OE_Ratio="
        + str(round(oe_ratio, 3))
        + " | SecSNR="
        + str(round(sec_snr, 2))
        + " | CentSig="
        + str(round(shift_sig, 2))
        + " | Sharp="
        + str(round(sharpness, 2))
        + " | RawVar="
        + str(round(raw_var, 2))
        + " | MonoSNR="
        + str(round(mono_snr, 2))
        + " | InstMono="
        + str(is_inst_mono)
        + " | GapVeto="
        + str(gap_veto_reason)
        + " | FlatSNR="
        + str(round(float(flat_snr), 2))
        + " | SIMBAD="
        + simbad_type
        + " | VSX="
        + vsx_type
        + " | ExoFOP="
        + exofop_status
        + " | MultiSec="
        + multisector_status
        + "("
        + str(extra_sectors_checked)
        + ")"
        + " | Source="
        + src_hlsp
        + " | RAM="
        + str(ram_mb)
        + "MB ("
        + str(elapsed_s)
        + "s)"
    )

    # Step 9: Compute centered orbital phase and route PNG/FITS into permanent/ or temp/
    safe_tag = target_id.replace(" ", "_").replace("/", "_")
    _, perm_dir, temp_dir = _resolve_tier_dirs(output_paths)
    png_file = safe_tag + ".png"
    is_perm = is_permanent_export_decision(decision)

    src_hlsp_cls = str(meta.get("hlsp_source", hlsp_source)).strip()
    if len(src_hlsp_cls) == 0:
        src_hlsp_cls = str(hlsp_source).strip()
    if len(src_hlsp_cls) == 0:
        src_hlsp_cls = default_src_lbl
    if is_roman_transit:
        telescop_card = "ROMAN"
    else:
        telescop_card = str(meta.get("telescop", "TESS")).strip().upper()
        if len(telescop_card) == 0:
            telescop_card = "TESS"
    cls_is_sim = bool(meta.get("is_simulated", False)) or (scan_mode == "offline") or (is_roman_transit and is_offline_run)
    cls_info = classify_saved_target(
        target_id,
        None,
        {
            "scan_mode": scan_mode,
            "hlsp_source": src_hlsp_cls,
            "telescop": telescop_card,
            "is_simulated": cls_is_sim,
        }
    )
    sub_cat = cls_info["category"]
    if sub_cat not in config.PERMANENT_SUBDIRS:
        if is_roman_transit and (not cls_info["is_simulated"]):
            sub_cat = "roman"
        else:
            sub_cat = "tess"

    if best_p > config.TOLERANCE_ZERO:
        folded = np.mod((t_work - best_t0) + (0.5 * best_p), best_p) - (0.5 * best_p)
        phase_hr = (folded * 24.0)
    else:
        phase_hr = np.zeros_like(t_work, dtype=np.float64)

    if is_perm:
        perm_sub_dir = os.path.join(perm_dir, sub_cat)
        os.makedirs(perm_sub_dir, exist_ok=True)
        png_name = "permanent/" + sub_cat + "/" + png_file
        png_path = os.path.join(perm_sub_dir, png_file)
    else:
        png_name = "temp/" + png_file
        png_path = os.path.join(temp_dir, png_file)

    export_tools.save_three_panel_diagnostic_plot(
        t_work,
        f_work,
        trend_work,
        periods,
        sdes,
        best_p,
        phase_hr,
        detrended_work,
        best_t0,
        best_depth,
        best_sde,
        target_id,
        decision,
        png_path
    )

    fits_name = "none.fits"
    fits_path = ""
    if is_perm:
        # Step 10: Write standardized TESS FITS table inside permanent/<category>/ for Positives and Unsure
        perm_sub_dir = os.path.join(perm_dir, sub_cat)
        os.makedirs(perm_sub_dir, exist_ok=True)
        fits_file = "hlsp_exo_" + safe_tag.lower() + ".fits"
        fits_name = "permanent/" + sub_cat + "/" + fits_file
        fits_path = os.path.join(perm_sub_dir, fits_file)
        if protect_permanent and os.path.isfile(fits_path):
            export_tools.update_fits_disposition_header(fits_path, decision)
        else:
            eff_scan_mode = str(scan_mode or "sector").strip().lower()
            if eff_scan_mode in ("offline", "candidates", ""):
                eff_scan_mode = "sector"
            tess_cards = {
                "TELESCOP": telescop_card,
                "MISSION": telescop_card,
                "TICID": tic_num,
                "SECTOR": sector_num,
                "RA_OBJ": round(ra_deg, 6),
                "DEC_OBJ": round(dec_deg, 6),
                "TEFF": round(teff_k, 1),
                "RAD": round(rstar_sun, 3),
                "PERIOD": round(best_p, 6),
                "T0_BTJD": round(best_t0, 6),
                "DUR_HR": round((best_dur * 24.0), 3),
                "DEPTHPPM": round((best_depth * 1000000.0), 1),
                "SDE": round(best_sde, 3),
                "OERATIO": round(oe_ratio, 4),
                "SHARPNES": round(sharpness, 3),
                "MONOSNR": round(mono_snr, 2),
                "RCOMP_RJ": round(r_comp_rjup, 3),
                "SECSNR": round(sec_snr, 2),
                "CENTSIG": round(shift_sig, 2),
                "SIMBAD": simbad_type,
                "VSXTYPE": vsx_type,
                "EXOFOP": exofop_status,
                "MSECSTAT": multisector_status,
                "XSECTORS": int(extra_sectors_checked),
                "HLSPSRC": src_hlsp,
                "SCANMODE": eff_scan_mode,
                "DISPOS": decision
            }
            if "blend_ratio" in meta and meta.get("blend_ratio") is not None:
                tess_cards["BLENDRAT"] = round(float(meta.get("blend_ratio", 0.0)), 4)
            if cls_info["is_simulated"]:
                tess_cards["SIMULAT"] = True
            export_tools.save_transit_fits_table(
                fits_path,
                t_work,
                f_work,
                e_work,
                detrended_work,
                phase_hr,
                target_id,
                header_cards=tess_cards
            )

    # Step 11: Update deduplicated 26-column CSV and ECSV catalogs
    export_tools.save_candidates_csv_row(
        output_paths["candidates_csv"],
        target_id,
        ra_deg,
        dec_deg,
        best_t0,
        best_p,
        best_depth,
        best_dur,
        best_sde,
        decision,
        png_name,
        fits_name,
        oe_ratio=oe_ratio,
        box_sharpness=sharpness,
        mono_snr=mono_snr,
        teff_k=teff_k,
        rstar_rsun=rstar_sun,
        scan_mode=scan_mode,
        r_comp_rjup=r_comp_rjup,
        secondary_snr=sec_snr,
        centroid_sigma=shift_sig,
        simbad_type=simbad_type,
        vsx_type=vsx_type,
        exofop_status=exofop_status,
        multisector_status=multisector_status,
        extra_sectors_checked=int(extra_sectors_checked),
        hlsp_source=src_hlsp
    )
    export_tools.export_ecsv_catalog(
        output_paths["candidates_csv"],
        output_paths["candidates_ecsv"]
    )

    if batch_mono_records is not None:
        is_mono_flag = bool((is_mono or is_inst_mono) and mono_epoch > 0.0)
        if is_mono_flag or is_perm or is_candidate_export_decision(decision):
            mono_rec = {
                "target_id": target_id,
                "epoch": float(mono_epoch),
                "is_mono_signal": is_mono_flag,
                "decision": decision,
                "ra": ra_deg,
                "dec": dec_deg,
                "best_t0": best_t0,
                "best_p": best_p,
                "best_depth": best_depth,
                "best_dur": best_dur,
                "best_sde": best_sde,
                "oe_ratio": oe_ratio,
                "sharpness": sharpness,
                "mono_snr": mono_snr,
                "teff_k": teff_k,
                "rstar_sun": rstar_sun,
                "scan_mode": scan_mode,
                "r_comp_rjup": r_comp_rjup,
                "secondary_snr": sec_snr,
                "centroid_sigma": shift_sig,
                "simbad_type": simbad_type,
                "vsx_type": vsx_type,
                "exofop_status": exofop_status,
                "multisector_status": multisector_status,
                "extra_sectors_checked": int(extra_sectors_checked),
                "hlsp_source": src_hlsp,
                "png_name": png_name,
                "fits_name": fits_name,
                "png_path": png_path,
                "fits_path": fits_path,
                "demoted": False
            }
            batch_mono_records.append(mono_rec)
            enforce_batch_synchronous_epoch_guard(batch_mono_records, output_paths, log_path)
            if mono_rec.get("demoted", False):
                decision = "rejected_instrumental"

    # Step 12: Delete arrays and invoke garbage collector to reclaim RAM
    del t_work
    del f_work
    del e_work
    del trend_work
    del detrended_work
    if phase_hr is not None:
        del phase_hr
    gc.collect()

    return decision


# ---------------------------------------------------------------------
# NAME: Single Star Exoplanet Detection Pipeline
# FORMULA: is_candidate = (sde >= SDE_THRESHOLD) and is_oe_valid and is_box
# WHAT IT DOES: Runs standard single-star synthetic vetting for legacy callers
# HOW IT HELPS: Keeps direct test callers working after pipeline upgrades
# QUANTITIES:
#   target_id : Target TIC star identifier (string)
#   ra        : Right ascension in degrees (float64, deg)
#   dec       : Declination in degrees (float64, deg)
#   decision  : Classification decision string (string)
# ---------------------------------------------------------------------
def scan_single_star(target_id, ra, dec):
    # Step 1: Check NASA Archive novelty status
    is_novel = data_fetch.check_nasa_tap_novelty(target_id)
    if not is_novel:
        return "rejected_known"

    # Step 2: Generate deterministic synthetic light curve and run full vetting
    output_paths = build_output_paths("")
    t, f = generate_simulated_star(3.52, 1.25, 0.012, 0.12, 0.0015)
    err = np.full_like(f, 0.0015, dtype=np.float64)
    meta = {
        "ra": float(ra),
        "dec": float(dec),
        "teff": 5778.0,
        "rstar": 1.0,
        "sector": 1,
        "ticid": 987654321
    }
    decision = evaluate_transit_signal(
        target_id,
        meta,
        t,
        f,
        err,
        output_paths,
        primary_mask_list=None,
        scan_mode="offline"
    )
    del t
    del f
    del err
    gc.collect()
    return decision


# ---------------------------------------------------------------------
# NAME: Stage A Mask-and-Strip Sibling Hunter
# FORMULA: f_residual = mask_all_known_tois(t, f)
# WHAT IT DOES: Streams TOI hosts, aligns and masks all known planets, and scans
# HOW IT HELPS: Discovers uncataloged companion planets around known TOIs
# QUANTITIES:
#   targets_count : Number of TOI systems to inspect (integer)
#   toi_override  : Specific TOI label to scan or empty string (string)
#   offline       : Use synthetic multi-planet benchmark when True (boolean)
#   output_paths  : Resolved output directory paths (dict)
#   found_count   : Number of candidate siblings detected (integer)
# ---------------------------------------------------------------------
def _has_exact_kv_token(text_val, token_val):
    start_idx = 0
    token_len = len(token_val)
    text_len = len(text_val)
    while True:
        found_idx = text_val.find(token_val, start_idx)
        if found_idx < 0:
            return False
        end_idx = found_idx + token_len
        if end_idx >= text_len or (not text_val[end_idx].isdigit()):
            return True
        start_idx = found_idx + 1


# Detect curl timeout failures with zero HTTP status.
def _is_timeout_http0_error(err_text):
    compact_txt = str(err_text or "").lower().replace(" ", "")
    if not _has_exact_kv_token(compact_txt, "rc=28"):
        return False
    return _has_exact_kv_token(compact_txt, "http=0")


# Increment consecutive timeout counter and stop after 3 timeouts.
def _record_target_timeout_and_should_stop(err_text, consecutive_timeouts, log_path):
    if _is_timeout_http0_error(err_text):
        next_count = consecutive_timeouts + 1
        if next_count >= 3:
            log_worker_event(
                log_path,
                "Error: Network unreachable (3 consecutive timeouts); stopping scan."
            )
            return next_count, True
        return next_count, False
    return 0, False


# Probe target host once before starting a live scan.
def run_live_preflight_probe(mode, log_path, offline=False):
    if offline:
        return True

    data_fetch.reset_network_route_log()
    if str(mode).strip().lower() == "ogle":
        probe_url = "https://ogle.astrouw.edu.pl/ogle4/ews/ews.html"
    else:
        probe_url = "https://mast.stsci.edu/api/v0.1/invoke"

    res = data_fetch.fetch_url_resilient(
        probe_url,
        connect_timeout=5,
        max_time=8,
        head_only=True
    )
    rc_val = int(res.get("rc", -1))
    http_val = int(res.get("http_code", 0))
    if rc_val == 0 and http_val > 0:
        log_worker_event(
            log_path,
            "Pre-flight check passed (" + probe_url + " -> HTTP " + str(http_val) + ")."
        )
        return True

    err_detail = str(res.get("stderr_error", "")).strip()
    warn_msg = (
        "Warning: Pre-flight probe failed for "
        + probe_url
        + " (rc="
        + str(rc_val)
        + ", http="
        + str(http_val)
        + ")."
    )
    if rc_val != 0 and len(err_detail) > 0:
        warn_msg = warn_msg + " Details: " + err_detail
    log_worker_event(log_path, warn_msg)
    return False


def _resolve_active_skip_set(output_paths, skip_scanned, skip_targets):
    if not skip_scanned:
        return set()
    if skip_targets is not None:
        return skip_targets
    return data_fetch.load_scanned_targets_from_ecsv(output_paths.get("candidates_ecsv", ""))


def _compute_refill_limits(targets_count, offset):
    """Return safe target count, hard max_attempts ceiling, and starting offset."""
    safe_targets = max(1, int(targets_count))
    max_attempts = max((safe_targets * 3), (safe_targets + 10))
    start_offset = max(0, int(offset))
    return safe_targets, max_attempts, start_offset


def _next_refill_count(safe_targets, completed_count, attempted_count, max_attempts):
    """Return next bounded batch request count or zero when complete or capped."""
    rem_targets = (int(safe_targets) - int(completed_count))
    rem_attempts = (int(max_attempts) - int(attempted_count))
    if rem_targets <= 0 or rem_attempts <= 0:
        return 0
    return min(rem_targets, rem_attempts)


def _log_refill_pass(log_path, completed_count, safe_targets, remaining, current_offset):
    """Write refill progress and requested replacement count to the worker log."""
    if int(remaining) == 1:
        target_word = "replacement target"
    else:
        target_word = "replacement targets"
    log_worker_event(
        log_path,
        "Refilling batch: "
        + str(int(completed_count))
        + "/"
        + str(int(safe_targets))
        + " completed, requesting "
        + str(int(remaining))
        + " "
        + target_word
        + " from offset="
        + str(int(current_offset))
        + "..."
    )


def _has_worker_ram_headroom(log_path, context_label):
    """Check RAM ceiling after garbage collection; log warning when exceeded."""
    if config.check_ram_limit():
        return True
    gc.collect()
    if config.check_ram_limit():
        return True
    log_worker_event(log_path, "Warning: Aborting " + str(context_label) + " due to RAM limit.")
    return False


def _advance_refill_offset_and_sync(slice_meta, prev_offset, total_skipped, scan_meta):
    """Advance offset, accumulate skipped count, and update scan_meta in place."""
    pass_skipped = int(slice_meta.get("skipped_count", 0))
    new_total_skipped = (int(total_skipped) + pass_skipped)
    raw_next = int(slice_meta.get("next_offset", prev_offset))
    did_advance = (raw_next > int(prev_offset))
    if did_advance:
        next_offset = raw_next
    else:
        next_offset = int(prev_offset)
    if isinstance(scan_meta, dict):
        scan_meta.update(slice_meta)
        scan_meta["next_offset"] = next_offset
        scan_meta["skipped_count"] = new_total_skipped
    return pass_skipped, new_total_skipped, next_offset, did_advance


def _mark_target_completed(active_skip, skip_scanned, target_id):
    """Record a completed target ID in active_skip when skip_scanned is active."""
    if bool(skip_scanned) and isinstance(active_skip, set) and len(str(target_id)) > 0:
        active_skip.add(str(target_id))


def scan_toi_siblings(
    targets_count,
    toi_override,
    offline,
    output_paths,
    sector=0,
    dataset_url="",
    offset=0,
    order="reverse",
    skip_targets=None,
    skip_scanned=True,
    scan_meta=None
):
    # Step 1: Load requested TOI or dataset batch with bounded replacement refill
    log_path = output_paths["log_file"]
    data_fetch.set_telemetry_log_path(log_path)
    safe_targets, max_attempts, current_offset = _compute_refill_limits(targets_count, offset)
    has_override = bool(toi_override and len(str(toi_override).strip()) > 0)
    allow_refill = (not offline) and (not has_override)
    active_skip = set(_resolve_active_skip_set(output_paths, skip_scanned, skip_targets))
    seen_in_run = set()

    found_count = 0
    completed_count = 0
    attempted_count = 0
    total_skipped = 0
    seen_stars = _init_tess_pixel_seen_list(
        output_paths,
        "sibling",
        active_sector=sector,
        skip_scanned=skip_scanned
    )
    consecutive_timeouts = 0
    latest_total = 0
    latest_release = ""
    pass_idx = 0
    timeout_stopped = False
    ram_exceeded = False

    while True:
        remaining = _next_refill_count(safe_targets, completed_count, attempted_count, max_attempts)
        if remaining <= 0:
            break

        if (not offline) and (not _has_worker_ram_headroom(log_path, "remaining TOI sibling batch")):
            ram_exceeded = True
            break

        prev_offset = current_offset
        slice_meta = {
            "skipped_count": 0,
            "next_offset": prev_offset,
            "total_count": latest_total,
            "latest_release_id": latest_release
        }
        did_advance = False

        if has_override:
            log_worker_event(log_path, "Looking up target " + toi_override + "...")
            one_item = data_fetch.fetch_single_toi_by_name(toi_override, offline=offline)
            if one_item is not None:
                toi_list = [one_item]
            else:
                toi_list = []
            _log_queue_summary(log_path, skip_scanned, 0, len(toi_list), prev_offset)
            if isinstance(scan_meta, dict):
                scan_meta.update(slice_meta)
        else:
            if pass_idx == 0:
                log_worker_event(log_path, "Querying TOI catalog (limit=" + str(remaining) + ")...")
            else:
                _log_refill_pass(log_path, completed_count, safe_targets, remaining, current_offset)
            fetch_skip = set(active_skip)
            fetch_skip.update(seen_in_run)
            toi_list = data_fetch.fetch_toi_targets_for_dataset(
                limit=remaining,
                sector=sector,
                dataset_url=dataset_url,
                offline=offline,
                offset=prev_offset,
                order=order,
                skip_targets=fetch_skip,
                scan_meta=slice_meta
            )
            latest_total = slice_meta.get("total_count", latest_total)
            latest_release = slice_meta.get("latest_release_id", latest_release)
            skipped_n, total_skipped, current_offset, did_advance = _advance_refill_offset_and_sync(
                slice_meta,
                prev_offset,
                total_skipped,
                scan_meta
            )
            _log_queue_summary(log_path, skip_scanned, skipped_n, len(toi_list), prev_offset)
            if len(toi_list) == 0:
                if pass_idx > 0:
                    log_worker_event(
                        log_path,
                        "Refill stopped: TOI catalog returned 0 additional targets (offset=" + str(current_offset) + ")."
                    )
                break

        for entry in toi_list:
            if completed_count >= safe_targets or attempted_count >= max_attempts:
                break
            if (not offline) and (not _has_worker_ram_headroom(log_path, "remaining TOI sibling batch")):
                ram_exceeded = True
                break
            attempted_count = (attempted_count + 1)

            tic_id = str(entry.get("tic_id", ""))
            toi_id = str(entry.get("toi", ""))
            label = tic_id + "_TOI_" + str(toi_id)
            if label in seen_in_run or tic_id in seen_in_run:
                continue
            seen_in_run.add(label)
            if len(tic_id) > 0:
                seen_in_run.add(tic_id)

            update_pipeline_state(
                "running",
                label,
                output_paths["candidates_csv"],
                output_paths["state_json"],
                "sibling"
            )

            # Step 2: Acquire real FITS light curve in live mode or 2-planet mock offline
            if offline:
                p_b = 3.20
                t0_b = 1.15
                dur_b = 0.11
                t, f = generate_simulated_two_planet_star(
                    p_b, t0_b, dur_b,
                    7.90, 2.60, 0.009, 0.15, 0.0012
                )
                err = np.full_like(f, 0.0012, dtype=np.float64)
                meta = {
                    "ra": entry["ra"],
                    "dec": entry["dec"],
                    "teff": entry.get("teff", 0.0),
                    "rstar": entry.get("rstar", 0.0),
                    "sector": 1,
                    "ticid": entry["tid"],
                    "is_simulated": True
                }
                mask_list = [{"toi": toi_id, "period": p_b, "epoch": t0_b, "duration": dur_b}]
            else:
                fits_url = str(entry.get("fits_url", "")).strip()
                if len(fits_url) == 0:
                    fits_url = data_fetch.resolve_tic_fits_url(tic_id, preferred_sector=sector)
                if len(fits_url) == 0:
                    mast_err = data_fetch.get_last_mast_error()
                    if len(mast_err) == 0:
                        log_worker_event(log_path, "Fetch failed (no public _lc.fits URL) for " + tic_id + ".")
                    consecutive_timeouts, should_stop = _record_target_timeout_and_should_stop(
                        mast_err,
                        consecutive_timeouts,
                        log_path
                    )
                    if should_stop:
                        timeout_stopped = True
                        break
                    continue

                log_worker_event(log_path, "Streaming FITS for " + label + ": " + fits_url)
                update_pipeline_state(
                    "running",
                    label,
                    output_paths["candidates_csv"],
                    output_paths["state_json"],
                    "sibling",
                    extra_fields={"active_url": fits_url}
                )
                stream, fetch_err = data_fetch.fetch_fits_to_ram_with_status(fits_url)
                if stream is None:
                    log_worker_event(
                        log_path,
                        "Fetch failed (" + fetch_err + ") for " + label + " | URL=" + fits_url + "."
                    )
                    consecutive_timeouts, should_stop = _record_target_timeout_and_should_stop(
                        fetch_err,
                        consecutive_timeouts,
                        log_path
                    )
                    if should_stop:
                        timeout_stopped = True
                        break
                    continue
                consecutive_timeouts = 0
                t, f, err, meta = data_fetch.read_fits_light_curve_with_meta(stream)
                stream.close()
                del stream
                if t is None or len(t) < config.MIN_POINTS_REQUIRED:
                    log_worker_event(log_path, "Insufficient FITS cadences for " + label + " | URL=" + fits_url + ".")
                    continue

                if meta.get("ra", 0.0) == 0.0:
                    meta["ra"] = entry["ra"]
                if meta.get("dec", 0.0) == 0.0:
                    meta["dec"] = entry["dec"]
                if meta.get("teff", 0.0) == 0.0:
                    meta["teff"] = entry.get("teff", 0.0)
                if meta.get("rstar", 0.0) == 0.0:
                    meta["rstar"] = entry.get("rstar", 0.0)
                if meta.get("ticid", 0) == 0:
                    meta["ticid"] = entry["tid"]

                # Fetch ALL known TOIs belonging to this TIC star so all get masked cleanly
                mask_list = data_fetch.fetch_all_tois_for_tic(entry["tid"], offline=offline)
                if len(mask_list) == 0:
                    mask_list = [entry]

            if _check_and_log_pixel_duplicate(log_path, label, meta, seen_stars):
                del t
                del f
                del err
                gc.collect()
                continue

            # Step 3: Evaluate masked residual light curve for outer siblings
            decision = evaluate_transit_signal(
                label,
                meta,
                t,
                f,
                err,
                output_paths,
                primary_mask_list=mask_list,
                scan_mode="sibling",
                offline=offline
            )
            del t
            del f
            del err
            gc.collect()

            completed_count = (completed_count + 1)
            _mark_target_completed(active_skip, skip_scanned, tic_id)
            if decision in ("sibling_candidate", "planet_candidate", "anomaly_candidate", "monotransit_candidate"):
                found_count = (found_count + 1)

        if (not allow_refill) or timeout_stopped or ram_exceeded:
            break
        if completed_count >= safe_targets or attempted_count >= max_attempts:
            break
        if not did_advance:
            log_worker_event(
                log_path,
                "Refill stopped: TOI catalog offset did not advance (offset=" + str(prev_offset) + ")."
            )
            break
        pass_idx = (pass_idx + 1)

    return found_count


# ---------------------------------------------------------------------
# NAME: MAST Sector Blind Manifest Scanner
# FORMULA: slice = fetch_sector_manifest_slice(sector, offset, count)
# WHAT IT DOES: Streams TESS sector light curves via byte-range slicing
# HOW IT HELPS: Discovers unvetted periodic transits with real sky coordinates
# QUANTITIES:
#   sector        : TESS sector number (integer)
#   offset        : Manifest starting row offset (integer)
#   targets_count : Number of stars to scan (integer)
#   custom_url    : Optional direct MAST FITS URL override (string)
#   offline       : Use synthetic transit benchmark when True (boolean)
#   output_paths  : Resolved output directory paths (dict)
#   found_count   : Number of candidate discoveries detected (integer)
# ---------------------------------------------------------------------
def scan_sector_targets(
    sector,
    offset,
    targets_count,
    custom_url,
    offline,
    output_paths,
    dataset_url="",
    order="reverse",
    skip_targets=None,
    skip_scanned=True,
    scan_meta=None
):
    # Step 1: Build target list with bounded replacement refill for skipped live stars
    log_path = output_paths["log_file"]
    data_fetch.set_telemetry_log_path(log_path)
    safe_targets, max_attempts, current_offset = _compute_refill_limits(targets_count, offset)
    has_custom_url = bool(custom_url and len(str(custom_url).strip()) > 0)
    allow_refill = (not offline) and (not has_custom_url)
    active_skip = set(_resolve_active_skip_set(output_paths, skip_scanned, skip_targets))
    seen_in_run = set()

    found_count = 0
    completed_count = 0
    attempted_count = 0
    total_skipped = 0
    batch_mono_records = []
    seen_stars = _init_tess_pixel_seen_list(
        output_paths,
        "sector",
        active_sector=sector,
        skip_scanned=skip_scanned
    )
    consecutive_timeouts = 0
    latest_total = 0
    latest_release = int(sector)
    pass_idx = 0
    timeout_stopped = False
    ram_exceeded = False

    while True:
        remaining = _next_refill_count(safe_targets, completed_count, attempted_count, max_attempts)
        if remaining <= 0:
            break

        if (not offline) and (not _has_worker_ram_headroom(log_path, "remaining Sector batch")):
            ram_exceeded = True
            break

        prev_offset = current_offset
        slice_meta = {
            "skipped_count": 0,
            "next_offset": prev_offset,
            "total_count": latest_total,
            "latest_release_id": latest_release
        }
        did_advance = False
        target_items = []

        if has_custom_url:
            target_items.append(
                {
                    "tic_id": "TIC_CUSTOM",
                    "url": custom_url.strip(),
                    "sector": sector,
                    "source": "custom_url"
                }
            )
            _log_queue_summary(log_path, skip_scanned, 0, 1, prev_offset)
        else:
            if pass_idx == 0:
                log_worker_event(
                    log_path,
                    "Slicing TESS Sector " + str(sector) + " manifest (offset=" + str(prev_offset) + ", count=" + str(remaining) + ")..."
                )
            else:
                _log_refill_pass(log_path, completed_count, safe_targets, remaining, current_offset)
            fetch_skip = set(active_skip)
            fetch_skip.update(seen_in_run)
            target_items = data_fetch.fetch_sector_manifest_slice(
                sector=sector,
                offset=prev_offset,
                count=remaining,
                offline=offline,
                dataset_url=dataset_url,
                order=order,
                skip_targets=fetch_skip,
                scan_meta=slice_meta
            )
            latest_total = slice_meta.get("total_count", latest_total)
            latest_release = slice_meta.get("latest_release_id", latest_release)
            skipped_n, total_skipped, current_offset, did_advance = _advance_refill_offset_and_sync(
                slice_meta,
                prev_offset,
                total_skipped,
                scan_meta
            )
            _log_queue_summary(log_path, skip_scanned, skipped_n, len(target_items), prev_offset)
            if not offline:
                if len(target_items) == 0:
                    if pass_idx == 0:
                        if skipped_n == 0:
                            log_worker_event(
                                log_path,
                                "No TESS Sector " + str(sector) + " targets retrieved from MAST (network offline or empty); skipping synthetic fallback."
                            )
                        return 0
                    log_worker_event(
                        log_path,
                        "Refill stopped: Sector " + str(sector) + " manifest returned 0 additional targets (offset=" + str(current_offset) + ")."
                    )
                    break
                src_used = str(target_items[0].get("source", "mast_manifest"))
                log_worker_event(
                    log_path,
                    "Loaded " + str(len(target_items)) + " Sector " + str(sector) + " targets via " + src_used + "."
                )
            elif len(target_items) == 0:
                break

        for item in target_items:
            if completed_count >= safe_targets or attempted_count >= max_attempts:
                break
            if (not offline) and (not _has_worker_ram_headroom(log_path, "remaining Sector batch")):
                ram_exceeded = True
                break
            attempted_count = (attempted_count + 1)

            tic_id = str(item.get("tic_id", ""))
            if len(tic_id) > 0 and tic_id in seen_in_run:
                continue
            if len(tic_id) > 0:
                seen_in_run.add(tic_id)
            update_pipeline_state(
                "running",
                tic_id,
                output_paths["candidates_csv"],
                output_paths["state_json"],
                "sector",
                extra_fields={"active_url": item.get("url", "")}
            )

            # Step 2: Acquire real FITS with metadata headers or offline benchmark
            if offline:
                bench_id = "TIC_987654321"
                tic_id = bench_id
                seen_in_run.add(tic_id)
                t, f = generate_simulated_star(3.52, 1.25, 0.012, 0.12, 0.0015)
                err = np.full_like(f, 0.0015, dtype=np.float64)
                meta = {
                    "ra": 271.8281,
                    "dec": -28.4590,
                    "teff": 5778.0,
                    "rstar": 1.0,
                    "sector": sector,
                    "ticid": 987654321,
                    "is_simulated": True
                }
                active_mode = "sector"
            else:
                if item.get("source", "") != "custom_url":
                    is_novel = data_fetch.check_nasa_tap_novelty(tic_id)
                    if not is_novel:
                        log_worker_event(log_path, tic_id + " is already in NASA catalog. Skipping.")
                        continue

                log_worker_event(log_path, "Streaming MAST URL: " + item["url"])
                stream, fetch_err = data_fetch.fetch_fits_to_ram_with_status(item["url"])
                if stream is None:
                    log_worker_event(
                        log_path,
                        "Fetch failed (" + fetch_err + ") for " + tic_id + " | URL=" + item["url"] + "."
                    )
                    consecutive_timeouts, should_stop = _record_target_timeout_and_should_stop(
                        fetch_err,
                        consecutive_timeouts,
                        log_path
                    )
                    if should_stop:
                        timeout_stopped = True
                        break
                    continue
                consecutive_timeouts = 0
                t, f, err, meta = data_fetch.read_fits_light_curve_with_meta(stream)
                stream.close()
                del stream
                if t is None or len(t) < config.MIN_POINTS_REQUIRED:
                    log_worker_event(log_path, "FITS stream empty or invalid for " + tic_id + " | URL=" + item["url"] + ".")
                    continue
                if meta.get("sector", 0) == 0:
                    meta["sector"] = sector
                if meta.get("ticid", 0) == 0:
                    clean_digits = tic_id.replace("TIC_", "")
                    if clean_digits.isdigit():
                        meta["ticid"] = int(clean_digits)
                if tic_id == "TIC_CUSTOM" and int(meta.get("ticid", 0)) > 0:
                    tic_id = "TIC_" + str(int(meta["ticid"]))
                    seen_in_run.add(tic_id)
                active_mode = "sector"

            if _check_and_log_pixel_duplicate(log_path, tic_id, meta, seen_stars):
                del t
                del f
                del err
                gc.collect()
                continue

            # Step 3: Run full photometry and transit detection pipeline
            decision = evaluate_transit_signal(
                tic_id,
                meta,
                t,
                f,
                err,
                output_paths,
                primary_mask_list=None,
                scan_mode=active_mode,
                batch_mono_records=batch_mono_records,
                offline=offline
            )
            del t
            del f
            del err
            gc.collect()

            completed_count = (completed_count + 1)
            _mark_target_completed(active_skip, skip_scanned, tic_id)
            if decision in ("planet_candidate", "anomaly_candidate", "monotransit_candidate"):
                found_count = (found_count + 1)

        if (not allow_refill) or timeout_stopped or ram_exceeded:
            break
        if completed_count >= safe_targets or attempted_count >= max_attempts:
            break
        if not did_advance:
            log_worker_event(
                log_path,
                "Refill stopped: Sector manifest offset did not advance (offset=" + str(prev_offset) + ")."
            )
            break
        pass_idx = (pass_idx + 1)

    enforce_batch_synchronous_epoch_guard(batch_mono_records, output_paths, log_path)
    for mono_rec in batch_mono_records:
        if mono_rec.get("demoted", False):
            found_count = max(0, (found_count - 1))

    return found_count


# ---------------------------------------------------------------------
# NAME: Faint Star 1D HLSP Scanner (QLP / TGLC)
# FORMULA: t, f, err, meta = parse_hlsp_lightcurve(stream)
# WHAT IT DOES: Scans MAST QLP and TGLC light curves for faint-star transits
# HOW IT HELPS: Finds exoplanets around dim M-dwarfs and dense galactic stars
# QUANTITIES:
#   sector        : TESS sector integer
#   offset        : Zero-based manifest target offset (integer)
#   targets_count : Maximum HLSP targets to analyze (integer)
#   custom_url    : Optional user-provided direct HLSP FITS HTTPS URL
#   offline       : Run synthetic offline benchmark when True (boolean)
#   output_paths  : Resolved output directory dictionary
#   found_count   : Count of faint-star candidates discovered (integer)
# ---------------------------------------------------------------------
def scan_faint_hlsp_targets(
    sector,
    offset,
    targets_count,
    custom_url,
    offline,
    output_paths,
    dataset_url="",
    order="reverse",
    skip_targets=None,
    skip_scanned=True,
    scan_meta=None
):
    # Step 1: Resolve custom URL or QLP/TGLC dataset with bounded replacement refill
    log_path = output_paths["log_file"]
    data_fetch.set_telemetry_log_path(log_path)
    safe_targets, max_attempts, current_offset = _compute_refill_limits(targets_count, offset)
    has_custom_url = bool(custom_url and len(str(custom_url).strip()) > 0)
    allow_refill = (not offline) and (not has_custom_url)
    active_skip = set(_resolve_active_skip_set(output_paths, skip_scanned, skip_targets))
    seen_in_run = set()

    found_count = 0
    completed_count = 0
    attempted_count = 0
    total_skipped = 0
    batch_mono_records = []
    seen_stars = None
    consecutive_timeouts = 0
    latest_total = 0
    latest_release = int(sector)
    pass_idx = 0
    timeout_stopped = False
    ram_exceeded = False

    while True:
        remaining = _next_refill_count(safe_targets, completed_count, attempted_count, max_attempts)
        if remaining <= 0:
            break

        if (not offline) and (not _has_worker_ram_headroom(log_path, "remaining Faint HLSP batch")):
            ram_exceeded = True
            break

        prev_offset = current_offset
        slice_meta = {
            "skipped_count": 0,
            "next_offset": prev_offset,
            "total_count": latest_total,
            "latest_release_id": latest_release
        }
        did_advance = False
        target_items = []

        if has_custom_url:
            target_items.append(
                {
                    "tic_id": "TIC_CUSTOM",
                    "url": custom_url.strip(),
                    "sector": sector,
                    "hlsp_source": "QLP",
                    "source": "custom_url"
                }
            )
            _log_queue_summary(log_path, skip_scanned, 0, 1, prev_offset)
        else:
            if pass_idx == 0:
                log_worker_event(
                    log_path,
                    "Slicing Faint Star HLSP (QLP/TGLC) Sector "
                    + str(sector)
                    + " (offset="
                    + str(prev_offset)
                    + ", count="
                    + str(remaining)
                    + ")..."
                )
            else:
                _log_refill_pass(log_path, completed_count, safe_targets, remaining, current_offset)
            fetch_skip = set(active_skip)
            fetch_skip.update(seen_in_run)
            target_items = data_fetch.fetch_faint_hlsp_targets(
                sector=sector,
                offset=prev_offset,
                count=remaining,
                offline=offline,
                dataset_url=dataset_url,
                order=order,
                skip_targets=fetch_skip,
                scan_meta=slice_meta
            )
            latest_total = slice_meta.get("total_count", latest_total)
            latest_release = slice_meta.get("latest_release_id", latest_release)
            skipped_n, total_skipped, current_offset, did_advance = _advance_refill_offset_and_sync(
                slice_meta,
                prev_offset,
                total_skipped,
                scan_meta
            )
            _log_queue_summary(log_path, skip_scanned, skipped_n, len(target_items), prev_offset)
            if not offline:
                if len(target_items) == 0:
                    if pass_idx == 0:
                        if skipped_n == 0:
                            log_worker_event(
                                log_path,
                                "No live QLP/TGLC HLSP targets retrieved (archive unreachable or empty); skipping synthetic fallback."
                            )
                        return 0
                    log_worker_event(
                        log_path,
                        "Refill stopped: HLSP catalog returned 0 additional targets (offset=" + str(current_offset) + ")."
                    )
                    break
                if pass_idx == 0:
                    fb_sec = int(target_items[0].get("fallback_from_sector", 0))
                    if fb_sec > 0:
                        log_worker_event(
                            log_path,
                            "No QLP/TGLC HLSP files released for Sector "
                            + str(fb_sec)
                            + "; auto-querying latest released HLSP sector (Sector 55)"
                        )
            elif len(target_items) == 0:
                break

        if seen_stars is None:
            eff_faint_sec = sector
            if len(target_items) > 0:
                try:
                    eff_faint_sec = int(target_items[0].get("sector", sector))
                except Exception:
                    eff_faint_sec = sector
            seen_stars = _init_tess_pixel_seen_list(
                output_paths,
                "faint",
                active_sector=eff_faint_sec,
                skip_scanned=skip_scanned
            )

        for item in target_items:
            if completed_count >= safe_targets or attempted_count >= max_attempts:
                break
            if (not offline) and (not _has_worker_ram_headroom(log_path, "remaining Faint HLSP batch")):
                ram_exceeded = True
                break
            attempted_count = (attempted_count + 1)

            tic_id = str(item.get("tic_id", "TIC_UNKNOWN"))
            if len(tic_id) > 0 and tic_id in seen_in_run:
                continue
            if len(tic_id) > 0:
                seen_in_run.add(tic_id)
            hlsp_src = str(item.get("hlsp_source", "QLP"))
            actual_sec = int(item.get("sector", sector))
            update_pipeline_state(
                "running",
                tic_id,
                output_paths["candidates_csv"],
                output_paths["state_json"],
                "faint",
                extra_fields={"active_url": item.get("url", "")}
            )

            # Step 2: Stream live HLSP FITS bytes into RAM or synthesize offline benchmark
            if offline:
                t, f = generate_simulated_star(4.15, 1.10, 0.014, 0.14, 0.0020)
                err = np.full_like(f, 0.0020, dtype=np.float64)
                meta = {
                    "ra": 269.4453,
                    "dec": 13.5436,
                    "teff": 4450.0,
                    "rstar": 0.72,
                    "sector": actual_sec,
                    "ticid": 5114860,
                    "hlsp_source": hlsp_src,
                    "is_simulated": True
                }
                if tic_id == "TIC_UNKNOWN":
                    tic_id = "TIC_5114860"
                active_mode = "faint"
            else:
                if tic_id.startswith("TIC_") and item.get("source", "") != "custom_url":
                    is_novel = data_fetch.check_nasa_tap_novelty(tic_id)
                    if not is_novel:
                        log_worker_event(log_path, tic_id + " is already in NASA catalog. Skipping.")
                        continue

                log_worker_event(log_path, "Streaming " + hlsp_src + " URL: " + item["url"])
                stream, fetch_err = data_fetch.fetch_fits_to_ram_with_status(item["url"])
                if stream is None:
                    log_worker_event(
                        log_path,
                        "Fetch failed (" + fetch_err + ") for " + tic_id + " | URL=" + item["url"] + "."
                    )
                    consecutive_timeouts, should_stop = _record_target_timeout_and_should_stop(
                        fetch_err,
                        consecutive_timeouts,
                        log_path
                    )
                    if should_stop:
                        timeout_stopped = True
                        break
                    continue
                consecutive_timeouts = 0
                t, f, err, meta = data_fetch.parse_hlsp_lightcurve(stream)
                stream.close()
                del stream
                if t is None or len(t) < config.MIN_POINTS_REQUIRED:
                    log_worker_event(log_path, "HLSP FITS empty or invalid for " + tic_id + " | URL=" + item["url"] + ".")
                    continue
                if meta.get("sector", 0) == 0:
                    meta["sector"] = actual_sec
                parsed_src = str(meta.get("hlsp_source", "")).strip()
                if len(parsed_src) > 0:
                    hlsp_src = parsed_src
                else:
                    meta["hlsp_source"] = hlsp_src
                if int(meta.get("ticid", 0)) > 0 and (tic_id.startswith("GAIA_") or tic_id == "TIC_CUSTOM" or tic_id == "TIC_UNKNOWN"):
                    tic_id = "TIC_" + str(int(meta["ticid"]))
                    seen_in_run.add(tic_id)
                active_mode = "faint"

            if _check_and_log_pixel_duplicate(log_path, tic_id, meta, seen_stars):
                del t
                del f
                del err
                gc.collect()
                continue

            # Step 3: Run shared transit physics and vetting stages
            decision = evaluate_transit_signal(
                tic_id,
                meta,
                t,
                f,
                err,
                output_paths,
                primary_mask_list=None,
                scan_mode=active_mode,
                batch_mono_records=batch_mono_records,
                offline=offline,
                hlsp_source=hlsp_src
            )
            del t
            del f
            del err
            gc.collect()

            completed_count = (completed_count + 1)
            _mark_target_completed(active_skip, skip_scanned, tic_id)
            if decision in ("planet_candidate", "known_ctoi_match", "anomaly_candidate", "monotransit_candidate"):
                found_count = (found_count + 1)

        if (not allow_refill) or timeout_stopped or ram_exceeded:
            break
        if completed_count >= safe_targets or attempted_count >= max_attempts:
            break
        if not did_advance:
            log_worker_event(
                log_path,
                "Refill stopped: HLSP catalog offset did not advance (offset=" + str(prev_offset) + ")."
            )
            break
        pass_idx = (pass_idx + 1)

    enforce_batch_synchronous_epoch_guard(batch_mono_records, output_paths, log_path)
    for mono_rec in batch_mono_records:
        if mono_rec.get("demoted", False):
            found_count = max(0, (found_count - 1))

    return found_count


# ---------------------------------------------------------------------
# NAME: Roman-Cadence Microlensing Anomaly Scanner
# FORMULA: f_norm = f_raw / f_wing_base; anom_days = anom_pts * median_dt
# WHAT IT DOES: Normalizes outer wings to 1.0, fits PSPL, and writes Roman FITS
# HOW IT HELPS: Validates Roman Galactic Bulge Survey anomaly detection accuracy
# QUANTITIES:
#   targets_count : Number of microlensing events to process (integer)
#   output_paths  : Resolved output directory paths (dict)
#   found_count   : Number of anomalous planetary events flagged (integer)
# ---------------------------------------------------------------------
def scan_microlensing_targets(targets_count, output_paths, offline=False):
    # Require explicit offline flag before generating synthetic Roman events.
    if not offline:
        log_worker_event(
            output_paths["log_file"],
            "Error: Roman synthetic benchmark requires offline=True; live microlensing scan stopped without ROMAN_SIM injection."
        )
        return 0

    # Step 1: Import shared Roman lab binary-lens simulator
    from lab.demonstration.simulate import simulate_light_curve

    log_path = output_paths["log_file"]
    found_count = 0
    safe_count = max(1, int(targets_count))

    for idx in range(safe_count):
        event_id = "ROMAN_SIM_" + str(idx + 1).zfill(3)
        update_pipeline_state(
            "running",
            event_id,
            output_paths["candidates_csv"],
            output_paths["state_json"],
            "microlensing",
            extra_fields={"active_url": "local://MulensModel/VBBL_Roman_Sim"}
        )

        # Step 2: Generate Roman-cadence planetary microlensing light curve
        t_start = time.time()
        raw_t, raw_f, raw_e, quality, _ = simulate_light_curve(
            kind="planet",
            seed=(42 + idx),
            cadence_minutes=30.0
        )

        # Clean quality flags without global median scaling so wings stay unshifted
        valid = np.isfinite(raw_t) & np.isfinite(raw_f) & np.isfinite(raw_e) & (raw_e > 0.0) & (quality == 0)
        t_clean = raw_t[valid]
        f_clean = raw_f[valid]
        e_clean = raw_e[valid]
        order = np.argsort(t_clean)
        t = t_clean[order]
        f_raw = f_clean[order]
        err_raw = e_clean[order]

        # Step 3: Perform initial PSPL fit, normalize by outer wings, then refit PSPL
        params_init, _ = transit_math.fit_microlensing_pspl(t, f_raw, err_raw)
        mag_obs, mag_err, f_base = transit_math.normalize_microlensing_baseline(
            t,
            f_raw,
            err_raw,
            t0_opt=params_init["t0_days"],
            tE_opt=params_init["tE_days"]
        )
        params, pspl_model = transit_math.fit_microlensing_pspl(t, mag_obs, mag_err)
        delta_chi2, max_sigma, run_points, is_anom, residuals = transit_math.detect_caustic_anomaly(
            t,
            mag_obs,
            mag_err,
            params
        )

        if is_anom:
            decision = "microlensing_anomaly"
            found_count = (found_count + 1)
        else:
            decision = "single_lens_like"

        # Step 4: Compute true anomaly duration in days and hours from median cadence
        if len(t) > 1:
            dt_days = float(np.median(np.diff(t)))
        else:
            dt_days = (30.0 / 1440.0)

        anom_duration_days = (float(run_points) * dt_days)
        anom_hours = (anom_duration_days * 24.0)
        max_mag = float(np.max(mag_obs))
        amp_excess = (max_mag - 1.0)

        elapsed_s = round(time.time() - t_start, 2)
        ram_mb = round(get_worker_ram_mb(), 2)
        log_worker_event(
            log_path,
            event_id
            + " -> "
            + decision
            + " | Base="
            + str(round(f_base, 4))
            + " | MaxMag="
            + str(round(max_mag, 2))
            + "x | u0="
            + str(round(params["u0"], 4))
            + " | tE="
            + str(round(params["tE_days"], 2))
            + "d | AnomDur="
            + str(round(anom_hours, 2))
            + "h ("
            + str(run_points)
            + " pts) | BaseMAD=1.00 | PeakSig="
            + str(round(max_sigma, 2))
            + " | RAM="
            + str(ram_mb)
            + "MB ("
            + str(elapsed_s)
            + "s)"
        )

        # Step 5: Export 3-panel plot and Roman FITS table into permanent/simulated/ or temp/
        _, perm_dir, temp_dir = _resolve_tier_dirs(output_paths)
        png_file = event_id + ".png"
        is_perm_mic = is_permanent_export_decision(decision)
        cls_info = classify_saved_target(
            event_id,
            None,
            {"scan_mode": "microlensing", "hlsp_source": "ROMAN", "telescop": "ROMAN", "is_simulated": True}
        )
        sub_cat = cls_info["category"]
        if is_perm_mic:
            perm_sub_dir = os.path.join(perm_dir, sub_cat)
            os.makedirs(perm_sub_dir, exist_ok=True)
            png_name = "permanent/" + sub_cat + "/" + png_file
            png_path = os.path.join(perm_sub_dir, png_file)
        else:
            png_name = "temp/" + png_file
            png_path = os.path.join(temp_dir, png_file)

        export_tools.save_microlensing_three_panel_plot(
            t,
            mag_obs,
            mag_err,
            pspl_model,
            residuals,
            event_id,
            decision,
            png_path,
            params=params
        )

        fits_name = "none.fits"
        if is_perm_mic:
            perm_sub_dir = os.path.join(perm_dir, sub_cat)
            os.makedirs(perm_sub_dir, exist_ok=True)
            fits_file = "hlsp_exo_" + event_id.lower() + ".fits"
            fits_name = "permanent/" + sub_cat + "/" + fits_file
            fits_path = os.path.join(perm_sub_dir, fits_file)
            roman_cards = {
                "OBJECT": event_id,
                "RA_OBJ": 268.9102,
                "DEC_OBJ": -28.1122,
                "T0_D": round(params["t0_days"], 5),
                "TE_D": round(params["tE_days"], 4),
                "U0": round(params["u0"], 5),
                "MAX_MAG": round(max_mag, 4),
                "MAX_SIG": round(max_sigma, 2),
                "ANOM_PTS": int(run_points),
                "ANOM_HR": round(anom_hours, 3),
                "BASE_MAD": 1.0,
                "ANOM_CHI2": round(float(delta_chi2), 2),
                "SCANMODE": "microlensing",
                "SIMULAT": True,
                "DISPOS": decision
            }
            export_tools.save_microlensing_fits_table(
                fits_path,
                t,
                mag_obs,
                mag_err,
                pspl_model,
                residuals,
                event_id,
                header_cards=roman_cards
            )

        export_tools.save_candidates_csv_row(
            output_paths["candidates_csv"],
            event_id,
            268.9102,
            -28.1122,
            params["t0_days"],
            params["tE_days"],
            amp_excess,
            anom_duration_days,
            max_sigma,
            decision,
            png_name,
            fits_name,
            oe_ratio=1.0,
            box_sharpness=1.0,
            mono_snr=max_sigma,
            teff_k=0.0,
            rstar_rsun=0.0,
            scan_mode="microlensing",
            r_comp_rjup=0.0,
            secondary_snr=0.0,
            centroid_sigma=0.0,
            simbad_type="skipped",
            vsx_type="skipped",
            exofop_status="skipped",
            multisector_status="skipped",
            extra_sectors_checked=0,
            hlsp_source="ROMAN"
        )
        export_tools.export_ecsv_catalog(
            output_paths["candidates_csv"],
            output_paths["candidates_ecsv"]
        )

        del t
        del f_raw
        del err_raw
        del mag_obs
        del mag_err
        del pspl_model
        del residuals
        gc.collect()

    return found_count


# ---------------------------------------------------------------------
# NAME: Live OGLE Bulge Microlensing Scanner (EWS + VBMicrolensing + emcee)
# FORMULA: decision in {microlensing_wing_anomaly, ffp_candidate, microlensing_anomaly, pspl_normal}
# WHAT IT DOES: Fetches live OGLE EWS alerts and fits blended PSPL posteriors
# HOW IT HELPS: Detects real galactic bulge FFPs and wide planetary wing anomalies
# QUANTITIES:
#   targets_count : Maximum number of OGLE alerts to analyze (integer)
#   custom_url    : Optional user-provided direct OGLE phot.dat URL (string)
#   offline       : Fall back to Roman synthetic benchmark when True (boolean)
#   output_paths  : Resolved output directory dictionary (dict)
#   found_count   : Number of anomalous or FFP events flagged (integer)
# ---------------------------------------------------------------------
def _safe_worker_float(raw_val, default_val=0.0):
    if raw_val is None:
        return float(default_val)
    try:
        parsed = float(raw_val)
    except Exception:
        return float(default_val)
    if not math.isfinite(parsed):
        return float(default_val)
    return parsed


def _opt_pos_worker_float(raw_val):
    if raw_val is None:
        return None
    try:
        parsed = float(raw_val)
    except Exception:
        return None
    if (not math.isfinite(parsed)) or parsed <= 0.0:
        return None
    return parsed


def compute_microlensing_physics_enrichment(
    fit_res,
    cls_res,
    decision,
    s_val=None,
    q_val=None,
    theta_E_mas=None,
    mu_rel_mas_yr=None,
    theta_star_mas=None,
    rho=None,
    t0_2=None,
    u0_2=None,
    u1_ld=0.0
):
    """Compute optional binary topology, lens weighing, 1L2S veto, and short-FFP metrics."""
    out = {}
    t_arr = np.asarray(fit_res.get("t_sorted", []), dtype=np.float64)
    f_arr = np.asarray(fit_res.get("flux_norm", []), dtype=np.float64)
    e_arr = np.asarray(fit_res.get("err_norm", []), dtype=np.float64)
    resid_arr = np.asarray(cls_res.get("resid_sigma", []), dtype=np.float64)
    t0_1 = float(fit_res.get("t0_days", 0.0))
    u0_1 = max(abs(float(fit_res.get("u0", 0.5))), 1e-4)
    te_days = float(fit_res.get("tE_days", 10.0))
    max_mag = float(fit_res.get("max_mag", 1.0))
    dchi2_flat = float(fit_res.get("delta_chi2_vs_flat", 0.0))

    # 1. Binary caustic topology and close/wide mirror seeds
    s_pos = _opt_pos_worker_float(s_val)
    q_pos = _opt_pos_worker_float(q_val)
    if s_pos is not None and q_pos is not None:
        topo = microlensing_physics.classify_binary_topology(s_pos, q_pos, a_max_obs=max_mag)
        out["binary_topology"] = topo["topology"]
        out["u_c"] = topo["u_c"]
        out["s_mirror"] = topo["s_mirror"]
        out["s_w"] = topo["s_w"]
        out["blend_warning"] = topo["blend_warning"]
        out["binary_warning"] = topo["warning"]

    # 2. Physical lens weighing when theta_E (or proxy) and pi_E are available
    pi_e_val = _opt_pos_worker_float(fit_res.get("pi_E"))
    if pi_e_val is None:
        pien_v = _safe_worker_float(fit_res.get("piEN", 0.0), 0.0)
        piee_v = _safe_worker_float(fit_res.get("piEE", 0.0), 0.0)
        pie_norm = math.hypot(pien_v, piee_v)
        if pie_norm > 0.0:
            pi_e_val = pie_norm

    te_mas_pos = _opt_pos_worker_float(theta_E_mas)
    mu_pos = _opt_pos_worker_float(mu_rel_mas_yr)
    tstar_pos = _opt_pos_worker_float(theta_star_mas)
    rho_pos = _opt_pos_worker_float(rho)
    has_theta_e_input = (
        (te_mas_pos is not None)
        or (tstar_pos is not None and rho_pos is not None)
        or (mu_pos is not None and te_days > 0.0)
    )
    if pi_e_val is not None and has_theta_e_input:
        phys = microlensing_physics.solve_lens_physical_params(
            theta_E_mas=te_mas_pos,
            pi_E=pi_e_val,
            mu_rel_mas_yr=mu_pos,
            t_E_days=te_days,
            q=q_pos,
            s=s_pos,
            D_s_kpc=8.0,
            theta_star_mas=tstar_pos,
            rho=rho_pos
        )
        out["theta_E_mas"] = phys["theta_E_mas"]
        out["pi_E"] = phys["pi_E"]
        out["M_Msun"] = phys["M_Msun"]
        out["D_l_kpc"] = phys["D_l_kpc"]
        out["r_E_AU"] = phys["r_E_AU"]
        out["r_perp_AU"] = phys["r_perp_AU"]
        out["M_p_Mearth"] = phys["M_p_Mearth"]

    # 3. Binary-source 1L2S false-positive check for smooth positive anomalies
    is_anom_dec = str(decision) in (
        "microlensing_anomaly",
        "microlensing_wing_anomaly",
        "microlensing_parallax_anomaly",
    )
    sec_t0 = t0_2
    sec_u0 = u0_2
    if (sec_t0 is None or sec_u0 is None) and is_anom_dec and len(t_arr) >= 4 and len(resid_arr) == len(t_arr):
        pos_idx = int(np.argmax(resid_arr))
        if float(resid_arr[pos_idx]) >= 3.0:
            sec_t0 = float(t_arr[pos_idx])
            excess_flux = max(float(f_arr[pos_idx]) - float(fit_res.get("fb", 0.0)), 1.05)
            est_u0 = 1.0 / math.sqrt(max((excess_flux * excess_flux) - 1.0, 0.25))
            sec_u0 = max(0.01, min(2.0, est_u0))

    if sec_t0 is not None and sec_u0 is not None and len(t_arr) >= 4 and te_days > 0.0:
        try:
            bs_res = microlensing_physics.fit_binary_source_1l2s(
                t_arr,
                f_arr,
                e_arr,
                t0_1,
                u0_1,
                float(sec_t0),
                float(sec_u0),
                te_days
            )
            out["bs_1l2s_fp"] = bool(bs_res["is_binary_source_fp"])
            out["bs_1l2s_delta_chi2"] = float(bs_res["delta_chi2"])
        except Exception:
            pass

    # 4. Short-timescale (< 2.0 d) finite-source FFP evaluation and classification
    if te_days > 0.0 and te_days < microlensing_physics.SHORT_FFP_TE_MAX_DAYS:
        rho_eval = 0.0
        if rho_pos is not None:
            rho_eval = rho_pos
        k_mad_eval = max(1.0, _safe_worker_float(cls_res.get("base_mad", 1.0), 1.0))
        dchi2_eval = dchi2_flat / (k_mad_eval * k_mad_eval)
        peak_sig_eval = cls_res.get("peak_sig_flat")
        if peak_sig_eval is None and len(f_arr) > 0 and len(e_arr) == len(f_arr):
            fin_fe = np.isfinite(f_arr) & np.isfinite(e_arr) & (e_arr > 0.0)
            if bool(np.any(fin_fe)):
                f_fe = f_arr[fin_fe]
                e_fe = np.maximum(e_arr[fin_fe], 1e-6)
                flat_m = float(np.median(f_fe))
                peak_sig_eval = float(np.max((f_fe - flat_m) / (e_fe * k_mad_eval)))
        te_err_eval = fit_res.get("tE_err")
        rchi2_eval = fit_res.get("reduced_chi2")
        if cls_res.get("has_deep_neg_drop") is False:
            z_min_eval = None
        else:
            z_min_eval = cls_res.get("z_min_unity")
            if z_min_eval is None and len(f_arr) > 0 and len(e_arr) == len(f_arr):
                fin_fe = np.isfinite(f_arr) & np.isfinite(e_arr) & (e_arr > 0.0)
                if bool(np.any(fin_fe)):
                    f_fe = f_arr[fin_fe]
                    e_fe = np.maximum(e_arr[fin_fe], 1e-6)
                    z_min_eval = float(np.min((f_fe - 1.0) / (e_fe * k_mad_eval)))
        a_max_mod_eval = cls_res.get("a_max_model")
        if a_max_mod_eval is None:
            a_max_mod_eval = fit_res.get("a_max_model")
        bracket_eval = cls_res.get("has_two_sided_bracket")
        if bracket_eval is None and len(t_arr) > 0:
            fin_t = np.isfinite(t_arr)
            if bool(np.any(fin_t)):
                t_br = t_arr[fin_t]
                bracket_half = max(
                    microlensing_math.FFP_BRACKET_TE_MULT * max(te_days, 0.05),
                    microlensing_math.FFP_BRACKET_MIN_DAYS
                )
                has_left_br = bool(np.any((t_br < t0_1) & ((t0_1 - t_br) <= bracket_half)))
                has_right_br = bool(np.any((t_br > t0_1) & ((t_br - t0_1) <= bracket_half)))
                bracket_eval = has_left_br and has_right_br
        n_pos_3sig_eval = cls_res.get("n_pos_3sig")
        if n_pos_3sig_eval is None and len(f_arr) > 0 and len(e_arr) == len(f_arr):
            fin_fe = np.isfinite(f_arr) & np.isfinite(e_arr) & (e_arr > 0.0)
            if bool(np.any(fin_fe)):
                f_fe = f_arr[fin_fe]
                e_fe = np.maximum(e_arr[fin_fe], 1e-6)
                z_u_fe = (f_fe - 1.0) / (e_fe * k_mad_eval)
                n_pos_3sig_eval = int(
                    np.sum(np.isfinite(z_u_fe) & (z_u_fe >= microlensing_physics.SHORT_FFP_POS_EPOCH_Z_MIN))
                )
        fspl_peak_eval = None
        if len(t_arr) > 0:
            if len(t_arr) > 400:
                idx_sub = np.linspace(0, len(t_arr) - 1, 400, dtype=int)
                t_eval = t_arr[idx_sub]
            else:
                t_eval = t_arr
            fspl_curve = microlensing_physics.evaluate_fspl_ffp(
                t_eval,
                t0_1,
                u0_1,
                te_days,
                rho_eval,
                u1=float(u1_ld)
            )
            if len(fspl_curve) > 0 and bool(np.any(np.isfinite(fspl_curve))):
                fspl_peak_eval = float(np.nanmax(fspl_curve))
        unblended_peak_check = fspl_peak_eval
        for cand_pk in (cls_res.get("a_unblended_peak"), fit_res.get("fspl_peak_mag")):
            if cand_pk is not None:
                try:
                    cand_f = float(cand_pk)
                    if math.isfinite(cand_f):
                        if unblended_peak_check is None or cand_f > unblended_peak_check:
                            unblended_peak_check = cand_f
                except Exception:
                    pass
        raw_u0_fit = fit_res.get("u0")
        if raw_u0_fit is not None:
            try:
                u0_fit_abs = abs(float(raw_u0_fit))
                if math.isfinite(u0_fit_abs) and u0_fit_abs > 0.0:
                    u0_sq_fit = u0_fit_abs * u0_fit_abs
                    a_u0_fit = (u0_sq_fit + 2.0) / (u0_fit_abs * math.sqrt(u0_sq_fit + 4.0))
                    if math.isfinite(a_u0_fit):
                        if unblended_peak_check is None or a_u0_fit > unblended_peak_check:
                            unblended_peak_check = a_u0_fit
            except Exception:
                pass
        ffp_cls = microlensing_physics.classify_short_ffp_candidate(
            te_days,
            rho_eval,
            dchi2_eval,
            max_mag,
            peak_sig=peak_sig_eval,
            t_E_err=te_err_eval,
            reduced_chi2=rchi2_eval,
            z_min=z_min_eval,
            a_max_model=a_max_mod_eval,
            has_two_sided_bracket=bracket_eval,
            n_pos_3sig=n_pos_3sig_eval,
            fspl_peak_mag=unblended_peak_check
        )
        out["short_ffp_flag"] = bool(ffp_cls["is_ffp_candidate"])
        out["short_ffp_decision"] = ffp_cls["decision"]
        out["short_ffp_is_finite_source"] = bool(ffp_cls["is_finite_source"])
        out["short_ffp_rho"] = rho_eval
        if fspl_peak_eval is not None:
            out["fspl_peak_mag"] = fspl_peak_eval

    return out


def _evaluate_and_export_microlensing(
    event_id,
    t_in,
    f_in,
    e_in,
    output_paths,
    ra_val=268.9102,
    dec_val=-28.1122,
    t0_guess=None,
    u0_guess=None,
    tE_guess=None,
    fit_seed=42,
    seeing=None,
    sky=None,
    fit_telescop="OGLE",
    scan_mode="ogle",
    ml_sampler="emcee",
    protect_permanent=False,
    is_simulated=None,
    fit_profile="fast",
    mag_ref=None,
    s_val=None,
    q_val=None,
    theta_E_mas=None,
    mu_rel_mas_yr=None,
    theta_star_mas=None,
    rho=None,
    t0_2=None,
    u0_2=None,
    u1_ld=0.0
):
    log_path = output_paths["log_file"]
    t_start = time.time()
    clean_sampler = str(ml_sampler or "emcee").strip().lower()
    if clean_sampler not in ("emcee", "nested"):
        clean_sampler = "emcee"
    clean_profile = str(fit_profile or "fast").strip().lower()
    if clean_profile not in ("fast", "accurate"):
        clean_profile = "fast"

    if clean_sampler == "nested":
        fit_res = microlensing_math.fit_pspl_nested(
            t_in,
            f_in,
            e_in,
            t0_init=t0_guess,
            u0_init=u0_guess,
            tE_init=tE_guess,
            seed=fit_seed,
            seeing=seeing,
            sky=sky,
            fit_profile=clean_profile,
            ra_deg=ra_val,
            dec_deg=dec_val
        )
    else:
        fit_res = microlensing_math.fit_pspl_emcee(
            t_in,
            f_in,
            e_in,
            t0_init=t0_guess,
            u0_init=u0_guess,
            tE_init=tE_guess,
            seed=fit_seed,
            seeing=seeing,
            sky=sky,
            fit_profile=clean_profile,
            ra_deg=ra_val,
            dec_deg=dec_val
        )

    cls_res = microlensing_math.classify_microlensing_event(
        fit_res["t_sorted"],
        fit_res["flux_norm"],
        fit_res["err_norm"],
        fit_res,
        fit_res["pspl_model"],
        seeing=fit_res.get("seeing_sorted"),
        sky=fit_res.get("sky_sorted")
    )

    decision = cls_res["decision"]
    phys_enrich = compute_microlensing_physics_enrichment(
        fit_res,
        cls_res,
        decision,
        s_val=s_val,
        q_val=q_val,
        theta_E_mas=theta_E_mas,
        mu_rel_mas_yr=mu_rel_mas_yr,
        theta_star_mas=theta_star_mas,
        rho=rho,
        t0_2=t0_2,
        u0_2=u0_2,
        u1_ld=u1_ld
    )
    elapsed_s = round(time.time() - t_start, 2)
    ram_mb = round(get_worker_ram_mb(), 2)
    max_mag = float(fit_res["max_mag"])
    amp_excess = max_mag - 1.0
    max_sigma = float(max(cls_res["max_sigma"], cls_res["wing_max_sigma"]))
    run_pts = int(max(cls_res["run_points"], cls_res["wing_run_points"]))
    anom_days = float(cls_res["anom_duration_days"])
    anom_hours = float(cls_res["anom_hours"])
    k_mad = float(cls_res.get("base_mad", 1.0))
    see_r_val = float(cls_res.get("see_r", 0.0))
    reduced_chi2_val = float(fit_res.get("reduced_chi2", 0.0))
    auto_z_val = float(cls_res.get("auto_z", 0.0))
    dchi2_pie_val = float(fit_res.get("delta_chi2_parallax", 0.0))

    sampler_used = str(fit_res.get("sampler_used", clean_sampler))
    logz_val = fit_res.get("logz")
    logz_err_val = fit_res.get("logz_err")

    lnz_log_part = ""
    if logz_val is not None and math.isfinite(float(logz_val)):
        if logz_err_val is not None and math.isfinite(float(logz_err_val)):
            lnz_log_part = " | lnZ=" + format(float(logz_val), ".2f") + "±" + format(float(logz_err_val), ".2f")
        else:
            lnz_log_part = " | lnZ=" + format(float(logz_val), ".2f")

    see_log_part = ""
    if cls_res.get("has_seeing_data", False):
        see_log_part = " | SeeR=" + format(see_r_val, "+.3f")

    log_worker_event(
        log_path,
        event_id
        + " -> "
        + decision
        + " | Tel="
        + fit_telescop
        + " | Sampler="
        + sampler_used
        + lnz_log_part
        + " | tE="
        + str(round(fit_res["tE_days"], 2))
        + "+-"
        + str(round(fit_res["tE_err"], 2))
        + "d | u0="
        + str(round(fit_res["u0"], 4))
        + " | Chi2/dof="
        + format(reduced_chi2_val, ".2f")
        + " | AutoZ="
        + format(auto_z_val, ".2f")
        + " | dChi2_piE="
        + format(dchi2_pie_val, ".1f")
        + " | BaseMAD="
        + format(k_mad, ".2f")
        + see_log_part
        + " | WingSig="
        + str(round(cls_res["wing_max_sigma"], 2))
        + " | PeakSig="
        + str(round(max_sigma, 2))
        + " | RAM="
        + str(ram_mb)
        + "MB ("
        + str(elapsed_s)
        + "s)"
    )

    safe_tag = event_id.replace(" ", "_").replace("/", "_")
    _, perm_dir, temp_dir = _resolve_tier_dirs(output_paths)
    png_file = safe_tag + ".png"
    is_perm_ogle = is_permanent_export_decision(decision)
    cls_meta_ml = {
        "scan_mode": scan_mode,
        "hlsp_source": fit_telescop,
        "telescop": fit_telescop,
    }
    if is_simulated is not None:
        cls_meta_ml["is_simulated"] = bool(is_simulated)
    cls_info = classify_saved_target(event_id, None, cls_meta_ml)
    sub_cat = cls_info["category"]
    if sub_cat not in ("ogle", "roman", "simulated"):
        if cls_info["is_simulated"]:
            sub_cat = "simulated"
        else:
            sub_cat = "ogle"

    if is_perm_ogle:
        perm_sub_dir = os.path.join(perm_dir, sub_cat)
        os.makedirs(perm_sub_dir, exist_ok=True)
        tier_prefix = "permanent/" + sub_cat + "/"
        tier_dir = perm_sub_dir
    else:
        tier_prefix = "temp/"
        tier_dir = temp_dir

    png_name = tier_prefix + png_file
    png_path = os.path.join(tier_dir, png_file)

    t_rel_d = fit_res["t_sorted"] - float(fit_res["t0_days"])
    plot_params = {
        "t0_days": fit_res["t0_days"],
        "u0": fit_res["u0"],
        "tE_days": fit_res["tE_days"],
        "fs": fit_res.get("fs", 1.0),
        "fb": fit_res.get("fb", 0.0),
        "fs_frac": fit_res.get("fs_frac", 1.0),
        "chi2_best": fit_res.get("chi2_best", 0.0),
        "dof": fit_res.get("dof", 1),
        "reduced_chi2": reduced_chi2_val,
        "sampler_used": sampler_used,
        "mag_ref": mag_ref,
        "err_scale_k": fit_res.get("err_scale_k", 1.0),
        "delta_chi2": cls_res["delta_chi2"],
        "base_mad": k_mad,
        "parallax_active": bool(fit_res.get("parallax_active", False)),
        "piEN": fit_res.get("piEN", 0.0),
        "piEE": fit_res.get("piEE", 0.0),
        "delta_chi2_parallax": dchi2_pie_val,
        "ra_deg": ra_val,
        "dec_deg": dec_val,
        "t0_par": fit_res.get("t0_par", fit_res["t0_days"]),
        "u0_sign": fit_res.get("u0_sign", 1.0),
        "static_t0_days": fit_res.get("static_t0_days"),
        "static_u0": fit_res.get("static_u0"),
        "static_tE_days": fit_res.get("static_tE_days"),
        "static_fs": fit_res.get("static_fs"),
        "static_fb": fit_res.get("static_fb"),
        "source": fit_telescop
    }
    for p_key, p_val in phys_enrich.items():
        if p_val is not None:
            plot_params[p_key] = p_val
    export_tools.save_microlensing_three_panel_plot(
        fit_res["t_sorted"],
        fit_res["flux_norm"],
        fit_res["err_norm"],
        fit_res["pspl_model"],
        cls_res["resid_sigma"],
        event_id,
        decision,
        png_path,
        params=plot_params,
        source=fit_telescop,
        base_mad=k_mad
    )

    corner_name = ""
    post_samples = fit_res.get("posterior_samples")
    post_labels = fit_res.get("posterior_labels", ["t0 (d)", "tE (d)", "u0", "fs"])
    if post_samples is not None and len(post_samples) >= 4:
        corner_file = safe_tag + "_corner.png"
        corner_abs = os.path.join(tier_dir, corner_file)
        microlensing_math.save_posterior_corner_plot(
            post_samples,
            post_labels,
            corner_abs,
            event_id,
            sampler_used=sampler_used,
            logz=logz_val,
            logz_err=logz_err_val
        )
        corner_name = tier_prefix + corner_file

    fits_name = "none.fits"
    if is_perm_ogle:
        perm_sub_dir = os.path.join(perm_dir, sub_cat)
        os.makedirs(perm_sub_dir, exist_ok=True)
        fits_file = "hlsp_exo_" + safe_tag.lower() + ".fits"
        fits_name = "permanent/" + sub_cat + "/" + fits_file
        fits_path = os.path.join(perm_sub_dir, fits_file)
        if protect_permanent and os.path.isfile(fits_path):
            export_tools.update_fits_disposition_header(fits_path, decision)
        else:
            ogle_cards = {
                "OBJECT": event_id,
                "RA_OBJ": ra_val,
                "DEC_OBJ": dec_val,
                "T0_D": round(float(fit_res["t0_days"]), 5),
                "TE_D": round(float(fit_res["tE_days"]), 4),
                "U0": round(float(fit_res["u0"]), 5),
                "MAX_MAG": round(max_mag, 4),
                "MAX_SIG": round(max_sigma, 2),
                "BASE_MAD": round(k_mad, 3),
                "ANOM_CHI2": round(float(cls_res.get("anom_chi2", cls_res["delta_chi2"])), 2),
                "ANOM_PTS": run_pts,
                "ANOM_HR": round(anom_hours, 3),
                "HLSPSRC": fit_telescop,
                "SCANMODE": scan_mode,
                "DISPOS": decision,
                "SAMPLER": sampler_used,
                "RCHI2": round(reduced_chi2_val, 3),
                "AUTOZ": round(auto_z_val, 2),
                "DCHI2PIE": round(dchi2_pie_val, 1)
            }
            if mag_ref is not None and math.isfinite(float(mag_ref)):
                ogle_cards["MAG_REF"] = round(float(mag_ref), 4)
            if fit_res.get("parallax_active", False):
                ogle_cards["PIEN"] = round(float(fit_res.get("piEN", 0.0)), 4)
                ogle_cards["PIEE"] = round(float(fit_res.get("piEE", 0.0)), 4)
            if cls_info["is_simulated"]:
                ogle_cards["SIMULAT"] = True
            if logz_val is not None and math.isfinite(float(logz_val)):
                ogle_cards["LOGZ"] = round(float(logz_val), 4)
            if logz_err_val is not None and math.isfinite(float(logz_err_val)):
                ogle_cards["LOGZERR"] = round(float(logz_err_val), 4)
            if "binary_topology" in phys_enrich:
                ogle_cards["TOPO"] = str(phys_enrich["binary_topology"])[:12]
                ogle_cards["UC"] = round(float(phys_enrich["u_c"]), 4)
                ogle_cards["SMIRROR"] = round(float(phys_enrich["s_mirror"]), 4)
                ogle_cards["SW"] = round(float(phys_enrich["s_w"]), 4)
                ogle_cards["BLNDWARN"] = bool(phys_enrich["blend_warning"])
            if phys_enrich.get("M_Msun") is not None:
                ogle_cards["M_MSUN"] = round(float(phys_enrich["M_Msun"]), 4)
            if phys_enrich.get("D_l_kpc") is not None:
                ogle_cards["DL_KPC"] = round(float(phys_enrich["D_l_kpc"]), 3)
            if phys_enrich.get("r_E_AU") is not None:
                ogle_cards["RE_AU"] = round(float(phys_enrich["r_E_AU"]), 3)
            if phys_enrich.get("r_perp_AU") is not None:
                ogle_cards["RPERP"] = round(float(phys_enrich["r_perp_AU"]), 3)
            if phys_enrich.get("M_p_Mearth") is not None:
                ogle_cards["MP_ME"] = round(float(phys_enrich["M_p_Mearth"]), 2)
            if phys_enrich.get("theta_E_mas") is not None:
                ogle_cards["THETAE"] = round(float(phys_enrich["theta_E_mas"]), 5)
            if phys_enrich.get("pi_E") is not None:
                ogle_cards["PIE_ABS"] = round(float(phys_enrich["pi_E"]), 5)
            if "bs_1l2s_fp" in phys_enrich:
                ogle_cards["BS1L2S"] = bool(phys_enrich["bs_1l2s_fp"])
                ogle_cards["BS_DCHI2"] = round(float(phys_enrich["bs_1l2s_delta_chi2"]), 2)
            if "short_ffp_flag" in phys_enrich:
                ogle_cards["SFFP"] = bool(phys_enrich["short_ffp_flag"])
                ogle_cards["SFFP_RHO"] = round(float(phys_enrich["short_ffp_rho"]), 5)
            if phys_enrich.get("fspl_peak_mag") is not None:
                ogle_cards["FSPL_MAX"] = round(float(phys_enrich["fspl_peak_mag"]), 3)
            export_tools.save_microlensing_fits_table(
                fits_path,
                t_rel_d,
                fit_res["flux_norm"],
                fit_res["err_norm"],
                fit_res["pspl_model"],
                cls_res["resid_sigma"],
                event_id,
                header_cards=ogle_cards,
                telescop=fit_telescop
            )

    export_tools.save_candidates_csv_row(
        output_paths["candidates_csv"],
        event_id,
        ra_val,
        dec_val,
        fit_res["t0_days"],
        fit_res["tE_days"],
        amp_excess,
        anom_days,
        max_sigma,
        decision,
        png_name,
        fits_name,
        oe_ratio=1.0,
        box_sharpness=1.0,
        mono_snr=max_sigma,
        teff_k=0.0,
        rstar_rsun=0.0,
        scan_mode=scan_mode,
        r_comp_rjup=0.0,
        secondary_snr=cls_res["wing_max_sigma"],
        centroid_sigma=0.0,
        simbad_type="skipped",
        vsx_type="skipped",
        exofop_status="skipped",
        multisector_status="skipped",
        extra_sectors_checked=0,
        hlsp_source=fit_telescop
    )
    meta_json_path = output_paths.get(
        "microlensing_meta_json",
        os.path.join(output_paths["data_dir"], "microlensing_meta.json")
    )
    vetting.save_microlensing_meta_entry(
        meta_json_path,
        event_id,
        corner_path=corner_name,
        sampler_used=sampler_used,
        logz=logz_val,
        logz_err=logz_err_val,
        reduced_chi2=reduced_chi2_val,
        auto_z=auto_z_val,
        dchi2_pie=dchi2_pie_val,
        pien=fit_res.get("piEN"),
        piee=fit_res.get("piEE"),
        binary_topology=phys_enrich.get("binary_topology"),
        u_c=phys_enrich.get("u_c"),
        s_mirror=phys_enrich.get("s_mirror"),
        s_w=phys_enrich.get("s_w"),
        blend_warning=phys_enrich.get("blend_warning"),
        binary_warning=phys_enrich.get("binary_warning"),
        theta_E_mas=phys_enrich.get("theta_E_mas"),
        pi_E=phys_enrich.get("pi_E"),
        M_Msun=phys_enrich.get("M_Msun"),
        D_l_kpc=phys_enrich.get("D_l_kpc"),
        r_E_AU=phys_enrich.get("r_E_AU"),
        r_perp_AU=phys_enrich.get("r_perp_AU"),
        M_p_Mearth=phys_enrich.get("M_p_Mearth"),
        bs_1l2s_fp=phys_enrich.get("bs_1l2s_fp"),
        bs_1l2s_delta_chi2=phys_enrich.get("bs_1l2s_delta_chi2"),
        short_ffp_flag=phys_enrich.get("short_ffp_flag"),
        short_ffp_decision=phys_enrich.get("short_ffp_decision"),
        short_ffp_is_finite_source=phys_enrich.get("short_ffp_is_finite_source"),
        short_ffp_rho=phys_enrich.get("short_ffp_rho"),
        fspl_peak_mag=phys_enrich.get("fspl_peak_mag")
    )
    export_tools.export_ecsv_catalog(
        output_paths["candidates_csv"],
        output_paths["candidates_ecsv"],
        microlensing_meta_path=meta_json_path
    )

    del fit_res, cls_res
    gc.collect()
    return decision


def scan_ogle_microlensing_targets(
    targets_count,
    custom_url,
    offline,
    output_paths,
    dataset_url="",
    offset=0,
    order="reverse",
    skip_targets=None,
    skip_scanned=True,
    scan_meta=None,
    ml_sampler="emcee"
):
    # Step 1: Resolve custom URL, OGLE EWS batch with bounded refill, or offline benchmark
    from lab.demonstration.simulate import simulate_light_curve

    log_path = output_paths["log_file"]
    data_fetch.set_telemetry_log_path(log_path)
    safe_targets, max_attempts, current_offset = _compute_refill_limits(targets_count, offset)
    has_custom_url = bool(custom_url and len(str(custom_url).strip()) > 0)
    allow_refill = (not offline) and (not has_custom_url)
    active_skip = set(_resolve_active_skip_set(output_paths, skip_scanned, skip_targets))
    seen_in_run = set()

    found_count = 0
    completed_count = 0
    attempted_count = 0
    total_skipped = 0
    live_phot_requests = 0
    consecutive_timeouts = 0
    latest_total = 0
    latest_release = ""
    pass_idx = 0
    timeout_stopped = False
    ram_exceeded = False

    while True:
        remaining = _next_refill_count(safe_targets, completed_count, attempted_count, max_attempts)
        if remaining <= 0:
            break

        if (not offline) and (not _has_worker_ram_headroom(log_path, "remaining OGLE batch")):
            ram_exceeded = True
            break

        prev_offset = current_offset
        slice_meta = {
            "skipped_count": 0,
            "next_offset": prev_offset,
            "total_count": latest_total,
            "latest_release_id": latest_release
        }
        did_advance = False
        alerts = []

        if has_custom_url:
            alerts.append(
                {
                    "event_id": "OGLE-CUSTOM",
                    "ra": 266.4168,
                    "dec": -29.0078,
                    "t0_guess": None,
                    "tE_guess": None,
                    "u0_guess": None,
                    "phot_url": custom_url.strip(),
                    "alt_phot_url": "",
                    "source": "ogle_custom"
                }
            )
            _log_queue_summary(log_path, skip_scanned, 0, len(alerts), prev_offset)
        elif not offline:
            if pass_idx == 0:
                log_worker_event(log_path, "Fetching live OGLE-IV EWS microlensing alerts (count=" + str(remaining) + ")...")
            else:
                _log_refill_pass(log_path, completed_count, safe_targets, remaining, current_offset)
            fetch_skip = set(active_skip)
            fetch_skip.update(seen_in_run)
            alerts = data_fetch.fetch_ogle_ews_alerts(
                year=None,
                count=remaining,
                dataset_url=dataset_url,
                offset=prev_offset,
                order=order,
                skip_targets=fetch_skip,
                scan_meta=slice_meta
            )
            latest_total = slice_meta.get("total_count", latest_total)
            latest_release = slice_meta.get("latest_release_id", latest_release)
            skipped_n, total_skipped, current_offset, did_advance = _advance_refill_offset_and_sync(
                slice_meta,
                prev_offset,
                total_skipped,
                scan_meta
            )
            if len(alerts) == 0:
                if pass_idx == 0:
                    if skipped_n > 0:
                        _log_queue_summary(log_path, skip_scanned, skipped_n, 0, prev_offset)
                        return 0
                    ogle_err = data_fetch.get_last_ogle_error()
                    log_worker_event(
                        log_path,
                        "Error: OGLE EWS unreachable; live scan stopped without synthetic fallback."
                    )
                    if len(ogle_err) > 0:
                        log_worker_event(log_path, "OGLE EWS unreachable details: " + ogle_err)
                    return 0
                _log_queue_summary(log_path, skip_scanned, skipped_n, 0, prev_offset)
                log_worker_event(
                    log_path,
                    "Refill stopped: OGLE EWS returned 0 additional events (offset=" + str(current_offset) + ")."
                )
                break
            _log_queue_summary(log_path, skip_scanned, skipped_n, len(alerts), prev_offset)
        else:
            if isinstance(scan_meta, dict):
                scan_meta.update(slice_meta)
            log_worker_event(log_path, "OGLE mode running offline Roman synthetic benchmark fallback (1 event)...")
            alerts.append(
                {
                    "event_id": "ROMAN_SIM_001",
                    "ra": 268.9102,
                    "dec": -28.1122,
                    "t0_guess": 0.0,
                    "tE_guess": 12.0,
                    "u0_guess": 0.15,
                    "phot_url": "",
                    "alt_phot_url": "",
                    "source": "roman_fallback",
                    "seed": 42
                }
            )
            _log_queue_summary(log_path, skip_scanned, 0, len(alerts), prev_offset)

        # Step 2: Fit each lensing curve with selected sampler under mobile RAM/time caps
        for item in alerts:
            if completed_count >= safe_targets or attempted_count >= max_attempts:
                break
            if not _has_worker_ram_headroom(log_path, "remaining OGLE batch"):
                ram_exceeded = True
                break
            attempted_count = (attempted_count + 1)
            fit_seed = (42 + (attempted_count - 1))

            event_id = str(item.get("event_id", "OGLE_EVENT"))
            if len(event_id) > 0 and event_id in seen_in_run:
                continue
            if len(event_id) > 0:
                seen_in_run.add(event_id)
            ev_source = str(item.get("source", "ogle_ews"))
            active_url = str(item.get("phot_url", ""))
            if len(active_url) == 0 and offline and ev_source == "roman_fallback":
                active_url = "local://MulensModel/VBBL_Roman_Fallback"

            update_pipeline_state(
                "running",
                event_id,
                output_paths["candidates_csv"],
                output_paths["state_json"],
                "ogle",
                extra_fields={"active_url": active_url}
            )

            see_in = None
            sky_in = None
            mag_ref_in = None
            if offline and ev_source == "roman_fallback":
                raw_t, raw_f, raw_e, quality, _ = simulate_light_curve(
                    kind="planet",
                    seed=int(item.get("seed", fit_seed)),
                    cadence_minutes=30.0
                )
                valid = np.isfinite(raw_t) & np.isfinite(raw_f) & np.isfinite(raw_e) & (raw_e > 0.0) & (quality == 0)
                t_in = raw_t[valid]
                f_in = raw_f[valid]
                e_in = raw_e[valid]
                fit_telescop = "ROMAN"
            else:
                if (not offline) and (live_phot_requests > 0):
                    # Pace live OGLE phot.dat downloads to prevent peer connection drops.
                    time.sleep(0.6)
                live_phot_requests = (live_phot_requests + 1)
                data_fetch.clear_last_ogle_quality()
                rel_p = item.get("rel_phot_url", "")
                if len(str(rel_p)) > 0:
                    t_in, f_in, e_in = data_fetch.fetch_ogle_photometry(
                        item.get("phot_url", ""),
                        alt_phot_url=item.get("alt_phot_url", ""),
                        offline=offline,
                        extra_urls=[rel_p]
                    )
                else:
                    t_in, f_in, e_in = data_fetch.fetch_ogle_photometry(
                        item.get("phot_url", ""),
                        alt_phot_url=item.get("alt_phot_url", ""),
                        offline=offline
                    )
                if t_in is None or len(t_in) < 20:
                    err_det = str(data_fetch.get_last_ogle_error() or "").strip()
                    if len(err_det) == 0:
                        err_det = "rc=-1, http=0, no phot.dat data"
                    log_worker_event(
                        log_path,
                        "Fetch failed (" + err_det + ") for OGLE " + event_id + " | URL=" + active_url + "."
                    )
                    if not offline:
                        consecutive_timeouts, should_stop = _record_target_timeout_and_should_stop(
                            err_det,
                            consecutive_timeouts,
                            log_path
                        )
                        if should_stop:
                            timeout_stopped = True
                            break
                    continue
                if not offline:
                    consecutive_timeouts = 0
                q_info = data_fetch.get_last_ogle_quality()
                see_in = q_info.get("seeing")
                sky_in = q_info.get("sky")
                mag_ref_in = q_info.get("mag_ref")
                fit_telescop = "OGLE"

            ra_val = _safe_worker_float(item.get("ra", 268.9102), 268.9102)
            dec_val = _safe_worker_float(item.get("dec", -28.1122), -28.1122)
            if has_custom_url:
                batch_fit_profile = "accurate"
            else:
                batch_fit_profile = "fast"
            decision = _evaluate_and_export_microlensing(
                event_id,
                t_in,
                f_in,
                e_in,
                output_paths,
                ra_val=ra_val,
                dec_val=dec_val,
                t0_guess=item.get("t0_guess", None),
                u0_guess=item.get("u0_guess", None),
                tE_guess=item.get("tE_guess", None),
                fit_seed=fit_seed,
                seeing=see_in,
                sky=sky_in,
                fit_telescop=fit_telescop,
                scan_mode="ogle",
                ml_sampler=ml_sampler,
                protect_permanent=False,
                fit_profile=batch_fit_profile,
                mag_ref=mag_ref_in
            )
            if decision in ("microlensing_wing_anomaly", "ffp_candidate", "microlensing_anomaly", "microlensing_parallax_anomaly"):
                found_count = (found_count + 1)

            del t_in, f_in, e_in
            gc.collect()
            completed_count = (completed_count + 1)
            _mark_target_completed(active_skip, skip_scanned, event_id)

        if (not allow_refill) or timeout_stopped or ram_exceeded:
            break
        if completed_count >= safe_targets or attempted_count >= max_attempts:
            break
        if not did_advance:
            log_worker_event(
                log_path,
                "Refill stopped: OGLE EWS offset did not advance (offset=" + str(prev_offset) + ")."
            )
            break
        pass_idx = (pass_idx + 1)

    return found_count


def _derive_ogle_phot_urls(event_id):
    clean = str(event_id or "").strip()
    parts = clean.split("-", 2)
    if len(parts) == 3 and parts[0].upper() == "OGLE" and parts[1].isdigit():
        yr_s = parts[1]
        slug_s = parts[2].lower()
        p_url = "https://ogle.astrouw.edu.pl/ogle4/ews/data/" + yr_s + "/" + slug_s + "/phot.dat"
        a_url = "https://www.astrouw.edu.pl/~ogle/ogle4/ews/data/" + yr_s + "/" + slug_s + "/phot.dat"
        return p_url, a_url
    return "", ""


def _read_saved_catalog_rows_for_replay(file_path, is_ecsv=False):
    rows_out = []
    if not file_path or not os.path.isfile(file_path):
        return rows_out
    try:
        with open(file_path, "r", encoding="utf-8", newline="") as f_in:
            if is_ecsv:
                reader = csv.reader(f_in, delimiter=" ")
            else:
                reader = csv.reader(f_in)
            saw_header = False
            for row in reader:
                if len(row) == 0:
                    continue
                first_cell = str(row[0]).strip()
                if is_ecsv and first_cell.startswith("#"):
                    continue
                if (not saw_header) and first_cell == "target":
                    saw_header = True
                    continue
                saw_header = True
                norm = export_tools.normalize_catalog_row(row)
                if norm is not None:
                    rec = {
                        "target": str(norm[0]).strip().replace(" ", "_"),
                        "ra": _safe_worker_float(norm[1], 0.0),
                        "dec": _safe_worker_float(norm[2], 0.0),
                        "t0_days": _safe_worker_float(norm[3], 0.0),
                        "period_days": _safe_worker_float(norm[4], 10.0),
                        "teff_k": _safe_worker_float(norm[11], 0.0),
                        "rstar_rsun": _safe_worker_float(norm[12], 0.0),
                        "scan_mode": str(norm[13]).strip(),
                        "decision": str(norm[14]).strip(),
                        "image_path": str(norm[15]).strip(),
                        "fits_path": str(norm[16]).strip(),
                        "simbad_type": str(norm[20]).strip(),
                        "vsx_type": str(norm[21]).strip(),
                        "exofop_status": str(norm[22]).strip(),
                        "hlsp_source": str(norm[25]).strip()
                    }
                    rows_out.append(rec)
    except Exception:
        pass
    return rows_out


def _read_fits_candidate_info(fits_path):
    import astropy.io.fits as fits

    info = {
        "fits_path": fits_path,
        "target": "",
        "telescop": "",
        "mission": "",
        "scanmode": "",
        "hlsp_source": "",
        "dispos": "",
        "is_simulated": False,
        "ra": 0.0,
        "dec": 0.0,
        "teff": 0.0,
        "rstar": 0.0,
        "sector": 0,
        "ticid": 0,
        "t0_d": None,
        "te_d": None,
        "u0": None,
        "mag_ref": None,
        "kind": "",
        "t_in": None,
        "f_in": None,
        "e_in": None
    }
    try:
        with fits.open(fits_path) as hdul:
            hdr0 = hdul[0].header
            if len(hdul) > 1:
                hdr1 = hdul[1].header
            else:
                hdr1 = {}
            tel = str(hdr0.get("TELESCOP", "")).strip().upper()
            mission = str(hdr1.get("MISSION", hdr0.get("MISSION", ""))).strip().upper()
            scanmode = str(hdr1.get("SCANMODE", hdr0.get("SCANMODE", ""))).strip().lower()
            src = str(hdr1.get("HLSP_SRC", hdr1.get("HLSPSRC", hdr0.get("HLSP_SRC", hdr0.get("HLSPSRC", tel))))).strip()
            obj = str(hdr1.get("OBJECT", hdr0.get("OBJECT", ""))).strip()
            tic_raw = str(hdr1.get("TICID", hdr0.get("TICID", ""))).strip()
            dispos = str(hdr1.get("DISPOS", "")).strip()
            sim_flag = False
            for hdr_cand in (hdr0, hdr1):
                for skey in ("SIMULATED", "SIMULAT", "SIMULATE", "SYNTHETIC", "SYNTH", "IS_SIM"):
                    if skey in hdr_cand and _is_truthy_sim_card(hdr_cand.get(skey)):
                        sim_flag = True

            clean_obj = obj.replace(" ", "_")
            derived_target = ""
            if len(clean_obj) > 0 and clean_obj.upper() != "UNKNOWN":
                derived_target = clean_obj
            elif len(tic_raw) > 0 and tic_raw.upper() != "UNKNOWN":
                derived_target = "TIC_" + tic_raw
            else:
                base_fn = os.path.basename(fits_path)
                low_fn = base_fn.lower()
                if low_fn.startswith("hlsp_exo_") and low_fn.endswith(".fits"):
                    derived_target = base_fn[9:-5].upper()

            info["target"] = derived_target
            info["telescop"] = tel
            info["mission"] = mission
            info["scanmode"] = scanmode
            info["hlsp_source"] = src
            info["dispos"] = dispos
            info["is_simulated"] = sim_flag
            info["ra"] = _safe_worker_float(hdr1.get("RA_OBJ", hdr0.get("RA_OBJ", 0.0)), 0.0)
            info["dec"] = _safe_worker_float(hdr1.get("DEC_OBJ", hdr0.get("DEC_OBJ", 0.0)), 0.0)
            info["teff"] = _safe_worker_float(hdr1.get("TEFF", hdr0.get("TEFF", 0.0)), 0.0)
            info["rstar"] = _safe_worker_float(hdr1.get("RAD", hdr0.get("RAD", 0.0)), 0.0)
            try:
                info["sector"] = int(float(hdr1.get("SECTOR", hdr0.get("SECTOR", 0))))
            except Exception:
                info["sector"] = 0
            try:
                info["ticid"] = int(float(tic_raw))
            except Exception:
                info["ticid"] = 0
            if "T0_D" in hdr1:
                info["t0_d"] = _safe_worker_float(hdr1.get("T0_D"), 0.0)
            if "TE_D" in hdr1:
                te_card = _safe_worker_float(hdr1.get("TE_D"), 0.0)
                if te_card > 0.05:
                    info["te_d"] = te_card
            if "U0" in hdr1:
                u0_card = _safe_worker_float(hdr1.get("U0"), 0.0)
                if 1e-4 <= u0_card <= 2.0:
                    info["u0"] = u0_card
            if "MAG_REF" in hdr1:
                mr_card = _safe_worker_float(hdr1.get("MAG_REF"), 0.0)
                if 5.0 <= mr_card <= 30.0:
                    info["mag_ref"] = mr_card

            if len(hdul) > 1 and hdul[1].data is not None:
                cols = list(hdul[1].data.names)
                if "TIME_REL_D" in cols and "MAGNIFICATION" in cols and "MAG_ERR" in cols:
                    t_rel = np.asarray(hdul[1].data["TIME_REL_D"], dtype=np.float64)
                    t0_shift = 0.0
                    if info["t0_d"] is not None:
                        t0_shift = float(info["t0_d"])
                    info["t_in"] = t_rel + t0_shift
                    info["f_in"] = np.asarray(hdul[1].data["MAGNIFICATION"], dtype=np.float64)
                    info["e_in"] = np.asarray(hdul[1].data["MAG_ERR"], dtype=np.float64)
                    info["kind"] = "microlensing"
                elif "TIME_BTJD" in cols and "FLUX_NORM" in cols and "FLUX_ERR_NORM" in cols:
                    info["t_in"] = np.asarray(hdul[1].data["TIME_BTJD"], dtype=np.float64)
                    info["f_in"] = np.asarray(hdul[1].data["FLUX_NORM"], dtype=np.float64)
                    info["e_in"] = np.asarray(hdul[1].data["FLUX_ERR_NORM"], dtype=np.float64)
                    info["kind"] = "tess"
                elif "TIME" in cols and "FLUX" in cols and "FLUX_ERR" in cols:
                    info["t_in"] = np.asarray(hdul[1].data["TIME"], dtype=np.float64)
                    info["f_in"] = np.asarray(hdul[1].data["FLUX"], dtype=np.float64)
                    info["e_in"] = np.asarray(hdul[1].data["FLUX_ERR"], dtype=np.float64)
                    if tel in ("OGLE", "ROMAN"):
                        info["kind"] = "microlensing"
                    else:
                        info["kind"] = "tess"
    except Exception:
        return None
    return info


def scan_saved_candidates(
    targets_count,
    output_paths,
    target_filter="",
    ml_sampler="emcee",
    offline=False,
    scan_meta=None,
    candidate_type="ogle"
):
    # Step 1: Resolve selected permanent/<candidate_type>/ folder strictly without mixing
    clean_ctype = str(candidate_type or "ogle").strip().lower()
    if clean_ctype not in ("ogle", "tess", "simulated"):
        raise ValueError("Unsupported candidate_type: " + clean_ctype)

    log_path = output_paths["log_file"]
    data_fetch.set_telemetry_log_path(log_path)
    exports_dir, perm_dir, _ = _resolve_tier_dirs(output_paths)
    target_sub_dir = os.path.join(perm_dir, clean_ctype)
    os.makedirs(target_sub_dir, exist_ok=True)
    backup_csv = os.path.join(output_paths["data_dir"], "candidates_backup.csv")

    cand_map = {}
    cand_order = []
    catalog_meta_map = {}

    catalog_sources = [
        (backup_csv, False),
        (output_paths["candidates_ecsv"], True),
        (output_paths["candidates_csv"], False)
    ]
    for src_path, is_ecsv_flag in catalog_sources:
        rows = _read_saved_catalog_rows_for_replay(src_path, is_ecsv=is_ecsv_flag)
        for rec in rows:
            tid = rec["target"]
            if len(tid) == 0:
                continue
            key_u = tid.upper()
            catalog_meta_map[key_u] = rec

            # Live OGLE replay fallback from ECSV when no FITS exists on disk yet
            if clean_ctype == "ogle" and (not offline):
                bucket = vetting.classify_candidate_bucket(rec)
                if bucket not in ("positive", "unsure"):
                    continue
                resolved_fits = vetting.resolve_safe_export_file(exports_dir, rec.get("fits_path", ""))
                img_rel = str(rec.get("image_path", "")).strip()
                if img_rel.startswith("permanent/tess/") or img_rel.startswith("permanent/simulated/"):
                    continue
                if resolved_fits:
                    if os.path.dirname(os.path.abspath(resolved_fits)) != os.path.abspath(target_sub_dir):
                        continue
                else:
                    cls_cat = classify_saved_target(tid, None, rec)
                    if cls_cat["category"] != "ogle":
                        continue
                if key_u not in cand_map:
                    cand_order.append(key_u)
                    cand_map[key_u] = {
                        "target": tid,
                        "ra": rec["ra"],
                        "dec": rec["dec"],
                        "teff_k": rec["teff_k"],
                        "rstar_rsun": rec["rstar_rsun"],
                        "scan_mode": rec["scan_mode"],
                        "hlsp_source": rec["hlsp_source"],
                        "old_decision": rec["decision"],
                        "local_fits_path": resolved_fits
                    }
                else:
                    entry = cand_map[key_u]
                    entry["old_decision"] = rec["decision"]
                    if resolved_fits:
                        entry["local_fits_path"] = resolved_fits

    # Step 2: Scan ONLY FITS files inside permanent/<candidate_type>/
    perm_fits_files = []
    if os.path.isdir(target_sub_dir):
        for fname in sorted(os.listdir(target_sub_dir)):
            if fname.lower().endswith(".fits"):
                fpath = os.path.join(target_sub_dir, fname)
                if os.path.isfile(fpath):
                    perm_fits_files.append(fpath)

    for fpath in perm_fits_files:
        info = _read_fits_candidate_info(fpath)
        if info is None or len(info["target"]) == 0:
            continue
        tid = info["target"]
        key_u = tid.upper()
        cat_rec = catalog_meta_map.get(key_u, {})
        cat_mode = str(cat_rec.get("scan_mode", "")).strip().lower()
        if cat_mode in ("candidates", "offline"):
            cat_mode = ""

        if key_u not in cand_map:
            cand_order.append(key_u)
            cand_map[key_u] = {
                "target": tid,
                "ra": info["ra"] or cat_rec.get("ra", 0.0),
                "dec": info["dec"] or cat_rec.get("dec", 0.0),
                "teff_k": info["teff"] or cat_rec.get("teff_k", 0.0),
                "rstar_rsun": info["rstar"] or cat_rec.get("rstar_rsun", 0.0),
                "scan_mode": info.get("scanmode") or cat_mode,
                "hlsp_source": info["hlsp_source"] or cat_rec.get("hlsp_source", ""),
                "old_decision": info["dispos"] or cat_rec.get("decision", "") or "unknown",
                "local_fits_path": fpath,
                "fits_info": info
            }
        else:
            entry = cand_map[key_u]
            entry["fits_info"] = info
            entry["local_fits_path"] = fpath
            if (not entry.get("old_decision")) or entry["old_decision"] == "unknown":
                if info.get("dispos"):
                    entry["old_decision"] = info["dispos"]
            if entry["ra"] == 0.0 and entry["dec"] == 0.0:
                entry["ra"] = info["ra"]
                entry["dec"] = info["dec"]
            if len(entry.get("hlsp_source", "")) == 0 or entry.get("hlsp_source", "") == "none":
                entry["hlsp_source"] = info["hlsp_source"]
            if len(entry.get("scan_mode", "")) == 0 or entry.get("scan_mode", "") in ("candidates", "offline"):
                entry["scan_mode"] = info.get("scanmode") or cat_mode

    # Step 3: Filter by optional target_filter tokens and enforce target limit
    filter_tokens = []
    if target_filter and len(str(target_filter).strip()) > 0:
        for raw_tok in str(target_filter).split(","):
            clean_tok = raw_tok.strip().lower()
            if len(clean_tok) > 0:
                filter_tokens.append(clean_tok)

    selected = []
    for key_u in cand_order:
        cand = cand_map[key_u]
        tid_low = cand["target"].lower()
        if len(filter_tokens) > 0:
            matched = False
            for tok in filter_tokens:
                if tid_low == tok or (tok in tid_low):
                    matched = True
                    break
            if not matched:
                continue
        selected.append(cand)

    try:
        safe_targets = max(1, min(200, int(targets_count)))
    except Exception:
        safe_targets = 15

    selected = selected[:safe_targets]
    log_worker_event(
        log_path,
        "Saved candidates replay queued: candidate_type="
        + clean_ctype
        + " | discovered="
        + str(len(cand_order))
        + " | selected="
        + str(len(selected))
        + " | ml_sampler="
        + str(ml_sampler)
    )
    if isinstance(scan_meta, dict):
        scan_meta["total_count"] = len(cand_order)
        scan_meta["next_offset"] = len(selected)

    if len(selected) == 0:
        return 0

    # Step 4: Replay each candidate strictly by candidate_type with permanent/** protection
    found_count = 0
    attempted_idx = 0
    for cand in selected:
        if not _has_worker_ram_headroom(log_path, "candidates replay"):
            break
        attempted_idx = (attempted_idx + 1)
        fit_seed = (42 + (attempted_idx - 1))
        tid = cand["target"]
        old_dec = str(cand.get("old_decision", "unknown")).strip()
        if len(old_dec) == 0:
            old_dec = "unknown"

        update_pipeline_state(
            "running",
            tid,
            output_paths["candidates_csv"],
            output_paths["state_json"],
            "candidates",
            extra_fields={
                "candidate_type": clean_ctype,
                "ml_sampler": str(ml_sampler),
                "target_filter": str(target_filter)
            }
        )

        f_info = cand.get("fits_info")
        local_fp = cand.get("local_fits_path", "")
        if f_info is None and local_fp and os.path.isfile(local_fp):
            f_info = _read_fits_candidate_info(local_fp)

        upper_tid = tid.upper()
        c_mode = str(cand.get("scan_mode", "")).strip().lower()
        fits_arg = None
        if local_fp:
            fits_arg = local_fp
        cls_info = classify_saved_target(
            tid,
            fits_arg,
            {
                "scan_mode": c_mode,
                "hlsp_source": cand.get("hlsp_source", ""),
                "fits_info": f_info,
                "is_simulated": (clean_ctype == "simulated"),
            }
        )

        if clean_ctype == "ogle":
            route_kind = "microlensing"
        elif clean_ctype == "tess":
            route_kind = "transit"
        else:
            route_kind = cls_info["data_kind"]

        new_decision = ""
        if route_kind == "microlensing":
            t_in = None
            f_in = None
            e_in = None
            see_in = None
            sky_in = None
            replay_mag_ref = None
            t0_g = None
            te_g = None
            u0_g = None
            if f_info is not None and f_info.get("t_in") is not None and len(f_info["t_in"]) >= 20:
                t_in = f_info["t_in"]
                f_in = f_info["f_in"]
                e_in = f_info["e_in"]
                t0_g = f_info.get("t0_d")
                te_g = f_info.get("te_d")
                u0_g = f_info.get("u0")
                replay_mag_ref = f_info.get("mag_ref")
                fit_tel = str(f_info.get("telescop") or cand.get("hlsp_source") or "OGLE").strip().upper()
            else:
                fit_tel = "OGLE"
                if (not offline) and clean_ctype == "ogle" and upper_tid.startswith("OGLE-"):
                    p_url, a_url = _derive_ogle_phot_urls(tid)
                    if len(p_url) > 0:
                        data_fetch.clear_last_ogle_quality()
                        t_in, f_in, e_in = data_fetch.fetch_ogle_photometry(
                            p_url,
                            alt_phot_url=a_url,
                            offline=False
                        )
                        q_info = data_fetch.get_last_ogle_quality()
                        see_in = q_info.get("seeing")
                        sky_in = q_info.get("sky")
                        replay_mag_ref = q_info.get("mag_ref")

            if t_in is None or f_in is None or e_in is None or len(t_in) < 20:
                log_worker_event(log_path, "Replay skipped (no local or live photometry): " + tid)
                continue

            if fit_tel not in ("OGLE", "ROMAN"):
                if upper_tid.startswith("ROMAN") or clean_ctype == "simulated":
                    fit_tel = "ROMAN"
                else:
                    fit_tel = "OGLE"

            if clean_ctype == "ogle":
                out_mode = "ogle"
            elif c_mode in ("ogle", "microlensing"):
                out_mode = c_mode
            elif fit_tel == "ROMAN":
                out_mode = "microlensing"
            else:
                out_mode = "ogle"

            new_decision = _evaluate_and_export_microlensing(
                tid,
                t_in,
                f_in,
                e_in,
                output_paths,
                ra_val=_safe_worker_float(cand.get("ra", 268.9102), 268.9102),
                dec_val=_safe_worker_float(cand.get("dec", -28.1122), -28.1122),
                t0_guess=t0_g,
                u0_guess=u0_g,
                tE_guess=te_g,
                fit_seed=fit_seed,
                seeing=see_in,
                sky=sky_in,
                fit_telescop=fit_tel,
                scan_mode=out_mode,
                ml_sampler=ml_sampler,
                protect_permanent=True,
                is_simulated=(clean_ctype == "simulated"),
                fit_profile="accurate",
                mag_ref=replay_mag_ref
            )
            del t_in, f_in, e_in
            gc.collect()
        else:
            if f_info is None or f_info.get("t_in") is None or len(f_info["t_in"]) < 20:
                log_worker_event(log_path, "Replay skipped (no local TESS FITS photometry): " + tid)
                continue
            tess_meta = {
                "ra": f_info["ra"] or cand["ra"],
                "dec": f_info["dec"] or cand["dec"],
                "teff": f_info["teff"] or cand["teff_k"],
                "rstar": f_info["rstar"] or cand["rstar_rsun"],
                "sector": f_info["sector"],
                "ticid": f_info["ticid"],
                "is_simulated": (clean_ctype == "simulated"),
            }
            src_lbl = str(f_info.get("hlsp_source") or cand.get("hlsp_source") or "SPOC").strip()
            if len(src_lbl) == 0 or src_lbl == "none":
                src_lbl = "SPOC"
            tess_mode = str(cand.get("scan_mode") or "").strip().lower()
            if tess_mode not in ("sibling", "sector", "faint"):
                if "_TOI_" in upper_tid:
                    tess_mode = "sibling"
                else:
                    tess_mode = "sector"

            if clean_ctype == "simulated":
                eff_offline = True
            else:
                eff_offline = offline
            new_decision = evaluate_transit_signal(
                tid,
                tess_meta,
                f_info["t_in"],
                f_info["f_in"],
                f_info["e_in"],
                output_paths,
                scan_mode=tess_mode,
                batch_mono_records=None,
                offline=eff_offline,
                hlsp_source=src_lbl,
                protect_permanent=True
            )

        log_worker_event(
            log_path,
            "Replay verdict: " + tid + " | old=" + old_dec + " -> new=" + str(new_decision)
        )
        if is_candidate_export_decision(new_decision):
            found_count = (found_count + 1)

    return found_count


# ---------------------------------------------------------------------
# NAME: Worker CLI Arguments Parser
# FORMULA: args = parser.parse_args()
# WHAT IT DOES: Parses worker discovery mode, sector, TOI target, and options
# HOW IT HELPS: Connects HTTP control endpoints and manual CLI runs cleanly
# QUANTITIES:
#   args : Parsed argparse Namespace object
# ---------------------------------------------------------------------
def _parse_bool_flag(raw_val):
    if isinstance(raw_val, bool):
        return raw_val
    clean_s = str(raw_val).strip().lower()
    if clean_s in ("0", "false", "no", "off"):
        return False
    return True


def _discover_and_group_roman_mast_products(
    mode_name,
    safe_targets,
    output_paths,
    ra_val,
    dec_val,
    radius_arcmin,
    filters,
    download_roman,
    roman_cache_dir,
    roman_max_mb,
    log_path
):
    """Query Roman MAST metadata, filter safe Parquet products, download bounded cache, and group skycell visits."""
    norm_filters = None
    if filters is not None and str(filters).strip() != "":
        norm_filters = str(filters).strip()
    query_summary = (
        "roman_wfi ra="
        + format(float(ra_val), ".4f")
        + " dec="
        + format(float(dec_val), "+.4f")
        + " r="
        + format(min(float(radius_arcmin), 30.0), ".1f")
        + "arcmin"
    )
    if mode_name == "roman_transit":
        mast_query_url = (
            "mast://roman_wfi?mode=roman_transit&ra="
            + format(float(ra_val), ".4f")
            + "&dec="
            + format(float(dec_val), "+.4f")
            + "&radius_arcmin="
            + format(min(float(radius_arcmin), 30.0), ".1f")
        )
    else:
        mast_query_url = (
            "mast://roman_wfi?ra="
            + format(float(ra_val), ".4f")
            + "&dec="
            + format(float(dec_val), "+.4f")
            + "&radius_arcmin="
            + format(min(float(radius_arcmin), 30.0), ".1f")
        )
    if norm_filters is not None:
        mast_query_url = mast_query_url + "&filters=" + norm_filters

    update_pipeline_state(
        "running",
        mode_name + "_query",
        output_paths["candidates_csv"],
        output_paths["state_json"],
        mode_name,
        extra_fields={
            "active_url": mast_query_url,
            "active_source_url": mast_query_url,
            "roman_mast_last_query": query_summary,
        }
    )
    log_worker_event(log_path, "Querying live Roman MAST metadata (" + mode_name + "): " + query_summary)
    datasets = data_fetch.query_roman_mast(
        ra_val,
        dec_val,
        radius_arcmin=radius_arcmin,
        mission="roman_wfi",
        filters=norm_filters,
        max_rows=safe_targets
    )
    safe_products = data_fetch.list_roman_products(
        datasets,
        mission="roman_wfi",
        safe_only=True,
        max_bytes=data_fetch.ROMAN_SAFE_MAX_BYTES
    )
    log_worker_event(
        log_path,
        "Roman MAST query complete: datasets="
        + str(len(datasets))
        + " | safe_products="
        + str(len(safe_products))
    )

    def _parse_visit_mjd(raw_val):
        if raw_val is None:
            return None
        if isinstance(raw_val, (int, float)) and (not isinstance(raw_val, bool)):
            val_f = float(raw_val)
            if math.isfinite(val_f):
                return val_f
            return None
        raw_s = str(raw_val).strip()
        if len(raw_s) == 0:
            return None
        try:
            val_f = float(raw_s)
            if math.isfinite(val_f):
                return val_f
        except Exception:
            pass
        try:
            from astropy.time import Time
            return float(Time(raw_s).mjd)
        except Exception:
            return None

    ds_meta_by_fs = {}
    for ds_item in datasets:
        if isinstance(ds_item, dict):
            raw_fs = ds_item.get("fileSetName")
            if raw_fs is not None and str(raw_fs).strip() != "":
                ds_meta_by_fs[str(raw_fs).strip()] = ds_item
    ds_keys_by_len = sorted(list(ds_meta_by_fs.keys()), key=len, reverse=True)

    def _strip_parquet_basename(raw_val):
        if raw_val is None:
            return "", ""
        clean_raw = str(raw_val).strip().split("?", 1)[0].split("#", 1)[0].replace("\\", "/")
        base_name = os.path.basename(clean_raw).strip()
        if len(base_name) == 0:
            return "", ""
        low_base = base_name.lower()
        if low_base.endswith("_cat.parquet"):
            stem_name = base_name[:-len("_cat.parquet")]
        elif low_base.endswith(".parquet"):
            stem_name = base_name[:-len(".parquet")]
        else:
            stem_name = base_name
        return base_name, stem_name

    def _lookup_prod_ds_info(prod_obj):
        if not isinstance(prod_obj, dict):
            return {}, ""
        first_nonempty_key = ""
        for fs_cand_key in ("fileSetName", "dataset", "datasetName"):
            raw_fs_val = prod_obj.get(fs_cand_key)
            if raw_fs_val is not None and str(raw_fs_val).strip() != "":
                fs_val = str(raw_fs_val).strip()
                if fs_val in ds_meta_by_fs:
                    return ds_meta_by_fs[fs_val], fs_val
                if len(first_nonempty_key) == 0:
                    first_nonempty_key = fs_val
        base_candidates = []
        for p_key in ("local_path", "path", "productFilename", "filename"):
            base_name, stem_name = _strip_parquet_basename(prod_obj.get(p_key))
            if len(base_name) == 0:
                continue
            if stem_name in ds_meta_by_fs:
                return ds_meta_by_fs[stem_name], stem_name
            base_candidates.append(base_name)
        for base_name in base_candidates:
            for known_fs in ds_keys_by_len:
                if base_name.startswith(known_fs):
                    if len(base_name) == len(known_fs):
                        return ds_meta_by_fs[known_fs], known_fs
                    if known_fs.endswith(("_", ".", "-")):
                        return ds_meta_by_fs[known_fs], known_fs
                    if base_name[len(known_fs)] in ("_", ".", "-"):
                        return ds_meta_by_fs[known_fs], known_fs
        return {}, first_nonempty_key

    def _extract_skycell_token(raw_name, cat_val, oe_val_str=""):
        _, stem_val = _strip_parquet_basename(raw_name)
        if len(stem_val) == 0:
            return ""
        parts = stem_val.split("_")
        for seg in parts:
            low_seg = seg.strip().lower()
            if re.fullmatch(r"\d+[pm]\d+x\d+y\d+", low_seg) is not None:
                return low_seg
        if cat_val == "skycell":
            oe_low = str(oe_val_str or "").strip().lower()
            for idx in range(1, len(parts)):
                low_seg = parts[idx].strip().lower()
                is_filter = re.fullmatch(r"f\d{3,4}[a-z]?", low_seg) is not None
                if (not is_filter) and len(oe_low) > 0 and low_seg == oe_low:
                    is_filter = True
                if is_filter:
                    prev_seg = parts[idx - 1].strip()
                    if len(prev_seg) > 0:
                        return prev_seg.lower()
        return ""

    def _resolve_prod_category(prod_obj, ds_obj):
        raw_cat = prod_obj.get("dataset_category")
        if raw_cat is None or str(raw_cat).strip() == "":
            raw_cat = ds_obj.get("dataset_category")
        return str(raw_cat or "").strip().lower()

    def _is_prod_catalog(prod_obj):
        for p_key in ("local_path", "path", "productFilename", "filename"):
            raw_p = prod_obj.get(p_key)
            if raw_p is not None and str(raw_p).strip() != "":
                low_p = str(raw_p).strip().lower()
                if ("_cat.parquet" in low_p) or ("catalog" in os.path.basename(low_p)):
                    return True
        return False

    downloaded_count = 0
    products_to_ingest = safe_products
    if download_roman:
        max_mb_val = float(roman_max_mb)
        if (not math.isfinite(max_mb_val)) or max_mb_val <= 0.0:
            raise ValueError("roman_max_mb must be finite and positive.")
        max_total_bytes = max(1, int(max_mb_val * 1_000_000.0))
        max_per_file = min(data_fetch.ROMAN_SAFE_MAX_BYTES, max_total_bytes)
        cache_dir = str(roman_cache_dir or "").strip()
        if len(cache_dir) == 0:
            cache_dir = os.path.join(output_paths["data_dir"], "roman_cache")
        else:
            cache_dir = os.path.abspath(cache_dir)

        cat_skycell_items = []
        cat_other_items = []
        lc_skycell_items = []
        other_items = []
        for prod in safe_products:
            if not isinstance(prod, dict):
                continue
            ds_obj, _ = _lookup_prod_ds_info(prod)
            cat_str = _resolve_prod_category(prod, ds_obj)
            is_cat_entry = _is_prod_catalog(prod)
            if is_cat_entry and cat_str == "skycell":
                cat_skycell_items.append(prod)
            elif is_cat_entry:
                cat_other_items.append(prod)
            elif cat_str == "skycell":
                lc_skycell_items.append(prod)
            else:
                other_items.append(prod)

        prioritized_products = []
        prioritized_products.extend(cat_skycell_items)
        prioritized_products.extend(cat_other_items)
        prioritized_products.extend(lc_skycell_items)
        prioritized_products.extend(other_items)

        if _has_worker_ram_headroom(log_path, mode_name + " safe download"):
            log_worker_event(
                log_path,
                "Downloading bounded safe Roman Parquet products to "
                + cache_dir
                + " | candidates="
                + str(len(prioritized_products))
                + " | max_mb="
                + format(max_mb_val, ".1f")
            )
            products_to_ingest = data_fetch.download_safe_roman_products(
                prioritized_products,
                cache_dir,
                mission="roman_wfi",
                max_files=15,
                max_bytes_per_file=max_per_file,
                max_total_bytes=max_total_bytes
            )
            downloaded_count = len(products_to_ingest)
        else:
            products_to_ingest = []

    local_parquet_items = []
    visits_by_field = {}
    for prod in products_to_ingest:
        cand_path = ""
        for p_key in ("local_path", "path", "productFilename", "filename"):
            raw_p = prod.get(p_key)
            if raw_p is not None and str(raw_p).strip() != "":
                p_str = str(raw_p).strip()
                if p_str.lower().endswith(".parquet") and os.path.isfile(p_str):
                    cand_path = p_str
                    break
        if len(cand_path) == 0:
            continue
        low_cand = cand_path.lower()
        is_cat_file = ("_cat.parquet" in low_cand) or ("catalog" in os.path.basename(low_cand))
        local_parquet_items.append((cand_path, is_cat_file, prod))
        if not is_cat_file:
            continue
        ds_info, fs_from_prod = _lookup_prod_ds_info(prod)
        if len(fs_from_prod) > 0:
            fs_key = fs_from_prod
        else:
            fs_key = os.path.splitext(os.path.basename(cand_path))[0]
        raw_time = prod.get("time_mjd")
        if raw_time is None:
            raw_time = prod.get("exposure_start_time")
        if raw_time is None:
            raw_time = ds_info.get("time_mjd")
        if raw_time is None:
            raw_time = ds_info.get("exposure_start_time")
        mjd_val = _parse_visit_mjd(raw_time)
        if mjd_val is None:
            continue
        oe_val = prod.get("optical_element")
        if oe_val is None or str(oe_val).strip() == "":
            oe_val = ds_info.get("optical_element", "")
        oe_str = str(oe_val or "").strip()
        cat_str = _resolve_prod_category(prod, ds_info)
        det_val = prod.get("detector")
        if det_val is None or str(det_val).strip() == "":
            det_val = ds_info.get("detector", "")
        det_str = str(det_val or "").strip().lower()
        field_key = prod.get("skycell_name")
        if field_key is None or str(field_key).strip() == "":
            field_key = ds_info.get("skycell_name")
        if (field_key is None or str(field_key).strip() == "") and cat_str == "skycell":
            for name_cand in (fs_key, prod.get("productFilename"), prod.get("filename"), os.path.basename(cand_path)):
                parsed_sc = _extract_skycell_token(name_cand, cat_str, oe_str)
                if len(parsed_sc) > 0:
                    field_key = parsed_sc
                    break
        if field_key is None or str(field_key).strip() == "":
            if len(det_str) > 0:
                field_key = det_str
        if field_key is None or str(field_key).strip() == "":
            field_key = ds_info.get("field")
        if field_key is None or str(field_key).strip() == "":
            for name_cand in (fs_key, prod.get("productFilename"), prod.get("filename"), os.path.basename(cand_path)):
                parsed_sc = _extract_skycell_token(name_cand, cat_str, oe_str)
                if len(parsed_sc) > 0:
                    field_key = parsed_sc
                    break
        if field_key is None or str(field_key).strip() == "":
            field_key = "default_field"
        field_str = str(field_key).strip()
        if len(cat_str) > 0:
            if cat_str != "skycell" and len(det_str) > 0 and det_str != field_str.lower():
                group_key = cat_str + "::" + det_str + "::" + field_str
            else:
                group_key = cat_str + "::" + field_str
        else:
            group_key = field_str
        if group_key not in visits_by_field:
            visits_by_field[group_key] = []
        visits_by_field[group_key].append(
            {
                "path": cand_path,
                "time_mjd": mjd_val,
                "fileSetName": fs_key,
                "optical_element": str(oe_val or "").strip(),
            }
        )

    return {
        "datasets": datasets,
        "safe_products": safe_products,
        "downloaded_count": downloaded_count,
        "local_parquet_items": local_parquet_items,
        "visits_by_field": visits_by_field,
        "query_summary": query_summary,
        "mast_query_url": mast_query_url,
    }


def scan_roman_mast_targets(
    targets_count,
    custom_url,
    offline,
    output_paths,
    ra_val=268.9102,
    dec_val=-28.1122,
    radius_arcmin=12.0,
    filters=None,
    ml_sampler="emcee",
    scan_meta=None,
    download_roman=False,
    roman_cache_dir="",
    roman_max_mb=150.0
):
    """Query live Roman MAST safe products and ingest local Parquet catalogs/curves, with offline sim fallback."""
    log_path = output_paths["log_file"]
    if offline:
        log_worker_event(log_path, "roman_mast offline=True: running synthetic ROMAN_SIM benchmark fallback.")
        update_pipeline_state(
            "running",
            "roman_mast_offline",
            output_paths["candidates_csv"],
            output_paths["state_json"],
            "roman_mast",
            extra_fields={
                "active_url": "local://ROMAN_SIM",
                "active_source_url": "local://ROMAN_SIM",
                "roman_mast_status": "offline_fallback",
                "roman_mast_downloaded_count": 0,
                "roman_mast_last_query": "local://ROMAN_SIM",
            }
        )
        return scan_microlensing_targets(targets_count, output_paths, offline=True)

    safe_targets = max(1, min(200, int(targets_count)))
    clean_custom = str(custom_url or "").strip()
    if clean_custom.startswith("file://"):
        clean_custom = clean_custom[len("file://"):]

    def _ingest_local_parquet(pq_path, event_label):
        low_p = str(pq_path).lower()
        is_cat = ("_cat.parquet" in low_p) or ("catalog" in os.path.basename(low_p))
        if is_cat:
            cat_rows, cat_meta = data_fetch.load_roman_source_catalog(
                pq_path,
                ra_deg=ra_val,
                dec_deg=dec_val,
                radius_arcsec=float(radius_arcmin) * 60.0,
                point_sources_only=True,
                max_rows=safe_targets,
                max_full_load_bytes=data_fetch.ROMAN_SAFE_MAX_BYTES
            )
            log_worker_event(
                log_path,
                "Roman L4 catalog loaded: "
                + os.path.basename(pq_path)
                + " | matched="
                + str(cat_meta["total_matched"])
                + " | returned="
                + str(cat_meta["returned_rows"])
                + " | streamed="
                + str(cat_meta["streamed"])
            )
            return 0, len(cat_rows)

        t_arr, f_arr, e_arr, lc_meta = data_fetch.load_roman_parquet_lightcurve(
            pq_path,
            max_full_load_bytes=data_fetch.ROMAN_SAFE_MAX_BYTES
        )
        if len(t_arr) < 12:
            log_worker_event(log_path, "Roman Parquet light curve too short (<12 pts): " + os.path.basename(pq_path))
            return 0, 0
        dec_out = _evaluate_and_export_microlensing(
            event_label,
            t_arr,
            f_arr,
            e_arr,
            output_paths,
            ra_val=ra_val,
            dec_val=dec_val,
            fit_telescop="ROMAN",
            scan_mode="roman_mast",
            ml_sampler=ml_sampler,
            is_simulated=False,
            mag_ref=lc_meta.get("mag_ref")
        )
        if is_candidate_export_decision(dec_out):
            return 1, 1
        return 0, 1

    # Direct local Parquet path bypasses MAST network calls
    if len(clean_custom) > 0 and clean_custom.lower().endswith(".parquet") and os.path.isfile(clean_custom):
        base_label = os.path.splitext(os.path.basename(clean_custom))[0].upper()
        local_pq_url = "file://" + os.path.abspath(clean_custom)
        update_pipeline_state(
            "running",
            base_label,
            output_paths["candidates_csv"],
            output_paths["state_json"],
            "roman_mast",
            extra_fields={
                "active_url": local_pq_url,
                "active_source_url": local_pq_url,
                "roman_mast_last_query": clean_custom,
            }
        )
        found_c, ingested_c = _ingest_local_parquet(clean_custom, base_label)
        update_pipeline_state(
            "running",
            base_label,
            output_paths["candidates_csv"],
            output_paths["state_json"],
            "roman_mast",
            extra_fields={
                "active_url": local_pq_url,
                "active_source_url": local_pq_url,
                "roman_mast_status": "local_parquet_ok",
                "roman_mast_datasets_count": 1,
                "roman_mast_safe_products_count": ingested_c,
                "roman_mast_downloaded_count": 0,
                "roman_mast_last_query": clean_custom,
            }
        )
        if isinstance(scan_meta, dict):
            scan_meta["total_count"] = 1
            scan_meta["next_offset"] = 1
        return found_c

    mast_ctx = _discover_and_group_roman_mast_products(
        "roman_mast",
        safe_targets,
        output_paths,
        ra_val,
        dec_val,
        radius_arcmin,
        filters,
        download_roman,
        roman_cache_dir,
        roman_max_mb,
        log_path
    )
    datasets = mast_ctx["datasets"]
    safe_products = mast_ctx["safe_products"]
    downloaded_count = mast_ctx["downloaded_count"]
    local_parquet_items = mast_ctx["local_parquet_items"]
    visits_by_field = mast_ctx["visits_by_field"]
    query_summary = mast_ctx["query_summary"]
    mast_query_url = mast_ctx["mast_query_url"]

    found_count = 0
    consumed_cat_paths = set()
    multivisit_lc_count = 0
    for field_name, visit_group in visits_by_field.items():
        if len(visit_group) < 2:
            continue
        if not _has_worker_ram_headroom(log_path, "roman_mast multivisit match"):
            break
        mv_curves = data_fetch.build_roman_multivisit_lightcurves(
            visit_group,
            match_radius_arcsec=0.15,
            point_sources_only=True,
            min_visits=2,
            max_stars=safe_targets,
            ra_deg=ra_val,
            dec_deg=dec_val,
            radius_arcsec=float(radius_arcmin) * 60.0,
            visit_point_sources_only=False,
            visit_max_rows=50000
        )
        for v_item in visit_group:
            consumed_cat_paths.add(v_item["path"])
        multivisit_lc_count = multivisit_lc_count + len(mv_curves)
        log_worker_event(
            log_path,
            "Roman multi-visit match complete: field="
            + field_name
            + " | visits="
            + str(len(visit_group))
            + " | curves="
            + str(len(mv_curves))
        )
        active_field_url = mast_query_url + "&skycell=" + str(field_name)
        for t_mv, f_mv, e_mv, mv_meta in mv_curves:
            if not _has_worker_ram_headroom(log_path, "roman_mast multivisit fit"):
                break
            if len(t_mv) < 12:
                continue
            star_lbl = str(mv_meta.get("label", "STAR")).strip().replace(" ", "_")
            ev_label = "ROMAN_" + star_lbl.upper()
            ev_ra = _safe_worker_float(mv_meta.get("ra_psf"), ra_val)
            ev_dec = _safe_worker_float(mv_meta.get("dec_psf"), dec_val)
            update_pipeline_state(
                "running",
                ev_label,
                output_paths["candidates_csv"],
                output_paths["state_json"],
                "roman_mast",
                extra_fields={
                    "active_url": active_field_url,
                    "active_source_url": active_field_url,
                    "roman_mast_last_query": query_summary,
                }
            )
            dec_mv = _evaluate_and_export_microlensing(
                ev_label,
                t_mv,
                f_mv,
                e_mv,
                output_paths,
                ra_val=ev_ra,
                dec_val=ev_dec,
                fit_telescop="ROMAN",
                scan_mode="roman_mast",
                ml_sampler=ml_sampler,
                is_simulated=False
            )
            if is_candidate_export_decision(dec_mv):
                found_count = found_count + 1

    for cand_path, is_cat_file, _ in local_parquet_items:
        if is_cat_file and cand_path in consumed_cat_paths:
            continue
        if not _has_worker_ram_headroom(log_path, "roman_mast product ingest"):
            break
        ev_label = os.path.splitext(os.path.basename(cand_path))[0].upper()
        active_prod_url = mast_query_url + "&product=" + os.path.basename(cand_path)
        update_pipeline_state(
            "running",
            ev_label,
            output_paths["candidates_csv"],
            output_paths["state_json"],
            "roman_mast",
            extra_fields={
                "active_url": active_prod_url,
                "active_source_url": active_prod_url,
                "roman_mast_last_query": query_summary,
            }
        )
        f_inc, _ = _ingest_local_parquet(cand_path, ev_label)
        found_count = found_count + f_inc

    update_pipeline_state(
        "running",
        "roman_mast_done",
        output_paths["candidates_csv"],
        output_paths["state_json"],
        "roman_mast",
        extra_fields={
            "active_url": mast_query_url,
            "active_source_url": mast_query_url,
            "roman_mast_status": "ok",
            "roman_mast_datasets_count": len(datasets),
            "roman_mast_safe_products_count": len(safe_products),
            "roman_mast_downloaded_count": downloaded_count,
            "roman_mast_multivisit_curves": multivisit_lc_count,
            "roman_mast_last_query": query_summary,
        }
    )
    if isinstance(scan_meta, dict):
        scan_meta["total_count"] = len(datasets)
        scan_meta["next_offset"] = len(datasets)
    return found_count


# ---------------------------------------------------------------------
# NAME: Roman WFI Transit Discovery Pipeline
# FORMULA: N_epochs >= 100 -> detrend + BLS + odd-even/sharpness/blend vetting
# WHAT IT DOES: Scans dense Roman Parquet curves or synthetic 72-day GBTDS suite
# HOW IT HELPS: Reuses transit math engine for Roman while skipping TESS-only stages
# QUANTITIES:
#   targets_count   : Max targets or synthetic benchmark cases to scan (int)
#   custom_url      : Optional local .parquet path or file:// URI (string)
#   offline         : Run deterministic 72-day synthetic GBTDS benchmark (bool)
#   output_paths    : Resolved output paths dictionary (dict)
#   found_count     : Count of surviving transit candidates discovered (int)
# ---------------------------------------------------------------------
def scan_roman_transit_targets(
    targets_count,
    custom_url,
    offline,
    output_paths,
    ra_val=266.4168,
    dec_val=-29.0078,
    radius_arcmin=30.0,
    filters="F146",
    scan_meta=None,
    download_roman=False,
    roman_cache_dir="",
    roman_max_mb=130.0
):
    log_path = output_paths["log_file"]
    safe_targets = max(1, min(200, int(targets_count)))
    min_ep = max(transit_math.ROMAN_MIN_EPOCHS, int(config.MIN_POINTS_REQUIRED))
    batch_mono_records = []

    if offline:
        syn_count = max(1, min(50, safe_targets))
        sim_url = "local://ROMAN_GBDTS_TRANSIT_SIM"
        log_worker_event(
            log_path,
            "roman_transit offline=True: running deterministic 72-day GBTDS synthetic suite (count="
            + str(syn_count)
            + ", cadence=15min)."
        )
        suite = data_fetch.generate_roman_gbtds_benchmark_suite(
            count=syn_count,
            seed=42,
            season_days=data_fetch.ROMAN_GBDTS_DEFAULT_SEASON_DAYS,
            cadence_minutes=data_fetch.ROMAN_GBDTS_DEFAULT_CADENCE_MIN
        )
        found_count = 0
        for ev_id, t_sim, f_sim, e_sim, sim_meta in suite:
            if not _has_worker_ram_headroom(log_path, "roman_transit synthetic"):
                break
            active_sim_url = sim_url + "?case=" + str(sim_meta.get("case", "planet"))
            update_pipeline_state(
                "running",
                ev_id,
                output_paths["candidates_csv"],
                output_paths["state_json"],
                "roman_transit",
                extra_fields={
                    "active_url": active_sim_url,
                    "active_source_url": active_sim_url,
                    "roman_transit_status": "offline_synthetic",
                    "roman_transit_low_epoch_skipped": 0,
                    "roman_mast_last_query": sim_url,
                }
            )
            log_worker_event(
                log_path,
                "Evaluating synthetic Roman GBTDS "
                + ev_id
                + " | case="
                + str(sim_meta.get("case", "planet"))
                + " | N_epochs="
                + str(len(t_sim))
                + " | g="
                + str(round(float(sim_meta.get("blend_ratio", 0.0)), 3))
            )
            dec_sim = evaluate_transit_signal(
                ev_id,
                sim_meta,
                t_sim,
                f_sim,
                e_sim,
                output_paths,
                primary_mask_list=None,
                scan_mode="roman_transit",
                batch_mono_records=batch_mono_records,
                offline=True,
                hlsp_source="ROMAN_SIM"
            )
            del t_sim
            del f_sim
            del e_sim
            gc.collect()
            if dec_sim in ("planet_candidate", "anomaly_candidate", "monotransit_candidate"):
                found_count = (found_count + 1)

        enforce_batch_synchronous_epoch_guard(batch_mono_records, output_paths, log_path)
        for mono_rec in batch_mono_records:
            if mono_rec.get("demoted", False):
                found_count = max(0, (found_count - 1))

        update_pipeline_state(
            "running",
            "roman_transit_done",
            output_paths["candidates_csv"],
            output_paths["state_json"],
            "roman_transit",
            extra_fields={
                "active_url": sim_url,
                "active_source_url": sim_url,
                "roman_transit_status": "offline_synthetic",
                "roman_transit_low_epoch_skipped": 0,
                "roman_mast_last_query": sim_url,
            }
        )
        if isinstance(scan_meta, dict):
            scan_meta["total_count"] = len(suite)
            scan_meta["next_offset"] = len(suite)
        return found_count

    clean_custom = str(custom_url or "").strip()
    if clean_custom.startswith("file://"):
        clean_custom = clean_custom[len("file://"):]

    low_epoch_skipped = 0
    evaluated_count = 0

    def _run_transit_curve(ev_label, t_arr, f_arr, e_arr, meta_dict, active_url_val):
        nonlocal low_epoch_skipped
        nonlocal evaluated_count
        gate_ok, n_ep = transit_math.check_min_epoch_gate(t_arr, min_epochs=min_ep)
        if not gate_ok:
            low_epoch_skipped = (low_epoch_skipped + 1)
            log_worker_event(
                log_path,
                "Low-epoch gate skipped periodic BLS for "
                + ev_label
                + " (roman_transit): N_epochs="
                + str(n_ep)
                + " < "
                + str(min_ep)
                + " (use offline=True for 72-day synthetic GBTDS benchmark)"
            )
            update_pipeline_state(
                "running",
                ev_label,
                output_paths["candidates_csv"],
                output_paths["state_json"],
                "roman_transit",
                extra_fields={
                    "active_url": active_url_val,
                    "active_source_url": active_url_val,
                    "roman_transit_status": "low_epoch_skipped",
                    "roman_transit_low_epoch_skipped": low_epoch_skipped,
                }
            )
            return 0

        update_pipeline_state(
            "running",
            ev_label,
            output_paths["candidates_csv"],
            output_paths["state_json"],
            "roman_transit",
            extra_fields={
                "active_url": active_url_val,
                "active_source_url": active_url_val,
                "roman_transit_status": "evaluating",
                "roman_transit_low_epoch_skipped": low_epoch_skipped,
            }
        )
        dec_out = evaluate_transit_signal(
            ev_label,
            meta_dict,
            t_arr,
            f_arr,
            e_arr,
            output_paths,
            primary_mask_list=None,
            scan_mode="roman_transit",
            batch_mono_records=batch_mono_records,
            offline=False,
            hlsp_source="ROMAN"
        )
        if dec_out == "insufficient_epochs":
            low_epoch_skipped = (low_epoch_skipped + 1)
            update_pipeline_state(
                "running",
                ev_label,
                output_paths["candidates_csv"],
                output_paths["state_json"],
                "roman_transit",
                extra_fields={
                    "active_url": active_url_val,
                    "active_source_url": active_url_val,
                    "roman_transit_status": "low_epoch_skipped",
                    "roman_transit_low_epoch_skipped": low_epoch_skipped,
                }
            )
            return 0
        evaluated_count = (evaluated_count + 1)
        if dec_out in ("planet_candidate", "anomaly_candidate", "monotransit_candidate"):
            return 1
        return 0

    def _ingest_local_transit_parquet(pq_path, event_label, active_url_val):
        low_p = str(pq_path).lower()
        is_cat = ("_cat.parquet" in low_p) or ("catalog" in os.path.basename(low_p))
        if is_cat:
            cat_rows, cat_meta = data_fetch.load_roman_source_catalog(
                pq_path,
                ra_deg=ra_val,
                dec_deg=dec_val,
                radius_arcsec=float(radius_arcmin) * 60.0,
                point_sources_only=True,
                max_rows=safe_targets,
                max_full_load_bytes=data_fetch.ROMAN_SAFE_MAX_BYTES
            )
            log_worker_event(
                log_path,
                "Roman L4 catalog loaded (roman_transit): "
                + os.path.basename(pq_path)
                + " | matched="
                + str(cat_meta["total_matched"])
                + " | returned="
                + str(cat_meta["returned_rows"])
            )
            return 0, len(cat_rows)

        t_arr, f_arr, e_arr, lc_meta = data_fetch.load_roman_parquet_lightcurve(
            pq_path,
            max_full_load_bytes=data_fetch.ROMAN_SAFE_MAX_BYTES
        )
        meta_dict = {
            "ra": float(ra_val),
            "dec": float(dec_val),
            "teff": 0.0,
            "rstar": 0.0,
            "sector": 0,
            "ticid": 0,
            "telescop": "ROMAN",
            "hlsp_source": "ROMAN",
            "is_simulated": False,
        }
        if lc_meta.get("mag_ref") is not None:
            meta_dict["mag_ref"] = lc_meta.get("mag_ref")
        found_inc = _run_transit_curve(event_label, t_arr, f_arr, e_arr, meta_dict, active_url_val)
        return found_inc, 1

    # Direct local Parquet path bypasses MAST network calls
    if len(clean_custom) > 0 and clean_custom.lower().endswith(".parquet") and os.path.isfile(clean_custom):
        base_label = os.path.splitext(os.path.basename(clean_custom))[0].upper()
        local_pq_url = "file://" + os.path.abspath(clean_custom)
        found_c, ingested_c = _ingest_local_transit_parquet(clean_custom, base_label, local_pq_url)
        if evaluated_count > 0:
            final_local_status = "local_parquet_ok"
        elif low_epoch_skipped > 0:
            final_local_status = "low_epoch_skipped"
        else:
            final_local_status = "no_dense_curves"
        update_pipeline_state(
            "running",
            base_label,
            output_paths["candidates_csv"],
            output_paths["state_json"],
            "roman_transit",
            extra_fields={
                "active_url": local_pq_url,
                "active_source_url": local_pq_url,
                "roman_transit_status": final_local_status,
                "roman_transit_low_epoch_skipped": low_epoch_skipped,
                "roman_mast_datasets_count": 1,
                "roman_mast_safe_products_count": ingested_c,
                "roman_mast_downloaded_count": 0,
                "roman_mast_last_query": clean_custom,
            }
        )
        if isinstance(scan_meta, dict):
            scan_meta["total_count"] = 1
            scan_meta["next_offset"] = 1
        return found_c

    mast_ctx = _discover_and_group_roman_mast_products(
        "roman_transit",
        safe_targets,
        output_paths,
        ra_val,
        dec_val,
        radius_arcmin,
        filters,
        download_roman,
        roman_cache_dir,
        roman_max_mb,
        log_path
    )
    datasets = mast_ctx["datasets"]
    safe_products = mast_ctx["safe_products"]
    downloaded_count = mast_ctx["downloaded_count"]
    local_parquet_items = mast_ctx["local_parquet_items"]
    visits_by_field = mast_ctx["visits_by_field"]
    query_summary = mast_ctx["query_summary"]
    mast_query_url = mast_ctx["mast_query_url"]

    found_count = 0
    consumed_cat_paths = set()
    multivisit_lc_count = 0
    for field_name, visit_group in visits_by_field.items():
        if len(visit_group) < 2:
            continue
        if not _has_worker_ram_headroom(log_path, "roman_transit multivisit match"):
            break
        mv_curves = data_fetch.build_roman_multivisit_lightcurves(
            visit_group,
            match_radius_arcsec=0.15,
            point_sources_only=True,
            min_visits=2,
            max_stars=safe_targets,
            ra_deg=ra_val,
            dec_deg=dec_val,
            radius_arcsec=float(radius_arcmin) * 60.0,
            visit_point_sources_only=False,
            visit_max_rows=50000
        )
        for v_item in visit_group:
            consumed_cat_paths.add(v_item["path"])
        multivisit_lc_count = multivisit_lc_count + len(mv_curves)
        log_worker_event(
            log_path,
            "Roman multi-visit match complete (roman_transit): field="
            + field_name
            + " | visits="
            + str(len(visit_group))
            + " | curves="
            + str(len(mv_curves))
        )
        active_field_url = mast_query_url + "&skycell=" + str(field_name)
        for t_mv, f_mv, e_mv, mv_meta in mv_curves:
            if not _has_worker_ram_headroom(log_path, "roman_transit eval"):
                break
            star_lbl = str(mv_meta.get("label", "STAR")).strip().replace(" ", "_")
            ev_label = "ROMAN_" + star_lbl.upper()
            ev_ra = _safe_worker_float(mv_meta.get("ra_psf"), ra_val)
            ev_dec = _safe_worker_float(mv_meta.get("dec_psf"), dec_val)
            meta_mv = {
                "ra": ev_ra,
                "dec": ev_dec,
                "teff": 0.0,
                "rstar": 0.0,
                "sector": 0,
                "ticid": 0,
                "telescop": "ROMAN",
                "hlsp_source": "ROMAN",
                "is_simulated": False,
            }
            found_count = found_count + _run_transit_curve(
                ev_label, t_mv, f_mv, e_mv, meta_mv, active_field_url
            )

    for cand_path, is_cat_file, _ in local_parquet_items:
        if is_cat_file and cand_path in consumed_cat_paths:
            continue
        if not _has_worker_ram_headroom(log_path, "roman_transit product ingest"):
            break
        ev_label = os.path.splitext(os.path.basename(cand_path))[0].upper()
        active_prod_url = mast_query_url + "&product=" + os.path.basename(cand_path)
        f_inc, _ = _ingest_local_transit_parquet(cand_path, ev_label, active_prod_url)
        found_count = found_count + f_inc

    enforce_batch_synchronous_epoch_guard(batch_mono_records, output_paths, log_path)
    for mono_rec in batch_mono_records:
        if mono_rec.get("demoted", False):
            found_count = max(0, (found_count - 1))

    if evaluated_count > 0:
        final_status = "ok"
    elif low_epoch_skipped > 0:
        final_status = "low_epoch_skipped"
    else:
        final_status = "ok"

    update_pipeline_state(
        "running",
        "roman_transit_done",
        output_paths["candidates_csv"],
        output_paths["state_json"],
        "roman_transit",
        extra_fields={
            "active_url": mast_query_url,
            "active_source_url": mast_query_url,
            "roman_transit_status": final_status,
            "roman_transit_low_epoch_skipped": low_epoch_skipped,
            "roman_transit_evaluated_count": evaluated_count,
            "roman_mast_datasets_count": len(datasets),
            "roman_mast_safe_products_count": len(safe_products),
            "roman_mast_downloaded_count": downloaded_count,
            "roman_mast_multivisit_curves": multivisit_lc_count,
            "roman_mast_last_query": query_summary,
        }
    )
    if isinstance(scan_meta, dict):
        scan_meta["total_count"] = len(datasets)
        scan_meta["next_offset"] = len(datasets)
    return found_count


def parse_worker_args():
    parser = argparse.ArgumentParser(description="XWorlds Roman-Prep Discovery Worker")
    parser.add_argument(
        "--mode",
        choices=["sibling", "sector", "faint", "microlensing", "ogle", "candidates", "roman_mast", "roman_transit"],
        default="sibling"
    )
    parser.add_argument("--sector", type=int, default=config.SECTOR_DEFAULT)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--targets", type=int, default=config.BATCH_LIMIT)
    parser.add_argument("--order", choices=["reverse", "forward"], default="reverse")
    parser.add_argument("--skip-scanned", nargs="?", const=True, default=True, type=_parse_bool_flag)
    parser.add_argument("--no-skip-scanned", action="store_false", dest="skip_scanned")
    parser.add_argument("--toi", type=str, default="")
    parser.add_argument("--custom-url", type=str, default="")
    parser.add_argument("--dataset-id", type=str, default="")
    parser.add_argument("--dataset-url", type=str, default="")
    parser.add_argument("--dataset-label", type=str, default="")
    parser.add_argument("--dataset-source", type=str, default="")
    parser.add_argument("--ml-sampler", choices=["emcee", "nested"], default="emcee")
    parser.add_argument("--candidate-type", choices=["ogle", "tess", "simulated"], default="ogle")
    parser.add_argument("--target-filter", type=str, default="")
    parser.add_argument("--ra", type=float, default=268.9102)
    parser.add_argument("--dec", type=float, default=-28.1122)
    parser.add_argument("--radius-arcmin", type=float, default=12.0)
    parser.add_argument("--filters", type=str, default="")
    parser.add_argument("--download-roman", action="store_true", default=False)
    parser.add_argument("--roman-cache-dir", type=str, default="")
    parser.add_argument("--roman-max-mb", type=float, default=150.0)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output-dir", type=str, default="")
    return parser.parse_args()


# ---------------------------------------------------------------------
# NAME: Procedural Exoplanet Discovery Main Loop
# FORMULA: exact_count = count_unique_candidates(candidates_csv)
# WHAT IT DOES: Checks RAM bounds, executes selected discovery mode, syncs state
# HOW IT HELPS: Drives transit sibling hunting, sector scans, and Roman tests
# QUANTITIES:
#   args         : Parsed CLI arguments object (argparse.Namespace)
#   output_paths : Resolved output paths dictionary (dict)
#   new_found    : Count of newly detected candidates (integer)
# ---------------------------------------------------------------------
def run_worker_pipeline():
    args = parse_worker_args()
    output_paths = build_output_paths(args.output_dir)
    log_path = output_paths["log_file"]
    data_fetch.set_telemetry_log_path(log_path)
    data_fetch.set_toi_cache_path(os.path.join(output_paths["data_dir"], "toi_cache.csv"))
    data_fetch.set_state_json_path(output_paths["state_json"])
    data_fetch.load_persisted_doh_url(output_paths["state_json"])

    # Step 1: Write worker PID files when operating in active runtime directory
    if len(args.output_dir) == 0:
        for pf in (config.PID_WORKER, config.LOCAL_PID_WORKER):
            try:
                f_pid = open(pf, "w")
                f_pid.write(str(os.getpid()))
                f_pid.close()
            except Exception:
                pass

    # Step 2: Enforce lava-agni PRoot 3.50 GiB safety ceiling
    if not config.check_ram_limit():
        log_worker_event(log_path, "Aborting: RAM exceeds 3.50 GiB safety ceiling.")
        return

    ui_meta = {
        "sector": int(args.sector),
        "offset": int(args.offset),
        "targets": int(args.targets),
        "order": str(args.order),
        "skip_scanned": bool(args.skip_scanned),
        "custom_url": str(args.custom_url),
        "dataset_url": str(args.dataset_url),
        "dataset_label": str(args.dataset_label),
        "dataset_source": str(args.dataset_source),
        "ml_sampler": str(args.ml_sampler),
        "candidate_type": str(args.candidate_type),
        "target_filter": str(args.target_filter),
        "offline": bool(args.offline)
    }

    start_msg = (
        "Worker started | mode="
        + args.mode
        + " | targets="
        + str(args.targets)
        + " | order="
        + str(args.order)
        + " | skip_scanned="
        + str(args.skip_scanned)
        + " | offline="
        + str(args.offline)
        + " | ml_sampler="
        + str(args.ml_sampler)
    )
    if args.mode == "candidates":
        start_msg = start_msg + " | candidate_type=" + str(args.candidate_type)
    if len(str(args.target_filter).strip()) > 0:
        start_msg = start_msg + " | target_filter=" + str(args.target_filter).strip()
    log_worker_event(log_path, start_msg)
    if args.dataset_url and len(str(args.dataset_url).strip()) > 0:
        ds_label_txt = str(args.dataset_label).strip()
        if len(ds_label_txt) == 0:
            ds_label_txt = args.mode + " (sector=" + str(args.sector) + ")"
        log_worker_event(
            log_path,
            "Dataset selected: " + ds_label_txt + " | URL=" + str(args.dataset_url).strip()
        )

    init_meta = dict(ui_meta)
    if args.mode == "ogle" and (not args.offline):
        init_src_url = str(args.custom_url).strip()
        if len(init_src_url) == 0:
            init_src_url = str(args.dataset_url).strip()
        if len(init_src_url) == 0:
            init_src_url = "https://ogle.astrouw.edu.pl/ogle4/ews/ews.html"
        init_meta["active_url"] = init_src_url
    elif args.mode == "roman_mast" and (not args.offline):
        init_src_url = str(args.custom_url).strip()
        if len(init_src_url) == 0:
            init_src_url = str(args.dataset_url).strip()
        if len(init_src_url) == 0:
            init_src_url = (
                "mast://roman_wfi?ra="
                + format(float(args.ra), ".4f")
                + "&dec="
                + format(float(args.dec), "+.4f")
                + "&radius_arcmin="
                + format(min(float(args.radius_arcmin), 30.0), ".1f")
            )
            if args.filters is not None and str(args.filters).strip() != "":
                init_src_url = init_src_url + "&filters=" + str(args.filters).strip()
        init_meta["active_url"] = init_src_url
        init_meta["active_source_url"] = init_src_url
    elif args.mode == "roman_mast" and args.offline:
        init_meta["active_url"] = "local://ROMAN_SIM"
        init_meta["active_source_url"] = "local://ROMAN_SIM"
    elif args.mode == "roman_transit" and (not args.offline):
        init_src_url = str(args.custom_url).strip()
        if len(init_src_url) == 0:
            init_src_url = str(args.dataset_url).strip()
        if len(init_src_url) == 0:
            init_src_url = (
                "mast://roman_wfi?mode=roman_transit&ra="
                + format(float(args.ra), ".4f")
                + "&dec="
                + format(float(args.dec), "+.4f")
                + "&radius_arcmin="
                + format(min(float(args.radius_arcmin), 30.0), ".1f")
            )
            if args.filters is not None and str(args.filters).strip() != "":
                init_src_url = init_src_url + "&filters=" + str(args.filters).strip()
        init_meta["active_url"] = init_src_url
        init_meta["active_source_url"] = init_src_url
    elif args.mode == "roman_transit" and args.offline:
        init_meta["active_url"] = "local://ROMAN_GBDTS_TRANSIT_SIM"
        init_meta["active_source_url"] = "local://ROMAN_GBDTS_TRANSIT_SIM"

    update_pipeline_state(
        "running",
        "initializing",
        output_paths["candidates_csv"],
        output_paths["state_json"],
        args.mode,
        extra_fields=init_meta
    )

    if args.skip_scanned:
        scanned_targets = data_fetch.load_scanned_targets_from_ecsv(output_paths["candidates_ecsv"])
    else:
        scanned_targets = set()

    batch_meta = {
        "skipped_count": 0,
        "next_offset": max(0, int(args.offset)),
        "total_count": None,
        "latest_release_id": None
    }

    if (not args.offline) and (args.mode not in ("candidates", "roman_mast", "roman_transit")):
        run_live_preflight_probe(args.mode, log_path, offline=False)

    # Step 3: Dispatch selected science scan mode
    new_found = 0
    if args.mode == "sibling":
        new_found = scan_toi_siblings(
            args.targets,
            args.toi,
            args.offline,
            output_paths,
            sector=args.sector,
            dataset_url=args.dataset_url,
            offset=args.offset,
            order=args.order,
            skip_targets=scanned_targets,
            skip_scanned=args.skip_scanned,
            scan_meta=batch_meta
        )
    elif args.mode == "sector":
        new_found = scan_sector_targets(
            args.sector,
            args.offset,
            args.targets,
            args.custom_url,
            args.offline,
            output_paths,
            dataset_url=args.dataset_url,
            order=args.order,
            skip_targets=scanned_targets,
            skip_scanned=args.skip_scanned,
            scan_meta=batch_meta
        )
    elif args.mode == "faint":
        new_found = scan_faint_hlsp_targets(
            args.sector,
            args.offset,
            args.targets,
            args.custom_url,
            args.offline,
            output_paths,
            dataset_url=args.dataset_url,
            order=args.order,
            skip_targets=scanned_targets,
            skip_scanned=args.skip_scanned,
            scan_meta=batch_meta
        )
    elif args.mode == "microlensing":
        new_found = scan_microlensing_targets(args.targets, output_paths, offline=args.offline)
        batch_meta["next_offset"] = (max(0, int(args.offset)) + max(1, int(args.targets)))
    elif args.mode == "ogle":
        new_found = scan_ogle_microlensing_targets(
            args.targets,
            args.custom_url,
            args.offline,
            output_paths,
            dataset_url=args.dataset_url,
            offset=args.offset,
            order=args.order,
            skip_targets=scanned_targets,
            skip_scanned=args.skip_scanned,
            scan_meta=batch_meta,
            ml_sampler=args.ml_sampler
        )
    elif args.mode == "candidates":
        new_found = scan_saved_candidates(
            args.targets,
            output_paths,
            target_filter=args.target_filter,
            ml_sampler=args.ml_sampler,
            offline=args.offline,
            scan_meta=batch_meta,
            candidate_type=args.candidate_type
        )
    elif args.mode == "roman_mast":
        new_found = scan_roman_mast_targets(
            args.targets,
            args.custom_url,
            args.offline,
            output_paths,
            ra_val=args.ra,
            dec_val=args.dec,
            radius_arcmin=args.radius_arcmin,
            filters=args.filters,
            ml_sampler=args.ml_sampler,
            scan_meta=batch_meta,
            download_roman=args.download_roman,
            roman_cache_dir=args.roman_cache_dir,
            roman_max_mb=args.roman_max_mb
        )
    elif args.mode == "roman_transit":
        new_found = scan_roman_transit_targets(
            args.targets,
            args.custom_url,
            args.offline,
            output_paths,
            ra_val=args.ra,
            dec_val=args.dec,
            radius_arcmin=args.radius_arcmin,
            filters=args.filters,
            scan_meta=batch_meta,
            download_roman=args.download_roman,
            roman_cache_dir=args.roman_cache_dir,
            roman_max_mb=args.roman_max_mb
        )

    # Step 4: Persist scan_progress.json and synchronize idle state
    ds_id = catalog_index.resolve_dataset_id(
        args.mode,
        sector=args.sector,
        dataset_url=args.dataset_url,
        dataset_source=args.dataset_source,
        dataset_id=args.dataset_id
    )
    prog_path = os.path.join(os.path.dirname(os.path.abspath(output_paths["state_json"])), "scan_progress.json")
    catalog_index.update_scan_progress_record(
        args.mode,
        ds_id,
        args.order,
        last_offset=int(args.offset),
        next_offset=int(batch_meta.get("next_offset", int(args.offset))),
        latest_release_id=batch_meta.get("latest_release_id"),
        total_count=batch_meta.get("total_count"),
        progress_path=prog_path
    )
    update_pipeline_state(
        "idle",
        "none",
        output_paths["candidates_csv"],
        output_paths["state_json"],
        args.mode,
        extra_fields=ui_meta
    )
    total_unique = export_tools.count_unique_candidates(output_paths["candidates_csv"])
    log_worker_event(
        log_path,
        "Worker complete | new_candidates=" + str(new_found) + " | unique_rows=" + str(total_unique)
    )

    # Step 5: Remove worker PID locks cleanly
    if len(args.output_dir) == 0:
        for pf in (config.PID_WORKER, config.LOCAL_PID_WORKER):
            if os.path.exists(pf):
                try:
                    os.unlink(pf)
                except Exception:
                    pass


if __name__ == "__main__":
    run_worker_pipeline()
