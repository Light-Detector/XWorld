# =====================================================================
# FILE: exo_worker.py
# WHAT IT IS: Dual-mode exoplanet discovery and vetting worker process
# WHAT IT DOES: Scans TOI siblings, MAST sectors, and Roman microlensing alerts
# HOW IT HELPS: Runs transit and lensing science cleanly under bounded mobile RAM
# =====================================================================

import os
import sys
import gc
import json
import time
import resource
import datetime
import argparse
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from xworlds import config, data_fetch, transit_math, export_tools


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

    # Step 2: Create output directories safely
    os.makedirs(paths["data_dir"], exist_ok=True)
    os.makedirs(paths["exports_dir"], exist_ok=True)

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
# NAME: Shared Transit Analysis & Vetting Runner
# FORMULA: is_candidate = (sde >= 7.0) and (oe_ratio >= 0.65) and is_box and is_flat
# WHAT IT DOES: Normalizes flux+err, cleans gaps, masks TOIs, runs BLS, and exports
# HOW IT HELPS: Runs unified science vetting across sibling, sector, and offline modes
# QUANTITIES:
#   target_id         : Target TIC star label (string)
#   meta              : Dictionary with ra, dec, teff, rstar, sector, ticid keys
#   t                 : Observed timestamps array (NumPy 1D array, d)
#   f                 : Raw observed flux array (NumPy 1D array, e-/s)
#   err               : Raw observed error array (NumPy 1D array, e-/s)
#   output_paths      : Resolved output directory paths dictionary (dict)
#   primary_mask_list : List of known TOI dicts to align and mask (list or None)
#   scan_mode         : Scan mode name ("sibling", "sector", "offline") (string)
#   decision          : Scientific vetting classification string (string)
# ---------------------------------------------------------------------
def evaluate_transit_signal(
    target_id,
    meta,
    t,
    f,
    err,
    output_paths,
    primary_mask_list=None,
    scan_mode="transit"
):
    # Step 1: Record start time and normalize BOTH flux and uncertainty arrays together
    t_start = time.time()
    log_path = output_paths["log_file"]
    norm_f, norm_err = transit_math.normalize_flux_and_error(f, err)

    # Step 2: Clip upward outliers and mask points near downlink gaps and edges
    t_work, f_work, e_work = transit_math.clean_tess_outliers_and_gaps(t, norm_f, norm_err)

    # Step 3: Refine local epochs and mask all known TOIs when searching siblings
    masked_periods = []
    if primary_mask_list is not None and len(primary_mask_list) > 0:
        tmp_trend = transit_math.compute_median_trend(t_work, f_work, 0.50)
        tmp_det = (f_work - tmp_trend) + 1.0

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

        del tmp_trend
        del tmp_det

    # Step 4: Extract trend and compute flat detrended flux on residual points
    trend_work = transit_math.compute_median_trend(t_work, f_work, 0.50)
    detrended_work = (f_work - trend_work) + 1.0
    raw_var = transit_math.compute_raw_variability_ratio(f_work)

    # Step 5: Compute extended BLS spectrum up to min(15.0, 0.55 * time_span)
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

    # Step 6: Execute strict Odd/Even parity, Box Sharpness, Flatness, and Monotransit tests
    oe_ratio, diff_sigma, has_both_parities, is_oe_valid = transit_math.check_odd_even_metrics(
        t_work,
        detrended_work,
        best_p,
        best_t0,
        best_dur
    )
    sharpness, is_box = transit_math.check_box_sharpness(
        t_work,
        detrended_work,
        best_p,
        best_t0,
        best_dur
    )
    mono_depth, mono_snr, is_mono = transit_math.check_monotransit(t_work, detrended_work)
    flat_snr, is_flat = transit_math.check_baseline_flatness(
        t_work,
        detrended_work,
        best_p,
        best_t0,
        best_dur,
        best_depth
    )

    # Step 7: Reject alias matching any masked TOI orbital period
    is_alias = False
    for m_p in masked_periods:
        if m_p > config.TOLERANCE_ZERO:
            rel_diff = (abs(best_p - m_p) / m_p)
            if abs(best_p - m_p) < 0.08 or rel_diff < 0.015:
                is_alias = True

    # Step 8: Apply strict hierarchical false-positive classification gates
    is_eb_rejected = False
    if has_both_parities and best_sde >= config.SDE_THRESHOLD and oe_ratio < 0.65:
        is_eb_rejected = True

    if is_alias:
        decision = "rejected_alias"
    elif is_eb_rejected:
        # Never allow monotransit gate to override an eclipsing binary parity failure
        decision = "rejected_eclipsing_binary"
    elif best_sde >= config.SDE_THRESHOLD and is_oe_valid and oe_ratio >= 0.65 and is_box and is_flat:
        if best_depth >= config.DEPTH_MIN and best_depth <= config.DEPTH_MAX:
            if primary_mask_list is not None and len(primary_mask_list) > 0:
                decision = "sibling_candidate"
            else:
                decision = "planet_candidate"
        else:
            decision = "anomaly_candidate"
    elif is_mono and (raw_var < 1.3 or sharpness > 2.4):
        decision = "monotransit_candidate"
    elif best_sde <= 7.2 and raw_var < 1.3:
        decision = "no_transit"
    elif raw_var >= 1.3 or (best_sde > 7.2 and sharpness <= 2.4) or best_sde >= config.SDE_THRESHOLD:
        decision = "rejected_variable"
    else:
        decision = "no_transit"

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
        + "% | OE_Ratio="
        + str(round(oe_ratio, 3))
        + " | Sharp="
        + str(round(sharpness, 2))
        + " | RawVar="
        + str(round(raw_var, 2))
        + " | MonoSNR="
        + str(round(mono_snr, 2))
        + " | RAM="
        + str(ram_mb)
        + "MB ("
        + str(elapsed_s)
        + "s)"
    )

    # Step 9: Compute centered orbital phase in hours for plots and FITS
    safe_tag = target_id.replace(" ", "_").replace("/", "_")
    png_name = safe_tag + ".png"
    png_path = os.path.join(output_paths["exports_dir"], png_name)

    if best_p > config.TOLERANCE_ZERO:
        folded = np.mod((t_work - best_t0) + (0.5 * best_p), best_p) - (0.5 * best_p)
        phase_hr = (folded * 24.0)
    else:
        phase_hr = np.zeros_like(t_work, dtype=np.float64)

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

    # Step 10: Write standardized TESS FITS table with full metadata headers
    ra_deg = float(meta.get("ra", 0.0))
    dec_deg = float(meta.get("dec", 0.0))
    teff_k = float(meta.get("teff", 0.0))
    rstar_sun = float(meta.get("rstar", 0.0))
    sector_num = int(meta.get("sector", 0))
    tic_num = int(meta.get("ticid", 0))

    fits_name = "hlsp_exo_" + safe_tag.lower() + ".fits"
    fits_path = os.path.join(output_paths["exports_dir"], fits_name)
    tess_cards = {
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
        "DISPOS": decision
    }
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

    # Step 11: Update deduplicated 17-column CSV and ECSV catalogs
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
        scan_mode=scan_mode
    )
    export_tools.export_ecsv_catalog(
        output_paths["candidates_csv"],
        output_paths["candidates_ecsv"]
    )

    # Step 12: Delete arrays and invoke garbage collector to reclaim RAM
    del norm_f
    del norm_err
    del t_work
    del f_work
    del e_work
    del trend_work
    del detrended_work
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
def scan_toi_siblings(targets_count, toi_override, offline, output_paths):
    # Step 1: Load requested specific TOI or TOI catalog batch
    log_path = output_paths["log_file"]
    if toi_override and len(toi_override.strip()) > 0:
        log_worker_event(log_path, "Looking up target " + toi_override + "...")
        one_item = data_fetch.fetch_single_toi_by_name(toi_override, offline=offline)
        if one_item is not None:
            toi_list = [one_item]
        else:
            toi_list = []
    else:
        log_worker_event(log_path, "Querying TOI catalog (limit=" + str(targets_count) + ")...")
        toi_list = data_fetch.fetch_toi_target_catalog(limit=targets_count, offline=offline)

    found_count = 0
    for entry in toi_list:
        tic_id = entry["tic_id"]
        toi_id = entry["toi"]
        label = tic_id + "_TOI_" + str(toi_id)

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
                "ticid": entry["tid"]
            }
            mask_list = [{"toi": toi_id, "period": p_b, "epoch": t0_b, "duration": dur_b}]
        else:
            fits_url = data_fetch.resolve_tic_fits_url(tic_id)
            if len(fits_url) == 0:
                log_worker_event(log_path, "No public TESS FITS URL for " + tic_id + ". Skipping.")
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
            stream = data_fetch.fetch_fits_to_ram(fits_url)
            t, f, err, meta = data_fetch.read_fits_light_curve_with_meta(stream)
            if stream is not None:
                stream.close()
                del stream
            if t is None or len(t) < config.MIN_POINTS_REQUIRED:
                log_worker_event(log_path, "Insufficient FITS cadences for " + label + ". Skipping.")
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

        # Step 3: Evaluate masked residual light curve for outer siblings
        decision = evaluate_transit_signal(
            label,
            meta,
            t,
            f,
            err,
            output_paths,
            primary_mask_list=mask_list,
            scan_mode="sibling"
        )
        del t
        del f
        del err
        gc.collect()

        if decision in ("sibling_candidate", "planet_candidate", "anomaly_candidate", "monotransit_candidate"):
            found_count = (found_count + 1)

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
def scan_sector_targets(sector, offset, targets_count, custom_url, offline, output_paths):
    # Step 1: Build target list from custom URL or MAST sector slice
    log_path = output_paths["log_file"]
    target_items = []
    if custom_url and len(custom_url.strip()) > 0:
        target_items.append(
            {
                "tic_id": "TIC_CUSTOM",
                "url": custom_url.strip(),
                "sector": sector,
                "source": "custom_url"
            }
        )
    else:
        log_worker_event(
            log_path,
            "Slicing TESS Sector " + str(sector) + " manifest (offset=" + str(offset) + ", count=" + str(targets_count) + ")..."
        )
        target_items = data_fetch.fetch_sector_manifest_slice(
            sector=sector,
            offset=offset,
            count=targets_count,
            offline=offline
        )

    found_count = 0
    for item in target_items:
        tic_id = item["tic_id"]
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
            t, f = generate_simulated_star(3.52, 1.25, 0.012, 0.12, 0.0015)
            err = np.full_like(f, 0.0015, dtype=np.float64)
            meta = {
                "ra": 271.8281,
                "dec": -28.4590,
                "teff": 5778.0,
                "rstar": 1.0,
                "sector": sector,
                "ticid": 987654321
            }
            active_mode = "offline"
        else:
            is_novel = data_fetch.check_nasa_tap_novelty(tic_id)
            if not is_novel:
                log_worker_event(log_path, tic_id + " is already in NASA catalog. Skipping.")
                continue

            log_worker_event(log_path, "Streaming MAST URL: " + item["url"])
            stream = data_fetch.fetch_fits_to_ram(item["url"])
            t, f, err, meta = data_fetch.read_fits_light_curve_with_meta(stream)
            if stream is not None:
                stream.close()
                del stream
            if t is None or len(t) < config.MIN_POINTS_REQUIRED:
                log_worker_event(log_path, "FITS stream empty or invalid for " + tic_id + ". Skipping.")
                continue
            if meta.get("sector", 0) == 0:
                meta["sector"] = sector
            if meta.get("ticid", 0) == 0:
                clean_digits = tic_id.replace("TIC_", "")
                if clean_digits.isdigit():
                    meta["ticid"] = int(clean_digits)
            active_mode = "sector"

        # Step 3: Run full photometry and transit detection pipeline
        decision = evaluate_transit_signal(
            tic_id,
            meta,
            t,
            f,
            err,
            output_paths,
            primary_mask_list=None,
            scan_mode=active_mode
        )
        del t
        del f
        del err
        gc.collect()

        if decision in ("planet_candidate", "anomaly_candidate", "monotransit_candidate"):
            found_count = (found_count + 1)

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
def scan_microlensing_targets(targets_count, output_paths):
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
            + " pts) | PeakSig="
            + str(round(max_sigma, 2))
            + " | RAM="
            + str(ram_mb)
            + "MB ("
            + str(elapsed_s)
            + "s)"
        )

        # Step 5: Export 3-panel plot, Roman FITS table, deduplicated CSV, and ECSV
        png_name = event_id + ".png"
        png_path = os.path.join(output_paths["exports_dir"], png_name)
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

        fits_name = "hlsp_exo_" + event_id.lower() + ".fits"
        fits_path = os.path.join(output_paths["exports_dir"], fits_name)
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
            scan_mode="microlensing"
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
# NAME: Worker CLI Arguments Parser
# FORMULA: args = parser.parse_args()
# WHAT IT DOES: Parses worker discovery mode, sector, TOI target, and options
# HOW IT HELPS: Connects HTTP control endpoints and manual CLI runs cleanly
# QUANTITIES:
#   args : Parsed argparse Namespace object
# ---------------------------------------------------------------------
def parse_worker_args():
    parser = argparse.ArgumentParser(description="XWorlds Roman-Prep Discovery Worker")
    parser.add_argument("--mode", choices=["sibling", "sector", "microlensing"], default="sibling")
    parser.add_argument("--sector", type=int, default=55)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--targets", type=int, default=1)
    parser.add_argument("--toi", type=str, default="")
    parser.add_argument("--custom-url", type=str, default="")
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
        "custom_url": str(args.custom_url),
        "offline": bool(args.offline)
    }

    log_worker_event(
        log_path,
        "Worker started | mode="
        + args.mode
        + " | targets="
        + str(args.targets)
        + " | offline="
        + str(args.offline)
    )
    update_pipeline_state(
        "running",
        "initializing",
        output_paths["candidates_csv"],
        output_paths["state_json"],
        args.mode,
        extra_fields=ui_meta
    )

    # Step 3: Dispatch selected science scan mode
    new_found = 0
    if args.mode == "sibling":
        new_found = scan_toi_siblings(args.targets, args.toi, args.offline, output_paths)
    elif args.mode == "sector":
        new_found = scan_sector_targets(
            args.sector,
            args.offset,
            args.targets,
            args.custom_url,
            args.offline,
            output_paths
        )
    elif args.mode == "microlensing":
        new_found = scan_microlensing_targets(args.targets, output_paths)

    # Step 4: Synchronize idle state with exact unique candidate row count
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
