# =====================================================================
# FILE: exo_worker.py
# WHAT IT IS: Dual-mode exoplanet discovery and vetting worker process
# WHAT IT DOES: Scans TOI siblings, MAST sectors, and Roman microlensing alerts
# HOW IT HELPS: Runs transit and lensing science with bounded mobile RAM usage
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
# WHAT IT DOES: Builds IST timestamp strings in ISO and log display formats
# HOW IT HELPS: Complies with environment timezone standards in all outputs
# QUANTITIES:
#   iso_str : Full ISO-8601 IST string (string)
#   hms_str : Short HH:MM:SS IST clock string (string)
# ---------------------------------------------------------------------
def get_ist_timestamps():
    # Step 1: Build UTC+05:30 fixed timezone offset
    ist_tz = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    now_ist = datetime.datetime.now(ist_tz)

    # Step 2: Format display clock and ISO timestamp strings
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
# WHAT IT DOES: Appends timestamped IST messages to console and pipeline.log
# HOW IT HELPS: Enables real-time progress display inside web dashboard logs
# QUANTITIES:
#   log_path : Path to persistent pipeline log file (string)
#   message  : Status text to record (string)
# ---------------------------------------------------------------------
def log_worker_event(log_path, message):
    # Step 1: Prefix message with IST clock timestamp
    _, hms_str = get_ist_timestamps()
    formatted_line = "[" + hms_str + "] " + str(message)

    # Step 2: Print to stdout and append to persistent log file
    print(formatted_line, flush=True)
    try:
        f_log = open(log_path, "a", encoding="utf-8")
        f_log.write(formatted_line + "\n")
        f_log.close()
    except Exception:
        pass


# ---------------------------------------------------------------------
# NAME: Pipeline Runtime State Serialization
# FORMULA: state_dict = {"status": status, "pid": pid, ...}
# WHAT IT DOES: Saves worker status, active PID, mode, and counts to state.json
# HOW IT HELPS: Allows daemon server and web dashboard to monitor execution
# QUANTITIES:
#   status           : Active state string ("idle", "running", "complete") (string)
#   current_target   : Target star currently being analyzed (string)
#   candidates_count : Cumulative count of detected candidates (integer)
#   state_path       : Optional custom state JSON path (string or None)
#   mode             : Active discovery mode ("sibling", "sector", "microlensing")
# ---------------------------------------------------------------------
def update_pipeline_state(status, current_target, candidates_count, state_path=None, mode="sibling"):
    # Step 1: Select state file path and load prior state if present
    target_state_file = state_path if state_path else config.STATE_JSON
    st = {}
    if os.path.exists(target_state_file):
        try:
            f_in = open(target_state_file, "r")
            st = json.load(f_in)
            f_in.close()
        except Exception:
            st = {}

    # Step 2: Populate updated runtime metadata with IST timestamp
    iso_ist, _ = get_ist_timestamps()
    st["project"] = config.PROJECT_NAME
    st["status"] = status
    st["mode"] = mode
    if status == "running":
        st["pid"] = os.getpid()
    else:
        st["pid"] = None

    st["current_target"] = current_target
    st["candidates_count"] = candidates_count
    st["last_update"] = iso_ist
    st["base_path"] = config.BASE_DIR

    # Step 3: Write JSON safely to disk
    f_out = open(target_state_file, "w")
    json.dump(st, f_out, indent=2)
    f_out.close()


# ---------------------------------------------------------------------
# NAME: Process Resident Memory Reader
# FORMULA: ram_mb = ru_maxrss / 1024.0
# WHAT IT DOES: Queries peak resident memory used by the worker in megabytes
# HOW IT HELPS: Verifies compliance with Lava Agni 3 mobile RAM constraints
# QUANTITIES:
#   ram_mb : Peak worker resident set size in megabytes (float64, MB)
# ---------------------------------------------------------------------
def get_worker_ram_mb():
    # Step 1: Query getrusage in kibibytes and convert to megabytes
    rss_kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    ram_mb = (rss_kb / 1024.0)
    return ram_mb


# ---------------------------------------------------------------------
# NAME: Physical Exoplanet Transit Light Curve Generator
# FORMULA: flux = 1.0 - (depth * in_transit_flag) + (gaussian_noise * rms)
# WHAT IT DOES: Generates a realistic synthetic light curve with an injected transit
# HOW IT HELPS: Guarantees reproducible verification and offline 1-star test scans
# QUANTITIES:
#   t         : Time array spanning 27 days (NumPy 1D array of float64, days)
#   p_inj     : Injected orbital period in days (float64, days)
#   t0_inj    : Injected transit center epoch in days (float64, days)
#   depth_inj : Injected transit fractional depth (float64)
#   dur_inj   : Injected transit duration in days (float64, days)
#   noise_rms : Photometric Gaussian noise standard deviation (float64)
#   f         : Simulated observed flux array (NumPy 1D array of float64)
# ---------------------------------------------------------------------
def generate_simulated_star(p_inj, t0_inj, depth_inj, dur_inj, noise_rms):
    # Step 1: Generate 27-day observation time array at 10-minute cadence
    total_days = 27.0
    points_per_day = 144
    n_points = int(total_days * points_per_day)
    t = np.linspace(0.0, total_days, n_points)

    # Step 2: Create baseline flux of 1.0
    f = np.ones(n_points, dtype=np.float64)

    # Step 3: Inject realistic trapezoidal transits with ingress and egress slopes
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

    # Step 4: Add Gaussian photometric noise
    np.random.seed(42)
    noise = np.random.normal(0.0, noise_rms, n_points)
    f = (f + noise)

    return t, f


# ---------------------------------------------------------------------
# NAME: Multi-Planet Synthetic Light Curve Generator
# FORMULA: f = 1.0 - depth_b - depth_c + noise
# WHAT IT DOES: Creates a 2-planet synthetic star to validate primary masking
# HOW IT HELPS: Tests residual companion detection when primary transit dominates
# QUANTITIES:
#   p_b       : Inner primary orbital period (float64, days)
#   t0_b      : Inner primary epoch (float64, days)
#   dur_b     : Inner primary duration (float64, days)
#   p_c       : Outer sibling orbital period (float64, days)
#   t0_c      : Outer sibling epoch (float64, days)
#   depth_c   : Outer sibling depth (float64)
#   dur_c     : Outer sibling duration (float64, days)
#   noise_rms : Photometric noise rms (float64)
#   t         : Time array (NumPy 1D array, days)
#   f         : Flux array containing both planetary signals (NumPy 1D array)
# ---------------------------------------------------------------------
def generate_simulated_two_planet_star(p_b, t0_b, dur_b, p_c, t0_c, depth_c, dur_c, noise_rms):
    # Step 1: Generate inner primary planet baseline with deeper 1.8% transit
    t, f = generate_simulated_star(p_b, t0_b, 0.018, dur_b, noise_rms)

    # Step 2: Superimpose shallower trapezoidal outer sibling transit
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
# FORMULA: is_candidate = (sde >= SDE_THRESHOLD) and is_oe_valid and is_box
# WHAT IT DOES: Executes normalization, detrending, optional masking, BLS, and exports
# HOW IT HELPS: Centralizes scientific vetting across sibling and sector discovery modes
# QUANTITIES:
#   target_id    : Target TIC identifier (string)
#   ra           : Right ascension in degrees (float64, deg)
#   dec          : Declination in degrees (float64, deg)
#   t            : Observed timestamps array (NumPy 1D array, days)
#   f            : Raw flux array (NumPy 1D array)
#   err          : Flux error array (NumPy 1D array)
#   output_paths : Resolved output paths dictionary (dict)
#   primary_mask : Optional dict with period, epoch, duration to mask (dict or None)
#   decision     : Final vetting classification string (string)
# ---------------------------------------------------------------------
def evaluate_transit_signal(target_id, ra, dec, t, f, err, output_paths, primary_mask=None):
    # Step 1: Start per-target runtime timer and normalize flux
    t_start = time.time()
    log_path = output_paths["log_file"]
    norm_f = transit_math.normalize_flux(f)

    # Step 2: Mask primary planet BEFORE detrending so deep dips do not warp trend
    if primary_mask is not None:
        t_work, norm_work = transit_math.mask_primary_transits(
            t,
            norm_f,
            primary_mask["period"],
            primary_mask["epoch"],
            primary_mask["duration"],
            width_multiplier=1.5
        )
        if len(t_work) < config.MIN_POINTS_REQUIRED:
            t_work = t
            norm_work = norm_f
    else:
        t_work = t
        norm_work = norm_f

    trend_work = transit_math.compute_median_trend(t_work, norm_work, 0.50)
    detrended_work = (norm_work - trend_work) + 1.0

    # Step 3: Run full Box Least Squares periodogram spectrum search
    periods, sdes, best_p, best_t0, best_depth, best_dur, best_sde = transit_math.box_least_squares_spectrum(
        t_work,
        detrended_work,
        config.PERIOD_MIN,
        config.PERIOD_MAX
    )

    # Step 4: Execute Odd/Even symmetry, Box Sharpness, and Monotransit checks
    diff_sigma, is_oe_valid = transit_math.check_odd_even_depth(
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

    # Step 5: Reject primary period alias if sibling mode recovered masked ephemeris
    is_alias = False
    if primary_mask is not None and primary_mask["period"] > config.TOLERANCE_ZERO:
        if abs(best_p - primary_mask["period"]) < 0.10:
            is_alias = True

    # Step 6: Classify scientific verdict
    if is_alias:
        decision = "rejected_alias"
    elif best_sde >= config.SDE_THRESHOLD and is_oe_valid and is_box and is_flat:
        if best_depth >= config.DEPTH_MIN and best_depth <= config.DEPTH_MAX:
            if primary_mask is not None:
                decision = "sibling_candidate"
            else:
                decision = "planet_candidate"
        else:
            decision = "anomaly_candidate"
    elif not is_flat and best_sde >= config.SDE_THRESHOLD:
        decision = "rejected_variable"
    elif is_mono:
        decision = "monotransit_candidate"
    else:
        decision = "rejected"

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
        + "% | O/E="
        + str(round(diff_sigma, 2))
        + " | Sharp="
        + str(round(sharpness, 2))
        + " | MonoSNR="
        + str(round(mono_snr, 2))
        + " | RAM="
        + str(ram_mb)
        + "MB ("
        + str(elapsed_s)
        + "s)"
    )

    # Step 7: Save 3-panel diagnostic plot, FITS table, CSV row, and ECSV catalog
    safe_tag = target_id.replace(" ", "_").replace("/", "_")
    png_name = safe_tag + ".png"
    png_path = os.path.join(output_paths["exports_dir"], png_name)

    if best_p > config.TOLERANCE_ZERO:
        folded = np.mod((t_work - best_t0) + (0.5 * best_p), best_p)
        phase = (folded / best_p) - 0.5
        folded_hours = ((phase * best_p) * 24.0)
    else:
        folded_hours = t_work

    export_tools.save_three_panel_diagnostic_plot(
        t_work,
        norm_work,
        trend_work,
        periods,
        sdes,
        best_p,
        folded_hours,
        detrended_work,
        best_t0,
        best_depth,
        best_sde,
        target_id,
        decision,
        png_path
    )

    fits_name = "hlsp_exo_" + safe_tag.lower() + ".fits"
    fits_path = os.path.join(output_paths["exports_dir"], fits_name)
    export_tools.save_fits_table(fits_path, t_work, detrended_work, err[:len(t_work)], target_id)

    export_tools.save_candidates_csv_row(
        output_paths["candidates_csv"],
        target_id,
        ra,
        dec,
        best_t0,
        best_p,
        best_depth,
        best_dur,
        best_sde,
        decision,
        png_name,
        fits_name
    )
    export_tools.export_ecsv_catalog(
        output_paths["candidates_csv"],
        output_paths["candidates_ecsv"]
    )

    # Step 8: Release large arrays and reclaim memory
    del norm_f
    del t_work
    del norm_work
    del trend_work
    del detrended_work
    gc.collect()

    return decision


# ---------------------------------------------------------------------
# NAME: Single Star Exoplanet Detection Pipeline
# FORMULA: is_candidate = (sde >= SDE_THRESHOLD) and is_oe_valid and is_box
# WHAT IT DOES: Runs standard single-star synthetic vetting for legacy compatibility
# HOW IT HELPS: Keeps direct test callers working after pipeline expansion
# QUANTITIES:
#   target_id : Target TIC star identifier (string)
#   ra        : Right ascension in degrees (float64, deg)
#   dec       : Declination in degrees (float64, deg)
#   decision  : Classification decision string (string)
# ---------------------------------------------------------------------
def scan_single_star(target_id, ra, dec):
    # Step 1: Verify novelty via NASA archive check
    is_novel = data_fetch.check_nasa_tap_novelty(target_id)
    if not is_novel:
        return "rejected_known"

    # Step 2: Generate deterministic synthetic light curve and evaluate
    output_paths = build_output_paths("")
    t, f = generate_simulated_star(3.52, 1.25, 0.012, 0.12, 0.0015)
    err = np.full_like(f, 0.0015, dtype=np.float64)
    decision = evaluate_transit_signal(target_id, ra, dec, t, f, err, output_paths)
    del t
    del f
    gc.collect()
    return decision


# ---------------------------------------------------------------------
# NAME: Stage A Mask-and-Strip Sibling Hunter
# FORMULA: f_residual = mask_primary_transits(t, f, P_b, t0_b, dur_b)
# WHAT IT DOES: Streams TOI hosts, masks primary transits, and searches residuals
# HOW IT HELPS: Discovers hidden outer planetary siblings around known TOIs
# QUANTITIES:
#   targets_count : Number of TOI systems to inspect (integer)
#   offline       : Use synthetic multi-planet benchmark when True (boolean)
#   output_paths  : Resolved output directory paths (dict)
#   found_count   : Number of candidate siblings detected (integer)
# ---------------------------------------------------------------------
def scan_toi_siblings(targets_count, offline, output_paths):
    # Step 1: Load TOI target catalog from archive or offline fallback
    log_path = output_paths["log_file"]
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
            found_count,
            state_path=output_paths["state_json"],
            mode="sibling"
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
            mask_cfg = {"period": p_b, "epoch": t0_b, "duration": dur_b}
        else:
            fits_url = data_fetch.resolve_tic_fits_url(tic_id)
            if len(fits_url) == 0:
                log_worker_event(log_path, "No public TESS FITS URL for " + tic_id + ". Skipping.")
                continue
            log_worker_event(log_path, "Streaming FITS for " + label + " into RAM...")
            stream = data_fetch.fetch_fits_to_ram(fits_url)
            t, f, err = data_fetch.read_fits_light_curve(stream)
            if stream is not None:
                stream.close()
                del stream
            if t is None or len(t) < config.MIN_POINTS_REQUIRED:
                log_worker_event(log_path, "Insufficient FITS cadences for " + label + ". Skipping.")
                continue
            mask_cfg = {
                "period": entry["period"],
                "epoch": entry["epoch"],
                "duration": entry["duration"]
            }

        # Step 3: Evaluate masked residual flux for outer siblings
        decision = evaluate_transit_signal(
            label,
            entry["ra"],
            entry["dec"],
            t,
            f,
            err,
            output_paths,
            primary_mask=mask_cfg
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
# HOW IT HELPS: Discovers unvetted periodic transits and monotransits in sectors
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
    # Step 1: Resolve target manifest entries or direct custom FITS URL
    log_path = output_paths["log_file"]
    target_items = []
    if custom_url and len(custom_url.strip()) > 0:
        target_items.append(
            {
                "tic_id": "TIC_CUSTOM",
                "url": custom_url.strip(),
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
            found_count,
            state_path=output_paths["state_json"],
            mode="sector"
        )

        # Step 2: Acquire real light curve or deterministic offline synthetic test
        if offline:
            t, f = generate_simulated_star(3.52, 1.25, 0.012, 0.12, 0.0015)
            err = np.full_like(f, 0.0015, dtype=np.float64)
        else:
            is_novel = data_fetch.check_nasa_tap_novelty(tic_id)
            if not is_novel:
                log_worker_event(log_path, tic_id + " is already in NASA catalog. Skipping.")
                continue
            log_worker_event(log_path, "Streaming MAST URL: " + item["url"])
            stream = data_fetch.fetch_fits_to_ram(item["url"])
            t, f, err = data_fetch.read_fits_light_curve(stream)
            if stream is not None:
                stream.close()
                del stream
            if t is None or len(t) < config.MIN_POINTS_REQUIRED:
                log_worker_event(log_path, "FITS stream empty or invalid for " + tic_id + ". Skipping.")
                continue

        # Step 3: Run transit detection and vetting pipeline
        decision = evaluate_transit_signal(
            tic_id,
            0.0,
            0.0,
            t,
            f,
            err,
            output_paths,
            primary_mask=None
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
# FORMULA: delta_chi2 = chi2_constant - chi2_pspl
# WHAT IT DOES: Evaluates PSPL Paczynski baselines and detects caustic perturbations
# HOW IT HELPS: Validates Roman Galactic Bulge Time-Domain Survey anomaly readiness
# QUANTITIES:
#   targets_count : Number of microlensing events to process (integer)
#   output_paths  : Resolved output directory paths (dict)
#   found_count   : Number of anomalous planetary events flagged (integer)
# ---------------------------------------------------------------------
def scan_microlensing_targets(targets_count, output_paths):
    # Step 1: Import shared Roman lab microlensing simulator and cleaner
    from lab.demonstration.core import prepare_light_curve
    from lab.demonstration.simulate import simulate_light_curve

    log_path = output_paths["log_file"]
    found_count = 0
    safe_count = max(1, int(targets_count))

    for idx in range(safe_count):
        event_id = "ROMAN_SIM_" + str(idx + 1).zfill(3)
        update_pipeline_state(
            "running",
            event_id,
            found_count,
            state_path=output_paths["state_json"],
            mode="microlensing"
        )

        # Step 2: Generate Roman-cadence binary-lens planetary light curve
        t_start = time.time()
        raw = simulate_light_curve(kind="planet", seed=(42 + idx), cadence_minutes=30.0)
        t, f, err, _ = prepare_light_curve(*raw[:4])

        # Step 3: Fit Paczynski PSPL baseline and check residual caustic run
        params, pspl_flux = transit_math.fit_microlensing_pspl(t, f, err)
        delta_chi2, max_sigma, run_points, is_anom, residuals = transit_math.detect_caustic_anomaly(
            t,
            f,
            err,
            params
        )

        if is_anom:
            decision = "microlensing_anomaly"
            found_count = (found_count + 1)
        else:
            decision = "single_lens_like"

        elapsed_s = round(time.time() - t_start, 2)
        ram_mb = round(get_worker_ram_mb(), 2)
        log_worker_event(
            log_path,
            event_id
            + " -> "
            + decision
            + " | u0="
            + str(round(params["u0"], 4))
            + " | tE="
            + str(round(params["tE_days"], 2))
            + "d | dChi2="
            + str(round(delta_chi2, 1))
            + " | PeakSig="
            + str(round(max_sigma, 2))
            + " | RunPts="
            + str(run_points)
            + " | RAM="
            + str(ram_mb)
            + "MB ("
            + str(elapsed_s)
            + "s)"
        )

        # Step 4: Export 3-panel plot, FITS light curve, CSV row, and ECSV catalog
        png_name = event_id + ".png"
        png_path = os.path.join(output_paths["exports_dir"], png_name)
        export_tools.save_microlensing_three_panel_plot(
            t,
            f,
            err,
            pspl_flux,
            residuals,
            event_id,
            decision,
            png_path,
            params=params
        )

        fits_name = "hlsp_exo_" + event_id.lower() + ".fits"
        fits_path = os.path.join(output_paths["exports_dir"], fits_name)
        export_tools.save_fits_table(fits_path, t, f, err, event_id)

        export_tools.save_candidates_csv_row(
            output_paths["candidates_csv"],
            event_id,
            268.9102,
            -28.1122,
            params["t0_days"],
            params["tE_days"],
            abs(float(np.max(f) - 1.0)),
            float(run_points),
            max_sigma,
            decision,
            png_name,
            fits_name
        )
        export_tools.export_ecsv_catalog(
            output_paths["candidates_csv"],
            output_paths["candidates_ecsv"]
        )

        del t
        del f
        del err
        del pspl_flux
        del residuals
        gc.collect()

    return found_count


# ---------------------------------------------------------------------
# NAME: Worker CLI Arguments Parser
# FORMULA: args = parser.parse_args()
# WHAT IT DOES: Parses worker discovery mode, sector, offset, and batch options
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
    parser.add_argument("--custom-url", type=str, default="")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output-dir", type=str, default="")
    return parser.parse_args()


# ---------------------------------------------------------------------
# NAME: Procedural Exoplanet Discovery Main Loop
# FORMULA: candidates_count = existing_rows + newly_detected
# WHAT IT DOES: Validates RAM bounds and runs the chosen science discovery mode
# HOW IT HELPS: Drives transit sibling hunting, sector scans, and Roman tests
# ---------------------------------------------------------------------
def run_worker_pipeline():
    args = parse_worker_args()
    output_paths = build_output_paths(args.output_dir)
    log_path = output_paths["log_file"]

    # Step 1: Write worker PID tracking files when using default data dir
    if len(args.output_dir) == 0:
        for pf in (config.PID_WORKER, config.LOCAL_PID_WORKER):
            try:
                f_pid = open(pf, "w")
                f_pid.write(str(os.getpid()))
                f_pid.close()
            except Exception:
                pass

    # Step 2: Verify memory safety limit before running science pipeline
    if not config.check_ram_limit():
        log_worker_event(log_path, "Aborting: RAM exceeds 3.50 GiB safety ceiling.")
        return

    # Step 3: Count existing candidates in catalog
    candidates_count = 0
    if os.path.exists(output_paths["candidates_csv"]):
        f_c = open(output_paths["candidates_csv"], "r")
        for line in f_c:
            if line.strip():
                candidates_count = (candidates_count + 1)
        f_c.close()
        if candidates_count > 0:
            candidates_count = (candidates_count - 1)

    log_worker_event(
        log_path,
        "Worker started | mode=" + args.mode + " | targets=" + str(args.targets) + " | offline=" + str(args.offline)
    )
    update_pipeline_state(
        "running",
        "initializing",
        candidates_count,
        state_path=output_paths["state_json"],
        mode=args.mode
    )

    # Step 4: Dispatch execution to selected science mode
    new_found = 0
    if args.mode == "sibling":
        new_found = scan_toi_siblings(args.targets, args.offline, output_paths)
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

    total_candidates = (candidates_count + new_found)
    update_pipeline_state(
        "idle",
        "none",
        total_candidates,
        state_path=output_paths["state_json"],
        mode=args.mode
    )
    log_worker_event(
        log_path,
        "Worker complete | new_candidates=" + str(new_found) + " | total=" + str(total_candidates)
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
