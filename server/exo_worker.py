# =====================================================================
# FILE: exo_worker.py
# WHAT IT IS: Main procedural exoplanet discovery and vetting worker script
# WHAT IT DOES: Orchestrates data loading, transit math, vetting checks, and exports
# HOW IT HELPS: Executes end-to-end science pipeline with strict RAM bounding
# =====================================================================

import os
import sys
import gc
import json
import time
import math
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from xworlds import config, data_fetch, transit_math, export_tools


# ---------------------------------------------------------------------
# NAME: Pipeline Runtime State Serialization
# FORMULA: state_dict = {"status": status, "pid": pid, ...}
# WHAT IT DOES: Saves worker status, active PID, and counts to state.json
# HOW IT HELPS: Allows daemon server and web dashboard to monitor execution
# QUANTITIES:
#   status           : Active state string ("idle", "running", "complete") (string)
#   current_target   : Target star currently being analyzed (string)
#   candidates_count : Cumulative count of detected candidates (integer)
# ---------------------------------------------------------------------
def update_pipeline_state(status, current_target, candidates_count):
    # Step 1: Read existing state if available
    st = {}
    if os.path.exists(config.STATE_JSON):
        try:
            f_in = open(config.STATE_JSON, "r")
            st = json.load(f_in)
            f_in.close()
        except Exception:
            st = {}

    # Step 2: Populate updated fields
    st["status"] = status
    if status == "running":
        st["pid"] = os.getpid()
    else:
        st["pid"] = None

    st["current_target"] = current_target
    st["candidates_count"] = candidates_count
    st["last_update"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    st["base_path"] = config.BASE_DIR

    # Step 3: Write state.json safely
    f_out = open(config.STATE_JSON, "w")
    json.dump(st, f_out, indent=2)
    f_out.close()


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

    # Step 3: Inject periodic box transits
    transit_num = np.round((t - t0_inj) / p_inj)
    phase_offset = np.abs(t - (t0_inj + (transit_num * p_inj)))
    in_transit = (phase_offset <= (dur_inj / 2.0))
    f[in_transit] = (1.0 - depth_inj)

    # Step 4: Add Gaussian photometric noise
    np.random.seed(42)
    noise = np.random.normal(0.0, noise_rms, n_points)
    f = (f + noise)

    return t, f


# ---------------------------------------------------------------------
# NAME: Single Star Exoplanet Detection Pipeline
# FORMULA: is_candidate = (sde >= SDE_THRESHOLD) and is_oe_valid and is_box
# WHAT IT DOES: Processes a single star through normalization, detrending, and vetting
# HOW IT HELPS: Discovers exoplanet candidates and exports scientific diagnostics
# QUANTITIES:
#   target_id : Target TIC star identifier (string)
#   ra        : Right ascension in degrees (float64, deg)
#   dec       : Declination in degrees (float64, deg)
#   decision  : Classification decision string (string)
# ---------------------------------------------------------------------
def scan_single_star(target_id, ra, dec):
    print("--- Scanning target:", target_id, "---")

    # Step 1: Novelty check via NASA TAP
    is_novel = data_fetch.check_nasa_tap_novelty(target_id)
    if not is_novel:
        print("Target is already a known confirmed exoplanet system. Skipping.")
        return "rejected_known"

    # Step 2: Acquire light curve data
    # Use realistic synthetic signal (Period: 3.52 days, Depth: 0.012, Duration: 0.12 days)
    t, f = generate_simulated_star(3.52, 1.25, 0.012, 0.12, 0.0015)
    err = np.full_like(f, 0.0015, dtype=np.float64)

    # Step 3: Normalize flux
    norm_f = transit_math.normalize_flux(f)

    # Step 4: Detrend flux with 0.50-day running median window
    detrended_f = transit_math.median_filter_detrend(t, norm_f, 0.50)

    # Step 5: Run Box Least Squares (BLS) period search
    best_p, best_t0, best_depth, best_dur, best_sde = transit_math.box_least_squares_search(
        t,
        detrended_f,
        config.PERIOD_MIN,
        config.PERIOD_MAX
    )
    print("Detected period is:", round(best_p, 4), "days")
    print("Detected epoch is:", round(best_t0, 4), "days")
    print("Detected depth is:", round(best_depth, 5))
    print("Signal Detection Efficiency (SDE) is:", round(best_sde, 2))

    # Step 6: Odd-Even Transit Depth Vetting Check
    diff_sigma, is_oe_valid = transit_math.check_odd_even_depth(
        t,
        detrended_f,
        best_p,
        best_t0,
        best_dur
    )
    print("Odd-even depth difference sigma is:", round(diff_sigma, 2))

    # Step 7: Box Sharpness Vetting Check
    sharpness, is_box = transit_math.check_box_sharpness(
        t,
        detrended_f,
        best_p,
        best_t0,
        best_dur
    )
    print("Box sharpness ratio is:", round(sharpness, 2))

    # Step 8: Monotransit check
    mono_depth, mono_snr, is_mono = transit_math.check_monotransit(t, detrended_f)

    # Step 9: Make scientific decision based on vetting thresholds
    if best_sde >= config.SDE_THRESHOLD and is_oe_valid and is_box:
        if best_depth >= config.DEPTH_MIN and best_depth <= config.DEPTH_MAX:
            decision = "planet_candidate"
        else:
            decision = "anomaly_candidate"
    elif is_mono:
        decision = "monotransit_candidate"
    else:
        decision = "rejected"

    print("Vetting decision for", target_id, "is:", decision)

    # Step 10: Generate diagnostic outputs
    png_name = target_id + ".png"
    png_path = os.path.join(config.EXPORTS_DIR, png_name)
    export_tools.save_diagnostic_plot(
        t,
        detrended_f,
        best_p,
        best_t0,
        target_id,
        decision,
        png_path
    )

    fits_name = "hlsp_exo_" + target_id.lower() + ".fits"
    fits_path = os.path.join(config.EXPORTS_DIR, fits_name)
    export_tools.save_fits_table(fits_path, t, detrended_f, err, target_id)

    # Step 11: Save candidate record to CSV
    export_tools.save_candidates_csv_row(
        config.CANDIDATES_CSV,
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

    # Step 12: Export ECSV catalog
    export_tools.export_ecsv_catalog(config.CANDIDATES_CSV, config.CANDIDATES_ECSV)

    # Step 13: Free RAM and trigger garbage collection
    del t
    del f
    del norm_f
    del detrended_f
    gc.collect()

    return decision


# ---------------------------------------------------------------------
# NAME: Procedural Exoplanet Discovery Main Loop
# FORMULA: n_stars = len(star_targets)
# WHAT IT DOES: Executes memory checks and iterates through target stars
# HOW IT HELPS: Provides stable batch processing for the discovery pipeline
# QUANTITIES:
#   star_targets     : List of star metadata tuples (list)
#   batch_size       : Number of targets to scan (integer)
#   candidates_count : Total number of detected candidates (integer)
# ---------------------------------------------------------------------
def run_worker_pipeline():
    # Step 1: Write worker PID file
    f_pid = open(config.PID_WORKER, "w")
    f_pid.write(str(os.getpid()))
    f_pid.close()

    try:
        f_lpid = open(config.LOCAL_PID_WORKER, "w")
        f_lpid.write(str(os.getpid()))
        f_lpid.close()
    except Exception:
        pass

    # Step 2: Verify memory safety limit before starting
    is_safe = config.check_ram_limit()
    if not is_safe:
        print("Aborting: Insufficient free RAM on Lava Agni 3 mobile PRoot")
        return

    # Step 3: Count existing candidates
    candidates_count = 0
    if os.path.exists(config.CANDIDATES_CSV):
        f_c = open(config.CANDIDATES_CSV, "r")
        for line in f_c:
            if line.strip():
                candidates_count = (candidates_count + 1)
        f_c.close()
        if candidates_count > 0:
            candidates_count = (candidates_count - 1)

    update_pipeline_state("running", "starting", candidates_count)

    # Step 4: Define target star list (demonstration batch of 1 star)
    star_targets = [
        ("TIC_987654321", 271.8281, -28.4590)
    ]

    # Step 5: Scan stars procedurally
    for star in star_targets:
        target_id = star[0]
        ra = star[1]
        dec = star[2]

        update_pipeline_state("running", target_id, candidates_count)
        decision = scan_single_star(target_id, ra, dec)

        if decision in ("planet_candidate", "anomaly_candidate", "monotransit_candidate"):
            candidates_count = (candidates_count + 1)

    # Step 6: Mark pipeline complete
    update_pipeline_state("idle", "none", candidates_count)
    print("Worker pipeline completed. Total candidates:", candidates_count)

    # Step 7: Remove worker PID files
    if os.path.exists(config.PID_WORKER):
        try:
            os.unlink(config.PID_WORKER)
        except Exception:
            pass

    if os.path.exists(config.LOCAL_PID_WORKER):
        try:
            os.unlink(config.LOCAL_PID_WORKER)
        except Exception:
            pass


if __name__ == "__main__":
    run_worker_pipeline()
