# =====================================================================
# FILE: transit_math.py
# WHAT IT IS: Exoplanet transit algorithms and statistical vetting module
# WHAT IT DOES: Normalizes flux, detrends time series, and runs BLS & vetting checks
# HOW IT HELPS: Accurately identifies planetary signals and rejects eclipsing binaries
# =====================================================================

import math
import numpy as np

try:
    from xworlds import config
except ImportError:
    import config


# ---------------------------------------------------------------------
# NAME: Median Flux Normalization
# FORMULA: norm_f = f / median_f
# WHAT IT DOES: Divides flux values by the median flux value of the star
# HOW IT HELPS: Standardizes baseline stellar brightness to 1.0
# QUANTITIES:
#   f        : Raw observed flux array (NumPy 1D array of float64, e-/s)
#   median_f : Median flux of the observation (float64, e-/s)
#   norm_f   : Rescaled dimensionless flux array (NumPy 1D array of float64)
# ---------------------------------------------------------------------
def normalize_flux(f):
    # Step 1: Safety check on input array size
    n = len(f)
    if n == 0:
        return np.array([], dtype=np.float64)

    # Step 2: Compute the median flux
    median_f = float(np.median(f))

    # Step 3: Check for division by zero before dividing
    if abs(median_f) < config.TOLERANCE_ZERO:
        print("Warning: Median flux is near zero")
        norm_f = np.copy(f)
    else:
        norm_f = (f / median_f)

    return norm_f


# ---------------------------------------------------------------------
# NAME: Running Median Trend Extractor
# FORMULA: trend_f[i] = median(norm_f[t_low <= t <= t_high])
# WHAT IT DOES: Calculates a sliding median trend curve across the time series
# HOW IT HELPS: Exposes baseline stellar variability for detrending and plotting
# QUANTITIES:
#   t           : Time array in days (NumPy 1D array of float64, days)
#   norm_f      : Normalized flux array (NumPy 1D array of float64)
#   window_days : Duration of the sliding median window in days (float64, days)
#   trend_f     : Smoothed trend array (NumPy 1D array of float64)
# ---------------------------------------------------------------------
def compute_median_trend(t, norm_f, window_days):
    # Step 1: Initialize output trend array
    n = len(t)
    if n == 0:
        return np.array([], dtype=np.float64)

    trend_f = np.ones(n, dtype=np.float64)
    half_w = (window_days / 2.0)

    # Step 2: Check whether timestamps are monotonically sorted for fast search
    is_sorted = True
    if n > 1 and np.any(np.diff(t) < 0.0):
        is_sorted = False

    if is_sorted:
        low_indices = np.searchsorted(t, (t - half_w), side="left")
        high_indices = np.searchsorted(t, (t + half_w), side="right")
        for i in range(n):
            idx_a = int(low_indices[i])
            idx_b = int(high_indices[i])
            if idx_b > idx_a:
                trend_f[i] = float(np.median(norm_f[idx_a:idx_b]))
            else:
                trend_f[i] = norm_f[i]
    else:
        for i in range(n):
            t_cur = t[i]
            mask = (t >= (t_cur - half_w)) & (t <= (t_cur + half_w))
            window_points = norm_f[mask]
            if len(window_points) > 0:
                trend_f[i] = float(np.median(window_points))
            else:
                trend_f[i] = norm_f[i]

    return trend_f


# ---------------------------------------------------------------------
# NAME: Running Median Detrending
# FORMULA: detrended_f = (norm_f - trend_f) + 1.0
# WHAT IT DOES: Calculates a sliding median trend and subtracts it from flux
# HOW IT HELPS: Flattens stellar variability and instrumental drifts
# QUANTITIES:
#   t           : Time array in days (NumPy 1D array of float64, days)
#   norm_f      : Normalized flux array (NumPy 1D array of float64)
#   window_days : Duration of the sliding median window in days (float64, days)
#   trend_f     : Smoothed trend array (NumPy 1D array of float64)
#   detrended_f : Residual detrended flux array (NumPy 1D array of float64)
# ---------------------------------------------------------------------
def median_filter_detrend(t, norm_f, window_days):
    # Step 1: Extract smoothed baseline trend curve
    n = len(t)
    if n == 0:
        return np.array([], dtype=np.float64)

    trend_f = compute_median_trend(t, norm_f, window_days)

    # Step 2: Subtract trend and restore baseline to 1.0
    detrended_f = (norm_f - trend_f) + 1.0
    return detrended_f


# ---------------------------------------------------------------------
# NAME: Box Least Squares (BLS) Full Spectrum Search
# FORMULA: sde_curve = (powers - mean_power) / std_power
# WHAT IT DOES: Evaluates BLS periodogram spectrum and identifies best transit parameters
# HOW IT HELPS: Supplies full SDE curve for 3-panel plots and best period metrics
# QUANTITIES:
#   t          : Time array (NumPy 1D array of float64, days)
#   f          : Detrended flux array (NumPy 1D array of float64)
#   p_min      : Minimum trial period (float64, days)
#   p_max      : Maximum trial period (float64, days)
#   periods    : Trial period grid array (NumPy 1D array of float64, days)
#   sde_curve  : Normalized SDE periodogram curve (NumPy 1D array of float64)
#   best_p     : Best detected orbital period (float64, days)
#   best_t0    : Best detected epoch time (float64, days)
#   best_depth : Best detected transit depth (float64)
#   best_dur   : Best detected transit duration (float64, days)
#   best_sde   : Peak Signal Detection Efficiency score (float64)
# ---------------------------------------------------------------------
def box_least_squares_spectrum(t, f, p_min, p_max):
    # Step 1: Check minimum points required
    n = len(t)
    empty_grid = np.array([], dtype=np.float64)
    if n < config.MIN_POINTS_REQUIRED:
        return empty_grid, empty_grid, 0.0, 0.0, 0.0, 0.0, 0.0

    # Step 2: Establish effective period and duration search limits
    baseline = float(t[-1] - t[0])
    if baseline <= 0.0:
        return empty_grid, empty_grid, 0.0, 0.0, 0.0, 0.0, 0.0

    p_max_cap = (baseline * 0.49)
    if p_max > p_max_cap:
        p_max_eff = p_max_cap
    else:
        p_max_eff = p_max

    if p_max_eff <= p_min:
        p_max_eff = (p_min + 0.5)

    # Guarantee every trial duration stays strictly below p_min
    dur_upper = min(config.DURATION_MAX, (p_min * 0.45))
    dur_lower = min(config.DURATION_MIN, (dur_upper * 0.5))
    dur_grid = np.linspace(dur_lower, dur_upper, 6)

    # Step 3: Execute high-resolution Astropy BoxLeastSquares periodogram
    from astropy.timeseries import BoxLeastSquares

    bls_model = BoxLeastSquares(t, f)
    bls_result = bls_model.autopower(
        dur_grid,
        minimum_period=p_min,
        maximum_period=p_max_eff,
        frequency_factor=1.5
    )

    periods = np.asarray(bls_result.period, dtype=np.float64)
    powers = np.asarray(bls_result.power, dtype=np.float64)
    if len(powers) == 0:
        return empty_grid, empty_grid, 0.0, 0.0, 0.0, 0.0, 0.0

    best_idx = int(np.argmax(powers))
    max_power = float(powers[best_idx])
    best_p = float(periods[best_idx])
    best_t0 = float(bls_result.transit_time[best_idx])
    best_depth = float(bls_result.depth[best_idx])
    best_dur = float(bls_result.duration[best_idx])

    # Step 4: Normalize power spectrum to Signal Detection Efficiency (SDE)
    mean_p = float(np.mean(powers))
    std_p = float(np.std(powers))
    if std_p > config.TOLERANCE_ZERO:
        sde_curve = ((powers - mean_p) / std_p)
        best_sde = ((max_power - mean_p) / std_p)
    else:
        sde_curve = np.zeros_like(powers)
        best_sde = 0.0

    # Sort period grid ascending for plotting
    sort_idx = np.argsort(periods)
    periods_sorted = periods[sort_idx]
    sde_sorted = sde_curve[sort_idx]

    return periods_sorted, sde_sorted, best_p, best_t0, best_depth, best_dur, best_sde


# ---------------------------------------------------------------------
# NAME: Box Least Squares (BLS) Search
# FORMULA: sde = (best_power - mean_power) / std_power
# WHAT IT DOES: Searches grid of orbital periods to find periodic transit dips
# HOW IT HELPS: Detects planetary transit periods, epochs, and signal strength
# QUANTITIES:
#   t          : Time array (NumPy 1D array of float64, days)
#   f          : Detrended flux array (NumPy 1D array of float64)
#   p_min      : Minimum trial period (float64, days)
#   p_max      : Maximum trial period (float64, days)
#   best_p     : Best detected orbital period (float64, days)
#   best_t0    : Best detected epoch time (float64, days)
#   best_depth : Best detected transit depth (float64)
#   best_dur   : Best detected transit duration (float64, days)
#   best_sde   : Signal Detection Efficiency score (float64)
# ---------------------------------------------------------------------
def box_least_squares_search(t, f, p_min, p_max):
    # Step 1: Delegate search to shared spectrum builder
    res = box_least_squares_spectrum(t, f, p_min, p_max)
    best_p = res[2]
    best_t0 = res[3]
    best_depth = res[4]
    best_dur = res[5]
    best_sde = res[6]
    return best_p, best_t0, best_depth, best_dur, best_sde


# ---------------------------------------------------------------------
# NAME: Odd-Even Transit Depth Vetting
# FORMULA: diff_sigma = abs(odd_depth - even_depth) / sqrt((odd_err ** 2) + (even_err ** 2))
# WHAT IT DOES: Checks if odd and even transits have equal depths within uncertainty
# HOW IT HELPS: Distinguishes true planets from eclipsing binary star systems
# QUANTITIES:
#   t          : Time array (NumPy 1D array of float64, days)
#   f          : Flux array (NumPy 1D array of float64)
#   period     : Orbital period (float64, days)
#   t0         : Transit center epoch (float64, days)
#   dur        : Transit duration (float64, days)
#   diff_sigma : Significance of depth difference in sigmas (float64)
#   is_valid   : True if difference is within acceptable threshold (boolean)
# ---------------------------------------------------------------------
def check_odd_even_depth(t, f, period, t0, dur):
    # Step 1: Check valid period
    if period <= config.TOLERANCE_ZERO:
        return 0.0, False

    # Step 2: Calculate transit event number for each point
    transit_num = np.round((t - t0) / period)
    phase_offset = (t - (t0 + (transit_num * period)))
    in_box = np.abs(phase_offset) <= (dur / 2.0)

    # Step 3: Separate odd and even transits
    is_even = (np.mod(transit_num, 2) == 0)
    is_odd = ~is_even

    even_in = in_box & is_even
    odd_in = in_box & is_odd
    out_all = ~in_box

    n_even = np.sum(even_in)
    n_odd = np.sum(odd_in)
    n_out = np.sum(out_all)

    # Step 4: Check that both odd and even events were observed
    if n_even < 2 or n_odd < 2 or n_out < 4:
        return 0.0, True

    f_out = float(np.median(f[out_all]))
    even_depth = (f_out - float(np.mean(f[even_in])))
    odd_depth = (f_out - float(np.mean(f[odd_in])))

    even_err = (float(np.std(f[even_in])) / math.sqrt(float(n_even)))
    odd_err = (float(np.std(f[odd_in])) / math.sqrt(float(n_odd)))

    # Step 5: Compute difference significance in sigmas
    combined_variance = (even_err * even_err) + (odd_err * odd_err)
    combined_err = math.sqrt(combined_variance)

    if combined_err > config.TOLERANCE_ZERO:
        diff_sigma = (abs(odd_depth - even_depth) / combined_err)
    else:
        diff_sigma = 0.0

    if diff_sigma <= config.ODD_EVEN_SIGMA_MAX:
        is_valid = True
    else:
        is_valid = False

    return diff_sigma, is_valid


# ---------------------------------------------------------------------
# NAME: Transit Ingress/Egress Box Sharpness Ratio
# FORMULA: sharpness = core_depth / boundary_depth
# WHAT IT DOES: Computes ratio of transit core depth to boundary transition depth
# HOW IT HELPS: Rejects V-shaped eclipsing binaries and smooth stellar variations
# QUANTITIES:
#   t          : Time array (NumPy 1D array of float64, days)
#   f          : Flux array (NumPy 1D array of float64)
#   period     : Orbital period (float64, days)
#   t0         : Transit center epoch (float64, days)
#   dur        : Transit duration (float64, days)
#   sharpness  : Ratio between core and boundary depths (float64)
#   is_box     : True if sharpness >= SHARPNESS_MIN (boolean)
# ---------------------------------------------------------------------
def check_box_sharpness(t, f, period, t0, dur):
    # Step 1: Check valid period
    if period <= config.TOLERANCE_ZERO:
        return 1.0, False

    # Step 2: Fold time around transit epoch
    transit_num = np.round((t - t0) / period)
    phase_offset = np.abs(t - (t0 + (transit_num * period)))

    # Step 3: Define core (inner 40%) and boundary (outer 40% of duration)
    core_mask = (phase_offset <= (dur * 0.20))
    boundary_mask = (phase_offset > (dur * 0.20)) & (phase_offset <= (dur * 0.50))
    out_mask = (phase_offset > (dur * 0.50))

    n_core = np.sum(core_mask)
    n_bound = np.sum(boundary_mask)
    n_out = np.sum(out_mask)

    if n_core < 2 or n_bound < 2 or n_out < 4:
        return 1.0, True

    f_out = float(np.median(f[out_mask]))
    core_depth = (f_out - float(np.mean(f[core_mask])))
    bound_depth = (f_out - float(np.mean(f[boundary_mask])))

    # Step 4: Calculate sharpness ratio
    if abs(bound_depth) > config.TOLERANCE_ZERO:
        sharpness = (core_depth / bound_depth)
    else:
        sharpness = 1.0

    if sharpness >= config.SHARPNESS_MIN:
        is_box = True
    else:
        is_box = False

    return sharpness, is_box


# ---------------------------------------------------------------------
# NAME: Single-Transit (Monotransit) Detection
# FORMULA: snr = dip_depth / (mad_rms / sqrt(local_dip_points))
# WHAT IT DOES: Searches for localized, bracketed single transit dips
# HOW IT HELPS: Finds long-period planets while rejecting sector-gap artifacts
# QUANTITIES:
#   t         : Time array (NumPy 1D array of float64, days)
#   f         : Flux array (NumPy 1D array of float64)
#   dip_depth : Maximum depth of isolated dip (float64)
#   snr       : Local Signal-to-noise ratio of the isolated dip (float64)
#   is_mono   : True if single dip is localized and bracketed (boolean)
# ---------------------------------------------------------------------
def check_monotransit(t, f):
    # Step 1: Compute baseline median and robust MAD noise scale
    n = len(f)
    if n < config.MIN_POINTS_REQUIRED:
        return 0.0, 0.0, False

    f_base = float(np.median(f))
    abs_dev = np.abs(f - f_base)
    f_mad = (1.4826 * float(np.median(abs_dev)))
    if f_mad <= config.TOLERANCE_ZERO:
        f_mad = float(np.std(f))

    # Step 2: Locate deepest flux excursion and gather contiguous local window
    min_idx = int(np.argmin(f))
    t_center = float(t[min_idx])
    dip_depth = (f_base - float(f[min_idx]))

    local_window = (np.abs(t - t_center) <= 0.35)
    local_low = local_window & (f < (f_base - (2.5 * f_mad)))
    dip_points = int(np.sum(local_low))

    # Step 3: Require baseline observations on both sides to reject gap ramps
    pre_mask = (t >= (t_center - 1.0)) & (t <= (t_center - 0.25))
    post_mask = (t >= (t_center + 0.25)) & (t <= (t_center + 1.0))
    has_brackets = (int(np.sum(pre_mask)) >= 8) and (int(np.sum(post_mask)) >= 8)

    if dip_points >= 5 and has_brackets and f_mad > config.TOLERANCE_ZERO:
        scale = (f_mad / math.sqrt(float(dip_points)))
        if scale > config.TOLERANCE_ZERO:
            snr = (dip_depth / scale)
        else:
            snr = 0.0
        if snr >= config.SDE_THRESHOLD:
            is_mono = True
        else:
            is_mono = False
    else:
        dip_depth = 0.0
        snr = 0.0
        is_mono = False

    return dip_depth, snr, is_mono


# ---------------------------------------------------------------------
# NAME: Out-of-Transit Baseline Flatness Check
# FORMULA: asymmetry = dip_depth / (oot_95_bump + tol)
# WHAT IT DOES: Compares transit depth against upward out-of-transit variability
# HOW IT HELPS: Rejects continuous sinusoidal variable stars that mimic BLS peaks
# QUANTITIES:
#   t        : Time array (NumPy 1D array of float64, days)
#   f        : Detrended flux array (NumPy 1D array of float64)
#   period   : Candidate orbital period (float64, days)
#   t0       : Candidate epoch (float64, days)
#   dur      : Candidate duration (float64, days)
#   depth    : Candidate transit depth (float64)
#   flat_snr : Depth-to-out-of-transit scatter ratio (float64)
#   is_flat  : True when baseline is flat compared to transit dip (boolean)
# ---------------------------------------------------------------------
def check_baseline_flatness(t, f, period, t0, dur, depth):
    # Step 1: Isolate strictly out-of-transit flux points
    if period <= config.TOLERANCE_ZERO or len(t) < config.MIN_POINTS_REQUIRED:
        return 0.0, False

    transit_num = np.round((t - t0) / period)
    phase_offset = np.abs(t - (t0 + (transit_num * period)))
    oot_mask = (phase_offset > (dur * 0.75))

    if int(np.sum(oot_mask)) < 20:
        return 0.0, True

    f_oot = f[oot_mask]
    oot_med = float(np.median(f_oot))
    oot_rms = float(np.std(f_oot))
    upward_bump = (float(np.percentile(f_oot, 95)) - oot_med)

    # Step 2: Check depth dominance over baseline rms and upward sinusoidal swings
    if oot_rms > config.TOLERANCE_ZERO:
        flat_snr = (depth / oot_rms)
    else:
        flat_snr = 10.0

    if upward_bump > config.TOLERANCE_ZERO:
        asymmetry = (depth / upward_bump)
    else:
        asymmetry = 10.0

    if flat_snr >= 1.5 and asymmetry >= 1.8:
        is_flat = True
    else:
        is_flat = False

    return flat_snr, is_flat


# ---------------------------------------------------------------------
# NAME: Primary Exoplanet Transit Masking
# FORMULA: mask = abs(t - (t0 + (n * P))) > (width_multiplier * dur / 2.0)
# WHAT IT DOES: Masks in-transit cadences of known primary planet
# HOW IT HELPS: Cleans light curve to expose hidden outer planetary siblings
# QUANTITIES:
#   t                : Time array in days (NumPy 1D array of float64, days)
#   f                : Flux array (NumPy 1D array of float64)
#   period           : Orbital period of primary planet in days (float64, days)
#   t0               : Transit center epoch of primary in days (float64, days)
#   dur              : Transit duration in days (float64, days)
#   width_multiplier : Mask window scale factor relative to duration (float64, default=1.5)
#   t_masked         : Residual time array without primary transits (NumPy 1D array)
#   f_masked         : Residual flux array without primary transits (NumPy 1D array)
# ---------------------------------------------------------------------
def mask_primary_transits(t, f, period, t0, dur, width_multiplier=1.5):
    # Step 1: Safety check on input array size and period validity
    n = len(t)
    if n == 0 or period <= config.TOLERANCE_ZERO or dur <= config.TOLERANCE_ZERO:
        return np.copy(t), np.copy(f)

    # Step 2: Compute transit index for each observation time
    time_diff = (t - t0)
    transit_number = np.round(time_diff / period)
    transit_center = (t0 + (transit_number * period))

    # Step 3: Compute phase offset from nearest transit center
    phase_offset = np.abs(t - transit_center)

    # Step 4: Define masking window width
    half_window = ((width_multiplier * dur) / 2.0)

    # Step 5: Construct boolean mask selecting out-of-transit points
    out_of_transit_mask = (phase_offset > half_window)

    # Step 6: Filter time and flux arrays
    t_masked = t[out_of_transit_mask]
    f_masked = f[out_of_transit_mask]

    return t_masked, f_masked


# ---------------------------------------------------------------------
# NAME: Paczynski Single-Lens Magnification Curve
# FORMULA: A(u) = (u**2 + 2) / (u * sqrt(u**2 + 4))
# WHAT IT DOES: Computes gravitational microlensing magnification over time
# HOW IT HELPS: Models baseline single-lens events for Roman anomaly screening
# QUANTITIES:
#   t   : Time array in days (NumPy 1D array of float64, days)
#   t0  : Time of closest approach (float64, days)
#   u0  : Minimum impact parameter in Einstein radii (float64)
#   tE  : Einstein crossing timescale in days (float64, days)
#   mag : Smooth dimensionless magnification factor array (NumPy 1D array)
# ---------------------------------------------------------------------
def paczynski_magnification(t, t0, u0, tE):
    # Step 1: Validate array length and Einstein timescale denominator
    t_arr = np.asarray(t, dtype=np.float64)
    if len(t_arr) == 0:
        return np.array([], dtype=np.float64)

    if abs(tE) <= config.TOLERANCE_ZERO:
        return np.ones_like(t_arr, dtype=np.float64)

    # Step 2: Compute dimensionless source-lens projected separation u(t)
    tau = ((t_arr - t0) / tE)
    u_raw = np.sqrt((u0 * u0) + (tau * tau))

    # Step 3: Guard against zero separation singularity before division
    u = np.maximum(u_raw, config.TOLERANCE_ZERO)

    # Step 4: Evaluate Paczynski magnification equation
    u_sq = (u * u)
    numerator = (u_sq + 2.0)
    denominator = (u * np.sqrt(u_sq + 4.0))
    mag = (numerator / denominator)

    return mag


# ---------------------------------------------------------------------
# NAME: Point-Source Point-Lens Baseline Fitter
# FORMULA: F_model = (F_source * A(t)) + F_blend
# WHAT IT DOES: Fits a five-parameter PSPL microlensing baseline to light curve
# HOW IT HELPS: Isolates single-lens brightening so planetary anomalies stand out
# QUANTITIES:
#   t         : Time array in days (NumPy 1D array of float64, days)
#   f         : Normalized flux array (NumPy 1D array of float64)
#   err       : Flux uncertainty array (NumPy 1D array of float64)
#   params    : Fitted dictionary with t0_days, u0, tE_days, source_flux, blend_flux
#   pspl_flux : Predicted baseline model flux array (NumPy 1D array)
# ---------------------------------------------------------------------
def fit_microlensing_pspl(t, f, err):
    # Step 1: Import shared Roman lab single-lens fitter
    from lab.demonstration.core import fit_single_lens

    t_arr = np.asarray(t, dtype=np.float64)
    f_arr = np.asarray(f, dtype=np.float64)
    err_arr = np.asarray(err, dtype=np.float64)
    safe_err = np.where(err_arr > config.TOLERANCE_ZERO, err_arr, 0.005)

    # Step 2: Run bounded nonlinear least-squares PSPL fit
    pspl_flux, fit_info = fit_single_lens(t_arr, f_arr, safe_err)
    params = fit_info["parameters"]

    return params, pspl_flux


# ---------------------------------------------------------------------
# NAME: Planetary Caustic Anomaly Detector
# FORMULA: residuals = (flux - pspl_flux) / flux_err
# WHAT IT DOES: Tests residuals against PSPL baseline for planetary perturbations
# HOW IT HELPS: Flags Roman and ground microlensing candidates with caustic spikes
# QUANTITIES:
#   t           : Time array in days (NumPy 1D array of float64, days)
#   f           : Observed flux array (NumPy 1D array of float64)
#   err         : Flux uncertainty array (NumPy 1D array of float64)
#   pspl_params : Dictionary of fitted single-lens baseline parameters (dict)
#   delta_chi2  : Chi-squared improvement from constant baseline to PSPL (float64)
#   max_sigma   : Maximum residual deviation significance in sigma (float64)
#   run_points  : Longest contiguous excursion run exceeding 3 sigma (integer)
#   is_anomaly  : True when lensing event shows localized caustic spike (boolean)
#   residuals   : Normalized residual array in sigma units (NumPy 1D array)
# ---------------------------------------------------------------------
def detect_caustic_anomaly(t, f, err, pspl_params):
    # Step 1: Evaluate PSPL baseline model prediction
    from lab.demonstration.core import longest_residual_run

    t_arr = np.asarray(t, dtype=np.float64)
    f_arr = np.asarray(f, dtype=np.float64)
    err_arr = np.asarray(err, dtype=np.float64)
    safe_err = np.where(err_arr > config.TOLERANCE_ZERO, err_arr, 0.005)

    mag = paczynski_magnification(
        t_arr,
        pspl_params["t0_days"],
        pspl_params["u0"],
        pspl_params["tE_days"]
    )
    pspl_flux = (pspl_params["source_flux"] * mag) + pspl_params["blend_flux"]

    # Step 2: Compute chi-squared scores for constant star vs PSPL event
    weights = (1.0 / (safe_err * safe_err))
    const_flux = float(np.average(f_arr, weights=weights))
    chi2_const = float(np.sum(((f_arr - const_flux) / safe_err) ** 2))
    residuals = ((f_arr - pspl_flux) / safe_err)
    chi2_pspl = float(np.sum(residuals * residuals))
    delta_chi2 = (chi2_const - chi2_pspl)

    # Step 3: Measure maximum deviation and consecutive caustic run length
    max_sigma = float(np.max(np.abs(residuals)))
    run_info = longest_residual_run(t_arr, residuals)
    run_points = int(run_info["points"])

    # Step 4: Flag planetary anomaly candidate using calibrated lab limits
    if delta_chi2 >= 500.0 and run_points >= 5:
        is_anomaly = True
    else:
        is_anomaly = False

    return delta_chi2, max_sigma, run_points, is_anomaly, residuals


