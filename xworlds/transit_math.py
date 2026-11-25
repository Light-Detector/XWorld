# =====================================================================
# FILE: transit_math.py
# WHAT IT IS: Exoplanet transit and microlensing vetting algorithms module
# WHAT IT DOES: Normalizes flux and error, detrends, aligns epochs, and runs BLS
# HOW IT HELPS: Detects real planets and eliminates stellar and binary artifacts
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
    # Step 1: Check input array length
    n = len(f)
    if n == 0:
        return np.array([], dtype=np.float64)

    # Step 2: Compute median flux level
    median_f = float(np.median(f))

    # Step 3: Guard against division by zero before rescaling
    if abs(median_f) < config.TOLERANCE_ZERO:
        print("Warning: Median flux is near zero")
        norm_f = np.copy(f)
    else:
        norm_f = (f / median_f)

    return norm_f


# ---------------------------------------------------------------------
# NAME: Coupled Flux and Uncertainty Normalization
# FORMULA: norm_f = f / median_f; norm_err = err / median_f
# WHAT IT DOES: Rescales both observed flux and uncertainty by the median flux
# HOW IT HELPS: Prevents raw electron-per-second errors from corrupting chi-square
# QUANTITIES:
#   f        : Raw flux array (NumPy 1D array of float64, e-/s)
#   err      : Raw flux error array (NumPy 1D array of float64, e-/s)
#   norm_f   : Dimensionless normalized flux array (NumPy 1D array)
#   norm_err : Dimensionless normalized flux error array (NumPy 1D array)
# ---------------------------------------------------------------------
def normalize_flux_and_error(f, err):
    # Step 1: Check empty array inputs
    n = len(f)
    if n == 0:
        empty_arr = np.array([], dtype=np.float64)
        return empty_arr, np.copy(empty_arr)

    # Step 2: Compute single baseline median flux scale factor
    median_f = float(np.median(f))

    # Step 3: Guard against division by zero on scale factor
    if abs(median_f) < config.TOLERANCE_ZERO:
        norm_f = np.copy(f)
        norm_err = np.copy(err)
    else:
        norm_f = (f / median_f)
        norm_err = (err / median_f)

    return norm_f, norm_err


# ---------------------------------------------------------------------
# NAME: TESS Downlink Ramp and Upward Outlier Cleaner
# FORMULA: keep = not_near_edge_or_gap and (f <= med_f + 5.0 * mad_f)
# WHAT IT DOES: Clips 5-sigma upward flares and masks points near gaps and edges
# HOW IT HELPS: Eliminates scattered-light ramps and cosmic spikes before BLS
# QUANTITIES:
#   t        : Sorted time array in days (NumPy 1D array of float64, d)
#   f        : Flux array (NumPy 1D array of float64)
#   err      : Flux error array (NumPy 1D array of float64)
#   t_clean  : Filtered time array (NumPy 1D array of float64, d)
#   f_clean  : Filtered flux array (NumPy 1D array of float64)
#   e_clean  : Filtered flux error array (NumPy 1D array of float64)
# ---------------------------------------------------------------------
def clean_tess_outliers_and_gaps(t, f, err):
    # Step 1: Ensure non-empty input arrays and sort ascending by time
    n = len(t)
    if n < 10:
        return np.copy(t), np.copy(f), np.copy(err)

    order = np.argsort(t)
    t_s = t[order]
    f_s = f[order]
    e_s = err[order]

    # Step 2: Build mask rejecting points within 0.15 d of sector edges or gaps
    edge_margin_d = 0.15
    gap_threshold_d = 0.20
    keep_mask = np.ones(n, dtype=bool)

    t_start_edge = float(t_s[0]) + edge_margin_d
    t_end_edge = float(t_s[-1]) - edge_margin_d
    edge_keep = (t_s >= t_start_edge) & (t_s <= t_end_edge)
    keep_mask = keep_mask & edge_keep

    dt = np.diff(t_s)
    gap_indices = np.where(dt > gap_threshold_d)[0]
    for idx in gap_indices:
        g_left = float(t_s[idx])
        g_right = float(t_s[idx + 1])
        near_left = (t_s >= (g_left - edge_margin_d)) & (t_s <= g_left)
        near_right = (t_s >= g_right) & (t_s <= (g_right + edge_margin_d))
        keep_mask = keep_mask & (~near_left) & (~near_right)

    t_gap = t_s[keep_mask]
    f_gap = f_s[keep_mask]
    e_gap = e_s[keep_mask]

    if len(t_gap) < 10:
        return t_s, f_s, e_s

    # Step 3: Clip 5-sigma upward outliers caused by flares or thruster dumps
    med_f = float(np.median(f_gap))
    mad_raw = float(np.median(np.abs(f_gap - med_f)))
    mad_f = (1.4826 * mad_raw)
    if mad_f <= config.TOLERANCE_ZERO:
        mad_f = float(np.std(f_gap))

    if mad_f > config.TOLERANCE_ZERO:
        upper_cap = (med_f + (5.0 * mad_f))
        upward_keep = (f_gap <= upper_cap)
    else:
        upward_keep = np.ones(len(t_gap), dtype=bool)

    # Step 4: Clip isolated single-cadence downward glitches without touching transits
    m_len = len(t_gap)
    glitch_keep = np.ones(m_len, dtype=bool)
    if mad_f > config.TOLERANCE_ZERO and m_len >= 3:
        spike_floor = (med_f - (6.0 * mad_f))
        neighbor_tol = (2.5 * mad_f)
        for i in range(1, m_len - 1):
            is_deep = (f_gap[i] < spike_floor)
            if is_deep:
                prev_ok = (abs(float(f_gap[i - 1]) - med_f) <= neighbor_tol)
                next_ok = (abs(float(f_gap[i + 1]) - med_f) <= neighbor_tol)
                if prev_ok and next_ok:
                    glitch_keep[i] = False

    final_mask = upward_keep & glitch_keep
    t_clean = t_gap[final_mask]
    f_clean = f_gap[final_mask]
    e_clean = e_gap[final_mask]

    if len(t_clean) < 10:
        return t_gap, f_gap, e_gap

    return t_clean, f_clean, e_clean


# ---------------------------------------------------------------------
# NAME: Running Median Trend Extractor
# FORMULA: trend_f[i] = median(norm_f[t_low <= t <= t_high])
# WHAT IT DOES: Calculates a sliding median trend curve across the time series
# HOW IT HELPS: Exposes baseline stellar variability for detrending and plotting
# QUANTITIES:
#   t           : Time array in days (NumPy 1D array of float64, d)
#   norm_f      : Normalized flux array (NumPy 1D array of float64)
#   window_days : Duration of the sliding median window in days (float64, d)
#   trend_f     : Smoothed trend array (NumPy 1D array of float64)
# ---------------------------------------------------------------------
def compute_median_trend(t, norm_f, window_days):
    # Step 1: Initialize output trend array
    n = len(t)
    if n == 0:
        return np.array([], dtype=np.float64)

    trend_f = np.ones(n, dtype=np.float64)
    half_w = (window_days / 2.0)

    # Step 2: Check whether timestamps are monotonically sorted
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
#   t           : Time array in days (NumPy 1D array of float64, d)
#   norm_f      : Normalized flux array (NumPy 1D array of float64)
#   window_days : Duration of the sliding median window in days (float64, d)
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
# NAME: Raw Variability Scale Calculator
# FORMULA: raw_var = mad_global / cdpp_pairwise
# WHAT IT DOES: Measures coherent variability relative to white cadence noise
# HOW IT HELPS: Separates flat white noise from oscillating variable stars
# QUANTITIES:
#   norm_f  : Normalized flux array (NumPy 1D array of float64)
#   raw_var : Ratio of global dispersion to pairwise scatter (float64)
# ---------------------------------------------------------------------
def compute_raw_variability_ratio(norm_f):
    # Step 1: Check array size
    n = len(norm_f)
    if n < 20:
        return 1.0

    # Step 2: Compute global robust scatter and pairwise frame-to-frame noise
    med_f = float(np.median(norm_f))
    mad_global = (1.4826 * float(np.median(np.abs(norm_f - med_f))))
    diffs = np.diff(norm_f)
    cdpp_noise = ((1.4826 * float(np.median(np.abs(diffs)))) / math.sqrt(2.0))

    # Step 3: Guard against zero noise denominator
    if cdpp_noise > config.TOLERANCE_ZERO:
        raw_var = (mad_global / cdpp_noise)
    else:
        raw_var = 1.0

    return raw_var


# ---------------------------------------------------------------------
# NAME: Box Least Squares (BLS) Full Spectrum Search
# FORMULA: sde_curve = (powers - mean_power) / std_power
# WHAT IT DOES: Evaluates BLS periodogram spectrum and finds best transit
# HOW IT HELPS: Recovers periods up to min(15.0, 0.55*span) with high accuracy
# QUANTITIES:
#   t          : Time array (NumPy 1D array of float64, d)
#   f          : Detrended flux array (NumPy 1D array of float64)
#   p_min      : Minimum trial period (float64, d)
#   p_max      : Maximum trial period (float64, d)
#   periods    : Trial period grid array (NumPy 1D array of float64, d)
#   sde_curve  : Normalized SDE periodogram curve (NumPy 1D array of float64)
#   best_p     : Best detected orbital period (float64, d)
#   best_t0    : Best detected epoch time (float64, d)
#   best_depth : Best detected transit depth (float64)
#   best_dur   : Best detected transit duration (float64, d)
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

    p_max_cap = (baseline * 0.55)
    if p_max > p_max_cap:
        p_max_eff = p_max_cap
    else:
        p_max_eff = p_max

    if p_max_eff > 15.0 and p_max <= 15.0:
        p_max_eff = 15.0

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
        frequency_factor=3.0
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
#   t          : Time array (NumPy 1D array of float64, d)
#   f          : Detrended flux array (NumPy 1D array of float64)
#   p_min      : Minimum trial period (float64, d)
#   p_max      : Maximum trial period (float64, d)
#   best_p     : Best detected orbital period (float64, d)
#   best_t0    : Best detected epoch time (float64, d)
#   best_depth : Best detected transit depth (float64)
#   best_dur   : Best detected transit duration (float64, d)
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
# NAME: Odd-Even Transit Depth Vetting and Ratio
# FORMULA: oe_ratio = min(odd_d, even_d) / max(odd_d, even_d)
# WHAT IT DOES: Computes both odd/even depth ratio and difference sigma
# HOW IT HELPS: Rejects half-period aliases and eclipsing binaries strictly
# QUANTITIES:
#   t          : Time array (NumPy 1D array of float64, d)
#   f          : Flux array (NumPy 1D array of float64)
#   period     : Orbital period (float64, d)
#   t0         : Transit center epoch (float64, d)
#   dur        : Transit duration (float64, d)
#   oe_ratio   : Minor-to-major parity transit depth ratio (float64)
#   diff_sigma : Significance of depth difference in sigma (float64)
#   has_both   : True when both odd and even transits are present (boolean)
#   is_valid   : True when odd/even vetting thresholds pass (boolean)
# ---------------------------------------------------------------------
def check_odd_even_metrics(t, f, period, t0, dur):
    # Step 1: Validate period
    if period <= config.TOLERANCE_ZERO:
        return 0.0, 0.0, False, False

    # Step 2: Assign integer transit cycle numbers and select box points
    transit_num = np.round((t - t0) / period)
    phase_offset = (t - (t0 + (transit_num * period)))
    in_box = (np.abs(phase_offset) <= (dur / 2.0))

    # Step 3: Partition even and odd transit cycles
    is_even = (np.mod(transit_num, 2) == 0)
    is_odd = (~is_even)
    even_in = (in_box & is_even)
    odd_in = (in_box & is_odd)
    out_all = (~in_box)

    n_even = int(np.sum(even_in))
    n_odd = int(np.sum(odd_in))
    n_out = int(np.sum(out_all))

    # Return passing default ratio when only one parity cycle fell in sector
    if n_even < 2 or n_odd < 2 or n_out < 4:
        return 1.0, 0.0, False, True

    f_out = float(np.median(f[out_all]))
    even_depth = (f_out - float(np.mean(f[even_in])))
    odd_depth = (f_out - float(np.mean(f[odd_in])))

    # Step 4: Compute odd-to-even depth ratio
    max_depth = max(abs(odd_depth), abs(even_depth))
    min_depth = min(odd_depth, even_depth)
    if max_depth > config.TOLERANCE_ZERO:
        raw_ratio = (min_depth / max_depth)
        if raw_ratio < 0.0:
            oe_ratio = 0.0
        else:
            oe_ratio = raw_ratio
    else:
        oe_ratio = 1.0

    # Step 5: Compute uncertainty-weighted difference sigma
    even_err = (float(np.std(f[even_in])) / math.sqrt(float(n_even)))
    odd_err = (float(np.std(f[odd_in])) / math.sqrt(float(n_odd)))
    combined_variance = (even_err * even_err) + (odd_err * odd_err)
    combined_err = math.sqrt(combined_variance)

    if combined_err > config.TOLERANCE_ZERO:
        diff_sigma = (abs(odd_depth - even_depth) / combined_err)
    else:
        diff_sigma = 0.0

    if diff_sigma <= config.ODD_EVEN_SIGMA_MAX and oe_ratio >= 0.65:
        is_valid = True
    else:
        is_valid = False

    return oe_ratio, diff_sigma, True, is_valid


# ---------------------------------------------------------------------
# NAME: Odd-Even Transit Depth Vetting
# FORMULA: diff_sigma = abs(odd_depth - even_depth) / sqrt((odd_err ** 2) + (even_err ** 2))
# WHAT IT DOES: Checks if odd and even transits have equal depths within sigma
# HOW IT HELPS: Preserves two-tuple vetting API for existing callers
# QUANTITIES:
#   t          : Time array (NumPy 1D array of float64, d)
#   f          : Flux array (NumPy 1D array of float64)
#   period     : Orbital period (float64, d)
#   t0         : Transit center epoch (float64, d)
#   dur        : Transit duration (float64, d)
#   diff_sigma : Significance of depth difference in sigma (float64)
#   is_valid   : True if difference is within threshold (boolean)
# ---------------------------------------------------------------------
def check_odd_even_depth(t, f, period, t0, dur):
    # Step 1: Delegate to full parity metric helper
    res = check_odd_even_metrics(t, f, period, t0, dur)
    diff_sigma = res[1]
    is_valid = res[3]
    return diff_sigma, is_valid


# ---------------------------------------------------------------------
# NAME: Transit Ingress/Egress Box Sharpness Ratio
# FORMULA: sharpness = core_depth / boundary_depth
# WHAT IT DOES: Computes ratio of transit core depth to boundary transition depth
# HOW IT HELPS: Rejects V-shaped eclipsing binaries and smooth stellar variations
# QUANTITIES:
#   t         : Time array (NumPy 1D array of float64, d)
#   f         : Flux array (NumPy 1D array of float64)
#   period    : Orbital period (float64, d)
#   t0        : Transit center epoch (float64, d)
#   dur       : Transit duration (float64, d)
#   sharpness : Ratio between core and boundary depths (float64)
#   is_box    : True if sharpness >= SHARPNESS_MIN (boolean)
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
#   t         : Time array (NumPy 1D array of float64, d)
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

    # Step 2: Locate deepest flux point and examine contiguous local window
    min_idx = int(np.argmin(f))
    t_center = float(t[min_idx])
    local_mask = (np.abs(t - t_center) <= 0.35)
    t_loc = t[local_mask]
    f_loc = f[local_mask]

    # Step 3: Find longest contiguous depressed cadence run inside local window
    low_threshold = (f_base - (2.0 * f_mad))
    best_run_start = 0
    best_run_len = 0
    cur_start = 0
    cur_len = 0
    for idx in range(len(f_loc)):
        is_low = (float(f_loc[idx]) < low_threshold)
        has_gap = False
        if idx > 0 and (float(t_loc[idx]) - float(t_loc[idx - 1])) > 0.15:
            has_gap = True
        if is_low and not has_gap:
            if cur_len == 0:
                cur_start = idx
            cur_len = (cur_len + 1)
            if cur_len > best_run_len:
                best_run_len = cur_len
                best_run_start = cur_start
        else:
            cur_len = 0

    # Step 4: Require baseline points before and after dip to reject edge ramps
    pre_mask = (t >= (t_center - 1.0)) & (t <= (t_center - 0.25))
    post_mask = (t >= (t_center + 0.25)) & (t <= (t_center + 1.0))
    has_brackets = (int(np.sum(pre_mask)) >= 8) and (int(np.sum(post_mask)) >= 8)

    if best_run_len >= 4 and has_brackets and f_mad > config.TOLERANCE_ZERO:
        contig_flux = f_loc[best_run_start:(best_run_start + best_run_len)]
        dip_depth = (f_base - float(np.mean(contig_flux)))
        scale = (f_mad / math.sqrt(float(best_run_len)))
        if scale > config.TOLERANCE_ZERO and dip_depth > 0.0:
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
#   t        : Time array (NumPy 1D array of float64, d)
#   f        : Detrended flux array (NumPy 1D array of float64)
#   period   : Candidate orbital period (float64, d)
#   t0       : Candidate epoch (float64, d)
#   dur      : Candidate duration (float64, d)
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
# NAME: Local Transit Ephemeris Refiner
# FORMULA: phase = ((t - t0_btjd + 0.5 * period) % period) - 0.5 * period
# WHAT IT DOES: Aligns catalog period and epoch to observed dips inside a sector
# HOW IT HELPS: Eliminates ephemeris drift offsets before transit masking
# QUANTITIES:
#   t           : Time array in BTJD days (NumPy 1D array of float64, d)
#   f           : Detrended normalized flux array (NumPy 1D array of float64)
#   period      : Catalog orbital period in days (float64, d)
#   t0_btjd     : Catalog transit midpoint in BTJD days (float64, d)
#   dur         : Catalog transit duration in days (float64, d)
#   aligned_p   : Sector-aligned orbital period in days (float64, d)
#   aligned_t0  : Sector-aligned transit midpoint in BTJD days (float64, d)
#   shift_days  : Observed timing offset from catalog ephemeris (float64, d)
#   dip_found   : True if aligned window shows flux drop below baseline (boolean)
# ---------------------------------------------------------------------
def refine_local_ephemeris(t, f, period, t0_btjd, dur):
    # Step 1: Validate inputs before local search
    if len(t) < 50 or period <= config.TOLERANCE_ZERO or dur <= config.TOLERANCE_ZERO:
        return period, t0_btjd, 0.0, False

    t_span = float(t[-1] - t[0])
    if t_span <= dur:
        return period, t0_btjd, 0.0, False

    # Step 2: Check whether catalog ephemeris already centers cleanly on a dip
    cat_phase = np.mod((t - t0_btjd) + (0.5 * period), period) - (0.5 * period)
    cat_in = (np.abs(cat_phase) <= (0.5 * dur))
    cat_out = (np.abs(cat_phase) > (1.5 * dur))

    med_all = float(np.median(f))
    if int(np.sum(cat_in)) >= 3 and int(np.sum(cat_out)) >= 10:
        med_cat_in = float(np.median(f[cat_in]))
        med_cat_out = float(np.median(f[cat_out]))
        cat_drop = (med_cat_out - med_cat_in)
    else:
        cat_drop = 0.0

    # Step 3: Run narrow local BLS scan around catalog period (+- 0.2%)
    from astropy.timeseries import BoxLeastSquares

    p_low = max(0.25, (period * 0.998))
    p_high = (period * 1.002)
    dur_safe = min(dur, (p_low * 0.45))
    dur_trials = np.array([dur_safe * 0.85, dur_safe, min(dur_safe * 1.15, p_low * 0.48)])

    if p_high > t_span:
        # When sector covers at most one transit, scan phase directly at fixed period
        fine_offsets = np.linspace(0.0, period, 200, endpoint=False)
        best_drop = -1.0
        aligned_t0 = t0_btjd
        aligned_p = period
        for off in fine_offsets:
            trial_t0 = float(t[0]) + float(off)
            ph = np.mod((t - trial_t0) + (0.5 * period), period) - (0.5 * period)
            in_w = (np.abs(ph) <= (0.5 * dur))
            if int(np.sum(in_w)) >= 3:
                cur_drop = (med_all - float(np.mean(f[in_w])))
                if cur_drop > best_drop:
                    best_drop = cur_drop
                    aligned_t0 = trial_t0
    else:
        model = BoxLeastSquares(t, f)
        res = model.autopower(
            dur_trials,
            minimum_period=p_low,
            maximum_period=p_high,
            frequency_factor=4.0
        )
        if len(res.power) > 0:
            idx = int(np.argmax(res.power))
            aligned_p = float(res.period[idx])
            aligned_t0 = float(res.transit_time[idx])
        else:
            aligned_p = period
            aligned_t0 = t0_btjd

    # Step 4: Verify aligned window shows stronger transit dip than catalog window
    al_phase = np.mod((t - aligned_t0) + (0.5 * aligned_p), aligned_p) - (0.5 * aligned_p)
    al_in = (np.abs(al_phase) <= (0.5 * dur))
    al_out = (np.abs(al_phase) > (1.5 * dur))

    if int(np.sum(al_in)) >= 3 and int(np.sum(al_out)) >= 10:
        med_al_in = float(np.median(f[al_in]))
        med_al_out = float(np.median(f[al_out]))
        al_drop = (med_al_out - med_al_in)
    else:
        al_drop = 0.0

    # Prefer catalog epoch if already deeper or aligned epoch shows no clear dip
    if cat_drop >= al_drop and cat_drop > 0.0:
        aligned_p = period
        aligned_t0 = t0_btjd
        dip_found = True
    elif al_drop > 0.0:
        dip_found = True
    else:
        aligned_p = period
        aligned_t0 = t0_btjd
        dip_found = False

    # Compute shortest signed phase shift in days
    proj_cat = float(t[0]) + float(np.mod((t0_btjd - float(t[0])), period))
    proj_al = float(t[0]) + float(np.mod((aligned_t0 - float(t[0])), aligned_p))
    raw_shift = (proj_al - proj_cat)
    shift_days = float(np.mod(raw_shift + (0.5 * period), period) - (0.5 * period))

    return aligned_p, aligned_t0, shift_days, dip_found


# ---------------------------------------------------------------------
# NAME: Primary Transit Mask with Synchronized Error Array
# FORMULA: phase = ((t - t0 + 0.5 * P) % P) - 0.5 * P; keep = abs(phase) >= (1.5 * dur)
# WHAT IT DOES: Masks in-transit points identically across time, flux, and error
# HOW IT HELPS: Keeps uncertainty arrays strictly aligned with masked flux arrays
# QUANTITIES:
#   t                : Time array in days (NumPy 1D array of float64, d)
#   f                : Flux array (NumPy 1D array of float64)
#   err              : Uncertainty array (NumPy 1D array of float64)
#   period           : Orbital period of primary planet in days (float64, d)
#   t0               : Transit center epoch of primary in days (float64, d)
#   dur              : Transit duration in days (float64, d)
#   width_multiplier : Mask half-width multiplier on duration (float64, default=1.5)
#   t_masked         : Residual time array (NumPy 1D array, d)
#   f_masked         : Residual flux array (NumPy 1D array)
#   e_masked         : Residual uncertainty array (NumPy 1D array)
# ---------------------------------------------------------------------
def mask_primary_transits_with_error(t, f, err, period, t0, dur, width_multiplier=1.5):
    # Step 1: Validate array length and physical transit parameters
    n = len(t)
    if n == 0 or period <= config.TOLERANCE_ZERO or dur <= config.TOLERANCE_ZERO:
        return np.copy(t), np.copy(f), np.copy(err)

    # Step 2: Normalize epoch t0 if full BJD was passed
    t0_btjd = float(t0)
    if t0_btjd > 2450000.0:
        t0_btjd = (t0_btjd - 2457000.0)

    # Step 3: Compute zero-centered orbital phase in days
    shifted_t = (t - t0_btjd) + (0.5 * period)
    phase = np.mod(shifted_t, period) - (0.5 * period)

    # Step 4: Keep only points strictly outside (width_multiplier * dur) around zero phase
    mask_half_span = (width_multiplier * dur)
    out_of_transit_mask = (np.abs(phase) >= mask_half_span)

    # Step 5: Filter time, flux, and uncertainty arrays together
    t_masked = t[out_of_transit_mask]
    f_masked = f[out_of_transit_mask]
    e_masked = err[out_of_transit_mask]

    return t_masked, f_masked, e_masked


# ---------------------------------------------------------------------
# NAME: Primary Exoplanet Transit Masking
# FORMULA: phase = ((t - t0 + 0.5 * P) % P) - 0.5 * P; keep = abs(phase) >= (1.5 * dur)
# WHAT IT DOES: Masks in-transit cadences of known primary planet centered at zero
# HOW IT HELPS: Cleans light curve to expose hidden outer planetary siblings
# QUANTITIES:
#   t                : Time array in days (NumPy 1D array of float64, d)
#   f                : Flux array (NumPy 1D array of float64)
#   period           : Orbital period of primary planet in days (float64, d)
#   t0               : Transit center epoch of primary in days (float64, d)
#   dur              : Transit duration in days (float64, d)
#   width_multiplier : Mask half-width multiplier on duration (float64, default=1.5)
#   t_masked         : Residual time array without primary transits (NumPy 1D array)
#   f_masked         : Residual flux array without primary transits (NumPy 1D array)
# ---------------------------------------------------------------------
def mask_primary_transits(t, f, period, t0, dur, width_multiplier=1.5):
    # Step 1: Delegate to coupled mask helper cleanly without duplication
    dummy_err = np.ones_like(f, dtype=np.float64)
    t_masked, f_masked, _ = mask_primary_transits_with_error(
        t,
        f,
        dummy_err,
        period,
        t0,
        dur,
        width_multiplier=width_multiplier
    )
    return t_masked, f_masked


# ---------------------------------------------------------------------
# NAME: Paczynski Single-Lens Magnification Curve
# FORMULA: A(u) = (u**2 + 2) / (u * sqrt(u**2 + 4))
# WHAT IT DOES: Computes gravitational microlensing magnification over time
# HOW IT HELPS: Models baseline single-lens events for Roman anomaly screening
# QUANTITIES:
#   t   : Time array in days (NumPy 1D array of float64, d)
#   t0  : Time of closest approach (float64, d)
#   u0  : Minimum impact parameter in Einstein radii (float64)
#   tE  : Einstein crossing timescale in days (float64, d)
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
# NAME: Microlensing Unmagnified Wing Baseline Normalizer
# FORMULA: f_norm = f / median(f_wings); err_norm = err / median(f_wings)
# WHAT IT DOES: Rescales lensing flux using unmagnified outer wings or low quantile
# HOW IT HELPS: Anchors the flat baseline near 1.000 without peak bias
# QUANTITIES:
#   t        : Time array in days (NumPy 1D array of float64, d)
#   f        : Raw observed lensing flux array (NumPy 1D array of float64)
#   err      : Raw observed flux error array (NumPy 1D array of float64)
#   t0_opt   : Optional fitted peak epoch t0 (float64 or None, d)
#   tE_opt   : Optional fitted Einstein crossing time tE (float64 or None, d)
#   f_base   : Baseline unmagnified flux normalizer (float64)
#   f_norm   : Baseline-normalized flux array (NumPy 1D array of float64)
#   err_norm : Baseline-normalized uncertainty array (NumPy 1D array of float64)
# ---------------------------------------------------------------------
def normalize_microlensing_baseline(t, f, err, t0_opt=None, tE_opt=None):
    # Step 1: Estimate baseline flux from unmagnified outer wings when tE is known
    t_arr = np.asarray(t, dtype=np.float64)
    f_arr = np.asarray(f, dtype=np.float64)
    e_arr = np.asarray(err, dtype=np.float64)

    if len(f_arr) == 0:
        empty_arr = np.array([], dtype=np.float64)
        return empty_arr, np.copy(empty_arr), 1.0

    f_base = 1.0
    if t0_opt is not None and tE_opt is not None and abs(tE_opt) > config.TOLERANCE_ZERO:
        wing_mask = (np.abs(t_arr - t0_opt) > (2.5 * abs(tE_opt)))
        if int(np.sum(wing_mask)) >= 15:
            f_base = float(np.median(f_arr[wing_mask]))
        else:
            q15 = float(np.percentile(f_arr, 15.0))
            low_mask = (f_arr <= q15)
            if int(np.sum(low_mask)) > 0:
                f_base = float(np.median(f_arr[low_mask]))
            else:
                f_base = float(np.median(f_arr))
    else:
        t_peak = float(t_arr[int(np.argmax(f_arr))])
        span = float(t_arr[-1] - t_arr[0])
        wing_mask = (np.abs(t_arr - t_peak) > (0.35 * span))
        if int(np.sum(wing_mask)) >= 15:
            f_base = float(np.median(f_arr[wing_mask]))
        else:
            q15 = float(np.percentile(f_arr, 15.0))
            low_mask = (f_arr <= q15)
            f_base = float(np.median(f_arr[low_mask]))

    # Step 2: Rescale both flux and uncertainty safely
    if abs(f_base) < config.TOLERANCE_ZERO:
        f_base = 1.0

    f_norm = (f_arr / f_base)
    err_norm = (e_arr / f_base)

    return f_norm, err_norm, f_base


# ---------------------------------------------------------------------
# NAME: Point-Source Point-Lens Baseline Fitter
# FORMULA: F_model = (F_source * A(t)) + F_blend
# WHAT IT DOES: Fits a five-parameter PSPL microlensing baseline to light curve
# HOW IT HELPS: Isolates single-lens brightening so planetary anomalies stand out
# QUANTITIES:
#   t         : Time array in days (NumPy 1D array of float64, d)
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
#   t           : Time array in days (NumPy 1D array of float64, d)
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
