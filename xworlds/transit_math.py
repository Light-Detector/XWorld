# =====================================================================
# FILE: transit_math.py
# WHAT IT IS: Exoplanet transit and microlensing vetting algorithms module
# WHAT IT DOES: Normalizes flux and error, detrends, aligns epochs, and runs BLS
# HOW IT HELPS: Detects real planets and eliminates stellar and binary artifacts
# =====================================================================

import math
import numpy as np
from scipy.ndimage import median_filter

try:
    from xworlds import config
except ImportError:
    import config

# Active detrending, BLS search, and transit-vetting constants
EDGE_MARGIN_DAYS = 0.25
GAP_THRESHOLD_DAYS = 0.20
OUTLIER_SIGMA_MAX = 5.0
GLITCH_SIGMA_MIN = 6.0
MAD_SCALE_FACTOR = 1.4826
DETREND_GAP_DAYS = 0.3
DETREND_TRIM_DAYS = 0.35
DETREND_MIN_TRIM_DUR_DAYS = 1.2
DETREND_KERNEL_SIZE = 101
PRE_BLS_TRIM_DAYS = 0.15
PRE_BLS_GAP_DAYS = 0.25
PRE_BLS_MIN_SPAN_DAYS = 10.0
BLS_SPAN_PERIOD_FRAC = 0.55
BLS_FREQ_FACTOR = 3.0
GAP_VETO_TOL_DAYS = 0.35
GAP_VETO_FRAC_MAX = 0.50
WING_RATIO_MIN = 0.35
OE_RATIO_MIN = 0.65
RJUP_PER_RSUN = 9.73116
CENTROID_SIGMA_MAX = 5.0
SEC_ECLIPSE_SNR_MAX = 5.0
FLATNESS_SNR_MIN = 1.5
FLATNESS_ASYM_MIN = 1.8
MONO_ERR_RATIO_MAX = 1.6
MONO_BRIGHT_SIGMA_MAX = 4.0
ROMAN_MIN_EPOCHS = 100
CAUSTIC_DCHI2_MIN = 500.0
CAUSTIC_RUN_POINTS_MIN = 5

MATH_SPEC = {
    "title": "Transit Math Mathematical Specification",
    "flow_functions": [
        "extract_orbit_gap_edges",
        "detrend_tess_orbit_segments",
        "refine_local_ephemeris",
        "mask_primary_transits_with_error",
        "trim_pre_bls_edges_and_gaps",
        "compute_raw_variability_ratio",
        "box_least_squares_spectrum",
        "check_gap_artifact_vetoes",
        "check_odd_even_metrics",
        "calc_box_sharpness",
        "check_baseline_flatness",
        "calc_companion_radius_rjup",
        "calc_secondary_eclipse_snr",
        "calc_centroid_shift_sigma",
        "check_monotransit_vetted",
        "apply_stage_d_catalog_vetting",
        "apply_exofop_vetting",
        "evaluate_multisector_candidate",
    ],
    "flow_lines": [
        "Input light curve (t, F, σ_F)",
        "  ↓",
        "extract_orbit_gap_edges()",
        "detrend_tess_orbit_segments()",
        "  ↓",
        "refine_local_ephemeris()",
        "mask_primary_transits_with_error()",
        "  ↓",
        "trim_pre_bls_edges_and_gaps()",
        "  ↓",
        "compute_raw_variability_ratio()",
        "box_least_squares_spectrum() → (P, t₀, δ, SDE)",
        "  ↓",
        "check_gap_artifact_vetoes()",
        "  ├─ [vetoed] → no_transit",
        "  └─ [ok]",
        "       ↓",
        "     check_odd_even_metrics()",
        "     calc_box_sharpness()",
        "     check_baseline_flatness()",
        "     calc_companion_radius_rjup()",
        "     calc_secondary_eclipse_snr()",
        "     calc_centroid_shift_sigma()",
        "       ├─ [EB or centroid > 5σ] → rejected",
        "       ├─ [SDE≥7, r_OE≥0.65, S_box≥1.05, flat]",
        "       │    ↓",
        "       │  apply_stage_d_catalog_vetting()",
        "       │  apply_exofop_vetting()",
        "       │  evaluate_multisector_candidate()",
        "       └─ [else] → check_monotransit_vetted()",
        "            ├─ [valid] → Stage D/E1/E2 vetting",
        "            └─ [invalid] → rejected / no_transit",
    ],
    "sections": [
        {
            "func": "normalize_flux_and_error",
            "purpose": "Rescales observed flux and uncertainty arrays by the median stellar flux.",
            "equations": [
                "                F_i                    σ_F,i\nf_norm,i = ────────── ,  σ_norm,i = ──────────\n            median(F)                median(F)",
            ],
            "variables": [
                ("F_i", "e-/s", "Raw observed stellar flux."),
                ("σ_F,i", "e-/s", "Raw photometric uncertainty."),
                ("f_norm,i", "dimensionless", "Median-normalized flux."),
            ],
        },
        {
            "func": "detrend_tess_orbit_segments",
            "purpose": "Splits light curves at downlink gaps, trims orbit-edge ramps, clips upward outliers, and subtracts a median trend per segment.",
            "equations": [
                "f_det,i = (f_seg,i − medfilt_K(f_seg)_i) + 1.0",
                "f_seg,i ≤ median(f_seg) + 5.0 · 1.4826 · MAD(f_seg)",
            ],
            "variables": [
                ("K", "cadences", "Odd median-filter kernel size."),
                ("f_det,i", "dimensionless", "Detrended residual flux centered at 1.0."),
            ],
        },
        {
            "func": "trim_pre_bls_edges_and_gaps",
            "purpose": "Excludes cadences within the exclusion margin of sector ends and gap boundaries prior to BLS.",
            "equations": [
                "|t_i − t_edge| > Δt_trim   (for t_span ≥ 10.0 d)",
            ],
            "variables": [
                ("Δt_trim", "d", "Exclusion margin around ends and gap borders."),
                ("t_span", "d", "Total observation baseline."),
            ],
        },
        {
            "func": "compute_raw_variability_ratio",
            "purpose": "Measures coherent stellar variability relative to white pairwise cadence scatter.",
            "equations": [
                "          1.4826 · median(|f − median(f)|)\nR_var = ───────────────────────────────────\n        (1.4826 / √2) · median(|Δf|)",
            ],
            "variables": [
                ("R_var", "dimensionless", "Global dispersion to pairwise CDPP noise ratio."),
            ],
        },
        {
            "func": "box_least_squares_spectrum",
            "purpose": "Computes the Box Least Squares (BLS) periodogram and normalizes power into Signal Detection Efficiency.",
            "equations": [
                "          P(P) − <P>\nSDE(P) = ────────────\n             σ_P\n\nP_max,eff = min(P_max, 0.55 · (t_max − t_min))",
            ],
            "variables": [
                ("P", "d", "Trial orbital period."),
                ("P(P)", "dimensionless", "BLS periodogram power at period P."),
                ("SDE", "dimensionless", "Normalized Signal Detection Efficiency score."),
            ],
        },
        {
            "func": "calc_companion_radius_rjup",
            "purpose": "Converts fractional transit depth and host stellar radius into companion radius in Jupiter radii.",
            "equations": [
                "R_comp = R_★ · √δ · 9.73116  (R_Jup / R_⊙)",
            ],
            "variables": [
                ("R_★", "R_sun", "Host stellar radius."),
                ("δ", "dimensionless", "Fractional transit depth."),
                ("R_comp", "R_Jup", "Implied companion radius."),
            ],
        },
        {
            "func": "check_odd_even_metrics",
            "purpose": "Compares odd-numbered and even-numbered transit depths to reject eclipsing-binary half-period aliases.",
            "equations": [
                "       min(δ_odd, δ_even)\nr_OE = ──────────────────────\n       max(|δ_odd|, |δ_even|)",
                "           |δ_odd − δ_even|\nσ_OE = ────────────────────────\n       √(σ_odd² + σ_even²)",
            ],
            "variables": [
                ("δ_odd, δ_even", "dimensionless", "Mean transit depths of odd and even cycles."),
                ("r_OE", "dimensionless", "Minor-to-major parity depth ratio."),
                ("σ_OE", "sigma", "Odd-even depth difference significance."),
            ],
        },
        {
            "func": "calc_secondary_eclipse_snr",
            "purpose": "Measures the flux deficit and statistical significance at orbital phase 0.5.",
            "equations": [
                "            1.0 − mean(f_sec)\nSNR_sec = ─────────────────────\n           σ_flat / √N_sec",
            ],
            "variables": [
                ("N_sec", "cadences", "Cadence count within phase 0.5 secondary window."),
                ("SNR_sec", "sigma", "Secondary eclipse signal-to-noise ratio."),
            ],
        },
        {
            "func": "calc_centroid_shift_sigma",
            "purpose": "Evaluates Euclidean photocenter shift significance during transit relative to out-of-transit scatter.",
            "equations": [
                "Δr = √((c̄₁,in − c̄₁,oot)² + (c̄₂,in − c̄₂,oot)²)",
                "                    Δr\nσ_cent = ─────────────────────────────\n         √((σ²_c1,oot + σ²_c2,oot) / N_in)",
            ],
            "variables": [
                ("c₁, c₂", "px", "Column and row photocenter centroids."),
                ("Δr", "px", "Euclidean in-transit centroid shift."),
                ("σ_cent", "sigma", "Centroid shift significance."),
            ],
        },
        {
            "func": "calc_box_sharpness",
            "purpose": "Computes the transit core-to-shoulder depth ratio with a baseline dispersion floor.",
            "equations": [
                "                    δ_core\nS_box = ───────────────────────────────────\n        max(|δ_shoulder|, 0.5·σ_flat, 1e-4)",
            ],
            "variables": [
                ("δ_core", "dimensionless", "Mean depth within |phase| ≤ 0.20 T_dur."),
                ("δ_shoulder", "dimensionless", "Mean depth within 0.20 < |phase|/T_dur ≤ 0.50."),
                ("S_box", "dimensionless", "Box sharpness metric."),
            ],
        },
        {
            "func": "check_baseline_flatness",
            "purpose": "Compares transit depth against out-of-transit dispersion and 95th-percentile upward swings.",
            "equations": [
                "             δ                 δ\nSNR_flat = ───── ,  A = ───────────────────────\n           σ_oot        P_95(f_oot) − med(f_oot)",
            ],
            "variables": [
                ("SNR_flat", "dimensionless", "Depth-to-baseline RMS ratio."),
                ("A", "dimensionless", "Downward dip to upward swing asymmetry."),
            ],
        },
        {
            "func": "check_gap_artifact_vetoes",
            "purpose": "Vetoes BLS detections whose folded epochs overlap downlink gaps or exhibit asymmetric phase wings.",
            "equations": [
                "         N_near                min(N_L, N_R)\nf_gap = ──────── > 0.50 ,  r = ───────────── < 0.35\n        N_epochs               max(N_L, N_R)",
            ],
            "variables": [
                ("f_gap", "dimensionless", "Fraction of transit epochs within gap_tol_days of a gap edge."),
                ("r_wing", "dimensionless", "Pre-transit vs. post-transit wing coverage ratio."),
            ],
        },
        {
            "func": "check_monotransit_vetted",
            "purpose": "Detects bracketed contiguous single-transit dips and flags uncertainty-spike or scattered-light artifacts.",
            "equations": [
                "                δ_dip\nSNR_mono = ───────────────────────\n           1.4826·MAD(f) / √N_run\n\n        median(σ_dip)\nr_err = ─────────────\n        median(σ_all)",
            ],
            "variables": [
                ("N_run", "cadences", "Contiguous low-flux cadence count (< median − 2 MAD)."),
                ("r_err", "dimensionless", "In-dip to global flux-error median ratio."),
            ],
        },
        {
            "func": "refine_local_ephemeris",
            "purpose": "Aligns catalog period and epoch to observed sector dips before masking known primary transits.",
            "equations": [
                "φ(t) = ((t − t₀ + 0.5·P) mod P) − 0.5·P",
            ],
            "variables": [
                ("φ(t)", "d", "Zero-centered orbital phase offset."),
                ("P, t₀", "d", "Orbital period and transit midpoint epoch."),
            ],
        },
        {
            "func": "paczynski_magnification",
            "purpose": "Evaluates the analytic single-lens Paczynski magnification and screens PSPL residual runs.",
            "equations": [
                "u(t) = √( u₀² + ((t − t₀) / t_E)² )\n\n           u² + 2\nA(u) = ─────────────\n       u · √(u² + 4)",
            ],
            "variables": [
                ("u(t)", "R_E", "Projected source-lens separation in Einstein radii."),
                ("A(u)", "dimensionless", "Single-lens magnification factor."),
            ],
        },
    ],
    "parameters": [
        ("config.PERIOD_MIN", "P_min", "d", "Minimum BLS search orbital period."),
        ("config.PERIOD_MAX", "P_max", "d", "Maximum BLS search orbital period."),
        ("config.DURATION_MIN", "T_dur,min", "d", "Minimum BLS trial transit duration."),
        ("config.DURATION_MAX", "T_dur,max", "d", "Maximum BLS trial transit duration."),
        ("config.SDE_THRESHOLD", "SDE_min", "dimensionless", "Minimum BLS Signal Detection Efficiency."),
        ("config.ODD_EVEN_SIGMA_MAX", "σ_OE,max", "sigma", "Maximum allowed odd/even depth discrepancy."),
        ("OE_RATIO_MIN", "r_OE,min", "dimensionless", "Minimum allowed odd/even depth ratio."),
        ("config.DEPTH_MIN", "δ_min", "dimensionless", "Minimum planetary transit depth."),
        ("config.DEPTH_MAX", "δ_max", "dimensionless", "Maximum planetary transit depth."),
        ("config.ECLIPSE_DEPTH_MAX", "δ_EB,max", "dimensionless", "Eclipsing-binary depth cutoff."),
        ("config.COMPANION_RJUP_MAX", "R_comp,max", "R_Jup", "Maximum planetary companion radius."),
        ("config.SHARPNESS_MIN", "S_box,min", "dimensionless", "Minimum transit box sharpness ratio."),
        ("config.MIN_POINTS_REQUIRED", "N_min", "points", "Minimum cadence count for BLS search."),
        ("DETREND_GAP_DAYS", "Δt_gap", "d", "Downlink gap orbit split threshold."),
        ("DETREND_TRIM_DAYS", "Δt_ramp", "d", "Orbit-edge ramp trim margin."),
        ("DETREND_KERNEL_SIZE", "K_med", "cadences", "Default running median filter width."),
        ("PRE_BLS_TRIM_DAYS", "Δt_pre-BLS", "d", "Pre-BLS edge and gap exclusion margin."),
        ("GAP_VETO_TOL_DAYS", "Δt_veto", "d", "Gap-epoch overlap proximity radius."),
        ("GAP_VETO_FRAC_MAX", "f_gap,max", "dimensionless", "Maximum fraction of gap-overlapping epochs."),
        ("WING_RATIO_MIN", "r_wing,min", "dimensionless", "Minimum left/right phase-wing coverage ratio."),
        ("CENTROID_SIGMA_MAX", "σ_cent,max", "sigma", "Background eclipsing-binary centroid limit."),
        ("SEC_ECLIPSE_SNR_MAX", "SNR_sec,max", "sigma", "Phase 0.5 secondary eclipse veto threshold."),
        ("FLATNESS_SNR_MIN", "SNR_flat,min", "dimensionless", "Minimum depth-to-OOT-RMS ratio."),
        ("FLATNESS_ASYM_MIN", "A_min", "dimensionless", "Minimum dip-to-upward-swing ratio."),
        ("MONO_ERR_RATIO_MAX", "r_err,max", "dimensionless", "Instrumental uncertainty spike threshold."),
        ("CAUSTIC_DCHI2_MIN", "Δχ²_caust,min", "dimensionless", "Minimum delta chi-squared for caustic anomaly."),
        ("CAUSTIC_RUN_POINTS_MIN", "N_caust,min", "points", "Minimum contiguous 3-sigma caustic run length."),
    ],
    "model_scope": {
        "implemented": [
            "Orbit-gap segmented median detrending with ramp trimming and flare clipping.",
            "Box Least Squares (BLS) periodogram search with SDE scoring.",
            "Hierarchical false-positive vetting (odd/even parity, box sharpness, baseline flatness, gap-epoch veto, secondary eclipse, centroid shift, companion radius).",
            "Stage D (SIMBAD/VSX), Stage E1 (ExoFOP-TESS), and Stage E2 (multi-sector repeatability) cross-matching.",
            "Analytic Paczynski PSPL baseline fitting and residual caustic anomaly detection.",
        ],
        "unmodeled": [
            "Physical Mandel-Agol limb-darkened ingress/egress transit model fitting.",
            "Transit timing variation (TTV) dynamical N-body modeling.",
            "Pixel-level difference-imaging centroid fitting beyond catalog MOM_CENTR1/2.",
            "Bayesian stellar-density eccentricity priors and joint multi-planet MCMC sampling.",
        ],
    },
}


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

    # Step 2: Build mask rejecting points within 0.25 d (6 h) of sector edges or gaps
    edge_margin_d = EDGE_MARGIN_DAYS
    gap_threshold_d = GAP_THRESHOLD_DAYS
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
    mad_f = (MAD_SCALE_FACTOR * mad_raw)
    if mad_f <= config.TOLERANCE_ZERO:
        mad_f = float(np.std(f_gap))

    if mad_f > config.TOLERANCE_ZERO:
        upper_cap = (med_f + (OUTLIER_SIGMA_MAX * mad_f))
        upward_keep = (f_gap <= upper_cap)
    else:
        upward_keep = np.ones(len(t_gap), dtype=bool)

    # Step 4: Clip isolated single-cadence downward glitches without touching transits
    m_len = len(t_gap)
    glitch_keep = np.ones(m_len, dtype=bool)
    if mad_f > config.TOLERANCE_ZERO and m_len >= 3:
        spike_floor = (med_f - (GLITCH_SIGMA_MIN * mad_f))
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

    if diff_sigma <= config.ODD_EVEN_SIGMA_MAX and oe_ratio >= OE_RATIO_MIN:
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
# NAME: Orbit-Segment Normalization and Detrending Pipeline
# FORMULA: f_seg_norm = f_seg / median(f_seg); f_det = (f_seg_norm - trend) + 1.0
# WHAT IT DOES: Splits arrays at downlink gaps, normalizes, clips, and detrends
# HOW IT HELPS: Removes TESS downlink step jumps and prevents gap bridging
# QUANTITIES:
#   t            : Observed timestamps in days (NumPy 1D array of float64, d)
#   f_raw        : Raw or scaled flux array (NumPy 1D array of float64, e-/s)
#   err_raw      : Raw or scaled flux error array (NumPy 1D array of float64, e-/s)
#   window_days  : Sliding median window duration in days (float64, d)
#   t_out        : Combined clean time array (NumPy 1D array, d)
#   f_norm_out   : Per-orbit normalized flux array (NumPy 1D array)
#   e_norm_out   : Per-orbit normalized error array (NumPy 1D array)
#   trend_out    : Per-orbit smooth trend array (NumPy 1D array)
#   f_det_out    : Per-orbit detrended flux array (NumPy 1D array)
# ---------------------------------------------------------------------
def detrend_per_orbit_segments(t, f_raw, err_raw, window_days=0.50):
    # Step 1: Sort arrays chronologically before splitting at gaps
    n = len(t)
    empty_arr = np.array([], dtype=np.float64)
    if n < 10:
        return np.copy(t), np.copy(f_raw), np.copy(err_raw), np.ones_like(f_raw), np.copy(f_raw)

    order = np.argsort(t)
    t_s = t[order]
    f_s = f_raw[order]
    e_s = err_raw[order]

    # Step 2: Detect continuous orbit boundaries at downlink gaps exceeding 0.20 days
    dt = np.diff(t_s)
    gap_indices = np.where(dt > 0.20)[0]

    boundaries = [0]
    for g_idx in gap_indices:
        boundaries.append(int(g_idx) + 1)
    boundaries.append(n)

    t_parts = []
    fn_parts = []
    en_parts = []
    tr_parts = []
    fd_parts = []

    # Step 3: Process each continuous TESS orbit segment independently
    for seg_i in range(len(boundaries) - 1):
        idx_a = boundaries[seg_i]
        idx_b = boundaries[seg_i + 1]
        seg_len = (idx_b - idx_a)
        if seg_len < 10:
            continue

        t_seg = t_s[idx_a:idx_b]
        f_seg = f_s[idx_a:idx_b]
        e_seg = e_s[idx_a:idx_b]

        # Normalize flux and uncertainty by this orbit segment own median flux
        fn_seg, en_seg = normalize_flux_and_error(f_seg, e_seg)

        # Remove 0.25 d edge ramps and 5-sigma upward spikes inside this orbit
        tc_seg, fc_seg, ec_seg = clean_tess_outliers_and_gaps(t_seg, fn_seg, en_seg)
        if len(tc_seg) < 10:
            continue

        # Smooth trend inside continuous orbit segment so median never bridges gaps
        tr_seg = compute_median_trend(tc_seg, fc_seg, window_days)
        fd_seg = (fc_seg - tr_seg) + 1.0

        t_parts.append(tc_seg)
        fn_parts.append(fc_seg)
        en_parts.append(ec_seg)
        tr_parts.append(tr_seg)
        fd_parts.append(fd_seg)

    # Step 4: Fallback cleanly to full series if segments produced too few points
    if len(t_parts) == 0:
        fn_all, en_all = normalize_flux_and_error(f_s, e_s)
        tc_all, fc_all, ec_all = clean_tess_outliers_and_gaps(t_s, fn_all, en_all)
        tr_all = compute_median_trend(tc_all, fc_all, window_days)
        fd_all = (fc_all - tr_all) + 1.0
        return tc_all, fc_all, ec_all, tr_all, fd_all

    # Step 5: Concatenate clean orbit segments back into unified time series
    t_out = np.concatenate(t_parts)
    f_norm_out = np.concatenate(fn_parts)
    e_norm_out = np.concatenate(en_parts)
    trend_out = np.concatenate(tr_parts)
    f_det_out = np.concatenate(fd_parts)

    return t_out, f_norm_out, e_norm_out, trend_out, f_det_out


# ---------------------------------------------------------------------
# NAME: Scipy Medfilt Orbit-Segment Detrender
# FORMULA: trend_seg = medfilt(flux_seg / med_seg, kernel_size=odd_clamp)
# WHAT IT DOES: Splits light curve at gaps, scales flux and error, and runs medfilt
# HOW IT HELPS: Removes downlink step jumps and normalizes orbits without bridging gaps
# QUANTITIES:
#   t            : Time array in days (NumPy 1D array of float64, d)
#   flux_raw     : Raw observed flux array (NumPy 1D array of float64, e-/s)
#   flux_err_raw : Raw flux uncertainty array (NumPy 1D array of float64, e-/s)
#   gap_days     : Gap threshold separating orbits (float64, d)
#   kernel_size  : Target median filter kernel point count (integer)
#   t_out        : Sorted and gap-split time array (NumPy 1D array, d)
#   f_norm_out   : Segment-normalized flux array (NumPy 1D array)
#   e_norm_out   : Segment-normalized uncertainty array (NumPy 1D array)
#   trend_out    : Combined per-orbit medfilt baseline curve (NumPy 1D array)
#   f_det_out    : Per-orbit detrended residual flux array (NumPy 1D array)
# ---------------------------------------------------------------------
def detrend_by_orbit_segments(t, flux_raw, flux_err_raw, gap_days=0.20, kernel_size=101):
    # Step 1: Validate length and sort arrays chronologically
    n = len(t)
    if n < 4:
        return (
            np.copy(t),
            np.copy(flux_raw),
            np.copy(flux_err_raw),
            np.ones_like(flux_raw, dtype=np.float64),
            np.copy(flux_raw)
        )

    order = np.argsort(t)
    t_s = t[order]
    f_s = flux_raw[order]
    e_s = flux_err_raw[order]

    # Step 2: Locate continuous orbit boundaries across downlink gaps exceeding gap_days
    dt = np.diff(t_s)
    gap_indices = np.where(dt > float(gap_days))[0]
    boundaries = [0]
    for g_idx in gap_indices:
        boundaries.append(int(g_idx) + 1)
    boundaries.append(n)

    t_parts = []
    fn_parts = []
    en_parts = []
    tr_parts = []
    fd_parts = []

    # Step 3: Normalize both flux and error independently per segment, then run medfilt
    for seg_i in range(len(boundaries) - 1):
        idx_a = boundaries[seg_i]
        idx_b = boundaries[seg_i + 1]
        seg_len = (idx_b - idx_a)
        if seg_len <= 0:
            continue

        t_seg = t_s[idx_a:idx_b]
        f_seg = f_s[idx_a:idx_b]
        e_seg = e_s[idx_a:idx_b]

        med_flux = float(np.median(f_seg))
        if abs(med_flux) > config.TOLERANCE_ZERO:
            fn_seg = (f_seg / med_flux)
            en_seg = (e_seg / med_flux)
        else:
            fn_seg = np.copy(f_seg)
            en_seg = np.copy(e_seg)

        if seg_len >= 4:
            if (seg_len % 2) == 0:
                max_odd = (seg_len - 1)
            else:
                max_odd = (seg_len - 2)
            req_k = int(kernel_size)
            if (req_k % 2) == 0:
                req_k = (req_k - 1)
            k_seg = min(req_k, max_odd)
            if (k_seg % 2) == 0:
                k_seg = (k_seg - 1)
            if k_seg >= 3:
                tr_seg = median_filter(fn_seg, size=k_seg, mode="nearest")
            else:
                tr_seg = np.ones_like(fn_seg, dtype=np.float64)
        else:
            tr_seg = np.ones_like(fn_seg, dtype=np.float64)

        fd_seg = (fn_seg - tr_seg) + 1.0
        t_parts.append(t_seg)
        fn_parts.append(fn_seg)
        en_parts.append(en_seg)
        tr_parts.append(tr_seg)
        fd_parts.append(fd_seg)

    # Step 4: Recombine detrended orbit segments back into unified arrays
    t_out = np.concatenate(t_parts)
    f_norm_out = np.concatenate(fn_parts)
    e_norm_out = np.concatenate(en_parts)
    trend_out = np.concatenate(tr_parts)
    f_det_out = np.concatenate(fd_parts)

    return t_out, f_norm_out, e_norm_out, trend_out, f_det_out


# ---------------------------------------------------------------------
# NAME: Orbit Boundary Timestamp Extractor
# FORMULA: gap_edges = [t[0], t[i], t[i+1], ..., t[-1]] for diff(t) > gap_days
# WHAT IT DOES: Collects start, end, and gap boundary timestamps from sorted light curves
# HOW IT HELPS: Supplies downlink boundary locations before orbit-ramp trimming
# QUANTITIES:
#   t        : Time array in days (NumPy 1D array of float64, d)
#   gap_days : Gap threshold separating continuous orbits (float64, d)
#   edges    : Sorted 1D array of boundary timestamps (NumPy 1D array of float64, d)
# ---------------------------------------------------------------------
def extract_orbit_gap_edges(t, gap_days=0.3):
    t_arr = np.asarray(t, dtype=np.float64)
    finite_mask = np.isfinite(t_arr)
    t_fin = t_arr[finite_mask]
    if len(t_fin) == 0:
        return np.array([], dtype=np.float64)

    t_s = np.sort(t_fin)
    edge_list = [float(t_s[0])]
    if len(t_s) > 1:
        dt = np.diff(t_s)
        gap_indices = np.where(dt > float(gap_days))[0]
        for g_idx in gap_indices:
            edge_list.append(float(t_s[int(g_idx)]))
            edge_list.append(float(t_s[int(g_idx) + 1]))
    edge_list.append(float(t_s[-1]))
    return np.array(edge_list, dtype=np.float64)


# ---------------------------------------------------------------------
# NAME: QLP and TESS Orbit-Gap Detrender With Ramp Trimming
# FORMULA: trim [t0+0.35, t1-0.35] when duration >= 1.2 d; medfilt per segment
# WHAT IT DOES: Splits at >0.3 d gaps, trims 0.35 d edge ramps, and detrends segments
# HOW IT HELPS: Eliminates scattered-light edge ramps and cross-gap median artifacts
# QUANTITIES:
#   t            : Observation timestamps array (NumPy 1D array of float64, d)
#   flux_raw     : Raw photometric flux array (NumPy 1D array of float64)
#   flux_err_raw : Raw photometric flux uncertainty array (NumPy 1D array of float64)
#   gap_days     : Downlink gap split threshold in days (float64, d)
#   trim_days    : Edge trim margin on segments >= min_trim_dur (float64, d)
#   min_trim_dur : Minimum segment duration requiring edge trim (float64, d)
#   kernel_size  : Target median filter kernel length (integer)
#   t_out        : Concatenated trimmed segment time array (NumPy 1D array, d)
#   f_norm_out   : Per-segment normalized flux array (NumPy 1D array)
#   e_norm_out   : Per-segment normalized error array (NumPy 1D array)
#   trend_out    : Per-segment median trend array (NumPy 1D array)
#   f_det_out    : Per-segment detrended flux array (NumPy 1D array)
# ---------------------------------------------------------------------
def detrend_tess_orbit_segments(
    t,
    flux_raw,
    flux_err_raw,
    gap_days=DETREND_GAP_DAYS,
    trim_days=DETREND_TRIM_DAYS,
    min_trim_dur=DETREND_MIN_TRIM_DUR_DAYS,
    kernel_size=DETREND_KERNEL_SIZE
):
    t_arr = np.asarray(t, dtype=np.float64)
    f_arr = np.asarray(flux_raw, dtype=np.float64)
    e_arr = np.asarray(flux_err_raw, dtype=np.float64)
    n = len(t_arr)
    if n < 4:
        return (
            np.copy(t_arr),
            np.copy(f_arr),
            np.copy(e_arr),
            np.ones_like(f_arr, dtype=np.float64),
            np.copy(f_arr)
        )

    order = np.argsort(t_arr)
    t_s = t_arr[order]
    f_s = f_arr[order]
    e_s = e_arr[order]

    dt = np.diff(t_s)
    gap_indices = np.where(dt > float(gap_days))[0]
    boundaries = [0]
    for g_idx in gap_indices:
        boundaries.append(int(g_idx) + 1)
    boundaries.append(n)

    t_parts = []
    fn_parts = []
    en_parts = []
    tr_parts = []
    fd_parts = []

    for seg_i in range(len(boundaries) - 1):
        idx_a = boundaries[seg_i]
        idx_b = boundaries[seg_i + 1]
        if (idx_b - idx_a) < 4:
            continue

        t_seg = t_s[idx_a:idx_b]
        f_seg = f_s[idx_a:idx_b]
        e_seg = e_s[idx_a:idx_b]

        seg_dur = float(t_seg[-1] - t_seg[0])
        if seg_dur >= float(min_trim_dur):
            trim_start = float(t_seg[0]) + float(trim_days)
            trim_end = float(t_seg[-1]) - float(trim_days)
            trim_mask = (t_seg >= trim_start) & (t_seg <= trim_end)
            if int(np.sum(trim_mask)) < 4:
                continue
            t_seg = t_seg[trim_mask]
            f_seg = f_seg[trim_mask]
            e_seg = e_seg[trim_mask]

        med_flux = float(np.median(f_seg))
        if abs(med_flux) > config.TOLERANCE_ZERO:
            fn_seg = (f_seg / med_flux)
            en_seg = (e_seg / med_flux)
        else:
            fn_seg = np.copy(f_seg)
            en_seg = np.copy(e_seg)

        # Clip 5-sigma upward flares without touching transit dips or re-trimming edges
        med_n = float(np.median(fn_seg))
        mad_seg = 1.4826 * float(np.median(np.abs(fn_seg - med_n)))
        if mad_seg <= config.TOLERANCE_ZERO:
            mad_seg = float(np.std(fn_seg))
        if mad_seg > config.TOLERANCE_ZERO:
            up_mask = (fn_seg <= (med_n + (5.0 * mad_seg)))
            if int(np.sum(up_mask)) >= 4:
                t_seg = t_seg[up_mask]
                fn_seg = fn_seg[up_mask]
                en_seg = en_seg[up_mask]

        seg_len = len(t_seg)
        if seg_len < 4:
            continue

        if (seg_len % 2) == 0:
            max_odd = (seg_len - 1)
        else:
            max_odd = (seg_len - 2)
        req_k = int(kernel_size)
        if (req_k % 2) == 0:
            req_k = (req_k - 1)
        k_seg = min(req_k, max_odd)
        if (k_seg % 2) == 0:
            k_seg = (k_seg - 1)
        if k_seg >= 3:
            tr_seg = median_filter(fn_seg, size=k_seg, mode="nearest")
        else:
            tr_seg = np.ones_like(fn_seg, dtype=np.float64)

        fd_seg = (fn_seg - tr_seg) + 1.0
        t_parts.append(t_seg)
        fn_parts.append(fn_seg)
        en_parts.append(en_seg)
        tr_parts.append(tr_seg)
        fd_parts.append(fd_seg)

    if len(t_parts) == 0:
        return detrend_by_orbit_segments(
            t_s,
            f_s,
            e_s,
            gap_days=float(gap_days),
            kernel_size=kernel_size
        )

    return (
        np.concatenate(t_parts),
        np.concatenate(fn_parts),
        np.concatenate(en_parts),
        np.concatenate(tr_parts),
        np.concatenate(fd_parts)
    )


# ---------------------------------------------------------------------
# NAME: Pre-BLS Edge and Gap Cadence Filter
# FORMULA: keep = within > trim_days of ends and > gap_days borders when span >= min_span_days
# WHAT IT DOES: Masks sector edge and gap-border cadences before BLS search
# HOW IT HELPS: Blocks scattered-light edge cliffs while keeping short synthetic curves intact
# QUANTITIES:
#   t             : Sorted light-curve time array (NumPy 1D array of float64, d)
#   trim_days     : Exclusion margin around sector ends and gap borders (float64, d)
#   gap_days      : Minimum time step defining a gap boundary (float64, d)
#   min_span_days : Minimum total baseline required to apply trimming (float64, d)
#   min_points    : Minimum surviving cadence count required to keep mask (int)
#   keep_mask     : Boolean mask array selecting retained cadences (NumPy bool array)
# ---------------------------------------------------------------------
def trim_pre_bls_edges_and_gaps(
    t,
    trim_days=PRE_BLS_TRIM_DAYS,
    gap_days=PRE_BLS_GAP_DAYS,
    min_span_days=PRE_BLS_MIN_SPAN_DAYS,
    min_points=None
):
    t_arr = np.asarray(t, dtype=np.float64)
    n_pts = len(t_arr)
    if min_points is None:
        safe_min_pts = int(config.MIN_POINTS_REQUIRED)
    else:
        safe_min_pts = int(min_points)

    keep_all = np.ones(n_pts, dtype=bool)
    if n_pts <= safe_min_pts or n_pts < 2:
        return keep_all

    span_days = float(t_arr[-1] - t_arr[0])
    if span_days < float(min_span_days):
        return keep_all

    trim_w = float(trim_days)
    keep = (t_arr > (float(t_arr[0]) + trim_w)) & (t_arr < (float(t_arr[-1]) - trim_w))
    dt = np.diff(t_arr)
    gap_indices = np.where(dt > float(gap_days))[0]
    for g_idx in gap_indices:
        t_left = float(t_arr[g_idx])
        t_right = float(t_arr[g_idx + 1])
        keep = keep & ((t_arr < (t_left - trim_w)) | (t_arr > (t_left + trim_w)))
        keep = keep & ((t_arr < (t_right - trim_w)) | (t_arr > (t_right + trim_w)))

    if int(np.sum(keep)) > safe_min_pts:
        return keep
    return keep_all


# ---------------------------------------------------------------------
# NAME: Gap-Proximity Epoch and Wing-Asymmetry Veto
# FORMULA: frac_near_gap > 0.50 or (max(n_left, n_right) >= 10 and min/max < 0.35)
# WHAT IT DOES: Vetoes periodic BLS detections locked to orbit boundaries or asymmetric wings
# HOW IT HELPS: Rejects QLP downlink ramp aliases as no_transit before false alerts form
# QUANTITIES:
#   t              : Working light-curve time array (NumPy 1D array of float64, d)
#   period         : Best BLS trial period in days (float64, d)
#   t0             : Best BLS mid-transit epoch (float64, d)
#   gap_edges      : Original segment boundary timestamps before trimming (NumPy 1D array, d)
#   gap_tol_days   : Proximity radius around gap edges (float64, d)
#   min_wing_pts   : Minimum point count in larger wing for symmetry test (integer)
#   min_wing_ratio : Minimum minor-to-major wing point count ratio (float64)
#   is_vetoed      : True when transit matches gap-edge or asymmetric-wing artifact (bool)
#   reason         : Diagnostic reason string ("gap_epoch_overlap", "asymmetric_phase_wing", "ok")
# ---------------------------------------------------------------------
def check_gap_artifact_vetoes(
    t,
    period,
    t0,
    gap_edges,
    gap_tol_days=GAP_VETO_TOL_DAYS,
    min_wing_pts=10,
    min_wing_ratio=WING_RATIO_MIN
):
    t_arr = np.asarray(t, dtype=np.float64)
    p_val = float(period)
    t0_val = float(t0)
    if len(t_arr) == 0 or p_val <= config.TOLERANCE_ZERO:
        return False, "ok"

    t_min = float(np.min(t_arr))
    t_max = float(np.max(t_arr))

    if gap_edges is not None and len(gap_edges) > 0:
        edges_arr = np.asarray(gap_edges, dtype=np.float64)
        k_start = int(math.ceil((t_min - t0_val) / p_val))
        k_end = int(math.floor((t_max - t0_val) / p_val))
        k_cap = min(k_end + 1, k_start + 10000)
        n_epochs = 0
        n_near_gap = 0
        for k_idx in range(k_start, k_cap):
            t_ep = t0_val + (float(k_idx) * p_val)
            if t_ep >= (t_min - 1e-9) and t_ep <= (t_max + 1e-9):
                n_epochs = (n_epochs + 1)
                min_dist = float(np.min(np.abs(edges_arr - t_ep)))
                if min_dist <= float(gap_tol_days):
                    n_near_gap = (n_near_gap + 1)

        if n_epochs > 0 and (float(n_near_gap) / float(n_epochs)) > GAP_VETO_FRAC_MAX:
            return True, "gap_epoch_overlap"

    shifted = (t_arr - t0_val) + (0.5 * p_val)
    phase_hr = (np.mod(shifted, p_val) - (0.5 * p_val)) * 24.0
    n_left = int(np.sum((phase_hr >= -4.0) & (phase_hr <= -1.0)))
    n_right = int(np.sum((phase_hr >= 1.0) & (phase_hr <= 4.0)))
    max_w = max(n_left, n_right)
    min_w = min(n_left, n_right)
    if max_w >= int(min_wing_pts):
        wing_ratio = float(min_w) / float(max_w)
        if wing_ratio < float(min_wing_ratio):
            return True, "asymmetric_phase_wing"

    return False, "ok"


# ---------------------------------------------------------------------
# NAME: Transit Ingress/Egress Box Sharpness Ratio
# FORMULA: sharpness = core_depth / max(abs(shoulder_drop), 0.5 * baseline_std, 0.0001)
# WHAT IT DOES: Computes core-to-shoulder ratio with baseline noise floor
# HOW IT HELPS: Prevents sub-day noisy pulsators from inflating sharpness scores
# QUANTITIES:
#   t         : Time array (NumPy 1D array of float64, d)
#   f_flat    : Detrended flat flux array (NumPy 1D array of float64)
#   period    : Orbital period (float64, d)
#   t0        : Transit center epoch (float64, d)
#   dur       : Transit duration (float64, d)
#   sharpness : Ratio between core depth and floored shoulder depth (float64)
#   is_box    : True if sharpness >= SHARPNESS_MIN (boolean)
# ---------------------------------------------------------------------
def calc_box_sharpness(t, f_flat, period, t0, dur):
    # Step 1: Check valid period
    if period <= config.TOLERANCE_ZERO:
        return 1.0, False

    # Step 2: Fold time around transit epoch
    transit_num = np.round((t - t0) / period)
    phase_offset = np.abs(t - (t0 + (transit_num * period)))

    # Step 3: Partition core, shoulder boundary, and out-of-transit baseline
    core_mask = (phase_offset <= (dur * 0.20))
    boundary_mask = (phase_offset > (dur * 0.20)) & (phase_offset <= (dur * 0.50))
    out_mask = (phase_offset > (dur * 0.50))

    n_core = np.sum(core_mask)
    n_bound = np.sum(boundary_mask)
    n_out = np.sum(out_mask)

    if n_core < 2 or n_bound < 2 or n_out < 4:
        return 1.0, True

    f_out = float(np.median(f_flat[out_mask]))
    baseline_std = float(np.std(f_flat))
    core_depth = (f_out - float(np.mean(f_flat[core_mask])))
    shoulder_drop = (f_out - float(np.mean(f_flat[boundary_mask])))

    # Step 4: Floor boundary denominator with baseline dispersion and safety floor
    noise_floor = (0.5 * baseline_std)
    denom = max(abs(shoulder_drop), noise_floor, 0.0001)
    sharpness = (core_depth / denom)

    if sharpness >= config.SHARPNESS_MIN:
        is_box = True
    else:
        is_box = False

    return sharpness, is_box


# ---------------------------------------------------------------------
# NAME: Transit Box Sharpness Alias Helper
# FORMULA: sharpness, is_box = calc_box_sharpness(t, f, period, t0, dur)
# WHAT IT DOES: Keeps check_box_sharpness wrapper compatible with callers
# HOW IT HELPS: Ensures all v4.0 box sharpness noise floors apply uniformly
# QUANTITIES:
#   t         : Time array (NumPy 1D array of float64, d)
#   f         : Detrended flux array (NumPy 1D array of float64)
#   period    : Orbital period (float64, d)
#   t0        : Transit center epoch (float64, d)
#   dur       : Transit duration (float64, d)
#   sharpness : Core-to-shoulder sharpness ratio (float64)
#   is_box    : True when box shape meets threshold (boolean)
# ---------------------------------------------------------------------
def check_box_sharpness(t, f, period, t0, dur):
    # Step 1: Delegate to calc_box_sharpness
    sharpness, is_box = calc_box_sharpness(t, f, period, t0, dur)
    return sharpness, is_box


# ---------------------------------------------------------------------
# NAME: Companion Physical Radius Calculator
# FORMULA: r_comp_rsun = rstar_rsun * sqrt(depth); r_comp_rjup = r_comp_rsun * 9.73116
# WHAT IT DOES: Converts transit depth and host radius into Jupiter radii
# HOW IT HELPS: Rejects stellar eclipsing binaries whose radius exceeds 2.5 R_Jup
# QUANTITIES:
#   depth       : Fractional transit depth (float64)
#   rstar_rsun  : Host star radius in solar radii (float64, solRad)
#   r_comp_rjup : Implied companion radius in Jupiter radii (float64, R_Jup)
# ---------------------------------------------------------------------
def calc_companion_radius_rjup(depth, rstar_rsun):
    # Step 1: Validate positive transit depth and stellar radius
    if depth <= config.TOLERANCE_ZERO or rstar_rsun <= config.TOLERANCE_ZERO:
        return 0.0

    # Step 2: Compute companion-to-star radius ratio and convert solar to Jupiter radii
    rjup_per_rsun = RJUP_PER_RSUN
    radius_ratio = math.sqrt(float(depth))
    r_comp_rsun = (float(rstar_rsun) * radius_ratio)
    r_comp_rjup = (r_comp_rsun * rjup_per_rsun)

    return r_comp_rjup


# ---------------------------------------------------------------------
# NAME: Phase 0.5 Secondary Eclipse SNR Detector
# FORMULA: t0_sec = t0_btjd + 0.5 * period_d; sec_snr = sec_depth / (std / sqrt(n_sec))
# WHAT IT DOES: Searches opposite orbital phase 0.5 for secondary stellar eclipses
# HOW IT HELPS: Catches equal-mass or blended eclipsing binaries missed by odd/even
# QUANTITIES:
#   t             : Time array in BTJD days (NumPy 1D array of float64, d)
#   f_flat        : Detrended flat flux array (NumPy 1D array of float64)
#   period_d      : Detected orbital period in days (float64, d)
#   t0_btjd       : Primary transit midpoint epoch in days (float64, d)
#   duration_d    : Primary transit duration in days (float64, d)
#   sec_depth     : Measured fractional flux drop at phase 0.5 (float64)
#   secondary_snr : Statistical SNR of secondary eclipse dip (float64)
# ---------------------------------------------------------------------
def calc_secondary_eclipse_snr(t, f_flat, period_d, t0_btjd, duration_d):
    # Step 1: Validate period, duration, and array length
    n = len(t)
    if n < 10 or period_d <= config.TOLERANCE_ZERO or duration_d <= config.TOLERANCE_ZERO:
        return 0.0, 0.0

    # Step 2: Center phase on phase 0.5 secondary eclipse window
    t0_sec = (t0_btjd + (0.5 * period_d))
    shifted_t = (t - t0_sec) + (0.5 * period_d)
    phase_sec = np.mod(shifted_t, period_d) - (0.5 * period_d)

    half_dur = (0.5 * duration_d)
    in_sec_mask = (np.abs(phase_sec) < half_dur)

    n_sec = int(np.sum(in_sec_mask))
    if n_sec < 4:
        return 0.0, 0.0

    # Step 3: Measure secondary eclipse depth below unity baseline
    sec_mean = float(np.mean(f_flat[in_sec_mask]))
    sec_depth = (1.0 - sec_mean)
    if sec_depth <= 0.0:
        return 0.0, 0.0

    # Step 4: Divide depth by expected error on secondary cadence bin
    tol = 0.000001
    noise_std = float(np.std(f_flat))
    expected_err = (noise_std / math.sqrt(float(n_sec)))
    if expected_err > tol:
        secondary_snr = (sec_depth / expected_err)
    else:
        secondary_snr = 0.0

    return sec_depth, secondary_snr


# ---------------------------------------------------------------------
# NAME: Photocenter Centroid Shift Significance Detector
# FORMULA: shift_px = sqrt(dc1**2 + dc2**2); centroid_sigma = shift_px / shift_err
# WHAT IT DOES: Measures photocenter pixel shift between in-transit and baseline
# HOW IT HELPS: Identifies background eclipsing binaries blending into target PSF
# QUANTITIES:
#   c1             : Column centroid array MOM_CENTR1 (NumPy 1D array or None, px)
#   c2             : Row centroid array MOM_CENTR2 (NumPy 1D array or None, px)
#   in_transit     : Boolean mask marking in-transit cadences (NumPy 1D bool array)
#   centroid_sigma : Significance of centroid offset in sigma (float64)
#   shift_px       : Euclidean pixel centroid shift during transit (float64, px)
# ---------------------------------------------------------------------
def calc_centroid_shift_sigma(c1, c2, in_transit):
    # Step 1: Validate centroid arrays exist and align with mask length
    if c1 is None or c2 is None or in_transit is None:
        return 0.0, 0.0

    if len(c1) != len(in_transit) or len(c2) != len(in_transit):
        return 0.0, 0.0

    finite_c = (~np.isnan(c1)) & (~np.isnan(c2))
    in_m = finite_c & in_transit
    oot_m = finite_c & (~in_transit)

    n_in = int(np.sum(in_m))
    n_oot = int(np.sum(oot_m))
    if n_in < 4 or n_oot < 4:
        return 0.0, 0.0

    # Step 2: Compute in-transit vs out-of-transit mean centroid coordinates
    c1_in_mean = float(np.mean(c1[in_m]))
    c1_oot_mean = float(np.mean(c1[oot_m]))
    c2_in_mean = float(np.mean(c2[in_m]))
    c2_oot_mean = float(np.mean(c2[oot_m]))

    dc1 = (c1_in_mean - c1_oot_mean)
    dc2 = (c2_in_mean - c2_oot_mean)
    shift_px = math.sqrt((dc1 * dc1) + (dc2 * dc2))

    # Step 3: Compute standard error from out-of-transit centroid scatter
    c1_oot_std = float(np.std(c1[oot_m]))
    c2_oot_std = float(np.std(c2[oot_m]))
    err_x = (c1_oot_std / math.sqrt(float(n_in)))
    err_y = (c2_oot_std / math.sqrt(float(n_in)))
    shift_err = math.sqrt((err_x * err_x) + (err_y * err_y))

    tol = 0.000001
    if shift_err > tol:
        centroid_sigma = (shift_px / shift_err)
    else:
        centroid_sigma = 0.0

    return centroid_sigma, shift_px


# ---------------------------------------------------------------------
# NAME: Vetted Monotransit and Instrumental Spike Gate
# FORMULA: err_ratio = median(err_dip) / median(err_all)
# WHAT IT DOES: Detects contiguous monotransits and rejects scattered-light spikes
# HOW IT HELPS: Blocks Camera 1 scattered-light glitches disguised as monotransits
# QUANTITIES:
#   t               : Time array in days (NumPy 1D array of float64, d)
#   f               : Detrended normalized flux array (NumPy 1D array of float64)
#   err             : Normalized uncertainty array (NumPy 1D array or None)
#   dip_depth       : Mean fractional dip depth (float64)
#   snr             : Contiguous monotransit SNR (float64)
#   is_mono         : True for clean astrophysical monotransit candidate (bool)
#   is_instrumental : True when dip shows error spike or adjacent flare (bool)
#   dip_epoch       : Center time of detected excursion in days (float64, d)
# ---------------------------------------------------------------------
def check_monotransit_vetted(t, f, err=None):
    # Step 1: Compute baseline median and robust MAD noise scale
    n = len(f)
    if n < config.MIN_POINTS_REQUIRED:
        return 0.0, 0.0, False, False, 0.0

    f_base = float(np.median(f))
    abs_dev = np.abs(f - f_base)
    f_mad = (1.4826 * float(np.median(abs_dev)))
    if f_mad <= config.TOLERANCE_ZERO:
        f_mad = float(np.std(f))

    # Step 2: Locate deepest point and inspect contiguous local dip window
    min_idx = int(np.argmin(f))
    t_center = float(t[min_idx])
    local_mask = (np.abs(t - t_center) <= 0.35)
    t_loc = t[local_mask]
    f_loc = f[local_mask]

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

    # Step 3: Check pre-dip and post-dip baseline coverage
    pre_mask = (t >= (t_center - 1.0)) & (t <= (t_center - 0.25))
    post_mask = (t >= (t_center + 0.25)) & (t <= (t_center + 1.0))
    has_brackets = (int(np.sum(pre_mask)) >= 8) and (int(np.sum(post_mask)) >= 8)

    dip_depth = 0.0
    snr = 0.0
    is_mono = False
    is_instrumental = False

    if best_run_len >= 4 and has_brackets and f_mad > config.TOLERANCE_ZERO:
        contig_flux = f_loc[best_run_start:(best_run_start + best_run_len)]
        dip_depth = (f_base - float(np.mean(contig_flux)))
        scale = (f_mad / math.sqrt(float(best_run_len)))
        if scale > config.TOLERANCE_ZERO and dip_depth > 0.0:
            snr = (dip_depth / scale)

    # Step 4: Check flux error spike and adjacent scattered-light bump
    err_ratio = 1.0
    if err is not None and len(err) == len(f):
        err_all_med = float(np.median(err))
        dip_err_mask = (np.abs(t - t_center) <= 0.15)
        if int(np.sum(dip_err_mask)) > 0 and err_all_med > config.TOLERANCE_ZERO:
            err_dip_med = float(np.median(err[dip_err_mask]))
            err_ratio = (err_dip_med / err_all_med)

    near_mask = (np.abs(t - t_center) <= 0.5)
    f_flat_std = float(np.std(f))
    if int(np.sum(near_mask)) > 0:
        max_near = float(np.max(f[near_mask]))
    else:
        max_near = 1.0
    bright_limit = (1.0 + (4.0 * f_flat_std))

    if err_ratio > 1.6 or (f_flat_std > config.TOLERANCE_ZERO and max_near > bright_limit):
        if best_run_len >= 4 or snr >= config.SDE_THRESHOLD or err_ratio > 1.6:
            is_instrumental = True

    if snr >= config.SDE_THRESHOLD and not is_instrumental:
        is_mono = True

    return dip_depth, snr, is_mono, is_instrumental, t_center


# ---------------------------------------------------------------------
# NAME: Stage D Remote Catalog Classifier
# FORMULA: if token in binary_codes -> rejected_known_binary; elif EP -> keep
# WHAT IT DOES: Maps SIMBAD otype and AAVSO VSX type into Stage D vetting labels
# HOW IT HELPS: Rejects known binaries and variables while sparing known exoplanets
# QUANTITIES:
#   decision    : Vetting Engine v4.0 candidate decision string (string)
#   simbad_type : SIMBAD object type string from TAP query (string)
#   vsx_type    : AAVSO VSX variability type string from TAP query (string)
#   out_dec     : Updated vetting decision after catalog check (string)
#   out_simbad  : Normalized SIMBAD type label string (string)
#   out_vsx     : Normalized VSX type label string (string)
# ---------------------------------------------------------------------
def apply_stage_d_catalog_vetting(decision, simbad_type, vsx_type):
    # Step 1: Normalize raw catalog strings safely
    out_dec = str(decision).strip()
    out_simbad = str(simbad_type).strip()
    out_vsx = str(vsx_type).strip()
    if len(out_simbad) == 0:
        out_simbad = "none"
    if len(out_vsx) == 0:
        out_vsx = "none"

    simbad_bin_codes = {"EB*", "AL*", "BL*", "WU*", "SB*", "EL*", "ECLBIN"}
    simbad_var_codes = {"V*", "RR*", "DS*", "BY*", "RS*", "RO*", "CE*", "MI*", "PU*", "CV*", "PULSV*", "ROTV*"}
    vsx_bin_codes = {"EA", "EB", "EW", "EC", "ED", "ESD", "E"}
    vsx_var_codes = {"BY", "RS", "ROT", "ELL", "DSCT", "GDOR", "RR", "RRAB", "RRC", "CEP", "SR", "M", "CV", "VAR"}
    ignore_tokens = {"", "NONE", "SKIPPED", "CATALOG_OFFLINE", "UNKNOWN"}

    # Step 2: Tokenize SIMBAD and VSX fields cleanly without substring collisions
    simbad_cleaned = out_simbad.replace("/", " ").replace("+", " ").replace("|", " ").replace(",", " ").replace(";", " ")
    vsx_cleaned = out_vsx.replace("/", " ").replace("+", " ").replace("|", " ").replace(",", " ").replace(";", " ")

    simbad_tokens = []
    for raw_tok in simbad_cleaned.split():
        up_tok = raw_tok.strip().upper()
        if up_tok not in ignore_tokens:
            simbad_tokens.append(up_tok)

    vsx_tokens = []
    for raw_tok in vsx_cleaned.split():
        up_tok = raw_tok.strip().upper()
        if up_tok not in ignore_tokens:
            vsx_tokens.append(up_tok)

    # Step 3: Evaluate known binary, EP exoplanet exception, and known variable classes
    is_binary = False
    is_var = False
    is_ep_planet = False

    for tok in simbad_tokens:
        if tok in simbad_bin_codes:
            is_binary = True
        elif tok in simbad_var_codes:
            is_var = True

    for tok in vsx_tokens:
        if tok == "EP":
            is_ep_planet = True
        elif tok in vsx_bin_codes:
            is_binary = True
        elif tok in vsx_var_codes:
            is_var = True

    if is_binary:
        out_dec = "rejected_known_binary"
    elif is_ep_planet:
        out_vsx = "EP (Known Exoplanet)"
    elif is_var:
        out_dec = "rejected_known_variable"

    return out_dec, out_simbad, out_vsx


# ---------------------------------------------------------------------
# NAME: Stage E1 ExoFOP Disposition Classifier
# FORMULA: known_fp -> rejected_exofop_fp; known_ctoi -> known_ctoi_match; known_toi -> rejected_alias
# WHAT IT DOES: Maps ExoFOP-TESS status strings into pipeline vetting dispositions
# HOW IT HELPS: Rejects known false positives and TOI duplicates while tagging CTOIs
# QUANTITIES:
#   decision      : Current pipeline candidate decision string (string)
#   exofop_status : Status returned by query_exofop_tess (string)
#   out_dec       : Updated vetting decision after Stage E1 check (string)
# ---------------------------------------------------------------------
def apply_exofop_vetting(decision, exofop_status):
    # Step 1: Normalize candidate decision and ExoFOP status token
    out_dec = str(decision).strip()
    exo_norm = str(exofop_status).strip().lower()

    # Step 2: Apply strict ExoFOP disposition rules
    if exo_norm == "known_fp":
        return "rejected_exofop_fp"
    if exo_norm == "known_ctoi":
        return "known_ctoi_match"
    if exo_norm == "known_toi":
        return "rejected_alias"
    return out_dec


# ---------------------------------------------------------------------
# NAME: Cross-Sector Repeatability and Monotransit Timing Checker
# FORMULA: snr = (obs_depth / mad_rms) * sqrt(n_in)
# WHAT IT DOES: Checks one extra sector for periodic repeats or a second single dip
# HOW IT HELPS: Confirms real planets across sectors and constrains long periods
# QUANTITIES:
#   t_other        : Extra-sector BTJD time array (NumPy 1D array of float64, d)
#   f_other        : Extra-sector flux array (NumPy 1D array of float64)
#   period_d       : Candidate orbital period in days (0.0 for monotransits, d)
#   t0_btjd        : Candidate reference transit epoch in BTJD (float64, d)
#   dur_d          : Transit duration in days (float64, d)
#   expected_depth : Fractional transit depth from primary sector (float64)
#   check_res      : Dictionary with status, snr, obs_depth, p_max_d, and n_in
# ---------------------------------------------------------------------
def check_periodic_repeat_in_sector(t_other, f_other, period_d, t0_btjd, dur_d, expected_depth):
    # Step 1: Validate arrays and sort chronologically
    t_arr = np.asarray(t_other, dtype=np.float64)
    f_arr = np.asarray(f_other, dtype=np.float64)
    good = np.isfinite(t_arr) & np.isfinite(f_arr)
    t_arr = t_arr[good]
    f_arr = f_arr[good]
    if len(t_arr) < 30:
        return {
            "status": "insufficient_data",
            "snr": 0.0,
            "obs_depth": 0.0,
            "p_max_d": 0.0,
            "n_in": 0
        }

    order = np.argsort(t_arr)
    t_arr = t_arr[order]
    f_arr = f_arr[order]

    # Step 2: Remove stellar trends cleanly per orbit segment when dense enough
    if len(t_arr) >= 120:
        err_stub = np.full_like(f_arr, 0.001, dtype=np.float64)
        t_arr, _, _, _, f_det = detrend_by_orbit_segments(
            t_arr, f_arr, err_stub, gap_days=0.20, kernel_size=101
        )
    else:
        f_det = normalize_flux(f_arr)

    exp_d = max(float(expected_depth), 0.0001)

    # Step 3: Search extra sector for a second isolated dip when candidate is monotransit
    if float(period_d) <= config.TOLERANCE_ZERO:
        dip2, snr2, is_mono2, _, t_second = check_monotransit_vetted(t_arr, f_det, err=None)
        min_mono_depth = max(0.35 * exp_d, 0.0002)
        dt_epochs = abs(float(t_second) - float(t0_btjd))
        if is_mono2 and snr2 >= 5.0 and dip2 >= min_mono_depth and dt_epochs > 1.0:
            p_max = round(dt_epochs, 2)
            return {
                "status": "second_dip_Pmax_" + str(p_max) + "d",
                "snr": round(float(snr2), 2),
                "obs_depth": round(float(dip2), 6),
                "p_max_d": p_max,
                "n_in": 1
            }
        return {
            "status": "no_second_dip",
            "snr": round(float(snr2), 2),
            "obs_depth": round(float(dip2), 6),
            "p_max_d": 0.0,
            "n_in": 0
        }

    # Step 4: Fold extra sector timestamps onto primary ephemeris and test dip SNR
    per = float(period_d)
    t0 = float(t0_btjd)
    dur = max(float(dur_d), 0.04)
    k_vals = np.round((t_arr - t0) / per)
    phase_off = np.abs(t_arr - (t0 + (k_vals * per)))

    half_win = max(0.6 * dur, 0.05)
    oot_sep = max(0.8 * dur, 0.08)
    in_tr = (phase_off <= half_win)
    oot_mask = (phase_off > oot_sep)
    n_in = int(np.sum(in_tr))
    n_oot = int(np.sum(oot_mask))

    if n_in < 3 or n_oot < 20:
        return {
            "status": "no_window_coverage",
            "snr": 0.0,
            "obs_depth": 0.0,
            "p_max_d": 0.0,
            "n_in": n_in
        }

    f_oot = f_det[oot_mask]
    oot_med = float(np.median(f_oot))
    mad_rms = float(1.4826 * np.median(np.abs(f_oot - oot_med)))
    floor_rms = max(float(np.std(f_oot)) * 0.25, 1e-5)
    if mad_rms < floor_rms:
        mad_rms = floor_rms

    obs_depth = oot_med - float(np.median(f_det[in_tr]))
    snr = (obs_depth / mad_rms) * float(np.sqrt(float(n_in)))
    min_req_depth = max(0.35 * exp_d, 0.0002)

    if snr >= 3.0 and obs_depth >= min_req_depth:
        return {
            "status": "repeat_confirmed",
            "snr": round(float(snr), 2),
            "obs_depth": round(float(obs_depth), 6),
            "p_max_d": 0.0,
            "n_in": n_in
        }

    return {
        "status": "non_repeating",
        "snr": round(float(snr), 2),
        "obs_depth": round(float(obs_depth), 6),
        "p_max_d": 0.0,
        "n_in": n_in
    }


# ---------------------------------------------------------------------
# NAME: Multi-Sector Aggregate Verdict Classifier
# FORMULA: periodic_repeat -> keep; periodic_miss -> rejected_non_repeating
# WHAT IT DOES: Combines extra-sector check results into Stage E2 disposition
# HOW IT HELPS: Eliminates single-sector artifacts while bounding long-period planets
# QUANTITIES:
#   decision             : Current pipeline decision string (string)
#   sector_checks        : List of dicts or status tokens from check_periodic_repeat_in_sector
#   out_dec              : Final decision string after Stage E2 vetting (string)
#   multisector_status   : Concise summary label string (string)
#   extra_sectors_count  : Number of extra sectors inspected (integer)
# ---------------------------------------------------------------------
def evaluate_multisector_candidate(decision, sector_checks):
    # Step 1: Handle empty multi-sector check list safely
    out_dec = str(decision).strip()
    if not sector_checks:
        return out_dec, "single_sector_only", 0

    n_checked = len(sector_checks)
    statuses = []
    min_pmax = 0.0

    for item in sector_checks:
        if isinstance(item, dict):
            st = str(item.get("status", "")).strip()
            pmax = float(item.get("p_max_d", 0.0))
        else:
            st = str(item).strip()
            pmax = 0.0
        statuses.append(st)
        if pmax > 0.0:
            if min_pmax <= 0.0 or pmax < min_pmax:
                min_pmax = pmax

    # Step 2: Preserve monotransit candidates and attach second-dip Pmax constraint
    if out_dec == "monotransit_candidate":
        if min_pmax > 0.0:
            p_lbl = "second_dip_Pmax_" + str(round(min_pmax, 2)) + "d"
            return out_dec, p_lbl, n_checked
        for st in statuses:
            if st.startswith("second_dip_Pmax_"):
                return out_dec, st, n_checked
        return out_dec, "monotransit_no_second_dip", n_checked

    # Step 3: Evaluate periodic candidates for confirmed repeats or missing transits
    if "repeat_confirmed" in statuses:
        return out_dec, "confirmed_repeat", n_checked
    if "non_repeating" in statuses:
        return "rejected_non_repeating", "rejected_non_repeating", n_checked
    return out_dec, "inconclusive_coverage", n_checked


# ---------------------------------------------------------------------
# NAME: Single-Transit (Monotransit) Detection
# FORMULA: snr = dip_depth / (mad_rms / sqrt(local_dip_points))
# WHAT IT DOES: Searches for localized, bracketed single transit dips
# HOW IT HELPS: Keeps 3-tuple monotransit detection API backward compatible
# QUANTITIES:
#   t         : Time array (NumPy 1D array of float64, d)
#   f         : Flux array (NumPy 1D array of float64)
#   dip_depth : Mean fractional dip depth (float64)
#   snr       : Local Signal-to-noise ratio of the isolated dip (float64)
#   is_mono   : True if single dip is clean and significant (boolean)
# ---------------------------------------------------------------------
def check_monotransit(t, f):
    # Step 1: Delegate to full vetted monotransit gate
    dip_depth, snr, is_mono, _, _ = check_monotransit_vetted(t, f, err=None)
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

    if flat_snr >= FLATNESS_SNR_MIN and asymmetry >= FLATNESS_ASYM_MIN:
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
    if delta_chi2 >= CAUSTIC_DCHI2_MIN and run_points >= CAUSTIC_RUN_POINTS_MIN:
        is_anomaly = True
    else:
        is_anomaly = False

    return delta_chi2, max_sigma, run_points, is_anomaly, residuals


# ---------------------------------------------------------------------
# NAME: Roman Transit Minimum Epoch Gate
# FORMULA: passes = (N_finite_epochs >= min_epochs)
# WHAT IT DOES: Counts finite timestamps and checks minimum epoch threshold
# HOW IT HELPS: Prevents periodic BLS runs on sparse Roman WFI skycell curves
# QUANTITIES:
#   t_arr      : Observed timestamp array (NumPy 1D array or sequence, d)
#   min_epochs : Required finite epoch count (integer, default=ROMAN_MIN_EPOCHS)
#   passes     : True when finite epoch count meets or exceeds threshold (bool)
#   n_epochs   : Count of finite timestamp entries (integer)
# ---------------------------------------------------------------------
def check_min_epoch_gate(t_arr, min_epochs=None):
    if min_epochs is None:
        req_epochs = int(ROMAN_MIN_EPOCHS)
    else:
        req_epochs = max(1, int(min_epochs))
    if t_arr is None:
        return False, 0
    arr = np.asarray(t_arr, dtype=np.float64)
    if arr.size == 0:
        return False, 0
    n_epochs = int(np.sum(np.isfinite(arr)))
    passes = (n_epochs >= req_epochs)
    return passes, n_epochs
