# =====================================================================
# FILE: microlensing_math.py
# WHAT IT IS: VBMicrolensing and emcee MCMC microlensing engine
# WHAT IT DOES: Fits blended PSPL models and detects FFP and wing anomalies
# HOW IT HELPS: Classifies live OGLE EWS and Roman microlensing events cleanly
# =====================================================================

import math
import time
import logging
import warnings
import numpy as np
import scipy.optimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import VBMicrolensing
import emcee

# Active prior, sampling, and anomaly-vetting constants
U0_MIN = 1e-4
U0_MAX = 2.5
TE_MIN_DAYS = 0.05
TE_MAX_DAYS = 500.0
T0_PAD_MIN_DAYS = 5.0
T0_PAD_SPAN_FRAC = 0.25
MIN_FIT_POINTS = 12
FS_MIN = 0.01
FB_MIN = -0.5
F_TOTAL_MIN = 0.2
ERR_FLOOR_NORM = 0.003
SEEING_CLEAN_PCT = 98.0
SEEING_CLEAN_MED_MULT = 3.0
SKY_CLEAN_PCT = 98.0
SKY_CLEAN_MED_MULT = 3.0
OUTLIER_CLIP_SIGMA = 4.0
PARALLAX_BOUND_ABS = 1.5
PARALLAX_TE_MIN_DAYS = 40.0
PARALLAX_DCHI2_MIN = 25.0
PARALLAX_DLNZ_MIN = 5.0
AUTOCORR_Z_MIN = 4.0
AUTOCORR_RCHI2_MIN = 1.3
HJD_OFFSET_DAYS = 2450000.0
EMCEE_WALKERS_MIN = 6
EMCEE_WALKERS_MAX = 32
EMCEE_BURN_FRAC = 0.30
FAST_EMCEE_WALKERS = 12
FAST_EMCEE_BURN = 120
FAST_EMCEE_STEPS = 300
FAST_EMCEE_TIME_S = 3.0
ACCURATE_EMCEE_WALKERS = 24
ACCURATE_EMCEE_BURN = 300
ACCURATE_EMCEE_STEPS = 800
ACCURATE_EMCEE_TIME_S = 12.0
DYNESTY_NLIVE_DEFAULT = 60
DYNESTY_MAXCALL_DEFAULT = 6000
DYNESTY_DLOGZ_DEFAULT = 0.5
FAST_DYNESTY_NLIVE = 60
FAST_DYNESTY_MAXCALL = 6000
FAST_DYNESTY_DLOGZ = 0.5
FAST_DYNESTY_TIME_S = 3.0
ACCURATE_DYNESTY_NLIVE = 120
ACCURATE_DYNESTY_MAXCALL = 18000
ACCURATE_DYNESTY_DLOGZ = 0.1
ACCURATE_DYNESTY_TIME_S = 12.0
BASE_WINDOW_TE_MULT = 4.0
BASE_WINDOW_MIN_DAYS = 200.0
MAD_SCALE_FACTOR = 1.4826
BASE_MAD_VAR_MAX = 2.2
SEEING_CORR_MAX = 0.30
SEEING_MED_MULT = 1.5
SEEING_ABS_MAX_PX = 8.0
SKY_MED_MULT = 2.5
CORE_HALF_TE_MULT = 1.5
CORE_HALF_MIN_DAYS = 10.0
ACTIVE_HALF_TE_MULT = 3.0
ACTIVE_HALF_MIN_DAYS = 30.0
CLUSTER_3SIG_THRESH = 3.0
CLUSTER_3SIG_MIN_LEN = 3
CLUSTER_3SIG_MAX_GAP_DAYS = 10.0
CLUSTER_45SIG_THRESH = 4.5
CLUSTER_45SIG_MIN_LEN = 2
CLUSTER_45SIG_MAX_GAP_DAYS = 5.0
CLUSTER_MIN_CHI2 = 50.0
CORE_PEAK_SIGMA_MIN = 5.0
WING_PEAK_SIGMA_MIN = 4.5
FFP_TE_MAX_DAYS = 3.0
FFP_TE_WALL_DAYS = 0.06
FFP_WALL_RCHI2_MAX = 3.0
NEG_DROP_Z_MIN = -5.0
FFP_MODEL_OBS_RATIO_MAX = 3.0
FFP_MODEL_EXTRAP_MIN = 3.0
FFP_BRACKET_TE_MULT = 3.0
FFP_BRACKET_MIN_DAYS = 0.25
FFP_DCHI2_MIN = 36.0
FFP_MAX_MAG_MIN = 1.05
FFP_PEAK_SIGMA_MIN = 5.0
FFP_POS_EPOCH_Z_MIN = 3.0
FFP_POS_EPOCHS_MIN = 2
WING_MIN_FLUX_SIGMA = 3.0

MATH_SPEC = {
    "title": "Microlensing Math Mathematical Specification",
    "flow_functions": [
        "_clean_microlensing_photometry",
        "_estimate_outer_baseline",
        "_prepare_pspl_fit_context",
        "_optimize_pspl_map",
        "_build_short_pspl_result",
        "fit_pspl_emcee",
        "fit_pspl_nested",
        "fit_pspl_parallax",
        "vb_pspl_magnification",
        "vb_pspl_parallax_magnification",
        "solve_linear_blending",
        "_finalize_pspl_fit_result",
        "classify_microlensing_event",
        "_find_qualified_anomaly_cluster",
    ],
    "flow_lines": [
        "Input light curve (t, F, σ_F, seeing, sky)",
        "  ↓",
        "_clean_microlensing_photometry()",
        "_estimate_outer_baseline()",
        "_prepare_pspl_fit_context()",
        "  ├─ [N < 12] → _build_short_pspl_result()",
        "  └─ [N ≥ 12]",
        "       ↓",
        "     _optimize_pspl_map() + error renormalization",
        "       ↓",
        "     fit_pspl_emcee() / fit_pspl_nested()",
        "       ├─ vb_pspl_magnification() → A(t)",
        "       └─ solve_linear_blending() → (F_s, F_b)",
        "       ↓",
        "     _finalize_pspl_fit_result() → (θ_best, χ²/dof)",
        "       ↓",
        "     [t_E ≥ 40 d & RA/Dec] → fit_pspl_parallax()",
        "       └─ vb_pspl_parallax_magnification()",
        "       ↓",
        "     classify_microlensing_event()",
        "       ├─ [BaseMAD>2.2 or |SeeR|>0.3] → pspl_normal",
        "       ├─ [wing cluster] → microlensing_wing_anomaly",
        "       ├─ [FFP gate] → ffp_candidate",
        "       ├─ [core cluster] → microlensing_anomaly",
        "       ├─ [Δχ²_πE ≥ 25 or z_auto ≥ 4 & χ²/dof ≥ 1.3]",
        "       │    └─ microlensing_parallax_anomaly",
        "       └─ [otherwise] → pspl_normal",
    ],
    "sections": [
        {
            "func": "_clean_microlensing_photometry",
            "purpose": "Filters non-finite points, non-positive errors, and extreme bad-seeing or bad-sky frames.",
            "equations": [
                "keep = finite(t,F,σ) ∧ (σ > 0) ∧ (F > 0)\n"
                "mask_see = (see > P₉₈) ∨ (see > 3.0·med(see))",
            ],
            "variables": [
                ("P₉₈", "px", "98th percentile seeing threshold."),
                ("med(see)", "px", "Median seeing width across valid frames."),
            ],
        },
        {
            "func": "vb_pspl_magnification",
            "purpose": "Evaluates Point-Source Point-Lens magnification via compiled VBMicrolensing.",
            "equations": [
                "u(t) = √( u₀² + ((t − t₀) / t_E)² )\n\n           u² + 2\nA(u) = ─────────────\n       u · √(u² + 4)",
            ],
            "variables": [
                ("t", "d", "Observation epoch."),
                ("t₀", "d", "Epoch of closest lens-source approach."),
                ("u₀", "R_E", "Minimum impact parameter in Einstein radii."),
                ("t_E", "d", "Einstein radius crossing timescale."),
                ("A(u)", "dimensionless", "Paczynski single-lens magnification."),
            ],
        },
        {
            "func": "vb_pspl_parallax_magnification",
            "purpose": "Evaluates annual microlensing parallax PSPL magnification using Sun ephemeris.",
            "equations": [
                "t' = t − 2450000  (when t > 2400000)\n"
                "u(t') = √( u₁(t')² + u₂(t')² )\n"
                "u_vec(t') = u_0_vec(t') + δu_Earth(t'; π_E)",
            ],
            "variables": [
                ("t'", "d", "Shifted heliocentric epoch HJD - 2450000."),
                ("π_E,N", "dimensionless", "North component of microlens parallax vector."),
                ("π_E,E", "dimensionless", "East component of microlens parallax vector."),
            ],
        },
        {
            "func": "solve_linear_blending",
            "purpose": "Solves analytical weighted normal equations for unlensed source flux and blend flux.",
            "equations": [
                "F_model(t) = F_s · A(t) + F_b",
                "            1\nw_i = ────────────────\n      max(σ_i², 1e-10)",
                "┌                  ┐ ┌     ┐   ┌            ┐\n│ Σ w·A²    Σ w·A  │ │ F_s │   │ Σ w·A·f    │\n│                  │ │     │ = │            │\n│ Σ w·A     Σ w    │ │ F_b │   │ Σ w·f      │\n└                  ┘ └     ┘   └            ┘",
            ],
            "variables": [
                ("F_s", "dimensionless", "Normalized unlensed source flux."),
                ("F_b", "dimensionless", "Normalized unresolved blend flux."),
                ("f_i", "dimensionless", "Normalized observed flux at epoch t_i."),
                ("σ_i", "dimensionless", "Normalized photometric flux uncertainty."),
            ],
        },
        {
            "func": "_optimize_pspl_map",
            "purpose": "Minimizes chi-squared via multi-start Nelder-Mead and Powell polish with 4-sigma clipping.",
            "equations": [
                "                N  ┌                      ┐2\n"
                "χ²(θ) = min     Σ  │ f_i − (F_s·A_i + F_b) │\n"
                "       F_s,F_b i=1 │          σ_i         │\n"
                "                   └                      ┘",
            ],
            "variables": [
                ("θ", "vector", "Nonlinear vector (ln u₀, ln t_E, t₀)."),
                ("χ²(θ)", "dimensionless", "Minimum chi-squared at optimal blend."),
            ],
        },
        {
            "func": "_prepare_pspl_fit_context",
            "purpose": "Normalizes baseline flux, rescales photometric errors with floor, and builds likelihood.",
            "equations": [
                "σ_new,i = k · √( σ_i² + e_min² ),  k ≥ 1.0",
                "F_base = median( F[ |t − t₀| > max(2·t_E, 5 d) ] )",
                "              N    ┌                     ┐2\n         1         │ f_i − F_model(t_i;θ) │\nln L = − ─ ·  Σ    │ ──────────────────── │\n         2   i=1   │        σ_new,i       │\n                   └                     ┘",
            ],
            "variables": [
                ("e_min", "flux", "Normalized photometric error floor (0.003)."),
                ("k", "dimensionless", "Baseline reduced chi-squared scale factor."),
                ("σ_new,i", "flux", "Renormalized photometric flux uncertainty."),
                ("F_base", "flux", "Median unmagnified outer-wing baseline flux."),
                ("ln L", "dimensionless", "Gaussian log-likelihood at optimal blend."),
            ],
        },
        {
            "func": "fit_pspl_emcee",
            "purpose": "Samples bounded priors over PSPL parameters and selects minimum-chi2 plotted curve.",
            "equations": [
                "ln p(θ | D) = ln L(θ) + ln π(θ)\nθ_best = argmin_{θ in map ∪ chain} χ²(θ)",
                "         F_s\nf_s = ─────────\n      F_s + F_b",
            ],
            "variables": [
                ("θ_best", "vector", "Minimum chi-squared sample for plotting."),
                ("f_s", "dimensionless", "Fractional source flux contribution."),
            ],
        },
        {
            "func": "fit_pspl_nested",
            "purpose": "Transforms unit-cube coordinates to physical priors and computes Bayesian evidence via dynesty.",
            "equations": [
                "θ_k = θ_k,lo + u_k · (θ_k,hi − θ_k,lo)\nu_k ∈ [0, 1]",
                "Z = ∫ L(θ) · π(θ) dθ",
            ],
            "variables": [
                ("u_k", "dimensionless", "Unit hypercube prior coordinate for parameter k."),
                ("ln Z", "dimensionless", "Marginal log-evidence from nested sampling."),
            ],
        },
        {
            "func": "fit_pspl_parallax",
            "purpose": "Fits 5D annual parallax on +u0 and -u0 branches and evaluates delta-chi2 and delta-lnZ.",
            "equations": [
                "Δχ²_πE = χ²_PSPL − χ²_(PSPL+πE)\n"
                "ΔlnZ_πE = ln Z_(PSPL+πE) − ln Z_PSPL\n"
                "π_E,N, π_E,E ∈ [−1.5, 1.5]",
            ],
            "variables": [
                ("Δχ²_πE", "dimensionless", "Chi-squared gain from annual parallax."),
                ("ΔlnZ_πE", "dimensionless", "Bayesian log-evidence gain from parallax."),
            ],
        },
        {
            "func": "classify_microlensing_event",
            "purpose": "Evaluates MAD rescaling, core/wing anomaly clusters, FFP gate, and lag-1 autocorrelation.",
            "equations": [
                "      Σ (z_i − z_bar)(z_(i+1) − z_bar)\n"
                "r₁ = ────────────────────────────────\n"
                "           Σ (z_i − z_bar)²\n\n"
                "z_auto = r₁ · √(N_win)",
                "         f_i − F_model,i\nσ_resc = ──────────────────────────\n         σ_i · max(1.0, BaseMAD)",
                "              χ²_flat − χ²_PSPL\nΔχ²_scaled = ────────────────────\n             max(1.0, BaseMAD)²",
            ],
            "variables": [
                ("r₁", "dimensionless", "Lag-1 residual autocorrelation inside 2*t_E."),
                ("z_auto", "sigma", "Autocorrelation significance statistic."),
                ("BaseMAD", "dimensionless", "Baseline standardized residual scale factor."),
                ("σ_resc", "dimensionless", "Error-rescaled residual significance."),
            ],
        },
        {
            "func": "save_posterior_corner_plot",
            "purpose": "Computes 16th/50th/84th marginal quantiles and 68%/95% 2D enclosed-mass density contours.",
            "equations": [
                "           Σ (j=1..k) h_(j)\nCDF(k) = ──────────────────── ∈ {0.68, 0.95}\n             Σ (all) h_j",
            ],
            "variables": [
                ("h_(j)", "counts", "2D histogram bin count sorted in descending order."),
            ],
        },
    ],
    "parameters": [
        ("U0_MIN", "u₀,min", "R_E", "Minimum impact parameter bound."),
        ("U0_MAX", "u₀,max", "R_E", "Maximum impact parameter bound."),
        ("TE_MIN_DAYS", "t_E,min", "d", "Minimum Einstein crossing timescale."),
        ("TE_MAX_DAYS", "t_E,max", "d", "Maximum Einstein crossing timescale."),
        ("ERR_FLOOR_NORM", "e_min", "flux", "Normalized photometric error floor."),
        ("PARALLAX_BOUND_ABS", "|π_E|_max", "dimensionless", "Uniform parallax component bound."),
        ("PARALLAX_TE_MIN_DAYS", "t_E,πE", "d", "Timescale threshold for auto parallax fit."),
        ("PARALLAX_DCHI2_MIN", "Δχ²_πE,min", "dimensionless", "Chi-squared gain threshold for parallax."),
        ("PARALLAX_DLNZ_MIN", "ΔlnZ_πE,min", "dimensionless", "Log-evidence gain threshold for parallax."),
        ("AUTOCORR_Z_MIN", "z_auto,min", "sigma", "Lag-1 residual autocorrelation threshold."),
        ("AUTOCORR_RCHI2_MIN", "χ²_ν,min", "dimensionless", "Reduced chi-squared floor for autocorrelation."),
        ("T0_PAD_MIN_DAYS", "Δt₀,min", "d", "Minimum peak-time padding beyond baseline."),
        ("T0_PAD_SPAN_FRAC", "f_span", "dimensionless", "Baseline-span fraction for t₀ prior padding."),
        ("MIN_FIT_POINTS", "N_min", "points", "Minimum valid epochs required for PSPL fit."),
        ("FS_MIN", "F_s,min", "dimensionless", "Minimum physical source flux bound."),
        ("FB_MIN", "F_b,min", "dimensionless", "Minimum physical blend flux bound."),
        ("F_TOTAL_MIN", "(F_s+F_b)_min", "dimensionless", "Minimum total baseline flux sum."),
        ("EMCEE_WALKERS_MIN", "N_walk,min", "walkers", "Minimum emcee ensemble walker count."),
        ("EMCEE_WALKERS_MAX", "N_walk,max", "walkers", "Maximum emcee ensemble walker count."),
        ("EMCEE_BURN_FRAC", "f_burn", "dimensionless", "Post-production burn-in discard fraction."),
        ("DYNESTY_NLIVE_DEFAULT", "N_live", "points", "Default dynesty live point count."),
        ("DYNESTY_MAXCALL_DEFAULT", "N_call,max", "calls", "Default dynesty likelihood evaluation limit."),
        ("DYNESTY_DLOGZ_DEFAULT", "ΔlnZ_stop", "dimensionless", "Default dynesty evidence tolerance."),
        ("MAD_SCALE_FACTOR", "k_MAD", "dimensionless", "Gaussian consistency factor for MAD."),
        ("BASE_MAD_VAR_MAX", "BaseMAD_max", "dimensionless", "Variable baseline rejection threshold."),
        ("SEEING_CORR_MAX", "|r_see|_max", "dimensionless", "Seeing-flux correlation rejection threshold."),
        ("CLUSTER_3SIG_THRESH", "σ₃", "sigma", "Residual threshold for 3-point anomaly cluster."),
        ("CLUSTER_45SIG_THRESH", "σ₄.₅", "sigma", "Residual threshold for 2-point anomaly cluster."),
        ("CLUSTER_MIN_CHI2", "χ²_anom,min", "dimensionless", "Minimum contiguous cluster chi-squared."),
        ("CORE_PEAK_SIGMA_MIN", "σ_core,min", "sigma", "Minimum core cluster peak significance."),
        ("WING_PEAK_SIGMA_MIN", "σ_wing,min", "sigma", "Minimum wing cluster peak significance."),
        ("FFP_TE_MAX_DAYS", "t_E,FFP", "d", "Maximum Einstein timescale for FFP candidates."),
        ("FFP_DCHI2_MIN", "Δχ²_FFP,min", "dimensionless", "Minimum scaled delta chi-squared for FFP."),
        ("FFP_MAX_MAG_MIN", "A_FFP,min", "dimensionless", "Minimum peak magnification for FFP."),
    ],
    "model_scope": {
        "implemented": [
            "Point-Source Point-Lens (PSPL) and annual microlensing parallax (PSPL + π_E) via VBMicrolensing.",
            "Pre-fit seeing/sky cleaning, multi-start MAP optimization, and photometric error renormalization.",
            "Exact linear flux-blending separation (F_s, F_b) per likelihood call.",
            "Fast and accurate profiles for emcee MCMC and dynesty Nested Sampling with ln(Z).",
            "Baseline MAD rescaling, lag-1 residual autocorrelation, core/wing anomaly clustering, and FFP gate.",
        ],
        "unmodeled": [
            "Full binary-lens (2L1S) or triple-lens caustic parameter inversion.",
            "Finite-source limb-darkening effects (ρ) and satellite space parallax.",
            "Orbital xallarap and Gaussian-process correlated red noise in likelihoods.",
        ],
    },
}


def _is_valid_sky_coords(ra_deg, dec_deg):
    if ra_deg is None or dec_deg is None:
        return False
    try:
        ra_v = float(ra_deg)
        dec_v = float(dec_deg)
    except Exception:
        return False
    if (not math.isfinite(ra_v)) or (not math.isfinite(dec_v)):
        return False
    if ra_v < -360.0 or ra_v > 360.0 or dec_v < -90.0 or dec_v > 90.0:
        return False
    return (abs(ra_v) > 1e-6) or (abs(dec_v) > 1e-6)


def _format_coord_str(ra_deg, dec_deg):
    ra_wrap = float(ra_deg) % 360.0
    ra_hours = ra_wrap / 15.0
    ra_cs = int(round(ra_hours * 360000.0))
    ra_cs = ra_cs % (24 * 360000)
    ra_h = ra_cs // 360000
    rem_ra = ra_cs % 360000
    ra_m = rem_ra // 6000
    ra_s = float(rem_ra % 6000) / 100.0

    dec_v = max(-90.0, min(90.0, float(dec_deg)))
    if dec_v < 0.0:
        sign_ch = "-"
    else:
        sign_ch = "+"
    dec_ds = int(round(abs(dec_v) * 36000.0))
    dec_d = dec_ds // 36000
    rem_dec = dec_ds % 36000
    dec_m = rem_dec // 600
    dec_s = float(rem_dec % 600) / 10.0

    return (
        format(ra_h, "02d")
        + ":"
        + format(ra_m, "02d")
        + ":"
        + format(ra_s, "05.2f")
        + " "
        + sign_ch
        + format(dec_d, "02d")
        + ":"
        + format(dec_m, "02d")
        + ":"
        + format(dec_s, "04.1f")
    )


def _normalize_hjd_prime(t_arr, t0, t0_par=None):
    t_np = np.asarray(t_arr, dtype=np.float64)
    t0_f = float(t0)
    med_t = 0.0
    if len(t_np) > 0:
        med_t = float(np.median(t_np))
    if abs(t0_f) > 2400000.0 or abs(med_t) > 2400000.0:
        offset = HJD_OFFSET_DAYS
    else:
        offset = 0.0
    t_prime = t_np - offset
    t0_prime = t0_f - offset
    if t0_par is not None and math.isfinite(float(t0_par)):
        t0_par_f = float(t0_par)
        if abs(t0_par_f) > 2400000.0:
            t0_par_prime = t0_par_f - HJD_OFFSET_DAYS
        else:
            t0_par_prime = t0_par_f - offset
    else:
        t0_par_prime = t0_prime
    return t_prime, t0_prime, t0_par_prime, offset


# ---------------------------------------------------------------------
# NAME: VBMicrolensing PSPL Magnification Evaluator
# FORMULA: A(t) = VBMicrolensing.PSPLLightCurve([ln(u0), ln(tE), t0], t)
# WHAT IT DOES: Evaluates Point-Source Point-Lens magnification with VBMicrolensing
# HOW IT HELPS: Computes exact Paczynski curves rapidly inside mobile MCMC walkers
# QUANTITIES:
#   t_arr : Time stamps array in days (NumPy 1D array or list, d)
#   t0    : Time of closest approach in days (float64, d)
#   u0    : Minimum impact parameter in Einstein radii (float64)
#   tE    : Einstein radius crossing time in days (float64, d)
#   a_arr : Magnification values array >= 1.0 (NumPy 1D array of float64)
# ---------------------------------------------------------------------
def vb_pspl_magnification(t_arr, t0, u0, tE):
    # Step 1: Clamp physical parameters and convert time vector to list
    safe_u0 = max(abs(float(u0)), U0_MIN)
    safe_tE = max(float(tE), TE_MIN_DAYS)
    t_list = np.asarray(t_arr, dtype=np.float64).tolist()
    if len(t_list) == 0:
        return np.array([], dtype=np.float64)

    # Step 2: Evaluate exact PSPL curve via compiled VBMicrolensing backend
    vbm = VBMicrolensing.VBMicrolensing()
    res = vbm.PSPLLightCurve([math.log(safe_u0), math.log(safe_tE), float(t0)], t_list)
    a_arr = np.asarray(res[0], dtype=np.float64)
    return a_arr


# ---------------------------------------------------------------------
# NAME: VBMicrolensing Annual Parallax Magnification Evaluator
# FORMULA: A(t) = VBMicrolensing.PSPLLightCurveParallax([u0, ln(tE), t0, piEN, piEE], t_HJD_prime)
# WHAT IT DOES: Evaluates annual microlensing parallax PSPL magnification for sky coords
# HOW IT HELPS: Models orbital Earth acceleration asymmetry on long-timescale OGLE events
# QUANTITIES:
#   t_arr   : Time stamps array in days (NumPy 1D array or list, d)
#   t0      : Epoch of closest approach in days (float64, d)
#   u0      : Signed minimum impact parameter in Einstein radii (float64)
#   tE      : Einstein radius crossing time in days (float64, d)
#   piEN    : North component of microlens parallax vector (float64)
#   piEE    : East component of microlens parallax vector (float64)
#   ra_deg  : Right ascension in degrees (float or None)
#   dec_deg : Declination in degrees (float or None)
#   t0_par  : Optional fixed parallax reference epoch (float or None)
#   a_arr   : Magnification array >= 1.0 (NumPy 1D array of float64)
# ---------------------------------------------------------------------
def vb_pspl_parallax_magnification(
    t_arr,
    t0,
    u0,
    tE,
    piEN,
    piEE,
    ra_deg,
    dec_deg,
    t0_par=None
):
    t_np = np.asarray(t_arr, dtype=np.float64)
    if len(t_np) == 0:
        return np.array([], dtype=np.float64)

    if not _is_valid_sky_coords(ra_deg, dec_deg):
        return vb_pspl_magnification(t_np, t0, abs(float(u0)), tE)

    t_prime, t0_prime, t0_par_prime, _ = _normalize_hjd_prime(t_np, t0, t0_par=t0_par)
    if float(np.max(np.abs(t_prime))) > 40000.0:
        return vb_pspl_magnification(t_np, t0, abs(float(u0)), tE)

    coord_str = _format_coord_str(ra_deg, dec_deg)
    if float(u0) < 0.0:
        u0_sign = -1.0
    else:
        u0_sign = 1.0
    safe_u0 = u0_sign * max(abs(float(u0)), U0_MIN)
    safe_tE = max(float(tE), TE_MIN_DAYS)

    try:
        vbm = VBMicrolensing.VBMicrolensing()
        vbm.parallaxsystem = 1
        vbm.SetObjectCoordinates(coord_str)
        vbm.t0_par = float(t0_par_prime)
        vbm.t0_par_fixed = 1
        res = vbm.PSPLLightCurveParallax(
            [safe_u0, math.log(safe_tE), float(t0_prime), float(piEN), float(piEE)],
            t_prime.tolist()
        )
        a_arr = np.asarray(res[0], dtype=np.float64)
        if len(a_arr) == len(t_np) and bool(np.all(np.isfinite(a_arr))):
            return a_arr
    except Exception:
        pass
    return vb_pspl_magnification(t_np, t0, abs(float(u0)), tE)


# ---------------------------------------------------------------------
# NAME: Analytical Weighted Flux-Blending Solver
# FORMULA: f_model(t) = (fs * A(t)) + fb via weighted 2x2 normal equations
# WHAT IT DOES: Computes optimal source and blend fluxes for any magnification array
# HOW IT HELPS: Eliminates blending bias from 3D emcee fits without extra walkers
# QUANTITIES:
#   flux_arr : Normalized observed flux array (NumPy 1D array of float64)
#   err_arr  : Observed flux error array (NumPy 1D array of float64)
#   amp_arr  : Model magnification array A(t) (NumPy 1D array of float64)
#   fs       : Best-fit unlensed source flux (float64)
#   fb       : Best-fit unresolved blend flux (float64)
#   ok       : True if linear fit is well-conditioned and positive (boolean)
# ---------------------------------------------------------------------
def solve_linear_blending(flux_arr, err_arr, amp_arr):
    # Step 1: Build weighted normal equation sums
    inv_var = 1.0 / np.maximum(err_arr * err_arr, 1e-10)
    s_aa = float(np.sum(inv_var * amp_arr * amp_arr))
    s_a1 = float(np.sum(inv_var * amp_arr))
    s_11 = float(np.sum(inv_var))
    s_af = float(np.sum(inv_var * amp_arr * flux_arr))
    s_1f = float(np.sum(inv_var * flux_arr))

    det = (s_aa * s_11) - (s_a1 * s_a1)
    if det <= 1e-12:
        return 1.0, 0.0, False

    # Step 2: Solve exact 2x2 system and validate physical blend bounds
    fs = ((s_af * s_11) - (s_a1 * s_1f)) / det
    fb = ((s_aa * s_1f) - (s_a1 * s_af)) / det
    if (not math.isfinite(fs)) or (not math.isfinite(fb)):
        return 1.0, 0.0, False
    if fs <= FS_MIN or fb < FB_MIN or (fs + fb) <= F_TOTAL_MIN:
        return 1.0, 0.0, False

    return float(fs), float(fb), True


def _clean_microlensing_photometry(t_arr, flux_arr, err_arr, seeing=None, sky=None):
    # Remove non-finite values, non-positive fluxes/errors, and extreme seeing/sky frames
    t_raw = np.asarray(t_arr, dtype=np.float64)
    f_raw = np.asarray(flux_arr, dtype=np.float64)
    e_raw = np.asarray(err_arr, dtype=np.float64)
    good = np.isfinite(t_raw) & np.isfinite(f_raw) & np.isfinite(e_raw) & (e_raw > 0.0) & (f_raw > 0.0)

    see_raw = None
    sky_raw = None
    if seeing is not None and len(seeing) == len(t_raw):
        see_raw = np.asarray(seeing, dtype=np.float64)
    if sky is not None and len(sky) == len(t_raw):
        sky_raw = np.asarray(sky, dtype=np.float64)

    bad_qual = np.zeros(len(t_raw), dtype=bool)
    if see_raw is not None:
        fin_see = good & np.isfinite(see_raw) & (see_raw > 0.0)
        n_see = int(np.sum(fin_see))
        if n_see >= 5:
            med_see = float(np.median(see_raw[fin_see]))
            p98_see = float(np.percentile(see_raw[fin_see], SEEING_CLEAN_PCT))
            if med_see > 0.0:
                bad_see = fin_see & ((see_raw > (SEEING_CLEAN_MED_MULT * med_see)) | (see_raw > SEEING_ABS_MAX_PX))
            else:
                bad_see = fin_see & (see_raw > SEEING_ABS_MAX_PX)
            if n_see >= 20 and p98_see > med_see:
                bad_see = bad_see | (fin_see & (see_raw > p98_see))
            bad_qual = bad_qual | bad_see

    if sky_raw is not None:
        fin_sky = good & np.isfinite(sky_raw) & (sky_raw > 0.0)
        n_sky = int(np.sum(fin_sky))
        if n_sky >= 5:
            med_sky = float(np.median(sky_raw[fin_sky]))
            p98_sky = float(np.percentile(sky_raw[fin_sky], SKY_CLEAN_PCT))
            if med_sky > 0.0:
                bad_sky = fin_sky & (sky_raw > (SKY_CLEAN_MED_MULT * med_sky))
                if n_sky >= 20 and p98_sky > med_sky:
                    bad_sky = bad_sky | (fin_sky & (sky_raw > p98_sky))
                bad_qual = bad_qual | bad_sky

    keep = good & (~bad_qual)
    if int(np.sum(keep)) < MIN_FIT_POINTS and int(np.sum(good)) >= MIN_FIT_POINTS:
        keep = good

    if int(np.sum(keep)) == 0:
        return (
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            None,
            None
        )

    t_c = t_raw[keep]
    f_c = f_raw[keep]
    e_c = e_raw[keep]
    order = np.argsort(t_c)

    t_s = t_c[order]
    f_s = f_c[order]
    e_s = e_c[order]
    see_s = None
    sky_s = None
    if see_raw is not None:
        see_s = see_raw[keep][order]
    if sky_raw is not None:
        sky_s = sky_raw[keep][order]

    return t_s, f_s, e_s, see_s, sky_s


def _estimate_outer_baseline(t_arr, flux_arr, t0_est, tE_est):
    dt_wing = np.abs(t_arr - float(t0_est))
    wing_mask = dt_wing > max(2.0 * float(tE_est), 5.0)
    if int(np.sum(wing_mask)) >= 12:
        wing_vals = flux_arr[wing_mask]
    else:
        n_pts = len(flux_arr)
        edge_n = max(4, n_pts // 10)
        wing_vals = np.concatenate([flux_arr[:edge_n], flux_arr[(n_pts - edge_n):]])

    med_w = float(np.median(wing_vals))
    mad_w = MAD_SCALE_FACTOR * float(np.median(np.abs(wing_vals - med_w)))
    if mad_w > 1e-12:
        clean_mask = np.abs(wing_vals - med_w) <= (OUTLIER_CLIP_SIGMA * mad_w)
        if int(np.sum(clean_mask)) >= 6:
            f_base = float(np.median(wing_vals[clean_mask]))
        else:
            f_base = med_w
    else:
        f_base = med_w
    if (not math.isfinite(f_base)) or f_base <= 0.0:
        f_base = 1.0
    return f_base


def _find_robust_flux_peak_time(t_s, flux_norm):
    n_pts = len(t_s)
    if n_pts < 5:
        return float(t_s[int(np.argmax(flux_norm))])
    med3 = np.empty(n_pts, dtype=np.float64)
    med3[0] = float(flux_norm[0])
    med3[n_pts - 1] = float(flux_norm[n_pts - 1])
    idx = 1
    while idx < (n_pts - 1):
        med3[idx] = float(np.median(flux_norm[(idx - 1):(idx + 2)]))
        idx = (idx + 1)
    return float(t_s[int(np.argmax(med3))])


def _evaluate_pspl_chi2_on_data(vbm, theta, t_list, flux_arr, err_arr):
    lu_val = float(theta[0])
    lt_val = float(theta[1])
    t0_val = float(theta[2])
    a_try = np.asarray(vbm.PSPLLightCurve([lu_val, lt_val, t0_val], t_list)[0], dtype=np.float64)
    fs_try, fb_try, ok_try = solve_linear_blending(flux_arr, err_arr, a_try)
    if not ok_try:
        return 1e18, 1.0, 0.0, a_try, False
    mod_try = (fs_try * a_try) + fb_try
    z_res = (flux_arr - mod_try) / err_arr
    chi2_val = float(np.sum(z_res * z_res))
    if not math.isfinite(chi2_val):
        return 1e18, 1.0, 0.0, a_try, False
    return chi2_val, fs_try, fb_try, mod_try, True


def _optimize_pspl_map(context):
    t_s = context["t_s"]
    flux_norm = context["flux_norm"]
    err_norm = context["err_norm"]
    vbm = context["vbm"]
    t_list = context["t_list"]
    lu_lo = context["lu_lo"]
    lu_hi = context["lu_hi"]
    lt_lo = context["lt_lo"]
    lt_hi = context["lt_hi"]
    t0_lo = context["t0_lo"]
    t0_hi = context["t0_hi"]
    t0_guess = context["t0_guess"]
    u0_guess = context["u0_guess"]
    tE_guess = context["tE_guess"]
    t0_peak = context.get("t0_peak", _find_robust_flux_peak_time(t_s, flux_norm))

    def _bound_penalty(theta):
        pen = 0.0
        lu_v = float(theta[0])
        lt_v = float(theta[1])
        t0_v = float(theta[2])
        if lu_v < lu_lo:
            pen = pen + ((lu_lo - lu_v) ** 2) * 1e6 + 1e6
        elif lu_v > lu_hi:
            pen = pen + ((lu_v - lu_hi) ** 2) * 1e6 + 1e6
        if lt_v < lt_lo:
            pen = pen + ((lt_lo - lt_v) ** 2) * 1e6 + 1e6
        elif lt_v > lt_hi:
            pen = pen + ((lt_v - lt_hi) ** 2) * 1e6 + 1e6
        if t0_v < t0_lo:
            pen = pen + ((t0_lo - t0_v) ** 2) * 1e4 + 1e6
        elif t0_v > t0_hi:
            pen = pen + ((t0_v - t0_hi) ** 2) * 1e4 + 1e6
        return pen

    def _make_obj(t_sub_list, f_sub, e_sub):
        def obj_fn(theta):
            pen = _bound_penalty(theta)
            if pen > 0.0:
                return 1e12 + pen
            chi2_v, _, _, _, ok_v = _evaluate_pspl_chi2_on_data(vbm, theta, t_sub_list, f_sub, e_sub)
            if not ok_v:
                return 1e12
            return chi2_v
        return obj_fn

    def _clip_theta(theta):
        return np.array([
            min(max(float(theta[0]), lu_lo + 1e-4), lu_hi - 1e-4),
            min(max(float(theta[1]), lt_lo + 1e-4), lt_hi - 1e-4),
            min(max(float(theta[2]), t0_lo + 1e-4), t0_hi - 1e-4)
        ], dtype=np.float64)

    seed_specs = [
        (u0_guess, tE_guess, t0_guess),
        (u0_guess, tE_guess, t0_peak),
        (min(max(u0_guess * 0.20, 0.008), 0.045), min(max(tE_guess * 1.8, 30.0), 250.0), t0_peak),
        (0.12, min(max(tE_guess * 2.5, 55.0), 300.0), t0_peak),
        (min(max(u0_guess * 1.6, 0.45), 1.35), max(tE_guess * 0.5, 2.0), t0_peak),
        (0.20, 12.0, t0_peak),
        (0.15, 1.5, t0_peak),
    ]
    if abs(t0_peak - t0_guess) > max(1.0, 0.25 * tE_guess):
        seed_specs.append((0.15, 35.0, t0_guess))

    seeds = []
    for u0_s, te_s, t0_s in seed_specs:
        seeds.append(_clip_theta([
            math.log(max(u0_s, U0_MIN)),
            math.log(max(te_s, TE_MIN_DAYS)),
            float(t0_s)
        ]))

    obj_all = _make_obj(t_list, flux_norm, err_norm)
    best_coarse_theta = seeds[0]
    best_coarse_chi2 = obj_all(best_coarse_theta)
    second_theta = None
    second_chi2 = 1e30

    for seed_th in seeds:
        try:
            res_nm = scipy.optimize.minimize(
                obj_all,
                seed_th,
                method="Nelder-Mead",
                options={"maxiter": 180, "xatol": 1e-3, "fatol": 0.2}
            )
            cand_th = _clip_theta(res_nm.x)
            cand_chi2 = float(obj_all(cand_th))
        except Exception:
            cand_th = seed_th
            cand_chi2 = float(obj_all(cand_th))
        if cand_chi2 < best_coarse_chi2:
            second_theta = best_coarse_theta
            second_chi2 = best_coarse_chi2
            best_coarse_theta = cand_th
            best_coarse_chi2 = cand_chi2
        elif cand_chi2 < second_chi2:
            second_theta = cand_th
            second_chi2 = cand_chi2

    # Polish on all clean frames
    theta_all = best_coarse_theta
    chi2_all = best_coarse_chi2
    start_polishes = [best_coarse_theta]
    if second_theta is not None:
        start_polishes.append(second_theta)
    for st_th in start_polishes:
        try:
            res_pw = scipy.optimize.minimize(
                obj_all,
                st_th,
                method="Powell",
                options={"maxiter": 120, "xtol": 1e-4, "ftol": 0.05}
            )
            pol_th = _clip_theta(res_pw.x)
            pol_chi2 = float(obj_all(pol_th))
            if pol_chi2 < chi2_all:
                theta_all = pol_th
                chi2_all = pol_chi2
        except Exception:
            pass

    # Iterative 4-sigma outlier clip so sharp caustic spikes do not bias PSPL parameters
    _, _, _, mod_all, ok_all = _evaluate_pspl_chi2_on_data(vbm, theta_all, t_list, flux_norm, err_norm)
    theta_best = theta_all
    if ok_all:
        z_all = (flux_norm - mod_all) / err_norm
        mad_z = max(1.0, MAD_SCALE_FACTOR * float(np.median(np.abs(z_all - float(np.median(z_all))))))
        clip_mask = np.abs(z_all) <= (OUTLIER_CLIP_SIGMA * mad_z)
        n_clipped = int(np.sum(~clip_mask))
        if n_clipped > 0 and int(np.sum(clip_mask)) >= max(MIN_FIT_POINTS, int(0.75 * len(t_s))):
            max_out_sig = float(np.max(np.abs(z_all[~clip_mask]) / mad_z))
            if n_clipped >= 2 or max_out_sig >= 4.5:
                t_clip_list = t_s[clip_mask].tolist()
                f_clip = flux_norm[clip_mask]
                e_clip = err_norm[clip_mask]
                obj_clip = _make_obj(t_clip_list, f_clip, e_clip)
                theta_clip = theta_all
                chi2_clip = float(obj_clip(theta_clip))
                try:
                    res_clip_nm = scipy.optimize.minimize(
                        obj_clip,
                        theta_all,
                        method="Nelder-Mead",
                        options={"maxiter": 140, "xatol": 1e-3, "fatol": 0.1}
                    )
                    c_th = _clip_theta(res_clip_nm.x)
                    res_clip_pw = scipy.optimize.minimize(
                        obj_clip,
                        c_th,
                        method="Powell",
                        options={"maxiter": 100, "xtol": 1e-4, "ftol": 0.05}
                    )
                    p_th = _clip_theta(res_clip_pw.x)
                    p_chi2 = float(obj_clip(p_th))
                    if p_chi2 < chi2_clip:
                        theta_clip = p_th
                except Exception:
                    pass
                theta_best = theta_clip

    # Evaluate final chi2 on all clean frames
    chi2_final, fs_final, fb_final, mod_final, ok_final = _evaluate_pspl_chi2_on_data(
        vbm, theta_best, t_list, flux_norm, err_norm
    )
    if not ok_final:
        theta_best = theta_all
        chi2_final, fs_final, fb_final, mod_final, ok_final = _evaluate_pspl_chi2_on_data(
            vbm, theta_best, t_list, flux_norm, err_norm
        )

    return {
        "theta": theta_best,
        "u0": math.exp(float(theta_best[0])),
        "tE": math.exp(float(theta_best[1])),
        "t0": float(theta_best[2]),
        "fs": float(fs_final),
        "fb": float(fb_final),
        "chi2": float(chi2_final),
        "log_like": -0.5 * float(chi2_final),
        "model": mod_final,
        "n_seeds": len(seeds),
    }


def _contiguous_sigma_runs(flag_mask, resid_sigma, err_norm, flux_norm, model_arr):
    max_run = 0
    cur_run = 0
    best_chi2 = 0.0
    cur_chi2 = 0.0
    best_max_sig = 0.0
    cur_max_sig = 0.0

    for idx in range(len(flag_mask)):
        if flag_mask[idx]:
            cur_run = (cur_run + 1)
            sig_val = abs(float(resid_sigma[idx]))
            diff_val = (float(flux_norm[idx]) - float(model_arr[idx])) / max(float(err_norm[idx]), 1e-6)
            cur_chi2 = cur_chi2 + (diff_val * diff_val)
            if sig_val > cur_max_sig:
                cur_max_sig = sig_val
            if cur_run > max_run:
                max_run = cur_run
                best_chi2 = cur_chi2
                best_max_sig = cur_max_sig
            elif cur_run == max_run and cur_chi2 > best_chi2:
                best_chi2 = cur_chi2
                best_max_sig = cur_max_sig
        else:
            cur_run = 0
            cur_chi2 = 0.0
            cur_max_sig = 0.0

    if max_run == 0:
        return 0, 0.0, 0.0
    return max_run, best_chi2, best_max_sig


def _prepare_pspl_fit_context(
    t_arr,
    flux_arr,
    err_arr,
    t0_init=None,
    u0_init=None,
    tE_init=None,
    seeing=None,
    sky=None
):
    # Step 1: Clean non-finite points, bad seeing/sky frames, and sort chronologically
    t_raw = np.asarray(t_arr, dtype=np.float64)
    f_raw = np.asarray(flux_arr, dtype=np.float64)
    e_raw = np.asarray(err_arr, dtype=np.float64)

    t_s, f_s, e_s, see_sorted, sky_sorted = _clean_microlensing_photometry(
        t_raw,
        f_raw,
        e_raw,
        seeing=seeing,
        sky=sky
    )

    if len(t_s) < MIN_FIT_POINTS:
        ones = np.ones_like(t_raw, dtype=np.float64)
        see_raw = None
        sky_raw = None
        if seeing is not None and len(seeing) == len(t_raw):
            see_raw = np.asarray(seeing, dtype=np.float64)
        if sky is not None and len(sky) == len(t_raw):
            sky_raw = np.asarray(sky, dtype=np.float64)
        return {
            "too_short": True,
            "t_raw": t_raw,
            "f_raw": f_raw,
            "e_raw": e_raw,
            "see_raw": see_raw,
            "sky_raw": sky_raw,
            "ones": ones
        }

    # Step 2: Estimate coarse peak geometry and normalize outer wing baseline to 1.0
    t_min = float(t_s[0])
    t_max = float(t_s[-1])
    t_span = max(t_max - t_min, 1.0)
    t0_peak = _find_robust_flux_peak_time(t_s, f_s)
    if t0_init is not None and math.isfinite(float(t0_init)):
        t0_guess = float(t0_init)
    else:
        t0_guess = t0_peak

    if tE_init is not None and float(tE_init) > 0.05:
        tE_guess = min(max(float(tE_init), 0.1), 400.0)
    else:
        tE_guess = min(max(0.12 * t_span, 0.8), 25.0)

    f_base = _estimate_outer_baseline(t_s, f_s, t0_peak, tE_guess)
    flux_norm = f_s / f_base
    err_raw_norm = e_s / f_base
    err_floored = np.sqrt((err_raw_norm * err_raw_norm) + (ERR_FLOOR_NORM * ERR_FLOOR_NORM))

    if u0_init is not None and 1e-4 <= float(u0_init) <= 2.0:
        u0_guess = float(u0_init)
    else:
        a_peak = max(float(np.max(flux_norm)), 1.05)
        u0_guess = min(max(1.0 / math.sqrt(max(a_peak * a_peak - 1.0, 0.1)), 0.01), 1.2)

    # Step 3: Refine initial tE scale with quick coarse grid scan on data peak and guess
    vbm = VBMicrolensing.VBMicrolensing()
    t_list = t_s.tolist()
    best_chi2_init = 1e30
    te_grid = (0.8, 1.8, 10.0, 35.0, 90.0, tE_guess)
    t0_grid = [t0_peak]
    if abs(t0_guess - t0_peak) > 0.5:
        t0_grid.append(t0_guess)
    for t0_cand in t0_grid:
        for te_cand in te_grid:
            if 0.05 <= te_cand <= 450.0:
                a_cand = np.asarray(
                    vbm.PSPLLightCurve([math.log(u0_guess), math.log(te_cand), t0_cand], t_list)[0],
                    dtype=np.float64
                )
                fs_c, fb_c, ok_c = solve_linear_blending(flux_norm, err_floored, a_cand)
                if ok_c:
                    mod_c = (fs_c * a_cand) + fb_c
                    chi2_c = float(np.sum(((flux_norm - mod_c) / err_floored) ** 2))
                    if chi2_c < best_chi2_init:
                        best_chi2_init = chi2_c
                        tE_guess = te_cand
                        t0_guess = t0_cand

    t0_lo = t_min - max(T0_PAD_MIN_DAYS, T0_PAD_SPAN_FRAC * t_span)
    t0_hi = t_max + max(T0_PAD_MIN_DAYS, T0_PAD_SPAN_FRAC * t_span)
    lu_lo = math.log(U0_MIN)
    lu_hi = math.log(U0_MAX)
    lt_lo = math.log(TE_MIN_DAYS)
    lt_hi = math.log(TE_MAX_DAYS)

    # Step 4: Run deterministic multi-start MAP optimizer on floored errors
    init_ctx = {
        "t_s": t_s,
        "flux_norm": flux_norm,
        "err_norm": err_floored,
        "t0_guess": t0_guess,
        "u0_guess": u0_guess,
        "tE_guess": tE_guess,
        "t0_peak": t0_peak,
        "t0_lo": t0_lo,
        "t0_hi": t0_hi,
        "lu_lo": lu_lo,
        "lu_hi": lu_hi,
        "lt_lo": lt_lo,
        "lt_hi": lt_hi,
        "vbm": vbm,
        "t_list": t_list,
    }
    init_map = _optimize_pspl_map(init_ctx)
    t0_map = float(init_map["t0"])
    tE_map = float(init_map["tE"])
    mod_map = np.asarray(init_map["model"], dtype=np.float64)

    # Step 5: Compute baseline reduced chi-squared and rescale errors: sigma_new = k * sqrt(sigma^2 + e_min^2)
    z_floor = (flux_norm - mod_map) / err_floored
    dt_abs = np.abs(t_s - t0_map)
    base_mask = dt_abs > max(2.5 * tE_map, 15.0)
    err_scale_k = 1.0
    if int(np.sum(base_mask)) >= 20:
        z_sub = z_floor[base_mask]
        med_zb = float(np.median(z_sub))
        mad_zb = max(1.0, MAD_SCALE_FACTOR * float(np.median(np.abs(z_sub - med_zb))))
        clean_zb = z_sub[np.abs(z_sub - med_zb) <= (OUTLIER_CLIP_SIGMA * mad_zb)]
        if len(clean_zb) >= 12:
            rchi2_base = float(np.sum(clean_zb * clean_zb)) / float(max(len(clean_zb) - 2, 1))
        else:
            rchi2_base = float(np.sum(z_sub * z_sub)) / float(max(len(z_sub) - 2, 1))
        err_scale_k = max(1.0, math.sqrt(max(rchi2_base, 0.0)))
    else:
        med_zf = float(np.median(z_floor))
        mad_zf = max(1.0, MAD_SCALE_FACTOR * float(np.median(np.abs(z_floor - med_zf))))
        clean_zf = z_floor[np.abs(z_floor - med_zf) <= (OUTLIER_CLIP_SIGMA * mad_zf)]
        if len(clean_zf) >= 8:
            rchi2_all = float(np.sum(clean_zf * clean_zf)) / float(max(len(clean_zf) - 5, 1))
            err_scale_k = max(1.0, math.sqrt(max(rchi2_all, 0.0)))

    err_norm = err_scale_k * err_floored

    # Step 6: Polish MAP solution using renormalized uncertainties and build final log-likelihood
    ctx = {
        "too_short": False,
        "t_s": t_s,
        "flux_norm": flux_norm,
        "err_norm": err_norm,
        "err_raw_norm": err_raw_norm,
        "err_scale_k": float(err_scale_k),
        "f_base": float(f_base),
        "see_sorted": see_sorted,
        "sky_sorted": sky_sorted,
        "t0_guess": float(init_map["t0"]),
        "u0_guess": float(init_map["u0"]),
        "tE_guess": float(init_map["tE"]),
        "t0_peak": t0_peak,
        "t0_lo": t0_lo,
        "t0_hi": t0_hi,
        "lu_lo": lu_lo,
        "lu_hi": lu_hi,
        "lt_lo": lt_lo,
        "lt_hi": lt_hi,
        "vbm": vbm,
        "t_list": t_list,
    }
    final_map = _optimize_pspl_map(ctx)
    ctx["map_res"] = final_map
    ctx["t0_guess"] = float(final_map["t0"])
    ctx["u0_guess"] = float(final_map["u0"])
    ctx["tE_guess"] = float(final_map["tE"])

    def log_likelihood(theta):
        lu_val = float(theta[0])
        lt_val = float(theta[1])
        t0_val = float(theta[2])
        if (not math.isfinite(lu_val)) or (not math.isfinite(lt_val)) or (not math.isfinite(t0_val)):
            return -np.inf
        a_try = np.asarray(vbm.PSPLLightCurve([lu_val, lt_val, t0_val], t_list)[0], dtype=np.float64)
        if len(a_try) != len(flux_norm) or (not bool(np.all(np.isfinite(a_try)))):
            return -np.inf
        fs_try, fb_try, ok_try = solve_linear_blending(flux_norm, err_norm, a_try)
        if not ok_try:
            return -np.inf
        mod_try = (fs_try * a_try) + fb_try
        z_res = (flux_norm - mod_try) / err_norm
        chi2_val = float(np.sum(z_res * z_res))
        if not math.isfinite(chi2_val):
            return -np.inf
        return -0.5 * chi2_val

    ctx["log_likelihood"] = log_likelihood
    return ctx


def _build_short_pspl_result(ctx, sampler_used):
    return {
        "t0_days": 0.0,
        "u0": 1.0,
        "tE_days": 10.0,
        "t0_err": 5.0,
        "u0_err": 0.5,
        "tE_err": 5.0,
        "t0_median": 0.0,
        "u0_median": 1.0,
        "tE_median": 10.0,
        "fs": 1.0,
        "fb": 0.0,
        "fs_frac": 1.0,
        "err_scale_k": 1.0,
        "chi2_best": 0.0,
        "dof": 1,
        "reduced_chi2": 0.0,
        "pspl_model": ctx["ones"],
        "t_sorted": ctx["t_raw"],
        "flux_norm": ctx["f_raw"],
        "err_norm": ctx["e_raw"],
        "seeing_sorted": ctx["see_raw"],
        "sky_sorted": ctx["sky_raw"],
        "resid_sigma": np.zeros_like(ctx["t_raw"], dtype=np.float64),
        "chi2_pspl": 0.0,
        "chi2_flat": 0.0,
        "delta_chi2_vs_flat": 0.0,
        "max_mag": 1.0,
        "sampler_used": str(sampler_used),
        "acceptance_fraction": None,
        "converged": False,
        "fit_profile": "fast",
        "parallax_active": False,
        "delta_chi2_parallax": 0.0,
        "delta_logz_parallax": None,
        "piEN": 0.0,
        "piEE": 0.0,
        "u0_sign": 1.0,
        "logz": None,
        "logz_err": None,
        "posterior_samples": np.empty((0, 4), dtype=np.float64),
        "posterior_labels": ["t0 (d)", "tE (d)", "u0", "fs"]
    }


def _compute_split_rhat(chain_3d):
    arr = np.asarray(chain_3d, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] < 8 or arr.shape[1] < 2:
        return 1.0
    n_steps = int(arr.shape[0])
    half = n_steps // 2
    if half < 4:
        return 1.0
    c1 = arr[:half, :, :]
    c2 = arr[(n_steps - half):, :, :]
    split = np.concatenate([c1, c2], axis=1)
    m_chains = float(split.shape[1])
    n_len = float(split.shape[0])
    max_rhat = 1.0
    ndim = int(split.shape[2])
    d_idx = 0
    while d_idx < ndim:
        sub = split[:, :, d_idx]
        means = np.mean(sub, axis=0)
        vars_in = np.var(sub, axis=0, ddof=1)
        w_var = float(np.mean(vars_in))
        b_var = float(n_len * np.var(means, ddof=1))
        if w_var > 1e-14:
            var_hat = (((n_len - 1.0) / n_len) * w_var) + ((1.0 / n_len) * b_var)
            rhat = math.sqrt(max(var_hat / w_var, 1.0))
            if rhat > max_rhat:
                max_rhat = rhat
        d_idx = (d_idx + 1)
    return max_rhat


def _resolve_fit_profile_params(
    fit_profile,
    sampler_kind,
    nwalkers=None,
    nburn=None,
    nsteps=None,
    nlive=None,
    maxcall=None,
    dlogz=None,
    time_limit_s=None
):
    prof = str(fit_profile or "fast").strip().lower()
    if prof not in ("fast", "accurate"):
        prof = "fast"
    if sampler_kind == "nested":
        if prof == "accurate":
            def_nlive = ACCURATE_DYNESTY_NLIVE
            def_maxcall = ACCURATE_DYNESTY_MAXCALL
            def_dlogz = ACCURATE_DYNESTY_DLOGZ
            def_limit = ACCURATE_DYNESTY_TIME_S
        else:
            def_nlive = FAST_DYNESTY_NLIVE
            def_maxcall = FAST_DYNESTY_MAXCALL
            def_dlogz = FAST_DYNESTY_DLOGZ
            def_limit = FAST_DYNESTY_TIME_S
        use_nlive = def_nlive
        if nlive is not None:
            use_nlive = int(nlive)
        use_maxcall = def_maxcall
        if maxcall is not None:
            use_maxcall = int(maxcall)
        use_dlogz = def_dlogz
        if dlogz is not None:
            use_dlogz = float(dlogz)
        use_limit = def_limit
        if time_limit_s is not None:
            use_limit = float(time_limit_s)
        return {
            "fit_profile": prof,
            "nlive": max(20, min(use_nlive, 500)),
            "maxcall": max(200, min(use_maxcall, 50000)),
            "dlogz": max(0.01, use_dlogz),
            "time_limit_s": max(1.0, use_limit)
        }

    if prof == "accurate":
        def_w = ACCURATE_EMCEE_WALKERS
        def_b = ACCURATE_EMCEE_BURN
        def_s = ACCURATE_EMCEE_STEPS
        def_limit = ACCURATE_EMCEE_TIME_S
    else:
        def_w = FAST_EMCEE_WALKERS
        def_b = FAST_EMCEE_BURN
        def_s = FAST_EMCEE_STEPS
        def_limit = FAST_EMCEE_TIME_S

    use_w = def_w
    if nwalkers is not None:
        use_w = int(nwalkers)
    use_b = def_b
    if nburn is not None:
        use_b = int(nburn)
    use_s = def_s
    if nsteps is not None:
        use_s = int(nsteps)
    use_limit = def_limit
    if time_limit_s is not None:
        use_limit = float(time_limit_s)

    return {
        "fit_profile": prof,
        "nwalkers": max(EMCEE_WALKERS_MIN, min(use_w, EMCEE_WALKERS_MAX)),
        "nburn": max(8, min(use_b, 500)),
        "nsteps": max(12, min(use_s, 1200)),
        "time_limit_s": max(1.0, use_limit)
    }


def _finalize_pspl_fit_result(
    ctx,
    flat_chain,
    sampler_used,
    logz=None,
    logz_err=None,
    chain_best_theta=None,
    chain_best_logl=None,
    acceptance_fraction=None,
    converged=True,
    fit_profile="fast"
):
    # Step 1: Compute posterior medians/percentiles for uncertainties AND select min-chi2 sample for plotting
    t_s = ctx["t_s"]
    flux_norm = ctx["flux_norm"]
    err_norm = ctx["err_norm"]
    vbm = ctx["vbm"]
    t_list = ctx["t_list"]
    err_scale_k = float(ctx.get("err_scale_k", 1.0))
    posterior_labels = ["t0 (d)", "tE (d)", "u0", "fs"]

    map_res = ctx.get("map_res")
    best_theta = None
    best_logl = -1e30
    if isinstance(map_res, dict) and map_res.get("theta") is not None:
        best_theta = np.asarray(map_res["theta"], dtype=np.float64)
        best_logl = float(map_res.get("log_like", -1e30))

    sample_rows = []
    if flat_chain is not None and len(flat_chain) > 0:
        chain_arr = np.asarray(flat_chain, dtype=np.float64)
        med_theta = np.median(chain_arr, axis=0)
        u0_samples = np.exp(chain_arr[:, 0])
        te_samples = np.exp(chain_arr[:, 1])
        t0_samples = chain_arr[:, 2]

        u0_q16, u0_q50, u0_q84 = np.percentile(u0_samples, [16.0, 50.0, 84.0])
        te_q16, te_q50, te_q84 = np.percentile(te_samples, [16.0, 50.0, 84.0])
        t0_q16, t0_q50, t0_q84 = np.percentile(t0_samples, [16.0, 50.0, 84.0])
        u0_err = max(0.5 * (float(u0_q84) - float(u0_q16)), 1e-5)
        tE_err = max(0.5 * (float(te_q84) - float(te_q16)), 0.01)
        t0_err = max(0.5 * (float(t0_q84) - float(t0_q16)), 1e-4)
        u0_med = float(u0_q50)
        tE_med = float(te_q50)
        t0_med = float(t0_q50)

        if chain_best_theta is not None and chain_best_logl is not None and math.isfinite(float(chain_best_logl)):
            if float(chain_best_logl) > best_logl:
                best_logl = float(chain_best_logl)
                best_theta = np.asarray(chain_best_theta, dtype=np.float64)

        n_chain = int(chain_arr.shape[0])
        sub_n = min(400, n_chain)
        idx_arr = np.linspace(0, n_chain - 1, sub_n, dtype=int)
        for s_idx in idx_arr:
            lu_s = float(chain_arr[s_idx, 0])
            lt_s = float(chain_arr[s_idx, 1])
            t0_s = float(chain_arr[s_idx, 2])
            chi2_s, fs_s, fb_s, _, ok_s = _evaluate_pspl_chi2_on_data(
                vbm, [lu_s, lt_s, t0_s], t_list, flux_norm, err_norm
            )
            if ok_s:
                logl_s = -0.5 * chi2_s
                if logl_s > best_logl:
                    best_logl = logl_s
                    best_theta = np.array([lu_s, lt_s, t0_s], dtype=np.float64)
                denom_s = fs_s + fb_s
                if math.isfinite(denom_s) and abs(denom_s) > 1e-6:
                    fs_frac_s = float(fs_s / denom_s)
                    if math.isfinite(fs_frac_s):
                        sample_rows.append([t0_s, math.exp(lt_s), math.exp(lu_s), fs_frac_s])

        if best_theta is None:
            best_theta = np.asarray(med_theta, dtype=np.float64)
    else:
        u0_med = ctx["u0_guess"]
        tE_med = ctx["tE_guess"]
        t0_med = ctx["t0_guess"]
        u0_err = max(0.2 * u0_med, 0.01)
        tE_err = max(0.2 * tE_med, 0.05)
        t0_err = max(0.1 * tE_med, 0.05)
        if best_theta is None:
            best_theta = np.array([math.log(u0_med), math.log(tE_med), t0_med], dtype=np.float64)

    u0_best = math.exp(float(best_theta[0]))
    tE_best = math.exp(float(best_theta[1]))
    t0_best = float(best_theta[2])

    # Step 2: Evaluate plotted PSPL model and residuals strictly at minimum-chi2 sample theta_best
    a_best = vb_pspl_magnification(t_s, t0_best, u0_best, tE_best)
    fs_best, fb_best, ok_best = solve_linear_blending(flux_norm, err_norm, a_best)
    if not ok_best:
        fs_best = 1.0
        fb_best = 0.0
    pspl_model = (fs_best * a_best) + fb_best
    denom_best = fs_best + fb_best
    if abs(denom_best) > 1e-6:
        fs_frac_best = float(fs_best / denom_best)
    else:
        fs_frac_best = 1.0

    if len(sample_rows) > 0:
        posterior_samples = np.asarray(sample_rows, dtype=np.float64)
    else:
        posterior_samples = np.empty((0, 4), dtype=np.float64)

    resid_sigma = (flux_norm - pspl_model) / err_norm
    chi2_pspl = float(np.sum(resid_sigma * resid_sigma))
    dof_val = max(int(len(t_s)) - 5, 1)
    reduced_chi2 = chi2_pspl / float(dof_val)
    flat_med = float(np.median(flux_norm))
    z_flat = (flux_norm - flat_med) / err_norm
    chi2_flat = float(np.sum(z_flat * z_flat))
    delta_chi2_vs_flat = max(0.0, chi2_flat - chi2_pspl)
    max_mag = float(np.max(flux_norm))
    a_max_model = float(np.max(pspl_model))
    a_peak_u0 = float(vb_pspl_magnification(np.array([t0_best], dtype=np.float64), t0_best, u0_best, tE_best)[0])
    peak_model_t0 = (fs_best * a_peak_u0) + fb_best
    if math.isfinite(peak_model_t0) and peak_model_t0 > a_max_model:
        a_max_model = peak_model_t0

    logz_out = None
    if logz is not None and math.isfinite(float(logz)):
        logz_out = round(float(logz), 4)
    logz_err_out = None
    if logz_err is not None and math.isfinite(float(logz_err)):
        logz_err_out = round(float(logz_err), 4)

    acc_out = None
    if acceptance_fraction is not None and math.isfinite(float(acceptance_fraction)):
        acc_out = round(float(acceptance_fraction), 4)

    return {
        "t0_days": round(float(t0_best), 6),
        "u0": round(float(u0_best), 6),
        "tE_days": round(float(tE_best), 4),
        "t0_err": round(float(t0_err), 6),
        "u0_err": round(float(u0_err), 6),
        "tE_err": round(float(tE_err), 4),
        "t0_median": round(float(t0_med), 6),
        "u0_median": round(float(u0_med), 6),
        "tE_median": round(float(tE_med), 4),
        "fs": round(float(fs_best), 4),
        "fb": round(float(fb_best), 4),
        "fs_frac": round(float(fs_frac_best), 4),
        "err_scale_k": round(float(err_scale_k), 4),
        "chi2_best": round(float(chi2_pspl), 2),
        "dof": int(dof_val),
        "reduced_chi2": round(float(reduced_chi2), 4),
        "t_sorted": t_s,
        "flux_norm": flux_norm,
        "err_norm": err_norm,
        "seeing_sorted": ctx["see_sorted"],
        "sky_sorted": ctx["sky_sorted"],
        "pspl_model": pspl_model,
        "resid_sigma": resid_sigma,
        "chi2_pspl": round(chi2_pspl, 2),
        "chi2_flat": round(chi2_flat, 2),
        "delta_chi2_vs_flat": round(delta_chi2_vs_flat, 2),
        "max_mag": round(max_mag, 4),
        "a_max_model": round(float(a_max_model), 4),
        "sampler_used": str(sampler_used),
        "acceptance_fraction": acc_out,
        "converged": bool(converged),
        "fit_profile": str(fit_profile),
        "parallax_active": False,
        "delta_chi2_parallax": 0.0,
        "delta_logz_parallax": None,
        "piEN": 0.0,
        "piEE": 0.0,
        "u0_sign": 1.0,
        "logz": logz_out,
        "logz_err": logz_err_out,
        "posterior_samples": posterior_samples,
        "posterior_labels": posterior_labels
    }


# ---------------------------------------------------------------------
# NAME: Mobile-Bounded emcee + VBMicrolensing PSPL Fitter
# FORMULA: ln_P = -0.5 * sum(((f_norm - (fs*A + fb)) / err_new)^2)
# WHAT IT DOES: Runs pre-fit MAP optimizer and bounded emcee walkers over PSPL parameters
# HOW IT HELPS: Fits accurate minimum-chi2 curves with calibrated uncertainties
# QUANTITIES:
#   t_arr        : Time stamps in days (NumPy 1D array of float64, d)
#   flux_arr     : Observed relative flux array (NumPy 1D array of float64)
#   err_arr      : Relative flux error array (NumPy 1D array of float64)
#   t0_init      : Optional prior peak time guess in days (float or None)
#   u0_init      : Optional prior impact parameter guess (float or None)
#   tE_init      : Optional prior Einstein time guess in days (float or None)
#   nwalkers     : Optional number of emcee walkers override (int or None)
#   nburn        : Optional burn-in steps per walker override (int or None)
#   nsteps       : Optional production MCMC steps per walker override (int or None)
#   time_limit_s : Optional hard wall-clock limit in seconds (float or None, s)
#   fit_profile  : Sampling budget profile ("fast" or "accurate")
#   ra_deg       : Optional target right ascension in degrees (float or None)
#   dec_deg      : Optional target declination in degrees (float or None)
#   fit_parallax : Optional override to force/skip parallax fit (bool or None)
#   fit_result   : Dictionary of minimum-chi2 model, posteriors, and diagnostics
# ---------------------------------------------------------------------
def fit_pspl_emcee(
    t_arr,
    flux_arr,
    err_arr,
    t0_init=None,
    u0_init=None,
    tE_init=None,
    nwalkers=None,
    nburn=None,
    nsteps=None,
    time_limit_s=None,
    seed=42,
    seeing=None,
    sky=None,
    fit_profile="fast",
    ra_deg=None,
    dec_deg=None,
    fit_parallax=None
):
    # Step 1: Prepare clean data, MAP pre-fit, error renormalization, and log-likelihood
    ctx = _prepare_pspl_fit_context(
        t_arr,
        flux_arr,
        err_arr,
        t0_init=t0_init,
        u0_init=u0_init,
        tE_init=tE_init,
        seeing=seeing,
        sky=sky
    )
    if ctx.get("too_short", False):
        return _build_short_pspl_result(ctx, "emcee")

    # Step 2: Configure fast or accurate emcee profile and run bounded walkers
    prof_cfg = _resolve_fit_profile_params(
        fit_profile,
        "emcee",
        nwalkers=nwalkers,
        nburn=nburn,
        nsteps=nsteps,
        time_limit_s=time_limit_s
    )
    safe_walkers = prof_cfg["nwalkers"]
    safe_burn = prof_cfg["nburn"]
    safe_steps = prof_cfg["nsteps"]
    safe_limit = prof_cfg["time_limit_s"]
    t_start_wall = time.time()
    t_burn_deadline = t_start_wall + (0.45 * safe_limit)
    t_deadline = t_start_wall + safe_limit

    lu_lo = ctx["lu_lo"]
    lu_hi = ctx["lu_hi"]
    lt_lo = ctx["lt_lo"]
    lt_hi = ctx["lt_hi"]
    t0_lo = ctx["t0_lo"]
    t0_hi = ctx["t0_hi"]
    log_like = ctx["log_likelihood"]

    def log_prob(theta):
        if theta is None or len(theta) != 3:
            return -np.inf
        lu_val = float(theta[0])
        lt_val = float(theta[1])
        t0_val = float(theta[2])
        if (not math.isfinite(lu_val)) or (not math.isfinite(lt_val)) or (not math.isfinite(t0_val)):
            return -np.inf
        if lu_val < lu_lo or lu_val > lu_hi:
            return -np.inf
        if lt_val < lt_lo or lt_val > lt_hi:
            return -np.inf
        if t0_val < t0_lo or t0_val > t0_hi:
            return -np.inf
        val = float(log_like(theta))
        if not math.isfinite(val):
            return -np.inf
        return val

    u0_guess = ctx["u0_guess"]
    tE_guess = ctx["tE_guess"]
    t0_guess = ctx["t0_guess"]

    pad_lu = min(0.005, 0.05 * max(lu_hi - lu_lo, 0.0))
    pad_lt = min(0.005, 0.05 * max(lt_hi - lt_lo, 0.0))
    pad_t0 = min(0.005, 0.05 * max(t0_hi - t0_lo, 0.0))

    def _clip_p0_row(row_vec):
        return np.array([
            float(np.clip(row_vec[0], lu_lo + pad_lu, lu_hi - pad_lu)),
            float(np.clip(row_vec[1], lt_lo + pad_lt, lt_hi - pad_lt)),
            float(np.clip(row_vec[2], t0_lo + pad_t0, t0_hi - pad_t0))
        ], dtype=np.float64)

    center = _clip_p0_row([math.log(max(u0_guess, 1e-12)), math.log(max(tE_guess, 1e-12)), t0_guess])
    center_lp = float(log_prob(center))
    if not math.isfinite(center_lp):
        best_fb_lp = -np.inf
        best_fb_center = None
        for lu_c in np.linspace(lu_lo + pad_lu, lu_hi - pad_lu, 5):
            for lt_c in np.linspace(lt_lo + pad_lt, lt_hi - pad_lt, 5):
                for t0_c in (float(center[2]), 0.5 * (t0_lo + t0_hi)):
                    cand_c = _clip_p0_row([lu_c, lt_c, t0_c])
                    cand_lp = float(log_prob(cand_c))
                    if math.isfinite(cand_lp) and cand_lp > best_fb_lp:
                        best_fb_lp = cand_lp
                        best_fb_center = cand_c
        if best_fb_center is not None:
            center = best_fb_center
            center_lp = best_fb_lp

    if not math.isfinite(center_lp):
        return _finalize_pspl_fit_result(
            ctx,
            None,
            "emcee",
            logz=None,
            logz_err=None,
            chain_best_theta=None,
            chain_best_logl=None,
            acceptance_fraction=0.0,
            converged=False,
            fit_profile=prof_cfg["fit_profile"]
        )

    rng = np.random.RandomState(int(seed))
    jitter_scales = np.array([0.04, 0.06, max(0.03 * tE_guess, 0.03)], dtype=np.float64)
    p0 = np.empty((safe_walkers, 3), dtype=np.float64)
    w_i = 0
    while w_i < safe_walkers:
        chosen = center
        shrink = 1.0
        attempt_i = 0
        while attempt_i < 12:
            raw_step = rng.normal(0.0, 1.0, 3) * jitter_scales * shrink
            cand_w = _clip_p0_row(center + raw_step)
            if math.isfinite(float(log_prob(cand_w))):
                chosen = cand_w
                break
            shrink = shrink * 0.5
            attempt_i = attempt_i + 1
        p0[w_i, :] = chosen
        w_i = w_i + 1

    sampler = emcee.EnsembleSampler(safe_walkers, 3, log_prob)
    burn_done = 0
    burn_chunk = 30
    state = p0
    while burn_done < safe_burn:
        if time.time() > t_burn_deadline and burn_done >= 15:
            break
        n_b = min(burn_chunk, safe_burn - burn_done)
        state = sampler.run_mcmc(state, n_b, progress=False)
        burn_done = burn_done + n_b
    sampler.reset()

    chunk_size = 25
    steps_done = 0
    while steps_done < safe_steps:
        if time.time() > t_deadline and steps_done >= min(20, safe_steps):
            break
        n_run = min(chunk_size, safe_steps - steps_done)
        state = sampler.run_mcmc(state, n_run, progress=False)
        steps_done = steps_done + n_run

    # Step 3: Discard initial 30% burn-in steps when 20+ steps exist and identify MAP sample
    raw_chain = sampler.get_chain(flat=False)
    raw_logp = sampler.get_log_prob(flat=False)
    n_prod_steps = int(raw_chain.shape[0])
    if n_prod_steps >= 20:
        discard_n = int(EMCEE_BURN_FRAC * float(n_prod_steps))
        kept_chain = raw_chain[discard_n:, :, :]
        kept_logp = raw_logp[discard_n:, :]
    else:
        kept_chain = raw_chain
        kept_logp = raw_logp
    flat_chain = kept_chain.reshape((-1, 3))
    flat_logp = kept_logp.reshape((-1,))

    chain_best_theta = None
    chain_best_logl = None
    if len(flat_logp) > 0:
        best_idx = int(np.argmax(flat_logp))
        if math.isfinite(float(flat_logp[best_idx])):
            chain_best_theta = flat_chain[best_idx]
            chain_best_logl = float(flat_logp[best_idx])

    acc_frac = float(np.mean(sampler.acceptance_fraction))
    if not math.isfinite(acc_frac):
        acc_frac = 0.0
    max_rhat = _compute_split_rhat(kept_chain)
    is_converged = (
        (steps_done >= min(safe_steps, 40))
        and (0.08 <= acc_frac <= 0.85)
        and (max_rhat <= 1.25)
    )

    res = _finalize_pspl_fit_result(
        ctx,
        flat_chain,
        "emcee",
        logz=None,
        logz_err=None,
        chain_best_theta=chain_best_theta,
        chain_best_logl=chain_best_logl,
        acceptance_fraction=acc_frac,
        converged=is_converged,
        fit_profile=prof_cfg["fit_profile"]
    )

    should_par = False
    if fit_parallax is True:
        should_par = _is_valid_sky_coords(ra_deg, dec_deg)
    elif fit_parallax is None:
        if res["tE_days"] >= PARALLAX_TE_MIN_DAYS and _is_valid_sky_coords(ra_deg, dec_deg):
            should_par = True

    if should_par:
        res = fit_pspl_parallax(
            t_arr,
            flux_arr,
            err_arr,
            ra_deg=ra_deg,
            dec_deg=dec_deg,
            static_fit=res,
            ml_sampler="emcee",
            fit_profile=prof_cfg["fit_profile"],
            seed=seed,
            seeing=seeing,
            sky=sky
        )

    return res


# ---------------------------------------------------------------------
# NAME: Mobile-Bounded dynesty + VBMicrolensing Nested PSPL Fitter
# FORMULA: u in [0,1]^3 -> (ln(u0), ln(tE), t0); ln(Z) via NestedSampler
# WHAT IT DOES: Runs dynesty nested sampling over VBMicrolensing PSPL parameters
# HOW IT HELPS: Computes Bayesian evidence ln(Z) and equal-weight posteriors
# QUANTITIES:
#   t_arr        : Time stamps in days (NumPy 1D array of float64, d)
#   flux_arr     : Observed relative flux array (NumPy 1D array of float64)
#   err_arr      : Relative flux error array (NumPy 1D array of float64)
#   t0_init      : Optional prior peak time guess in days (float or None)
#   u0_init      : Optional prior impact parameter guess (float or None)
#   tE_init      : Optional prior Einstein time guess in days (float or None)
#   nlive        : Optional dynesty live points override (int or None)
#   maxcall      : Optional maximum likelihood evaluations override (int or None)
#   dlogz        : Optional stopping log-evidence tolerance override (float or None)
#   time_limit_s : Optional hard wall-clock limit passed to emcee fallback (float or None)
#   fit_profile  : Sampling budget profile ("fast" or "accurate")
#   ra_deg       : Optional target right ascension in degrees (float or None)
#   dec_deg      : Optional target declination in degrees (float or None)
#   fit_parallax : Optional override to force/skip parallax fit (bool or None)
#   fit_result   : Dictionary matching fit_pspl_emcee with sampler_used and logz
# ---------------------------------------------------------------------
def fit_pspl_nested(
    t_arr,
    flux_arr,
    err_arr,
    t0_init=None,
    u0_init=None,
    tE_init=None,
    nlive=None,
    maxcall=None,
    dlogz=None,
    time_limit_s=None,
    seed=42,
    seeing=None,
    sky=None,
    fit_profile="fast",
    ra_deg=None,
    dec_deg=None,
    fit_parallax=None
):
    prof_cfg = _resolve_fit_profile_params(
        fit_profile,
        "nested",
        nlive=nlive,
        maxcall=maxcall,
        dlogz=dlogz,
        time_limit_s=time_limit_s
    )

    # Step 1: Import dynesty lazily and fall back to emcee if unavailable
    try:
        import dynesty
    except ImportError:
        warn_msg = "Warning: dynesty package is missing; falling back to fit_pspl_emcee()."
        warnings.warn(warn_msg, RuntimeWarning)
        logging.getLogger("xworlds.microlensing_math").warning(warn_msg)
        return fit_pspl_emcee(
            t_arr,
            flux_arr,
            err_arr,
            t0_init=t0_init,
            u0_init=u0_init,
            tE_init=tE_init,
            time_limit_s=prof_cfg["time_limit_s"],
            seed=seed,
            seeing=seeing,
            sky=sky,
            fit_profile=prof_cfg["fit_profile"],
            ra_deg=ra_deg,
            dec_deg=dec_deg,
            fit_parallax=fit_parallax
        )

    # Step 2: Prepare shared context, prior transform, and log-likelihood
    ctx = _prepare_pspl_fit_context(
        t_arr,
        flux_arr,
        err_arr,
        t0_init=t0_init,
        u0_init=u0_init,
        tE_init=tE_init,
        seeing=seeing,
        sky=sky
    )
    if ctx.get("too_short", False):
        return _build_short_pspl_result(ctx, "nested")

    lu_lo = ctx["lu_lo"]
    lu_hi = ctx["lu_hi"]
    lt_lo = ctx["lt_lo"]
    lt_hi = ctx["lt_hi"]
    t0_lo = ctx["t0_lo"]
    t0_hi = ctx["t0_hi"]
    log_like = ctx["log_likelihood"]

    def ptform(u):
        p_lu = lu_lo + (float(u[0]) * (lu_hi - lu_lo))
        p_lt = lt_lo + (float(u[1]) * (lt_hi - lt_lo))
        p_t0 = t0_lo + (float(u[2]) * (t0_hi - t0_lo))
        return np.array([p_lu, p_lt, p_t0], dtype=np.float64)

    # Step 3: Run dynesty NestedSampler under profile live-point and call bounds
    safe_nlive = prof_cfg["nlive"]
    safe_maxcall = prof_cfg["maxcall"]
    safe_dlogz = prof_cfg["dlogz"]

    try:
        rstate = np.random.default_rng(int(seed))
        sampler = dynesty.NestedSampler(
            log_like,
            ptform,
            ndim=3,
            nlive=safe_nlive,
            bound="multi",
            sample="auto",
            rstate=rstate
        )
        sampler.run_nested(dlogz=safe_dlogz, maxcall=safe_maxcall, print_progress=False)
        res = sampler.results
        if hasattr(res, "samples_equal"):
            eq_samples = res.samples_equal()
        else:
            eq_samples = dynesty.utils.resample_equal(res.samples, res.importance_weights())
        logz_val = float(res.logz[-1])
        logz_err_val = float(res.logzerr[-1])
        if eq_samples is None or len(eq_samples) == 0 or (not math.isfinite(logz_val)):
            raise RuntimeError("Empty nested sampling posterior or non-finite logz")
        best_ns_idx = int(np.argmax(res.logl))
        chain_best_theta = res.samples[best_ns_idx]
        chain_best_logl = float(res.logl[best_ns_idx])
        total_calls = int(np.sum(res.ncall))
        is_converged = bool(total_calls < safe_maxcall)
    except Exception as exc:
        warn_msg = "Warning: dynesty nested run failed (" + str(exc) + "); falling back to emcee."
        warnings.warn(warn_msg, RuntimeWarning)
        logging.getLogger("xworlds.microlensing_math").warning(warn_msg)
        return fit_pspl_emcee(
            t_arr,
            flux_arr,
            err_arr,
            t0_init=t0_init,
            u0_init=u0_init,
            tE_init=tE_init,
            time_limit_s=prof_cfg["time_limit_s"],
            seed=seed,
            seeing=seeing,
            sky=sky,
            fit_profile=prof_cfg["fit_profile"],
            ra_deg=ra_deg,
            dec_deg=dec_deg,
            fit_parallax=fit_parallax
        )

    out_res = _finalize_pspl_fit_result(
        ctx,
        eq_samples,
        "nested",
        logz=logz_val,
        logz_err=logz_err_val,
        chain_best_theta=chain_best_theta,
        chain_best_logl=chain_best_logl,
        acceptance_fraction=None,
        converged=is_converged,
        fit_profile=prof_cfg["fit_profile"]
    )

    should_par = False
    if fit_parallax is True:
        should_par = _is_valid_sky_coords(ra_deg, dec_deg)
    elif fit_parallax is None:
        if out_res["tE_days"] >= PARALLAX_TE_MIN_DAYS and _is_valid_sky_coords(ra_deg, dec_deg):
            should_par = True

    if should_par:
        out_res = fit_pspl_parallax(
            t_arr,
            flux_arr,
            err_arr,
            ra_deg=ra_deg,
            dec_deg=dec_deg,
            static_fit=out_res,
            ml_sampler="nested",
            fit_profile=prof_cfg["fit_profile"],
            seed=seed,
            seeing=seeing,
            sky=sky
        )

    return out_res


# ---------------------------------------------------------------------
# NAME: Annual Microlensing Parallax 5D Fitter
# FORMULA: theta = (ln|u0|, ln(tE), t0, piEN, piEE), piE in [-1.5, 1.5]
# WHAT IT DOES: Tests +u0 and -u0 parallax branches and computes delta_chi2 and delta_lnZ
# HOW IT HELPS: Captures asymmetric long-timescale Earth-motion distortions accurately
# QUANTITIES:
#   t_arr       : Time stamps in days (NumPy 1D array of float64, d)
#   flux_arr    : Observed relative flux array (NumPy 1D array of float64)
#   err_arr     : Relative flux error array (NumPy 1D array of float64)
#   ra_deg      : Target right ascension in degrees (float or None)
#   dec_deg     : Target declination in degrees (float or None)
#   static_fit  : Optional precomputed static PSPL fit dictionary (dict or None)
#   ml_sampler  : Sampler name ("emcee" or "nested")
#   fit_profile : Sampling budget profile ("fast" or "accurate")
#   fit_result  : Fit dictionary with parallax model, static overlay, and delta_chi2
# ---------------------------------------------------------------------
def fit_pspl_parallax(
    t_arr,
    flux_arr,
    err_arr,
    ra_deg=None,
    dec_deg=None,
    static_fit=None,
    ml_sampler="emcee",
    fit_profile="fast",
    seed=42,
    seeing=None,
    sky=None
):
    clean_sampler = str(ml_sampler or "emcee").strip().lower()
    if clean_sampler not in ("emcee", "nested"):
        clean_sampler = "emcee"
    clean_profile = str(fit_profile or "fast").strip().lower()
    if clean_profile not in ("fast", "accurate"):
        clean_profile = "fast"

    if static_fit is None:
        if clean_sampler == "nested":
            base_fit = fit_pspl_nested(
                t_arr,
                flux_arr,
                err_arr,
                seed=seed,
                seeing=seeing,
                sky=sky,
                fit_profile=clean_profile,
                fit_parallax=False
            )
        else:
            base_fit = fit_pspl_emcee(
                t_arr,
                flux_arr,
                err_arr,
                seed=seed,
                seeing=seeing,
                sky=sky,
                fit_profile=clean_profile,
                fit_parallax=False
            )
    else:
        base_fit = dict(static_fit)

    if (not _is_valid_sky_coords(ra_deg, dec_deg)) or len(base_fit.get("t_sorted", [])) < MIN_FIT_POINTS:
        base_fit["parallax_active"] = False
        base_fit["delta_chi2_parallax"] = 0.0
        base_fit["delta_logz_parallax"] = None
        base_fit["piEN"] = 0.0
        base_fit["piEE"] = 0.0
        base_fit["u0_sign"] = 1.0
        return base_fit

    t_s = np.asarray(base_fit["t_sorted"], dtype=np.float64)
    flux_norm = np.asarray(base_fit["flux_norm"], dtype=np.float64)
    err_norm = np.asarray(base_fit["err_norm"], dtype=np.float64)

    t0_st_orig = float(base_fit["t0_days"])
    u0_st = max(abs(float(base_fit["u0"])), U0_MIN)
    tE_st = max(float(base_fit["tE_days"]), TE_MIN_DAYS)

    t_prime, t0_st_prime, t0_par_prime, time_offset = _normalize_hjd_prime(t_s, t0_st_orig)
    if float(np.max(np.abs(t_prime))) > 40000.0:
        base_fit["parallax_active"] = False
        base_fit["delta_chi2_parallax"] = 0.0
        base_fit["delta_logz_parallax"] = None
        return base_fit

    t_prime_list = t_prime.tolist()
    t_min_p = float(t_prime[0])
    t_max_p = float(t_prime[-1])
    t_span_p = max(t_max_p - t_min_p, 1.0)
    t0_lo = t_min_p - max(T0_PAD_MIN_DAYS, T0_PAD_SPAN_FRAC * t_span_p)
    t0_hi = t_max_p + max(T0_PAD_MIN_DAYS, T0_PAD_SPAN_FRAC * t_span_p)
    lu_lo = math.log(U0_MIN)
    lu_hi = math.log(U0_MAX)
    lt_lo = math.log(TE_MIN_DAYS)
    lt_hi = math.log(TE_MAX_DAYS)
    pie_lo = -PARALLAX_BOUND_ABS
    pie_hi = PARALLAX_BOUND_ABS

    coord_str = _format_coord_str(ra_deg, dec_deg)
    vbm = VBMicrolensing.VBMicrolensing()
    vbm.parallaxsystem = 1
    vbm.SetObjectCoordinates(coord_str)
    vbm.t0_par = float(t0_par_prime)
    vbm.t0_par_fixed = 1

    def _eval_par_chi2(theta5, u0_sign):
        lu_v = float(theta5[0])
        lt_v = float(theta5[1])
        t0_v = float(theta5[2])
        pin_v = float(theta5[3])
        pie_v = float(theta5[4])
        u0_signed = float(u0_sign) * math.exp(lu_v)
        a_try = np.asarray(
            vbm.PSPLLightCurveParallax([u0_signed, lt_v, t0_v, pin_v, pie_v], t_prime_list)[0],
            dtype=np.float64
        )
        if len(a_try) != len(flux_norm) or (not bool(np.all(np.isfinite(a_try)))):
            return 1e18, 1.0, 0.0, a_try, False
        fs_t, fb_t, ok_t = solve_linear_blending(flux_norm, err_norm, a_try)
        if not ok_t:
            return 1e18, 1.0, 0.0, a_try, False
        mod_t = (fs_t * a_try) + fb_t
        z_r = (flux_norm - mod_t) / err_norm
        chi2_v = float(np.sum(z_r * z_r))
        if not math.isfinite(chi2_v):
            return 1e18, 1.0, 0.0, a_try, False
        return chi2_v, fs_t, fb_t, mod_t, True

    def _clip_theta5(theta5):
        return np.array([
            min(max(float(theta5[0]), lu_lo + 1e-4), lu_hi - 1e-4),
            min(max(float(theta5[1]), lt_lo + 1e-4), lt_hi - 1e-4),
            min(max(float(theta5[2]), t0_lo + 1e-4), t0_hi - 1e-4),
            min(max(float(theta5[3]), pie_lo + 1e-4), pie_hi - 1e-4),
            min(max(float(theta5[4]), pie_lo + 1e-4), pie_hi - 1e-4)
        ], dtype=np.float64)

    def _make_par_obj(u0_sign):
        def obj_fn(theta5):
            pen = 0.0
            if theta5[0] < lu_lo:
                pen = pen + ((lu_lo - theta5[0]) ** 2) * 1e6 + 1e6
            elif theta5[0] > lu_hi:
                pen = pen + ((theta5[0] - lu_hi) ** 2) * 1e6 + 1e6
            if theta5[1] < lt_lo:
                pen = pen + ((lt_lo - theta5[1]) ** 2) * 1e6 + 1e6
            elif theta5[1] > lt_hi:
                pen = pen + ((theta5[1] - lt_hi) ** 2) * 1e6 + 1e6
            if theta5[2] < t0_lo:
                pen = pen + ((t0_lo - theta5[2]) ** 2) * 1e4 + 1e6
            elif theta5[2] > t0_hi:
                pen = pen + ((theta5[2] - t0_hi) ** 2) * 1e4 + 1e6
            if theta5[3] < pie_lo:
                pen = pen + ((pie_lo - theta5[3]) ** 2) * 1e6 + 1e6
            elif theta5[3] > pie_hi:
                pen = pen + ((theta5[3] - pie_hi) ** 2) * 1e6 + 1e6
            if theta5[4] < pie_lo:
                pen = pen + ((pie_lo - theta5[4]) ** 2) * 1e6 + 1e6
            elif theta5[4] > pie_hi:
                pen = pen + ((theta5[4] - pie_hi) ** 2) * 1e6 + 1e6
            if pen > 0.0:
                return 1e12 + pen
            c2, _, _, _, ok_c = _eval_par_chi2(theta5, u0_sign)
            if not ok_c:
                return 1e12
            return c2
        return obj_fn

    lu_st = math.log(u0_st)
    lt_st = math.log(tE_st)
    pi_seeds = (
        (0.0, 0.0),
        (0.25, 0.25),
        (-0.25, -0.25),
        (0.35, -0.35),
        (-0.35, 0.35),
    )

    best_branch_sign = 1.0
    best_map_theta5 = _clip_theta5([lu_st, lt_st, t0_st_prime, 0.0, 0.0])
    best_map_chi2 = 1e30

    for u0_sign in (1.0, -1.0):
        obj_b = _make_par_obj(u0_sign)
        b_th = _clip_theta5([lu_st, lt_st, t0_st_prime, 0.0, 0.0])
        b_chi2 = float(obj_b(b_th))
        for pin_s, pie_s in pi_seeds:
            s_th = _clip_theta5([lu_st, lt_st, t0_st_prime, pin_s, pie_s])
            try:
                r_nm = scipy.optimize.minimize(
                    obj_b,
                    s_th,
                    method="Nelder-Mead",
                    options={"maxiter": 160, "xatol": 1e-3, "fatol": 0.2}
                )
                c_th = _clip_theta5(r_nm.x)
                c_c2 = float(obj_b(c_th))
                if c_c2 < b_chi2:
                    b_th = c_th
                    b_chi2 = c_c2
            except Exception:
                pass
        try:
            r_pw = scipy.optimize.minimize(
                obj_b,
                b_th,
                method="Powell",
                options={"maxiter": 140, "xtol": 1e-4, "ftol": 0.05}
            )
            p_th = _clip_theta5(r_pw.x)
            p_c2 = float(obj_b(p_th))
            if p_c2 < b_chi2:
                b_th = p_th
                b_chi2 = p_c2
        except Exception:
            pass
        if b_chi2 < best_map_chi2:
            best_map_chi2 = b_chi2
            best_map_theta5 = b_th
            best_branch_sign = u0_sign

    def par_log_like(theta5):
        if theta5 is None or len(theta5) != 5:
            return -np.inf
        for k_t in range(5):
            if not math.isfinite(float(theta5[k_t])):
                return -np.inf
        c2, _, _, _, ok_c = _eval_par_chi2(theta5, best_branch_sign)
        if not ok_c:
            return -np.inf
        val = -0.5 * float(c2)
        if not math.isfinite(val):
            return -np.inf
        return val

    def par_log_prob(theta5):
        if theta5 is None or len(theta5) != 5:
            return -np.inf
        for k_t in range(5):
            if not math.isfinite(float(theta5[k_t])):
                return -np.inf
        if theta5[0] < lu_lo or theta5[0] > lu_hi:
            return -np.inf
        if theta5[1] < lt_lo or theta5[1] > lt_hi:
            return -np.inf
        if theta5[2] < t0_lo or theta5[2] > t0_hi:
            return -np.inf
        if theta5[3] < pie_lo or theta5[3] > pie_hi:
            return -np.inf
        if theta5[4] < pie_lo or theta5[4] > pie_hi:
            return -np.inf
        return par_log_like(theta5)

    flat_chain5 = None
    chain_best_th5 = best_map_theta5
    chain_best_logl5 = -0.5 * best_map_chi2
    logz_par = None
    logz_err_par = None
    used_nested_par = False

    if clean_sampler == "nested":
        try:
            import dynesty
            if clean_profile == "accurate":
                p_nlive = 100
                p_maxcall = 14000
                p_dlogz = 0.15
            else:
                p_nlive = 50
                p_maxcall = 4500
                p_dlogz = 0.5

            def ptform5(u):
                return np.array([
                    lu_lo + (float(u[0]) * (lu_hi - lu_lo)),
                    lt_lo + (float(u[1]) * (lt_hi - lt_lo)),
                    t0_lo + (float(u[2]) * (t0_hi - t0_lo)),
                    pie_lo + (float(u[3]) * (pie_hi - pie_lo)),
                    pie_lo + (float(u[4]) * (pie_hi - pie_lo))
                ], dtype=np.float64)

            rstate = np.random.default_rng(int(seed) + 7)
            ns_par = dynesty.NestedSampler(
                par_log_like,
                ptform5,
                ndim=5,
                nlive=p_nlive,
                bound="multi",
                sample="auto",
                rstate=rstate
            )
            ns_par.run_nested(dlogz=p_dlogz, maxcall=p_maxcall, print_progress=False)
            r_ns = ns_par.results
            if hasattr(r_ns, "samples_equal"):
                flat_chain5 = r_ns.samples_equal()
            else:
                flat_chain5 = dynesty.utils.resample_equal(r_ns.samples, r_ns.importance_weights())
            logz_par = float(r_ns.logz[-1])
            logz_err_par = float(r_ns.logzerr[-1])
            idx_m = int(np.argmax(r_ns.logl))
            if float(r_ns.logl[idx_m]) > chain_best_logl5:
                chain_best_logl5 = float(r_ns.logl[idx_m])
                chain_best_th5 = np.asarray(r_ns.samples[idx_m], dtype=np.float64)
            used_nested_par = True
        except Exception:
            used_nested_par = False

    if not used_nested_par:
        if clean_profile == "accurate":
            w_par = 24
            b_par = 180
            s_par = 450
            lim_par = 10.0
        else:
            w_par = 14
            b_par = 70
            s_par = 160
            lim_par = 3.0
        t_dead = time.time() + lim_par
        t_bdead = time.time() + (0.45 * lim_par)
        rng_p = np.random.RandomState(int(seed) + 13)
        par_center = np.array([
            float(np.clip(best_map_theta5[0], lu_lo + 0.005, lu_hi - 0.005)),
            float(np.clip(best_map_theta5[1], lt_lo + 0.005, lt_hi - 0.005)),
            float(np.clip(best_map_theta5[2], t0_lo + 0.005, t0_hi - 0.005)),
            float(np.clip(best_map_theta5[3], pie_lo + 0.005, pie_hi - 0.005)),
            float(np.clip(best_map_theta5[4], pie_lo + 0.005, pie_hi - 0.005))
        ], dtype=np.float64)
        par_scales = np.array([0.03, 0.04, max(0.02 * tE_st, 0.03), 0.05, 0.05], dtype=np.float64)
        p0_par = np.empty((w_par, 5), dtype=np.float64)
        wp_i = 0
        while wp_i < w_par:
            chosen_p = par_center
            shrink_p = 1.0
            att_p = 0
            while att_p < 12:
                cand_p = par_center + (rng_p.normal(0.0, 1.0, 5) * par_scales * shrink_p)
                cand_p[0] = float(np.clip(cand_p[0], lu_lo + 0.005, lu_hi - 0.005))
                cand_p[1] = float(np.clip(cand_p[1], lt_lo + 0.005, lt_hi - 0.005))
                cand_p[2] = float(np.clip(cand_p[2], t0_lo + 0.005, t0_hi - 0.005))
                cand_p[3] = float(np.clip(cand_p[3], pie_lo + 0.005, pie_hi - 0.005))
                cand_p[4] = float(np.clip(cand_p[4], pie_lo + 0.005, pie_hi - 0.005))
                if math.isfinite(float(par_log_prob(cand_p))):
                    chosen_p = cand_p
                    break
                shrink_p = shrink_p * 0.5
                att_p = att_p + 1
            p0_par[wp_i, :] = chosen_p
            wp_i = wp_i + 1

        sampler5 = emcee.EnsembleSampler(w_par, 5, par_log_prob)
        st5 = p0_par
        bdone = 0
        while bdone < b_par:
            if time.time() > t_bdead and bdone >= 15:
                break
            nb = min(30, b_par - bdone)
            st5 = sampler5.run_mcmc(st5, nb, progress=False)
            bdone = bdone + nb
        sampler5.reset()

        sdone = 0
        while sdone < s_par:
            if time.time() > t_dead and sdone >= 20:
                break
            nr = min(25, s_par - sdone)
            st5 = sampler5.run_mcmc(st5, nr, progress=False)
            sdone = sdone + nr

        rc5 = sampler5.get_chain(flat=False)
        rl5 = sampler5.get_log_prob(flat=False)
        np5 = int(rc5.shape[0])
        if np5 >= 20:
            dn5 = int(EMCEE_BURN_FRAC * float(np5))
            kc5 = rc5[dn5:, :, :]
            kl5 = rl5[dn5:, :]
        else:
            kc5 = rc5
            kl5 = rl5
        flat_chain5 = kc5.reshape((-1, 5))
        fl5 = kl5.reshape((-1,))
        if len(fl5) > 0:
            im5 = int(np.argmax(fl5))
            if math.isfinite(float(fl5[im5])) and float(fl5[im5]) > chain_best_logl5:
                chain_best_logl5 = float(fl5[im5])
                chain_best_th5 = np.asarray(flat_chain5[im5], dtype=np.float64)

    chi2_par_best, fs_par, fb_par, mod_par, ok_par = _eval_par_chi2(chain_best_th5, best_branch_sign)
    if not ok_par:
        chi2_par_best, fs_par, fb_par, mod_par, ok_par = _eval_par_chi2(best_map_theta5, best_branch_sign)
        chain_best_th5 = best_map_theta5

    chi2_static_exact = float(np.sum(((flux_norm - np.asarray(base_fit["pspl_model"], dtype=np.float64)) / err_norm) ** 2))
    dchi2_pie = max(0.0, chi2_static_exact - float(chi2_par_best))
    dlnz_pie = None
    if used_nested_par and logz_par is not None and base_fit.get("logz") is not None:
        if math.isfinite(float(logz_par)) and math.isfinite(float(base_fit["logz"])):
            dlnz_pie = float(logz_par) - float(base_fit["logz"])

    parallax_sig = (dchi2_pie >= PARALLAX_DCHI2_MIN) or (dlnz_pie is not None and dlnz_pie >= PARALLAX_DLNZ_MIN)

    out = dict(base_fit)
    out["static_pspl_model"] = np.asarray(base_fit["pspl_model"], dtype=np.float64)
    out["static_t0_days"] = float(base_fit["t0_days"])
    out["static_u0"] = float(base_fit["u0"])
    out["static_tE_days"] = float(base_fit["tE_days"])
    out["static_fs"] = float(base_fit["fs"])
    out["static_fb"] = float(base_fit["fb"])
    out["static_chi2_best"] = float(base_fit.get("chi2_best", chi2_static_exact))
    out["ra_deg"] = float(ra_deg)
    out["dec_deg"] = float(dec_deg)
    out["t0_par"] = round(float(t0_par_prime + time_offset), 6)
    out["delta_chi2_parallax"] = round(float(dchi2_pie), 2)
    if dlnz_pie is not None:
        out["delta_logz_parallax"] = round(float(dlnz_pie), 4)
    else:
        out["delta_logz_parallax"] = None
    out["piEN"] = round(float(chain_best_th5[3]), 4)
    out["piEE"] = round(float(chain_best_th5[4]), 4)
    out["u0_sign"] = float(best_branch_sign)

    if parallax_sig and ok_par:
        t0_par_best_orig = float(chain_best_th5[2]) + time_offset
        u0_par_best = math.exp(float(chain_best_th5[0]))
        tE_par_best = math.exp(float(chain_best_th5[1]))
        resid_par = (flux_norm - mod_par) / err_norm
        dof_par = max(int(len(t_s)) - 7, 1)
        rchi2_par = float(chi2_par_best) / float(dof_par)
        chi2_flat = float(base_fit.get("chi2_flat", 0.0))
        dchi2_flat_par = max(0.0, chi2_flat - float(chi2_par_best))

        if flat_chain5 is not None and len(flat_chain5) > 0:
            c5 = np.asarray(flat_chain5, dtype=np.float64)
            t0_q16, t0_q50, t0_q84 = np.percentile(c5[:, 2] + time_offset, [16.0, 50.0, 84.0])
            te_q16, te_q50, te_q84 = np.percentile(np.exp(c5[:, 1]), [16.0, 50.0, 84.0])
            u0_q16, u0_q50, u0_q84 = np.percentile(np.exp(c5[:, 0]), [16.0, 50.0, 84.0])
            pin_q16, _, pin_q84 = np.percentile(c5[:, 3], [16.0, 50.0, 84.0])
            pie_q16, _, pie_q84 = np.percentile(c5[:, 4], [16.0, 50.0, 84.0])
            out["t0_err"] = round(max(0.5 * (float(t0_q84) - float(t0_q16)), 1e-4), 6)
            out["tE_err"] = round(max(0.5 * (float(te_q84) - float(te_q16)), 0.01), 4)
            out["u0_err"] = round(max(0.5 * (float(u0_q84) - float(u0_q16)), 1e-5), 6)
            out["piEN_err"] = round(max(0.5 * (float(pin_q84) - float(pin_q16)), 1e-4), 4)
            out["piEE_err"] = round(max(0.5 * (float(pie_q84) - float(pie_q16)), 1e-4), 4)
            out["t0_median"] = round(float(t0_q50), 6)
            out["tE_median"] = round(float(te_q50), 4)
            out["u0_median"] = round(float(u0_q50), 6)

            n_c5 = int(c5.shape[0])
            sub_n5 = min(400, n_c5)
            idx5 = np.linspace(0, n_c5 - 1, sub_n5, dtype=int)
            rows5 = []
            for s_i in idx5:
                rows5.append([
                    float(c5[s_i, 2]) + time_offset,
                    math.exp(float(c5[s_i, 1])),
                    math.exp(float(c5[s_i, 0])),
                    float(c5[s_i, 3]),
                    float(c5[s_i, 4])
                ])
            out["posterior_samples"] = np.asarray(rows5, dtype=np.float64)
            out["posterior_labels"] = ["t0 (d)", "tE (d)", "u0", "piEN", "piEE"]

        denom_par = fs_par + fb_par
        if abs(denom_par) > 1e-6:
            fs_frac_par = float(fs_par / denom_par)
        else:
            fs_frac_par = 1.0

        out["t0_days"] = round(float(t0_par_best_orig), 6)
        out["u0"] = round(float(u0_par_best), 6)
        out["tE_days"] = round(float(tE_par_best), 4)
        out["fs"] = round(float(fs_par), 4)
        out["fb"] = round(float(fb_par), 4)
        out["fs_frac"] = round(float(fs_frac_par), 4)
        out["pspl_model"] = mod_par
        out["resid_sigma"] = resid_par
        out["chi2_best"] = round(float(chi2_par_best), 2)
        out["chi2_pspl"] = round(float(chi2_par_best), 2)
        out["dof"] = int(dof_par)
        out["reduced_chi2"] = round(float(rchi2_par), 4)
        out["delta_chi2_vs_flat"] = round(float(dchi2_flat_par), 2)
        out["parallax_active"] = True
        if used_nested_par and logz_par is not None and math.isfinite(float(logz_par)):
            out["logz"] = round(float(logz_par), 4)
            if logz_err_par is not None and math.isfinite(float(logz_err_par)):
                out["logz_err"] = round(float(logz_err_par), 4)
    else:
        out["parallax_active"] = False

    return out


def _format_corner_number(val):
    if abs(val) >= 1000.0:
        return format(float(val), ".2f")
    if abs(val) >= 10.0:
        return format(float(val), ".2f")
    return format(float(val), ".3f")


def _compute_2d_density_levels(h_grid):
    # Compute exact 95% and 68% enclosed-mass contour thresholds for histogram2d
    h_flat = np.sort(h_grid.ravel())[::-1]
    total_mass = float(np.sum(h_flat))
    if total_mass <= 0.0 or len(h_flat) == 0:
        return []
    cdf = np.cumsum(h_flat) / total_mass
    idx_95 = int(np.searchsorted(cdf, 0.95, side="left"))
    idx_68 = int(np.searchsorted(cdf, 0.68, side="left"))
    if idx_95 >= len(h_flat):
        idx_95 = len(h_flat) - 1
    if idx_68 >= len(h_flat):
        idx_68 = len(h_flat) - 1
    lvl_95 = float(h_flat[idx_95])
    lvl_68 = float(h_flat[idx_68])
    levels = []
    if lvl_95 > 0.0:
        levels.append(lvl_95)
    if lvl_68 > lvl_95 and lvl_68 > 0.0:
        levels.append(lvl_68)
    elif len(levels) == 0 and lvl_68 > 0.0:
        levels.append(lvl_68)
    return levels


# ---------------------------------------------------------------------
# NAME: Pure-Matplotlib Posterior Corner Plot Generator
# FORMULA: 16/50/84 percentiles (diag) + 68%/95% histogram2d contours (off-diag)
# WHAT IT DOES: Renders an N x N lower-triangular posterior corner plot PNG
# HOW IT HELPS: Visualizes microlensing parameter degeneracies on mobile screens
# QUANTITIES:
#   samples      : 2D array of equal-weight posterior samples (shape M x N)
#   labels       : Parameter display label list of length N (list of strings)
#   out_path     : Destination PNG file path (string)
#   target_name  : Target event identifier for title text (string)
#   sampler_used : Active sampler key ("emcee" or "nested") (string)
#   logz         : Optional Bayesian log-evidence ln(Z) (float or None)
#   logz_err     : Optional uncertainty on ln(Z) (float or None)
#   out_path     : Saved PNG path string (string)
# ---------------------------------------------------------------------
def save_posterior_corner_plot(
    samples,
    labels,
    out_path,
    target_name,
    sampler_used="emcee",
    logz=None,
    logz_err=None
):
    # Step 1: Normalize finite sample matrix and derive parameter dimensions
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1 and len(arr) > 0:
        arr = arr.reshape((-1, 1))
    if arr.ndim == 2 and arr.shape[0] > 0:
        fin_mask = np.all(np.isfinite(arr), axis=1)
        arr = arr[fin_mask]

    n_dim = 0
    if labels is not None and len(labels) > 0:
        n_dim = len(labels)
    elif arr.ndim == 2 and arr.shape[1] > 0:
        n_dim = int(arr.shape[1])
    if n_dim <= 0:
        n_dim = 3

    clean_labels = []
    idx_l = 0
    while idx_l < n_dim:
        if labels is not None and idx_l < len(labels):
            clean_labels.append(str(labels[idx_l]))
        else:
            clean_labels.append("param_" + str(idx_l))
        idx_l = (idx_l + 1)

    if str(sampler_used).strip().lower() == "nested":
        sampler_disp = "dynesty Nested Sampling"
    else:
        sampler_disp = "emcee MCMC"

    lnz_text = ""
    if str(sampler_used).strip().lower() == "nested" and logz is not None and math.isfinite(float(logz)):
        if logz_err is not None and math.isfinite(float(logz_err)):
            lnz_text = " | ln(Z) = " + format(float(logz), ".2f") + " +/- " + format(float(logz_err), ".2f")
        else:
            lnz_text = " | ln(Z) = " + format(float(logz), ".2f")

    fig = None
    try:
        # Step 2: Configure compact mobile portrait canvas using XWorlds dark palette
        fig, axes = plt.subplots(
            n_dim,
            n_dim,
            figsize=(7.6, 8.2),
            facecolor="#0d1117",
            squeeze=False
        )
        fig.subplots_adjust(hspace=0.34, wspace=0.28, top=0.88, bottom=0.10, left=0.12, right=0.96)

        has_samples = (arr.ndim == 2 and arr.shape[0] >= 4 and arr.shape[1] >= n_dim)

        # Step 3: Render diagonal histograms and off-diagonal density contours
        row_i = 0
        while row_i < n_dim:
            col_j = 0
            while col_j < n_dim:
                ax = axes[row_i, col_j]
                if col_j > row_i:
                    ax.set_visible(False)
                    ax.axis("off")
                    col_j = (col_j + 1)
                    continue

                ax.set_facecolor("#161b22")
                ax.tick_params(colors="#8b949e", labelsize=7)
                for spine_name in ("top", "bottom", "left", "right"):
                    ax.spines[spine_name].set_color("#30363d")
                ax.grid(True, linestyle="--", alpha=0.20, color="#8b949e")
                ax.xaxis.set_major_locator(mticker.MaxNLocator(3))
                ax.yaxis.set_major_locator(mticker.MaxNLocator(3))

                if row_i == col_j:
                    ax.set_yticks([])
                    if has_samples:
                        col_vals = arr[:, col_j]
                        q16, q50, q84 = np.percentile(col_vals, [16.0, 50.0, 84.0])
                        upper = max(0.0, float(q84) - float(q50))
                        lower = max(0.0, float(q50) - float(q16))
                        span_col = float(np.max(col_vals) - np.min(col_vals))
                        if span_col > 1e-12:
                            ax.hist(col_vals, bins=24, histtype="stepfilled", density=True, alpha=0.18, color="#39c5cf")
                            ax.hist(col_vals, bins=24, histtype="step", density=True, color="#39c5cf", linewidth=1.3)
                        ax.axvline(float(q16), color="#f0883e", linestyle="--", linewidth=1.0)
                        ax.axvline(float(q50), color="#f0f6fc", linestyle="--", linewidth=1.2)
                        ax.axvline(float(q84), color="#f0883e", linestyle="--", linewidth=1.0)
                        title_str = (
                            clean_labels[col_j]
                            + " = "
                            + _format_corner_number(float(q50))
                            + " (+"
                            + _format_corner_number(upper)
                            + " / -"
                            + _format_corner_number(lower)
                            + ")"
                        )
                        ax.set_title(title_str, color="#f0f6fc", fontsize=7.5, pad=4)
                    else:
                        ax.set_title(clean_labels[col_j] + " (no samples)", color="#8b949e", fontsize=7.5, pad=4)
                else:
                    if has_samples:
                        x_vals = arr[:, col_j]
                        y_vals = arr[:, row_i]
                        ax.scatter(x_vals, y_vals, s=7, alpha=0.25, color="#58a6ff", edgecolors="none", rasterized=True)
                        span_x = float(np.max(x_vals) - np.min(x_vals))
                        span_y = float(np.max(y_vals) - np.min(y_vals))
                        if span_x > 1e-12 and span_y > 1e-12:
                            h_grid, x_edges, y_edges = np.histogram2d(x_vals, y_vals, bins=24)
                            levels = _compute_2d_density_levels(h_grid)
                            if len(levels) > 0:
                                x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
                                y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
                                contour_colors = ["#f0883e", "#39c5cf"][:len(levels)]
                                contour_widths = [1.0, 1.3][:len(levels)]
                                ax.contour(
                                    x_centers,
                                    y_centers,
                                    h_grid.T,
                                    levels=levels,
                                    colors=contour_colors,
                                    linewidths=contour_widths
                                )

                if row_i == (n_dim - 1):
                    ax.set_xlabel(clean_labels[col_j], color="#c9d1d9", fontsize=8)
                else:
                    ax.set_xticklabels([])

                if col_j == 0 and row_i > 0:
                    ax.set_ylabel(clean_labels[row_i], color="#c9d1d9", fontsize=8)
                elif col_j > 0 and row_i != col_j:
                    ax.set_yticklabels([])

                col_j = (col_j + 1)
            row_i = (row_i + 1)

        title_text = str(target_name) + " Posterior | " + sampler_disp + lnz_text
        fig.suptitle(title_text, color="#58a6ff", fontsize=10.5, fontweight="bold", y=0.96)
        footer_text = sampler_disp + " | 68% and 95% contours, post-burn-in" + lnz_text
        fig.text(0.5, 0.02, footer_text, ha="center", va="bottom", color="#8b949e", fontsize=7.5)

        fig.savefig(out_path, dpi=130, facecolor="#0d1117")
    finally:
        if fig is not None:
            plt.close(fig)

    return out_path


def _scan_consecutive_threshold_clusters(
    t_sub,
    sig_sub,
    sigma_thresh,
    min_len,
    max_gap_days,
    min_chi2,
    min_peak,
    flux_sub=None,
    err_sub=None,
    require_above_unity=False
):
    best_qual = False
    best_len = 0
    best_chi2 = 0.0
    best_peak = 0.0

    cur_len = 0
    cur_chi2 = 0.0
    cur_peak = 0.0
    cur_peak_flux_sig = 0.0
    prev_t = 0.0

    def _cur_cluster_ok():
        if cur_len < int(min_len) or cur_chi2 < float(min_chi2) or cur_peak < float(min_peak):
            return False
        if require_above_unity and err_sub is not None and cur_peak_flux_sig < WING_MIN_FLUX_SIGMA:
            return False
        return True

    n_sub = len(t_sub)
    idx = 0
    while idx < n_sub:
        t_val = float(t_sub[idx])
        abs_s = abs(float(sig_sub[idx]))
        flux_ok = True
        flux_sig_i = 0.0
        if require_above_unity and flux_sub is not None:
            f_val = float(flux_sub[idx])
            if (not math.isfinite(f_val)) or f_val <= 1.0:
                flux_ok = False
            elif err_sub is not None:
                e_val = max(float(err_sub[idx]), 1e-6)
                flux_sig_i = (f_val - 1.0) / e_val
        if flux_ok and abs_s >= float(sigma_thresh):
            if cur_len == 0 or (t_val - prev_t) <= float(max_gap_days):
                cur_len = (cur_len + 1)
                cur_chi2 = (cur_chi2 + (abs_s * abs_s))
                if abs_s > cur_peak:
                    cur_peak = abs_s
                if flux_sig_i > cur_peak_flux_sig:
                    cur_peak_flux_sig = flux_sig_i
            else:
                if _cur_cluster_ok():
                    if (not best_qual) or cur_chi2 > best_chi2:
                        best_qual = True
                        best_len = cur_len
                        best_chi2 = cur_chi2
                        best_peak = cur_peak
                cur_len = 1
                cur_chi2 = (abs_s * abs_s)
                cur_peak = abs_s
                cur_peak_flux_sig = flux_sig_i
            prev_t = t_val
        else:
            if _cur_cluster_ok():
                if (not best_qual) or cur_chi2 > best_chi2:
                    best_qual = True
                    best_len = cur_len
                    best_chi2 = cur_chi2
                    best_peak = cur_peak
            cur_len = 0
            cur_chi2 = 0.0
            cur_peak = 0.0
            cur_peak_flux_sig = 0.0
        idx = (idx + 1)

    if _cur_cluster_ok():
        if (not best_qual) or cur_chi2 > best_chi2:
            best_qual = True
            best_len = cur_len
            best_chi2 = cur_chi2
            best_peak = cur_peak

    return best_qual, best_len, best_chi2, best_peak


def _find_qualified_anomaly_cluster(
    t_sub,
    sig_sub,
    min_peak_sigma,
    flux_sub=None,
    err_sub=None,
    require_above_unity=False
):
    q3, len3, chi3, pk3 = _scan_consecutive_threshold_clusters(
        t_sub,
        sig_sub,
        CLUSTER_3SIG_THRESH,
        CLUSTER_3SIG_MIN_LEN,
        CLUSTER_3SIG_MAX_GAP_DAYS,
        CLUSTER_MIN_CHI2,
        min_peak_sigma,
        flux_sub=flux_sub,
        err_sub=err_sub,
        require_above_unity=require_above_unity
    )
    q2, len2, chi2, pk2 = _scan_consecutive_threshold_clusters(
        t_sub,
        sig_sub,
        CLUSTER_45SIG_THRESH,
        CLUSTER_45SIG_MIN_LEN,
        CLUSTER_45SIG_MAX_GAP_DAYS,
        CLUSTER_MIN_CHI2,
        min_peak_sigma,
        flux_sub=flux_sub,
        err_sub=err_sub,
        require_above_unity=require_above_unity
    )
    if q3 and q2:
        if chi3 >= chi2:
            return True, len3, chi3, pk3
        return True, len2, chi2, pk2
    if q3:
        return True, len3, chi3, pk3
    if q2:
        return True, len2, chi2, pk2
    return False, 0, 0.0, 0.0


# ---------------------------------------------------------------------
# NAME: Microlensing Planetary, Wing, and FFP Classifier
# FORMULA: base_mad = 1.4826 * median(|z_base - median(z_base)|); rescaled_sigma = z / max(1.0, base_mad)
# WHAT IT DOES: Rescales errors on baseline, masks bad seeing/sky frames, and clusters active-window residuals
# HOW IT HELPS: Eliminates OGLE multi-year baseline false positives while detecting genuine caustics and FFPs
# QUANTITIES:
#   t_arr       : Time stamps array in days (NumPy 1D array of float64, d)
#   flux_norm   : Baseline-normalized flux array (NumPy 1D array of float64)
#   err_norm    : Baseline-normalized uncertainty array (NumPy 1D array of float64)
#   pspl_params : Parameter dict returned by fit_pspl_emcee (dict)
#   pspl_model  : Fitted blended PSPL flux model array (NumPy 1D array of float64)
#   seeing      : Optional OGLE seeing FWHM array in pixels (NumPy 1D array or None)
#   sky         : Optional OGLE sky background array (NumPy 1D array or None)
#   report      : Classification dict containing decision, BaseMAD, SeeR, chi2, and residual sigma
# ---------------------------------------------------------------------
def classify_microlensing_event(t_arr, flux_norm, err_norm, pspl_params, pspl_model, seeing=None, sky=None):
    # Step 1: Convert inputs and enforce chronological time sorting before windowing and clustering
    t_s = np.asarray(t_arr, dtype=np.float64)
    f_n = np.asarray(flux_norm, dtype=np.float64)
    e_n = np.maximum(np.asarray(err_norm, dtype=np.float64), 1e-6)
    m_arr = np.asarray(pspl_model, dtype=np.float64)

    see_arr = None
    sky_arr = None
    if seeing is not None and len(seeing) == len(t_s):
        see_arr = np.asarray(seeing, dtype=np.float64)
    elif isinstance(pspl_params, dict) and pspl_params.get("seeing_sorted") is not None:
        cand_see = pspl_params.get("seeing_sorted")
        if len(cand_see) == len(t_s):
            see_arr = np.asarray(cand_see, dtype=np.float64)

    if sky is not None and len(sky) == len(t_s):
        sky_arr = np.asarray(sky, dtype=np.float64)
    elif isinstance(pspl_params, dict) and pspl_params.get("sky_sorted") is not None:
        cand_sky = pspl_params.get("sky_sorted")
        if len(cand_sky) == len(t_s):
            sky_arr = np.asarray(cand_sky, dtype=np.float64)

    if len(t_s) > 1:
        sort_idx = np.argsort(t_s)
        is_sorted = bool(np.all(sort_idx == np.arange(len(t_s))))
        if not is_sorted:
            t_s = t_s[sort_idx]
            f_n = f_n[sort_idx]
            e_n = e_n[sort_idx]
            m_arr = m_arr[sort_idx]
            if see_arr is not None:
                see_arr = see_arr[sort_idx]
            if sky_arr is not None:
                sky_arr = sky_arr[sort_idx]

    t0_val = float(pspl_params.get("t0_days", 0.0))
    tE_val = max(float(pspl_params.get("tE_days", 10.0)), 0.05)
    delta_chi2_flat = float(pspl_params.get("delta_chi2_vs_flat", 0.0))
    if len(f_n) > 0:
        fallback_max = float(np.max(f_n))
    else:
        fallback_max = 1.0
    max_mag = float(pspl_params.get("max_mag", fallback_max))

    # Step 2: Compute baseline MAD error rescaling (BaseMAD) and baseline seeing correlation (SeeR)
    dt_abs = np.abs(t_s - t0_val)
    base_half = max(BASE_WINDOW_TE_MULT * tE_val, BASE_WINDOW_MIN_DAYS)
    base_mask = (dt_abs > base_half)
    n_base = int(np.sum(base_mask))

    sigma_raw = (f_n - m_arr) / e_n
    if n_base >= 20:
        base_z = sigma_raw[base_mask]
        base_med = float(np.median(base_z))
        base_mad = MAD_SCALE_FACTOR * float(np.median(np.abs(base_z - base_med)))
    else:
        base_mad = 1.0

    k_scale = max(1.0, float(base_mad))
    rescaled_sigma = (f_n - m_arr) / (e_n * k_scale)

    bad_frame_mask = np.zeros(len(t_s), dtype=bool)
    see_r = 0.0
    has_seeing_data = (see_arr is not None)
    if see_arr is not None:
        fin_see = np.isfinite(see_arr) & (see_arr > 0.0)
        if int(np.sum(fin_see)) > 0:
            med_seeing = float(np.median(see_arr[fin_see]))
            if med_seeing > 0.0:
                bad_see = fin_see & ((see_arr > (SEEING_MED_MULT * med_seeing)) | (see_arr > SEEING_ABS_MAX_PX))
            else:
                bad_see = fin_see & (see_arr > SEEING_ABS_MAX_PX)
            bad_frame_mask = (bad_frame_mask | bad_see)

            corr_mask = base_mask & fin_see & np.isfinite(f_n)
            if int(np.sum(corr_mask)) >= 30:
                see_vals = see_arr[corr_mask]
                flx_vals = f_n[corr_mask]
                if float(np.std(see_vals)) > 1e-12 and float(np.std(flx_vals)) > 1e-12:
                    c_mat = np.corrcoef(see_vals, flx_vals)
                    cand_r = float(c_mat[0, 1])
                    if math.isfinite(cand_r):
                        see_r = cand_r

    if sky_arr is not None:
        fin_sky = np.isfinite(sky_arr) & (sky_arr > 0.0)
        if int(np.sum(fin_sky)) > 0:
            med_sky = float(np.median(sky_arr[fin_sky]))
            if med_sky > 0.0:
                bad_sky = fin_sky & (sky_arr > (SKY_MED_MULT * med_sky))
                bad_frame_mask = (bad_frame_mask | bad_sky)

    good_frame = ~bad_frame_mask

    # Step 3: Restrict PeakSig, WingSig, and consecutive-point clustering to active event window
    core_half = max(CORE_HALF_TE_MULT * tE_val, CORE_HALF_MIN_DAYS)
    active_half = max(ACTIVE_HALF_TE_MULT * tE_val, ACTIVE_HALF_MIN_DAYS)

    active_mask = (dt_abs <= active_half) & good_frame
    core_mask = (dt_abs <= core_half) & good_frame
    wing_mask = (dt_abs > core_half) & (dt_abs <= active_half) & good_frame

    if int(np.sum(active_mask)) > 0:
        max_sig_active = float(np.max(np.abs(rescaled_sigma[active_mask])))
    else:
        max_sig_active = 0.0

    if int(np.sum(wing_mask)) > 0:
        wing_max_sig = float(np.max(np.abs(rescaled_sigma[wing_mask])))
    else:
        wing_max_sig = 0.0

    core_qual, core_len, core_chi2, _ = _find_qualified_anomaly_cluster(
        t_s[core_mask],
        rescaled_sigma[core_mask],
        CORE_PEAK_SIGMA_MIN
    )
    wing_qual, wing_len, wing_chi2, _ = _find_qualified_anomaly_cluster(
        t_s[wing_mask],
        rescaled_sigma[wing_mask],
        WING_PEAK_SIGMA_MIN,
        flux_sub=f_n[wing_mask],
        err_sub=e_n[wing_mask] * k_scale,
        require_above_unity=True
    )
    if wing_qual and max_mag < FFP_MAX_MAG_MIN:
        wing_qual = False
        wing_len = 0
        wing_chi2 = 0.0

    is_var_baseline = False
    if n_base >= 30:
        if isinstance(pspl_params, dict):
            err_scale_in = max(1.0, float(pspl_params.get("err_scale_k", 1.0)))
        else:
            err_scale_in = 1.0
        eff_base_mad = max(k_scale, err_scale_in * k_scale)
        is_var_baseline = (eff_base_mad > BASE_MAD_VAR_MAX)
    is_seeing_corr = (n_base >= 30) and has_seeing_data and (abs(see_r) > SEEING_CORR_MAX)

    # Compute lag-1 residual autocorrelation inside |t - t0| <= 2 * tE
    auto_win_mask = (dt_abs <= (2.0 * tE_val)) & good_frame
    z_win = rescaled_sigma[auto_win_mask]
    n_win = int(len(z_win))
    r1_auto = 0.0
    auto_z = 0.0
    rchi2_win = 0.0
    if n_win >= 8:
        z_center = z_win - float(np.mean(z_win))
        denom_auto = float(np.sum(z_center * z_center))
        if denom_auto > 1e-12:
            r1_auto = float(np.sum(z_center[:-1] * z_center[1:]) / denom_auto)
        auto_z = r1_auto * math.sqrt(float(n_win))
        rchi2_win = float(np.sum(z_win * z_win)) / float(max(n_win - 3, 1))

    rchi2_param = 0.0
    dchi2_pie = 0.0
    dlnz_pie = None
    if isinstance(pspl_params, dict):
        rchi2_param = float(pspl_params.get("reduced_chi2", 0.0))
        dchi2_pie = float(pspl_params.get("delta_chi2_parallax", 0.0))
        dlnz_pie = pspl_params.get("delta_logz_parallax", None)

    rchi2_eval = max(rchi2_param, rchi2_win)
    has_pie_gain = (dchi2_pie >= PARALLAX_DCHI2_MIN)
    if dlnz_pie is not None and math.isfinite(float(dlnz_pie)) and float(dlnz_pie) >= PARALLAX_DLNZ_MIN:
        has_pie_gain = True
    has_auto_anom = (auto_z >= AUTOCORR_Z_MIN) and (rchi2_eval >= AUTOCORR_RCHI2_MIN) and (abs(see_r) <= SEEING_CORR_MAX)
    is_parallax_anom = bool(has_pie_gain or has_auto_anom)

    if int(np.sum(good_frame)) > 0:
        t_good = t_s[good_frame]
        f_good = f_n[good_frame]
        e_good = e_n[good_frame]
        m_good = m_arr[good_frame]
        flat_med = float(np.median(f_good))
        z_vs_unity = (f_good - 1.0) / (e_good * k_scale)
        n_pos_3sig = int(np.sum(np.isfinite(z_vs_unity) & (z_vs_unity >= FFP_POS_EPOCH_Z_MIN)))
        pos_peak_sig_flat = float(np.max((f_good - flat_med) / (e_good * k_scale)))
        if not math.isfinite(pos_peak_sig_flat):
            pos_peak_sig_flat = 0.0
        z_min_unity = float(np.min(z_vs_unity))
        if not math.isfinite(z_min_unity):
            z_min_unity = 0.0
        neg_u_mask = z_vs_unity < 0.0
        pos_u_mask = z_vs_unity > 0.0
        neg_chi2_unity = float(np.sum(z_vs_unity[neg_u_mask] * z_vs_unity[neg_u_mask]))
        pos_chi2_unity = float(np.sum(z_vs_unity[pos_u_mask] * z_vs_unity[pos_u_mask]))
        bracket_half = max(FFP_BRACKET_TE_MULT * tE_val, FFP_BRACKET_MIN_DAYS)
        has_left_br = bool(np.any((t_good < t0_val) & ((t0_val - t_good) <= bracket_half)))
        has_right_br = bool(np.any((t_good > t0_val) & ((t_good - t0_val) <= bracket_half)))
        has_two_sided_bracket = has_left_br and has_right_br
        a_max_model = float(np.max(m_good))
    else:
        n_pos_3sig = 0
        pos_peak_sig_flat = 0.0
        z_min_unity = 0.0
        neg_chi2_unity = 0.0
        pos_chi2_unity = 0.0
        has_two_sided_bracket = False
        if len(m_arr) > 0:
            a_max_model = float(np.max(m_arr))
        else:
            a_max_model = 0.0

    a_unblended_peak = 0.0
    if isinstance(pspl_params, dict):
        raw_amod = pspl_params.get("a_max_model")
        if raw_amod is not None:
            try:
                amod_f = float(raw_amod)
                if math.isfinite(amod_f) and amod_f > a_max_model:
                    a_max_model = amod_f
            except Exception:
                pass
        raw_fspl_peak = pspl_params.get("fspl_peak_mag")
        if raw_fspl_peak is not None:
            try:
                fspl_f = float(raw_fspl_peak)
                if math.isfinite(fspl_f) and fspl_f > a_unblended_peak:
                    a_unblended_peak = fspl_f
            except Exception:
                pass
        raw_u0 = pspl_params.get("u0")
        if raw_u0 is not None:
            try:
                u0_p = abs(float(raw_u0))
                if math.isfinite(u0_p) and u0_p > 0.0:
                    fs_p = float(pspl_params.get("fs", 1.0))
                    fb_p = float(pspl_params.get("fb", 0.0))
                    u0_sq = u0_p * u0_p
                    a_u0 = (u0_sq + 2.0) / (u0_p * math.sqrt(u0_sq + 4.0))
                    if math.isfinite(a_u0) and a_u0 > a_unblended_peak:
                        a_unblended_peak = a_u0
                    if math.isfinite(fs_p) and math.isfinite(fb_p):
                        peak_analytic = (fs_p * a_u0) + fb_p
                        if math.isfinite(peak_analytic) and peak_analytic > a_max_model:
                            a_max_model = peak_analytic
            except Exception:
                pass

    has_deep_neg_drop = (z_min_unity <= NEG_DROP_Z_MIN)
    if has_deep_neg_drop and has_two_sided_bracket and isinstance(pspl_params, dict):
        raw_fs = pspl_params.get("fs")
        raw_fb = pspl_params.get("fb")
        if raw_fs is not None and raw_fb is not None and int(np.sum(good_frame)) > 0:
            try:
                f_asym = float(raw_fs) + float(raw_fb)
                if math.isfinite(f_asym) and f_asym >= 0.75:
                    neg_u_idx = z_vs_unity <= NEG_DROP_Z_MIN
                    min_f_dip = float(np.min(f_good[neg_u_idx]))
                    min_resid_dip = float(np.min(rescaled_sigma[good_frame][neg_u_idx]))
                    if (min_f_dip >= f_asym) and (min_resid_dip > -3.0) and (rchi2_param <= 2.0):
                        has_deep_neg_drop = False
            except Exception:
                pass

    is_neg_drop_core_fp = (
        has_deep_neg_drop
        and ((pos_peak_sig_flat < FFP_PEAK_SIGMA_MIN) or (neg_chi2_unity > (2.0 * pos_chi2_unity)))
    )
    if is_neg_drop_core_fp:
        core_qual = False
        core_len = 0
        core_chi2 = 0.0
        has_auto_anom = False
        is_parallax_anom = bool(has_pie_gain)

    is_ffp_prior_wall_bad = (tE_val <= FFP_TE_WALL_DAYS) and (
        (rchi2_param > FFP_WALL_RCHI2_MAX) or (not has_two_sided_bracket)
    )
    a_peak_check = max(a_max_model, a_unblended_peak)
    is_gap_extrapolated = (
        (a_peak_check > (FFP_MODEL_OBS_RATIO_MAX * max(max_mag, 1e-6)))
        and (a_peak_check > FFP_MODEL_EXTRAP_MIN)
        and (not has_two_sided_bracket)
    )

    te_err_ok = True
    if isinstance(pspl_params, dict) and ("tE_err" in pspl_params) and (pspl_params.get("tE_err") is not None):
        try:
            te_err_val = float(pspl_params.get("tE_err"))
            te_err_ok = math.isfinite(te_err_val) and (te_err_val >= 0.0) and (te_err_val < tE_val)
        except Exception:
            te_err_ok = False

    scaled_dchi2_flat = (delta_chi2_flat / (k_scale * k_scale))
    is_ffp = (
        (tE_val > 0.0)
        and (tE_val < FFP_TE_MAX_DAYS)
        and (scaled_dchi2_flat >= FFP_DCHI2_MIN)
        and (max_mag >= FFP_MAX_MAG_MIN)
        and (pos_peak_sig_flat >= FFP_PEAK_SIGMA_MIN)
        and (n_pos_3sig >= FFP_POS_EPOCHS_MIN)
        and te_err_ok
        and (not is_ffp_prior_wall_bad)
        and (not has_deep_neg_drop)
        and (not is_gap_extrapolated)
    )

    # Step 4: Assign exact vetted verdict preserving Roman benchmarks, FFP alerts, and parallax events
    if is_var_baseline or is_seeing_corr:
        decision = "pspl_normal"
        is_wing_anom = False
        is_core_anom = False
        is_ffp = False
        is_parallax_anom = False
    elif wing_qual and ((not core_qual) or (wing_chi2 >= core_chi2)):
        decision = "microlensing_wing_anomaly"
        is_wing_anom = True
        is_core_anom = False
    elif is_ffp:
        decision = "ffp_candidate"
        is_core_anom = False
        is_wing_anom = False
    elif core_qual:
        decision = "microlensing_anomaly"
        is_core_anom = True
        is_wing_anom = False
    elif wing_qual:
        decision = "microlensing_wing_anomaly"
        is_wing_anom = True
        is_core_anom = False
    elif is_parallax_anom:
        if has_pie_gain or (tE_val >= PARALLAX_TE_MIN_DAYS):
            decision = "microlensing_parallax_anomaly"
        else:
            decision = "microlensing_anomaly"
        is_core_anom = True
        is_wing_anom = False
    else:
        decision = "pspl_normal"
        is_core_anom = False
        is_wing_anom = False

    best_cluster_chi2 = max(core_chi2, wing_chi2)
    if len(t_s) > 1:
        dt_days = float(np.median(np.diff(t_s)))
    else:
        dt_days = (30.0 / 1440.0)
    active_pts = max(core_len, wing_len)
    anom_days = float(active_pts) * dt_days
    anom_hours = anom_days * 24.0

    return {
        "decision": decision,
        "peak_sig_flat": round(float(pos_peak_sig_flat), 3),
        "n_pos_3sig": int(n_pos_3sig),
        "z_min_unity": round(float(z_min_unity), 3),
        "has_deep_neg_drop": bool(has_deep_neg_drop),
        "a_max_model": round(float(a_max_model), 4),
        "a_unblended_peak": round(float(a_unblended_peak), 4),
        "has_two_sided_bracket": bool(has_two_sided_bracket),
        "run_points": int(core_len),
        "wing_run_points": int(wing_len),
        "delta_chi2": round(float(best_cluster_chi2), 2),
        "anom_chi2": round(float(best_cluster_chi2), 2),
        "wing_delta_chi2": round(float(wing_chi2), 2),
        "max_sigma": round(float(max_sig_active), 2),
        "wing_max_sigma": round(float(wing_max_sig), 2),
        "base_mad": round(float(k_scale), 4),
        "raw_base_mad": round(float(base_mad), 4),
        "see_r": round(float(see_r), 4),
        "has_seeing_data": bool(has_seeing_data),
        "autocorr_r1": round(float(r1_auto), 4),
        "auto_z": round(float(auto_z), 2),
        "reduced_chi2_win": round(float(rchi2_win), 4),
        "delta_chi2_parallax": round(float(dchi2_pie), 2),
        "is_ffp": bool(is_ffp),
        "is_core_anomaly": bool(is_core_anom),
        "is_wing_anomaly": bool(is_wing_anom),
        "is_parallax_anomaly": bool(is_parallax_anom),
        "anom_duration_days": round(float(anom_days), 4),
        "anom_hours": round(float(anom_hours), 2),
        "resid_sigma": rescaled_sigma
    }
