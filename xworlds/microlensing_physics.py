# =====================================================================
# FILE: microlensing_physics.py
# WHAT IT IS: Binary caustic topology, lens weighing, 1L2S, and FSPL FFP tools
# WHAT IT DOES: Computes exact degeneracies, physical masses, and false positives
# HOW IT HELPS: Supports Roman and OGLE microlensing vetting without extra bloat
# =====================================================================

import math
import numpy as np
import scipy.optimize
import VBMicrolensing

KAPPA_MAS_PER_MSUN = 8.144
DAYS_PER_JULIAN_YEAR = 365.25
EARTH_MASSES_PER_MSUN = 332946.0487
LOW_AMAX_BLEND_THRESH = 3.0
BINARY_SOURCE_DCHI2_MIN = 25.0
SHORT_FFP_TE_MAX_DAYS = 2.0
SHORT_FFP_TE_WALL_DAYS = 0.06
SHORT_FFP_WALL_RCHI2_MAX = 3.0
SHORT_FFP_NEG_DROP_Z_MIN = -5.0
SHORT_FFP_MODEL_OBS_RATIO_MAX = 3.0
SHORT_FFP_MODEL_EXTRAP_MIN = 3.0
SHORT_FFP_DCHI2_MIN = 36.0
SHORT_FFP_AMAX_MIN = 1.05
SHORT_FFP_PEAK_SIGMA_MIN = 5.0
SHORT_FFP_POS_EPOCH_Z_MIN = 3.0
SHORT_FFP_POS_EPOCHS_MIN = 2
SHORT_FFP_FINITE_RHO_MIN = 0.05


def _pspl_mag_vec(u_arr):
    u_safe = np.maximum(np.abs(np.asarray(u_arr, dtype=np.float64)), 1e-12)
    u2 = u_safe * u_safe
    return (u2 + 2.0) / (u_safe * np.sqrt(u2 + 4.0))


def _solve_linear_2x2_pspl(flux_arr, err_arr, amp_arr):
    inv_var = 1.0 / (err_arr * err_arr)
    s_aa = float(np.sum(inv_var * amp_arr * amp_arr))
    s_a1 = float(np.sum(inv_var * amp_arr))
    s_11 = float(np.sum(inv_var))
    s_af = float(np.sum(inv_var * amp_arr * flux_arr))
    s_1f = float(np.sum(inv_var * flux_arr))
    det = (s_aa * s_11) - (s_a1 * s_a1)
    if det > 1e-15:
        fs = ((s_af * s_11) - (s_a1 * s_1f)) / det
        fb = ((s_aa * s_1f) - (s_a1 * s_af)) / det
    else:
        sqrt_w = np.sqrt(inv_var)
        design = np.column_stack([amp_arr * sqrt_w, sqrt_w])
        sol, _, _, _ = np.linalg.lstsq(design, flux_arr * sqrt_w, rcond=None)
        fs = float(sol[0])
        fb = float(sol[1])
    model = (fs * amp_arr) + fb
    resid = (flux_arr - model) / err_arr
    chi2 = float(np.sum(resid * resid))
    return fs, fb, model, chi2


# ---------------------------------------------------------------------
# NAME: Binary-Lens Caustic Topology Classifier
# FORMULA: q/(1+q)^2 = (1 - d_c^4)^3 / (27 d_c^8); d_w = (1+q^(1/3))^(3/2)/(1+q)^(1/2)
# WHAT IT DOES: Solves exact close/wide caustic boundaries and mirror seeds
# HOW IT HELPS: Classifies 2L1S geometry and seeds s <-> 1/s and binary mirrors
# QUANTITIES:
#   s         : Projected separation in Einstein radii (float > 0)
#   q         : Binary mass ratio (float > 0)
#   a_max_obs : Optional observed peak magnification for blend warning (float or None)
#   result    : Dictionary with d_c, d_w, topology, u_c, mirrors, and warning
# ---------------------------------------------------------------------
def classify_binary_topology(s, q, a_max_obs=None):
    # Step 1: Validate positive finite separation and mass ratio
    s_val = float(s)
    q_val = float(q)
    if (not math.isfinite(s_val)) or s_val <= 0.0:
        raise ValueError("s must be finite and positive.")
    if (not math.isfinite(q_val)) or q_val <= 0.0:
        raise ValueError("q must be finite and positive.")

    # Step 2: Solve exact Erdl & Schneider close boundary d_c and wide boundary d_w
    rhs_q = q_val / ((1.0 + q_val) * (1.0 + q_val))
    if abs(q_val - 1.0) <= 1e-15:
        d_c = 2.0 ** (-0.5)
    else:
        def _close_residual(dc_cand):
            dc4 = dc_cand ** 4
            dc8 = dc4 * dc4
            num = (1.0 - dc4) ** 3
            return (num / (27.0 * dc8)) - rhs_q

        d_c = float(
            scipy.optimize.brentq(
                _close_residual,
                1e-6,
                1.0 - 1e-12,
                xtol=1e-13,
                rtol=1e-13
            )
        )

    d_w = float(((1.0 + (q_val ** (1.0 / 3.0))) ** 1.5) / math.sqrt(1.0 + q_val))

    # Step 3: Classify caustic regime and compute planetary and binary mirrors
    if s_val < d_c:
        topology = "close"
    elif s_val > d_w:
        topology = "wide"
    else:
        topology = "resonant"

    u_c = s_val - (1.0 / s_val)
    s_mirror = 1.0 / s_val
    s_w = (1.0 / s_val) * math.sqrt(1.0 + q_val)

    # Step 4: Flag low-magnification blend or multi-lens degeneracy risk
    blend_warning = False
    warning_msg = ""
    if a_max_obs is not None:
        amax_val = float(a_max_obs)
        if not math.isfinite(amax_val):
            raise ValueError("a_max_obs must be finite when provided.")
        if amax_val < LOW_AMAX_BLEND_THRESH:
            blend_warning = True
            warning_msg = (
                "Observed A_max < 3.0: strong blend and multi-lens/binary-source "
                "degeneracy risk."
            )

    return {
        "s": s_val,
        "q": q_val,
        "d_c": float(d_c),
        "d_w": float(d_w),
        "topology": topology,
        "u_c": float(u_c),
        "s_mirror": float(s_mirror),
        "s_planetary_mirror": float(s_mirror),
        "s_w": float(s_w),
        "s_binary_mirror": float(s_w),
        "blend_warning": blend_warning,
        "warning": warning_msg,
    }


# ---------------------------------------------------------------------
# NAME: Microlens Physical Weighing Solver
# FORMULA: M = theta_E / (kappa * pi_E); pi_rel = theta_E * pi_E; D_l = 1/(pi_rel + 1/D_s)
# WHAT IT DOES: Converts theta_E and pi_E observables into lens mass and distance
# HOW IT HELPS: Infers physical M, D_l, r_E, r_perp, and M_p in standard astrometry units
# QUANTITIES:
#   theta_E_mas   : Angular Einstein radius in mas (optional float)
#   pi_E          : Microlens parallax scalar magnitude (optional float)
#   mu_rel_mas_yr : Relative lens-source proper motion in mas/yr (optional float)
#   t_E_days      : Einstein crossing time in days (optional float)
#   q             : Companion-to-host mass ratio (optional float)
#   s             : Projected separation in Einstein radii (optional float)
#   D_s_kpc       : Source distance in kpc (default 8.0)
#   theta_star_mas: Angular source radius in mas (optional float)
#   rho           : Dimensionless finite-source radius theta_*/theta_E (optional float)
#   result        : Dictionary of derived physical parameters (dict)
# ---------------------------------------------------------------------
def solve_lens_physical_params(
    theta_E_mas=None,
    pi_E=None,
    mu_rel_mas_yr=None,
    t_E_days=None,
    q=None,
    s=None,
    D_s_kpc=8.0,
    theta_star_mas=None,
    rho=None
):
    # Step 1: Validate supplied source distance and optional positive scalars
    ds_val = float(D_s_kpc)
    if (not math.isfinite(ds_val)) or ds_val <= 0.0:
        raise ValueError("D_s_kpc must be finite and positive.")

    def _opt_pos(val, label):
        if val is None:
            return None
        parsed = float(val)
        if (not math.isfinite(parsed)) or parsed <= 0.0:
            raise ValueError(label + " must be finite and positive.")
        return parsed

    te_mas_in = _opt_pos(theta_E_mas, "theta_E_mas")
    pie_val = _opt_pos(pi_E, "pi_E")
    mu_val = _opt_pos(mu_rel_mas_yr, "mu_rel_mas_yr")
    te_days_val = _opt_pos(t_E_days, "t_E_days")
    q_val = _opt_pos(q, "q")
    s_val = _opt_pos(s, "s")
    tstar_val = _opt_pos(theta_star_mas, "theta_star_mas")
    rho_val = _opt_pos(rho, "rho")

    # Step 2: Determine angular Einstein radius theta_E (mas) from available inputs
    theta_e_val = None
    theta_e_source = "unavailable"
    if te_mas_in is not None:
        theta_e_val = te_mas_in
        theta_e_source = "direct"
    elif tstar_val is not None and rho_val is not None:
        theta_e_val = tstar_val / rho_val
        theta_e_source = "theta_star_over_rho"
    elif mu_val is not None and te_days_val is not None:
        theta_e_val = mu_val * (te_days_val / DAYS_PER_JULIAN_YEAR)
        theta_e_source = "mu_rel_t_E"

    if mu_val is None and theta_e_val is not None and te_days_val is not None:
        mu_val = theta_e_val / (te_days_val / DAYS_PER_JULIAN_YEAR)

    # Step 3: Invert theta_E and pi_E into physical mass, parallax, distance, and AU scales
    r_e_tilde_au = None
    mass_msun = None
    pi_rel_mas = None
    d_l_kpc = None
    r_e_au = None
    r_perp_au = None
    m_p_mearth = None

    if pie_val is not None:
        r_e_tilde_au = 1.0 / pie_val
        if theta_e_val is not None:
            mass_msun = theta_e_val / (KAPPA_MAS_PER_MSUN * pie_val)
            pi_rel_mas = theta_e_val * pie_val
            d_l_kpc = 1.0 / (pi_rel_mas + (1.0 / ds_val))
            r_e_au = d_l_kpc * theta_e_val
            if s_val is not None:
                r_perp_au = s_val * r_e_au
            if q_val is not None:
                m_p_mearth = q_val * mass_msun * EARTH_MASSES_PER_MSUN

    return {
        "theta_E_mas": theta_e_val,
        "theta_E_source": theta_e_source,
        "pi_E": pie_val,
        "pi_rel_mas": pi_rel_mas,
        "r_E_tilde_AU": r_e_tilde_au,
        "M_Msun": mass_msun,
        "D_l_kpc": d_l_kpc,
        "D_s_kpc": ds_val,
        "r_E_AU": r_e_au,
        "r_perp_AU": r_perp_au,
        "M_p_Mearth": m_p_mearth,
        "mu_rel_mas_yr": mu_val,
        "t_E_days": te_days_val,
        "q": q_val,
        "s": s_val,
    }


# ---------------------------------------------------------------------
# NAME: Binary-Source 1L2S Linear Least-Squares Fitter
# FORMULA: F(t) = F_s1 * A(u_1(t)) + F_s2 * A(u_2(t)) + F_b
# WHAT IT DOES: Solves weighted 3x3 normal equations and compares against 1L1S PSPL
# HOW IT HELPS: Flags smooth positive binary-source false positives quickly
# QUANTITIES:
#   t, flux, err : 1D time, flux, and positive uncertainty arrays
#   t0_1, u0_1   : Primary source peak time (d) and impact parameter
#   t0_2, u0_2   : Secondary source peak time (d) and impact parameter
#   tE           : Shared Einstein crossing timescale in days (float > 0)
#   result       : Dictionary with fluxes, chi2, delta_chi2, model, and FP flag
# ---------------------------------------------------------------------
def fit_binary_source_1l2s(t, flux, err, t0_1, u0_1, t0_2, u0_2, tE):
    # Step 1: Validate inputs and filter finite measurements with positive errors
    te_val = float(tE)
    if (not math.isfinite(te_val)) or te_val <= 0.0:
        raise ValueError("tE must be finite and positive.")

    t_arr = np.asarray(t, dtype=np.float64)
    f_arr = np.asarray(flux, dtype=np.float64)
    e_arr = np.asarray(err, dtype=np.float64)
    if t_arr.ndim != 1 or f_arr.ndim != 1 or e_arr.ndim != 1:
        raise ValueError("t, flux, and err must be 1D arrays.")
    if len(t_arr) != len(f_arr) or len(t_arr) != len(e_arr):
        raise ValueError("t, flux, and err must have equal length.")

    good = np.isfinite(t_arr) & np.isfinite(f_arr) & np.isfinite(e_arr) & (e_arr > 0.0)
    t_g = t_arr[good]
    f_g = f_arr[good]
    e_g = e_arr[good]
    if len(t_g) < 4:
        raise ValueError("Need at least 4 finite points with positive errors for 1L2S fit.")

    # Step 2: Evaluate magnifications for source 1 and source 2 trajectories
    u1_min = max(abs(float(u0_1)), 1e-6)
    u2_min = max(abs(float(u0_2)), 1e-6)
    u1_arr = np.sqrt((u1_min * u1_min) + (((t_g - float(t0_1)) / te_val) ** 2))
    u2_arr = np.sqrt((u2_min * u2_min) + (((t_g - float(t0_2)) / te_val) ** 2))
    a1_arr = _pspl_mag_vec(u1_arr)
    a2_arr = _pspl_mag_vec(u2_arr)

    # Step 3: Solve weighted 3x3 normal equations for (F_s1, F_s2, F_b)
    inv_var = 1.0 / (e_g * e_g)
    sqrt_w = np.sqrt(inv_var)
    design = np.column_stack([a1_arr, a2_arr, np.ones_like(a1_arr)])
    weighted_design = design * sqrt_w[:, None]
    ata = design.T @ (design * inv_var[:, None])
    aty = design.T @ (f_g * inv_var)

    use_lstsq = False
    try:
        cond_val = float(np.linalg.cond(ata))
        if (not math.isfinite(cond_val)) or cond_val > 1e12:
            use_lstsq = True
    except Exception:
        use_lstsq = True

    if use_lstsq:
        sol, _, _, _ = np.linalg.lstsq(weighted_design, f_g * sqrt_w, rcond=None)
    else:
        try:
            sol = np.linalg.solve(ata, aty)
        except np.linalg.LinAlgError:
            sol, _, _, _ = np.linalg.lstsq(weighted_design, f_g * sqrt_w, rcond=None)

    fs1 = float(sol[0])
    fs2 = float(sol[1])
    fb = float(sol[2])
    model_1l2s = (fs1 * a1_arr) + (fs2 * a2_arr) + fb
    resid_1l2s = (f_g - model_1l2s) / e_g
    chi2_1l2s = float(np.sum(resid_1l2s * resid_1l2s))

    # Step 4: Compare against best single-source PSPL fit on source 1 or source 2
    _, _, pspl_mod_1, chi2_pspl_1 = _solve_linear_2x2_pspl(f_g, e_g, a1_arr)
    _, _, pspl_mod_2, chi2_pspl_2 = _solve_linear_2x2_pspl(f_g, e_g, a2_arr)
    if chi2_pspl_1 <= chi2_pspl_2:
        chi2_pspl = chi2_pspl_1
        pspl_model = pspl_mod_1
    else:
        chi2_pspl = chi2_pspl_2
        pspl_model = pspl_mod_2

    delta_chi2 = chi2_pspl - chi2_1l2s
    both_positive = (fs1 > 0.0) and (fs2 > 0.0)
    is_fp = both_positive and (delta_chi2 >= BINARY_SOURCE_DCHI2_MIN)
    dof_val = max(len(t_g) - 3, 1)
    if fs1 > 0.0:
        q_flux = fs2 / fs1
    else:
        q_flux = None

    return {
        "fs1": fs1,
        "fs2": fs2,
        "fb": fb,
        "flux_ratio_qF": q_flux,
        "chi2": chi2_1l2s,
        "chi2_pspl": chi2_pspl,
        "delta_chi2": delta_chi2,
        "dof": dof_val,
        "reduced_chi2": chi2_1l2s / float(dof_val),
        "model": model_1l2s,
        "pspl_model": pspl_model,
        "both_sources_positive": both_positive,
        "is_binary_source_fp": is_fp,
    }


# ---------------------------------------------------------------------
# NAME: Finite-Source Point-Lens FFP Magnification Evaluator
# FORMULA: A(t) = VBMicrolensing.ESPLMag2(u(t), rho) with linear LD a1 = u1
# WHAT IT DOES: Evaluates finite-source single-lens magnification via VBMicrolensing
# HOW IT HELPS: Models peak smoothing for short-timescale free-floating planet events
# QUANTITIES:
#   t   : Observation time array in days (1D array-like)
#   t0  : Time of closest approach in days (float)
#   u0  : Impact parameter in Einstein radii (float)
#   tE  : Einstein crossing timescale in days (float > 0)
#   rho : Finite source radius in Einstein radii (float >= 0)
#   u1  : Linear limb-darkening coefficient passed to vbm.a1 (default 0.0)
#   mag : Finite-source magnification array (NumPy 1D float64 array)
# ---------------------------------------------------------------------
def evaluate_fspl_ffp(t, t0, u0, tE, rho, u1=0.0):
    te_val = float(tE)
    rho_val = float(rho)
    u1_val = float(u1)
    if (not math.isfinite(te_val)) or te_val <= 0.0:
        raise ValueError("tE must be finite and positive.")
    if (not math.isfinite(rho_val)) or rho_val < 0.0:
        raise ValueError("rho must be finite and non-negative.")
    if not math.isfinite(u1_val):
        raise ValueError("u1 must be finite.")

    t_arr = np.asarray(t, dtype=np.float64)
    if t_arr.ndim != 1:
        raise ValueError("t must be a 1D array.")
    if len(t_arr) == 0:
        return np.array([], dtype=np.float64)

    u0_abs = abs(float(u0))
    u_arr = np.sqrt((u0_abs * u0_abs) + (((t_arr - float(t0)) / te_val) ** 2))

    vbm = VBMicrolensing.VBMicrolensing()
    vbm.a1 = u1_val

    mag_out = np.empty(len(u_arr), dtype=np.float64)
    idx = 0
    while idx < len(u_arr):
        u_i = float(u_arr[idx])
        if not math.isfinite(u_i):
            mag_out[idx] = float("nan")
        elif rho_val > 0.0:
            mag_out[idx] = float(vbm.ESPLMag2(u_i, rho_val))
        else:
            mag_out[idx] = float(vbm.PSPLMag(max(u_i, 1e-12)))
        idx = idx + 1
    return mag_out


# ---------------------------------------------------------------------
# NAME: Short-Timescale Finite-Source FFP Classifier
# FORMULA: short_ffp = (0 < t_E < 2.0 d) and (dchi2 >= 36) and (a_max >= 1.05)
# WHAT IT DOES: Classifies <2-day microlensing events as finite- or point-source FFPs
# HOW IT HELPS: Screens Roman and ground high-cadence free-floating planet candidates
# QUANTITIES:
#   t_E_days : Fitted Einstein timescale in days (float)
#   rho      : Finite source radius in Einstein radii (float)
#   dchi2    : Delta chi-squared versus constant baseline (float)
#   a_max    : Peak magnification (float)
#   report   : Dictionary with decision label and boolean gate diagnostics
# ---------------------------------------------------------------------
def classify_short_ffp_candidate(
    t_E_days,
    rho,
    dchi2,
    a_max,
    peak_sig=None,
    t_E_err=None,
    reduced_chi2=None,
    z_min=None,
    a_max_model=None,
    has_two_sided_bracket=None,
    n_pos_3sig=None,
    fspl_peak_mag=None
):
    te_val = float(t_E_days)
    rho_val = float(rho)
    dchi2_val = float(dchi2)
    amax_val = float(a_max)

    is_finite_inputs = (
        math.isfinite(te_val)
        and math.isfinite(rho_val)
        and math.isfinite(dchi2_val)
        and math.isfinite(amax_val)
    )
    if not is_finite_inputs:
        raise ValueError("t_E_days, rho, dchi2, and a_max must be finite numbers.")

    is_peak_strong = True
    if peak_sig is not None:
        try:
            peak_sig_val = float(peak_sig)
            is_peak_strong = math.isfinite(peak_sig_val) and (peak_sig_val >= SHORT_FFP_PEAK_SIGMA_MIN)
        except Exception:
            is_peak_strong = False

    is_te_constrained = True
    if t_E_err is not None:
        try:
            te_err_val = float(t_E_err)
            is_te_constrained = math.isfinite(te_err_val) and (te_err_val >= 0.0) and (te_err_val < te_val)
        except Exception:
            is_te_constrained = False

    is_prior_wall_bad = False
    if reduced_chi2 is not None:
        try:
            rchi2_val = float(reduced_chi2)
            if not math.isfinite(rchi2_val):
                is_prior_wall_bad = True
            elif (te_val <= SHORT_FFP_TE_WALL_DAYS) and (rchi2_val > SHORT_FFP_WALL_RCHI2_MAX):
                is_prior_wall_bad = True
        except Exception:
            is_prior_wall_bad = True
    if (te_val <= SHORT_FFP_TE_WALL_DAYS) and (has_two_sided_bracket is not None) and (not bool(has_two_sided_bracket)):
        is_prior_wall_bad = True

    has_min_pos_epochs = True
    if n_pos_3sig is not None:
        if isinstance(n_pos_3sig, bool):
            has_min_pos_epochs = False
        else:
            try:
                n_pos_val = float(n_pos_3sig)
                has_min_pos_epochs = math.isfinite(n_pos_val) and (n_pos_val >= float(SHORT_FFP_POS_EPOCHS_MIN))
            except Exception:
                has_min_pos_epochs = False

    has_deep_neg_drop = False
    if z_min is not None:
        try:
            zmin_val = float(z_min)
            if (not math.isfinite(zmin_val)) or (zmin_val <= SHORT_FFP_NEG_DROP_Z_MIN):
                has_deep_neg_drop = True
        except Exception:
            has_deep_neg_drop = True

    is_gap_extrapolated = False
    peak_mod_check = None
    if a_max_model is not None:
        try:
            amax_mod_val = float(a_max_model)
            if not math.isfinite(amax_mod_val):
                is_gap_extrapolated = True
            else:
                peak_mod_check = amax_mod_val
        except Exception:
            is_gap_extrapolated = True
    if fspl_peak_mag is not None:
        try:
            fspl_pk_val = float(fspl_peak_mag)
            if not math.isfinite(fspl_pk_val):
                is_gap_extrapolated = True
            elif peak_mod_check is None or fspl_pk_val > peak_mod_check:
                peak_mod_check = fspl_pk_val
        except Exception:
            is_gap_extrapolated = True
    if (not is_gap_extrapolated) and (peak_mod_check is not None):
        is_huge_extrap = (
            (peak_mod_check > (SHORT_FFP_MODEL_OBS_RATIO_MAX * max(amax_val, 1e-6)))
            and (peak_mod_check > SHORT_FFP_MODEL_EXTRAP_MIN)
        )
        if is_huge_extrap and (has_two_sided_bracket is None or (not bool(has_two_sided_bracket))):
            is_gap_extrapolated = True

    is_short = (te_val > 0.0) and (te_val < SHORT_FFP_TE_MAX_DAYS)
    is_significant = (
        (dchi2_val >= SHORT_FFP_DCHI2_MIN)
        and (amax_val >= SHORT_FFP_AMAX_MIN)
        and is_peak_strong
        and has_min_pos_epochs
        and is_te_constrained
        and (not is_prior_wall_bad)
        and (not has_deep_neg_drop)
        and (not is_gap_extrapolated)
    )
    is_finite_source = rho_val >= SHORT_FFP_FINITE_RHO_MIN
    is_ffp = is_short and is_significant

    if is_ffp and is_finite_source:
        decision = "short_ffp_finite_source"
    elif is_ffp:
        decision = "short_ffp_point_source"
    else:
        decision = "not_short_ffp"

    return {
        "decision": decision,
        "is_ffp_candidate": is_ffp,
        "is_short_timescale": is_short,
        "is_finite_source": is_finite_source,
        "is_significant": is_significant,
        "is_prior_wall_bad": is_prior_wall_bad,
        "has_min_pos_epochs": has_min_pos_epochs,
        "has_deep_neg_drop": has_deep_neg_drop,
        "is_gap_extrapolated": is_gap_extrapolated,
        "t_E_days": te_val,
        "rho": rho_val,
        "dchi2": dchi2_val,
        "a_max": amax_val,
    }
