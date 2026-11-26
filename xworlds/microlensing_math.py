# =====================================================================
# FILE: microlensing_math.py
# WHAT IT IS: VBMicrolensing and emcee MCMC microlensing engine
# WHAT IT DOES: Fits blended PSPL models and detects FFP and wing anomalies
# HOW IT HELPS: Classifies live OGLE EWS and Roman microlensing events cleanly
# =====================================================================

import math
import time
import numpy as np
import VBMicrolensing
import emcee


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
    safe_u0 = max(float(u0), 1e-4)
    safe_tE = max(float(tE), 0.05)
    t_list = np.asarray(t_arr, dtype=np.float64).tolist()
    if len(t_list) == 0:
        return np.array([], dtype=np.float64)

    # Step 2: Evaluate exact PSPL curve via compiled VBMicrolensing backend
    vbm = VBMicrolensing.VBMicrolensing()
    res = vbm.PSPLLightCurve([math.log(safe_u0), math.log(safe_tE), float(t0)], t_list)
    a_arr = np.asarray(res[0], dtype=np.float64)
    return a_arr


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
    if fs <= 0.01 or fb < -0.5 or (fs + fb) <= 0.2:
        return 1.0, 0.0, False

    return float(fs), float(fb), True


def _estimate_outer_baseline(t_arr, flux_arr, t0_est, tE_est):
    dt_wing = np.abs(t_arr - float(t0_est))
    wing_mask = dt_wing > max(2.0 * float(tE_est), 5.0)
    if int(np.sum(wing_mask)) >= 12:
        f_base = float(np.median(flux_arr[wing_mask]))
    else:
        n_pts = len(flux_arr)
        edge_n = max(4, n_pts // 10)
        edge_vals = np.concatenate([flux_arr[:edge_n], flux_arr[(n_pts - edge_n):]])
        f_base = float(np.median(edge_vals))
    if (not math.isfinite(f_base)) or f_base <= 0.0:
        f_base = 1.0
    return f_base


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


# ---------------------------------------------------------------------
# NAME: Mobile-Bounded emcee + VBMicrolensing PSPL Fitter
# FORMULA: ln_P = -0.5 * sum(((f_norm - (fs*A + fb)) / err_norm)^2)
# WHAT IT DOES: Runs bounded emcee walkers over VBMicrolensing PSPL parameters
# HOW IT HELPS: Delivers posterior tE uncertainties in under 2 seconds per target
# QUANTITIES:
#   t_arr        : Time stamps in days (NumPy 1D array of float64, d)
#   flux_arr     : Observed relative flux array (NumPy 1D array of float64)
#   err_arr      : Relative flux error array (NumPy 1D array of float64)
#   t0_init      : Optional prior peak time guess in days (float or None)
#   u0_init      : Optional prior impact parameter guess (float or None)
#   tE_init      : Optional prior Einstein time guess in days (float or None)
#   nwalkers     : Number of emcee walkers (capped at 12 for mobile RAM)
#   nburn        : Burn-in steps per walker (integer)
#   nsteps       : Production MCMC steps per walker (integer)
#   time_limit_s : Hard wall-clock limit in seconds (default 15.0, s)
#   fit_result   : Dictionary of posterior parameters, model arrays, and chi2 stats
# ---------------------------------------------------------------------
def fit_pspl_emcee(
    t_arr,
    flux_arr,
    err_arr,
    t0_init=None,
    u0_init=None,
    tE_init=None,
    nwalkers=8,
    nburn=25,
    nsteps=45,
    time_limit_s=15.0,
    seed=42
):
    # Step 1: Validate and sort time series chronologically
    t_raw = np.asarray(t_arr, dtype=np.float64)
    f_raw = np.asarray(flux_arr, dtype=np.float64)
    e_raw = np.asarray(err_arr, dtype=np.float64)
    good = np.isfinite(t_raw) & np.isfinite(f_raw) & np.isfinite(e_raw) & (e_raw > 0.0) & (f_raw > 0.0)
    t_c = t_raw[good]
    f_c = f_raw[good]
    e_c = e_raw[good]

    if len(t_c) < 12:
        ones = np.ones_like(t_raw, dtype=np.float64)
        return {
            "t0_days": 0.0,
            "u0": 1.0,
            "tE_days": 10.0,
            "tE_err": 5.0,
            "fs": 1.0,
            "fb": 0.0,
            "pspl_model": ones,
            "flux_norm": f_raw,
            "err_norm": e_raw,
            "resid_sigma": np.zeros_like(t_raw, dtype=np.float64),
            "chi2_pspl": 0.0,
            "chi2_flat": 0.0,
            "delta_chi2_vs_flat": 0.0,
            "max_mag": 1.0
        }

    order = np.argsort(t_c)
    t_s = t_c[order]
    f_s = f_c[order]
    e_s = e_c[order]

    # Step 2: Estimate coarse peak geometry and normalize outer wing baseline to 1.0
    t_min = float(t_s[0])
    t_max = float(t_s[-1])
    t_span = max(t_max - t_min, 1.0)
    peak_idx = int(np.argmax(f_s))
    if t0_init is not None and math.isfinite(float(t0_init)):
        t0_guess = float(t0_init)
    else:
        t0_guess = float(t_s[peak_idx])

    if tE_init is not None and float(tE_init) > 0.05:
        tE_guess = min(max(float(tE_init), 0.1), 400.0)
    else:
        tE_guess = min(max(0.12 * t_span, 0.8), 25.0)

    f_base = _estimate_outer_baseline(t_s, f_s, t0_guess, tE_guess)
    flux_norm = f_s / f_base
    err_norm = e_s / f_base

    if u0_init is not None and 1e-4 <= float(u0_init) <= 2.0:
        u0_guess = float(u0_init)
    else:
        a_peak = max(float(np.max(flux_norm)), 1.05)
        u0_guess = min(max(1.0 / math.sqrt(max(a_peak * a_peak - 1.0, 0.1)), 0.01), 1.2)

    # Step 3: Refine initial tE scale with quick 4-point coarse scan for FFP vs wide lensing
    vbm = VBMicrolensing.VBMicrolensing()
    t_list = t_s.tolist()
    best_chi2_init = 1e30
    te_grid = (0.8, 1.8, 10.0, 35.0, tE_guess)
    for te_cand in te_grid:
        if 0.05 <= te_cand <= 450.0:
            a_cand = np.asarray(
                vbm.PSPLLightCurve([math.log(u0_guess), math.log(te_cand), t0_guess], t_list)[0],
                dtype=np.float64
            )
            fs_c, fb_c, ok_c = solve_linear_blending(flux_norm, err_norm, a_cand)
            if ok_c:
                mod_c = (fs_c * a_cand) + fb_c
                chi2_c = float(np.sum(((flux_norm - mod_c) / err_norm) ** 2))
                if chi2_c < best_chi2_init:
                    best_chi2_init = chi2_c
                    tE_guess = te_cand

    # Step 4: Configure bounded emcee walkers and enforce mobile time deadline
    safe_walkers = max(6, min(int(nwalkers), 12))
    safe_burn = max(8, min(int(nburn), 35))
    safe_steps = max(12, min(int(nsteps), 55))
    t_deadline = time.time() + max(float(time_limit_s), 2.0)

    t0_lo = t_min - max(5.0, 0.25 * t_span)
    t0_hi = t_max + max(5.0, 0.25 * t_span)
    lu_lo = math.log(1e-4)
    lu_hi = math.log(2.5)
    lt_lo = math.log(0.05)
    lt_hi = math.log(500.0)

    def log_prob(theta):
        lu_val = float(theta[0])
        lt_val = float(theta[1])
        t0_val = float(theta[2])
        if lu_val < lu_lo or lu_val > lu_hi:
            return -np.inf
        if lt_val < lt_lo or lt_val > lt_hi:
            return -np.inf
        if t0_val < t0_lo or t0_val > t0_hi:
            return -np.inf
        a_try = np.asarray(vbm.PSPLLightCurve([lu_val, lt_val, t0_val], t_list)[0], dtype=np.float64)
        fs_try, fb_try, ok_try = solve_linear_blending(flux_norm, err_norm, a_try)
        if not ok_try:
            return -np.inf
        mod_try = (fs_try * a_try) + fb_try
        z_res = (flux_norm - mod_try) / err_norm
        chi2_val = float(np.sum(z_res * z_res))
        if not math.isfinite(chi2_val):
            return -np.inf
        return -0.5 * chi2_val

    rng = np.random.RandomState(int(seed))
    center = np.array([math.log(u0_guess), math.log(tE_guess), t0_guess], dtype=np.float64)
    jitter = np.column_stack([
        rng.normal(0.0, 0.05, safe_walkers),
        rng.normal(0.0, 0.08, safe_walkers),
        rng.normal(0.0, max(0.05 * tE_guess, 0.05), safe_walkers)
    ])
    p0 = center + jitter
    p0[:, 0] = np.clip(p0[:, 0], lu_lo + 0.01, lu_hi - 0.01)
    p0[:, 1] = np.clip(p0[:, 1], lt_lo + 0.01, lt_hi - 0.01)
    p0[:, 2] = np.clip(p0[:, 2], t0_lo + 0.01, t0_hi - 0.01)

    sampler = emcee.EnsembleSampler(safe_walkers, 3, log_prob)
    state = sampler.run_mcmc(p0, safe_burn, progress=False)
    sampler.reset()

    chunk_size = 15
    steps_done = 0
    while steps_done < safe_steps:
        if time.time() > t_deadline and steps_done >= chunk_size:
            break
        n_run = min(chunk_size, safe_steps - steps_done)
        state = sampler.run_mcmc(state, n_run, progress=False)
        steps_done = steps_done + n_run

    # Step 5: Compute posterior medians, uncertainties, and final model residuals
    chain = sampler.get_chain(flat=True)
    if len(chain) > 0:
        med_theta = np.median(chain, axis=0)
        te_samples = np.exp(chain[:, 1])
        q16 = float(np.percentile(te_samples, 16.0))
        q84 = float(np.percentile(te_samples, 84.0))
        tE_err = max(0.5 * (q84 - q16), 0.01)
        u0_best = math.exp(float(med_theta[0]))
        tE_best = math.exp(float(med_theta[1]))
        t0_best = float(med_theta[2])
    else:
        u0_best = u0_guess
        tE_best = tE_guess
        t0_best = t0_guess
        tE_err = max(0.2 * tE_best, 0.05)

    a_best = vb_pspl_magnification(t_s, t0_best, u0_best, tE_best)
    fs_best, fb_best, ok_best = solve_linear_blending(flux_norm, err_norm, a_best)
    if not ok_best:
        fs_best = 1.0
        fb_best = 0.0
    pspl_model = (fs_best * a_best) + fb_best

    resid_sigma = (flux_norm - pspl_model) / err_norm
    chi2_pspl = float(np.sum(resid_sigma * resid_sigma))
    flat_med = float(np.median(flux_norm))
    z_flat = (flux_norm - flat_med) / err_norm
    chi2_flat = float(np.sum(z_flat * z_flat))
    delta_chi2_vs_flat = max(0.0, chi2_flat - chi2_pspl)
    max_mag = float(np.max(flux_norm))

    return {
        "t0_days": round(float(t0_best), 6),
        "u0": round(float(u0_best), 6),
        "tE_days": round(float(tE_best), 4),
        "tE_err": round(float(tE_err), 4),
        "fs": round(float(fs_best), 4),
        "fb": round(float(fb_best), 4),
        "t_sorted": t_s,
        "flux_norm": flux_norm,
        "err_norm": err_norm,
        "pspl_model": pspl_model,
        "resid_sigma": resid_sigma,
        "chi2_pspl": round(chi2_pspl, 2),
        "chi2_flat": round(chi2_flat, 2),
        "delta_chi2_vs_flat": round(delta_chi2_vs_flat, 2),
        "max_mag": round(max_mag, 4)
    }


# ---------------------------------------------------------------------
# NAME: Microlensing Planetary, Wing, and FFP Classifier
# FORMULA: wing_mask = abs(t - t0) > 1.5 * tE; ffp = (tE < 3.0 d)
# WHAT IT DOES: Evaluates PSPL residuals to classify wing, FFP, and caustic events
# HOW IT HELPS: Distinguishes wide planetary anomalies and FFPs from normal PSPLs
# QUANTITIES:
#   t_arr       : Time stamps array in days (NumPy 1D array of float64, d)
#   flux_norm   : Baseline-normalized flux array (NumPy 1D array of float64)
#   err_norm    : Baseline-normalized uncertainty array (NumPy 1D array of float64)
#   pspl_params : Parameter dict returned by fit_pspl_emcee (dict)
#   pspl_model  : Fitted blended PSPL flux model array (NumPy 1D array of float64)
#   report      : Classification dict containing decision and residual statistics
# ---------------------------------------------------------------------
def classify_microlensing_event(t_arr, flux_norm, err_norm, pspl_params, pspl_model):
    # Step 1: Extract fitted parameters and build residual significance vector
    t_s = np.asarray(t_arr, dtype=np.float64)
    f_n = np.asarray(flux_norm, dtype=np.float64)
    e_n = np.maximum(np.asarray(err_norm, dtype=np.float64), 1e-6)
    m_arr = np.asarray(pspl_model, dtype=np.float64)

    t0_val = float(pspl_params.get("t0_days", 0.0))
    tE_val = max(float(pspl_params.get("tE_days", 10.0)), 0.05)
    delta_chi2_flat = float(pspl_params.get("delta_chi2_vs_flat", 0.0))
    max_mag = float(pspl_params.get("max_mag", float(np.max(f_n))))

    resid_sigma = (f_n - m_arr) / e_n
    if len(resid_sigma) > 0:
        max_sig_full = float(np.max(np.abs(resid_sigma)))
    else:
        max_sig_full = 0.0
    all_sig_mask = (np.abs(resid_sigma) >= 2.5)
    run_pts, delta_chi2, run_max_sig = _contiguous_sigma_runs(
        all_sig_mask, resid_sigma, e_n, f_n, m_arr
    )

    # Step 2: Check for coherent anomalies specifically in outer wings |t - t0| > 1.5 * tE
    in_wings = (np.abs(t_s - t0_val) > (1.5 * tE_val))
    wing_flag_mask = in_wings & (np.abs(resid_sigma) >= 2.5)
    wing_run_pts, wing_delta_chi2, wing_max_sig = _contiguous_sigma_runs(
        wing_flag_mask, resid_sigma, e_n, f_n, m_arr
    )

    # Step 3: Assign exact scientific microlensing verdict cleanly
    is_wing_anom = (wing_run_pts >= 3) and (wing_max_sig >= 3.5) and (wing_delta_chi2 >= 36.0)
    is_ffp = (tE_val < 3.0) and (delta_chi2_flat >= 36.0) and (max_mag >= 1.05)
    is_core_anom = (run_pts >= 4) and (run_max_sig >= 4.0) and (delta_chi2 >= 50.0)

    if is_wing_anom:
        decision = "microlensing_wing_anomaly"
    elif is_ffp:
        decision = "ffp_candidate"
    elif is_core_anom:
        decision = "microlensing_anomaly"
    else:
        decision = "pspl_normal"

    if len(t_s) > 1:
        dt_days = float(np.median(np.diff(t_s)))
    else:
        dt_days = (30.0 / 1440.0)
    active_pts = max(run_pts, wing_run_pts)
    anom_days = float(active_pts) * dt_days
    anom_hours = anom_days * 24.0

    return {
        "decision": decision,
        "run_points": int(run_pts),
        "wing_run_points": int(wing_run_pts),
        "delta_chi2": round(float(delta_chi2), 2),
        "wing_delta_chi2": round(float(wing_delta_chi2), 2),
        "max_sigma": round(float(max_sig_full), 2),
        "wing_max_sigma": round(float(wing_max_sig), 2),
        "is_ffp": bool(is_ffp),
        "is_wing_anomaly": bool(is_wing_anom),
        "anom_duration_days": round(float(anom_days), 4),
        "anom_hours": round(float(anom_hours), 2),
        "resid_sigma": resid_sigma
    }
