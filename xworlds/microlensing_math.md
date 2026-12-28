# Microlensing Math Mathematical Specification

## Execution Flow

```text
Input light curve (t, F, σ_F, seeing, sky)
  ↓
_clean_microlensing_photometry()
_estimate_outer_baseline()
_prepare_pspl_fit_context()
  ├─ [N < 12] → _build_short_pspl_result()
  └─ [N ≥ 12]
       ↓
     _optimize_pspl_map() + error renormalization
       ↓
     fit_pspl_emcee() / fit_pspl_nested()
       ├─ vb_pspl_magnification() → A(t)
       └─ solve_linear_blending() → (F_s, F_b)
       ↓
     _finalize_pspl_fit_result() → (θ_best, χ²/dof)
       ↓
     [t_E ≥ 40 d & RA/Dec] → fit_pspl_parallax()
       └─ vb_pspl_parallax_magnification()
       ↓
     classify_microlensing_event()
       ├─ [BaseMAD>2.2 or |SeeR|>0.3] → pspl_normal
       ├─ [wing cluster] → microlensing_wing_anomaly
       ├─ [FFP gate] → ffp_candidate
       ├─ [core cluster] → microlensing_anomaly
       ├─ [Δχ²_πE ≥ 25 or z_auto ≥ 4 & χ²/dof ≥ 1.3]
       │    └─ microlensing_parallax_anomaly
       └─ [otherwise] → pspl_normal
```

## Equations and Function Reference

### `_clean_microlensing_photometry(t_arr, flux_arr, err_arr, seeing, sky)`

Filters non-finite points, non-positive errors, and extreme bad-seeing or bad-sky frames.

```text
keep = finite(t,F,σ) ∧ (σ > 0) ∧ (F > 0)
mask_see = (see > P₉₈) ∨ (see > 3.0·med(see))
```

- **P₉₈** (px): 98th percentile seeing threshold.
- **med(see)** (px): Median seeing width across valid frames.

### `vb_pspl_magnification(t_arr, t0, u0, tE)`

Evaluates Point-Source Point-Lens magnification via compiled VBMicrolensing.

```text
u(t) = √( u₀² + ((t − t₀) / t_E)² )

           u² + 2
A(u) = ─────────────
       u · √(u² + 4)
```

- **t** (d): Observation epoch.
- **t₀** (d): Epoch of closest lens-source approach.
- **u₀** (R_E): Minimum impact parameter in Einstein radii.
- **t_E** (d): Einstein radius crossing timescale.
- **A(u)** (dimensionless): Paczynski single-lens magnification.

### `vb_pspl_parallax_magnification(t_arr, t0, u0, tE, piEN, piEE, ra_deg, dec_deg, t0_par)`

Evaluates annual microlensing parallax PSPL magnification using Sun ephemeris.

```text
t' = t − 2450000  (when t > 2400000)
u(t') = √( u₁(t')² + u₂(t')² )
u_vec(t') = u_0_vec(t') + δu_Earth(t'; π_E)
```

- **t'** (d): Shifted heliocentric epoch HJD - 2450000.
- **π_E,N** (dimensionless): North component of microlens parallax vector.
- **π_E,E** (dimensionless): East component of microlens parallax vector.

### `solve_linear_blending(flux_arr, err_arr, amp_arr)`

Solves analytical weighted normal equations for unlensed source flux and blend flux.

```text
F_model(t) = F_s · A(t) + F_b
```

```text
            1
w_i = ────────────────
      max(σ_i², 1e-10)
```

```text
┌                  ┐ ┌     ┐   ┌            ┐
│ Σ w·A²    Σ w·A  │ │ F_s │   │ Σ w·A·f    │
│                  │ │     │ = │            │
│ Σ w·A     Σ w    │ │ F_b │   │ Σ w·f      │
└                  ┘ └     ┘   └            ┘
```

- **F_s** (dimensionless): Normalized unlensed source flux.
- **F_b** (dimensionless): Normalized unresolved blend flux.
- **f_i** (dimensionless): Normalized observed flux at epoch t_i.
- **σ_i** (dimensionless): Normalized photometric flux uncertainty.

### `_optimize_pspl_map(context)`

Minimizes chi-squared via multi-start Nelder-Mead and Powell polish with 4-sigma clipping.

```text
                N  ┌                      ┐2
χ²(θ) = min     Σ  │ f_i − (F_s·A_i + F_b) │
       F_s,F_b i=1 │          σ_i         │
                   └                      ┘
```

- **θ** (vector): Nonlinear vector (ln u₀, ln t_E, t₀).
- **χ²(θ)** (dimensionless): Minimum chi-squared at optimal blend.

### `_prepare_pspl_fit_context(t_arr, flux_arr, err_arr, t0_init, u0_init, tE_init, seeing, sky)`

Normalizes baseline flux, rescales photometric errors with floor, and builds likelihood.

```text
σ_new,i = k · √( σ_i² + e_min² ),  k ≥ 1.0
```

```text
F_base = median( F[ |t − t₀| > max(2·t_E, 5 d) ] )
```

```text
              N    ┌                     ┐2
         1         │ f_i − F_model(t_i;θ) │
ln L = − ─ ·  Σ    │ ──────────────────── │
         2   i=1   │        σ_new,i       │
                   └                     ┘
```

- **e_min** (flux): Normalized photometric error floor (0.003).
- **k** (dimensionless): Baseline reduced chi-squared scale factor.
- **σ_new,i** (flux): Renormalized photometric flux uncertainty.
- **F_base** (flux): Median unmagnified outer-wing baseline flux.
- **ln L** (dimensionless): Gaussian log-likelihood at optimal blend.

### `fit_pspl_emcee(t_arr, flux_arr, err_arr, t0_init, u0_init, tE_init, nwalkers, nburn, nsteps, time_limit_s, seed, seeing, sky, fit_profile, ra_deg, dec_deg, fit_parallax)`

Samples bounded priors over PSPL parameters and selects minimum-chi2 plotted curve.

```text
ln p(θ | D) = ln L(θ) + ln π(θ)
θ_best = argmin_{θ in map ∪ chain} χ²(θ)
```

```text
         F_s
f_s = ─────────
      F_s + F_b
```

- **θ_best** (vector): Minimum chi-squared sample for plotting.
- **f_s** (dimensionless): Fractional source flux contribution.

### `fit_pspl_nested(t_arr, flux_arr, err_arr, t0_init, u0_init, tE_init, nlive, maxcall, dlogz, time_limit_s, seed, seeing, sky, fit_profile, ra_deg, dec_deg, fit_parallax)`

Transforms unit-cube coordinates to physical priors and computes Bayesian evidence via dynesty.

```text
θ_k = θ_k,lo + u_k · (θ_k,hi − θ_k,lo)
u_k ∈ [0, 1]
```

```text
Z = ∫ L(θ) · π(θ) dθ
```

- **u_k** (dimensionless): Unit hypercube prior coordinate for parameter k.
- **ln Z** (dimensionless): Marginal log-evidence from nested sampling.

### `fit_pspl_parallax(t_arr, flux_arr, err_arr, ra_deg, dec_deg, static_fit, ml_sampler, fit_profile, seed, seeing, sky)`

Fits 5D annual parallax on +u0 and -u0 branches and evaluates delta-chi2 and delta-lnZ.

```text
Δχ²_πE = χ²_PSPL − χ²_(PSPL+πE)
ΔlnZ_πE = ln Z_(PSPL+πE) − ln Z_PSPL
π_E,N, π_E,E ∈ [−1.5, 1.5]
```

- **Δχ²_πE** (dimensionless): Chi-squared gain from annual parallax.
- **ΔlnZ_πE** (dimensionless): Bayesian log-evidence gain from parallax.

### `classify_microlensing_event(t_arr, flux_norm, err_norm, pspl_params, pspl_model, seeing, sky)`

Evaluates MAD rescaling, core/wing anomaly clusters, FFP gate, and lag-1 autocorrelation.

```text
      Σ (z_i − z_bar)(z_(i+1) − z_bar)
r₁ = ────────────────────────────────
           Σ (z_i − z_bar)²

z_auto = r₁ · √(N_win)
```

```text
         f_i − F_model,i
σ_resc = ──────────────────────────
         σ_i · max(1.0, BaseMAD)
```

```text
              χ²_flat − χ²_PSPL
Δχ²_scaled = ────────────────────
             max(1.0, BaseMAD)²
```

- **r₁** (dimensionless): Lag-1 residual autocorrelation inside 2*t_E.
- **z_auto** (sigma): Autocorrelation significance statistic.
- **BaseMAD** (dimensionless): Baseline standardized residual scale factor.
- **σ_resc** (dimensionless): Error-rescaled residual significance.

### `save_posterior_corner_plot(samples, labels, out_path, target_name, sampler_used, logz, logz_err)`

Computes 16th/50th/84th marginal quantiles and 68%/95% 2D enclosed-mass density contours.

```text
           Σ (j=1..k) h_(j)
CDF(k) = ──────────────────── ∈ {0.68, 0.95}
             Σ (all) h_j
```

- **h_(j)** (counts): 2D histogram bin count sorted in descending order.

## Active Parameters and Thresholds

- **U0_MIN** (`u₀,min`) = `0.0001` R_E — Minimum impact parameter bound.
- **U0_MAX** (`u₀,max`) = `2.5` R_E — Maximum impact parameter bound.
- **TE_MIN_DAYS** (`t_E,min`) = `0.05` d — Minimum Einstein crossing timescale.
- **TE_MAX_DAYS** (`t_E,max`) = `500.0` d — Maximum Einstein crossing timescale.
- **ERR_FLOOR_NORM** (`e_min`) = `0.003` flux — Normalized photometric error floor.
- **PARALLAX_BOUND_ABS** (`|π_E|_max`) = `1.5` dimensionless — Uniform parallax component bound.
- **PARALLAX_TE_MIN_DAYS** (`t_E,πE`) = `40.0` d — Timescale threshold for auto parallax fit.
- **PARALLAX_DCHI2_MIN** (`Δχ²_πE,min`) = `25.0` dimensionless — Chi-squared gain threshold for parallax.
- **PARALLAX_DLNZ_MIN** (`ΔlnZ_πE,min`) = `5.0` dimensionless — Log-evidence gain threshold for parallax.
- **AUTOCORR_Z_MIN** (`z_auto,min`) = `4.0` sigma — Lag-1 residual autocorrelation threshold.
- **AUTOCORR_RCHI2_MIN** (`χ²_ν,min`) = `1.3` dimensionless — Reduced chi-squared floor for autocorrelation.
- **T0_PAD_MIN_DAYS** (`Δt₀,min`) = `5.0` d — Minimum peak-time padding beyond baseline.
- **T0_PAD_SPAN_FRAC** (`f_span`) = `0.25` dimensionless — Baseline-span fraction for t₀ prior padding.
- **MIN_FIT_POINTS** (`N_min`) = `12` points — Minimum valid epochs required for PSPL fit.
- **FS_MIN** (`F_s,min`) = `0.01` dimensionless — Minimum physical source flux bound.
- **FB_MIN** (`F_b,min`) = `-0.5` dimensionless — Minimum physical blend flux bound.
- **F_TOTAL_MIN** (`(F_s+F_b)_min`) = `0.2` dimensionless — Minimum total baseline flux sum.
- **EMCEE_WALKERS_MIN** (`N_walk,min`) = `6` walkers — Minimum emcee ensemble walker count.
- **EMCEE_WALKERS_MAX** (`N_walk,max`) = `32` walkers — Maximum emcee ensemble walker count.
- **EMCEE_BURN_FRAC** (`f_burn`) = `0.3` dimensionless — Post-production burn-in discard fraction.
- **DYNESTY_NLIVE_DEFAULT** (`N_live`) = `60` points — Default dynesty live point count.
- **DYNESTY_MAXCALL_DEFAULT** (`N_call,max`) = `6000` calls — Default dynesty likelihood evaluation limit.
- **DYNESTY_DLOGZ_DEFAULT** (`ΔlnZ_stop`) = `0.5` dimensionless — Default dynesty evidence tolerance.
- **MAD_SCALE_FACTOR** (`k_MAD`) = `1.4826` dimensionless — Gaussian consistency factor for MAD.
- **BASE_MAD_VAR_MAX** (`BaseMAD_max`) = `2.2` dimensionless — Variable baseline rejection threshold.
- **SEEING_CORR_MAX** (`|r_see|_max`) = `0.3` dimensionless — Seeing-flux correlation rejection threshold.
- **CLUSTER_3SIG_THRESH** (`σ₃`) = `3.0` sigma — Residual threshold for 3-point anomaly cluster.
- **CLUSTER_45SIG_THRESH** (`σ₄.₅`) = `4.5` sigma — Residual threshold for 2-point anomaly cluster.
- **CLUSTER_MIN_CHI2** (`χ²_anom,min`) = `50.0` dimensionless — Minimum contiguous cluster chi-squared.
- **CORE_PEAK_SIGMA_MIN** (`σ_core,min`) = `5.0` sigma — Minimum core cluster peak significance.
- **WING_PEAK_SIGMA_MIN** (`σ_wing,min`) = `4.5` sigma — Minimum wing cluster peak significance.
- **FFP_TE_MAX_DAYS** (`t_E,FFP`) = `3.0` d — Maximum Einstein timescale for FFP candidates.
- **FFP_DCHI2_MIN** (`Δχ²_FFP,min`) = `36.0` dimensionless — Minimum scaled delta chi-squared for FFP.
- **FFP_MAX_MAG_MIN** (`A_FFP,min`) = `1.05` dimensionless — Minimum peak magnification for FFP.

## Model Scope

### Implemented Effects

- Point-Source Point-Lens (PSPL) and annual microlensing parallax (PSPL + π_E) via VBMicrolensing.
- Pre-fit seeing/sky cleaning, multi-start MAP optimization, and photometric error renormalization.
- Exact linear flux-blending separation (F_s, F_b) per likelihood call.
- Fast and accurate profiles for emcee MCMC and dynesty Nested Sampling with ln(Z).
- Baseline MAD rescaling, lag-1 residual autocorrelation, core/wing anomaly clustering, and FFP gate.

### Unmodeled Physical Effects

- Full binary-lens (2L1S) or triple-lens caustic parameter inversion.
- Finite-source limb-darkening effects (ρ) and satellite space parallax.
- Orbital xallarap and Gaussian-process correlated red noise in likelihoods.
