# Transit Math Mathematical Specification

## Execution Flow

```text
Input light curve (t, F, σ_F)
  ↓
extract_orbit_gap_edges()
detrend_tess_orbit_segments()
  ↓
refine_local_ephemeris()
mask_primary_transits_with_error()
  ↓
trim_pre_bls_edges_and_gaps()
  ↓
compute_raw_variability_ratio()
box_least_squares_spectrum() → (P, t₀, δ, SDE)
  ↓
check_gap_artifact_vetoes()
  ├─ [vetoed] → no_transit
  └─ [ok]
       ↓
     check_odd_even_metrics()
     calc_box_sharpness()
     check_baseline_flatness()
     calc_companion_radius_rjup()
     calc_secondary_eclipse_snr()
     calc_centroid_shift_sigma()
       ├─ [EB or centroid > 5σ] → rejected
       ├─ [SDE≥7, r_OE≥0.65, S_box≥1.05, flat]
       │    ↓
       │  apply_stage_d_catalog_vetting()
       │  apply_exofop_vetting()
       │  evaluate_multisector_candidate()
       └─ [else] → check_monotransit_vetted()
            ├─ [valid] → Stage D/E1/E2 vetting
            └─ [invalid] → rejected / no_transit
```

## Equations and Function Reference

### `normalize_flux_and_error(f, err)`

Rescales observed flux and uncertainty arrays by the median stellar flux.

```text
                F_i                    σ_F,i
f_norm,i = ────────── ,  σ_norm,i = ──────────
            median(F)                median(F)
```

- **F_i** (e-/s): Raw observed stellar flux.
- **σ_F,i** (e-/s): Raw photometric uncertainty.
- **f_norm,i** (dimensionless): Median-normalized flux.

### `detrend_tess_orbit_segments(t, flux_raw, flux_err_raw, gap_days, trim_days, min_trim_dur, kernel_size)`

Splits light curves at downlink gaps, trims orbit-edge ramps, clips upward outliers, and subtracts a median trend per segment.

```text
f_det,i = (f_seg,i − medfilt_K(f_seg)_i) + 1.0
```

```text
f_seg,i ≤ median(f_seg) + 5.0 · 1.4826 · MAD(f_seg)
```

- **K** (cadences): Odd median-filter kernel size.
- **f_det,i** (dimensionless): Detrended residual flux centered at 1.0.

### `trim_pre_bls_edges_and_gaps(t, trim_days, gap_days, min_span_days, min_points)`

Excludes cadences within the exclusion margin of sector ends and gap boundaries prior to BLS.

```text
|t_i − t_edge| > Δt_trim   (for t_span ≥ 10.0 d)
```

- **Δt_trim** (d): Exclusion margin around ends and gap borders.
- **t_span** (d): Total observation baseline.

### `compute_raw_variability_ratio(norm_f)`

Measures coherent stellar variability relative to white pairwise cadence scatter.

```text
          1.4826 · median(|f − median(f)|)
R_var = ───────────────────────────────────
        (1.4826 / √2) · median(|Δf|)
```

- **R_var** (dimensionless): Global dispersion to pairwise CDPP noise ratio.

### `box_least_squares_spectrum(t, f, p_min, p_max)`

Computes the Box Least Squares (BLS) periodogram and normalizes power into Signal Detection Efficiency.

```text
          P(P) − <P>
SDE(P) = ────────────
             σ_P

P_max,eff = min(P_max, 0.55 · (t_max − t_min))
```

- **P** (d): Trial orbital period.
- **P(P)** (dimensionless): BLS periodogram power at period P.
- **SDE** (dimensionless): Normalized Signal Detection Efficiency score.

### `calc_companion_radius_rjup(depth, rstar_rsun)`

Converts fractional transit depth and host stellar radius into companion radius in Jupiter radii.

```text
R_comp = R_★ · √δ · 9.73116  (R_Jup / R_⊙)
```

- **R_★** (R_sun): Host stellar radius.
- **δ** (dimensionless): Fractional transit depth.
- **R_comp** (R_Jup): Implied companion radius.

### `check_odd_even_metrics(t, f, period, t0, dur)`

Compares odd-numbered and even-numbered transit depths to reject eclipsing-binary half-period aliases.

```text
       min(δ_odd, δ_even)
r_OE = ──────────────────────
       max(|δ_odd|, |δ_even|)
```

```text
           |δ_odd − δ_even|
σ_OE = ────────────────────────
       √(σ_odd² + σ_even²)
```

- **δ_odd, δ_even** (dimensionless): Mean transit depths of odd and even cycles.
- **r_OE** (dimensionless): Minor-to-major parity depth ratio.
- **σ_OE** (sigma): Odd-even depth difference significance.

### `calc_secondary_eclipse_snr(t, f_flat, period_d, t0_btjd, duration_d)`

Measures the flux deficit and statistical significance at orbital phase 0.5.

```text
            1.0 − mean(f_sec)
SNR_sec = ─────────────────────
           σ_flat / √N_sec
```

- **N_sec** (cadences): Cadence count within phase 0.5 secondary window.
- **SNR_sec** (sigma): Secondary eclipse signal-to-noise ratio.

### `calc_centroid_shift_sigma(c1, c2, in_transit)`

Evaluates Euclidean photocenter shift significance during transit relative to out-of-transit scatter.

```text
Δr = √((c̄₁,in − c̄₁,oot)² + (c̄₂,in − c̄₂,oot)²)
```

```text
                    Δr
σ_cent = ─────────────────────────────
         √((σ²_c1,oot + σ²_c2,oot) / N_in)
```

- **c₁, c₂** (px): Column and row photocenter centroids.
- **Δr** (px): Euclidean in-transit centroid shift.
- **σ_cent** (sigma): Centroid shift significance.

### `calc_box_sharpness(t, f_flat, period, t0, dur)`

Computes the transit core-to-shoulder depth ratio with a baseline dispersion floor.

```text
                    δ_core
S_box = ───────────────────────────────────
        max(|δ_shoulder|, 0.5·σ_flat, 1e-4)
```

- **δ_core** (dimensionless): Mean depth within |phase| ≤ 0.20 T_dur.
- **δ_shoulder** (dimensionless): Mean depth within 0.20 < |phase|/T_dur ≤ 0.50.
- **S_box** (dimensionless): Box sharpness metric.

### `check_baseline_flatness(t, f, period, t0, dur, depth)`

Compares transit depth against out-of-transit dispersion and 95th-percentile upward swings.

```text
             δ                 δ
SNR_flat = ───── ,  A = ───────────────────────
           σ_oot        P_95(f_oot) − med(f_oot)
```

- **SNR_flat** (dimensionless): Depth-to-baseline RMS ratio.
- **A** (dimensionless): Downward dip to upward swing asymmetry.

### `check_gap_artifact_vetoes(t, period, t0, gap_edges, gap_tol_days, min_wing_pts, min_wing_ratio)`

Vetoes BLS detections whose folded epochs overlap downlink gaps or exhibit asymmetric phase wings.

```text
         N_near                min(N_L, N_R)
f_gap = ──────── > 0.50 ,  r = ───────────── < 0.35
        N_epochs               max(N_L, N_R)
```

- **f_gap** (dimensionless): Fraction of transit epochs within gap_tol_days of a gap edge.
- **r_wing** (dimensionless): Pre-transit vs. post-transit wing coverage ratio.

### `check_monotransit_vetted(t, f, err)`

Detects bracketed contiguous single-transit dips and flags uncertainty-spike or scattered-light artifacts.

```text
                δ_dip
SNR_mono = ───────────────────────
           1.4826·MAD(f) / √N_run

        median(σ_dip)
r_err = ─────────────
        median(σ_all)
```

- **N_run** (cadences): Contiguous low-flux cadence count (< median − 2 MAD).
- **r_err** (dimensionless): In-dip to global flux-error median ratio.

### `refine_local_ephemeris(t, f, period, t0_btjd, dur)`

Aligns catalog period and epoch to observed sector dips before masking known primary transits.

```text
φ(t) = ((t − t₀ + 0.5·P) mod P) − 0.5·P
```

- **φ(t)** (d): Zero-centered orbital phase offset.
- **P, t₀** (d): Orbital period and transit midpoint epoch.

### `paczynski_magnification(t, t0, u0, tE)`

Evaluates the analytic single-lens Paczynski magnification and screens PSPL residual runs.

```text
u(t) = √( u₀² + ((t − t₀) / t_E)² )

           u² + 2
A(u) = ─────────────
       u · √(u² + 4)
```

- **u(t)** (R_E): Projected source-lens separation in Einstein radii.
- **A(u)** (dimensionless): Single-lens magnification factor.

## Active Parameters and Thresholds

- **config.PERIOD_MIN** (`P_min`) = `0.6` d — Minimum BLS search orbital period.
- **config.PERIOD_MAX** (`P_max`) = `20.0` d — Maximum BLS search orbital period.
- **config.DURATION_MIN** (`T_dur,min`) = `0.02` d — Minimum BLS trial transit duration.
- **config.DURATION_MAX** (`T_dur,max`) = `0.25` d — Maximum BLS trial transit duration.
- **config.SDE_THRESHOLD** (`SDE_min`) = `7.0` dimensionless — Minimum BLS Signal Detection Efficiency.
- **config.ODD_EVEN_SIGMA_MAX** (`σ_OE,max`) = `3.0` sigma — Maximum allowed odd/even depth discrepancy.
- **OE_RATIO_MIN** (`r_OE,min`) = `0.65` dimensionless — Minimum allowed odd/even depth ratio.
- **config.DEPTH_MIN** (`δ_min`) = `0.0001` dimensionless — Minimum planetary transit depth.
- **config.DEPTH_MAX** (`δ_max`) = `0.05` dimensionless — Maximum planetary transit depth.
- **config.ECLIPSE_DEPTH_MAX** (`δ_EB,max`) = `0.045` dimensionless — Eclipsing-binary depth cutoff.
- **config.COMPANION_RJUP_MAX** (`R_comp,max`) = `2.5` R_Jup — Maximum planetary companion radius.
- **config.SHARPNESS_MIN** (`S_box,min`) = `1.05` dimensionless — Minimum transit box sharpness ratio.
- **config.MIN_POINTS_REQUIRED** (`N_min`) = `100` points — Minimum cadence count for BLS search.
- **DETREND_GAP_DAYS** (`Δt_gap`) = `0.3` d — Downlink gap orbit split threshold.
- **DETREND_TRIM_DAYS** (`Δt_ramp`) = `0.35` d — Orbit-edge ramp trim margin.
- **DETREND_KERNEL_SIZE** (`K_med`) = `101` cadences — Default running median filter width.
- **PRE_BLS_TRIM_DAYS** (`Δt_pre-BLS`) = `0.15` d — Pre-BLS edge and gap exclusion margin.
- **GAP_VETO_TOL_DAYS** (`Δt_veto`) = `0.35` d — Gap-epoch overlap proximity radius.
- **GAP_VETO_FRAC_MAX** (`f_gap,max`) = `0.5` dimensionless — Maximum fraction of gap-overlapping epochs.
- **WING_RATIO_MIN** (`r_wing,min`) = `0.35` dimensionless — Minimum left/right phase-wing coverage ratio.
- **CENTROID_SIGMA_MAX** (`σ_cent,max`) = `5.0` sigma — Background eclipsing-binary centroid limit.
- **SEC_ECLIPSE_SNR_MAX** (`SNR_sec,max`) = `5.0` sigma — Phase 0.5 secondary eclipse veto threshold.
- **FLATNESS_SNR_MIN** (`SNR_flat,min`) = `1.5` dimensionless — Minimum depth-to-OOT-RMS ratio.
- **FLATNESS_ASYM_MIN** (`A_min`) = `1.8` dimensionless — Minimum dip-to-upward-swing ratio.
- **MONO_ERR_RATIO_MAX** (`r_err,max`) = `1.6` dimensionless — Instrumental uncertainty spike threshold.
- **CAUSTIC_DCHI2_MIN** (`Δχ²_caust,min`) = `500.0` dimensionless — Minimum delta chi-squared for caustic anomaly.
- **CAUSTIC_RUN_POINTS_MIN** (`N_caust,min`) = `5` points — Minimum contiguous 3-sigma caustic run length.

## Model Scope

### Implemented Effects

- Orbit-gap segmented median detrending with ramp trimming and flare clipping.
- Box Least Squares (BLS) periodogram search with SDE scoring.
- Hierarchical false-positive vetting (odd/even parity, box sharpness, baseline flatness, gap-epoch veto, secondary eclipse, centroid shift, companion radius).
- Stage D (SIMBAD/VSX), Stage E1 (ExoFOP-TESS), and Stage E2 (multi-sector repeatability) cross-matching.
- Analytic Paczynski PSPL baseline fitting and residual caustic anomaly detection.

### Unmodeled Physical Effects

- Physical Mandel-Agol limb-darkened ingress/egress transit model fitting.
- Transit timing variation (TTV) dynamical N-body modeling.
- Pixel-level difference-imaging centroid fitting beyond catalog MOM_CENTR1/2.
- Bayesian stellar-density eccentricity priors and joint multi-planet MCMC sampling.
