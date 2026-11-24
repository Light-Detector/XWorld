# Roman-Preparation Exoplanet Discovery Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement a dual-channel exoplanet discovery engine on Lava Agni 3 PRoot to discover new exoplanet candidates on TESS/Kepler/ground-based data (via Sibling Hunter and Monotransits) and prepare the Roman Space Telescope Microlensing anomaly pipeline.

**Architecture:** A 2-process decoupled architecture with a lightweight standard-library HTTP daemon (`server/exo_daemon.py`) and a detached computational worker (`server/exo_worker.py`). The worker executes two science channels: (1) Transit Sibling & Sector Hunter with primary transit masking and 3-panel diagnostic plots, and (2) Roman Microlensing Anomaly detection with Paczyński PSPL fitting and caustic excursion screening.

**Tech Stack:** Python 3.8, NumPy, SciPy, Astropy, Matplotlib (headless Agg), Astroquery/curl for MAST/TAP access.

**Spec:** `docs/superpowers/specs/2026-11-24-roman-prep-exoplanet-discovery-engine-design.md`

## Global Constraints

- **Platform:** Lava Agni 3 5G Android phone (PRoot Ubuntu 20.04 LTS).
- **RAM Ceiling:** Process memory strictly bounded below 3.50 GiB; target per-star memory $< 15\,\text{MB}$.
- **2-Process Isolation:** `server/exo_daemon.py` must import ONLY Python standard library modules (no OpenBLAS/C++ before double-fork). Heavy math/science libraries live strictly in `server/exo_worker.py` and `xworlds/`.
- **Procedural Scientific Style:** One statement per line, explicit intermediate physical variables, division-by-zero checks with `config.TOLERANCE_ZERO`, standardized file and function documentation headers.
- **Git Policy:** Local commits only on `main`; do NOT push to `origin/main` until real new exoplanet discoveries are confirmed.

## Review Focus

1. Primary transit masking must completely remove transits without leaving edge artifacts that produce spurious high-frequency harmonics in the residual BLS search.
2. TAP and MAST queries over mobile 5G must gracefully handle network timeouts or SSL certificates using `certifi` CA context.
3. Headless matplotlib figure generation must properly close figures (`plt.close(fig)`) to prevent memory leaks across multi-star scans.
4. Paczyński magnification equation must guard against $u \to 0$ singularity.
5. In-memory FITS streaming must delete buffers and invoke `gc.collect()`.

---

## Tasks

### Task 1: Transit Math - Primary Transit Masking & Residual Sibling Search

**Files to modify:**
- `xworlds/transit_math.py`
- `tests/test_xworlds.py`

- [ ] **Step 1.1**: Write a failing test in `tests/test_xworlds.py` testing `mask_primary_transits`. Test verifies that for a simulated 2-planet light curve (Planet b at $P=3.52\,\text{d}$ and Planet c at $P=8.45\,\text{d}$), masking Planet b removes its transits and leaves Planet c intact.
- [ ] **Step 1.2**: Run `python3 tests/test_xworlds.py` to confirm failure (`AttributeError: module 'xworlds.transit_math' has no attribute 'mask_primary_transits'`).
- [ ] **Step 1.3**: Implement `mask_primary_transits(t, f, period, t0, dur, width_multiplier=1.5)` in `xworlds/transit_math.py`.
- [ ] **Step 1.4**: Run `python3 tests/test_xworlds.py` and ensure the masking test passes.
- [ ] **Step 1.5**: Commit Task 1 changes locally.

---

### Task 2: Data Fetch - Real TOI Target Query & Manifest Slicing

**Files to modify:**
- `xworlds/data_fetch.py`
- `tests/test_xworlds.py`

- [ ] **Step 2.1**: Write a failing test in `tests/test_xworlds.py` testing `fetch_toi_target_catalog` and `fetch_sector_manifest_slice`.
- [ ] **Step 2.2**: Run `python3 tests/test_xworlds.py` to confirm failure.
- [ ] **Step 2.3**: Implement `fetch_toi_target_catalog(limit=20)` and `fetch_sector_manifest_slice(sector, offset=0, count=15)` in `xworlds/data_fetch.py` using `certifi` CA context and fallback target catalogs for offline testing.
- [ ] **Step 2.4**: Run `python3 tests/test_xworlds.py` and verify all tests pass.
- [ ] **Step 2.5**: Commit Task 2 changes locally.

---

### Task 3: Diagnostic Visualization - 3-Panel Stacked Plots

**Files to modify:**
- `xworlds/export_tools.py`
- `tests/test_xworlds.py`

- [ ] **Step 3.1**: Write a failing test in `tests/test_xworlds.py` testing `save_three_panel_diagnostic_plot` (verifies PNG file creation and non-empty byte size).
- [ ] **Step 3.2**: Run `python3 tests/test_xworlds.py` to confirm failure.
- [ ] **Step 3.3**: Implement `save_three_panel_diagnostic_plot(t, f, trend_f, periods, sdes, best_p, folded_t, folded_f, best_t0, depth, sde, target_id, decision, output_png_path)` in `xworlds/export_tools.py` matching the layout from the historical screenshots (Panel 1: Raw flux & trend; Panel 2: BLS periodogram with SDE peak; Panel 3: Phase-folded transit in hours from mid-transit).
- [ ] **Step 3.4**: Run `python3 tests/test_xworlds.py` and verify the plot test passes.
- [ ] **Step 3.5**: Commit Task 3 changes locally.

---

### Task 4: Roman Microlensing Anomaly Engine Integration

**Files to modify:**
- `xworlds/transit_math.py`
- `xworlds/export_tools.py`
- `tests/test_xworlds.py`

- [ ] **Step 4.1**: Write a failing test in `tests/test_xworlds.py` testing Paczyński magnification, PSPL fitting, and caustic anomaly detection.
- [ ] **Step 4.2**: Run `python3 tests/test_xworlds.py` to confirm failure.
- [ ] **Step 4.3**: Implement `paczynski_magnification(t, t0, u0, tE)`, `fit_microlensing_pspl(t, f, err)`, and `detect_caustic_anomaly(t, f, err, pspl_params)` in `xworlds/transit_math.py`.
- [ ] **Step 4.4**: Implement `save_microlensing_three_panel_plot(t, f, err, pspl_flux, residuals, target_id, decision, output_png_path)` in `xworlds/export_tools.py`.
- [ ] **Step 4.5**: Run `python3 tests/test_xworlds.py` and verify all tests pass.
- [ ] **Step 4.6**: Commit Task 4 changes locally.

---

### Task 5: Upgrade Worker Engine for Dual-Mode Discovery

**Files to modify:**
- `server/exo_worker.py`
- `tests/test_pipeline.py`

- [ ] **Step 5.1**: Update `server/exo_worker.py` to support CLI flags `--mode` (`sibling`, `sector`, `microlensing`), `--sector`, `--offset`, `--targets`.
- [ ] **Step 5.2**: Implement `scan_toi_siblings()`, `scan_sector_targets()`, and `scan_microlensing_targets()` with timestamped logging to `data/pipeline.log`.
- [ ] **Step 5.3**: Update `tests/test_pipeline.py` to verify worker execution across all three modes.
- [ ] **Step 5.4**: Run `python3 -m pytest tests/test_pipeline.py -q` and verify all tests pass.
- [ ] **Step 5.5**: Commit Task 5 changes locally.

---

### Task 6: Upgrade Web Dashboard & Server API

**Files to modify:**
- `server/exo_daemon.py`
- `web/index.html`

- [ ] **Step 6.1**: Update `server/exo_daemon.py` to add `/api/logs` endpoint streaming recent lines from `data/pipeline.log` and parse query parameters (`mode`, `sector`, `offset`, `targets`) in `/api/scan`.
- [ ] **Step 6.2**: Update `web/index.html` to restore the Control Center (Sector, Offset, Targets count, Scan Mode buttons, live log console) and embed 3-panel diagnostic plots in candidate discovery cards.
- [ ] **Step 6.3**: Verify daemon endpoints with `curl` (`/api/logs`, `/api/state`, `/api/candidates`).
- [ ] **Step 6.4**: Commit Task 6 changes locally.

---

### Task 7: End-to-End Verification & Live Proving Scan

- [ ] **Step 7.1**: Run full test suite: `python3 tests/test_xworlds.py` and `python3 -m pytest tests/test_pipeline.py -q`.
- [ ] **Step 7.2**: Restart daemon with `/usr/local/bin/exo` and trigger a test 1-star sibling scan.
- [ ] **Step 7.3**: Inspect generated 3-panel plot, FITS file, ECSV catalog, and verify RAM ceiling ($< 3.50\,\text{GiB}$).
- [ ] **Step 7.4**: Commit final clean state locally.
