# Roman-Preparation Exoplanet Discovery Engine Specification

**Document Version:** 1.0  
**Date:** 2026-11-24  
**Project:** Swift Curie / XWorlds (`/workspace/swift-curie`)  
**Mission:** Nancy Grace Roman Space Telescope Exoplanet Discovery Engine  

---

## 1. Executive Summary & Science Motivation

The primary objective of this project is discovering new exoplanets with the upcoming **Nancy Grace Roman Space Telescope** (launching ~2026/2027), focusing on its Galactic Bulge Time-Domain Survey (GBTDS). Roman will discover thousands of planets using two distinct observational channels:
1. **Gravitational Microlensing**: Detecting cool gas giants, ice giants, cold super-Earths, and free-floating (rogue) planets at wide separations ($1 - 10\,\text{AU}$) through short-lived caustic perturbation anomalies.
2. **Transit Photometry**: Detecting short- and intermediate-period transiting planets in the high-stellar-density galactic bulge.

Because Roman flight data is not yet available, we **prove and validate our methods on existing space telescope datasets (TESS, Kepler) and ground-based microlensing surveys (OGLE, KMTNet)**. We leverage newly released TESS sectors and known single-planet TOI hosts to make **genuine new exoplanet candidate discoveries today**, while battle-testing our RAM-constrained PRoot processing pipeline on the Lava Agni 3 phone.

---

## 2. Core Functional Requirements

### 2.1 Branch 1: Transit Sibling & Sector Hunter (TESS/Kepler Proving Ground)
- **Mask-and-Strip Sibling Hunter**:
  - Ingest known single-planet systems (e.g. TOIs from NASA Exoplanet Archive TAP or targeted TIC stars).
  - Mask all primary transits within $t_0 \pm (w \cdot T_{14} / 2)$ where $w = 1.5$ to remove the dominant planet signal without corrupting neighboring points.
  - Run Box Least Squares (BLS) search on the residual flux to discover shallower or longer-period outer planetary siblings.
  - Vet candidates using Odd/Even depth test ($\le 3.0\sigma$), BoxSharp ratio ($> 1.0$), and Monotransit SNR.
- **Sector Manifest Slicing**:
  - Slice TESS Sector manifests (e.g., Sector 55, Sector 68) via byte-range `curl -r` requests over 5G without downloading multi-gigabyte catalogs.
  - Stream individual 1D light curve FITS directly into `io.BytesIO` in RAM.
  - Run full detrending and BLS vetting.

### 2.2 Branch 2: Roman Microlensing Anomaly Engine (Roman Testing & Readiness)
- **PSPL Paczyński Baseline**:
  - Fit point-source point-lens model parameters: $t_0$ (peak epoch), $u_0$ (impact parameter), $t_E$ (Einstein crossing time), $F_s$ (source flux), and $F_b$ (blend flux).
- **Planetary Caustic Perturbation Detection**:
  - Evaluate residual light curve $\Delta F = F_{\text{obs}} - F_{\text{PSPL}}$.
  - Detect localized caustic-crossing spikes exceeding $\Delta\chi^2 > 500$ across $\ge 5$ consecutive cadences.
  - Estimate binary lens parameters: projected separation $s$ ($R_E$) and mass ratio $q = M_p / M_\star$.

### 2.3 Branch 3: Visual Analytics & Real-Time Dashboard
- **Diagnostic 3-Panel Stacked Plots**:
  - **Panel 1 (Top)**: Raw normalized flux & running median trend curve (orange).
  - **Panel 2 (Middle)**: BLS periodogram showing SDE vs. trial period with dashed red marker at best period peak.
  - **Panel 3 (Bottom)**: Phase-folded transit zoomed to $\pm 4$ hours around mid-transit with transit depth labeled.
  - For Microlensing: Panel 1 (Paczyński fit vs observed data), Panel 2 (Planetary deviation residuals), Panel 3 (MCMC posterior / caustic contours).
- **Dashboard Control Center**:
  - Restore controls for Sector, Offset, Target Count, and Scan Mode.
  - Live console output streaming worker logs from `data/pipeline.log`.
  - Color-coded discovery cards with full astrophysical metrics (Period, Epoch, SDE, Depth, O/E, BoxSharp, MonoSNR, RAM, Runtime).

---

## 3. Architecture & Hardware Constraints

- **Platform**: Lava Agni 3 5G, MediaTek Dimensity 7300X, 8GB LPDDR5, PRoot Ubuntu 20.04 LTS.
- **RAM Ceiling**: $< 3.50\,\text{GiB}$ maximum per process; target per-star memory footprint $< 15\,\text{MB}$.
- **2-Process Architecture**:
  - `server/exo_daemon.py`: Standard library only (`http.server`), double-forked POSIX daemon. Zero OpenBLAS/C++ memory footprint.
  - `server/exo_worker.py`: Detached worker process handling science calculations (`numpy`, `astropy`, `scipy`, `matplotlib`).
- **Procedural Scientific Style**:
  - One statement per line.
  - Explicit intermediate variables for physical terms.
  - Division-by-zero guards on all denominators (`config.TOLERANCE_ZERO`).
  - Standardized file and function documentation headers.
- **Git Policy**: Local commits on `main`; push to `origin/main` only when genuine exoplanet candidates are discovered.
