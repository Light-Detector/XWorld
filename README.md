# XWorlds — Exoplanet Scientific Discovery Platform & Research Lab

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python: 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![Status: Operational](https://img.shields.io/badge/status-operational-brightgreen.svg)](#)

**XWorlds** is an integrated scientific discovery suite designed for discovering, vetting, and cataloging transiting exoplanets and microlensing anomalies. It unites a lightweight REST/HTTP background daemon, automated Box Least Squares (BLS) periodogram search, astrophysical false-positive filters, and a Roman Space Telescope microlensing research lab.

---

## Architecture Overview

```mermaid
graph TD
    User["Operator / Browser"] -->|HTTP Port 8080| Daemon["exo_daemon.py (Web & API Server)"]
    Daemon -->|Status / Control| Dashboard["index.html (Dark-Mode UI)"]
    Daemon -->|Spawns Background Scan| Worker["exo_worker.py (Discovery Engine)"]

    Worker --> DataFetch["data_fetch.py (NASA TAP / Byte-Slice FITS)"]
    Worker --> MathEngine["transit_math.py (BLS, Detrending, Vetting)"]
    Worker --> ExportEngine["export_tools.py (Plots, FITS HLSP, ECSV)"]

    ExportEngine --> Catalogs["candidates.csv & candidates_scientific.ecsv"]
    ExportEngine --> Visuals["Diagnostic Plots (*.png)"]
    ExportEngine --> HLSP["High-Level Science Products (*.fits)"]
    Worker --> State["state.json (Runtime State)"]
    Daemon -->|Reads| Catalogs
    Daemon -->|Reads| State
```

---

## Directory Organization

```text
/workspace/XWorlds (and /workspace/swift-curie)
├── xworlds/                       # Core scientific discovery package
│   ├── __init__.py
│   ├── config.py                  # Central paths, physics limits, and PRoot memory safeguards
│   ├── data_fetch.py              # NASA TAP novelty lookup, manifest byte-slicing, in-memory FITS
│   ├── transit_math.py            # Normalization, median detrending, BLS search, odd/even & box vetting
│   └── export_tools.py            # Diagnostic PNG plotting, HLSP FITS tables, CSV & ECSV exports
├── server/                        # Detached background services
│   ├── __init__.py
│   ├── exo_daemon.py              # Detached double-fork stdlib HTTP daemon & REST API
│   └── exo_worker.py              # Procedural end-to-end star scanning pipeline
├── web/                           # Frontend control center
│   └── index.html                 # Real-time discovery control center web dashboard
├── data/                          # Persistent storage & science deliverables
│   ├── candidates.csv             # Cumulative machine-readable planetary candidate catalog
│   ├── candidates_scientific.ecsv # Astropy/NASA MAST standardized ECSV catalog
│   ├── state.json                 # Active pipeline progress, target tracking, and candidate counts
│   └── exports/                   # Diagnostic PNG figures & HLSP binary FITS tables
├── lab/                           # Roman microlensing research lab & exercises
│   ├── __init__.py
│   ├── demonstration/             # Roman microlensing physical simulation demonstration
│   ├── learning/ -> lerning/      # Educational roadmaps, resource links, and pipeline guides
│   └── practice/                  # Modular astronomical exercises (NumPy, Astropy, MAST, Roman ASDF)
├── tests/
│   ├── test_xworlds.py            # Comprehensive unit test suite (100% offline)
│   └── test_pipeline.py           # Roman demonstration test suite
├── pyproject.toml                 # Modern Python project configuration
├── requirements.txt               # Package dependencies
└── .gitignore                     # Git ignore rules
```

---

## Quick Start

### 1. Launch, Restart, and Stop the Control Center Daemon
Start the background daemon with the unified launcher shortcut (`EXO_IDLE_TIMEOUT_SEC=0`, detached to `/tmp/exo_daemon.log`):
```bash
exo
```
The command prompt returns immediately with zero daemon log noise, and the daemon runs until stopped at:
```
http://127.0.0.1:8080/
```
Restart or stop the daemon and any active worker process:
```bash
exo --restart
exoend
```
To recreate `/usr/local/bin/exo`, `/usr/local/bin/exoend`, and the low-RAM shell exports (`PATH`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `MPLBACKEND=Agg`) after a backup restore:
```bash
bash scripts/install_cli.sh
```

### 2. Run a 1-Star Scientific Discovery Scan
Trigger a star vetting scan directly from the terminal:
```bash
python3 exo_worker.py
```
Or launch it asynchronously from the web interface using the **Trigger 1-Star Scan** button (`/api/scan`).

### 3. Run the Automated Test Suite
Run the 100% offline pipeline test suite:
```bash
python3 tests/test_xworlds.py
```

---

## Scientific Transit Math & Vetting Rules

The XWorlds vetting pipeline applies rigorous astrophysical criteria to confirm planetary candidates:

1. **Signal Detection Efficiency (SDE)**:
   $$\text{SDE} = \frac{\text{Power}_{\text{max}} - \mu_{\text{power}}}{\sigma_{\text{power}}} \ge 7.0$$
2. **Odd-Even Transit Depth Vetting**:
   $$\Delta \sigma = \frac{|d_{\text{odd}} - d_{\text{even}}|}{\sqrt{\sigma_{\text{odd}}^2 + \sigma_{\text{even}}^2}} \le 3.0$$
   *Rejects eclipsing binary systems exhibiting alternating primary and secondary stellar eclipses.*
3. **Box Sharpness Ratio**:
   $$\text{Sharpness} = \frac{\text{Depth}_{\text{core}}}{\text{Depth}_{\text{boundary}}} \ge 1.05$$
   *Confirms flat-bottom planetary transits over V-shaped grazing binaries.*
4. **Isolated Monotransit Detection**:
   $$\text{SNR}_{\text{single}} = \frac{\Delta F}{\sigma / \sqrt{N_{\text{dip}}}} \ge 7.0$$
   *Identifies long-period exoplanets that transit only once during an observing window.*

---

## REST API Endpoints

| Endpoint | Method | Output | Description |
|---|---|---|---|
| `/` or `/index.html` | `GET` | `text/html` | Interactive control center dashboard |
| `/api/state` | `GET` | `application/json` | Real-time pipeline status and target count |
| `/api/candidates` | `GET` | `text/csv` | Full candidate CSV database |
| `/api/export_ecsv` | `GET` | `text/plain` | Download Astropy-standard scientific ECSV |
| `/api/export_html` | `GET` | `text/html` | Standalone HTML discovery report |
| `/api/export_zip` | `GET` | `application/zip` | Download complete results archive |
| `/api/scan` | `GET` | `text/plain` | Triggers background worker execution |
| `/api/stop` | `GET` | `text/plain` | Shuts down background daemon cleanly |
