# Design: XWorlds Nested Folder Architecture Reorganization

**Date**: 2026-11-24  
**Status**: Pending Review  
**Topic**: Reorganizing project files and folders into domain-specific nested directories

---

## 1. Intent & The Why

The XWorlds project at `/workspace/swift-curie` (aliased to `/workspace/XWorlds`) has evolved from an initial Roman microlensing learning repository into a dual-purpose platform combining an automated exoplanet transit discovery pipeline with an educational research lab.

Currently, algorithmic modules (`config.py`, `data_fetch.py`, `transit_math.py`, `export_tools.py`), services (`exo_daemon.py`, `exo_worker.py`), the web dashboard (`index.html`), and generated data artifacts (`candidates.csv`, `state.json`, `.fits`, `.png`) reside directly in the workspace root. This causes visual clutter, increases accidental edits to generated files, and obscures the architecture.

This design reorganizes the workspace into clear, modular nested folders following standard software engineering practices while ensuring 100% test passing and backward compatibility.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Modular Separation**: Group files cleanly into domain directories:
  - `xworlds/`: Core algorithmic package (`config`, `data_fetch`, `transit_math`, `export_tools`).
  - `server/`: Service layer (`exo_daemon.py`, `exo_worker.py`).
  - `web/`: Frontend interface (`index.html`).
  - `data/`: Catalogs and runtime state (`candidates.csv`, `candidates_scientific.ecsv`, `state.json`).
  - `data/exports/`: Science deliverables and visuals (`*.fits`, `*.png`).
  - `lab/`: Roman Space Telescope microlensing learning materials and exercises (`demonstration/`, `learning/`, `practice/`).
  - `tests/`: Automated unit and integration test suites.
- **Dynamic Path Resolution**: Update `config.py` to calculate paths relative to `BASE_DIR` (project root) so files can be referenced reliably from any working directory or via symlinks (`/workspace/XWorlds` or `/workspace/swift-curie`).
- **Seamless Service Execution**: Update `exo_daemon.py`, `exo_worker.py`, and `/usr/local/bin/exo` so the web dashboard, background scanner, and CLI launcher continue functioning smoothly.
- **Test Integrity**: Ensure all 40 unit and integration tests continue to pass.

### Non-Goals
- Changing mathematical formulations, BLS thresholds, or vetting algorithms.
- Modifying HTTP API routes or JSON response schemas.
- Changing the frontend UI design or behavior.

### Anti-Goals
- Hardcoding absolute paths that would break if run from `/workspace/XWorlds` instead of `/workspace/swift-curie`.
- Introducing circular imports between `xworlds/` and `server/`.
- Leaving orphaned or duplicate files in the repository root.

---

## 3. Approaches Considered

### Option 1: Modular Domain Architecture (Selected)
Direct top-level domain folders (`xworlds/`, `server/`, `web/`, `data/`, `lab/`, `tests/`).
- **Pros**: Direct and readable structure. Clean separation between core library (`xworlds`), running processes (`server`), frontend assets (`web`), persisted state/data (`data`), and educational lab (`lab`). Python scripts can run directly without editable install setup.
- **Cons**: Requires adjusting import statements and relative paths across modules.

### Option 2: Standard `src/` Layout
Nesting all application code under `src/xworlds/`.
- **Pros**: Traditional packaging for PyPI distribution.
- **Cons**: Requires `pip install -e .` or setting `PYTHONPATH` in environments, which adds unnecessary overhead in mobile PRoot containers.

*Decision*: Proceed with Option 1 as chosen by the user.

---

## 4. Target Directory Structure

```text
/workspace/swift-curie/ (and /workspace/XWorlds)
├── xworlds/                       # Core scientific discovery package
│   ├── __init__.py
│   ├── config.py                  # Central paths & physical constraints
│   ├── data_fetch.py              # NASA TAP & in-memory FITS fetching
│   ├── transit_math.py            # BLS & astrophysical vetting algorithms
│   └── export_tools.py            # Plotting, ECSV, and HLSP FITS export
├── server/                        # Daemons & background execution
│   ├── __init__.py
│   ├── exo_daemon.py              # HTTP server & REST API
│   └── exo_worker.py              # Procedural star scanning worker
├── web/                           # Frontend interface
│   └── index.html                 # Real-time discovery control center
├── data/                          # Persistent data & catalogs
│   ├── candidates.csv             # Cumulative planetary candidate catalog
│   ├── candidates_scientific.ecsv # Astropy ECSV catalog
│   ├── state.json                 # Active pipeline progress & target counts
│   └── exports/                   # Diagnostic visuals & HLSP FITS files
│       ├── TIC_987654321.png
│       └── hlsp_exo_tic_987654321.fits
├── lab/                           # Roman microlensing research & tutorials
│   ├── __init__.py
│   ├── demonstration/             # Microlensing simulation pipeline & runner
│   ├── learning/                  # Roadmap, pipelines, resources guides
│   └── practice/                  # Guided exercises (01–07)
├── tests/                         # Unit & regression test suites
│   ├── test_xworlds.py            # XWorlds pipeline tests
│   └── test_pipeline.py           # Roman lab integration tests
├── pyproject.toml                 # Package definition & tool configuration
├── requirements.txt               # Dependencies
├── README.md                      # Comprehensive project documentation
└── .gitignore                     # Git ignore rules
```

---

## 5. Implementation Specifications

### A. Path Centralization in `xworlds/config.py`
`config.py` resides inside `xworlds/`. Its root directory calculation will be:
```python
PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(PACKAGE_DIR)

DATA_DIR = os.path.join(BASE_DIR, "data")
EXPORTS_DIR = os.path.join(DATA_DIR, "exports")
WEB_DIR = os.path.join(BASE_DIR, "web")
SERVER_DIR = os.path.join(BASE_DIR, "server")

CANDIDATES_CSV = os.path.join(DATA_DIR, "candidates.csv")
CANDIDATES_ECSV = os.path.join(DATA_DIR, "candidates_scientific.ecsv")
STATE_JSON = os.path.join(DATA_DIR, "state.json")
INDEX_HTML = os.path.join(WEB_DIR, "index.html")
LOG_FILE = os.path.join(DATA_DIR, "pipeline.log")
```

### B. Service & Worker Updates
- **`server/exo_daemon.py`**:
  - Adds `BASE_DIR` to `sys.path`.
  - Uses `from xworlds import config`.
  - Serves files from `config.WEB_DIR` and `config.EXPORTS_DIR`.
  - Resolves `exo_worker.py` at `os.path.join(config.SERVER_DIR, "exo_worker.py")`.
- **`server/exo_worker.py`**:
  - Adds `BASE_DIR` to `sys.path`.
  - Imports from `xworlds`: `from xworlds import config, data_fetch, transit_math, export_tools`.
  - Saves diagnostic plots and FITS tables directly into `config.EXPORTS_DIR`.

### C. Launcher Script (`/usr/local/bin/exo`)
Update launcher script to locate `server/exo_daemon.py`:
```bash
if [ -f /workspace/XWorlds/server/exo_daemon.py ]; then
    PROJECT_DIR="/workspace/XWorlds"
elif [ -f /workspace/swift-curie/server/exo_daemon.py ]; then
    PROJECT_DIR="/workspace/swift-curie"
fi
python3 "$PROJECT_DIR/server/exo_daemon.py"
```

### D. Lab & Backward Compatibility
- Move `demonstration`, `lerning` (with symlink `learning`), and `practice` into `lab/`.
- Provide backward-compatibility symlinks or path aliases so `from demonstration import ROOT` and `practice.06_mast` in `tests/test_pipeline.py` continue to resolve seamlessly, or update `tests/test_pipeline.py` to import from `lab.` while keeping symlinks for standalone scripts.

### E. Test Suite Updates
- **`tests/test_xworlds.py`**:
  - Update imports to import from `xworlds` and `server`.
  - Verify all 10 tests continue passing against the new paths in `data/` and `data/exports/`.
- **`tests/test_pipeline.py`**:
  - Verify all 30 tests pass cleanly.

---

## 6. Verification Plan
1. **Compilation**: `python3 -m py_compile xworlds/*.py server/*.py tests/*.py` (0 syntax errors).
2. **Daemon Verification**: Start daemon with `exo`, verify port 8080 is listening, check `curl http://127.0.0.1:8080/api/state`.
3. **Endpoint Tests**: Validate all 6 HTTP routes (`/`, `/api/state`, `/api/candidates`, `/api/export_ecsv`, `/api/export_html`, `/api/export_zip`).
4. **Automated Testing**: Run `python3 -m pytest -q` and confirm all 40 tests pass.
