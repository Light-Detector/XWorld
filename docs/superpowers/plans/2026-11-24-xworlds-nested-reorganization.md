# XWorlds Nested Folder Architecture Reorganization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reorganize the XWorlds workspace into domain-specific nested folders (`xworlds/`, `server/`, `web/`, `data/`, `lab/`, `tests/`) while maintaining 100% test compatibility and full daemon/web functionality.

**Architecture:** Core science modules reside in the `xworlds/` package; background services live in `server/`; dashboard assets in `web/`; runtime state and science products in `data/` and `data/exports/`; and Roman microlensing research materials in `lab/` with backward-compatibility root symlinks. Dynamic path resolution in `config.py` anchors all filesystem operations to the repository root.

**Tech Stack:** Python 3.8+, NumPy, Matplotlib, Astropy, standard library `http.server`, Pytest, Bash.

**Spec:** [`docs/superpowers/specs/2026-11-24-xworlds-nested-reorganization-design.md`](file:///workspace/swift-curie/docs/superpowers/specs/2026-11-24-xworlds-nested-reorganization-design.md)

## Global Constraints

- Workspace root is `/workspace/swift-curie` with active alias `/workspace/XWorlds`.
- All paths must be dynamically resolved relative to `BASE_DIR` in `xworlds/config.py`.
- No memory leaks or RAM exceeding the 3.50 GiB PRoot limit.
- All 40 unit and integration tests must pass cleanly.
- REST API contract (`/`, `/api/state`, `/api/candidates`, `/api/export_ecsv`, `/api/export_html`, `/api/export_zip`) must not change.

## Review Focus

1. **Subprocess/Working Directory Independence**: Running tests or scripts from inside subdirectories must still resolve data and template paths correctly.
2. **Missing Files in `data/` or `data/exports/`**: The daemon and worker must handle uninitialized or freshly empty data directories gracefully without crashing.
3. **Double Symlink Resolution**: Accessing the codebase via `/workspace/XWorlds` or `/workspace/swift-curie` must produce identical paths in `config.BASE_DIR`.
4. **Port 8080 Process Contention**: Daemon restart via `exo` must reliably clean up stale PID files in both `/tmp` and `data/`.
5. **Demonstration Lab Execution**: `python -m demonstration.run` and imports like `practice.06_mast` must continue to work seamlessly via backward-compatible symlinks.

---

### Task 1: Create Directory Scaffold & Package Structure

**Files:**
- Create: `xworlds/__init__.py`
- Create: `server/__init__.py`
- Create: `lab/__init__.py`
- Create: `data/exports/.gitkeep`

**Interfaces:**
- Consumes: Filesystem directories
- Produces: Package namespace modules for `xworlds`, `server`, and `lab`

- [ ] **Step 1: Create directory tree**

Run:
```bash
mkdir -p xworlds server web data/exports lab
touch xworlds/__init__.py server/__init__.py lab/__init__.py data/exports/.gitkeep
```

- [ ] **Step 2: Verify package discovery**

Run:
```bash
python3 -c "import xworlds, server, lab; print('Packages imported successfully')"
```
Expected: `Packages imported successfully`

- [ ] **Step 3: Commit scaffold**

```bash
git add xworlds/__init__.py server/__init__.py lab/__init__.py data/exports/.gitkeep
git commit -m "chore: scaffold nested directory structure"
```

---

### Task 2: Relocate & Update Core Discovery Package (`xworlds/`)

**Files:**
- Move & Modify: `config.py` -> `xworlds/config.py`
- Move & Modify: `transit_math.py` -> `xworlds/transit_math.py`
- Move & Modify: `data_fetch.py` -> `xworlds/data_fetch.py`
- Move & Modify: `export_tools.py` -> `xworlds/export_tools.py`

**Interfaces:**
- Consumes: Standard library, NumPy, Astropy, Matplotlib
- Produces: `xworlds.config`, `xworlds.transit_math`, `xworlds.data_fetch`, `xworlds.export_tools`

- [ ] **Step 1: Move core modules into `xworlds/`**

Run:
```bash
mv config.py transit_math.py data_fetch.py export_tools.py xworlds/
```

- [ ] **Step 2: Update `xworlds/config.py` path calculations**

Modify `xworlds/config.py` lines 11-30:
```python
# Base directory for the active project
PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(PACKAGE_DIR)

DATA_DIR = os.path.join(BASE_DIR, "data")
EXPORTS_DIR = os.path.join(DATA_DIR, "exports")
WEB_DIR = os.path.join(BASE_DIR, "web")
SERVER_DIR = os.path.join(BASE_DIR, "server")

# Project identification
PROJECT_NAME = "XWorlds"

# Data and catalog file paths
CANDIDATES_CSV = os.path.join(DATA_DIR, "candidates.csv")
CANDIDATES_ECSV = os.path.join(DATA_DIR, "candidates_scientific.ecsv")
STATE_JSON = os.path.join(DATA_DIR, "state.json")
INDEX_HTML = os.path.join(WEB_DIR, "index.html")
LOG_FILE = os.path.join(DATA_DIR, "pipeline.log")

# Process management PID paths
PID_DAEMON = "/tmp/exo_daemon.pid"
LOCAL_PID_DAEMON = os.path.join(DATA_DIR, ".exo_daemon.pid")
PID_WORKER = "/tmp/exo_worker.pid"
LOCAL_PID_WORKER = os.path.join(DATA_DIR, ".exo_worker.pid")
```

- [ ] **Step 3: Update intra-package imports in `xworlds/`**

In `xworlds/data_fetch.py`, `xworlds/transit_math.py`, and `xworlds/export_tools.py`, ensure imports work both as package imports and direct execution:
```python
try:
    from xworlds import config
except ImportError:
    import config
```

- [ ] **Step 4: Verify syntax and basic package functionality**

Run:
```bash
python3 -m py_compile xworlds/*.py && python3 -c "from xworlds import config, transit_math, data_fetch, export_tools; assert config.check_ram_limit(); print('xworlds core OK')"
```
Expected: `xworlds core OK`

- [ ] **Step 5: Commit**

```bash
git add xworlds/
git commit -m "refactor: migrate core science modules into xworlds package"
```

---

### Task 3: Relocate & Update Server & Web Services (`server/` and `web/`)

**Files:**
- Move: `index.html` -> `web/index.html`
- Move & Modify: `exo_daemon.py` -> `server/exo_daemon.py`
- Move & Modify: `exo_worker.py` -> `server/exo_worker.py`
- Modify: `/usr/local/bin/exo`

**Interfaces:**
- Consumes: `xworlds` modules, `web/index.html`, `data/`
- Produces: HTTP API server (`server/exo_daemon.py`), Discovery worker (`server/exo_worker.py`), System launcher (`exo`)

- [ ] **Step 1: Move `index.html`, `exo_daemon.py`, and `exo_worker.py`**

Run:
```bash
mv index.html web/index.html
mv exo_daemon.py server/exo_daemon.py
mv exo_worker.py server/exo_worker.py
```

- [ ] **Step 2: Update `server/exo_daemon.py`**

Ensure `BASE_DIR` is inserted in `sys.path` and paths point to `xworlds.config`:
```python
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from xworlds import config
```
Update PID and token paths:
```python
PID_DAEMON = config.PID_DAEMON
LOCAL_PID_DAEMON = config.LOCAL_PID_DAEMON
AUTH_TOKEN_FILE = os.path.join(config.DATA_DIR, ".exo_daemon.token")
```
Update handler file serving to serve `config.INDEX_HTML` and export files from `config.EXPORTS_DIR`, and worker subprocess path to `os.path.join(config.SERVER_DIR, "exo_worker.py")`.

- [ ] **Step 3: Update `server/exo_worker.py`**

Add `BASE_DIR` to `sys.path` and import from `xworlds`:
```python
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from xworlds import config, data_fetch, transit_math, export_tools
```
Ensure plots and FITS tables are saved into `config.EXPORTS_DIR`.

- [ ] **Step 4: Update `/usr/local/bin/exo`**

Update the daemon path check:
```bash
if [ -f /workspace/XWorlds/server/exo_daemon.py ]; then
    PROJECT_DIR="/workspace/XWorlds"
elif [ -f /workspace/swift-curie/server/exo_daemon.py ]; then
    PROJECT_DIR="/workspace/swift-curie"
fi
python3 "$PROJECT_DIR/server/exo_daemon.py"
```

- [ ] **Step 5: Verify server compilation**

Run:
```bash
python3 -m py_compile server/*.py
```
Expected: Zero exit code, no errors.

- [ ] **Step 6: Commit**

```bash
git add server/ web/
git commit -m "refactor: migrate daemon, worker, and web dashboard into server and web directories"
```

---

### Task 4: Relocate Data Artifacts & Reorganize Lab Components (`data/` and `lab/`)

**Files:**
- Move: `candidates.csv` -> `data/candidates.csv`
- Move: `candidates_scientific.ecsv` -> `data/candidates_scientific.ecsv`
- Move: `state.json` -> `data/state.json`
- Move: `TIC_987654321.png` -> `data/exports/TIC_987654321.png`
- Move: `hlsp_exo_tic_987654321.fits` -> `data/exports/hlsp_exo_tic_987654321.fits`
- Move: `demonstration/`, `lerning/`, `practice/` -> `lab/`
- Symlinks in root: `demonstration -> lab/demonstration`, `learning -> lab/learning`, `practice -> lab/practice`

**Interfaces:**
- Consumes: Existing files and directories
- Produces: Clean root with organized data artifacts and Roman lab under `lab/`

- [ ] **Step 1: Move data and science artifacts to `data/`**

Run:
```bash
mv candidates.csv candidates_scientific.ecsv state.json data/
mv TIC_987654321.png hlsp_exo_tic_987654321.fits data/exports/
```

- [ ] **Step 2: Move Roman lab directories to `lab/` and maintain root symlinks**

Run:
```bash
rm -f learning
mv demonstration lerning practice lab/
ln -s lab/lerning lab/learning
ln -s lab/demonstration demonstration
ln -s lab/learning learning
ln -s lab/practice practice
```

- [ ] **Step 3: Verify symlink resolution and demonstration lab execution**

Run:
```bash
python3 -c "import demonstration, practice; print('Lab imports succeed via symlinks')"
```
Expected: `Lab imports succeed via symlinks`

- [ ] **Step 4: Commit**

```bash
git add data/ lab/ demonstration learning practice
git commit -m "refactor: organize data artifacts and migrate Roman lab to lab/"
```

---

### Task 5: Update Test Suites & Verify Full Regressions

**Files:**
- Modify: `tests/test_xworlds.py`
- Verify: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `xworlds`, `server`, `lab`
- Produces: Verified 40 passing unit and integration tests

- [ ] **Step 1: Update `tests/test_xworlds.py` imports and paths**

Update imports:
```python
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from xworlds import config, transit_math, export_tools, data_fetch
from server import exo_worker, exo_daemon
```
Update test methods verifying paths so they check `config.DATA_DIR` and `config.EXPORTS_DIR`.

- [ ] **Step 2: Run `test_xworlds.py` unit tests**

Run:
```bash
python3 -m unittest tests/test_xworlds.py
```
Expected: `Ran 10 tests in ... OK`

- [ ] **Step 3: Run full pytest suite**

Run:
```bash
python3 -m pytest -q
```
Expected: `40 passed in ...`

- [ ] **Step 4: Commit test updates**

```bash
git add tests/test_xworlds.py
git commit -m "test: update test_xworlds to import from xworlds package"
```

---

### Task 6: Clean Root, Update Documentation & Verify Daemon Endpoints

**Files:**
- Modify: `README.md`
- Modify: `pyproject.toml`
- Modify: `.gitignore`

**Interfaces:**
- Consumes: Running daemon on port 8080
- Produces: Clean root, updated documentation, verified HTTP endpoints

- [ ] **Step 1: Update `README.md` and `pyproject.toml`**

Update directory tree and package metadata in `README.md` and `pyproject.toml` to reflect `xworlds`, `server`, `web`, `data`, and `lab`.

- [ ] **Step 2: Update `.gitignore`**

Ensure `.gitignore` ignores `data/.exo_daemon.*`, `data/.exo_worker.*`, and logs.

- [ ] **Step 3: Launch daemon with `exo` and verify status**

Run:
```bash
exo
curl -s http://127.0.0.1:8080/api/state
```
Expected: `{"project": "XWorlds", "status": "idle", ...}`

- [ ] **Step 4: Verify all REST endpoints**

Run:
```bash
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8080/ && \
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8080/api/candidates && \
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8080/api/export_ecsv && \
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8080/api/export_html && \
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8080/api/export_zip
```
Expected: Five lines of `200`.

- [ ] **Step 5: Final commit**

```bash
git add README.md pyproject.toml .gitignore
git commit -m "docs: document nested folder architecture and update build configuration"
```
