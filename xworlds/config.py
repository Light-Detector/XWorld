# =====================================================================
# FILE: config.py
# WHAT IT IS: Central configuration and environment constants module
# WHAT IT DOES: Defines all paths, physics limits, and vetting thresholds
# HOW IT HELPS: Keeps all thresholds standardized across the pipeline
# =====================================================================

import os
import resource

# Base directory for the active project
PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(PACKAGE_DIR)

DATA_DIR = os.path.join(BASE_DIR, "data")
EXPORTS_DIR = os.path.join(DATA_DIR, "exports")
PERMANENT_EXPORTS_DIR = os.path.join(EXPORTS_DIR, "permanent")
TEMP_EXPORTS_DIR = os.path.join(EXPORTS_DIR, "temp")
PERMANENT_SUBDIRS = ("ogle", "tess", "roman", "simulated")
SYNTHETIC_TARGET_IDS = ("TIC_987654321",)
WEB_DIR = os.path.join(BASE_DIR, "web")
SERVER_DIR = os.path.join(BASE_DIR, "server")

# Project identification
PROJECT_NAME = "XWorlds"

# Data and catalog file paths
CANDIDATES_CSV = os.path.join(DATA_DIR, "candidates.csv")
CANDIDATES_ECSV = os.path.join(DATA_DIR, "candidates_scientific.ecsv")
STATE_JSON = os.path.join(DATA_DIR, "state.json")
SCAN_PROGRESS_JSON = os.path.join(DATA_DIR, "scan_progress.json")
TOI_CACHE_CSV = os.path.join(DATA_DIR, "toi_cache.csv")
INDEX_HTML = os.path.join(WEB_DIR, "index.html")
LOG_FILE = os.path.join(DATA_DIR, "pipeline.log")

# Process management PID paths
PID_DAEMON = "/tmp/exo_daemon.pid"
LOCAL_PID_DAEMON = os.path.join(DATA_DIR, ".exo_daemon.pid")
PID_WORKER = "/tmp/exo_worker.pid"
LOCAL_PID_WORKER = os.path.join(DATA_DIR, ".exo_worker.pid")

# Hardware and memory limits for Lava Agni 3 PRoot
RAM_LIMIT_GIB = 3.50
TOLERANCE_ZERO = 1e-12

# Planetary transit search limits (periods and durations in days)
PERIOD_MIN = 0.60
PERIOD_MAX = 20.0
DURATION_MIN = 0.02
DURATION_MAX = 0.25

# Signal detection and candidate vetting thresholds
SDE_THRESHOLD = 7.0
ODD_EVEN_SIGMA_MAX = 3.0
DEPTH_MIN = 0.0001
DEPTH_MAX = 0.05
ECLIPSE_DEPTH_MAX = 0.045
COMPANION_RJUP_MAX = 2.5
SHARPNESS_MIN = 1.05
MIN_POINTS_REQUIRED = 100

# Positive candidate dispositions allowed to write PNG and FITS exports
CANDIDATE_EXPORT_DECISIONS = (
    "planet_candidate",
    "sibling_candidate",
    "monotransit_candidate",
    "anomaly_candidate",
    "known_ctoi_match",
    "microlensing_anomaly",
    "microlensing_wing_anomaly",
    "microlensing_parallax_anomaly",
    "ffp_candidate",
)

# Dispositions routed to UI Positives and Unsure tabs (saved permanently with PNG and FITS)
PERMANENT_EXPORT_DECISIONS = (
    "planet_candidate",
    "sibling_candidate",
    "monotransit_candidate",
    "anomaly_candidate",
    "microlensing_anomaly",
    "microlensing_wing_anomaly",
    "microlensing_parallax_anomaly",
    "microlensing_ffp_candidate",
    "ffp_candidate",
    "unsure",
    "marginal_candidate",
    "mono_transit_candidate",
    "uncertain",
    "marginal",
    "manual_review",
)

# Network and scanning defaults
SECTOR_DEFAULT = 108
BATCH_LIMIT = 15
NASA_TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"


# ---------------------------------------------------------------------
# NAME: Memory Safety Threshold Check
# FORMULA: used_gib = proc_rss_kb / (1024.0 * 1024.0)
# WHAT IT DOES: Checks current Python process RAM usage against the 3.50 GiB limit
# HOW IT HELPS: Protects mobile PRoot sandbox from OS kill signals
# QUANTITIES:
#   proc_rss_kb : Resident Set Size memory of current Python process (kibibytes)
#   scale       : Bytes conversion factor (1024.0 * 1024.0)
#   used_gib    : Process memory in gibibytes (gibibytes)
#   is_safe     : True if used_gib < RAM_LIMIT_GIB (boolean)
# ---------------------------------------------------------------------
def check_ram_limit():
    # Step 1: Query process resident memory from getrusage
    proc_rss_kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

    # Step 2: Convert kibibytes to gibibytes
    scale = (1024.0 * 1024.0)
    used_gib = (proc_rss_kb / scale)

    # Step 3: Compare with 3.50 GiB threshold
    if used_gib >= RAM_LIMIT_GIB:
        is_safe = False
        print("WARNING: Python RAM usage exceeds safe limit of 3.50 GiB")
    else:
        is_safe = True

    return is_safe
