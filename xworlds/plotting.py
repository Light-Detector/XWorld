# =====================================================================
# FILE: plotting.py
# WHAT IT IS: Microlensing and transit diagnostic plotting adapter module
# WHAT IT DOES: Exposes 3-panel plot helpers backed by export_tools renderers
# HOW IT HELPS: Keeps plotting entry points modular without duplicating Matplotlib setup
# =====================================================================

try:
    from xworlds import export_tools
except ImportError:
    import export_tools


# ---------------------------------------------------------------------
# NAME: Microlensing Three-Panel Plot Wrapper
# FORMULA: out = export_tools.save_microlensing_three_panel_plot(...)
# WHAT IT DOES: Renders OGLE-IV and Roman 3-panel light curve and residual plots
# HOW IT HELPS: Supports callers importing xworlds.plotting cleanly
# QUANTITIES:
#   t               : Relative time array in days (NumPy 1D array of float64, d)
#   f               : Baseline-normalized magnification array (NumPy 1D array)
#   err             : Normalized uncertainty array (NumPy 1D array of float64)
#   pspl_flux       : Fitted single-lens PSPL baseline model (NumPy 1D array)
#   residuals       : Rescaled sigma residual array (NumPy 1D array, sigma)
#   target_id       : Target event identifier (string)
#   decision        : Vetting verdict string (string)
#   output_png_path : Output PNG file path (string)
#   params          : Optional dictionary with t0_days, u0, tE_days, base_mad (dict or None)
#   source          : Instrument source label such as "OGLE" or "ROMAN" (string)
#   base_mad        : Baseline error rescaling factor k >= 1.0 (float or None)
# ---------------------------------------------------------------------
def save_microlensing_three_panel_plot(
    t,
    f,
    err,
    pspl_flux,
    residuals,
    target_id,
    decision,
    output_png_path,
    params=None,
    source="",
    base_mad=None
):
    return export_tools.save_microlensing_three_panel_plot(
        t,
        f,
        err,
        pspl_flux,
        residuals,
        target_id,
        decision,
        output_png_path,
        params=params,
        source=source,
        base_mad=base_mad
    )
