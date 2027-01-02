# =====================================================================
# FILE: export_tools.py
# WHAT IT IS: Pipeline data export and scientific visualization module
# WHAT IT DOES: Generates 3-panel plots, TESS/Roman FITS, and deduplicated catalogs
# HOW IT HELPS: Produces standardized science deliverables for web and archive use
# =====================================================================

import os
import csv
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import astropy.io.fits as fits

try:
    from xworlds import config, vetting
except ImportError:
    import config
    import vetting

# Canonical 26-column catalog schema shared by CSV and ECSV exports
CATALOG_HEADER = [
    "target",
    "ra",
    "dec",
    "t0_days",
    "period_days",
    "depth",
    "duration_days",
    "sde",
    "oe_ratio",
    "box_sharpness",
    "mono_snr",
    "teff_k",
    "rstar_rsun",
    "scan_mode",
    "decision",
    "image_path",
    "fits_path",
    "r_comp_rjup",
    "secondary_snr",
    "centroid_sigma",
    "simbad_type",
    "vsx_type",
    "exofop_status",
    "multisector_status",
    "extra_sectors_checked",
    "hlsp_source"
]


# ---------------------------------------------------------------------
# NAME: Dark-Theme Axis Formatter Helper
# FORMULA: ax.set_facecolor("#161b22")
# WHAT IT DOES: Applies consistent dark styling to Matplotlib axes
# HOW IT HELPS: Keeps transit and microlensing plots crisp on mobile screens
# QUANTITIES:
#   ax : Matplotlib Axes object to format
# ---------------------------------------------------------------------
def style_dark_axis(ax):
    # Step 1: Set background and axis border colors
    ax.set_facecolor("#161b22")
    ax.tick_params(colors="#8b949e", labelsize=8)
    for spine_name in ("top", "bottom", "left", "right"):
        ax.spines[spine_name].set_color("#30363d")
    ax.grid(True, linestyle="--", alpha=0.25, color="#8b949e")


# ---------------------------------------------------------------------
# NAME: Safe FITS Header Value Converter
# FORMULA: safe_val = val if finite else 0.0
# WHAT IT DOES: Converts header metadata values into valid FITS primitives
# HOW IT HELPS: Prevents NaN or Infinity values from causing FITS write errors
# QUANTITIES:
#   val      : Input numeric or string value
#   safe_val : Valid float, integer, or short string value for FITS header
# ---------------------------------------------------------------------
def safe_fits_card(val):
    # Step 1: Pass clean integers and sanitized strings through
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, int):
        return int(val)
    if isinstance(val, float):
        if math.isfinite(val):
            return float(val)
        return 0.0
    if val is None:
        return "UNKNOWN"
    clean_str = str(val).strip()
    return clean_str[:68]


# ---------------------------------------------------------------------
# NAME: Exoplanet Diagnostic Transit Plot
# FORMULA: phase = (((t - t0 + 0.5 * P) % P) / P) - 0.5
# WHAT IT DOES: Creates a 2-panel figure showing time series and folded dip
# HOW IT HELPS: Preserves two-panel diagnostic plot interface for callers
# QUANTITIES:
#   t        : Time array in days (NumPy 1D array of float64, d)
#   f        : Detrended flux array (NumPy 1D array of float64)
#   period   : Orbital period in days (float64, d)
#   t0       : Transit center epoch in days (float64, d)
#   target   : Target TIC star identifier (string)
#   decision : Vetting decision label (string)
#   png_path : Destination file path for PNG plot (string)
# ---------------------------------------------------------------------
def save_diagnostic_plot(t, f, period, t0, target, decision, png_path):
    # Step 1: Create figure with two vertically stacked subplots
    fig = None
    try:
        fig, axes = plt.subplots(2, 1, figsize=(9, 6), constrained_layout=True)

        # Step 2: Plot full light curve in top panel
        axes[0].plot(t, f, ".", color="#58a6ff", markersize=2, alpha=0.6)
        axes[0].set_xlabel("Time (BTJD - Days)")
        axes[0].set_ylabel("Normalized Flux")
        axes[0].set_title(target + " - Light Curve (" + decision + ")")
        axes[0].grid(True, linestyle="--", alpha=0.3)

        # Step 3: Plot folded transit or zoom
        if period > config.TOLERANCE_ZERO:
            folded = np.mod((t - t0) + (0.5 * period), period)
            phase = (folded / period) - 0.5
            axes[1].plot(phase, f, ".", color="#f0883e", markersize=3, alpha=0.7)
            axes[1].set_xlabel("Orbital Phase (Centered at 0.0)")
            axes[1].set_ylabel("Normalized Flux")
            axes[1].set_title("Phase-Folded Transit (Period: " + str(round(period, 4)) + " d)")
            axes[1].set_xlim(-0.25, 0.25)
            axes[1].grid(True, linestyle="--", alpha=0.3)
        else:
            axes[1].plot(t, f, ".", color="#f0883e", markersize=3, alpha=0.7)
            axes[1].set_xlabel("Time (d)")
            axes[1].set_ylabel("Normalized Flux")
            axes[1].set_title("Single Transit View")
            axes[1].grid(True, linestyle="--", alpha=0.3)

        # Step 4: Save figure and release handle
        fig.savefig(png_path, dpi=120)
    finally:
        if fig is not None:
            plt.close(fig)
    return png_path


# ---------------------------------------------------------------------
# NAME: Three-Panel Transit Diagnostic Plot Generator
# FORMULA: phase_hours = (((t - t0 + 0.5 * P) % P) / P - 0.5) * P * 24.0
# WHAT IT DOES: Saves dark 3-panel plot of raw flux, BLS SDE, and folded dip
# HOW IT HELPS: Visualizes candidate validity clearly on phone and desktop views
# QUANTITIES:
#   t               : Time array in days (NumPy 1D array of float64, d)
#   f               : Observed normalized flux array (NumPy 1D array of float64)
#   trend_f         : Median trend curve array (NumPy 1D array or None)
#   periods         : Trial period grid array (NumPy 1D array, d)
#   sdes            : Normalized SDE spectrum array (NumPy 1D array)
#   best_p          : Best detected orbital period (float64, d)
#   folded_t        : Folded time offset in hours (NumPy 1D array or None, h)
#   folded_f        : Folded detrended flux array (NumPy 1D array or None)
#   best_t0         : Transit epoch time in days (float64, d)
#   depth           : Fractional transit depth (float64)
#   sde             : Peak SDE value (float64)
#   target_id       : Target TIC star identifier (string)
#   decision        : Vetting decision string (string)
#   output_png_path : Output PNG file path (string)
# ---------------------------------------------------------------------
def save_three_panel_diagnostic_plot(
    t,
    f,
    trend_f,
    periods,
    sdes,
    best_p,
    folded_t,
    folded_f,
    best_t0,
    depth,
    sde,
    target_id,
    decision,
    output_png_path
):
    # Step 1: Initialize 3-panel dark stacked figure
    fig = None
    try:
        fig, axes = plt.subplots(3, 1, figsize=(8.5, 9.0), facecolor="#0d1117")
        fig.subplots_adjust(hspace=0.38, left=0.12, right=0.96, top=0.93, bottom=0.07)

        if "candidate" in decision or "YES" in decision:
            accent_color = "#3fb950"
        elif "rejected" in decision:
            accent_color = "#f85149"
        else:
            accent_color = "#58a6ff"

        # Step 2: Panel 1 — Normalized flux and running median trend
        ax1 = axes[0]
        style_dark_axis(ax1)
        ax1.plot(t, f, ".", color="#c9d1d9", markersize=1.8, alpha=0.45, label="Normalized Flux")
        if trend_f is not None and len(trend_f) == len(t):
            t_plot_tr = np.asarray(t, dtype=np.float64)
            y_plot_tr = np.asarray(trend_f, dtype=np.float64)
            if len(t_plot_tr) > 1:
                dt_plot = np.diff(t_plot_tr)
                gap_pos = np.where(dt_plot > 0.3)[0]
                if len(gap_pos) > 0:
                    ins_idx = gap_pos + 1
                    t_plot_tr = np.insert(t_plot_tr, ins_idx, np.nan)
                    y_plot_tr = np.insert(y_plot_tr, ins_idx, np.nan)
            ax1.plot(t_plot_tr, y_plot_tr, "-", color="#f0883e", linewidth=1.3, label="Median Trend")

        if best_p > config.TOLERANCE_ZERO and len(t) > 1:
            n_start = int(np.floor((float(t[0]) - best_t0) / best_p))
            n_end = int(np.ceil((float(t[-1]) - best_t0) / best_p))
            max_lines = 40
            drawn = 0
            for idx_tr in range(n_start, n_end + 1):
                t_tr = (best_t0 + (float(idx_tr) * best_p))
                if t_tr >= float(t[0]) and t_tr <= float(t[-1]):
                    ax1.axvline(t_tr, color="#f85149", linestyle=":", linewidth=0.9, alpha=0.65)
                    drawn = (drawn + 1)
                    if drawn >= max_lines:
                        break

        ax1.set_title(
            target_id + ": Raw Light Curve & Trend (" + decision + ")",
            color=accent_color,
            fontsize=10
        )
        ax1.set_xlabel("Time (BTJD - Days)", color="#c9d1d9", fontsize=8)
        ax1.set_ylabel("Normalized Flux", color="#c9d1d9", fontsize=8)
        leg1 = ax1.legend(loc="upper right", fontsize=7, facecolor="#21262d", edgecolor="#30363d")
        for text_obj in leg1.get_texts():
            text_obj.set_color("#c9d1d9")

        # Step 3: Panel 2 — BLS Periodogram (SDE vs Trial Period)
        ax2 = axes[1]
        style_dark_axis(ax2)
        if periods is not None and sdes is not None and len(periods) > 0:
            ax2.plot(periods, sdes, "-", color="#39c5cf", linewidth=1.1)
        if best_p > config.TOLERANCE_ZERO:
            lbl_bls = "Period: " + str(round(best_p, 4)) + " d (SDE: " + str(round(sde, 1)) + ")"
            ax2.axvline(best_p, color="#f85149", linestyle="--", linewidth=1.2, label=lbl_bls)
            leg2 = ax2.legend(loc="upper right", fontsize=7, facecolor="#21262d", edgecolor="#30363d")
            for text_obj in leg2.get_texts():
                text_obj.set_color("#c9d1d9")

        ax2.set_title("BLS Periodogram (SDE)", color=accent_color, fontsize=10)
        ax2.set_xlabel("Trial Period (Days)", color="#c9d1d9", fontsize=8)
        ax2.set_ylabel("SDE", color="#c9d1d9", fontsize=8)

        # Step 4: Panel 3 — Phase-Folded Transit zoomed around mid-transit
        ax3 = axes[2]
        style_dark_axis(ax3)
        plot_hours = folded_t
        plot_flux = folded_f

        if plot_hours is None or plot_flux is None:
            if best_p > config.TOLERANCE_ZERO and len(t) > 0:
                folded = np.mod((t - best_t0) + (0.5 * best_p), best_p)
                phase = (folded / best_p) - 0.5
                plot_hours = ((phase * best_p) * 24.0)
                plot_flux = f
            else:
                plot_hours = t
                plot_flux = f

        if best_p > config.TOLERANCE_ZERO and len(plot_hours) > 0:
            zoom_mask = (plot_hours >= -5.0) & (plot_hours <= 5.0)
            if int(np.sum(zoom_mask)) >= 5:
                ax3.plot(plot_hours[zoom_mask], plot_flux[zoom_mask], ".", color="#7ee787", markersize=2.5, alpha=0.75)
                ax3.set_xlim(-5.0, 5.0)
            else:
                ax3.plot(plot_hours, plot_flux, ".", color="#7ee787", markersize=2.5, alpha=0.75)
            ax3.axvline(0.0, color="#f85149", linestyle=":", linewidth=0.9, alpha=0.6)
        else:
            ax3.plot(plot_hours, plot_flux, ".", color="#7ee787", markersize=2.5, alpha=0.75)

        depth_pct = round(depth * 100.0, 3)
        depth_ppm = int(round(depth * 1000000.0))
        ax3.set_title(
            "Phase-Folded Transit (Depth: " + str(depth_pct) + "% / " + str(depth_ppm) + " ppm)",
            color=accent_color,
            fontsize=10
        )
        ax3.set_xlabel("Hours from Mid-Transit", color="#c9d1d9", fontsize=8)
        ax3.set_ylabel("Detrended Flux", color="#c9d1d9", fontsize=8)

        # Step 5: Save figure and close Matplotlib handle cleanly
        fig.savefig(output_png_path, dpi=130, facecolor="#0d1117")
    finally:
        if fig is not None:
            plt.close(fig)
        plt.close("all")
    return output_png_path


# ---------------------------------------------------------------------
# NAME: Roman Microlensing Three-Panel Plot Generator
# FORMULA: delta_mag = mag_obs - pspl_model
# WHAT IT DOES: Plots magnification curve, PSPL residuals, and sigma timeline
# HOW IT HELPS: Displays Roman caustic spikes clearly with unit-baseline wings
# QUANTITIES:
#   t               : Relative time array in days (NumPy 1D array of float64, d)
#   f               : Baseline-normalized magnification array (NumPy 1D array)
#   err             : Normalized uncertainty array (NumPy 1D array of float64)
#   pspl_flux       : Fitted single-lens PSPL baseline model (NumPy 1D array)
#   residuals       : Normalized sigma residual array (NumPy 1D array, sigma)
#   target_id       : Target event identifier (string)
#   decision        : Vetting verdict string (string)
#   output_png_path : Output PNG file path (string)
#   params          : Optional dictionary with t0_days, u0, tE_days (dict or None)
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
    # Step 1: Normalize arrays, HJD' shift, reference magnitude, and auto-zoom window
    t_arr = np.asarray(t, dtype=np.float64)
    f_arr = np.asarray(f, dtype=np.float64)
    err_arr = np.asarray(err, dtype=np.float64)
    pspl_arr = np.asarray(pspl_flux, dtype=np.float64)
    res_arr = np.asarray(residuals, dtype=np.float64)

    src_str = str(source).strip().upper()
    if len(src_str) == 0 and params is not None and "source" in params:
        src_str = str(params.get("source", "")).strip().upper()

    is_ogle_target = (src_str == "OGLE") or str(target_id).strip().upper().startswith("OGLE-")
    if base_mad is not None:
        k_val = max(1.0, float(base_mad))
    elif params is not None and "err_scale_k" in params:
        k_val = max(1.0, float(params.get("err_scale_k", 1.0)))
    elif params is not None and "base_mad" in params:
        k_val = max(1.0, float(params.get("base_mad", 1.0)))
    else:
        k_val = 1.0

    te_val = 10.0
    t0_ref = 0.0
    u0_val = None
    fs_val = None
    fb_val = None
    fs_frac_val = None
    rchi2_val = None
    sampler_str = ""
    mag_ref_val = None
    par_active = False
    pien_val = 0.0
    piee_val = 0.0
    dchi2_pie_val = 0.0
    u0_sign_val = 1.0
    ra_deg_val = None
    dec_deg_val = None
    t0_par_val = None
    st_t0 = None
    st_u0 = None
    st_te = None
    st_fs = None
    st_fb = None

    if isinstance(params, dict):
        if "tE_days" in params and params["tE_days"] is not None:
            te_val = max(float(params["tE_days"]), 0.05)
        if "t0_days" in params and params["t0_days"] is not None:
            t0_ref = float(params["t0_days"])
        if "u0" in params and params["u0"] is not None:
            u0_val = float(params["u0"])
        if "fs" in params and params["fs"] is not None:
            fs_val = float(params["fs"])
        if "fb" in params and params["fb"] is not None:
            fb_val = float(params["fb"])
        if "fs_frac" in params and params["fs_frac"] is not None:
            fs_frac_val = float(params["fs_frac"])
        elif fs_val is not None and fb_val is not None and abs(fs_val + fb_val) > 1e-6:
            fs_frac_val = float(fs_val / (fs_val + fb_val))
        if "reduced_chi2" in params and params["reduced_chi2"] is not None:
            rchi2_val = float(params["reduced_chi2"])
        elif "chi2_best" in params and "dof" in params and int(params["dof"]) > 0:
            rchi2_val = float(params["chi2_best"]) / float(params["dof"])
        sampler_str = str(params.get("sampler_used", "")).strip()
        if "mag_ref" in params and params["mag_ref"] is not None:
            try:
                mr_cand = float(params["mag_ref"])
                if math.isfinite(mr_cand) and 5.0 <= mr_cand <= 30.0:
                    mag_ref_val = mr_cand
            except Exception:
                mag_ref_val = None
        par_active = bool(params.get("parallax_active", False))
        pien_val = float(params.get("piEN", 0.0))
        piee_val = float(params.get("piEE", 0.0))
        dchi2_pie_val = float(params.get("delta_chi2_parallax", 0.0))
        u0_sign_val = float(params.get("u0_sign", 1.0))
        ra_deg_val = params.get("ra_deg")
        dec_deg_val = params.get("dec_deg")
        t0_par_val = params.get("t0_par")
        st_t0 = params.get("static_t0_days")
        st_u0 = params.get("static_u0")
        st_te = params.get("static_tE_days")
        st_fs = params.get("static_fs")
        st_fb = params.get("static_fb")

    is_hjd_full = (len(t_arr) > 0 and float(np.median(t_arr)) > 2450000.0)
    if is_hjd_full:
        t_plot = t_arr - 2450000.0
        if abs(t0_ref) > 2450000.0:
            t0_plot = t0_ref - 2450000.0
        else:
            t0_plot = t0_ref
        x_axis_label = "HJD' (HJD - 2450000)"
    else:
        t_plot = t_arr
        t0_plot = t0_ref
        x_axis_label = "Time (Relative Days)"

    zoom_xlim = None
    if len(t_plot) > 1:
        min_t = float(np.min(t_plot))
        max_t = float(np.max(t_plot))
        half_w = max(2.5 * te_val, 2.5)
        x_lo = max(min_t, t0_plot - half_w)
        x_hi = min(max_t, t0_plot + half_w)
        if x_hi > x_lo and int(np.sum((t_plot >= x_lo) & (t_plot <= x_hi))) >= 5:
            zoom_xlim = (x_lo, x_hi)
        else:
            zoom_xlim = (min_t, max_t)

    # Step 2: Build smooth 500-point dense model curve evaluated at min-chi2 parameters
    t_dense_plot = t_plot
    f_dense = pspl_arr
    f_st_dense = None
    if zoom_xlim is not None and u0_val is not None:
        t_dense_plot = np.linspace(zoom_xlim[0], zoom_xlim[1], 500)
        if is_hjd_full:
            t_dense_orig = t_dense_plot + 2450000.0
        else:
            t_dense_orig = t_dense_plot
        try:
            try:
                from xworlds import microlensing_math
            except ImportError:
                import microlensing_math

            if fs_val is not None and fb_val is not None:
                fs_use = fs_val
                fb_use = fb_val
            else:
                a_at_pts = microlensing_math.vb_pspl_magnification(t_arr, t0_ref, abs(u0_val), te_val)
                if len(a_at_pts) == len(pspl_arr) and float(np.std(a_at_pts)) > 1e-9:
                    poly = np.polyfit(a_at_pts, pspl_arr, 1)
                    fs_use = float(poly[0])
                    fb_use = float(poly[1])
                else:
                    fs_use = 1.0
                    fb_use = 0.0

            if par_active and ra_deg_val is not None and dec_deg_val is not None:
                a_dense = microlensing_math.vb_pspl_parallax_magnification(
                    t_dense_orig,
                    t0_ref,
                    abs(u0_val) * u0_sign_val,
                    te_val,
                    pien_val,
                    piee_val,
                    ra_deg_val,
                    dec_deg_val,
                    t0_par=t0_par_val
                )
                f_dense = (fs_use * a_dense) + fb_use
                if st_t0 is not None and st_u0 is not None and st_te is not None:
                    a_st_d = microlensing_math.vb_pspl_magnification(
                        t_dense_orig, float(st_t0), abs(float(st_u0)), float(st_te)
                    )
                    if st_fs is not None and st_fb is not None:
                        f_st_dense = (float(st_fs) * a_st_d) + float(st_fb)
                    else:
                        f_st_dense = (fs_use * a_st_d) + fb_use
            else:
                a_dense = microlensing_math.vb_pspl_magnification(t_dense_orig, t0_ref, abs(u0_val), te_val)
                f_dense = (fs_use * a_dense) + fb_use
        except Exception:
            t_dense_plot = t_plot
            f_dense = pspl_arr
            f_st_dense = None

    # Step 3: Convert light curve to apparent I-magnitude (inverted y-axis) if mag_ref exists
    use_imag = (mag_ref_val is not None)
    if use_imag:
        safe_f = np.maximum(f_arr, 1e-6)
        safe_pspl = np.maximum(pspl_arr, 1e-6)
        safe_dense = np.maximum(f_dense, 1e-6)
        y_obs = mag_ref_val - (2.5 * np.log10(safe_f))
        y_err = (2.5 / math.log(10.0)) * (err_arr / safe_f)
        y_mod_pts = mag_ref_val - (2.5 * np.log10(safe_pspl))
        y_dense = mag_ref_val - (2.5 * np.log10(safe_dense))
        if f_st_dense is not None:
            y_st_dense = mag_ref_val - (2.5 * np.log10(np.maximum(f_st_dense, 1e-6)))
        else:
            y_st_dense = None
        y1_label = "I (mag)"
        delta_y = y_obs - y_mod_pts
        y2_label = "Delta I (mag)"
    else:
        y_obs = f_arr
        y_err = err_arr
        y_mod_pts = pspl_arr
        y_dense = f_dense
        y_st_dense = f_st_dense
        y1_label = "Magnification A(t)"
        delta_y = f_arr - pspl_arr
        y2_label = "Delta Flux"

    fig = None
    try:
        fig, axes = plt.subplots(
            3,
            1,
            figsize=(8.5, 9.2),
            facecolor="#0d1117",
            gridspec_kw={"height_ratios": [2.2, 1.0, 1.0]}
        )
        fig.subplots_adjust(hspace=0.38, left=0.12, right=0.96, top=0.93, bottom=0.07)

        if "anomaly" in decision or "planet" in decision or "ffp" in decision:
            accent_color = "#f0883e"
        else:
            accent_color = "#58a6ff"

        # Step 4: Panel 1 — OGLE/Roman light curve with renormalized errors and dense model
        ax1 = axes[0]
        style_dark_axis(ax1)
        ax1.errorbar(
            t_plot,
            y_obs,
            yerr=y_err,
            fmt=".",
            color="#c9d1d9",
            ecolor="#484f58",
            markersize=2.5,
            elinewidth=0.7,
            alpha=0.65,
            label="Observed"
        )
        if par_active:
            ax1.plot(t_dense_plot, y_dense, "-", color="#39c5cf", linewidth=1.6, label="PSPL + Parallax Fit")
            if y_st_dense is not None:
                ax1.plot(t_dense_plot, y_st_dense, "--", color="#f0883e", linewidth=1.2, label="Static PSPL Ref")
        else:
            ax1.plot(t_dense_plot, y_dense, "-", color="#39c5cf", linewidth=1.5, label="Single-Lens PSPL Fit")
        if not use_imag:
            ax1.axhline(1.0, color="#8b949e", linestyle=":", linewidth=0.9, alpha=0.6)

        title_extra = ""
        if u0_val is not None:
            title_extra = " | u0=" + format(abs(u0_val), ".3f") + ", tE=" + format(te_val, ".1f") + "d"

        if is_ogle_target:
            inst_title = "OGLE-IV Microlensing"
        else:
            inst_title = "Roman Microlensing"

        ax1.set_title(
            target_id + ": " + inst_title + " (" + decision + ")" + title_extra,
            color=accent_color,
            fontsize=10
        )
        ax1.set_xlabel(x_axis_label, color="#c9d1d9", fontsize=8)
        ax1.set_ylabel(y1_label, color="#c9d1d9", fontsize=8)
        leg1 = ax1.legend(loc="upper right", fontsize=7, facecolor="#21262d", edgecolor="#30363d")
        for text_obj in leg1.get_texts():
            text_obj.set_color("#c9d1d9")

        # Compact scientific metrics box
        box_lines = []
        box_lines.append("t0 = " + format(t0_plot, ".3f"))
        box_lines.append("tE = " + format(te_val, ".2f") + " d")
        if u0_val is not None:
            box_lines.append("u0 = " + format(u0_val, ".4f"))
        if fs_frac_val is not None:
            box_lines.append("fs = " + format(fs_frac_val, ".3f"))
        if rchi2_val is not None:
            box_lines.append("chi2/dof = " + format(rchi2_val, ".2f"))
        if len(sampler_str) > 0:
            box_lines.append("Sampler = " + sampler_str)
        if par_active:
            box_lines.append("piEN = " + format(pien_val, "+.3f"))
            box_lines.append("piEE = " + format(piee_val, "+.3f"))
            box_lines.append("dChi2_piE = " + format(dchi2_pie_val, ".1f"))
        if isinstance(params, dict):
            topo_lbl = str(params.get("binary_topology", "")).strip()
            if len(topo_lbl) > 0:
                box_lines.append("Topo = " + topo_lbl)
            m_sun_v = params.get("M_Msun")
            dl_v = params.get("D_l_kpc")
            if m_sun_v is not None and dl_v is not None:
                try:
                    box_lines.append(
                        "M=" + format(float(m_sun_v), ".2f") + "Msun Dl=" + format(float(dl_v), ".1f") + "kpc"
                    )
                except Exception:
                    pass
            if params.get("bs_1l2s_fp") is True:
                box_lines.append("1L2S FP veto")
            sffp_lbl = str(params.get("short_ffp_decision", "")).strip()
            if params.get("short_ffp_flag") is True and len(sffp_lbl) > 0:
                box_lines.append("FFP = " + sffp_lbl)
        if len(box_lines) > 0:
            ax1.text(
                0.02,
                0.96,
                "\n".join(box_lines),
                transform=ax1.transAxes,
                va="top",
                ha="left",
                fontsize=7,
                color="#f0f6fc",
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "#0d1117", "edgecolor": "#30363d", "alpha": 0.88}
            )

        # Step 5: Panel 2 — Photometric residuals (Observed - Model)
        ax2 = axes[1]
        style_dark_axis(ax2)
        ax2.plot(t_plot, delta_y, ".", color="#7ee787", markersize=2.5, alpha=0.75, label="Observed - Model")
        ax2.axhline(0.0, color="#39c5cf", linestyle="--", linewidth=1.0)
        anom_mask = (np.abs(res_arr) >= 3.0)
        if int(np.sum(anom_mask)) > 0:
            ax2.plot(t_plot[anom_mask], delta_y[anom_mask], ".", color="#f85149", markersize=3.5, label="Outlier (>3 sigma)")
        if use_imag:
            ax2.invert_yaxis()
        ax2.set_title("Light Curve Residuals (Observed - Model)", color=accent_color, fontsize=10)
        ax2.set_xlabel(x_axis_label, color="#c9d1d9", fontsize=8)
        ax2.set_ylabel(y2_label, color="#c9d1d9", fontsize=8)
        leg2 = ax2.legend(loc="upper right", fontsize=7, facecolor="#21262d", edgecolor="#30363d")
        for text_obj in leg2.get_texts():
            text_obj.set_color("#c9d1d9")

        # Step 6: Panel 3 — Clean normalized residual bottom panel (F_obs - F_model) / sigma_new
        ax3 = axes[2]
        style_dark_axis(ax3)
        k_str = format(k_val, ".2f")
        sig_lbl = "(F_obs - F_model) / sigma_new (k=" + k_str + ")"
        ax3.plot(t_plot, res_arr, ".", color="#58a6ff", markersize=2.5, alpha=0.75, label=sig_lbl)
        ax3.axhline(0.0, color="#8b949e", linestyle="-", linewidth=1.0, label="0 sigma")
        ax3.axhline(3.0, color="#f85149", linestyle="--", linewidth=1.0, label="+/-3 sigma")
        ax3.axhline(-3.0, color="#f85149", linestyle="--", linewidth=1.0)
        ax3.set_title("Normalized Residual Significance", color=accent_color, fontsize=10)
        ax3.set_xlabel(x_axis_label, color="#c9d1d9", fontsize=8)
        ax3.set_ylabel("Residual (sigma)", color="#c9d1d9", fontsize=8)
        leg3 = ax3.legend(loc="upper right", fontsize=7, facecolor="#21262d", edgecolor="#30363d")
        for text_obj in leg3.get_texts():
            text_obj.set_color("#c9d1d9")

        if zoom_xlim is not None:
            in_z = (t_plot >= zoom_xlim[0]) & (t_plot <= zoom_xlim[1])
            ax1.set_xlim(zoom_xlim[0], zoom_xlim[1])
            ax2.set_xlim(zoom_xlim[0], zoom_xlim[1])
            ax3.set_xlim(zoom_xlim[0], zoom_xlim[1])
            if int(np.sum(in_z)) >= 5:
                y1_pts = np.concatenate([y_obs[in_z], y_mod_pts[in_z], y_dense])
                y1_lo = float(np.min(y1_pts))
                y1_hi = float(np.max(y1_pts))
                pad1 = max(0.03, 0.12 * (y1_hi - y1_lo))
                if use_imag:
                    ax1.set_ylim(y1_hi + pad1, y1_lo - pad1)
                else:
                    ax1.set_ylim(y1_lo - pad1, y1_hi + pad1)

                y2_lo = float(np.min(delta_y[in_z]))
                y2_hi = float(np.max(delta_y[in_z]))
                pad2 = max(0.02, 0.15 * (y2_hi - y2_lo))
                if use_imag:
                    ax2.set_ylim(y2_hi + pad2, y2_lo - pad2)
                else:
                    ax2.set_ylim(y2_lo - pad2, y2_hi + pad2)

                y3_lo = min(-4.0, float(np.min(res_arr[in_z])) * 1.15)
                y3_hi = max(4.0, float(np.max(res_arr[in_z])) * 1.15)
                ax3.set_ylim(y3_lo, y3_hi)

        # Step 7: Save figure and release memory cleanly
        fig.savefig(output_png_path, dpi=130, facecolor="#0d1117")
    finally:
        if fig is not None:
            plt.close(fig)
        plt.close("all")
    return output_png_path


# ---------------------------------------------------------------------
# NAME: Legacy Catalog Row Normalizer
# FORMULA: norm_row = padded 26-column list
# WHAT IT DOES: Converts older 22, 17, 11, or 9-column CSV rows to 26-column schema
# HOW IT HELPS: Keeps historical records intact while backfilling Stage E/B cols
# QUANTITIES:
#   row      : Input parsed CSV row list (list of strings)
#   norm_row : Standardized 26-element string list
# ---------------------------------------------------------------------
def normalize_catalog_row(row):
    # Step 1: Return 26-column rows cleanly with defaults for blank Stage D/E/B cols
    n_cols = len(row)
    if n_cols >= 22:
        out_26 = list(row[:26])
        while len(out_26) < 26:
            if len(out_26) == 24:
                out_26.append("0")
            else:
                out_26.append("none")
        for idx in (17, 18, 19):
            if len(str(out_26[idx]).strip()) == 0:
                out_26[idx] = "0.0"
        for idx in (20, 21, 22, 23, 25):
            clean_s = str(out_26[idx]).strip()
            if len(clean_s) == 0:
                out_26[idx] = "none"
            else:
                out_26[idx] = clean_s
        clean_teff_26 = vetting.sanitize_teff_k(out_26[11])
        if clean_teff_26 <= 0.0:
            out_26[11] = "0.0"
        clean_rstar_26 = vetting.sanitize_stellar_radius(out_26[12])
        if clean_rstar_26 <= 0.0:
            out_26[12] = "0.0"
        try:
            out_26[24] = str(int(float(str(out_26[24]).strip())))
        except Exception:
            out_26[24] = "0"
        return out_26

    # Step 2: Upgrade 17-column rows by backfilling v4, Stage D, E, and B columns
    if n_cols >= 17:
        upgraded_17 = list(row[:17])
        clean_teff_17 = vetting.sanitize_teff_k(upgraded_17[11])
        if clean_teff_17 <= 0.0:
            upgraded_17[11] = "0.0"
        clean_rstar_17 = vetting.sanitize_stellar_radius(upgraded_17[12])
        if clean_rstar_17 <= 0.0:
            upgraded_17[12] = "0.0"
        upgraded_17.extend(["0.0", "0.0", "0.0", "none", "none", "none", "none", "0", "none"])
        return upgraded_17

    # Step 3: Upgrade 11-column rows to 26-column layout
    if n_cols == 11:
        t_name = row[0]
        scan_mode = "transit"
        if "TOI_" in t_name:
            scan_mode = "sibling"
        elif "ROMAN" in t_name or "microlensing" in row[8]:
            scan_mode = "microlensing"
        elif t_name.startswith("TIC_"):
            scan_mode = "sector"

        upgraded = [
            row[0],
            row[1],
            row[2],
            row[3],
            row[4],
            row[5],
            row[6],
            row[7],
            "1.0",
            "1.0",
            "0.0",
            "0.0",
            "0.0",
            scan_mode,
            row[8],
            row[9],
            row[10],
            "0.0",
            "0.0",
            "0.0",
            "none",
            "none",
            "none",
            "none",
            "0",
            "none"
        ]
        return upgraded

    # Step 4: Upgrade 9-column legacy rows cleanly
    if n_cols == 9:
        upgraded = [
            row[0],
            row[1],
            row[2],
            row[3],
            row[5],
            row[4],
            "0.0",
            "0.0",
            "1.0",
            "1.0",
            "0.0",
            "0.0",
            "0.0",
            "legacy",
            row[6],
            row[7],
            row[8],
            "0.0",
            "0.0",
            "0.0",
            "none",
            "none",
            "none",
            "none",
            "0",
            "none"
        ]
        return upgraded

    return None


# ---------------------------------------------------------------------
# NAME: Unique Candidate Counter
# FORMULA: count = len(dedup_rows)
# WHAT IT DOES: Counts exact unique target rows inside candidates.csv
# HOW IT HELPS: Keeps state.json candidates_count synchronized with CSV catalog
# QUANTITIES:
#   csv_path : Path to candidates CSV file (string)
#   count    : Count of unique data rows excluding CSV header (integer)
# ---------------------------------------------------------------------
def count_unique_candidates(csv_path):
    # Step 1: Return zero if file does not exist
    if not os.path.exists(csv_path):
        return 0

    # Step 2: Count unique non-header rows cleanly
    seen_targets = []
    f_in = open(csv_path, "r", newline="")
    reader = csv.reader(f_in)
    row_index = 0
    for row in reader:
        if row_index == 0 and len(row) > 0 and row[0] == "target":
            row_index = (row_index + 1)
            continue
        row_index = (row_index + 1)
        if len(row) > 0:
            tgt = row[0].strip()
            if len(tgt) > 0 and tgt not in seen_targets:
                seen_targets.append(tgt)
    f_in.close()

    count = len(seen_targets)
    return count


# ---------------------------------------------------------------------
# NAME: Deduplicated Catalog CSV Writer
# FORMULA: rows_out = [header] + unique_existing_rows + [new_row]
# WHAT IT DOES: Formats candidate fields and updates target row in place in CSV
# HOW IT HELPS: Prevents duplicate target entries when targets are re-scanned
# QUANTITIES:
#   csv_path      : Path to candidates CSV file (string)
#   target        : Target star or event identifier (string)
#   ra            : Right ascension in degrees (float64, deg)
#   dec           : Declination in degrees (float64, deg)
#   t0            : Midpoint epoch in days (float64, d)
#   period        : Period or Einstein timescale tE in days (float64, d)
#   depth         : Transit fractional depth or excess mag amplitude (float64)
#   dur           : Transit or caustic anomaly duration in days (float64, d)
#   sde           : Peak SDE or microlensing sigma significance (float64)
#   decision      : Classification verdict string (string)
#   image_path    : Relative PNG filename (string)
#   fits_path     : Relative FITS filename (string)
#   oe_ratio      : Odd/Even depth ratio (float64)
#   box_sharpness : Transit box sharpness ratio (float64)
#   mono_snr      : Monotransit local SNR (float64)
#   teff_k         : Stellar effective temperature in Kelvin (float64, K)
#   rstar_rsun     : Stellar radius in solar radii (float64, solRad)
#   scan_mode      : Discovery scan mode identifier (string)
#   r_comp_rjup    : Companion radius in Jupiter radii (float64, jupiterRad)
#   secondary_snr  : Phase 0.5 secondary eclipse SNR (float64)
#   centroid_sigma : Photocenter offset significance in sigma (float64)
#   simbad_type           : Remote SIMBAD object type or skipped/none (string)
#   vsx_type              : Remote AAVSO VSX variability type or skipped/none (string)
#   exofop_status         : ExoFOP-TESS cross-match status (string)
#   multisector_status    : Stage E2 multi-sector check status (string)
#   extra_sectors_checked : Count of extra TESS sectors checked (integer)
#   hlsp_source           : Light curve source pipeline label (string)
# ---------------------------------------------------------------------
def save_candidates_csv_row(
    csv_path,
    target,
    ra,
    dec,
    t0,
    period,
    depth,
    dur,
    sde,
    decision,
    image_path,
    fits_path,
    oe_ratio=1.0,
    box_sharpness=1.0,
    mono_snr=0.0,
    teff_k=0.0,
    rstar_rsun=0.0,
    scan_mode="transit",
    r_comp_rjup=0.0,
    secondary_snr=0.0,
    centroid_sigma=0.0,
    simbad_type="none",
    vsx_type="none",
    exofop_status="none",
    multisector_status="none",
    extra_sectors_checked=0,
    hlsp_source="none"
):
    # Step 1: Read and normalize existing catalog rows excluding matching target
    clean_target = str(target).strip().replace(" ", "_")
    preserved_rows = []
    seen_targets = []

    if os.path.exists(csv_path):
        f_in = open(csv_path, "r", newline="")
        reader = csv.reader(f_in)
        is_first = True
        for row in reader:
            if is_first and len(row) > 0 and row[0] == "target":
                is_first = False
                continue
            is_first = False
            if len(row) == 0:
                continue
            existing_target = row[0].strip().replace(" ", "_")
            if existing_target == clean_target:
                continue
            if existing_target in seen_targets:
                continue
            norm_row = normalize_catalog_row(row)
            if norm_row is not None:
                preserved_rows.append(norm_row)
                seen_targets.append(existing_target)
        f_in.close()

    # Step 2: Format new 26-column row with clean tokens
    clean_decision = str(decision).strip().replace(" ", "_")
    clean_mode = str(scan_mode).strip().replace(" ", "_")
    clean_simbad = str(simbad_type).strip()
    if len(clean_simbad) == 0:
        clean_simbad = "none"
    clean_vsx = str(vsx_type).strip()
    if len(clean_vsx) == 0:
        clean_vsx = "none"
    clean_exo = str(exofop_status).strip()
    if len(clean_exo) == 0:
        clean_exo = "none"
    clean_msec = str(multisector_status).strip()
    if len(clean_msec) == 0:
        clean_msec = "none"
    try:
        clean_xsec = str(int(extra_sectors_checked))
    except Exception:
        clean_xsec = "0"
    clean_src = str(hlsp_source).strip()
    if len(clean_src) == 0:
        clean_src = "none"
    clean_teff = vetting.sanitize_teff_k(teff_k)
    clean_rstar = vetting.sanitize_stellar_radius(rstar_rsun)

    new_row = [
        clean_target,
        str(round(float(ra), 4)),
        str(round(float(dec), 4)),
        str(round(float(t0), 4)),
        str(round(float(period), 4)),
        str(round(float(depth), 5)),
        str(round(float(dur), 4)),
        str(round(float(sde), 2)),
        str(round(float(oe_ratio), 3)),
        str(round(float(box_sharpness), 3)),
        str(round(float(mono_snr), 2)),
        str(round(clean_teff, 1)),
        str(round(clean_rstar, 3)),
        clean_mode,
        clean_decision,
        str(image_path).strip(),
        str(fits_path).strip(),
        str(round(float(r_comp_rjup), 3)),
        str(round(float(secondary_snr), 2)),
        str(round(float(centroid_sigma), 2)),
        clean_simbad,
        clean_vsx,
        clean_exo,
        clean_msec,
        clean_xsec,
        clean_src
    ]
    preserved_rows.append(new_row)

    # Step 3: Rewrite canonical deduplicated CSV cleanly
    f_out = open(csv_path, "w", newline="")
    writer = csv.writer(f_out)
    writer.writerow(CATALOG_HEADER)
    for out_row in preserved_rows:
        writer.writerow(out_row)
    f_out.close()


# ---------------------------------------------------------------------
# NAME: Catalog Deduplication Utility
# FORMULA: dedup_count = len(unique_rows)
# WHAT IT DOES: Upgrades, deduplicates, and rewrites CSV and ECSV catalogs
# HOW IT HELPS: Cleans existing historical catalogs safely without data loss
# QUANTITIES:
#   csv_path  : Path to candidates CSV file (string)
#   ecsv_path : Path to output ECSV file (string)
#   row_count : Exact unique data row count after deduplication (integer)
# ---------------------------------------------------------------------
def deduplicate_catalog_files(csv_path, ecsv_path):
    # Step 1: Parse existing CSV rows retaining latest record per target
    if not os.path.exists(csv_path):
        return 0

    latest_by_target = {}
    ordered_targets = []

    f_in = open(csv_path, "r", newline="")
    reader = csv.reader(f_in)
    is_first = True
    for row in reader:
        if is_first and len(row) > 0 and row[0] == "target":
            is_first = False
            continue
        is_first = False
        if len(row) == 0:
            continue
        norm_row = normalize_catalog_row(row)
        if norm_row is None:
            continue
        tgt = norm_row[0].strip().replace(" ", "_")
        if tgt not in latest_by_target:
            ordered_targets.append(tgt)
        latest_by_target[tgt] = norm_row
    f_in.close()

    # Step 2: Write clean canonical 26-column CSV
    f_out = open(csv_path, "w", newline="")
    writer = csv.writer(f_out)
    writer.writerow(CATALOG_HEADER)
    for tgt in ordered_targets:
        writer.writerow(latest_by_target[tgt])
    f_out.close()

    # Step 3: Regenerate matching ECSV 1.0 catalog
    export_ecsv_catalog(csv_path, ecsv_path)

    row_count = len(ordered_targets)
    return row_count


# ---------------------------------------------------------------------
# NAME: ECSV Scientific Catalog Generator
# FORMULA: ecsv_header = "# %ECSV 1.0\n# ---\n..."
# WHAT IT DOES: Converts candidates CSV to Enhanced CSV with types and units
# HOW IT HELPS: Adheres to Astropy and NASA MAST standards for publication
# QUANTITIES:
#   csv_path  : Input CSV path (string)
#   ecsv_path : Output ECSV path (string)
# ---------------------------------------------------------------------
def export_ecsv_catalog(csv_path, ecsv_path, microlensing_meta_path=None, roman_mast_status=None):
    # Step 1: Verify input CSV exists
    if not os.path.exists(csv_path):
        return

    # Step 2: Read CSV rows and normalize to canonical 26-column rows
    f_in = open(csv_path, "r", newline="")
    reader = csv.reader(f_in)
    raw_rows = list(reader)
    f_in.close()

    if len(raw_rows) == 0:
        return

    norm_data_rows = []
    start_idx = 0
    if len(raw_rows[0]) > 0 and raw_rows[0][0] == "target":
        start_idx = 1

    for idx in range(start_idx, len(raw_rows)):
        norm_r = normalize_catalog_row(raw_rows[idx])
        if norm_r is not None:
            norm_data_rows.append(norm_r)

    meta_file = microlensing_meta_path
    if meta_file is None:
        cand_meta = os.path.join(os.path.dirname(os.path.abspath(csv_path)), "microlensing_meta.json")
        if os.path.isfile(cand_meta):
            meta_file = cand_meta
    extra_meta_obj = {}
    if meta_file and os.path.isfile(meta_file):
        loaded_meta = vetting.load_microlensing_meta_map(meta_file)
        if len(loaded_meta) > 0:
            extra_meta_obj["microlensing_meta"] = loaded_meta
    if roman_mast_status is not None and str(roman_mast_status).strip() != "":
        extra_meta_obj["roman_mast_status"] = str(roman_mast_status).strip()

    # Step 3: Write Astropy ECSV 1.0 YAML header with explicit physical units
    f_out = open(ecsv_path, "w", encoding="utf-8", newline="")
    f_out.write("# %ECSV 1.0\n")
    f_out.write("# ---\n")
    f_out.write("# datatype:\n")
    f_out.write("# - {name: target, datatype: string}\n")
    f_out.write("# - {name: ra, datatype: float64, unit: deg}\n")
    f_out.write("# - {name: dec, datatype: float64, unit: deg}\n")
    f_out.write("# - {name: t0_days, datatype: float64, unit: d}\n")
    f_out.write("# - {name: period_days, datatype: float64, unit: d}\n")
    f_out.write("# - {name: depth, datatype: float64}\n")
    f_out.write("# - {name: duration_days, datatype: float64, unit: d}\n")
    f_out.write("# - {name: sde, datatype: float64}\n")
    f_out.write("# - {name: oe_ratio, datatype: float64}\n")
    f_out.write("# - {name: box_sharpness, datatype: float64}\n")
    f_out.write("# - {name: mono_snr, datatype: float64}\n")
    f_out.write("# - {name: teff_k, datatype: float64, unit: K}\n")
    f_out.write("# - {name: rstar_rsun, datatype: float64, unit: solRad}\n")
    f_out.write("# - {name: scan_mode, datatype: string}\n")
    f_out.write("# - {name: decision, datatype: string}\n")
    f_out.write("# - {name: image_path, datatype: string}\n")
    f_out.write("# - {name: fits_path, datatype: string}\n")
    f_out.write("# - {name: r_comp_rjup, datatype: float64, unit: jupiterRad}\n")
    f_out.write("# - {name: secondary_snr, datatype: float64}\n")
    f_out.write("# - {name: centroid_sigma, datatype: float64}\n")
    f_out.write("# - {name: simbad_type, datatype: string}\n")
    f_out.write("# - {name: vsx_type, datatype: string}\n")
    f_out.write("# - {name: exofop_status, datatype: string}\n")
    f_out.write("# - {name: multisector_status, datatype: string}\n")
    f_out.write("# - {name: extra_sectors_checked, datatype: int64}\n")
    f_out.write("# - {name: hlsp_source, datatype: string}\n")
    if len(extra_meta_obj) > 0:
        f_out.write("# meta: " + json.dumps(extra_meta_obj, ensure_ascii=True) + "\n")
    f_out.write(" ".join(CATALOG_HEADER) + "\n")

    # Step 4: Write space-delimited quoted ECSV rows cleanly for strings with spaces
    ecsv_writer = csv.writer(f_out, delimiter=" ", quoting=csv.QUOTE_MINIMAL)
    for data_row in norm_data_rows:
        ecsv_writer.writerow(data_row)

    f_out.close()


# ---------------------------------------------------------------------
# NAME: TESS Transit FITS Binary Table Generator
# FORMULA: hdu = fits.BinTableHDU.from_columns(tess_columns)
# WHAT IT DOES: Writes standardized TESS light curve and phase table with headers
# HOW IT HELPS: Produces dimensionless flux and error arrays with full metadata
# QUANTITIES:
#   fits_path    : Output FITS file path (string)
#   t_btjd       : Time array in BTJD days (NumPy 1D array of float64, d)
#   f_norm       : Normalized baseline flux array (NumPy 1D array, dimensionless)
#   f_err_norm   : Normalized flux error array (NumPy 1D array, dimensionless)
#   f_detrended  : Detrended residual flux array (NumPy 1D array, dimensionless)
#   phase_hr     : Transit phase offset in hours (NumPy 1D array, h)
#   target       : Target TIC identifier string (string)
#   header_cards : Optional dictionary of scientific FITS header keywords
# ---------------------------------------------------------------------
def save_transit_fits_table(
    fits_path,
    t_btjd,
    f_norm,
    f_err_norm,
    f_detrended,
    phase_hr,
    target,
    header_cards=None
):
    # Step 1: Create standardized TESS table columns with units
    col_t = fits.Column(name="TIME_BTJD", format="D", unit="d", array=t_btjd)
    col_fn = fits.Column(name="FLUX_NORM", format="D", unit="dimensionless", array=f_norm)
    col_en = fits.Column(name="FLUX_ERR_NORM", format="D", unit="dimensionless", array=f_err_norm)
    col_fd = fits.Column(name="FLUX_DETRENDED", format="D", unit="dimensionless", array=f_detrended)
    col_ph = fits.Column(name="PHASE_HR", format="D", unit="h", array=phase_hr)

    cols = fits.ColDefs([col_t, col_fn, col_en, col_fd, col_ph])
    table_hdu = fits.BinTableHDU.from_columns(cols)
    table_hdu.header["EXTNAME"] = "LIGHTCURVE"
    table_hdu.header["OBJECT"] = safe_fits_card(target)

    # Step 2: Populate Primary HDU metadata
    primary_hdu = fits.PrimaryHDU()
    if header_cards is not None:
        cards = header_cards
    else:
        cards = {}
    tel_raw = cards.get("TELESCOP", "TESS")
    if tel_raw is None or str(tel_raw).strip() == "":
        tel_raw = "TESS"
    primary_hdu.header["TELESCOP"] = safe_fits_card(tel_raw)
    primary_hdu.header["CREATOR"] = "ExoHunter Scientific Pipeline"

    # Step 3: Populate required TESS scientific header cards
    tess_keys = [
        "TICID",
        "SECTOR",
        "RA_OBJ",
        "DEC_OBJ",
        "TEFF",
        "RAD",
        "PERIOD",
        "T0_BTJD",
        "DUR_HR",
        "DEPTHPPM",
        "SDE",
        "OERATIO",
        "SHARPNES",
        "MONOSNR",
        "RCOMP_RJ",
        "SECSNR",
        "CENTSIG",
        "SIMBAD",
        "VSXTYPE",
        "EXOFOP",
        "MSECSTAT",
        "XSECTORS",
        "HLSPSRC",
        "DISPOS"
    ]
    for key in tess_keys:
        if key in ("DISPOS", "TICID"):
            default_t_val = "UNKNOWN"
        elif key == "HLSPSRC":
            default_t_val = "SPOC"
        elif key in ("SIMBAD", "VSXTYPE", "EXOFOP", "MSECSTAT"):
            default_t_val = "none"
        elif key == "XSECTORS":
            default_t_val = 0
        else:
            default_t_val = 0.0
        val = cards.get(key, default_t_val)
        if key == "XSECTORS":
            try:
                val = int(val)
            except Exception:
                val = 0
        safe_val = safe_fits_card(val)
        table_hdu.header[key] = safe_val
        if key in ("RA_OBJ", "DEC_OBJ", "TEFF", "RAD", "TICID", "SECTOR", "HLSPSRC"):
            primary_hdu.header[key] = safe_val

    for opt_key in ("SCANMODE", "MISSION", "SIMULAT", "BLENDRAT"):
        if opt_key in cards and cards[opt_key] is not None and str(cards[opt_key]).strip() != "":
            opt_val = cards[opt_key]
            if not isinstance(opt_val, bool):
                opt_val = safe_fits_card(opt_val)
            table_hdu.header[opt_key] = opt_val
            primary_hdu.header[opt_key] = opt_val

    # Step 4: Write FITS file to disk and close HDU handle
    hdulist = fits.HDUList([primary_hdu, table_hdu])
    hdulist.writeto(fits_path, overwrite=True)
    hdulist.close()


# ---------------------------------------------------------------------
# NAME: FITS Disposition Header Card Updater
# FORMULA: hdul[1].header["DISPOS"] = safe_fits_card(decision)
# WHAT IT DOES: Updates the DISPOS classification card inside a saved FITS file
# HOW IT HELPS: Keeps FITS headers synced after batch instrumental demotions
# QUANTITIES:
#   fits_path : Absolute output FITS file path (string)
#   decision  : Updated vetting classification string (string)
# ---------------------------------------------------------------------
def update_fits_disposition_header(fits_path, decision):
    # Step 1: Verify target FITS file exists on disk
    if not fits_path or not os.path.exists(fits_path):
        return

    # Step 2: Open FITS HDU in update mode and overwrite DISPOS card cleanly
    safe_val = safe_fits_card(decision)
    hdulist = fits.open(fits_path, mode="update")
    if len(hdulist) > 1:
        hdulist[1].header["DISPOS"] = safe_val
    hdulist.flush()
    hdulist.close()


# ---------------------------------------------------------------------
# NAME: Roman Microlensing FITS Binary Table Generator
# FORMULA: hdu = fits.BinTableHDU.from_columns(roman_columns)
# WHAT IT DOES: Writes standardized Roman lensing time series and model table
# HOW IT HELPS: Labels telescope as ROMAN and saves PSPL residual sigma arrays
# QUANTITIES:
#   fits_path    : Output FITS file path (string)
#   t_rel_d      : Relative time array in days (NumPy 1D array of float64, d)
#   mag          : Observed magnification array (NumPy 1D array, dimensionless)
#   mag_err      : Magnification uncertainty array (NumPy 1D array, dimensionless)
#   pspl_model   : Fitted PSPL model array (NumPy 1D array, dimensionless)
#   resid_sigma  : Residual significance array (NumPy 1D array, sigma)
#   target       : Microlensing event identifier (string)
#   header_cards : Optional dictionary of microlensing FITS header keywords
#   telescop     : Telescope label in Primary HDU ("ROMAN" or "OGLE")
# ---------------------------------------------------------------------
def save_microlensing_fits_table(
    fits_path,
    t_rel_d,
    mag,
    mag_err,
    pspl_model,
    resid_sigma,
    target,
    header_cards=None,
    telescop="ROMAN"
):
    # Step 1: Create standardized Roman binary table columns with units
    col_t = fits.Column(name="TIME_REL_D", format="D", unit="d", array=t_rel_d)
    col_m = fits.Column(name="MAGNIFICATION", format="D", unit="dimensionless", array=mag)
    col_e = fits.Column(name="MAG_ERR", format="D", unit="dimensionless", array=mag_err)
    col_p = fits.Column(name="PSPL_MODEL", format="D", unit="dimensionless", array=pspl_model)
    col_r = fits.Column(name="RESIDUAL_SIGMA", format="D", unit="sigma", array=resid_sigma)

    cols = fits.ColDefs([col_t, col_m, col_e, col_p, col_r])
    table_hdu = fits.BinTableHDU.from_columns(cols)
    table_hdu.header["EXTNAME"] = "LIGHTCURVE"
    table_hdu.header["OBJECT"] = safe_fits_card(target)

    # Step 2: Set Primary HDU telescope metadata cleanly
    tel_str = str(telescop).strip().upper()
    if len(tel_str) == 0:
        tel_str = "ROMAN"
    primary_hdu = fits.PrimaryHDU()
    primary_hdu.header["TELESCOP"] = safe_fits_card(tel_str)
    primary_hdu.header["CREATOR"] = "ExoHunter Scientific Pipeline"

    # Step 3: Populate required Roman scientific header cards
    if header_cards is not None:
        cards = header_cards
    else:
        cards = {}
    roman_keys = [
        "OBJECT",
        "RA_OBJ",
        "DEC_OBJ",
        "T0_D",
        "TE_D",
        "U0",
        "MAX_MAG",
        "MAX_SIG",
        "BASE_MAD",
        "ANOM_CHI2",
        "ANOM_PTS",
        "ANOM_HR",
        "HLSPSRC",
        "DISPOS"
    ]
    for key in roman_keys:
        if key == "OBJECT":
            default_v = target
        elif key == "HLSPSRC":
            default_v = tel_str
        elif key == "DISPOS":
            default_v = "UNKNOWN"
        elif key == "BASE_MAD":
            default_v = 1.0
        else:
            default_v = 0.0
        val = cards.get(key, default_v)
        safe_val = safe_fits_card(val)
        table_hdu.header[key] = safe_val
        if key in ("OBJECT", "RA_OBJ", "DEC_OBJ", "HLSPSRC"):
            primary_hdu.header[key] = safe_val

    for opt_key in (
        "SAMPLER", "LOGZ", "LOGZERR", "SCANMODE", "MISSION", "SIMULAT",
        "MAG_REF", "PIEN", "PIEE", "DCHI2PIE", "RCHI2", "AUTOZ",
        "TOPO", "UC", "SMIRROR", "SW", "BLNDWARN",
        "THETAE", "PIE_ABS", "M_MSUN", "DL_KPC", "RE_AU", "RPERP", "MP_ME",
        "BS1L2S", "BS_DCHI2", "SFFP", "SFFP_RHO", "FSPL_MAX"
    ):
        if opt_key in cards and cards[opt_key] is not None and str(cards[opt_key]).strip() != "":
            opt_val = cards[opt_key]
            if not isinstance(opt_val, bool):
                opt_val = safe_fits_card(opt_val)
            table_hdu.header[opt_key] = opt_val
            if opt_key in ("SCANMODE", "MISSION", "SIMULAT"):
                primary_hdu.header[opt_key] = opt_val

    # Step 4: Write FITS file to disk and close HDU handle
    hdulist = fits.HDUList([primary_hdu, table_hdu])
    hdulist.writeto(fits_path, overwrite=True)
    hdulist.close()


# ---------------------------------------------------------------------
# NAME: FITS Binary Table HLSP Compatibility Wrapper
# FORMULA: phase_hr = zeros_like(t)
# WHAT IT DOES: Wraps standardized TESS FITS writer for legacy 5-arg callers
# HOW IT HELPS: Maintains compatibility with existing tests and helper scripts
# QUANTITIES:
#   fits_path : Target FITS output path (string)
#   t         : Time array in days (NumPy 1D array of float64, d)
#   f         : Normalized flux array (NumPy 1D array of float64)
#   err       : Normalized flux error array (NumPy 1D array of float64)
#   target    : Target star identifier (string)
# ---------------------------------------------------------------------
def save_fits_table(fits_path, t, f, err, target):
    # Step 1: Delegate five-argument calls to standardized TESS FITS writer
    zeros_ph = np.zeros_like(t, dtype=np.float64)
    save_transit_fits_table(
        fits_path,
        t,
        f,
        err,
        f,
        zeros_ph,
        target,
        header_cards={"TICID": target, "DISPOS": "legacy"}
    )


# ---------------------------------------------------------------------
# NAME: Candidate UI Bucket Classifier Wrapper
# FORMULA: bucket = vetting.classify_candidate_bucket(record)
# WHAT IT DOES: Exposes shared UI bucket classification via export_tools
# HOW IT HELPS: Keeps UI tabs and offline reports consistent across modules
# QUANTITIES:
#   record : Normalized candidate dictionary (dict)
#   bucket : UI classification bucket string (string)
# ---------------------------------------------------------------------
def classify_candidate_bucket(record):
    return vetting.classify_candidate_bucket(record)


# ---------------------------------------------------------------------
# NAME: Offline HTML Discovery Report Wrapper
# FORMULA: html_bytes = build_offline_report_html_from_records(...)
# WHAT IT DOES: Generates standalone HTML discovery report with filter tabs
# HOW IT HELPS: Supports report generation directly from CSV or custom records
# QUANTITIES:
#   csv_path       : Optional candidates CSV path override (string or None)
#   log_path       : Optional telemetry log path override (string or None)
#   exports_dir    : Optional exports directory override (string or None)
#   relative_paths : True for ZIP relative exports/ paths (bool)
#   records        : Optional pre-parsed candidate record list (list or None)
#   gen_time       : Generation timestamp label (string)
#   html_bytes     : UTF-8 encoded HTML report document bytes (bytes)
# ---------------------------------------------------------------------
def build_offline_report_html(
    csv_path=None,
    log_path=None,
    exports_dir=None,
    relative_paths=False,
    records=None,
    gen_time="offline"
):
    # Step 1: Resolve catalog records from CSV when pre-parsed rows are absent
    if records is None:
        use_csv = csv_path
        if use_csv is None:
            use_csv = config.CANDIDATES_CSV
        parsed_records = []
        seen_targets = []
        if use_csv and os.path.exists(use_csv):
            f_in = open(use_csv, "r", newline="", encoding="utf-8")
            reader = csv.reader(f_in)
            is_hdr = True
            for row in reader:
                if is_hdr and len(row) > 0 and row[0] == "target":
                    is_hdr = False
                    continue
                is_hdr = False
                if len(row) == 0:
                    continue
                norm_row = normalize_catalog_row(row)
                if norm_row is None:
                    continue
                rec = {}
                idx = 0
                while idx < len(CATALOG_HEADER) and idx < len(norm_row):
                    rec[CATALOG_HEADER[idx]] = norm_row[idx]
                    idx = (idx + 1)
                t_key = str(rec.get("target", "")).strip()
                if t_key in seen_targets:
                    kept = []
                    for old_rec in parsed_records:
                        if str(old_rec.get("target", "")).strip() != t_key:
                            kept.append(old_rec)
                    parsed_records = kept
                else:
                    seen_targets.append(t_key)
                parsed_records.append(rec)
            f_in.close()
    else:
        parsed_records = records

    # Step 2: Load worker telemetry text and delegate static HTML rendering
    use_log = log_path
    if use_log is None:
        use_log = config.LOG_FILE
    log_text = "No worker telemetry recorded yet.\n"
    if use_log and os.path.exists(use_log):
        f_log = open(use_log, "r", encoding="utf-8", errors="replace")
        raw_log = f_log.read()
        f_log.close()
        if len(raw_log.strip()) > 0:
            log_text = raw_log

    use_exp = exports_dir
    if use_exp is None:
        use_exp = config.EXPORTS_DIR

    return vetting.build_offline_report_html_from_records(
        parsed_records,
        log_text,
        gen_time,
        use_exp,
        relative_paths=relative_paths
    )


def _fits_json_val(raw_val):
    if raw_val is None:
        return None
    if isinstance(raw_val, (bool, np.bool_)):
        return bool(raw_val)
    if isinstance(raw_val, (int, np.integer)):
        return int(raw_val)
    if isinstance(raw_val, (float, np.floating)):
        fval = float(raw_val)
        if math.isfinite(fval):
            return fval
        return None
    if isinstance(raw_val, bytes):
        return raw_val.decode("utf-8", errors="replace").strip()
    return str(raw_val).strip()


def _extract_fits_header_dict(hdr):
    out = {}
    if hdr is None:
        return out
    for card in hdr.cards:
        kw = str(card.keyword or "").strip()
        if len(kw) == 0 or kw in ("COMMENT", "HISTORY", ""):
            continue
        out[kw] = _fits_json_val(card.value)
    return out


def _pick_fits_column_name(col_names, candidates):
    upper_map = {}
    for cname in col_names:
        upper_map[str(cname).strip().upper()] = str(cname)
    for cand in candidates:
        if cand in upper_map:
            return upper_map[cand]
    return ""


def _sample_fits_column(tbl_data, col_name, idx_arr):
    vals = []
    if not col_name:
        return vals
    col_arr = tbl_data[col_name]
    for idx_val in idx_arr:
        vals.append(_fits_json_val(col_arr[int(idx_val)]))
    return vals


# ---------------------------------------------------------------------
# NAME: Read-Only FITS Light-Curve and Header Inspector
# FORMULA: idx = linspace(0, N - 1, min(1500, N))
# WHAT IT DOES: Reads FITS headers, downsampled light curve, and 50 preview rows
# HOW IT HELPS: Powers the mobile FITS inspector without spawning worker tasks
# QUANTITIES:
#   abs_path      : Validated path to an existing FITS file (string)
#   max_points    : Maximum evenly spaced points for plot series (integer)
#   preview_limit : Maximum raw table rows in preview_rows (integer)
#   payload       : JSON-serializable inspection dictionary (dict)
# ---------------------------------------------------------------------
def inspect_fits_file(abs_path, max_points=1500, preview_limit=50):
    headers_primary = {}
    headers_table = {}
    columns = []
    row_count = 0
    preview_rows = []
    time_col = ""
    flux_col = ""
    err_col = ""
    model_col = ""
    resid_col = ""
    time_vals = []
    flux_vals = []
    err_vals = []
    model_vals = []
    resid_vals = []

    with fits.open(abs_path, memmap=False) as hdul:
        if len(hdul) > 0:
            headers_primary = _extract_fits_header_dict(hdul[0].header)

        tbl_hdu = None
        h_idx = 1
        while h_idx < len(hdul):
            cand_hdu = hdul[h_idx]
            if cand_hdu.data is not None and getattr(cand_hdu, "columns", None) is not None:
                tbl_hdu = cand_hdu
                break
            h_idx = (h_idx + 1)

        if tbl_hdu is not None:
            headers_table = _extract_fits_header_dict(tbl_hdu.header)
            for cname in tbl_hdu.columns.names:
                columns.append(str(cname))
            tbl_data = tbl_hdu.data
            row_count = int(len(tbl_data))

            n_prev = min(int(preview_limit), row_count)
            r_idx = 0
            while r_idx < n_prev:
                row_vals = []
                for cname in columns:
                    row_vals.append(_fits_json_val(tbl_data[cname][r_idx]))
                preview_rows.append(row_vals)
                r_idx = (r_idx + 1)

            if row_count > 0:
                safe_max = max(10, int(max_points))
                if row_count > safe_max:
                    idx_arr = np.linspace(0, row_count - 1, safe_max, dtype=int)
                else:
                    idx_arr = np.arange(row_count, dtype=int)

                time_col = _pick_fits_column_name(
                    columns,
                    ("TIME_REL_D", "TIME_BTJD", "TIME", "HJD", "BJD", "T")
                )
                flux_col = _pick_fits_column_name(
                    columns,
                    ("MAGNIFICATION", "FLUX_NORM", "FLUX_DETRENDED", "FLUX", "MAG")
                )
                err_col = _pick_fits_column_name(
                    columns,
                    ("MAG_ERR", "FLUX_ERR_NORM", "FLUX_ERR", "ERR")
                )
                model_col = _pick_fits_column_name(
                    columns,
                    ("PSPL_MODEL", "MODEL_FLUX", "TREND_FLUX", "MODEL")
                )
                resid_col = _pick_fits_column_name(
                    columns,
                    ("RESIDUAL_SIGMA", "RESIDUAL")
                )

                time_vals = _sample_fits_column(tbl_data, time_col, idx_arr)
                flux_vals = _sample_fits_column(tbl_data, flux_col, idx_arr)
                err_vals = _sample_fits_column(tbl_data, err_col, idx_arr)
                model_vals = _sample_fits_column(tbl_data, model_col, idx_arr)
                resid_vals = _sample_fits_column(tbl_data, resid_col, idx_arr)
        elif len(hdul) > 1:
            headers_table = _extract_fits_header_dict(hdul[1].header)

    t0_d_val = headers_table.get("T0_D", headers_primary.get("T0_D", 0.0))
    mag_ref_val = headers_table.get("MAG_REF", headers_primary.get("MAG_REF", None))

    return {
        "headers": {
            "primary": headers_primary,
            "table": headers_table
        },
        "columns": columns,
        "row_count": row_count,
        "series": {
            "time_col": time_col,
            "flux_col": flux_col,
            "err_col": err_col,
            "model_col": model_col,
            "resid_col": resid_col,
            "time": time_vals,
            "flux": flux_vals,
            "err": err_vals,
            "model": model_vals,
            "resid": resid_vals,
            "t0_d": t0_d_val,
            "mag_ref": mag_ref_val
        },
        "preview_rows": preview_rows
    }
