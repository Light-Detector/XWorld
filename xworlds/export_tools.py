# =====================================================================
# FILE: export_tools.py
# WHAT IT IS: Pipeline data export and scientific visualization module
# WHAT IT DOES: Generates diagnostic plots, FITS tables, CSV rows, and ECSV catalogs
# HOW IT HELPS: Preserves discoveries in standardized formats for publication and web review
# =====================================================================

import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import astropy.io.fits as fits

try:
    from xworlds import config
except ImportError:
    import config


# ---------------------------------------------------------------------
# NAME: Exoplanet Diagnostic Transit Plot
# FORMULA: phase = (((t - t0) + (0.5 * period)) % period) / period - 0.5
# WHAT IT DOES: Creates a 2-panel figure showing the time series and phase-folded dip
# HOW IT HELPS: Enables human review of candidate transit shapes and baseline stability
# QUANTITIES:
#   t        : Time array in days (NumPy 1D array of float64, days)
#   f        : Detrended flux array (NumPy 1D array of float64)
#   period   : Orbital period in days (float64, days)
#   t0       : Transit center epoch in days (float64, days)
#   target   : Target TIC star identifier (string)
#   decision : Vetting decision label (string)
#   png_path : Destination file path for PNG plot (string)
# ---------------------------------------------------------------------
def save_diagnostic_plot(t, f, period, t0, target, decision, png_path):
    # Step 1: Create figure with two vertically stacked subplots
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), constrained_layout=True)

    # Step 2: Plot full unbinned light curve in top panel
    axes[0].plot(t, f, ".", color="#58a6ff", markersize=2, alpha=0.6)
    axes[0].set_xlabel("Time (Barycentric Julian Days)")
    axes[0].set_ylabel("Normalized Flux")
    axes[0].set_title(target + " - Full Light Curve (" + decision + ")")
    axes[0].grid(True, linestyle="--", alpha=0.3)

    # Step 3: Compute phase folding if period is valid
    if period > config.TOLERANCE_ZERO:
        folded = np.mod((t - t0) + (0.5 * period), period)
        phase = (folded / period) - 0.5

        # Plot folded transit in bottom panel
        axes[1].plot(phase, f, ".", color="#f0883e", markersize=3, alpha=0.7)
        axes[1].set_xlabel("Orbital Phase (Centered at 0.0)")
        axes[1].set_ylabel("Normalized Flux")
        axes[1].set_title("Phase-Folded Transit (Period: " + str(round(period, 4)) + " days)")
        axes[1].set_xlim(-0.25, 0.25)
        axes[1].grid(True, linestyle="--", alpha=0.3)
    else:
        # Fallback for monotransits or non-periodic candidates
        axes[1].plot(t, f, ".", color="#f0883e", markersize=3, alpha=0.7)
        axes[1].set_xlabel("Time (days)")
        axes[1].set_ylabel("Normalized Flux")
        axes[1].set_title("Single Transit Zoom")
        axes[1].grid(True, linestyle="--", alpha=0.3)

    # Step 4: Save plot to disk and release memory
    fig.savefig(png_path, dpi=120)
    plt.close(fig)
    return png_path


# ---------------------------------------------------------------------
# NAME: Dark-Theme Axis Formatter Helper
# FORMULA: ax.set_facecolor("#161b22")
# WHAT IT DOES: Applies consistent dark contrast styling to diagnostic axes
# HOW IT HELPS: Keeps transit and microlensing plots uniform and readable on AMOLED
# QUANTITIES:
#   ax : Matplotlib Axes object to style
# ---------------------------------------------------------------------
def style_dark_axis(ax):
    # Step 1: Set background and axis borders
    ax.set_facecolor("#161b22")
    ax.tick_params(colors="#8b949e", labelsize=8)
    for spine_name in ("top", "bottom", "left", "right"):
        ax.spines[spine_name].set_color("#30363d")
    ax.grid(True, linestyle="--", alpha=0.25, color="#8b949e")


# ---------------------------------------------------------------------
# NAME: Three-Panel Transit Diagnostic Plot Generator
# FORMULA: phase_hours = (((t - t0 + 0.5*P) % P) / P - 0.5) * P * 24.0
# WHAT IT DOES: Saves a dark 3-panel plot of raw flux, BLS SDE, and folded dip
# HOW IT HELPS: Visualizes candidate validity clearly on phone and desktop views
# QUANTITIES:
#   t               : Time array in days (NumPy 1D array of float64, days)
#   f               : Observed normalized flux array (NumPy 1D array of float64)
#   trend_f         : Median trend curve array (NumPy 1D array or None)
#   periods         : Trial period grid array (NumPy 1D array, days)
#   sdes            : Normalized SDE spectrum array (NumPy 1D array)
#   best_p          : Best detected orbital period (float64, days)
#   folded_t        : Folded time offset in hours (NumPy 1D array or None, hours)
#   folded_f        : Folded detrended flux array (NumPy 1D array or None)
#   best_t0         : Transit epoch time in days (float64, days)
#   depth           : Fractional transit depth (float64)
#   sde             : Peak SDE value (float64)
#   target_id       : Target TIC star identifier (string)
#   decision        : Vetting decision string (string)
#   output_png_path : Output PNG file path (string)
#   output_png_path : Saved output path returned to caller (string)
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
    # Step 1: Initialize 3-panel stacked dark figure sized cleanly for mobile cards
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 9.0), facecolor="#0d1117")
    fig.subplots_adjust(hspace=0.38, left=0.12, right=0.96, top=0.93, bottom=0.07)

    # Set title accent color by scientific verdict
    if "candidate" in decision or "YES" in decision:
        accent_color = "#3fb950"
    else:
        accent_color = "#58a6ff"

    # Step 2: Panel 1 — Normalized flux and running median trend
    ax1 = axes[0]
    style_dark_axis(ax1)
    ax1.plot(t, f, ".", color="#c9d1d9", markersize=1.8, alpha=0.45, label="Normalized Flux")
    if trend_f is not None and len(trend_f) == len(t):
        ax1.plot(t, trend_f, "-", color="#f0883e", linewidth=1.3, label="Median Trend")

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
        ax2.plot(periods, sdes, "-", color="#39c5cf", linewidth=1.2)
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
        if np.sum(zoom_mask) >= 5:
            ax3.plot(plot_hours[zoom_mask], plot_flux[zoom_mask], ".", color="#7ee787", markersize=2.5, alpha=0.75)
            ax3.set_xlim(-5.0, 5.0)
        else:
            ax3.plot(plot_hours, plot_flux, ".", color="#7ee787", markersize=2.5, alpha=0.75)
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

    # Step 5: Save figure to disk and close figure handle cleanly
    fig.savefig(output_png_path, dpi=130, facecolor="#0d1117")
    plt.close(fig)
    return output_png_path


# ---------------------------------------------------------------------
# NAME: Roman Microlensing Three-Panel Plot Generator
# FORMULA: delta_flux = f - pspl_flux
# WHAT IT DOES: Plots lensing curve, PSPL residuals, and sigma spike timeline
# HOW IT HELPS: Presents planetary caustic anomalies clearly for Roman vetting
# QUANTITIES:
#   t               : Time array in days (NumPy 1D array of float64, days)
#   f               : Observed flux array (NumPy 1D array of float64)
#   err             : Flux uncertainty array (NumPy 1D array of float64)
#   pspl_flux       : Fitted single-lens baseline flux array (NumPy 1D array)
#   residuals       : Normalized sigma residual array (NumPy 1D array)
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
    params=None
):
    # Step 1: Create dark 3-panel stacked figure matching transit diagnostic style
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 9.0), facecolor="#0d1117")
    fig.subplots_adjust(hspace=0.38, left=0.12, right=0.96, top=0.93, bottom=0.07)

    if "anomaly" in decision or "planet" in decision:
        accent_color = "#f0883e"
    else:
        accent_color = "#58a6ff"

    # Step 2: Panel 1 — Observed flux vs fitted Paczynski baseline curve
    ax1 = axes[0]
    style_dark_axis(ax1)
    ax1.errorbar(t, f, yerr=err, fmt=".", color="#c9d1d9", ecolor="#484f58", markersize=2.0, alpha=0.55, label="Observed Flux")
    ax1.plot(t, pspl_flux, "--", color="#39c5cf", linewidth=1.3, label="Single-Lens Paczynski Fit")

    title_extra = ""
    if params is not None and "tE_days" in params and "u0" in params:
        title_extra = " | u0=" + str(round(params["u0"], 3)) + ", tE=" + str(round(params["tE_days"], 1)) + "d"

    ax1.set_title(
        target_id + ": Roman-Cadence Microlensing (" + decision + ")" + title_extra,
        color=accent_color,
        fontsize=10
    )
    ax1.set_xlabel("Time (Days)", color="#c9d1d9", fontsize=8)
    ax1.set_ylabel("Normalized Flux", color="#c9d1d9", fontsize=8)
    leg1 = ax1.legend(loc="upper right", fontsize=7, facecolor="#21262d", edgecolor="#30363d")
    for text_obj in leg1.get_texts():
        text_obj.set_color("#c9d1d9")

    # Step 3: Panel 2 — Planetary deviation flux residuals
    ax2 = axes[1]
    style_dark_axis(ax2)
    delta_flux = (f - pspl_flux)
    ax2.plot(t, delta_flux, ".", color="#7ee787", markersize=2.5, alpha=0.75, label="Observed - PSPL")
    ax2.axhline(0.0, color="#39c5cf", linestyle="--", linewidth=1.0)

    anom_mask = (np.abs(residuals) >= 3.0)
    if np.sum(anom_mask) > 0:
        ax2.plot(t[anom_mask], delta_flux[anom_mask], ".", color="#f85149", markersize=3.5, label="Caustic Deviation (>3 sigma)")

    ax2.set_title("Planetary Deviation Residuals (Observed - Single Lens)", color=accent_color, fontsize=10)
    ax2.set_xlabel("Time (Days)", color="#c9d1d9", fontsize=8)
    ax2.set_ylabel("Delta Flux", color="#c9d1d9", fontsize=8)
    leg2 = ax2.legend(loc="upper right", fontsize=7, facecolor="#21262d", edgecolor="#30363d")
    for text_obj in leg2.get_texts():
        text_obj.set_color("#c9d1d9")

    # Step 4: Panel 3 — Residual SNR significance timeline
    ax3 = axes[2]
    style_dark_axis(ax3)
    abs_sigma = np.abs(residuals)
    ax3.plot(t, abs_sigma, "-", color="#f0883e", linewidth=1.1, label="|Residual| / Error")
    ax3.axhline(3.0, color="#f85149", linestyle="--", linewidth=1.1, label="3-Sigma Alert Threshold")
    ax3.set_title("Caustic Spike Significance Timeline", color=accent_color, fontsize=10)
    ax3.set_xlabel("Time (Days)", color="#c9d1d9", fontsize=8)
    ax3.set_ylabel("Deviation (Sigma)", color="#c9d1d9", fontsize=8)
    leg3 = ax3.legend(loc="upper right", fontsize=7, facecolor="#21262d", edgecolor="#30363d")
    for text_obj in leg3.get_texts():
        text_obj.set_color("#c9d1d9")

    # Step 5: Save figure to disk and close figure handle cleanly
    fig.savefig(output_png_path, dpi=130, facecolor="#0d1117")
    plt.close(fig)
    return output_png_path


# ---------------------------------------------------------------------
# NAME: Catalog CSV Row Appender
# FORMULA: row = [target, ra, dec, t0, period, depth, dur, sde, decision, image, fits]
# WHAT IT DOES: Formats candidate parameters and appends a row to candidates.csv
# HOW IT HELPS: Maintains the cumulative discovered planet catalog
# QUANTITIES:
#   csv_path   : Path to candidates CSV file (string)
#   target     : Target identifier (string)
#   ra         : Right ascension in degrees (float64, deg)
#   dec        : Declination in degrees (float64, deg)
#   t0         : Transit center epoch in days (float64, days)
#   period     : Orbital period in days (float64, days)
#   depth      : Fractional transit depth (float64)
#   dur        : Transit duration in days (float64, days)
#   sde        : Signal Detection Efficiency score (float64)
#   decision   : Vetting verdict (string)
#   image_path : Relative path to diagnostic PNG plot (string)
#   fits_path  : Relative path to source FITS file (string)
# ---------------------------------------------------------------------
def save_candidates_csv_row(csv_path, target, ra, dec, t0, period, depth, dur, sde, decision, image_path, fits_path):
    # Step 1: Check if CSV file already exists
    file_exists = os.path.exists(csv_path)

    # Step 2: Open CSV in append mode
    f = open(csv_path, "a", newline="")
    writer = csv.writer(f)

    # Step 3: Write header if creating new file
    if not file_exists:
        header = [
            "target",
            "ra",
            "dec",
            "t0_days",
            "period_days",
            "depth",
            "duration_days",
            "sde",
            "decision",
            "image_path",
            "fits_path"
        ]
        writer.writerow(header)

    # Step 4: Write row values formatted to standard precision
    row = [
        target,
        str(round(ra, 4)),
        str(round(dec, 4)),
        str(round(t0, 4)),
        str(round(period, 4)),
        str(round(depth, 5)),
        str(round(dur, 4)),
        str(round(sde, 2)),
        decision,
        image_path,
        fits_path
    ]
    writer.writerow(row)
    f.close()


# ---------------------------------------------------------------------
# NAME: ECSV Scientific Catalog Generator
# FORMULA: ecsv_header = "# %ECSV 1.0\n# ---\n..."
# WHAT IT DOES: Converts candidates CSV to Enhanced CSV (ECSV) with metadata
# HOW IT HELPS: Adheres to Astropy and NASA MAST standards for publication
# QUANTITIES:
#   csv_path  : Input CSV path (string)
#   ecsv_path : Output ECSV path (string)
# ---------------------------------------------------------------------
def export_ecsv_catalog(csv_path, ecsv_path):
    # Step 1: Check if input CSV exists
    if not os.path.exists(csv_path):
        return

    # Step 2: Read CSV rows
    f_in = open(csv_path, "r")
    reader = csv.reader(f_in)
    rows = list(reader)
    f_in.close()

    if len(rows) == 0:
        return

    # Step 3: Write Astropy ECSV metadata header
    f_out = open(ecsv_path, "w")
    f_out.write("# %ECSV 1.0\n")
    f_out.write("# ---\n")
    f_out.write("# datatype:\n")
    f_out.write("# - {name: target, datatype: string}\n")
    f_out.write("# - {name: ra, datatype: float64}\n")
    f_out.write("# - {name: dec, datatype: float64}\n")
    f_out.write("# - {name: t0_days, datatype: float64}\n")
    f_out.write("# - {name: period_days, datatype: float64}\n")
    f_out.write("# - {name: depth, datatype: float64}\n")
    f_out.write("# - {name: duration_days, datatype: float64}\n")
    f_out.write("# - {name: sde, datatype: float64}\n")
    f_out.write("# - {name: decision, datatype: string}\n")
    f_out.write("# - {name: image_path, datatype: string}\n")
    f_out.write("# - {name: fits_path, datatype: string}\n")

    # Step 4: Write space-delimited table rows
    for row in rows:
        row_str = " ".join(row)
        f_out.write(row_str + "\n")

    f_out.close()


# ---------------------------------------------------------------------
# NAME: FITS Binary Table HLSP Generator
# FORMULA: hdu = fits.BinTableHDU.from_columns(columns)
# WHAT IT DOES: Packages processed time series into standard FITS table
# HOW IT HELPS: Produces archive-grade High-Level Science Products (HLSP)
# QUANTITIES:
#   fits_path : Target FITS output path (string)
#   t         : Time array (NumPy 1D array of float64, days)
#   f         : Normalized flux array (NumPy 1D array of float64)
#   err       : Flux uncertainty array (NumPy 1D array of float64)
#   target    : Target star identifier (string)
# ---------------------------------------------------------------------
def save_fits_table(fits_path, t, f, err, target):
    # Step 1: Create FITS table columns
    col_t = fits.Column(name="TIME", format="D", unit="BJD - 2457000", array=t)
    col_f = fits.Column(name="PDCSAP_FLUX", format="D", unit="e-/s", array=f)
    col_e = fits.Column(name="PDCSAP_FLUX_ERR", format="D", unit="e-/s", array=err)

    cols = fits.ColDefs([col_t, col_f, col_e])
    table_hdu = fits.BinTableHDU.from_columns(cols)

    # Step 2: Set header metadata
    table_hdu.header["EXTNAME"] = "LIGHTCURVE"
    table_hdu.header["OBJECT"] = target

    primary_hdu = fits.PrimaryHDU()
    primary_hdu.header["TELESCOP"] = "TESS"
    primary_hdu.header["CREATOR"] = "ExoHunter Scientific Pipeline"

    # Step 3: Write out HDU list
    hdulist = fits.HDUList([primary_hdu, table_hdu])
    hdulist.writeto(fits_path, overwrite=True)
    hdulist.close()
