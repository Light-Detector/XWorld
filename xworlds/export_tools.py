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
