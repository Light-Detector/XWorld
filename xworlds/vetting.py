# =====================================================================
# FILE: vetting.py
# WHAT IT IS: Pure standard-library candidate bucketing and report module
# WHAT IT DOES: Sanitizes radii, classifies buckets, and builds offline HTML
# HOW IT HELPS: Shares clean vetting rules across daemon and science workers
# =====================================================================

import os
import math
import json
import html
import base64

_NEUTRAL_CATALOG_TOKENS = (
    "",
    "none",
    "skipped",
    "catalog_offline",
    "unknown",
    "clear_novel"
)

_NEUTRAL_SIMBAD_TOKENS = (
    "",
    "none",
    "skipped",
    "catalog_offline",
    "unknown",
    "clear_novel",
    "*",
    "star"
)

_KNOWN_DECISION_TOKENS = (
    "known_exoplanet",
    "known_toi",
    "known_eb",
    "known_variable",
    "known_fp",
    "known_ctoi_match",
    "rejected_known_binary",
    "rejected_known_variable",
    "rejected_exofop_fp"
)

_POSITIVE_DECISION_TOKENS = (
    "planet_candidate",
    "sibling_candidate",
    "monotransit_candidate",
    "microlensing_anomaly",
    "microlensing_wing_anomaly",
    "microlensing_parallax_anomaly",
    "microlensing_ffp_candidate",
    "ffp_candidate",
    "short_ffp_finite_source",
    "short_ffp_point_source",
    "anomaly_candidate"
)

_UNSURE_DECISION_TOKENS = (
    "unsure",
    "marginal_candidate",
    "mono_transit_candidate",
    "uncertain",
    "marginal",
    "manual_review"
)


# ---------------------------------------------------------------------
# NAME: Float Parsing Helper
# FORMULA: val = float(raw_val) if finite else default_val
# WHAT IT DOES: Converts candidate metric strings into safe finite floats
# HOW IT HELPS: Prevents ValueError crashes on missing or non-numeric cells
# QUANTITIES:
#   raw_val     : Input string, float, integer, or None
#   default_val : Fallback float when conversion fails (float)
#   parsed      : Finite floating-point result (float)
# ---------------------------------------------------------------------
def _safe_float(raw_val, default_val=0.0):
    if raw_val is None:
        return float(default_val)
    text = str(raw_val).strip()
    if len(text) == 0:
        return float(default_val)
    try:
        parsed = float(text)
    except Exception:
        return float(default_val)
    if not math.isfinite(parsed):
        return float(default_val)
    return parsed


# ---------------------------------------------------------------------
# NAME: Stellar Radius Sanitizer
# FORMULA: clean_r = rstar if (finite(rstar) and rstar > 0.0) else 0.0
# WHAT IT DOES: Clamps missing or negative stellar radii to 0.0 R_Sun
# HOW IT HELPS: Prevents invalid -1.0 R_Sun catalog metadata from breaking vetting
# QUANTITIES:
#   rstar_val : Raw stellar radius from FITS header or TOI table (float/str)
#   clean_r   : Validated stellar radius in solar radii or 0.0 (float, R_Sun)
# ---------------------------------------------------------------------
def sanitize_stellar_radius(rstar_val):
    # Step 1: Parse input safely and reject non-finite or non-positive values
    val = _safe_float(rstar_val, 0.0)
    if val <= 0.0:
        return 0.0
    return val


# ---------------------------------------------------------------------
# NAME: Stellar Effective Temperature Sanitizer
# FORMULA: clean_teff = teff if (finite(teff) and teff > 0.0) else 0.0
# WHAT IT DOES: Converts None, NaN, or non-positive Teff values to 0.0 K
# HOW IT HELPS: Eliminates -1.0 FITS sentinel leaks in CSV, ECSV, and FITS
# QUANTITIES:
#   teff_val   : Raw stellar Teff from FITS header or catalog table (float/str)
#   clean_teff : Validated stellar effective temperature in Kelvin or 0.0 (float, K)
# ---------------------------------------------------------------------
def sanitize_teff_k(teff_val):
    val = _safe_float(teff_val, 0.0)
    if val <= 0.0:
        return 0.0
    return val


# ---------------------------------------------------------------------
# NAME: Benchmark Target Detector
# FORMULA: is_bench = target.upper().startswith("ROMAN_SIM_")
# WHAT IT DOES: Identifies synthetic Roman benchmark targets in result views
# HOW IT HELPS: Adds a Benchmark badge so live positives stand out clearly
# QUANTITIES:
#   target_name : Candidate target identifier string (string)
#   is_bench    : True when target is a Roman simulation benchmark (bool)
# ---------------------------------------------------------------------
def is_benchmark_target(target_name):
    clean = str(target_name).strip().upper()
    return clean.startswith("ROMAN_SIM_")


# ---------------------------------------------------------------------
# NAME: Candidate UI Bucket Classifier
# FORMULA: bucket in ("positive", "unsure", "known", "negative")
# WHAT IT DOES: Maps candidate decisions and catalog tags into four UI buckets
# HOW IT HELPS: Keeps dashboard tabs and offline HTML report tabs identical
# QUANTITIES:
#   record : Normalized candidate dictionary from CSV or API JSON (dict)
#   bucket : UI classification bucket string (string)
# ---------------------------------------------------------------------
def classify_candidate_bucket(record):
    # Step 1: Extract normalized decision and catalog tag strings
    dec = str(record.get("decision", "")).strip().lower()
    simbad = str(record.get("simbad_type", "")).strip().lower()
    vsx = str(record.get("vsx_type", "")).strip().lower()
    exofop = str(record.get("exofop_status", "")).strip().lower()

    # Step 2: Match known catalog entries across ExoFOP, VSX, SIMBAD, or decision
    if dec in _KNOWN_DECISION_TOKENS:
        return "known"
    if exofop not in _NEUTRAL_CATALOG_TOKENS:
        return "known"
    if vsx not in _NEUTRAL_CATALOG_TOKENS:
        return "known"
    if simbad not in _NEUTRAL_SIMBAD_TOKENS:
        return "known"

    # Step 3: Enforce strict negative routing for all rejected, no_transit, and pspl_normal decisions
    if dec.startswith("rejected_") or dec == "no_transit" or dec == "pspl_normal":
        return "negative"

    # Step 4: Match confirmed novel planet, monotransit, and microlensing positives
    if dec in _POSITIVE_DECISION_TOKENS:
        return "positive"

    # Step 5: Route only explicit uncertain or marginal decisions into unsure bucket
    if dec in _UNSURE_DECISION_TOKENS:
        return "unsure"

    # Step 6: Default all remaining unrecognized decisions to negative
    return "negative"


def normalize_export_relpath(raw_path):
    """Return safe relative path under exports/ (flat, permanent/, permanent/<cat>/, temp/) or empty string."""
    clean = str(raw_path or "").strip().replace("\\", "/")
    while clean.startswith("/"):
        clean = clean[1:]
    if clean.startswith("exports/"):
        clean = clean[len("exports/"):]
    if len(clean) == 0 or clean == "none.png" or clean == "none.fits":
        return ""
    if "\x00" in clean:
        return ""
    parts = clean.split("/")
    for seg in parts:
        if len(seg) == 0 or seg == "." or seg == ".." or ".." in seg:
            return ""
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2 and parts[0] in ("permanent", "temp"):
        base_seg = parts[1]
        if base_seg == "none.png" or base_seg == "none.fits":
            return ""
        return parts[0] + "/" + base_seg
    if len(parts) == 3 and parts[0] == "permanent" and parts[1] in ("ogle", "tess", "simulated"):
        base_seg = parts[2]
        if base_seg == "none.png" or base_seg == "none.fits":
            return ""
        return "permanent/" + parts[1] + "/" + base_seg
    return ""


def resolve_safe_export_file(exports_dir, raw_path):
    """Resolve an existing file strictly inside exports_dir across legacy, permanent/, and temp/."""
    rel = normalize_export_relpath(raw_path)
    if len(rel) == 0:
        return ""
    root_real = os.path.realpath(os.path.abspath(exports_dir))
    cand_real = os.path.realpath(os.path.join(root_real, rel))
    if not cand_real.startswith(root_real + os.sep):
        return ""
    if os.path.isfile(cand_real):
        return cand_real
    return ""


def load_microlensing_meta_map(meta_path):
    """Load per-target microlensing corner and sampler metadata dictionary."""
    if not meta_path or not os.path.isfile(meta_path):
        return {}
    try:
        with open(meta_path, "r", encoding="utf-8") as f_in:
            obj = json.load(f_in)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    return {}


def save_microlensing_meta_entry(
    meta_path,
    target,
    corner_path="",
    sampler_used="",
    logz=None,
    logz_err=None,
    reduced_chi2=None,
    auto_z=None,
    dchi2_pie=None,
    pien=None,
    piee=None,
    binary_topology=None,
    u_c=None,
    s_mirror=None,
    s_w=None,
    blend_warning=None,
    binary_warning=None,
    theta_E_mas=None,
    pi_E=None,
    M_Msun=None,
    D_l_kpc=None,
    r_E_AU=None,
    r_perp_AU=None,
    M_p_Mearth=None,
    bs_1l2s_fp=None,
    bs_1l2s_delta_chi2=None,
    short_ffp_flag=None,
    short_ffp_decision=None,
    short_ffp_is_finite_source=None,
    short_ffp_rho=None,
    fspl_peak_mag=None,
    extra_fields=None
):
    """Persist per-target microlensing fit and physics metadata atomically without altering 26-col CSVs."""
    clean_target = str(target).strip().replace(" ", "_")
    if len(clean_target) == 0 or not meta_path:
        return
    data = load_microlensing_meta_map(meta_path)
    if logz is not None:
        logz_str = str(round(float(logz), 4))
    else:
        logz_str = ""
    if logz_err is not None:
        logz_err_str = str(round(float(logz_err), 4))
    else:
        logz_err_str = ""
    entry_obj = {
        "corner_path": str(corner_path).strip(),
        "sampler_used": str(sampler_used).strip(),
        "logz": logz_str,
        "logz_err": logz_err_str
    }
    if reduced_chi2 is not None and math.isfinite(float(reduced_chi2)):
        entry_obj["reduced_chi2"] = str(round(float(reduced_chi2), 3))
    if auto_z is not None and math.isfinite(float(auto_z)):
        entry_obj["auto_z"] = str(round(float(auto_z), 2))
    if dchi2_pie is not None and math.isfinite(float(dchi2_pie)):
        entry_obj["dchi2_pie"] = str(round(float(dchi2_pie), 1))
    if pien is not None and math.isfinite(float(pien)):
        entry_obj["pien"] = str(round(float(pien), 4))
    if piee is not None and math.isfinite(float(piee)):
        entry_obj["piee"] = str(round(float(piee), 4))

    float_specs = (
        ("u_c", u_c, 4),
        ("s_mirror", s_mirror, 4),
        ("s_w", s_w, 4),
        ("theta_E_mas", theta_E_mas, 5),
        ("pi_E", pi_E, 5),
        ("M_Msun", M_Msun, 4),
        ("D_l_kpc", D_l_kpc, 3),
        ("r_E_AU", r_E_AU, 3),
        ("r_perp_AU", r_perp_AU, 3),
        ("M_p_Mearth", M_p_Mearth, 2),
        ("bs_1l2s_delta_chi2", bs_1l2s_delta_chi2, 2),
        ("short_ffp_rho", short_ffp_rho, 5),
        ("fspl_peak_mag", fspl_peak_mag, 3),
    )
    for f_key, f_val, f_prec in float_specs:
        if f_val is not None:
            parsed_f = _safe_float(f_val, float("nan"))
            if math.isfinite(parsed_f):
                entry_obj[f_key] = str(round(parsed_f, f_prec))

    if binary_topology is not None and str(binary_topology).strip() != "":
        entry_obj["binary_topology"] = str(binary_topology).strip()
    if blend_warning is not None:
        entry_obj["blend_warning"] = bool(blend_warning)
    if binary_warning is not None and str(binary_warning).strip() != "":
        entry_obj["binary_warning"] = str(binary_warning).strip()
    if bs_1l2s_fp is not None:
        entry_obj["bs_1l2s_fp"] = bool(bs_1l2s_fp)
    if short_ffp_flag is not None:
        entry_obj["short_ffp_flag"] = bool(short_ffp_flag)
    if short_ffp_decision is not None and str(short_ffp_decision).strip() != "":
        entry_obj["short_ffp_decision"] = str(short_ffp_decision).strip()
    if short_ffp_is_finite_source is not None:
        entry_obj["short_ffp_is_finite_source"] = bool(short_ffp_is_finite_source)

    if isinstance(extra_fields, dict):
        for ek, ev in extra_fields.items():
            if ev is not None:
                entry_obj[str(ek)] = ev

    data[clean_target] = entry_obj
    try:
        abs_meta = os.path.abspath(meta_path)
        parent_dir = os.path.dirname(abs_meta)
        if len(parent_dir) > 0:
            os.makedirs(parent_dir, exist_ok=True)
        tmp_meta = abs_meta + ".tmp." + str(os.getpid())
        with open(tmp_meta, "w", encoding="utf-8") as f_out:
            json.dump(data, f_out, indent=2)
        os.replace(tmp_meta, abs_meta)
    except Exception:
        pass


# ---------------------------------------------------------------------
# NAME: Static Offline HTML Discovery Report Builder
# FORMULA: html_bytes = template(filter_tabs, cards_by_bucket, log).encode("utf-8")
# WHAT IT DOES: Builds standalone mobile-ready HTML report with zero fetch calls
# HOW IT HELPS: Enables offline inspection by Positives, Unsure, Known, Negatives
# QUANTITIES:
#   records        : Candidate record dictionaries ordered oldest-to-newest (list)
#   telemetry_text : Complete worker telemetry log text (string)
#   gen_time       : IST generation timestamp string (string)
#   exports_dir    : Directory containing exported PNG/FITS files (string)
#   relative_paths : True for ZIP relative exports/ paths, False for Base64 PNGs
#   html_bytes     : UTF-8 encoded HTML document bytes (bytes)
# ---------------------------------------------------------------------
def build_offline_report_html_from_records(records, telemetry_text, gen_time, exports_dir, relative_paths=False):
    # Step 1: Reverse records newest-first for report presentation
    reversed_records = []
    idx = len(records) - 1
    while idx >= 0:
        reversed_records.append(records[idx])
        idx = (idx - 1)

    bucket_counts = {
        "all": len(reversed_records),
        "positive": 0,
        "unsure": 0,
        "known": 0,
        "negative": 0
    }
    cards_html = []

    # Step 2: Render candidate cards tagged with bucket attributes and badges
    for rec in reversed_records:
        bucket = classify_candidate_bucket(rec)
        if bucket in bucket_counts:
            bucket_counts[bucket] = (bucket_counts[bucket] + 1)

        target_raw = rec.get("target", "")
        target_esc = html.escape(str(target_raw))
        dec_raw = str(rec.get("decision", ""))
        dec_esc = html.escape(dec_raw)
        mode_raw = str(rec.get("scan_mode", ""))

        card_cls = "card"
        tag_cls = "tag"
        if "planet" in dec_raw or "sibling" in dec_raw or "monotransit" in dec_raw or "ctoi" in dec_raw or "ffp" in dec_raw:
            card_cls = "card card-planet"
            tag_cls = "tag tag-planet"
        elif "microlensing" in dec_raw or "anomaly" in dec_raw:
            card_cls = "card card-anomaly"
            tag_cls = "tag tag-anomaly"
        elif bucket == "unsure":
            card_cls = "card card-unsure"
            tag_cls = "tag tag-unsure"
        elif bucket == "known":
            card_cls = "card card-known"
            tag_cls = "tag tag-known"
        elif "rejected" in dec_raw:
            card_cls = "card card-rejected"
            tag_cls = "tag tag-rejected"

        is_micro = False
        if "microlensing" in dec_raw or mode_raw in ("microlensing", "ogle") or "ffp" in dec_raw or "pspl" in dec_raw:
            is_micro = True
        elif "anomaly" in dec_raw and mode_raw not in ("sibling", "sector", "faint"):
            is_micro = True

        if is_micro:
            try:
                amp_val = float(rec["depth"])
                peak_mag = (1.0 + amp_val)
                amp_text = str(round(peak_mag, 2)) + "x Peak (+" + str(round(amp_val, 2)) + "x Amp)"
            except Exception:
                amp_text = html.escape(str(rec.get("depth", "")))
            try:
                anom_hr = (float(rec["duration_days"]) * 24.0)
                dur_text = str(round(anom_hr, 2)) + " h"
            except Exception:
                dur_text = html.escape(str(rec.get("duration_days", "")))

            lbl_p = "Timescale tE (d)"
            lbl_d = "Magnification Peak"
            lbl_dur = "Anomaly Duration"
            lbl_sig = "Peak Deviation"
            sig_val = html.escape(str(rec.get("sde", ""))) + " sigma"
        else:
            try:
                dep_val = float(rec["depth"])
                pct_val = round(dep_val * 100.0, 3)
                ppm_val = int(round(dep_val * 1000000.0))
                amp_text = str(pct_val) + "% (" + str(ppm_val) + " ppm)"
            except Exception:
                amp_text = html.escape(str(rec.get("depth", "")))
            try:
                dur_hr = (float(rec["duration_days"]) * 24.0)
                dur_text = str(round(dur_hr, 2)) + " h"
            except Exception:
                dur_text = html.escape(str(rec.get("duration_days", "")))

            lbl_p = "Period (d)"
            lbl_d = "Transit Depth"
            lbl_dur = "Duration"
            lbl_sig = "BLS SDE"
            sig_val = html.escape(str(rec.get("sde", "")))

        img_rel = normalize_export_relpath(rec.get("image_path", ""))
        fits_rel = normalize_export_relpath(rec.get("fits_path", ""))
        img_html = ""
        fits_html = ""

        if relative_paths:
            if len(img_rel) > 0:
                rel_img = "exports/" + html.escape(img_rel)
                img_html = "<img class='plot-img' src='" + rel_img + "' alt='Diagnostic Plot'>"
            if len(fits_rel) > 0:
                rel_fits = "exports/" + html.escape(fits_rel)
                fits_html = "<a class='file-link' href='" + rel_fits + "'>Download HLSP FITS</a>"
        else:
            full_img_path = resolve_safe_export_file(exports_dir, img_rel)
            if len(full_img_path) > 0:
                f_img = open(full_img_path, "rb")
                img_b64 = base64.b64encode(f_img.read()).decode("ascii")
                f_img.close()
                img_html = "<img class='plot-img' src='data:image/png;base64," + img_b64 + "' alt='Diagnostic Plot'>"
            if len(fits_rel) > 0:
                fits_html = "<span class='file-link'>HLSP FITS: " + html.escape(os.path.basename(fits_rel)) + "</span>"

        src_esc = html.escape(str(rec.get("hlsp_source", "none")))
        teff_num = _safe_float(rec.get("teff_k"), 0.0)
        if teff_num > 0.0:
            teff_esc = html.escape(str(rec.get("teff_k", "")))
        else:
            teff_esc = "N/A"
        if is_micro:
            micro_parts = []
            samp_raw = str(rec.get("sampler_used", "")).strip()
            if len(samp_raw) > 0:
                micro_parts.append(
                    "<div class='metric-item'><span class='metric-label'>Sampler</span><span class='metric-val'>"
                    + html.escape(samp_raw)
                    + "</span></div>"
                )
            lnz_raw = str(rec.get("logz", "")).strip()
            lnz_err_raw = str(rec.get("logz_err", "")).strip()
            if len(lnz_raw) > 0:
                if len(lnz_err_raw) > 0:
                    lnz_disp = lnz_raw + " +/- " + lnz_err_raw
                else:
                    lnz_disp = lnz_raw
                micro_parts.append(
                    "<div class='metric-item'><span class='metric-label'>ln(Z)</span><span class='metric-val'>"
                    + html.escape(lnz_disp)
                    + "</span></div>"
                )
            topo_raw = str(rec.get("binary_topology", "")).strip()
            if len(topo_raw) > 0:
                topo_disp = topo_raw
                uc_raw = str(rec.get("u_c", "")).strip()
                sm_raw = str(rec.get("s_mirror", "")).strip()
                sw_raw = str(rec.get("s_w", "")).strip()
                if len(uc_raw) > 0:
                    topo_disp = topo_disp + " | uc=" + uc_raw
                if len(sm_raw) > 0:
                    topo_disp = topo_disp + " | 1/s=" + sm_raw
                if len(sw_raw) > 0:
                    topo_disp = topo_disp + " | sw=" + sw_raw
                if rec.get("blend_warning") is True:
                    topo_disp = topo_disp + " (blend warn)"
                micro_parts.append(
                    "<div class='metric-item'><span class='metric-label'>Topology / Mirrors</span><span class='metric-val'>"
                    + html.escape(topo_disp)
                    + "</span></div>"
                )
            mass_raw = str(rec.get("M_Msun", "")).strip()
            dl_raw = str(rec.get("D_l_kpc", "")).strip()
            re_raw = str(rec.get("r_E_AU", "")).strip()
            mp_raw = str(rec.get("M_p_Mearth", "")).strip()
            if len(mass_raw) > 0 or len(dl_raw) > 0:
                phys_parts = []
                if len(mass_raw) > 0:
                    phys_parts.append("M=" + mass_raw + "Msun")
                if len(dl_raw) > 0:
                    phys_parts.append("Dl=" + dl_raw + "kpc")
                if len(re_raw) > 0:
                    phys_parts.append("rE=" + re_raw + "AU")
                if len(mp_raw) > 0:
                    phys_parts.append("Mp=" + mp_raw + "Me")
                micro_parts.append(
                    "<div class='metric-item'><span class='metric-label'>Physical Weighing</span><span class='metric-val'>"
                    + html.escape(" | ".join(phys_parts))
                    + "</span></div>"
                )
            bs_flag = rec.get("bs_1l2s_fp")
            bs_dchi2 = str(rec.get("bs_1l2s_delta_chi2", "")).strip()
            if (bs_flag is not None and str(bs_flag) != "") or len(bs_dchi2) > 0:
                if bs_flag is True or str(bs_flag).lower() == "true":
                    bs_disp = "FP flagged"
                else:
                    bs_disp = "clear"
                if len(bs_dchi2) > 0:
                    bs_disp = bs_disp + " (dChi2=" + bs_dchi2 + ")"
                micro_parts.append(
                    "<div class='metric-item'><span class='metric-label'>1L2S Veto</span><span class='metric-val'>"
                    + html.escape(bs_disp)
                    + "</span></div>"
                )
            sffp_dec = str(rec.get("short_ffp_decision", "")).strip()
            sffp_flag = rec.get("short_ffp_flag")
            if len(sffp_dec) > 0 or (sffp_flag is not None and str(sffp_flag) != ""):
                if len(sffp_dec) > 0:
                    sffp_disp = sffp_dec
                elif sffp_flag is True or str(sffp_flag).lower() == "true":
                    sffp_disp = "short_ffp_candidate"
                else:
                    sffp_disp = "not_short_ffp"
                sffp_rho = str(rec.get("short_ffp_rho", "")).strip()
                if len(sffp_rho) > 0:
                    sffp_disp = sffp_disp + " (rho=" + sffp_rho + ")"
                micro_parts.append(
                    "<div class='metric-item'><span class='metric-label'>Short FFP</span><span class='metric-val'>"
                    + html.escape(sffp_disp)
                    + "</span></div>"
                )
            extra_metrics_html = "".join(micro_parts)
        if not is_micro:
            rcomp_num = _safe_float(rec.get("r_comp_rjup"), 0.0)
            if rcomp_num > 0.0:
                rcomp_esc = html.escape(str(rec.get("r_comp_rjup", "0.0")))
            else:
                rcomp_esc = "N/A"
            simbad_esc = html.escape(str(rec.get("simbad_type", "none")))
            vsx_esc = html.escape(str(rec.get("vsx_type", "none")))
            exofop_esc = html.escape(str(rec.get("exofop_status", "none")))
            msec_raw = str(rec.get("multisector_status", "none"))
            xsec_raw = str(rec.get("extra_sectors_checked", "0"))
            try:
                xsec_n = int(float(xsec_raw))
            except Exception:
                xsec_n = 0
            if xsec_n > 0:
                msec_disp = msec_raw + " (" + str(xsec_n) + ")"
            else:
                msec_disp = msec_raw
            msec_esc = html.escape(msec_disp)
            extra_metrics_html = (
                "<div class='metric-item'><span class='metric-label'>O/E Ratio | Sharp</span><span class='metric-val'>"
                + html.escape(str(rec.get("oe_ratio", "")))
                + " | "
                + html.escape(str(rec.get("box_sharpness", "")))
                + "</span></div>"
                + "<div class='metric-item'><span class='metric-label'>R_comp (Rjup)</span><span class='metric-val'>"
                + rcomp_esc
                + "</span></div>"
                + "<div class='metric-item'><span class='metric-label'>SIMBAD / VSX</span><span class='metric-val'>"
                + simbad_esc
                + " / "
                + vsx_esc
                + "</span></div>"
                + "<div class='metric-item'><span class='metric-label'>ExoFOP</span><span class='metric-val'>"
                + exofop_esc
                + "</span></div>"
                + "<div class='metric-item'><span class='metric-label'>Multi-Sector</span><span class='metric-val'>"
                + msec_esc
                + "</span></div>"
            )

        benchmark_html = ""
        if is_benchmark_target(target_raw):
            benchmark_html = "<span class='tag tag-benchmark'>Benchmark</span>"
        tid_up = str(target_raw or "").strip().upper()
        img_low = str(rec.get("image_path", "")).strip().lower().replace("\\", "/")
        fits_low = str(rec.get("fits_path", "")).strip().lower().replace("\\", "/")
        hlsp_up = str(rec.get("hlsp_source", "")).strip().upper()
        is_sim_rec = (
            tid_up.startswith("ROMAN_SIM_")
            or tid_up.startswith("SIM_")
            or tid_up.startswith("SYNTH_")
            or ("_SIM_" in tid_up)
            or (tid_up == "TIC_987654321")
            or ("permanent/simulated/" in img_low)
            or ("permanent/simulated/" in fits_low)
            or (hlsp_up == "ROMAN")
            or (mode_raw == "offline")
        )
        if is_sim_rec:
            benchmark_html = benchmark_html + "<span class='tag tag-simulated'>SIMULATED</span>"

        links_html = ""
        if len(fits_html) > 0:
            links_html = "<div class='card-links'>" + fits_html + "</div>"

        card_block = (
            "<div class='" + card_cls + "' data-bucket='" + bucket + "'>"
            + "<div class='card-header'>"
            + "<div class='card-title'>" + target_esc + "</div>"
            + "<div class='tag-group'>" + benchmark_html + "<span class='" + tag_cls + "'>" + dec_esc + "</span></div>"
            + "</div>"
            + "<div class='metrics-grid'>"
            + "<div class='metric-item'><span class='metric-label'>" + lbl_p + "</span><span class='metric-val'>" + html.escape(str(rec.get("period_days", ""))) + "</span></div>"
            + "<div class='metric-item'><span class='metric-label'>Epoch t0 (d)</span><span class='metric-val'>" + html.escape(str(rec.get("t0_days", ""))) + "</span></div>"
            + "<div class='metric-item'><span class='metric-label'>" + lbl_d + "</span><span class='metric-val'>" + amp_text + "</span></div>"
            + "<div class='metric-item'><span class='metric-label'>" + lbl_dur + "</span><span class='metric-val'>" + dur_text + "</span></div>"
            + "<div class='metric-item'><span class='metric-label'>" + lbl_sig + "</span><span class='metric-val'>" + sig_val + "</span></div>"
            + extra_metrics_html
            + "<div class='metric-item'><span class='metric-label'>Source</span><span class='metric-val'>" + src_esc + "</span></div>"
            + "<div class='metric-item'><span class='metric-label'>RA / Dec (deg)</span><span class='metric-val'>" + html.escape(str(rec.get("ra", ""))) + ", " + html.escape(str(rec.get("dec", ""))) + "</span></div>"
            + "<div class='metric-item'><span class='metric-label'>Mode | Teff (K)</span><span class='metric-val'>" + html.escape(mode_raw) + " | " + teff_esc + "</span></div>"
            + "</div>"
            + img_html
            + links_html
            + "</div>"
        )
        cards_html.append(card_block)

    if len(cards_html) == 0:
        cards_body = "<p class='subtitle'>No candidate rows in catalog.</p>"
    else:
        cards_body = "\n".join(cards_html)

    tabs_html = (
        "<div class='tabs-bar' role='tablist'>"
        + "<button class='tab-btn active' data-filter='all' onclick=\"filterReportCards('all', this)\">All (" + str(bucket_counts["all"]) + ")</button>"
        + "<button class='tab-btn' data-filter='positive' onclick=\"filterReportCards('positive', this)\">Positives (" + str(bucket_counts["positive"]) + ")</button>"
        + "<button class='tab-btn' data-filter='unsure' onclick=\"filterReportCards('unsure', this)\">Unsure (" + str(bucket_counts["unsure"]) + ")</button>"
        + "<button class='tab-btn' data-filter='known' onclick=\"filterReportCards('known', this)\">Known (" + str(bucket_counts["known"]) + ")</button>"
        + "<button class='tab-btn' data-filter='negative' onclick=\"filterReportCards('negative', this)\">Negatives (" + str(bucket_counts["negative"]) + ")</button>"
        + "</div>"
    )

    # Step 3: Wrap tabs, cards, log panel, and offline DOM filter script into HTML bytes
    full_html = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>XWorlds Offline Discovery Report</title>
  <style>
    * { box-sizing: border-box; }
    body { background: #0d1117; color: #c9d1d9; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; padding: 12px; line-height: 1.4; }
    .container { max-width: 960px; margin: 0 auto; }
    h1 { color: #58a6ff; font-size: 20px; margin: 0 0 4px 0; }
    .subtitle { color: #8b949e; font-size: 13px; margin: 0 0 12px 0; }
    .tabs-bar { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }
    .tab-btn { background: #161b22; color: #c9d1d9; border: 1px solid #30363d; border-radius: 6px; padding: 6px 10px; font-size: 12px; font-weight: 600; cursor: pointer; }
    .tab-btn.active { background: #1f6feb; color: #ffffff; border-color: #1f6feb; }
    .card { background: #161b22; border: 1px solid #30363d; border-left: 4px solid #8b949e; border-radius: 8px; padding: 12px; margin-bottom: 14px; }
    .card-planet { border-left-color: #3fb950; }
    .card-anomaly { border-left-color: #f0883e; }
    .card-unsure { border-left-color: #d29922; }
    .card-known { border-left-color: #58a6ff; }
    .card-rejected { border-left-color: #f85149; }
    .card-header { display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; margin-bottom: 8px; }
    .card-title { font-size: 15px; font-weight: 700; color: #f0f6fc; word-break: break-word; }
    .tag-group { display: flex; flex-wrap: wrap; gap: 4px; justify-content: flex-end; align-items: center; }
    .tag { display: inline-block; padding: 2px 7px; border-radius: 4px; font-size: 11px; font-weight: 700; background: #30363d; color: #c9d1d9; white-space: nowrap; }
    .tag-planet { background: #23863633; color: #3fb950; }
    .tag-anomaly { background: #f0883e33; color: #f0883e; }
    .tag-unsure { background: #d2992233; color: #e3b341; }
    .tag-known { background: #1f6feb33; color: #79c0ff; }
    .tag-rejected { background: #da363333; color: #f85149; }
    .tag-benchmark { background: #6e40c933; color: #d2a8ff; border: 1px solid #6e40c9; }
    .tag-simulated { background: #1f6feb33; color: #79c0ff; border: 1px solid #388bfd; }
    .metrics-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px; font-size: 12px; margin-bottom: 10px; }
    .metric-item { background: #0d1117; border: 1px solid #21262d; border-radius: 4px; padding: 5px 7px; }
    .metric-label { color: #8b949e; font-size: 10px; display: block; }
    .metric-val { color: #f0f6fc; font-weight: 600; word-break: break-word; }
    .plot-img { width: 100%; height: auto; border-radius: 6px; border: 1px solid #30363d; display: block; margin-bottom: 8px; }
    .file-link { color: #58a6ff; font-size: 12px; font-weight: 600; text-decoration: none; }
    .log-details { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 12px; margin-top: 16px; }
    .log-details summary { cursor: pointer; font-weight: 700; color: #58a6ff; font-size: 14px; }
    .log-pre { background: #010409; border: 1px solid #30363d; border-radius: 6px; color: #8b949e; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; padding: 10px; margin-top: 10px; max-height: 360px; overflow-y: auto; white-space: pre-wrap; word-break: break-word; }
  </style>
</head>
<body>
  <div class="container">
    <h1>XWorlds Scientific Discovery Report</h1>
    <p class="subtitle">Static Offline Export | Candidates: """ + str(len(reversed_records)) + """ | Generated: """ + html.escape(str(gen_time)) + """</p>
    """ + tabs_html + """
    <div id="cards-list">
    """ + cards_body + """
    </div>
    <details class='log-details'>
      <summary>Worker Telemetry Log</summary>
      <pre class='log-pre'>""" + html.escape(str(telemetry_text)) + """</pre>
    </details>
  </div>
  <script>
    function filterReportCards(bucketName, btnEl) {
      var btns = document.querySelectorAll('.tab-btn');
      for (var i = 0; i < btns.length; i++) {
        btns[i].classList.remove('active');
      }
      if (btnEl) {
        btnEl.classList.add('active');
      }
      var cards = document.querySelectorAll('.card[data-bucket]');
      for (var j = 0; j < cards.length; j++) {
        var b = cards[j].getAttribute('data-bucket');
        if (bucketName === 'all' || b === bucketName) {
          cards[j].style.display = '';
        } else {
          cards[j].style.display = 'none';
        }
      }
    }
  </script>
</body>
</html>
"""
    html_bytes = full_html.encode("utf-8")
    return html_bytes
