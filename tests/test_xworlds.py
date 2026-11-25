# =====================================================================
# FILE: test_xworlds.py
# WHAT IT IS: Comprehensive test suite for XWorlds exoplanet pipeline
# WHAT IT DOES: Validates algorithms, vetting math, exports, and daemon helpers
# HOW IT HELPS: Guarantees pipeline accuracy, stability, and zero false positives
# =====================================================================

import os
import sys
import unittest
import numpy as np

# Ensure project root is on sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from xworlds import config, transit_math, export_tools, data_fetch
from server import exo_worker, exo_daemon


class TestXWorldsPipeline(unittest.TestCase):

    def test_config_thresholds(self):
        """Verify physics constants and safety thresholds."""
        self.assertLess(config.PERIOD_MIN, config.PERIOD_MAX)
        self.assertLess(config.DURATION_MIN, config.DURATION_MAX)
        self.assertLess(config.DEPTH_MIN, config.DEPTH_MAX)
        self.assertEqual(config.RAM_LIMIT_GIB, 3.50)
        self.assertEqual(config.PROJECT_NAME, "XWorlds")

    def test_ram_limit_check(self):
        """Verify memory safety check function."""
        is_safe = config.check_ram_limit()
        self.assertTrue(is_safe)

    def test_normalize_flux(self):
        """Verify median flux normalization."""
        f_raw = np.array([100.0, 200.0, 300.0], dtype=np.float64)
        f_norm = transit_math.normalize_flux(f_raw)
        self.assertAlmostEqual(float(np.median(f_norm)), 1.0, places=5)

    def test_median_filter_detrend(self):
        """Verify running median detrending flattens smooth trends."""
        t = np.linspace(0.0, 10.0, 200)
        # Baseline with slope
        f = 1.0 + (0.01 * t)
        f_detrend = transit_math.median_filter_detrend(t, f, 2.0)
        self.assertAlmostEqual(float(np.mean(f_detrend)), 1.0, places=2)

    def test_odd_even_vetting(self):
        """Verify identical odd/even transits pass vetting check."""
        t = np.linspace(0.0, 20.0, 600)
        p = 3.0
        t0 = 1.0
        dur = 0.15
        f = np.ones_like(t)

        transit_num = np.round((t - t0) / p)
        in_box = np.abs(t - (t0 + (transit_num * p))) <= (dur / 2.0)
        f[in_box] = 0.98

        diff_sigma, is_valid = transit_math.check_odd_even_depth(t, f, p, t0, dur)
        self.assertTrue(is_valid)
        self.assertLess(diff_sigma, config.ODD_EVEN_SIGMA_MAX)

    def test_box_sharpness(self):
        """Verify box profile sharpness on realistic trapezoidal transit."""
        t = np.linspace(0.0, 10.0, 1000)
        p = 2.5
        t0 = 0.5
        dur = 0.2
        f = np.ones_like(t)

        transit_num = np.round((t - t0) / p)
        phase_offset = np.abs(t - (t0 + (transit_num * p)))

        # Trapezoidal transit: flat core at 0.98, sloping ingress/egress to 0.995
        core = phase_offset <= (dur * 0.20)
        ingress = (phase_offset > (dur * 0.20)) & (phase_offset <= (dur * 0.50))
        f[core] = 0.98
        f[ingress] = 0.992

        sharpness, is_box = transit_math.check_box_sharpness(t, f, p, t0, dur)
        self.assertTrue(is_box)
        self.assertGreaterEqual(sharpness, config.SHARPNESS_MIN)

    def test_monotransit_check(self):
        """Verify isolated single transit dip detection and gap-edge rejection."""
        t = np.linspace(0.0, 30.0, 600)
        f = np.ones_like(t)
        # Deep isolated dip at t=15 (bracketed cleanly on both sides)
        f[295:305] = 0.97
        dip_depth, snr, is_mono = transit_math.check_monotransit(t, f)
        self.assertGreater(dip_depth, 0.02)
        self.assertTrue(is_mono)

        # Unbracketed sector-edge ramp must be rejected
        f_edge = np.ones_like(t)
        f_edge[-10:] = 0.97
        _, _, is_mono_edge = transit_math.check_monotransit(t, f_edge)
        self.assertFalse(is_mono_edge)

    def test_baseline_flatness_anti_sinusoid(self):
        """Verify continuous sinusoid variables are rejected while flat transits pass."""
        t = np.linspace(0.0, 27.0, 2000)
        # Sinusoid mimics BLS periodogram but oscillates up and down symmetrically
        f_sine = 1.0 + (0.015 * np.sin((2.0 * np.pi * t) / 0.806))
        _, is_flat_sine = transit_math.check_baseline_flatness(t, f_sine, 0.806, 0.60, 0.15, 0.015)
        self.assertFalse(is_flat_sine)

        # True localized transit over flat baseline passes cleanly
        t_p, f_p = exo_worker.generate_simulated_star(3.52, 1.25, 0.012, 0.12, 0.0015)
        _, is_flat_planet = transit_math.check_baseline_flatness(t_p, f_p, 3.52, 1.25, 0.12, 0.012)
        self.assertTrue(is_flat_planet)

    def test_bls_period_recovery(self):
        """Verify synthetic light curve generation and BLS transit detection."""
        t, f = exo_worker.generate_simulated_star(3.52, 1.25, 0.012, 0.12, 0.001)
        best_p, best_t0, best_depth, best_dur, best_sde = transit_math.box_least_squares_search(
            t, f, config.PERIOD_MIN, config.PERIOD_MAX
        )
        self.assertAlmostEqual(best_p, 3.52, delta=0.1)
        self.assertGreaterEqual(best_sde, config.SDE_THRESHOLD)

    def test_export_tools_ecsv(self):
        """Verify ECSV generation."""
        temp_csv = os.path.join(config.DATA_DIR, "test_temp_cand.csv")
        temp_ecsv = os.path.join(config.DATA_DIR, "test_temp_cand.ecsv")
        try:
            export_tools.save_candidates_csv_row(
                temp_csv, "TEST_STAR", 10.0, 20.0, 1.0, 3.5, 0.01, 0.1, 10.0,
                "planet_candidate", "none.png", "none.fits"
            )
            export_tools.export_ecsv_catalog(temp_csv, temp_ecsv)
            self.assertTrue(os.path.exists(temp_ecsv))
            with open(temp_ecsv, "r") as f_in:
                content = f_in.read()
            self.assertIn("# %ECSV 1.0", content)
            self.assertIn("TEST_STAR", content)
        finally:
            if os.path.exists(temp_csv):
                os.unlink(temp_csv)
            if os.path.exists(temp_ecsv):
                os.unlink(temp_ecsv)

    def test_mask_primary_transits(self):
        """Verify primary transit masking reveals shallow outer sibling."""
        total_days = 27.0
        n_points = int(total_days * 144)
        t = np.linspace(0.0, total_days, n_points)
        f = np.ones(n_points, dtype=np.float64)

        # Inject Planet b (P=3.52d, depth=0.015)
        trans_b = np.round((t - 1.25) / 3.52)
        in_b = np.abs(t - (1.25 + (trans_b * 3.52))) <= (0.12 / 2.0)
        f[in_b] = 1.0 - 0.015

        # Inject Planet c (P=8.45d, depth=0.008)
        trans_c = np.round((t - 2.40) / 8.45)
        in_c = np.abs(t - (2.40 + (trans_c * 8.45))) <= (0.16 / 2.0)
        f[in_c] = 1.0 - 0.008

        # Mask Planet b
        t_masked, f_masked = transit_math.mask_primary_transits(
            t, f, period=3.52, t0=1.25, dur=0.12, width_multiplier=1.5
        )
        self.assertLess(len(t_masked), len(t))

        # Planet b transits must be removed from f_masked
        trans_b_mask = np.round((t_masked - 1.25) / 3.52)
        in_b_mask = np.abs(t_masked - (1.25 + (trans_b_mask * 3.52))) <= (0.12 / 2.0)
        self.assertEqual(int(np.sum(in_b_mask)), 0)

        # BLS on residual flux should recover Planet c (P=8.45d)
        best_p, best_t0, best_depth, best_dur, best_sde = transit_math.box_least_squares_search(
            t_masked, f_masked, p_min=5.0, p_max=15.0
        )
        self.assertAlmostEqual(best_p, 8.45, delta=0.25)

    def test_fetch_toi_target_catalog(self):
        """Verify fetching single-planet TOI targets with orbital parameters."""
        targets = data_fetch.fetch_toi_target_catalog(limit=5)
        self.assertIsInstance(targets, list)
        self.assertGreater(len(targets), 0)
        first = targets[0]
        self.assertIn("tic_id", first)
        self.assertIn("period", first)
        self.assertIn("epoch", first)
        self.assertIn("duration", first)
        self.assertGreater(first["period"], 0.0)

    def test_fetch_sector_manifest_slice(self):
        """Verify slicing sector manifest returns valid target URLs."""
        items = data_fetch.fetch_sector_manifest_slice(sector=55, offset=0, count=3)
        self.assertIsInstance(items, list)
        self.assertGreater(len(items), 0)
        first = items[0]
        self.assertIn("tic_id", first)
        self.assertIn("url", first)

    def test_three_panel_diagnostic_plot(self):
        """Verify 3-panel transit diagnostic PNG generation."""
        t = np.linspace(0.0, 20.0, 400)
        f = np.ones_like(t)
        trend_f = np.ones_like(t)
        periods = np.linspace(1.0, 10.0, 50)
        sdes = np.ones_like(periods) * 1.5
        sdes[15] = 10.5
        best_p = float(periods[15])
        folded_t = ((np.mod(t - 1.0 + 0.5 * best_p, best_p) / best_p) - 0.5) * best_p * 24.0
        folded_f = np.copy(f)
        out_png = os.path.join(config.EXPORTS_DIR, "test_three_panel_tmp.png")
        try:
            res_path = export_tools.save_three_panel_diagnostic_plot(
                t,
                f,
                trend_f,
                periods,
                sdes,
                best_p,
                folded_t,
                folded_f,
                1.0,
                0.01,
                10.5,
                "TIC_TEST_3P",
                "planet_candidate",
                out_png
            )
            self.assertEqual(res_path, out_png)
            self.assertTrue(os.path.exists(out_png))
            self.assertGreater(os.path.getsize(out_png), 1000)
        finally:
            if os.path.exists(out_png):
                os.unlink(out_png)

    def test_paczynski_magnification(self):
        """Verify Paczynski single-lens curve symmetry, baseline, and safety guards."""
        t = np.array([-100.0, -2.0, 0.0, 2.0, 100.0], dtype=np.float64)
        mag = transit_math.paczynski_magnification(t, t0=0.0, u0=0.15, tE=10.0)
        self.assertAlmostEqual(float(mag[1]), float(mag[3]), places=6)
        self.assertGreater(float(mag[2]), 5.0)
        self.assertLess(float(mag[0]), 1.001)

        # Division-by-zero guard when tE <= 0 or u == 0
        mag_zero = transit_math.paczynski_magnification(np.array([0.0]), t0=0.0, u0=0.0, tE=0.0)
        self.assertTrue(np.all(np.isfinite(mag_zero)))

    def test_microlensing_pspl_and_anomaly(self):
        """Verify PSPL fitting, caustic spike detection, and microlensing 3-panel plot."""
        from lab.demonstration.core import prepare_light_curve
        from lab.demonstration.simulate import simulate_light_curve

        raw_planet = simulate_light_curve(kind="planet", seed=42, cadence_minutes=30.0)
        t_p, f_p, err_p, _ = prepare_light_curve(*raw_planet[:4])
        params_p, pspl_p = transit_math.fit_microlensing_pspl(t_p, f_p, err_p)
        d_chi2, max_sig, run_pts, is_anom, resid_p = transit_math.detect_caustic_anomaly(
            t_p, f_p, err_p, params_p
        )
        self.assertTrue(is_anom)
        self.assertGreater(d_chi2, 500.0)
        self.assertGreaterEqual(run_pts, 5)
        self.assertGreater(max_sig, 3.0)

        out_png = os.path.join(config.EXPORTS_DIR, "test_microlensing_tmp.png")
        try:
            res_path = export_tools.save_microlensing_three_panel_plot(
                t_p,
                f_p,
                err_p,
                pspl_p,
                resid_p,
                "ROMAN_TEST",
                "anomaly_candidate",
                out_png,
                params=params_p
            )
            self.assertEqual(res_path, out_png)
            self.assertTrue(os.path.exists(out_png))
            self.assertGreater(os.path.getsize(out_png), 1000)
        finally:
            if os.path.exists(out_png):
                os.unlink(out_png)

        raw_single = simulate_light_curve(kind="single", seed=42, cadence_minutes=30.0)
        t_s, f_s, err_s, _ = prepare_light_curve(*raw_single[:4])
        params_s, _ = transit_math.fit_microlensing_pspl(t_s, f_s, err_s)
        _, _, _, is_anom_single, _ = transit_math.detect_caustic_anomaly(
            t_s, f_s, err_s, params_s
        )
        self.assertFalse(is_anom_single)

    def test_normalize_flux_and_error(self):
        """Verify coupled normalization scales flux and error equally."""
        f_raw = np.array([1000.0, 2000.0, 3000.0], dtype=np.float64)
        e_raw = np.array([2.0, 4.0, 6.0], dtype=np.float64)
        f_norm, e_norm = transit_math.normalize_flux_and_error(f_raw, e_raw)
        self.assertAlmostEqual(float(np.median(f_norm)), 1.0, places=5)
        self.assertAlmostEqual(float(np.median(e_norm)), 0.002, places=5)

    def test_clean_outliers_and_gaps(self):
        """Verify 5-sigma flare clipping and 0.15d downlink gap margin masking."""
        t1 = np.linspace(1.0, 5.0, 200)
        t2 = np.linspace(5.6, 10.0, 200)
        t = np.concatenate([t1, t2])
        f = np.ones_like(t)
        err = np.full_like(t, 0.001)
        f[100] = 1.08
        f[0] = 1.05
        f[-1] = 0.94
        tc, fc, ec = transit_math.clean_tess_outliers_and_gaps(t, f, err)
        self.assertLess(len(tc), len(t))
        self.assertGreater(float(tc[0]), 1.14)
        self.assertLess(float(tc[-1]), 9.86)
        self.assertLess(float(np.max(fc)), 1.02)

    def test_odd_even_strict_eb_ratio(self):
        """Verify half-period EB fold fails oe_ratio < 0.65 strictly."""
        t = np.linspace(0.0, 28.0, 2000)
        f = np.ones_like(t)
        # Only even cycles at P=7.3d have a 5% eclipse (simulating 14.6d EB folded at P/2)
        tnum = np.round((t - 2.0) / 7.3)
        in_even = (np.abs(t - (2.0 + tnum * 7.3)) <= 0.10) & (np.mod(tnum, 2) == 0)
        f[in_even] = 0.95
        oe_ratio, _, has_both, is_valid = transit_math.check_odd_even_metrics(t, f, 7.3, 2.0, 0.20)
        self.assertTrue(has_both)
        self.assertLess(oe_ratio, 0.65)
        self.assertFalse(is_valid)

    def test_fits_transit_and_roman_schemas(self):
        """Verify TESS and ROMAN FITS tables write required columns and TELESCOP."""
        import astropy.io.fits as fits
        t_fits = os.path.join(config.EXPORTS_DIR, "test_tess_schema.fits")
        r_fits = os.path.join(config.EXPORTS_DIR, "test_roman_schema.fits")
        t = np.linspace(0.0, 5.0, 50)
        f = np.ones_like(t)
        e = np.full_like(t, 0.001)
        try:
            export_tools.save_transit_fits_table(
                t_fits, t, f, e, f, t * 24.0, "TIC_999", header_cards={"TICID": 999, "SECTOR": 55}
            )
            with fits.open(t_fits) as h_t:
                self.assertEqual(h_t[0].header["TELESCOP"], "TESS")
                self.assertIn("TIME_BTJD", h_t[1].columns.names)
                self.assertIn("FLUX_ERR_NORM", h_t[1].columns.names)

            export_tools.save_microlensing_fits_table(
                r_fits, t, f, e, f, np.zeros_like(t), "ROMAN_999", header_cards={"T0_D": 0.0}
            )
            with fits.open(r_fits) as h_r:
                self.assertEqual(h_r[0].header["TELESCOP"], "ROMAN")
                self.assertIn("TIME_REL_D", h_r[1].columns.names)
                self.assertIn("MAGNIFICATION", h_r[1].columns.names)
                self.assertIn("RESIDUAL_SIGMA", h_r[1].columns.names)
        finally:
            for p_rm in (t_fits, r_fits):
                if os.path.exists(p_rm):
                    os.unlink(p_rm)

    def test_daemon_helpers(self):
        """Verify token generation, zip bundle, isolation, and mobile viewport tag."""
        token = exo_daemon.get_or_create_token()
        self.assertEqual(len(token), 32)
        zip_bytes = exo_daemon.build_dynamic_zip_export()
        self.assertGreater(len(zip_bytes), 100)

        # Ensure daemon avoids heavy science imports before POSIX double-fork
        daemon_path = os.path.join(config.SERVER_DIR, "exo_daemon.py")
        with open(daemon_path, "r", encoding="utf-8") as f_daemon:
            daemon_src = f_daemon.read()
        for heavy_pkg in ("import numpy", "import scipy", "import astropy", "import matplotlib"):
            self.assertNotIn(heavy_pkg, daemon_src)

        # Ensure mobile dashboard carries required viewport meta tag
        with open(config.INDEX_HTML, "r", encoding="utf-8") as f_html:
            html_src = f_html.read()
        self.assertIn('<meta name="viewport" content="width=device-width, initial-scale=1.0">', html_src)

        # Verify self-contained offline HTML report has zero fetch calls
        offline_html = exo_daemon.build_offline_report_html(relative_paths=False).decode("utf-8")
        self.assertNotIn("fetch(", offline_html)
        zip_html = exo_daemon.build_offline_report_html(relative_paths=True).decode("utf-8")
        self.assertNotIn("fetch(", zip_html)

    def test_flux_err_normalization_raw_tess_units(self):
        """Verify raw e-/s flux and error normalize identically into TESS FITS."""
        import tempfile
        import astropy.io.fits as fits

        t, f_rel = exo_worker.generate_simulated_star(3.52, 1.25, 0.012, 0.12, 0.0015)
        f_raw = f_rel * 25000.0
        e_raw = np.full_like(f_raw, 55.0)
        with tempfile.TemporaryDirectory() as tmp_d:
            out_paths = exo_worker.build_output_paths(tmp_d)
            meta = {"ra": 120.0, "dec": -45.0, "teff": 5500.0, "rstar": 0.9, "sector": 55, "ticid": 111222}
            decision = exo_worker.evaluate_transit_signal(
                "TIC_111222", meta, t, f_raw, e_raw, out_paths, primary_mask_list=None, scan_mode="sector"
            )
            self.assertEqual(decision, "planet_candidate")
            fits_file = os.path.join(out_paths["exports_dir"], "hlsp_exo_tic_111222.fits")
            with fits.open(fits_file) as hdul:
                err_med = float(np.median(hdul[1].data["FLUX_ERR_NORM"]))
                self.assertLess(err_med, 0.05)
                self.assertAlmostEqual(err_med, 55.0 / 25000.0, delta=0.0005)
                self.assertAlmostEqual(float(hdul[1].header["RA_OBJ"]), 120.0, places=3)

    def test_mask_and_strip_toi_175_and_270(self):
        """Verify local epoch alignment masks primary TOI-175.01 and TOI-270.01."""
        cases = [
            ("TOI_175.01", 3.6906, 1.10, 0.052, 0.41, 9.80),
            ("TOI_270.01", 5.6601, 1.80, 0.089, 0.35, 11.40),
        ]
        for label, p_prim, t0_true, dur_prim, cat_drift, p_sib in cases:
            t, f = exo_worker.generate_simulated_two_planet_star(
                p_prim, t0_true, dur_prim, p_sib, 2.30, 0.008, 0.14, 0.001
            )
            t0_cat = (t0_true - cat_drift)
            aligned_p, aligned_t0, _, dip_ok = transit_math.refine_local_ephemeris(
                t, f, p_prim, t0_cat, dur_prim
            )
            self.assertTrue(dip_ok, label)
            t_res, f_res, _ = transit_math.mask_primary_transits_with_error(
                t, f, np.ones_like(f), aligned_p, aligned_t0, dur_prim, width_multiplier=1.5
            )
            _, _, best_p, _, _, _, _ = transit_math.box_least_squares_spectrum(
                t_res, f_res, 0.5, 14.0
            )
            self.assertGreater(abs(best_p - p_prim), 0.25, label)
            self.assertAlmostEqual(best_p, p_sib, delta=0.25, msg=label)

    def test_catalog_dedup_and_state_sync(self):
        """Verify CSV deduplication matches ECSV rows and state.json count."""
        import json
        import tempfile
        from astropy.table import Table

        with tempfile.TemporaryDirectory() as tmp_d:
            csv_p = os.path.join(tmp_d, "candidates.csv")
            ecsv_p = os.path.join(tmp_d, "candidates_scientific.ecsv")
            state_p = os.path.join(tmp_d, "state.json")
            for idx in range(2):
                export_tools.save_candidates_csv_row(
                    csv_p, "TIC_DUP_001", 10.0, 20.0, 1.0, 3.5 + idx, 0.01, 0.1, 11.0,
                    "planet_candidate", "p.png", "p.fits", scan_mode="sector"
                )
            export_tools.export_ecsv_catalog(csv_p, ecsv_p)
            exo_worker.update_pipeline_state("idle", "none", csv_p, state_p, "sector")
            tab = Table.read(ecsv_p, format="ascii.ecsv")
            with open(state_p, "r") as fs:
                st = json.load(fs)
            self.assertEqual(len(tab), 1)
            self.assertEqual(st["candidates_count"], 1)
            self.assertEqual(str(tab["period_days"].unit), "d")
            self.assertEqual(str(tab["ra"].unit), "deg")
            self.assertTrue(str(st["last_scan"]).endswith("+05:30"))
            self.assertTrue(str(st["last_update"]).endswith("+05:30"))

    def test_daemon_endpoints_zip_html_controls(self):
        """Verify HTTP endpoints for Base64 HTML, exact ZIP count, clear, restore, stop_scan."""
        import io
        import json
        import zipfile
        import tempfile
        import threading
        import urllib.request
        from http.server import HTTPServer

        orig_attrs = {
            "CANDIDATES_CSV": exo_daemon.CANDIDATES_CSV,
            "CANDIDATES_BACKUP_CSV": exo_daemon.CANDIDATES_BACKUP_CSV,
            "STATE_JSON": exo_daemon.STATE_JSON,
            "ECSV_FILE": exo_daemon.ECSV_FILE,
            "EXPORTS_DIR": config.EXPORTS_DIR,
        }
        with tempfile.TemporaryDirectory() as tmp_d:
            exp_dir = os.path.join(tmp_d, "exports")
            os.makedirs(exp_dir, exist_ok=True)
            csv_p = os.path.join(tmp_d, "candidates.csv")
            bak_p = os.path.join(tmp_d, "candidates_backup.csv")
            ecsv_p = os.path.join(tmp_d, "candidates_scientific.ecsv")
            state_p = os.path.join(tmp_d, "state.json")

            valid_png = os.path.join(exp_dir, "valid_plot.png")
            valid_fits = os.path.join(exp_dir, "valid_lc.fits")
            orphan_png = os.path.join(exp_dir, "orphan_junk.png")
            # Minimal valid 1x1 transparent PNG bytes
            png_bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
            with open(valid_png, "wb") as fp:
                fp.write(png_bytes)
            with open(orphan_png, "wb") as fo:
                fo.write(png_bytes)
            with open(valid_fits, "wb") as ff:
                ff.write(b"SIMPLE  =                    T")

            export_tools.save_candidates_csv_row(
                csv_p, "TIC_HTTP_1", 15.0, -25.0, 2.0, 4.5, 0.01, 0.12, 12.0,
                "planet_candidate", "valid_plot.png", "valid_lc.fits", scan_mode="sector"
            )
            export_tools.export_ecsv_catalog(csv_p, ecsv_p)
            exo_worker.update_pipeline_state("idle", "none", csv_p, state_p, "sector")

            exo_daemon.CANDIDATES_CSV = csv_p
            exo_daemon.CANDIDATES_BACKUP_CSV = bak_p
            exo_daemon.ECSV_FILE = ecsv_p
            exo_daemon.STATE_JSON = state_p
            config.EXPORTS_DIR = exp_dir
            config.CANDIDATES_CSV = csv_p
            config.CANDIDATES_ECSV = ecsv_p
            config.STATE_JSON = state_p

            srv = HTTPServer(("127.0.0.1", 0), exo_daemon.ExoHandler)
            port = srv.server_address[1]
            t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
            t_srv.start()
            base_url = "http://127.0.0.1:" + str(port)
            try:
                html_out = urllib.request.urlopen(base_url + "/api/export_html", timeout=5).read().decode("utf-8")
                self.assertNotIn("fetch(", html_out)
                self.assertIn("data:image/png;base64,", html_out)

                zip_bytes = urllib.request.urlopen(base_url + "/api/export_zip", timeout=5).read()
                with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
                    names = zf.namelist()
                    self.assertEqual(len(names), 4 + (2 * 1))
                    self.assertIn("exports/valid_plot.png", names)
                    self.assertIn("exports/valid_lc.fits", names)
                    self.assertNotIn("exports/orphan_junk.png", names)
                    z_idx = zf.read("index.html").decode("utf-8")
                    self.assertIn("exports/valid_plot.png", z_idx)
                    self.assertNotIn("fetch(", z_idx)

                stop_res = urllib.request.urlopen(base_url + "/api/stop_scan", timeout=5).read().decode("utf-8")
                self.assertIn("OK:", stop_res)
                urllib.request.urlopen(base_url + "/api/clear", timeout=5).read()
                st_cleared = json.loads(urllib.request.urlopen(base_url + "/api/state", timeout=5).read().decode("utf-8"))
                self.assertEqual(st_cleared["candidates_count"], 0)
                urllib.request.urlopen(base_url + "/api/restore", timeout=5).read()
                st_restored = json.loads(urllib.request.urlopen(base_url + "/api/state", timeout=5).read().decode("utf-8"))
                self.assertEqual(st_restored["candidates_count"], 1)
            finally:
                srv.shutdown()
                srv.server_close()
                exo_daemon.CANDIDATES_CSV = orig_attrs["CANDIDATES_CSV"]
                exo_daemon.CANDIDATES_BACKUP_CSV = orig_attrs["CANDIDATES_BACKUP_CSV"]
                exo_daemon.STATE_JSON = orig_attrs["STATE_JSON"]
                exo_daemon.ECSV_FILE = orig_attrs["ECSV_FILE"]
                config.EXPORTS_DIR = orig_attrs["EXPORTS_DIR"]
                config.CANDIDATES_CSV = orig_attrs["CANDIDATES_CSV"]
                config.CANDIDATES_ECSV = orig_attrs["ECSV_FILE"]
                config.STATE_JSON = orig_attrs["STATE_JSON"]

    def test_v4_equal_depth_binary_and_radius_gate(self):
        """Verify Upgrade 1 rejects deep binaries and large companions cleanly."""
        import tempfile
        import astropy.io.fits as fits

        self.assertEqual(config.PERIOD_MIN, 0.60)
        self.assertEqual(config.ECLIPSE_DEPTH_MAX, 0.045)
        self.assertEqual(config.COMPANION_RJUP_MAX, 2.5)

        r_comp_deep = transit_math.calc_companion_radius_rjup(0.08, 1.0)
        self.assertGreater(r_comp_deep, 2.5)

        with tempfile.TemporaryDirectory() as tmp_d:
            out_paths = exo_worker.build_output_paths(tmp_d)
            t1, f1 = exo_worker.generate_simulated_star(2.8, 1.0, 0.20, 0.12, 0.0015)
            err1 = np.full_like(f1, 0.0015, dtype=np.float64)
            meta1 = {"ra": 10.0, "dec": 20.0, "teff": 5800.0, "rstar": 1.8, "sector": 55, "ticid": 1001}
            verdict1 = exo_worker.evaluate_transit_signal(
                "TIC_V4_DEEP_EB", meta1, t1, f1, err1, out_paths, scan_mode="sector", offline=True
            )
            self.assertEqual(verdict1, "rejected_eclipsing_binary")
            fits_p1 = os.path.join(out_paths["exports_dir"], "hlsp_exo_tic_v4_deep_eb.fits")
            with fits.open(fits_p1) as hdul:
                self.assertGreater(float(hdul[1].header["RCOMP_RJ"]), 2.5)
                self.assertEqual(hdul[1].header["DISPOS"], "rejected_eclipsing_binary")
                self.assertEqual(hdul[1].header["SIMBAD"], "skipped")
                self.assertEqual(hdul[1].header["VSXTYPE"], "skipped")

            t2, f2 = exo_worker.generate_simulated_star(3.1, 1.1, 0.015, 0.12, 0.0012)
            err2 = np.full_like(f2, 0.0012, dtype=np.float64)
            meta2 = {"ra": 11.0, "dec": 21.0, "teff": 6200.0, "rstar": 2.6, "sector": 55, "ticid": 1002}
            verdict2 = exo_worker.evaluate_transit_signal(
                "TIC_V4_GIANT_COMP", meta2, t2, f2, err2, out_paths, scan_mode="sector", offline=True
            )
            self.assertEqual(verdict2, "rejected_eclipsing_binary")
            fits_p2 = os.path.join(out_paths["exports_dir"], "hlsp_exo_tic_v4_giant_comp.fits")
            with fits.open(fits_p2) as hdul2:
                self.assertGreater(float(hdul2[1].header["RCOMP_RJ"]), 2.5)
                self.assertEqual(hdul2[1].header["DISPOS"], "rejected_eclipsing_binary")

    def test_v4_secondary_eclipse_phase_half_gate(self):
        """Verify Upgrade 2 catches equal-parity EBs with phase 0.5 secondary eclipses."""
        import tempfile

        t, f = exo_worker.generate_simulated_star(3.2, 1.0, 0.012, 0.12, 0.0012)
        t0_sec = (1.0 + (0.5 * 3.2))
        n_sec = np.round((t - t0_sec) / 3.2)
        phase_sec = np.abs(t - (t0_sec + (n_sec * 3.2)))
        f[phase_sec <= 0.055] -= 0.004

        sec_depth, sec_snr = transit_math.calc_secondary_eclipse_snr(t, f, 3.2, 1.0, 0.12)
        self.assertGreater(sec_snr, 5.0)
        self.assertGreater(sec_depth, (0.10 * 0.012))

        with tempfile.TemporaryDirectory() as tmp_d:
            out_paths = exo_worker.build_output_paths(tmp_d)
            err = np.full_like(f, 0.0012, dtype=np.float64)
            meta = {"ra": 12.0, "dec": 22.0, "teff": 5600.0, "rstar": 0.9, "sector": 55, "ticid": 1003}
            verdict = exo_worker.evaluate_transit_signal(
                "TIC_V4_SEC_EB", meta, t, f, err, out_paths, scan_mode="sector"
            )
            self.assertEqual(verdict, "rejected_eclipsing_binary")

    def test_v4_scattered_light_and_batch_epoch_monotransits(self):
        """Verify Upgrade 3 rejects scattered-light spikes and shared-epoch glitches."""
        import tempfile
        import astropy.io.fits as fits

        rng = np.random.RandomState(7)
        t = np.linspace(0.0, 27.0, 1300)
        f = np.ones_like(t) + rng.normal(0.0, 0.001, len(t))
        err = np.full_like(t, 0.001, dtype=np.float64)
        dip_mask = (np.abs(t - 13.5) <= 0.12)
        f[dip_mask] -= 0.025
        err[np.abs(t - 13.5) <= 0.15] = 0.003

        _, _, is_mono, is_inst, epoch_d = transit_math.check_monotransit_vetted(t, f, err=err)
        self.assertFalse(is_mono)
        self.assertTrue(is_inst)
        self.assertAlmostEqual(epoch_d, 13.5, delta=0.2)

        with tempfile.TemporaryDirectory() as tmp_d:
            out_paths = exo_worker.build_output_paths(tmp_d)
            meta_err = {"ra": 13.0, "dec": -5.0, "teff": 4500.0, "rstar": 0.7, "sector": 55, "ticid": 1004}
            v_err = exo_worker.evaluate_transit_signal(
                "TIC_V4_SCAT_MONO", meta_err, t, f, err, out_paths, scan_mode="sector"
            )
            self.assertEqual(v_err, "rejected_instrumental")

            batch_recs = []
            f_clean1 = np.ones_like(t) + rng.normal(0.0, 0.001, len(t))
            f_clean1[np.abs(t - 13.5) <= 0.12] -= 0.030
            err_clean = np.full_like(t, 0.001, dtype=np.float64)
            meta_b1 = {"ra": 14.0, "dec": -6.0, "teff": 5200.0, "rstar": 0.8, "sector": 55, "ticid": 1005}
            v_b1 = exo_worker.evaluate_transit_signal(
                "TIC_V4_BATCH_A",
                meta_b1,
                t,
                f_clean1,
                err_clean,
                out_paths,
                scan_mode="sector",
                batch_mono_records=batch_recs,
                offline=True
            )
            self.assertEqual(v_b1, "monotransit_candidate")

            f_clean2 = np.ones_like(t) + rng.normal(0.0, 0.001, len(t))
            f_clean2[np.abs(t - 13.9) <= 0.12] -= 0.030
            meta_b2 = {"ra": 15.0, "dec": -6.1, "teff": 5300.0, "rstar": 0.85, "sector": 55, "ticid": 1006}
            v_b2 = exo_worker.evaluate_transit_signal(
                "TIC_V4_BATCH_B",
                meta_b2,
                t,
                f_clean2,
                err_clean,
                out_paths,
                scan_mode="sector",
                batch_mono_records=batch_recs,
                offline=True
            )
            self.assertEqual(v_b2, "rejected_instrumental")

            with open(out_paths["candidates_csv"], "r") as csv_f:
                csv_txt = csv_f.read()
            self.assertIn(",rejected_instrumental,TIC_V4_BATCH_A.png", csv_txt)
            self.assertNotIn(",monotransit_candidate,", csv_txt)
            fits_b1 = os.path.join(out_paths["exports_dir"], "hlsp_exo_tic_v4_batch_a.fits")
            with fits.open(fits_b1) as hdul:
                self.assertEqual(hdul[1].header["DISPOS"], "rejected_instrumental")

    def test_v4_per_orbit_step_jump_detrend_and_sharpness_floor(self):
        """Verify Upgrade 4 removes downlink step jumps cleanly and floors sharpness."""
        import tempfile

        rng = np.random.RandomState(11)
        t1 = np.linspace(0.0, 12.0, 720)
        t2 = np.linspace(13.0, 25.0, 720)
        t = np.concatenate([t1, t2])
        f1 = (1.000 + (0.002 * (t1 - 6.0))) + rng.normal(0.0, 0.001, len(t1))
        f2 = 1.022 + rng.normal(0.0, 0.001, len(t2))
        f = np.concatenate([f1, f2])
        err = np.full_like(t, 0.001, dtype=np.float64)

        t_seg, f_norm_seg, e_norm_seg, _, f_det_seg = transit_math.detrend_by_orbit_segments(
            t, f, err, gap_days=0.20, kernel_size=101
        )
        self.assertEqual(len(t_seg), len(t))
        self.assertLess(float(np.std(f_det_seg)), 0.003)
        self.assertLess(float(np.median(e_norm_seg)), 0.002)

        with tempfile.TemporaryDirectory() as tmp_d:
            out_paths = exo_worker.build_output_paths(tmp_d)
            meta = {"ra": 20.0, "dec": 30.0, "teff": 7500.0, "rstar": 1.8, "sector": 55, "ticid": 1007}
            verdict = exo_worker.evaluate_transit_signal(
                "TIC_V4_STEP_JUMP", meta, t, f, err, out_paths, scan_mode="sector", offline=True
            )
            self.assertEqual(verdict, "no_transit")

        f_noise = 1.0 + rng.normal(0.0, 0.002, len(t))
        sharp, _ = transit_math.calc_box_sharpness(t, f_noise, 0.8, 0.2, 0.1)
        self.assertLess(abs(sharp), 10.0)

    def test_v4_centroid_offset_background_eb_gate(self):
        """Verify Upgrade 5 detects photocenter shifts above 5 sigma as background EBs."""
        import tempfile

        rng = np.random.RandomState(19)
        t, f = exo_worker.generate_simulated_star(3.52, 1.25, 0.012, 0.12, 0.0012)
        err = np.full_like(f, 0.0012, dtype=np.float64)

        shifted_tr = (t - 1.25) + (0.5 * 3.52)
        phase_tr = np.mod(shifted_tr, 3.52) - (0.5 * 3.52)
        in_tr = (np.abs(phase_tr) <= 0.06)

        c1 = 120.0 + rng.normal(0.0, 0.01, len(t))
        c2 = 250.0 + rng.normal(0.0, 0.01, len(t))
        c1[in_tr] += 0.18
        c2[in_tr] -= 0.08

        sig, px = transit_math.calc_centroid_shift_sigma(c1, c2, in_tr)
        self.assertGreater(sig, 5.0)
        self.assertGreater(px, 0.05)

        with tempfile.TemporaryDirectory() as tmp_d:
            out_paths = exo_worker.build_output_paths(tmp_d)
            meta = {
                "ra": 25.0,
                "dec": -15.0,
                "teff": 5500.0,
                "rstar": 0.9,
                "sector": 55,
                "ticid": 1008,
                "mom_centr1": c1,
                "mom_centr2": c2
            }
            verdict = exo_worker.evaluate_transit_signal(
                "TIC_V4_BG_EB", meta, t, f, err, out_paths, scan_mode="sector", offline=True
            )
            self.assertEqual(verdict, "rejected_background_eb")

    def test_stage_d_catalog_vetting_and_queries(self):
        """Verify Stage D SIMBAD/VSX rules, curl mocks, skip logic, and 22-column schemas."""
        import json
        import tempfile
        from unittest.mock import patch
        import astropy.io.fits as fits
        from astropy.table import Table

        # Step 1: Validate Stage D classifier mapping rules directly
        d1, s1, v1 = transit_math.apply_stage_d_catalog_vetting("planet_candidate", "EB*", "none")
        self.assertEqual(d1, "rejected_known_binary")

        d2, s2, v2 = transit_math.apply_stage_d_catalog_vetting("planet_candidate", "none", "BY")
        self.assertEqual(d2, "rejected_known_variable")

        d3, s3, v3 = transit_math.apply_stage_d_catalog_vetting("planet_candidate", "*", "EP")
        self.assertEqual(d3, "planet_candidate")
        self.assertEqual(v3, "EP (Known Exoplanet)")

        # Ensure CEP (Cepheid variable) does not falsely trigger EP exoplanet exception
        d_cep, _, v_cep = transit_math.apply_stage_d_catalog_vetting("planet_candidate", "none", "CEP")
        self.assertEqual(d_cep, "rejected_known_variable")
        self.assertEqual(v_cep, "CEP")

        # Step 2: Test remote TAP query JSON parser and network failure handling
        class FakeProc:
            def __init__(self, rc, out_txt):
                self.returncode = rc
                self.stdout = out_txt
                self.stderr = ""

        simbad_json = json.dumps({
            "metadata": [{"name": "main_id"}, {"name": "otype"}, {"name": "otype_txt"}],
            "data": [["V* Test", "EB*", "Eclipsing binary"]]
        })
        vsx_json = json.dumps({
            "metadata": [{"name": "Name"}, {"name": "Type"}, {"name": "Period"}],
            "data": [["HAT-P-1", "EP", 4.46]]
        })
        with patch.object(data_fetch.subprocess, "run", return_value=FakeProc(0, simbad_json)):
            self.assertEqual(data_fetch.query_simbad_otype(120.0, -45.0), "EB*")
        with patch.object(data_fetch.subprocess, "run", return_value=FakeProc(0, vsx_json)):
            self.assertEqual(data_fetch.query_vsx_type(120.0, -45.0), "EP")
        with patch.object(data_fetch.subprocess, "run", side_effect=OSError("network unreachable")):
            self.assertEqual(data_fetch.query_simbad_otype(120.0, -45.0), "catalog_offline")
            self.assertEqual(data_fetch.query_vsx_type(120.0, -45.0), "catalog_offline")

        # Step 3: Verify full Stage D integration across candidate and non-candidate targets
        t, f = exo_worker.generate_simulated_star(3.52, 1.25, 0.012, 0.12, 0.0015)
        err = np.full_like(f, 0.0015, dtype=np.float64)
        meta_cand = {"ra": 45.0, "dec": 15.0, "teff": 5600.0, "rstar": 0.95, "sector": 55, "ticid": 2001}

        with tempfile.TemporaryDirectory() as tmp_d:
            out_paths = exo_worker.build_output_paths(tmp_d)

            with patch.object(data_fetch, "query_simbad_otype", return_value="EB*"), \
                 patch.object(data_fetch, "query_vsx_type", return_value="none"):
                v_eb = exo_worker.evaluate_transit_signal(
                    "TIC_STAGED_EB", meta_cand, t, f, err, out_paths, scan_mode="sector", offline=False
                )
            self.assertEqual(v_eb, "rejected_known_binary")

            with patch.object(data_fetch, "query_simbad_otype", return_value="none"), \
                 patch.object(data_fetch, "query_vsx_type", return_value="BY"):
                v_var = exo_worker.evaluate_transit_signal(
                    "TIC_STAGED_VAR", meta_cand, t, f, err, out_paths, scan_mode="sector", offline=False
                )
            self.assertEqual(v_var, "rejected_known_variable")

            with patch.object(data_fetch, "query_simbad_otype", return_value="*"), \
                 patch.object(data_fetch, "query_vsx_type", return_value="EP"):
                v_ep = exo_worker.evaluate_transit_signal(
                    "TIC_STAGED_EP", meta_cand, t, f, err, out_paths, scan_mode="sector", offline=False
                )
            self.assertEqual(v_ep, "planet_candidate")
            fits_ep = os.path.join(out_paths["exports_dir"], "hlsp_exo_tic_staged_ep.fits")
            with fits.open(fits_ep) as h_ep:
                self.assertEqual(h_ep[1].header["SIMBAD"], "*")
                self.assertEqual(h_ep[1].header["VSXTYPE"], "EP (Known Exoplanet)")
                self.assertIn("SECSNR", h_ep[1].header)
                self.assertIn("CENTSIG", h_ep[1].header)

            with patch.object(data_fetch, "query_simbad_otype", return_value="catalog_offline"), \
                 patch.object(data_fetch, "query_vsx_type", return_value="catalog_offline"):
                v_off = exo_worker.evaluate_transit_signal(
                    "TIC_STAGED_OFF", meta_cand, t, f, err, out_paths, scan_mode="sector", offline=False
                )
            self.assertEqual(v_off, "planet_candidate")

            # No-transit quiet star must skip Stage D completely without network calls
            rng = np.random.RandomState(55)
            f_quiet = 1.0 + rng.normal(0.0, 0.001, len(t))
            with patch.object(data_fetch, "query_simbad_otype", side_effect=AssertionError("Should skip")) as m_s, \
                 patch.object(data_fetch, "query_vsx_type", side_effect=AssertionError("Should skip")) as m_v:
                v_quiet = exo_worker.evaluate_transit_signal(
                    "TIC_STAGED_QUIET", meta_cand, t, f_quiet, err, out_paths, scan_mode="sector", offline=False
                )
            self.assertEqual(v_quiet, "no_transit")
            self.assertFalse(m_s.called)
            self.assertFalse(m_v.called)
            fits_q = os.path.join(out_paths["exports_dir"], "hlsp_exo_tic_staged_quiet.fits")
            with fits.open(fits_q) as h_q:
                self.assertEqual(h_q[1].header["SIMBAD"], "skipped")
                self.assertEqual(h_q[1].header["VSXTYPE"], "skipped")

            # Verify ECSV reads space-containing "EP (Known Exoplanet)" and jupiterRad unit cleanly
            tab = Table.read(out_paths["candidates_ecsv"], format="ascii.ecsv")
            self.assertEqual(len(tab), 5)
            self.assertEqual(str(tab["r_comp_rjup"].unit), "jupiterRad")
            ep_idx = list(tab["target"]).index("TIC_STAGED_EP")
            self.assertEqual(str(tab["vsx_type"][ep_idx]), "EP (Known Exoplanet)")

        # Step 4: Verify 17-column legacy backfill in CSV/ECSV and daemon UI HTML
        row_17 = [
            "TIC_OLD17", "10.0", "20.0", "1.0", "3.5", "0.01", "0.1", "10.0",
            "0.98", "1.5", "0.0", "5500.0", "0.9", "sector", "planet_candidate",
            "none.png", "none.fits"
        ]
        backfilled = export_tools.normalize_catalog_row(row_17)
        self.assertEqual(len(backfilled), 22)
        self.assertEqual(backfilled[17], "0.0")
        self.assertEqual(backfilled[20], "none")
        self.assertEqual(backfilled[21], "none")

        with tempfile.TemporaryDirectory() as tmp_ui:
            csv_ui = os.path.join(tmp_ui, "candidates.csv")
            ecsv_ui = os.path.join(tmp_ui, "candidates_scientific.ecsv")
            with open(csv_ui, "w", encoding="utf-8") as fw:
                fw.write(
                    "target,ra,dec,t0_days,period_days,depth,duration_days,sde,"
                    + "oe_ratio,box_sharpness,mono_snr,teff_k,rstar_rsun,"
                    + "scan_mode,decision,image_path,fits_path\n"
                )
                fw.write(",".join(row_17) + "\n")
            export_tools.export_ecsv_catalog(csv_ui, ecsv_ui)
            orig_csv = exo_daemon.CANDIDATES_CSV
            orig_ecsv = exo_daemon.ECSV_FILE
            exo_daemon.CANDIDATES_CSV = csv_ui
            exo_daemon.ECSV_FILE = ecsv_ui
            try:
                recs = exo_daemon.parse_candidates_dicts()
                self.assertEqual(len(recs), 1)
                self.assertEqual(recs[0]["r_comp_rjup"], "0.0")
                self.assertEqual(recs[0]["simbad_type"], "none")
                self.assertEqual(recs[0]["vsx_type"], "none")
                rep_html = exo_daemon.build_offline_report_html(relative_paths=False).decode("utf-8")
                self.assertIn("R_comp (Rjup)", rep_html)
                self.assertIn("SIMBAD / VSX", rep_html)
                self.assertNotIn("fetch(", rep_html)
            finally:
                exo_daemon.CANDIDATES_CSV = orig_csv
                exo_daemon.ECSV_FILE = orig_ecsv

    def test_static_style_and_stdlib_isolation(self):
        """Verify strict coding rules, stdlib daemon isolation, and doc blocks."""
        import ast
        import tokenize

        stdlib_mods = {
            "os", "sys", "json", "time", "signal", "secrets", "io",
            "zipfile", "csv", "base64", "html", "shutil", "datetime",
            "subprocess", "http", "urllib", "xworlds"
        }
        core_files = [
            os.path.join(BASE_DIR, "xworlds", "config.py"),
            os.path.join(BASE_DIR, "xworlds", "transit_math.py"),
            os.path.join(BASE_DIR, "xworlds", "data_fetch.py"),
            os.path.join(BASE_DIR, "xworlds", "export_tools.py"),
            os.path.join(BASE_DIR, "server", "exo_worker.py"),
            os.path.join(BASE_DIR, "server", "exo_daemon.py"),
        ]
        for fpath in core_files:
            with open(fpath, "rb") as fb:
                semis = []
                for tok in tokenize.tokenize(fb.readline):
                    if tok.type == tokenize.OP and tok.string == ";":
                        semis.append(tok.start[0])
                self.assertEqual(semis, [], fpath)

            with open(fpath, "r", encoding="utf-8") as fs:
                src = fs.read()
            lines = src.splitlines()
            tree = ast.parse(src, fpath)

            if_exps = []
            comps = []
            for node in ast.walk(tree):
                if isinstance(node, ast.IfExp):
                    if_exps.append(node.lineno)
                elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                    comps.append(node.lineno)
            self.assertEqual(if_exps, [], fpath)
            self.assertEqual(comps, [], fpath)

            top_block = "\n".join(lines[:10])
            for req in ("FILE:", "WHAT IT IS:", "WHAT IT DOES:", "HOW IT HELPS:"):
                self.assertIn(req, top_block, fpath)

            if os.path.basename(fpath) == "exo_daemon.py":
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            mod_root = alias.name.split(".")[0]
                            self.assertIn(mod_root, stdlib_mods)
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        mod_root = node.module.split(".")[0]
                        self.assertIn(mod_root, stdlib_mods)


if __name__ == "__main__":
    unittest.main()
