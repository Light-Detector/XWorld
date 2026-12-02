# =====================================================================
# FILE: test_xworlds.py
# WHAT IT IS: Comprehensive test suite for XWorlds exoplanet pipeline
# WHAT IT DOES: Validates algorithms, vetting math, exports, and daemon helpers
# HOW IT HELPS: Guarantees pipeline accuracy, stability, and zero false positives
# =====================================================================

import os
import sys
import tempfile
import unittest
import numpy as np

# Ensure project root is on sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from xworlds import config, transit_math, export_tools, data_fetch
from server import exo_worker, exo_daemon


class TestXWorldsPipeline(unittest.TestCase):

    def setUp(self):
        self._orig_toi_cache_path = getattr(data_fetch, "TOI_CACHE_FILE", None)
        self._orig_telemetry_log_path = getattr(data_fetch, "_TELEMETRY_LOG_PATH", None)
        self._iso_tmp_dir = tempfile.TemporaryDirectory()
        data_fetch.set_toi_cache_path(os.path.join(self._iso_tmp_dir.name, "toi_cache.csv"))
        data_fetch.set_telemetry_log_path(os.path.join(self._iso_tmp_dir.name, "pipeline.log"))

    def tearDown(self):
        data_fetch.set_toi_cache_path(self._orig_toi_cache_path)
        data_fetch.set_telemetry_log_path(self._orig_telemetry_log_path)
        self._iso_tmp_dir.cleanup()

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
        for heavy_pkg in (
            "import numpy",
            "import scipy",
            "import astropy",
            "import matplotlib",
            "import VBMicrolensing",
            "import emcee"
        ):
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
            "LOG_FILE": exo_daemon.LOG_FILE,
            "EXPORTS_DIR": config.EXPORTS_DIR,
        }
        with tempfile.TemporaryDirectory() as tmp_d:
            exp_dir = os.path.join(tmp_d, "exports")
            os.makedirs(exp_dir, exist_ok=True)
            csv_p = os.path.join(tmp_d, "candidates.csv")
            bak_p = os.path.join(tmp_d, "candidates_backup.csv")
            ecsv_p = os.path.join(tmp_d, "candidates_scientific.ecsv")
            state_p = os.path.join(tmp_d, "state.json")
            log_p = os.path.join(tmp_d, "pipeline.log")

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
            with open(log_p, "w", encoding="utf-8") as fl:
                fl.write("[15:58:36 IST] Worker test log line <escaped>\n")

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
            exo_daemon.LOG_FILE = log_p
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
                slug = exo_daemon.build_run_timestamp_slug()
                self.assertTrue(slug.endswith("_IST"))

                resp_html = urllib.request.urlopen(base_url + "/api/export_html", timeout=5)
                self.assertIn(
                    "xworlds_report_" + slug + ".html",
                    resp_html.headers.get("Content-Disposition", "")
                )
                html_out = resp_html.read().decode("utf-8")
                self.assertNotIn("fetch(", html_out)
                self.assertIn("data:image/png;base64,", html_out)
                self.assertIn("<details class='log-details'>", html_out)
                self.assertIn("Worker test log line &lt;escaped&gt;", html_out)

                resp_ecsv = urllib.request.urlopen(base_url + "/api/export_ecsv", timeout=5)
                self.assertIn(
                    "xworlds_catalog_" + slug + ".ecsv",
                    resp_ecsv.headers.get("Content-Disposition", "")
                )

                resp_log = urllib.request.urlopen(base_url + "/api/export_log", timeout=5)
                self.assertIn(
                    "xworlds_telemetry_" + slug + ".log",
                    resp_log.headers.get("Content-Disposition", "")
                )
                self.assertIn("Worker test log line <escaped>", resp_log.read().decode("utf-8"))

                resp_zip = urllib.request.urlopen(base_url + "/api/export_zip", timeout=5)
                self.assertIn(
                    "xworlds_results_" + slug + ".zip",
                    resp_zip.headers.get("Content-Disposition", "")
                )
                zip_bytes = resp_zip.read()
                with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
                    names = zf.namelist()
                    self.assertEqual(len(names), 5 + (2 * 1))
                    self.assertIn("worker_telemetry.log", names)
                    self.assertIn("exports/valid_plot.png", names)
                    self.assertIn("exports/valid_lc.fits", names)
                    self.assertNotIn("exports/orphan_junk.png", names)
                    z_idx = zf.read("index.html").decode("utf-8")
                    self.assertIn("exports/valid_plot.png", z_idx)
                    self.assertIn("Worker Telemetry Log", z_idx)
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
                exo_daemon.LOG_FILE = orig_attrs["LOG_FILE"]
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
        """Verify Stage D SIMBAD/VSX rules, curl mocks, skip logic, and 26-column schemas."""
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
                 patch.object(data_fetch, "query_vsx_type", return_value="EP"), \
                 patch.object(data_fetch, "query_exofop_tess", return_value="clear_novel"), \
                 patch.object(data_fetch, "fetch_other_tess_sector_urls", return_value=[]):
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
                 patch.object(data_fetch, "query_vsx_type", return_value="catalog_offline"), \
                 patch.object(data_fetch, "query_exofop_tess", return_value="clear_novel"), \
                 patch.object(data_fetch, "fetch_other_tess_sector_urls", return_value=[]):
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

            # Verify ECSV reads space-containing "EP (Known Exoplanet)", int64 XSECTORS, and jupiterRad
            tab = Table.read(out_paths["candidates_ecsv"], format="ascii.ecsv")
            self.assertEqual(len(tab), 5)
            self.assertEqual(len(tab.colnames), 26)
            self.assertEqual(str(tab["r_comp_rjup"].unit), "jupiterRad")
            self.assertEqual(tab["extra_sectors_checked"].dtype.kind, "i")
            ep_idx = list(tab["target"]).index("TIC_STAGED_EP")
            self.assertEqual(str(tab["vsx_type"][ep_idx]), "EP (Known Exoplanet)")
            self.assertEqual(str(tab["exofop_status"][ep_idx]), "clear_novel")
            self.assertEqual(str(tab["hlsp_source"][ep_idx]), "SPOC")

        # Step 4: Verify 17-column and 22-column legacy backfill to 26 cols in CSV/ECSV and UI HTML
        row_17 = [
            "TIC_OLD17", "10.0", "20.0", "1.0", "3.5", "0.01", "0.1", "10.0",
            "0.98", "1.5", "0.0", "5500.0", "0.9", "sector", "planet_candidate",
            "none.png", "none.fits"
        ]
        backfilled = export_tools.normalize_catalog_row(row_17)
        self.assertEqual(len(backfilled), 26)
        self.assertEqual(backfilled[17], "0.0")
        self.assertEqual(backfilled[20], "none")
        self.assertEqual(backfilled[21], "none")
        self.assertEqual(backfilled[22], "none")
        self.assertEqual(backfilled[23], "none")
        self.assertEqual(backfilled[24], "0")
        self.assertEqual(backfilled[25], "none")

        row_22 = list(row_17) + ["0.5", "0.0", "0.0", "*", "none"]
        backfilled_22 = export_tools.normalize_catalog_row(row_22)
        self.assertEqual(len(backfilled_22), 26)
        self.assertEqual(backfilled_22[24], "0")
        self.assertEqual(backfilled_22[25], "none")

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
                self.assertEqual(recs[0]["exofop_status"], "none")
                self.assertEqual(recs[0]["multisector_status"], "none")
                self.assertEqual(recs[0]["extra_sectors_checked"], "0")
                self.assertEqual(recs[0]["hlsp_source"], "none")
                rep_html = exo_daemon.build_offline_report_html(relative_paths=False).decode("utf-8")
                self.assertIn("R_comp (Rjup)", rep_html)
                self.assertIn("SIMBAD / VSX", rep_html)
                self.assertIn("ExoFOP", rep_html)
                self.assertIn("Multi-Sector", rep_html)
                self.assertIn("Source", rep_html)
                self.assertNotIn("fetch(", rep_html)
            finally:
                exo_daemon.CANDIDATES_CSV = orig_csv
                exo_daemon.ECSV_FILE = orig_ecsv

    def test_phase0_median_filter_edges_and_low_sde_giant(self):
        """Verify nearest median filter edges, low-SDE giant gating, and defaults."""
        import tempfile

        self.assertEqual(config.SECTOR_DEFAULT, 108)
        self.assertEqual(config.BATCH_LIMIT, 15)

        t1 = np.linspace(0.0, 12.0, 600)
        t2 = np.linspace(13.0, 25.0, 600)
        t_edge = np.concatenate([t1, t2])
        f_edge = np.concatenate([
            1.02 - (0.003 * t1),
            0.98 + (0.003 * (t2 - 13.0))
        ])
        err_edge = np.full_like(t_edge, 0.0005, dtype=np.float64)
        _, _, _, _, f_det = transit_math.detrend_by_orbit_segments(
            t_edge, f_edge, err_edge, gap_days=0.20, kernel_size=101
        )
        self.assertGreater(float(np.min(f_det)), 0.990)
        self.assertLess(abs(float(f_det[0]) - 1.0), 0.006)
        self.assertLess(abs(float(f_det[-1]) - 1.0), 0.006)

        rng = np.random.RandomState(42)
        t_low = np.linspace(0.0, 26.0, 900)
        f_low = 1.0 + rng.normal(0.0, 0.0012, len(t_low))
        phase_mask = (np.mod(t_low - 1.0, 4.2) < 0.08)
        f_low[phase_mask] -= 0.0005
        err_low = np.full_like(t_low, 0.0012, dtype=np.float64)

        with tempfile.TemporaryDirectory() as tmp_d:
            out_paths = exo_worker.build_output_paths(tmp_d)
            meta = {
                "ra": 45.0,
                "dec": -20.0,
                "teff": 4200.0,
                "rstar": 30.0,
                "sector": 108,
                "ticid": 990001
            }
            verdict = exo_worker.evaluate_transit_signal(
                "TIC_PHASE0_GIANT", meta, t_low, f_low, err_low,
                out_paths, scan_mode="sector", offline=True
            )
            self.assertEqual(verdict, "no_transit")

    def test_phase1_exofop_vetting_and_queries(self):
        """Verify Stage E1 ExoFOP query parsing, classifier rules, and selective worker gate."""
        import json
        import tempfile
        from unittest.mock import patch

        # Step 1: Verify direct Stage E1 classifier rules
        self.assertEqual(
            transit_math.apply_exofop_vetting("planet_candidate", "known_fp"),
            "rejected_exofop_fp"
        )
        self.assertEqual(
            transit_math.apply_exofop_vetting("planet_candidate", "known_ctoi"),
            "known_ctoi_match"
        )
        self.assertEqual(
            transit_math.apply_exofop_vetting("planet_candidate", "known_toi"),
            "rejected_alias"
        )
        self.assertEqual(
            transit_math.apply_exofop_vetting("planet_candidate", "clear_novel"),
            "planet_candidate"
        )
        self.assertEqual(
            transit_math.apply_exofop_vetting("sibling_candidate", "catalog_offline"),
            "sibling_candidate"
        )

        # Step 2: Verify ExoFOP HTML AG-Grid rowData parsing and period matching
        class FakeProc:
            def __init__(self, rc, out_txt):
                self.returncode = rc
                self.stdout = out_txt
                self.stderr = ""

        html_fp = (
            "<html><script>\n"
            + "var rowData = "
            + json.dumps([{"toi": "TOI 1031.01", "ctoi": "TIC 304021498.01", "disp_tess": "EB", "disp_tfop": "FP"}])
            + ";\n"
            + "var rowData2 = [];\n"
            + "var rowData3 = "
            + json.dumps([{"prov": "toi"}, {"name": "TIC 304021498.01", "toi": "TOI 1031.01", "per": 5.6526}])
            + ";\n"
            + "</script></html>"
        )
        with patch.object(data_fetch.subprocess, "run", return_value=FakeProc(0, html_fp)):
            self.assertEqual(data_fetch.query_exofop_tess(304021498, 5.65), "known_fp")
            self.assertEqual(data_fetch.query_exofop_tess(304021498, 12.40), "clear_novel")

        html_toi = (
            "<html><script>\n"
            + "var rowData = "
            + json.dumps([{"toi": "TOI 144.01", "ctoi": "TIC 261136679.01", "disp_tess": "CP", "disp_tfop": "CP"}])
            + ";\n"
            + "var rowData2 = [];\n"
            + "var rowData3 = "
            + json.dumps([{"prov": "toi"}, {"name": "TIC 261136679.01", "toi": "TOI 144.01", "per": 6.2678}])
            + ";\n"
            + "</script></html>"
        )
        with patch.object(data_fetch.subprocess, "run", return_value=FakeProc(0, html_toi)):
            self.assertEqual(data_fetch.query_exofop_tess("TIC 261136679", 6.27), "known_toi")
            self.assertEqual(data_fetch.query_exofop_tess("TIC 261136679", 3.134), "known_toi")
            self.assertEqual(data_fetch.query_exofop_tess("TIC 261136679", 11.50), "clear_novel")

        html_ctoi = (
            "<html><script>\n"
            + "var rowData = [];\n"
            + "var rowData2 = "
            + json.dumps([{"ctoi": "TIC 65610.01", "cdisp": "PC", "tdisp": ""}])
            + ";\n"
            + "var rowData3 = "
            + json.dumps([{"prov": "ctoi"}, {"name": "TIC 65610.01", "per": 5.8828}])
            + ";\n"
            + "</script></html>"
        )
        with patch.object(data_fetch.subprocess, "run", return_value=FakeProc(0, html_ctoi)):
            self.assertEqual(data_fetch.query_exofop_tess(65610, 5.88), "known_ctoi")

        html_empty = "<html><script>var rowData = [];\nvar rowData2 = [];</script></html>"
        with patch.object(data_fetch.subprocess, "run", return_value=FakeProc(0, html_empty)):
            self.assertEqual(data_fetch.query_exofop_tess(2001, 3.52), "clear_novel")

        with patch.object(data_fetch.subprocess, "run", side_effect=OSError("timeout")):
            self.assertEqual(data_fetch.query_exofop_tess(2001, 3.52), "catalog_offline")

        # Step 3: Verify selective Stage E1 worker gating and quiet skip
        t, f = exo_worker.generate_simulated_star(3.52, 1.25, 0.012, 0.12, 0.0015)
        err = np.full_like(f, 0.0015, dtype=np.float64)
        meta = {"ra": 45.0, "dec": 15.0, "teff": 5600.0, "rstar": 0.95, "sector": 108, "ticid": 445566}

        with tempfile.TemporaryDirectory() as tmp_d:
            out_paths = exo_worker.build_output_paths(tmp_d)
            cases = [
                ("TIC_E1_FP", "known_fp", "rejected_exofop_fp"),
                ("TIC_E1_CTOI", "known_ctoi", "known_ctoi_match"),
                ("TIC_E1_TOI", "known_toi", "rejected_alias"),
                ("TIC_E1_NOVEL", "clear_novel", "planet_candidate"),
                ("TIC_E1_OFF", "catalog_offline", "planet_candidate"),
            ]
            for tid, exo_st, exp_dec in cases:
                with patch.object(data_fetch, "query_simbad_otype", return_value="*"), \
                     patch.object(data_fetch, "query_vsx_type", return_value="none"), \
                     patch.object(data_fetch, "query_exofop_tess", return_value=exo_st), \
                     patch.object(data_fetch, "fetch_other_tess_sector_urls", return_value=[]):
                    verdict = exo_worker.evaluate_transit_signal(
                        tid, meta, t, f, err, out_paths, scan_mode="sector", offline=False
                    )
                    self.assertEqual(verdict, exp_dec)

            rng = np.random.RandomState(77)
            f_quiet = 1.0 + rng.normal(0.0, 0.001, len(t))
            with patch.object(data_fetch, "query_simbad_otype", return_value="none") as m_sim, \
                 patch.object(data_fetch, "query_vsx_type", return_value="none") as m_vsx, \
                 patch.object(data_fetch, "query_exofop_tess", return_value="clear_novel") as m_exo:
                v_q = exo_worker.evaluate_transit_signal(
                    "TIC_E1_QUIET", meta, t, f_quiet, err, out_paths, scan_mode="sector", offline=False
                )
                self.assertEqual(v_q, "no_transit")
                m_sim.assert_not_called()
                m_vsx.assert_not_called()
                m_exo.assert_not_called()

    def test_phase2_multisector_ram_verification(self):
        """Verify Stage E2 multi-sector URL query, RAM streaming, repeat rejection, and Pmax."""
        import io
        import json
        import tempfile
        from unittest.mock import patch
        import astropy.io.fits as fits

        # Step 1: Verify MAST multi-sector CAOM URL discovery filtering and limit
        class FakeProc:
            def __init__(self, rc, out_txt):
                self.returncode = rc
                self.stdout = out_txt
                self.stderr = ""

        mast_json = json.dumps({
            "status": "COMPLETE",
            "data": [
                {"sequence_number": 27, "dataURL": "mast:TESS/product/s27-s_lc.fits"},
                {"sequence_number": 28, "dataURL": "mast:TESS/product/s28-a_fast-lc.fits"},
                {"sequence_number": 28, "dataURL": "mast:TESS/product/s28-s_lc.fits"},
                {"sequence_number": 31, "dataURL": "mast:TESS/product/s31-s_lc.fits"},
                {"sequence_number": 61, "dataURL": "mast:TESS/product/s61-s_lc.fits"},
                {"sequence_number": 95, "dataURL": "mast:TESS/product/s95-s_lc.fits"},
            ]
        })
        with patch.object(data_fetch.subprocess, "run", return_value=FakeProc(0, mast_json)):
            found = data_fetch.fetch_other_tess_sector_urls("TIC_261136679", 27, max_sectors=3)
            got_secs = []
            for item in found:
                got_secs.append(item["sector"])
            self.assertEqual(got_secs, [95, 61, 31])

        with patch.object(data_fetch.subprocess, "run", side_effect=OSError("offline")):
            self.assertEqual(data_fetch.fetch_other_tess_sector_urls(261136679, 27), [])

        # Step 2: Verify direct confirmed_repeat, rejected_non_repeating, and second_dip_Pmax_*
        rng = np.random.RandomState(101)
        t_ext = np.linspace(35.0, 62.0, 900)
        f_rep = 1.0 + rng.normal(0.0, 0.001, len(t_ext))
        ph_rep = np.abs(t_ext - (1.25 + (np.round((t_ext - 1.25) / 3.52) * 3.52)))
        f_rep[ph_rep <= 0.06] -= 0.012
        chk_rep = transit_math.check_periodic_repeat_in_sector(t_ext, f_rep, 3.52, 1.25, 0.12, 0.012)
        self.assertEqual(chk_rep["status"], "repeat_confirmed")
        d_rep, st_rep, n_rep = transit_math.evaluate_multisector_candidate("planet_candidate", [chk_rep])
        self.assertEqual(d_rep, "planet_candidate")
        self.assertEqual(st_rep, "confirmed_repeat")
        self.assertEqual(n_rep, 1)

        f_flat = 1.0 + rng.normal(0.0, 0.001, len(t_ext))
        chk_miss = transit_math.check_periodic_repeat_in_sector(t_ext, f_flat, 3.52, 1.25, 0.12, 0.012)
        self.assertEqual(chk_miss["status"], "non_repeating")
        d_miss, st_miss, n_miss = transit_math.evaluate_multisector_candidate("planet_candidate", [chk_miss])
        self.assertEqual(d_miss, "rejected_non_repeating")
        self.assertEqual(st_miss, "rejected_non_repeating")
        self.assertEqual(n_miss, 1)

        t_mono = np.linspace(2040.0, 2066.0, 900)
        f_mono = 1.0 + rng.normal(0.0, 0.0008, len(t_mono))
        f_mono[np.abs(t_mono - 2058.5) <= 0.09] -= 0.015
        chk_mono = transit_math.check_periodic_repeat_in_sector(t_mono, f_mono, 0.0, 2010.0, 0.18, 0.015)
        self.assertTrue(chk_mono["status"].startswith("second_dip_Pmax_"))
        d_mo, st_mo, n_mo = transit_math.evaluate_multisector_candidate("monotransit_candidate", [chk_mono])
        self.assertEqual(d_mo, "monotransit_candidate")
        self.assertTrue(st_mo.startswith("second_dip_Pmax_"))
        self.assertEqual(n_mo, 1)

        # Step 3: Verify full RAM-streamed FITS evaluation inside evaluate_transit_signal
        def build_ram_fits_bytes(t_arr, f_arr, tic_id_val=556677):
            p_hdr = fits.Header()
            p_hdr["TICID"] = tic_id_val
            p_hdr["SECTOR"] = 109
            p_hdr["RA_OBJ"] = 50.0
            p_hdr["DEC_OBJ"] = -15.0
            p_hdr["TEFF"] = 5600.0
            p_hdr["RADIUS"] = 0.95
            col_t = fits.Column(name="TIME", format="D", array=t_arr)
            col_f = fits.Column(name="PDCSAP_FLUX", format="D", array=f_arr)
            col_e = fits.Column(name="PDCSAP_FLUX_ERR", format="D", array=np.full_like(f_arr, 0.0012))
            col_q = fits.Column(name="QUALITY", format="J", array=np.zeros(len(t_arr), dtype=np.int32))
            hdul = fits.HDUList([
                fits.PrimaryHDU(header=p_hdr),
                fits.BinTableHDU.from_columns([col_t, col_f, col_e, col_q])
            ])
            buf = io.BytesIO()
            hdul.writeto(buf)
            return buf.getvalue()

        t_p, f_p = exo_worker.generate_simulated_star(3.52, 1.25, 0.012, 0.12, 0.0012)
        err_p = np.full_like(f_p, 0.0012, dtype=np.float64)
        meta_p = {"ra": 50.0, "dec": -15.0, "teff": 5600.0, "rstar": 0.95, "sector": 108, "ticid": 556677}
        fits_rep_bytes = build_ram_fits_bytes(t_ext, f_rep)
        fits_flat_bytes = build_ram_fits_bytes(t_ext, f_flat)
        sec_stub = [{"sector": 109, "url": "https://mast.example.test/s109.fits"}]

        with tempfile.TemporaryDirectory() as tmp_d:
            out_paths = exo_worker.build_output_paths(tmp_d)
            with patch.object(data_fetch, "query_simbad_otype", return_value="*"), \
                 patch.object(data_fetch, "query_vsx_type", return_value="none"), \
                 patch.object(data_fetch, "query_exofop_tess", return_value="clear_novel"), \
                 patch.object(data_fetch, "fetch_other_tess_sector_urls", return_value=sec_stub), \
                 patch.object(data_fetch, "fetch_fits_to_ram", side_effect=lambda _: io.BytesIO(fits_rep_bytes)):
                v_rep = exo_worker.evaluate_transit_signal(
                    "TIC_E2_REP", meta_p, t_p, f_p, err_p, out_paths, scan_mode="sector", offline=False
                )
            self.assertEqual(v_rep, "planet_candidate")

            with patch.object(data_fetch, "query_simbad_otype", return_value="*"), \
                 patch.object(data_fetch, "query_vsx_type", return_value="none"), \
                 patch.object(data_fetch, "query_exofop_tess", return_value="clear_novel"), \
                 patch.object(data_fetch, "fetch_other_tess_sector_urls", return_value=sec_stub), \
                 patch.object(data_fetch, "fetch_fits_to_ram", side_effect=lambda _: io.BytesIO(fits_flat_bytes)):
                v_miss = exo_worker.evaluate_transit_signal(
                    "TIC_E2_MISS", meta_p, t_p, f_p, err_p, out_paths, scan_mode="sector", offline=False
                )
            self.assertEqual(v_miss, "rejected_non_repeating")

            rng_q = np.random.RandomState(55)
            f_quiet = 1.0 + rng_q.normal(0.0, 0.001, len(t_p))
            with patch.object(data_fetch, "fetch_other_tess_sector_urls", return_value=sec_stub) as m_sec:
                v_q = exo_worker.evaluate_transit_signal(
                    "TIC_E2_QUIET", meta_p, t_p, f_quiet, err_p, out_paths, scan_mode="sector", offline=False
                )
                self.assertEqual(v_q, "no_transit")
                m_sec.assert_not_called()

    def test_phase3_faint_hlsp_qlp_tglc(self):
        """Verify Stage B faint HLSP manifest slicing, QLP/TGLC FITS parsing, and mode."""
        import http.server
        import io
        import tempfile
        import threading
        import urllib.request
        from unittest.mock import patch
        import astropy.io.fits as fits
        from server import exo_daemon

        # Step 1: Verify QLP and TGLC manifest parsing with quoted URLs and offline fallback
        qlp_sh = (
            "#!/bin/sh\n"
            + "curl -f --create-dirs --output 's0055/hlsp_qlp_tess_ffi_s0055-0000000005114860_tess_v01_llc.fits' "
            + "'https://mast.stsci.edu/api/v0.1/Download/file/?uri=mast:HLSP/qlp/s0055/5114860_llc.fits'\n"
            + "curl -f --create-dirs --output 's0055/hlsp_qlp_tess_ffi_s0055-0000000005114862_tess_v01_llc.fits' "
            + "'https://mast.stsci.edu/api/v0.1/Download/file/?uri=mast:HLSP/qlp/s0055/5114862_llc.fits'\n"
        )
        tglc_sh = (
            "#!/bin/sh\n"
            + "curl -f --create-dirs --output 's0055/hlsp_tglc_tess_ffi_gaiaid-1738568371618586752-s0055-cam1-ccd1_tess_v1_llc.fits' "
            + "'https://archive.stsci.edu/hlsps/tglc/s0055/hlsp_tglc_tess_ffi_gaiaid-1738568371618586752-s0055-cam1-ccd1_tess_v1_llc.fits'\n"
        )

        def fake_slice(url, start_b, end_b):
            if "qlp" in url:
                return qlp_sh
            return tglc_sh

        with patch.object(data_fetch, "_query_hlsp_caom_api", return_value=[]), \
             patch.object(data_fetch, "slice_manifest_range", side_effect=fake_slice):
            items = data_fetch.fetch_faint_hlsp_targets(55, offset=0, count=3, offline=False)
        self.assertEqual(len(items), 3)
        self.assertEqual(items[0]["hlsp_source"], "QLP")
        self.assertEqual(items[0]["tic_id"], "TIC_5114860")
        self.assertEqual(items[1]["hlsp_source"], "TGLC")
        self.assertEqual(items[1]["tic_id"], "GAIA_1738568371618586752")

        off_items = data_fetch.fetch_faint_hlsp_targets(108, offset=0, count=2, offline=True)
        self.assertEqual(len(off_items), 2)
        self.assertEqual(off_items[0]["source"], "offline_fallback")

        # Step 2: Build QLP and error-free TGLC FITS bytes and validate parser
        t_arr, f_arr = exo_worker.generate_simulated_star(3.52, 1.25, 0.012, 0.12, 0.0020)
        err_arr = np.full_like(f_arr, 0.0020, dtype=np.float64)

        hdr_qlp = fits.Header()
        hdr_qlp["TICID"] = 5114860
        hdr_qlp["SECTOR"] = 26
        hdr_qlp["RA_OBJ"] = 269.44
        hdr_qlp["DEC_OBJ"] = 13.54
        hdr_qlp["TEFF"] = 5841.0
        hdr_qlp["RADIUS"] = 1.11
        hdr_qlp["TESSMAG"] = 13.8
        hdr_qlp["ORIGIN"] = "MIT/QLP"
        hdul_qlp = fits.HDUList([
            fits.PrimaryHDU(header=hdr_qlp),
            fits.BinTableHDU.from_columns([
                fits.Column(name="TIME", format="D", array=t_arr),
                fits.Column(name="KSPSAP_FLUX", format="D", array=f_arr),
                fits.Column(name="KSPSAP_FLUX_ERR", format="D", array=err_arr),
                fits.Column(name="QUALITY", format="J", array=np.zeros(len(t_arr), dtype=np.int32))
            ])
        ])
        buf_qlp = io.BytesIO()
        hdul_qlp.writeto(buf_qlp)
        tq, fq, eq, mq = data_fetch.parse_hlsp_lightcurve(buf_qlp.getvalue())
        self.assertEqual(mq["hlsp_source"], "QLP")
        self.assertEqual(mq["ticid"], 5114860)
        self.assertGreater(len(tq), 500)

        hdr_tglc = fits.Header()
        hdr_tglc["TICID"] = "352626643"
        hdr_tglc["SECTOR"] = 55
        hdr_tglc["RA_OBJ"] = 321.83
        hdr_tglc["DEC_OBJ"] = 5.83
        hdr_tglc["TESSMAG"] = 14.59
        hdr_tglc["ORIGIN"] = "UCSB/TGLC"
        hdul_tglc = fits.HDUList([
            fits.PrimaryHDU(header=hdr_tglc),
            fits.BinTableHDU.from_columns([
                fits.Column(name="time", format="D", array=t_arr),
                fits.Column(name="cal_psf_flux", format="D", array=f_arr),
                fits.Column(name="TESS_flags", format="J", array=np.zeros(len(t_arr), dtype=np.int32))
            ])
        ])
        buf_tglc = io.BytesIO()
        hdul_tglc.writeto(buf_tglc)
        tglc_bytes = buf_tglc.getvalue()
        tt, ft, et, mt = data_fetch.parse_hlsp_lightcurve(tglc_bytes)
        self.assertEqual(mt["hlsp_source"], "TGLC")
        self.assertEqual(mt["ticid"], 352626643)
        med_est = float(np.median(et))
        self.assertGreater(med_est, 0.0012)
        self.assertLess(med_est, 0.0032)

        # Step 3: Run worker scan_faint_hlsp_targets cleanly with online TGLC stream mock
        stub_targets = [{
            "tic_id": "GAIA_1738568371618586752",
            "url": "https://archive.stsci.edu/hlsps/tglc/test.fits",
            "sector": 55,
            "hlsp_source": "TGLC",
            "source": "hlsp_manifest"
        }]
        with tempfile.TemporaryDirectory() as tmp_d:
            out_paths = exo_worker.build_output_paths(tmp_d)
            with patch.object(data_fetch, "fetch_faint_hlsp_targets", return_value=stub_targets), \
                 patch.object(data_fetch, "check_nasa_tap_novelty", return_value=True), \
                 patch.object(data_fetch, "fetch_fits_to_ram_with_status", return_value=(io.BytesIO(tglc_bytes), "")), \
                 patch.object(data_fetch, "query_simbad_otype", return_value="*"), \
                 patch.object(data_fetch, "query_vsx_type", return_value="none"), \
                 patch.object(data_fetch, "query_exofop_tess", return_value="clear_novel"), \
                 patch.object(data_fetch, "fetch_other_tess_sector_urls", return_value=[]):
                found_online = exo_worker.scan_faint_hlsp_targets(
                    55, 0, 1, "", False, out_paths
                )
            self.assertEqual(found_online, 1)

            found_offline = exo_worker.scan_faint_hlsp_targets(
                108, 0, 1, "", True, out_paths
            )
            self.assertGreaterEqual(found_offline, 1)

        # Step 4: Verify daemon /api/scan accepts mode=faint cleanly
        with tempfile.TemporaryDirectory() as tmp_d:
            orig_st = exo_daemon.STATE_JSON
            orig_csv = exo_daemon.CANDIDATES_CSV
            orig_ecsv = exo_daemon.ECSV_FILE
            try:
                exo_daemon.STATE_JSON = os.path.join(tmp_d, "state.json")
                exo_daemon.CANDIDATES_CSV = os.path.join(tmp_d, "candidates.csv")
                exo_daemon.ECSV_FILE = os.path.join(tmp_d, "candidates.ecsv")
                httpd = http.server.HTTPServer(("127.0.0.1", 0), exo_daemon.ExoHandler)
                port = httpd.server_address[1]
                th = threading.Thread(target=httpd.serve_forever, daemon=True)
                th.start()
                with patch.object(exo_daemon.subprocess, "Popen") as m_popen:
                    resp = urllib.request.urlopen(
                        "http://127.0.0.1:" + str(port) + "/api/scan?mode=faint&sector=55&targets=2&offline=1"
                    )
                    body = resp.read().decode("utf-8")
                    self.assertIn("mode=faint", body)
                    m_popen.assert_called_once()
                httpd.shutdown()
                httpd.server_close()
            finally:
                exo_daemon.STATE_JSON = orig_st
                exo_daemon.CANDIDATES_CSV = orig_csv
                exo_daemon.ECSV_FILE = orig_ecsv

    def test_phase4_ogle_microlensing_engine(self):
        """Verify Stage E3 OGLE EWS alerts, VBMicrolensing+emcee fits, FFP/wing classes, and mode."""
        import http.server
        import tempfile
        import threading
        import time
        import urllib.request
        from unittest.mock import patch
        import astropy.io.fits as fits
        from xworlds import microlensing_math
        from server import exo_daemon
        from lab.demonstration.simulate import simulate_light_curve

        # Step 1: Verify OGLE EWS HTML alert parsing and HMS/DMS conversion
        class FakeProc:
            def __init__(self, rc, out_txt):
                self.returncode = rc
                self.stdout = out_txt
                self.stderr = ""

        ews_html = (
            "<HTML><BODY><H1>OGLE-IV EWS 2026 SEASON</H1><TABLE>"
            + '<TR class="trow"><TD><TD><A HREF="blg-0001.html" TARGET="event">2026-BLG-0001</A>'
            + "<TD>BLG499.21<TD ALIGN=\"RIGHT\">4189<TD>17:19:55.45<TD>-30:16:43.4"
            + "<TD>2461065.105<TD>2026-01-24.61<TD>42.900<TD>0.182<TD>5.551<TD>1.861<TD>1.000<TD>17.971<TD>17.971</TR>"
            + "</TABLE></BODY></HTML>"
        )
        ews_bytes = ews_html.encode("latin1") + b"<!-- \xf3 -->"
        with patch.object(data_fetch.subprocess, "run", return_value=FakeProc(0, ews_bytes)):
            alerts = data_fetch.fetch_ogle_ews_alerts(count=2)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["event_id"], "OGLE-2026-BLG-0001")
        self.assertAlmostEqual(alerts[0]["ra"], 259.981, places=2)
        self.assertAlmostEqual(alerts[0]["dec"], -30.2787, places=2)
        self.assertAlmostEqual(alerts[0]["tE_guess"], 42.9, places=2)
        self.assertIn("2026/blg-0001/phot.dat", alerts[0]["phot_url"])

        with patch.object(data_fetch.subprocess, "run", side_effect=OSError("offline")):
            self.assertEqual(data_fetch.fetch_ogle_ews_alerts(count=2), [])

        # Step 2: Verify OGLE phot.dat magnitude-to-flux conversion
        phot_lines = []
        for idx_p in range(40):
            h_v = 2461000.0 + float(idx_p)
            m_v = 18.0
            if idx_p == 20:
                m_v = 17.0
            phot_lines.append(str(h_v) + " " + str(m_v) + " 0.020 1.2 120.0")
        h_arr, f_arr, e_arr = data_fetch.parse_ogle_photometry("\n".join(phot_lines))
        self.assertEqual(len(h_arr), 40)
        self.assertAlmostEqual(float(np.max(f_arr)), 2.511886, places=3)
        self.assertGreater(float(np.min(e_arr)), 0.0)

        # Step 3: Verify VBMicrolensing + emcee fit speed and all 4 microlensing classes
        rng = np.random.RandomState(42)
        t_grid = np.linspace(-45.0, 45.0, 600)
        e_grid = np.full_like(t_grid, 0.012, dtype=np.float64)

        # 3a: Normal PSPL
        a_norm = microlensing_math.vb_pspl_magnification(t_grid, 0.0, 0.25, 12.0)
        f_norm = (0.8 * a_norm) + 0.2 + rng.normal(0.0, 0.012, len(t_grid))
        t0_wall = time.time()
        fit_norm = microlensing_math.fit_pspl_emcee(t_grid, f_norm, e_grid, seed=42)
        self.assertLess((time.time() - t0_wall), 15.0)
        cls_norm = microlensing_math.classify_microlensing_event(
            fit_norm["t_sorted"], fit_norm["flux_norm"], fit_norm["err_norm"], fit_norm, fit_norm["pspl_model"]
        )
        self.assertEqual(cls_norm["decision"], "pspl_normal")

        # 3b: Wing Anomaly at |t - t0| = 2.2 * tE (> 1.5 * tE)
        f_wing = (0.8 * a_norm) + 0.2 + (0.45 * np.exp(-0.5 * ((t_grid - 26.0) / 0.5) ** 2)) + rng.normal(0.0, 0.012, len(t_grid))
        fit_wing = microlensing_math.fit_pspl_emcee(t_grid, f_wing, e_grid, t0_init=0.0, u0_init=0.25, tE_init=12.0, seed=42)
        cls_wing = microlensing_math.classify_microlensing_event(
            fit_wing["t_sorted"], fit_wing["flux_norm"], fit_wing["err_norm"], fit_wing, fit_wing["pspl_model"]
        )
        self.assertEqual(cls_wing["decision"], "microlensing_wing_anomaly")
        self.assertTrue(cls_wing["is_wing_anomaly"])

        # 3c: Free-Floating Planet (tE < 3.0 d)
        t_ffp = np.linspace(-25.0, 25.0, 800)
        e_ffp = np.full_like(t_ffp, 0.010, dtype=np.float64)
        a_ffp = microlensing_math.vb_pspl_magnification(t_ffp, 0.0, 0.18, 1.45)
        f_ffp = (0.85 * a_ffp) + 0.15 + rng.normal(0.0, 0.010, len(t_ffp))
        fit_ffp = microlensing_math.fit_pspl_emcee(t_ffp, f_ffp, e_ffp, seed=42)
        cls_ffp = microlensing_math.classify_microlensing_event(
            fit_ffp["t_sorted"], fit_ffp["flux_norm"], fit_ffp["err_norm"], fit_ffp, fit_ffp["pspl_model"]
        )
        self.assertLess(fit_ffp["tE_days"], 3.0)
        self.assertEqual(cls_ffp["decision"], "ffp_candidate")
        self.assertTrue(cls_ffp["is_ffp"])

        # 3d: Binary planetary caustic anomaly (Roman synthetic benchmark)
        rt, rf, re, rq, _ = simulate_light_curve(kind="planet", seed=42, cadence_minutes=30.0)
        ok_r = (rq == 0) & np.isfinite(rt) & np.isfinite(rf)
        fit_rom = microlensing_math.fit_pspl_emcee(rt[ok_r], rf[ok_r], re[ok_r], seed=42)
        cls_rom = microlensing_math.classify_microlensing_event(
            fit_rom["t_sorted"], fit_rom["flux_norm"], fit_rom["err_norm"], fit_rom, fit_rom["pspl_model"]
        )
        self.assertEqual(cls_rom["decision"], "microlensing_anomaly")

        # Step 4: Verify configurable TELESCOP header ("OGLE" vs "ROMAN") and mode dispatch
        with tempfile.TemporaryDirectory() as tmp_d:
            out_paths = exo_worker.build_output_paths(tmp_d)
            ogle_fits = os.path.join(tmp_d, "test_ogle_tel.fits")
            export_tools.save_microlensing_fits_table(
                ogle_fits, t_grid, f_norm, e_grid, fit_norm["pspl_model"], cls_norm["resid_sigma"],
                "OGLE-2026-BLG-0001", telescop="OGLE"
            )
            with fits.open(ogle_fits) as h_og:
                self.assertEqual(h_og[0].header["TELESCOP"], "OGLE")

            live_alerts = [{
                "event_id": "OGLE-2026-BLG-0001",
                "ra": 259.981,
                "dec": -30.2787,
                "t0_guess": 2461000.0,
                "tE_guess": 12.0,
                "u0_guess": 0.25,
                "phot_url": "https://ogle.example.test/phot.dat",
                "alt_phot_url": ""
            }]
            with patch.object(data_fetch, "fetch_ogle_ews_alerts", return_value=live_alerts), \
                 patch.object(data_fetch, "fetch_ogle_photometry", return_value=(t_grid + 2461000.0, f_wing, e_grid)):
                n_live = exo_worker.scan_ogle_microlensing_targets(1, "", False, out_paths)
            self.assertEqual(n_live, 1)
            out_ogle_fits = os.path.join(out_paths["exports_dir"], "hlsp_exo_ogle-2026-blg-0001.fits")
            with fits.open(out_ogle_fits) as h_live:
                self.assertEqual(h_live[0].header["TELESCOP"], "OGLE")
                self.assertEqual(h_live[0].header["HLSPSRC"], "OGLE")
                self.assertEqual(h_live[1].header["HLSPSRC"], "OGLE")
                self.assertEqual(h_live[1].header["DISPOS"], "microlensing_wing_anomaly")

            n_off = exo_worker.scan_ogle_microlensing_targets(1, "", True, out_paths)
            self.assertEqual(n_off, 1)

        with tempfile.TemporaryDirectory() as tmp_d:
            orig_st = exo_daemon.STATE_JSON
            orig_csv = exo_daemon.CANDIDATES_CSV
            orig_ecsv = exo_daemon.ECSV_FILE
            try:
                exo_daemon.STATE_JSON = os.path.join(tmp_d, "state.json")
                exo_daemon.CANDIDATES_CSV = os.path.join(tmp_d, "candidates.csv")
                exo_daemon.ECSV_FILE = os.path.join(tmp_d, "candidates.ecsv")
                httpd = http.server.HTTPServer(("127.0.0.1", 0), exo_daemon.ExoHandler)
                port = httpd.server_address[1]
                th = threading.Thread(target=httpd.serve_forever, daemon=True)
                th.start()
                with patch.object(exo_daemon.subprocess, "Popen") as m_popen:
                    resp = urllib.request.urlopen(
                        "http://127.0.0.1:" + str(port) + "/api/scan?mode=ogle&targets=2&offline=1"
                    )
                    body = resp.read().decode("utf-8")
                    self.assertIn("mode=ogle", body)
                    m_popen.assert_called_once()
                httpd.shutdown()
                httpd.server_close()
            finally:
                exo_daemon.STATE_JSON = orig_st
                exo_daemon.CANDIDATES_CSV = orig_csv
                exo_daemon.ECSV_FILE = orig_ecsv

    def test_phase5_pwa_wrapper(self):
        """Verify Stage F PWA manifest, service worker, icon MIME types, and offline boundary."""
        import http.server
        import json
        import threading
        import urllib.request

        httpd = http.server.HTTPServer(("127.0.0.1", 0), exo_daemon.ExoHandler)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            base = "http://127.0.0.1:" + str(port)
            r_idx = urllib.request.urlopen(base + "/")
            self.assertEqual(r_idx.status, 200)
            idx_html = r_idx.read().decode("utf-8")
            self.assertIn('<link rel="manifest" href="/manifest.json">', idx_html)
            self.assertIn('serviceWorker.register("/sw.js")', idx_html)
            self.assertIn('<meta name="viewport" content="width=device-width, initial-scale=1.0">', idx_html)

            r_man = urllib.request.urlopen(base + "/manifest.json")
            self.assertEqual(r_man.status, 200)
            self.assertIn("application/manifest+json", r_man.headers.get("Content-Type", ""))
            man_data = json.loads(r_man.read().decode("utf-8"))
            self.assertEqual(man_data.get("display"), "standalone")
            self.assertEqual(man_data.get("orientation"), "portrait")
            self.assertEqual(man_data.get("start_url"), "/")
            self.assertEqual(man_data["icons"][0]["src"], "/icon.svg")

            r_sw = urllib.request.urlopen(base + "/sw.js")
            self.assertEqual(r_sw.status, 200)
            self.assertIn("application/javascript", r_sw.headers.get("Content-Type", ""))
            sw_txt = r_sw.read().decode("utf-8")
            self.assertIn('startsWith("/api/")', sw_txt)

            r_ico = urllib.request.urlopen(base + "/icon.svg")
            self.assertEqual(r_ico.status, 200)
            self.assertIn("image/svg+xml", r_ico.headers.get("Content-Type", ""))
            self.assertIn("<svg", r_ico.read().decode("utf-8"))
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_phase7_targeted_fixes_and_exports(self):
        """Verify slug formatting, no fake live fallbacks, Sector 55 HLSP redirect, peak sigma, and UI."""
        import json
        import tempfile
        from unittest.mock import patch
        from xworlds import microlensing_math

        # Step 1: Verify timestamp slug parses explicit state.json last_scan IST string
        with tempfile.TemporaryDirectory() as tmp_d:
            st_p = os.path.join(tmp_d, "state.json")
            with open(st_p, "w", encoding="utf-8") as fs:
                json.dump({"last_scan": "2026-11-26T15:58:36+05:30"}, fs)
            orig_st = exo_daemon.STATE_JSON
            exo_daemon.STATE_JSON = st_p
            try:
                self.assertEqual(exo_daemon.build_run_timestamp_slug(), "20261126_155836_IST")
            finally:
                exo_daemon.STATE_JSON = orig_st

        # Step 2: Verify UI removes static download filenames, adds Download Log, and locks user mode
        with open(config.INDEX_HTML, "r", encoding="utf-8") as fh:
            ui_src = fh.read()
        self.assertNotIn('download="exoplanet_results.zip"', ui_src)
        self.assertIn('href="/api/export_log">Download Log</a>', ui_src)
        self.assertIn("userChangedMode", ui_src)

        # Step 3: Verify full-curve max_sigma beats negative wing excursion (-17.8 vs +194.2)
        t_ms = np.linspace(-30.0, 30.0, 300)
        e_ms = np.full_like(t_ms, 0.01, dtype=np.float64)
        mod_ms = np.ones_like(t_ms, dtype=np.float64)
        f_ms = np.ones_like(t_ms, dtype=np.float64)
        # Longer negative wing run of 8 points at -17.8 sigma
        f_ms[40:48] = 1.0 - (17.8 * 0.01)
        # Sharper positive caustic spike of 4 points at +194.2 sigma
        f_ms[150:154] = 1.0 + (194.2 * 0.01)
        cls_res = microlensing_math.classify_microlensing_event(
            t_ms, f_ms, e_ms, {"t0_days": 0.0, "tE_days": 10.0, "max_mag": 2.94, "delta_chi2_vs_flat": 5000.0}, mod_ms
        )
        self.assertAlmostEqual(cls_res["max_sigma"], 194.2, places=1)

        # Step 4: Verify live offline=False never fakes TIC_5114860/352626643 and logs HTTP 404 errors
        with tempfile.TemporaryDirectory() as tmp_d:
            out_paths = exo_worker.build_output_paths(tmp_d)
            with patch.object(data_fetch, "fetch_faint_hlsp_targets", return_value=[]):
                n_zero = exo_worker.scan_faint_hlsp_targets(108, 0, 5, "", False, out_paths)
            self.assertEqual(n_zero, 0)
            self.assertFalse(os.path.exists(out_paths["candidates_csv"]))

            dead_item = [{
                "tic_id": "TIC_999999000",
                "url": "https://mast.example.test/missing_404.fits",
                "sector": 108,
                "hlsp_source": "QLP",
                "source": "hlsp_manifest"
            }]
            with patch.object(data_fetch, "fetch_faint_hlsp_targets", return_value=dead_item), \
                 patch.object(data_fetch, "check_nasa_tap_novelty", return_value=True), \
                 patch.object(data_fetch, "fetch_fits_to_ram_with_status", return_value=(None, "HTTP 404")):
                n_dead = exo_worker.scan_faint_hlsp_targets(108, 0, 1, "", False, out_paths)
            self.assertEqual(n_dead, 0)
            with open(out_paths["log_file"], "r", encoding="utf-8") as fl:
                log_txt = fl.read()
            self.assertIn("HTTP 404", log_txt)
            self.assertIn("https://mast.example.test/missing_404.fits", log_txt)

            # Verify Sector 108 empty auto-falls back to live Sector 55 HLSP query
            s55_item = [{
                "tic_id": "TIC_5114860",
                "url": "https://mast.example.test/s0055_real.fits",
                "sector": 55,
                "hlsp_source": "QLP",
                "source": "hlsp_manifest"
            }]

            def fake_hlsp_sec(sec_num, off_num, cnt_num):
                if int(sec_num) == 108:
                    return []
                return list(s55_item)

            with patch.object(data_fetch, "_query_hlsp_sector_urls", side_effect=fake_hlsp_sec):
                got_108 = data_fetch.fetch_faint_hlsp_targets(108, 0, 3, offline=False)
            self.assertEqual(len(got_108), 1)
            self.assertEqual(got_108[0]["sector"], 55)
            self.assertEqual(got_108[0]["fallback_from_sector"], 108)

            # Step 5: Verify Sector 108 blind CAOM fallback never returns fake items when offline=False
            with patch.object(data_fetch, "slice_manifest_range", return_value=""), \
                 patch.object(data_fetch.subprocess, "run", side_effect=OSError("net down")):
                self.assertEqual(data_fetch.fetch_sector_manifest_urls(108, 0, 3, offline=False), [])

            # Step 6: Verify live OGLE unreachable never creates synthetic fallback, while offline creates 1 benchmark
            with tempfile.TemporaryDirectory() as tmp_ogle:
                out_og = exo_worker.build_output_paths(tmp_ogle)
                with patch.object(data_fetch, "fetch_ogle_ews_alerts", return_value=[]):
                    n_live = exo_worker.scan_ogle_microlensing_targets(15, "", False, out_og)
                self.assertEqual(n_live, 0)
                self.assertEqual(export_tools.count_unique_candidates(out_og["candidates_csv"]), 0)

                with patch.object(data_fetch, "fetch_ogle_ews_alerts", return_value=[]):
                    n_fb = exo_worker.scan_ogle_microlensing_targets(15, "", True, out_og)
                self.assertEqual(n_fb, 1)
                recs_fb = export_tools.count_unique_candidates(out_og["candidates_csv"])
                self.assertEqual(recs_fb, 1)

    def test_static_style_and_stdlib_isolation(self):
        """Verify strict coding rules, stdlib daemon isolation, and doc blocks."""
        import ast
        import tokenize

        stdlib_mods = {
            "os", "sys", "json", "time", "signal", "secrets", "io",
            "zipfile", "csv", "base64", "html", "shutil", "datetime",
            "subprocess", "http", "urllib", "concurrent", "threading", "xworlds"
        }
        catalog_stdlib_mods = {"json", "os", "re", "subprocess", "time", "datetime"}
        core_files = [
            os.path.join(BASE_DIR, "xworlds", "config.py"),
            os.path.join(BASE_DIR, "xworlds", "catalog_index.py"),
            os.path.join(BASE_DIR, "xworlds", "transit_math.py"),
            os.path.join(BASE_DIR, "xworlds", "microlensing_math.py"),
            os.path.join(BASE_DIR, "xworlds", "data_fetch.py"),
            os.path.join(BASE_DIR, "xworlds", "export_tools.py"),
            os.path.join(BASE_DIR, "xworlds", "plotting.py"),
            os.path.join(BASE_DIR, "xworlds", "vetting.py"),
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
            elif os.path.basename(fpath) == "catalog_index.py":
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            mod_root = alias.name.split(".")[0]
                            self.assertIn(mod_root, catalog_stdlib_mods)
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        mod_root = node.module.split(".")[0]
                        self.assertIn(mod_root, catalog_stdlib_mods)

    def test_auto_doh_fallback_on_rc6_and_cache(self):
        """Verify rc=6 triggers DoH fallback, caches _ACTIVE_DOH_URL, and logs once."""
        import tempfile
        from unittest.mock import patch

        class FakeProc:
            def __init__(self, rc, out_txt):
                self.returncode = rc
                self.stdout = out_txt
                self.stderr = ""

        orig_active = getattr(data_fetch, "_ACTIVE_DOH_URL", "")
        orig_log_path = getattr(data_fetch, "_TELEMETRY_LOG_PATH", "")
        recorded_cmds = []

        def fake_run(cmd, **kwargs):
            recorded_cmds.append(list(cmd))
            if "--doh-url" in cmd:
                doh_idx = cmd.index("--doh-url")
                doh_val = cmd[doh_idx + 1]
                if doh_val == "https://8.8.8.8/dns-query":
                    if len(recorded_cmds) <= 3:
                        return FakeProc(0, "ok-8888")
                    return FakeProc(7, "")
                if doh_val == "https://1.1.1.1/dns-query":
                    return FakeProc(0, "ok-1111")
                return FakeProc(6, "")
            return FakeProc(6, "")

        with tempfile.TemporaryDirectory() as tmp_d:
            tmp_log = os.path.join(tmp_d, "pipeline.log")
            try:
                data_fetch._ACTIVE_DOH_URL = ""
                data_fetch.set_telemetry_log_path(tmp_log)
                with patch.object(data_fetch.subprocess, "run", side_effect=fake_run):
                    proc1 = data_fetch.run_curl_with_dns_fallback(
                        ["curl", "-s", "-L", "https://ogle.astrouw.edu.pl/ogle4/ews/ews.html"],
                        12
                    )
                    self.assertEqual(proc1.returncode, 0)
                    self.assertEqual(len(recorded_cmds), 2)
                    self.assertNotIn("--doh-url", recorded_cmds[0])
                    self.assertIn("--doh-url", recorded_cmds[1])
                    self.assertIn("https://8.8.8.8/dns-query", recorded_cmds[1])
                    self.assertEqual(data_fetch._ACTIVE_DOH_URL, "https://8.8.8.8/dns-query")

                    proc2 = data_fetch.run_curl_with_dns_fallback(
                        ["curl", "-s", "-L", "https://archive.stsci.edu/manifest.sh"],
                        20
                    )
                    self.assertEqual(proc2.returncode, 0)
                    self.assertEqual(len(recorded_cmds), 3)
                    self.assertIn("--doh-url", recorded_cmds[2])
                    self.assertIn("https://8.8.8.8/dns-query", recorded_cmds[2])

                    # Simulate Google IPv4 DoH unreachable (rc=7) and failover to Cloudflare IPv4 DoH
                    proc3 = data_fetch.run_curl_with_dns_fallback(
                        ["curl", "-s", "-L", "https://mast.stsci.edu/api/v0/invoke"],
                        12
                    )
                    self.assertEqual(proc3.returncode, 0)
                    self.assertEqual(
                        data_fetch._ACTIVE_DOH_URL,
                        "https://1.1.1.1/dns-query"
                    )

                with open(tmp_log, "r", encoding="utf-8") as fl:
                    log_txt = fl.read()
                self.assertEqual(log_txt.count("Network DNS switched to:"), 2)
                self.assertIn("https://8.8.8.8/dns-query", log_txt)
                self.assertIn("https://1.1.1.1/dns-query", log_txt)
            finally:
                data_fetch._ACTIVE_DOH_URL = orig_active
                data_fetch.set_telemetry_log_path(orig_log_path)

    def test_auto_doh_single_call_on_rc0(self):
        """Verify rc=0 executes exactly 1 curl call without DoH fallback."""
        import tempfile
        from unittest.mock import patch

        class FakeProc:
            def __init__(self, rc, out_txt):
                self.returncode = rc
                self.stdout = out_txt
                self.stderr = ""

        orig_active = getattr(data_fetch, "_ACTIVE_DOH_URL", "")
        orig_log_path = getattr(data_fetch, "_TELEMETRY_LOG_PATH", "")
        recorded_cmds = []

        def fake_run(cmd, **kwargs):
            recorded_cmds.append(list(cmd))
            return FakeProc(0, "ok-system")

        with tempfile.TemporaryDirectory() as tmp_d:
            tmp_log = os.path.join(tmp_d, "pipeline.log")
            try:
                data_fetch._ACTIVE_DOH_URL = ""
                data_fetch.set_telemetry_log_path(tmp_log)
                with patch.object(data_fetch.subprocess, "run", side_effect=fake_run):
                    proc = data_fetch.run_curl_with_dns_fallback(
                        ["curl", "-s", "-L", "https://simbad.cds.unistra.fr/simbad/sim-tap/sync"],
                        10
                    )
                    self.assertEqual(proc.returncode, 0)
                    self.assertEqual(len(recorded_cmds), 1)
                    self.assertNotIn("--doh-url", recorded_cmds[0])
                    self.assertEqual(data_fetch._ACTIVE_DOH_URL, "")
                self.assertFalse(os.path.exists(tmp_log))
            finally:
                data_fetch._ACTIVE_DOH_URL = orig_active
                data_fetch.set_telemetry_log_path(orig_log_path)

    def test_catalog_index_parsers_cache_and_fallback(self):
        """Verify live HTML parsers, newest-first ordering, cache TTL, and offline fallback."""
        import json
        import tempfile
        from unittest.mock import patch
        from xworlds import catalog_index

        # Step 1: Parse mocked SPOC HTML including Sector 108, 109, and comet sector 1751
        spoc_html = (
            '<a href="https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_107_lc.sh">S107</a>\n'
            + '<a href="https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_108_lc.sh">S108</a>\n'
            + '<a href="https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_109_lc.sh">S109</a>\n'
            + '<a href="https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_1751_lc.sh">Comet</a>\n'
        )
        spoc_opts = catalog_index.parse_spoc_sectors_from_html(spoc_html)
        self.assertEqual(len(spoc_opts), 3)
        self.assertEqual(spoc_opts[0]["sector"], 109)
        self.assertEqual(
            spoc_opts[0]["url"],
            "https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_109_lc.sh"
        )
        self.assertEqual(spoc_opts[1]["sector"], 108)

        # Step 2: Parse mocked QLP, TGLC, and OGLE HTML (2026 + 2027)
        qlp_html = (
            '<td>Sector 104: <a href="https://archive.stsci.edu/hlsps/qlp/download_scripts/hlsp_qlp_tess_ffi_s0104_tess_v01_llc-fits.sh">LC</a></td>\n'
            + '<td>Sector 105: <a href="https://archive.stsci.edu/hlsps/qlp/download_scripts/hlsp_qlp_tess_ffi_s0105_tess_v01_llc.sh">LC</a></td>\n'
            + '<a href="https://archive.stsci.edu/hlsps/qlp/download_scripts/hlsp_qlp_tess_ffi_s0001_tess_v01_llc-txt.sh">TXT</a>\n'
        )
        qlp_opts = catalog_index.parse_qlp_sectors_from_html(qlp_html)
        self.assertEqual(len(qlp_opts), 2)
        self.assertEqual(qlp_opts[0]["sector"], 105)
        self.assertEqual(qlp_opts[0]["source"], "QLP")
        self.assertIn("s0105_tess_v01_llc.sh", qlp_opts[0]["url"])

        qlp_caom_opts = catalog_index.parse_qlp_sectors_from_html("<p>Sector 106</p>\n")
        self.assertEqual(len(qlp_caom_opts), 1)
        self.assertEqual(qlp_caom_opts[0]["url"], "mast_caom://HLSP/QLP/106")

        tglc_html = (
            '<td><a href="https://archive.stsci.edu/hlsps/tglc/download_scripts/hlsp_tglc_tess_ffi_s0055_tess_v1_llc.sh">S55</a></td>\n'
            + '<td><a href="https://archive.stsci.edu/hlsps/tglc/download_scripts/hlsp_tglc_tess_ffi_s0056_tess_v1_llc.sh">S56</a></td>\n'
            + '<p>Sector 10</p>\n'
        )
        tglc_opts = catalog_index.parse_tglc_sectors_from_html(tglc_html)
        self.assertEqual(tglc_opts[0]["sector"], 56)
        self.assertEqual(tglc_opts[-1]["url"], "mast_caom://HLSP/TGLC/10")

        ogle_html_2027 = (
            "<HTML><BODY><H1>OGLE-IV EARLY WARNING SYSTEM - 2027 SEASON</H1>"
            + '<a href="/ogle2/ews/2000/ews.html">2000</a>'
            + '<a href="/ogle4/ews/2026/ews.html">2026</a>'
            + '<a href="/ogle4/ews/2025/ews.html">2025</a>'
            + "</BODY></HTML>"
        )
        ogle_opts = catalog_index.parse_ogle_seasons_from_html(ogle_html_2027)
        self.assertEqual(ogle_opts[0]["sector"], 2027)
        self.assertEqual(ogle_opts[0]["url"], "https://ogle.astrouw.edu.pl/ogle4/ews/ews.html")
        self.assertIn("2027 Live", ogle_opts[0]["label"])
        self.assertEqual(ogle_opts[1]["sector"], 2026)
        self.assertEqual(ogle_opts[1]["url"], "https://ogle.astrouw.edu.pl/ogle4/ews/2026/ews.html")
        self.assertEqual(len(ogle_opts), 3)

        # Step 3: Verify cache TTL, force_refresh, and offline fallback preservation
        def fake_fetch_live(url, timeout_sec=12):
            if "bulk_downloads" in url:
                return spoc_html
            if "/hlsp/qlp" in url:
                return qlp_html
            if "/hlsp/tglc" in url:
                return tglc_html
            if "ogle" in url:
                return ogle_html_2027
            return ""

        with tempfile.TemporaryDirectory() as tmp_d:
            cache_file = os.path.join(tmp_d, "catalog_index.json")
            with patch.object(catalog_index, "fetch_text_with_doh", side_effect=fake_fetch_live) as m_live:
                res1 = catalog_index.discover_live_catalog_options(cache_file, force_refresh=False, ttl_hours=6)
                self.assertEqual(res1["sync_status"], "live")
                self.assertEqual(res1["sector"][0]["sector"], 109)
                self.assertEqual(res1["faint"][0]["sector"], 105)
                self.assertEqual(res1["ogle"][0]["sector"], 2027)
                self.assertEqual(res1["sibling"][0]["sector"], 0)
                self.assertIn("exofop", res1["sibling"][0]["url"])
                self.assertEqual(res1["microlensing"][0]["url"], "local://MulensModel/VBBL_Roman")
                self.assertEqual(m_live.call_count, 4)

                # Within TTL: must return cached result without network fetch
                res_cached = catalog_index.discover_live_catalog_options(cache_file, force_refresh=False, ttl_hours=6)
                self.assertEqual(res_cached["sector"][0]["sector"], 109)
                self.assertEqual(m_live.call_count, 4)

            # Force refresh when offline preserves prior valid cached entries without wiping
            with patch.object(catalog_index, "fetch_text_with_doh", return_value=""):
                res_fb = catalog_index.discover_live_catalog_options(cache_file, force_refresh=True, ttl_hours=6)
                self.assertEqual(res_fb["sync_status"], "cached_fallback")
                self.assertEqual(res_fb["sector"][0]["sector"], 109)
                self.assertEqual(res_fb["ogle"][0]["sector"], 2027)

            # Fresh seed fallback when no cache exists and network is offline
            seed_cache = os.path.join(tmp_d, "seed_catalog.json")
            with patch.object(catalog_index, "fetch_text_with_doh", return_value=""):
                res_seed = catalog_index.discover_live_catalog_options(seed_cache, force_refresh=False, ttl_hours=6)
                self.assertEqual(res_seed["sync_status"], "cached_fallback")
                self.assertEqual(res_seed["sector"][0]["sector"], 108)
                self.assertEqual(res_seed["faint"][0]["sector"], 104)
                self.assertEqual(res_seed["ogle"][0]["sector"], 2026)

    def test_daemon_catalog_options_and_scan_validation(self):
        """Verify /api/catalog_options, /api/status, POST /api/scan validation, and UI tags."""
        import http.server
        import json
        import tempfile
        import threading
        import urllib.error
        import urllib.request
        from unittest.mock import patch
        from xworlds import catalog_index

        with tempfile.TemporaryDirectory() as tmp_d:
            orig_cache = exo_daemon.CATALOG_CACHE_FILE
            orig_state = exo_daemon.STATE_JSON
            orig_csv = exo_daemon.CANDIDATES_CSV
            orig_ecsv = exo_daemon.ECSV_FILE
            cache_file = os.path.join(tmp_d, "catalog_index.json")

            try:
                exo_daemon.CATALOG_CACHE_FILE = cache_file
                exo_daemon.STATE_JSON = os.path.join(tmp_d, "state.json")
                exo_daemon.CANDIDATES_CSV = os.path.join(tmp_d, "candidates.csv")
                exo_daemon.ECSV_FILE = os.path.join(tmp_d, "candidates.ecsv")

                with patch.object(catalog_index, "fetch_text_with_doh", return_value=""):
                    catalog_index.discover_live_catalog_options(cache_file, force_refresh=True, ttl_hours=6)

                httpd = http.server.HTTPServer(("127.0.0.1", 0), exo_daemon.ExoHandler)
                port = httpd.server_address[1]
                th = threading.Thread(target=httpd.serve_forever, daemon=True)
                th.start()
                base = "http://127.0.0.1:" + str(port)

                try:
                    # 1. GET /api/catalog_options returns HTTP 200 with all 5 modes
                    r_cat = urllib.request.urlopen(base + "/api/catalog_options", timeout=5)
                    self.assertEqual(r_cat.status, 200)
                    cat_obj = json.loads(r_cat.read().decode("utf-8"))
                    for mode_key in ("sector", "faint", "sibling", "ogle", "microlensing"):
                        self.assertIn(mode_key, cat_obj)
                        self.assertGreater(len(cat_obj[mode_key]), 0)
                        self.assertIn("url", cat_obj[mode_key][0])

                    # 2. GET /api/status returns valid JSON state
                    r_st = urllib.request.urlopen(base + "/api/status", timeout=5)
                    self.assertEqual(r_st.status, 200)
                    st_obj = json.loads(r_st.read().decode("utf-8"))
                    self.assertIn("status", st_obj)

                    # 3. POST /api/scan rejects unreleased sector 999 with HTTP 400
                    bad_req = urllib.request.Request(
                        base + "/api/scan",
                        data=json.dumps({"mode": "sector", "sector": 999, "targets": 2, "offline": False}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST"
                    )
                    with self.assertRaises(urllib.error.HTTPError) as ctx_err:
                        urllib.request.urlopen(bad_req, timeout=5)
                    self.assertEqual(ctx_err.exception.code, 400)
                    err_body = ctx_err.exception.read().decode("utf-8")
                    self.assertIn("999", err_body)

                    # 4. POST /api/scan accepts valid sector 108 with attached dataset_url and forwards --dataset-url
                    good_payload = {
                        "mode": "sector",
                        "sector": 108,
                        "dataset_url": cat_obj["sector"][0]["url"],
                        "dataset_source": "SPOC",
                        "dataset_label": cat_obj["sector"][0]["label"],
                        "offset": 0,
                        "targets": 2,
                        "offline": False
                    }
                    good_req = urllib.request.Request(
                        base + "/api/scan",
                        data=json.dumps(good_payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST"
                    )
                    with patch.object(exo_daemon.subprocess, "Popen") as m_popen:
                        r_ok = urllib.request.urlopen(good_req, timeout=5)
                        self.assertEqual(r_ok.status, 200)
                        m_popen.assert_called_once()
                        launched_cmd = m_popen.call_args[0][0]
                        self.assertIn("--dataset-url", launched_cmd)
                        self.assertIn(cat_obj["sector"][0]["url"], launched_cmd)
                finally:
                    httpd.shutdown()
                    httpd.server_close()
            finally:
                exo_daemon.CATALOG_CACHE_FILE = orig_cache
                exo_daemon.STATE_JSON = orig_state
                exo_daemon.CANDIDATES_CSV = orig_csv
                exo_daemon.ECSV_FILE = orig_ecsv

        # 5. Verify UI contains dynamic datasetSelect, Sync Releases, and Attached Source URL box
        with open(config.INDEX_HTML, "r", encoding="utf-8") as fh:
            ui_html = fh.read()
        self.assertIn('id="datasetSelect"', ui_html)
        self.assertIn('id="attached-url"', ui_html)
        self.assertIn("syncReleases()", ui_html)
        self.assertIn("/api/catalog_options?refresh=1", ui_html)
        self.assertIn("/api/status", ui_html)
        self.assertNotIn('id="scan-sector"', ui_html)

    def test_toi_cache_read_write_and_error_logging(self):
        """Verify 20-TOI cache read, 24h TTL expiry, atomic write, and curl exit logging."""
        import tempfile
        import time
        from unittest.mock import patch

        class FakeProc:
            def __init__(self, rc, out_txt, err_txt=""):
                self.returncode = rc
                self.stdout = out_txt
                self.stderr = err_txt

        header = (
            "TIC ID,TOI,TFOPWG Disposition,RA,Dec,"
            "Epoch (BJD),Period (days),Duration (hours),Depth (ppm),"
            "Stellar Eff Temp (K),Stellar Radius (R_Sun)"
        )
        csv_lines = [header]
        for idx in range(25):
            tid_num = 100001 + idx
            toi_num = str(500 + idx) + ".01"
            csv_lines.append(
                f"{tid_num},{toi_num},PC,12:26:17.8,-54:49:50.96,"
                f"2459000.5,4.25,2.4,1500,5600,0.95"
            )
        csv_payload = "\n".join(csv_lines) + "\n"

        orig_cache = getattr(data_fetch, "TOI_CACHE_FILE", "")
        orig_log = getattr(data_fetch, "_TELEMETRY_LOG_PATH", "")

        with tempfile.TemporaryDirectory() as tmp_d:
            cache_p = os.path.join(tmp_d, "toi_cache.csv")
            log_p = os.path.join(tmp_d, "pipeline.log")
            try:
                data_fetch.TOI_CACHE_FILE = cache_p
                data_fetch.set_telemetry_log_path(log_p)

                # Step 1: Fresh cache reads 20 TOIs in < 1s without network calls
                with open(cache_p, "w", encoding="utf-8") as fc:
                    fc.write(csv_payload)

                with patch.object(
                    data_fetch,
                    "run_curl_with_dns_fallback",
                    side_effect=AssertionError("Must not fetch live when cache is fresh")
                ):
                    t0 = time.time()
                    cached_list = data_fetch.fetch_toi_target_catalog(limit=20, offline=False)
                    dt_cache = time.time() - t0
                    self.assertLess(dt_cache, 1.0)
                    self.assertEqual(len(cached_list), 20)
                    self.assertEqual(cached_list[0]["tic_id"], "TIC_100001")
                    self.assertGreater(cached_list[0]["ra"], 180.0)
                    self.assertLess(cached_list[0]["dec"], -50.0)

                    ds_list = data_fetch.fetch_toi_targets_for_dataset(
                        limit=20,
                        sector=0,
                        dataset_url=data_fetch.EXOFOP_TOI_CSV_URL,
                        offline=False
                    )
                    self.assertEqual(len(ds_list), 20)

                with open(log_p, "r", encoding="utf-8") as fl:
                    log_txt = fl.read()
                self.assertIn("TOI catalog loaded: 20 targets (source=cache)", log_txt)

                # Step 2: Cache miss downloads live TOI CSV with 15s timeout and writes cache atomically
                os.unlink(cache_p)
                with patch.object(
                    data_fetch,
                    "run_curl_with_dns_fallback",
                    return_value=FakeProc(0, csv_payload.encode("utf-8"), b"HTTP/2 200\r\n")
                ) as m_curl:
                    live_list = data_fetch.fetch_toi_target_catalog(limit=20, offline=False)
                self.assertEqual(len(live_list), 20)
                self.assertTrue(os.path.exists(cache_p))
                self.assertEqual(m_curl.call_count, 1)
                self.assertEqual(m_curl.call_args[0][1], 15)
                with open(log_p, "r", encoding="utf-8") as fl:
                    log_txt2 = fl.read()
                self.assertIn("TOI catalog loaded: 20 targets (source=live)", log_txt2)

                # Step 3: Expired cache (>24h, >=20 rows) + failed live curl logs rc=28 and loads cache
                old_ts = time.time() - (25 * 3600)
                os.utime(cache_p, (old_ts, old_ts))
                with patch.object(
                    data_fetch,
                    "run_curl_with_dns_fallback",
                    return_value=FakeProc(28, b"", b"curl: (28) Operation timed out")
                ):
                    fb_list = data_fetch.fetch_toi_target_catalog(limit=20, offline=False)
                self.assertEqual(len(fb_list), 20)
                with open(log_p, "r", encoding="utf-8") as fl:
                    log_txt3 = fl.read()
                self.assertIn("28", log_txt3)
                self.assertIn("TOI catalog loaded from local cache", log_txt3)

                # Missing cache + failed live curl while offline=False stops cleanly without 3-TIC fallback
                os.unlink(cache_p)
                with patch.object(
                    data_fetch,
                    "run_curl_with_dns_fallback",
                    return_value=FakeProc(28, b"", b"curl: (28) Operation timed out")
                ):
                    empty_live = data_fetch.fetch_toi_target_catalog(limit=20, offline=False)
                self.assertEqual(empty_live, [])
                with open(log_p, "r", encoding="utf-8") as fl_emp:
                    self.assertIn("Error: Live TOI catalogs unreachable; scan stopped without fallback.", fl_emp.read())
            finally:
                if orig_cache:
                    data_fetch.TOI_CACHE_FILE = orig_cache
                data_fetch.set_telemetry_log_path(orig_log)

    def test_mast_toi_lookup_doh_and_failure_logging(self):
        """Verify MAST TOI FITS lookup uses DoH fallback and logs exact curl/HTTP failures."""
        import json
        import tempfile
        from unittest.mock import patch

        class FakeProc:
            def __init__(self, rc, out_txt, err_txt=""):
                self.returncode = rc
                self.stdout = out_txt
                self.stderr = err_txt

        orig_active = getattr(data_fetch, "_ACTIVE_DOH_URL", "")
        orig_log = getattr(data_fetch, "_TELEMETRY_LOG_PATH", "")

        caom_ok = json.dumps({
            "status": "COMPLETE",
            "data": [
                {"sequence_number": 37, "dataRights": "PUBLIC", "dataURL": "mast:TESS/product/s37-a_fast-lc.fits"},
                {"sequence_number": 37, "dataRights": "EXCLUSIVE_ACCESS", "dataURL": "mast:TESS/product/s37-priv-s_lc.fits"},
                {"sequence_number": 39, "dataRights": "PUBLIC", "dataURL": "mast:TESS/product/s39-dvt.fits"},
                {"sequence_number": 10, "dataRights": "PUBLIC", "dataURL": "mast:TESS/product/s10-s_lc.fits"},
                {"sequence_number": 37, "dataRights": "PUBLIC", "dataURL": "mast:TESS/product/s37-s_lc.fits"},
            ]
        }).encode("utf-8")

        def fake_doh_run(cmd, **kwargs):
            if "--doh-url" in cmd:
                return FakeProc(0, caom_ok, b"HTTP/2 200\r\n")
            return FakeProc(6, b"", b"Could not resolve host")

        with tempfile.TemporaryDirectory() as tmp_d:
            log_p = os.path.join(tmp_d, "pipeline.log")
            try:
                data_fetch._ACTIVE_DOH_URL = ""
                data_fetch.set_telemetry_log_path(log_p)

                # Step 1: Verify DoH fallback resolves public _lc.fits and prefers requested sector
                with patch.object(data_fetch.subprocess, "run", side_effect=fake_doh_run):
                    fits_url = data_fetch.resolve_tic_fits_url("TIC_260647166", preferred_sector=37)
                self.assertIn("s37-s_lc.fits", fits_url)
                self.assertNotIn("fast-lc.fits", fits_url)
                self.assertEqual(data_fetch._ACTIVE_DOH_URL, "https://8.8.8.8/dns-query")

                # Step 2: Verify exact curl exit code and HTTP status logged on failure
                data_fetch._ACTIVE_DOH_URL = ""
                with patch.object(
                    data_fetch.subprocess,
                    "run",
                    return_value=FakeProc(28, b"", b"curl: (28) timeout")
                ):
                    fail_url = data_fetch.resolve_tic_fits_url("TIC_260647166", preferred_sector=108)
                self.assertEqual(fail_url, "")

                with patch.object(
                    data_fetch.subprocess,
                    "run",
                    return_value=FakeProc(0, b"", b"HTTP/2 503\r\n")
                ):
                    fail_503 = data_fetch.resolve_tic_fits_url("TIC_307210830", preferred_sector=108)
                self.assertEqual(fail_503, "")

                with open(log_p, "r", encoding="utf-8") as fl:
                    log_txt = fl.read()
                self.assertIn("MAST lookup failed for TIC_260647166 (rc=28, http=0)", log_txt)
                self.assertIn("MAST lookup failed for TIC_307210830 (rc=0, http=503)", log_txt)
                self.assertNotIn("No public TESS FITS URL", log_txt)

                # Step 3: Verify scan_toi_siblings does not emit "No public TESS FITS URL"
                out_paths = exo_worker.build_output_paths(tmp_d)
                toi_stub = [{
                    "tic_id": "TIC_260647166",
                    "tid": 260647166,
                    "toi": "1233.01",
                    "period": 14.17,
                    "epoch": 1574.27,
                    "duration": 0.145,
                    "depth": 0.0012,
                    "ra": 186.57,
                    "dec": -51.36,
                    "source": "exofop_csv"
                }]
                with patch.object(data_fetch, "fetch_toi_targets_for_dataset", return_value=toi_stub), \
                     patch.object(data_fetch.subprocess, "run", return_value=FakeProc(28, b"", b"")):
                    n_found = exo_worker.scan_toi_siblings(1, "", False, out_paths)
                self.assertEqual(n_found, 0)
                with open(out_paths["log_file"], "r", encoding="utf-8") as flw:
                    w_log = flw.read()
                self.assertIn("MAST lookup failed for TIC_260647166 (rc=28, http=0)", w_log)
                self.assertNotIn("No public TESS FITS URL", w_log)
            finally:
                data_fetch._ACTIVE_DOH_URL = orig_active
                data_fetch.set_telemetry_log_path(orig_log)

    def test_daemon_scan_blocks_overlapping_scan_409_and_ui_button(self):
        """Verify POST /api/scan returns HTTP 409 when worker is alive and UI disables scan button."""
        import http.server
        import json
        import tempfile
        import threading
        import urllib.error
        import urllib.request
        from unittest.mock import patch
        from xworlds import catalog_index

        with tempfile.TemporaryDirectory() as tmp_d:
            orig_cache = exo_daemon.CATALOG_CACHE_FILE
            orig_state = exo_daemon.STATE_JSON
            orig_csv = exo_daemon.CANDIDATES_CSV
            orig_ecsv = exo_daemon.ECSV_FILE
            cache_file = os.path.join(tmp_d, "catalog_index.json")
            state_file = os.path.join(tmp_d, "state.json")

            try:
                exo_daemon.CATALOG_CACHE_FILE = cache_file
                exo_daemon.STATE_JSON = state_file
                exo_daemon.CANDIDATES_CSV = os.path.join(tmp_d, "candidates.csv")
                exo_daemon.ECSV_FILE = os.path.join(tmp_d, "candidates.ecsv")

                with patch.object(catalog_index, "fetch_text_with_doh", return_value=""):
                    catalog_index.discover_live_catalog_options(cache_file, force_refresh=True, ttl_hours=6)

                # Step 1: Running state with live PID must trigger HTTP 409
                with open(state_file, "w", encoding="utf-8") as fs:
                    json.dump({"status": "running", "pid": os.getpid(), "mode": "sibling"}, fs)

                httpd = http.server.HTTPServer(("127.0.0.1", 0), exo_daemon.ExoHandler)
                port = httpd.server_address[1]
                th = threading.Thread(target=httpd.serve_forever, daemon=True)
                th.start()
                base = "http://127.0.0.1:" + str(port)

                try:
                    req_conflict = urllib.request.Request(
                        base + "/api/scan",
                        data=json.dumps({"mode": "sibling", "targets": 5, "offline": True}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST"
                    )
                    with patch.object(exo_daemon.subprocess, "Popen") as m_popen:
                        with self.assertRaises(urllib.error.HTTPError) as ctx_409:
                            urllib.request.urlopen(req_conflict, timeout=5)
                        self.assertEqual(ctx_409.exception.code, 409)
                        err_json = json.loads(ctx_409.exception.read().decode("utf-8"))
                        self.assertEqual(
                            err_json.get("error"),
                            "A discovery scan is already running. Wait for it to finish or click Stop Scan."
                        )
                        m_popen.assert_not_called()

                    # Step 2: Stale dead PID must NOT block new scan
                    with open(state_file, "w", encoding="utf-8") as fs:
                        json.dump({"status": "running", "pid": 99999999, "mode": "sibling"}, fs)
                    req_ok = urllib.request.Request(
                        base + "/api/scan",
                        data=json.dumps({"mode": "sibling", "targets": 5, "offline": True}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST"
                    )
                    with patch.object(exo_daemon.subprocess, "Popen") as m_popen_ok:
                        r_ok = urllib.request.urlopen(req_ok, timeout=5)
                        self.assertEqual(r_ok.status, 200)
                        m_popen_ok.assert_called_once()
                finally:
                    httpd.shutdown()
                    httpd.server_close()
            finally:
                exo_daemon.CATALOG_CACHE_FILE = orig_cache
                exo_daemon.STATE_JSON = orig_state
                exo_daemon.CANDIDATES_CSV = orig_csv
                exo_daemon.ECSV_FILE = orig_ecsv

        with open(config.INDEX_HTML, "r", encoding="utf-8") as fh:
            ui_html = fh.read()
        self.assertIn('id="run-scan-btn"', ui_html)
        self.assertIn("runBtn.disabled = true", ui_html)
        self.assertIn("runBtn.disabled = false", ui_html)

    def test_clear_log_endpoint_and_ui_button(self):
        """Verify POST /api/clear-log truncates telemetry log without deleting science files."""
        import http.server
        import json
        import tempfile
        import threading
        import urllib.request

        with tempfile.TemporaryDirectory() as tmp_d:
            orig_log = exo_daemon.LOG_FILE
            orig_worker_log = getattr(exo_daemon, "WORKER_TELEMETRY_LOG", "")
            orig_csv = exo_daemon.CANDIDATES_CSV
            orig_ecsv = exo_daemon.ECSV_FILE
            orig_exports = config.EXPORTS_DIR

            exp_dir = os.path.join(tmp_d, "exports")
            os.makedirs(exp_dir, exist_ok=True)
            log_p = os.path.join(tmp_d, "pipeline.log")
            w_log_p = os.path.join(tmp_d, "worker_telemetry.log")
            csv_p = os.path.join(tmp_d, "candidates.csv")
            ecsv_p = os.path.join(tmp_d, "candidates_scientific.ecsv")
            png_p = os.path.join(exp_dir, "keep_me.png")
            fits_p = os.path.join(exp_dir, "keep_me.fits")

            with open(log_p, "w", encoding="utf-8") as fl:
                fl.write("old line 1\nold line 2\n")
            with open(w_log_p, "w", encoding="utf-8") as fwl:
                fwl.write("old telemetry 1\nold telemetry 2\n")
            with open(csv_p, "w", encoding="utf-8") as fc:
                fc.write("target,decision\nTIC_KEEP,planet_candidate\n")
            with open(ecsv_p, "w", encoding="utf-8") as fe:
                fe.write("# %ECSV 1.0\n")
            with open(png_p, "wb") as fp:
                fp.write(b"PNG")
            with open(fits_p, "wb") as ff:
                ff.write(b"SIMPLE")

            try:
                exo_daemon.LOG_FILE = log_p
                exo_daemon.WORKER_TELEMETRY_LOG = w_log_p
                exo_daemon.CANDIDATES_CSV = csv_p
                exo_daemon.ECSV_FILE = ecsv_p
                config.EXPORTS_DIR = exp_dir

                httpd = http.server.HTTPServer(("127.0.0.1", 0), exo_daemon.ExoHandler)
                port = httpd.server_address[1]
                th = threading.Thread(target=httpd.serve_forever, daemon=True)
                th.start()
                base = "http://127.0.0.1:" + str(port)
                try:
                    req = urllib.request.Request(base + "/api/clear-log", data=b"", method="POST")
                    resp = urllib.request.urlopen(req, timeout=5)
                    self.assertEqual(resp.status, 200)
                    res_obj = json.loads(resp.read().decode("utf-8"))
                    self.assertIn("Telemetry log cleared by user.", res_obj.get("message", ""))

                    with open(w_log_p, "r", encoding="utf-8") as fwl:
                        lines_w = fwl.read().splitlines()
                    self.assertEqual(len(lines_w), 1)
                    self.assertTrue(lines_w[0].endswith("IST] Telemetry log cleared by user."))

                    with open(log_p, "r", encoding="utf-8") as fl:
                        lines_p = fl.read().splitlines()
                    self.assertEqual(len(lines_p), 1)
                    self.assertTrue(lines_p[0].endswith("IST] Telemetry log cleared by user."))

                    # Science outputs must remain intact
                    self.assertTrue(os.path.exists(csv_p))
                    self.assertTrue(os.path.exists(ecsv_p))
                    self.assertTrue(os.path.exists(png_p))
                    self.assertTrue(os.path.exists(fits_p))
                finally:
                    httpd.shutdown()
                    httpd.server_close()
            finally:
                exo_daemon.LOG_FILE = orig_log
                if orig_worker_log:
                    exo_daemon.WORKER_TELEMETRY_LOG = orig_worker_log
                exo_daemon.CANDIDATES_CSV = orig_csv
                exo_daemon.ECSV_FILE = orig_ecsv
                config.EXPORTS_DIR = orig_exports

        with open(config.INDEX_HTML, "r", encoding="utf-8") as fh:
            ui_html = fh.read()
        self.assertIn("/api/clear-log", ui_html)
        self.assertIn("Clear Log", ui_html)

    def test_candidate_bucket_classification_and_report_tabs(self):
        """Verify positive/unsure/known/negative bucket classification and filter tabs."""
        import tempfile

        cases = [
            ({"target": "TIC_LIVE_P", "decision": "planet_candidate", "simbad_type": "*", "vsx_type": "none", "exofop_status": "clear_novel"}, "positive"),
            ({"target": "TIC_MONO_P", "decision": "monotransit_candidate", "simbad_type": "none", "vsx_type": "none", "exofop_status": "clear_novel"}, "positive"),
            ({"target": "ROMAN_SIM_001", "decision": "microlensing_anomaly", "simbad_type": "skipped", "vsx_type": "skipped", "exofop_status": "skipped"}, "positive"),
            ({"target": "OGLE-2026-BLG-0002", "decision": "microlensing_wing_anomaly", "simbad_type": "skipped", "vsx_type": "skipped", "exofop_status": "skipped"}, "positive"),
            ({"target": "OGLE-FFP-1", "decision": "microlensing_ffp_candidate", "simbad_type": "skipped", "vsx_type": "skipped", "exofop_status": "skipped"}, "positive"),
            ({"target": "TIC_UNSURE_1", "decision": "unsure", "simbad_type": "skipped", "vsx_type": "skipped", "exofop_status": "skipped"}, "unsure"),
            ({"target": "TIC_MARG_1", "decision": "marginal_candidate", "simbad_type": "skipped", "vsx_type": "skipped", "exofop_status": "skipped"}, "unsure"),
            ({"target": "TIC_768070", "decision": "rejected_non_repeating", "simbad_type": "catalog_offline", "vsx_type": "catalog_offline", "exofop_status": "clear_novel"}, "negative"),
            ({"target": "TIC_6253850", "decision": "rejected_variable", "sde": "9.32", "oe_ratio": "0.754", "r_comp_rjup": "1.146", "simbad_type": "skipped", "vsx_type": "skipped", "exofop_status": "skipped"}, "negative"),
            ({"target": "OGLE-2026-BLG-0020", "decision": "pspl_normal", "sde": "7.67", "simbad_type": "skipped", "vsx_type": "skipped", "exofop_status": "skipped"}, "negative"),
            ({"target": "TIC_KNOWN_TOI", "decision": "rejected_alias", "simbad_type": "*", "vsx_type": "none", "exofop_status": "known_toi"}, "known"),
            ({"target": "TIC_KNOWN_EP", "decision": "planet_candidate", "simbad_type": "*", "vsx_type": "EP (Known Exoplanet)", "exofop_status": "clear_novel"}, "known"),
            ({"target": "TIC_KNOWN_EB", "decision": "rejected_known_binary", "simbad_type": "EB*", "vsx_type": "none", "exofop_status": "skipped"}, "known"),
            ({"target": "TIC_NEG_1", "decision": "no_transit", "simbad_type": "skipped", "vsx_type": "skipped", "exofop_status": "skipped"}, "negative"),
            ({"target": "TIC_NEG_EB", "decision": "rejected_eclipsing_binary", "simbad_type": "skipped", "vsx_type": "skipped", "exofop_status": "skipped"}, "negative"),
            ({"target": "OGLE-2026-BLG-0001", "decision": "pspl_normal", "sde": "4.28", "simbad_type": "skipped", "vsx_type": "skipped", "exofop_status": "skipped"}, "negative"),
        ]
        for rec, expected_bucket in cases:
            self.assertEqual(export_tools.classify_candidate_bucket(rec), expected_bucket, rec["target"])

        with tempfile.TemporaryDirectory() as tmp_d:
            csv_p = os.path.join(tmp_d, "candidates.csv")
            log_p = os.path.join(tmp_d, "pipeline.log")
            with open(log_p, "w", encoding="utf-8") as fl:
                fl.write("[12:00:00 IST] Test log\n")
            export_tools.save_candidates_csv_row(
                csv_p, "ROMAN_SIM_001", 268.9, -28.1, 0.0, 12.0, 6.3, 1.1, 194.9,
                "microlensing_anomaly", "none.png", "none.fits", scan_mode="microlensing",
                simbad_type="skipped", vsx_type="skipped", exofop_status="skipped"
            )
            export_tools.save_candidates_csv_row(
                csv_p, "TIC_MARG_1", 282.9, -53.0, 4184.6, 6.5, 0.007, 0.25, 7.1,
                "marginal_candidate", "none.png", "none.fits", oe_ratio=0.754, rstar_rsun=1.401,
                r_comp_rjup=1.146, scan_mode="faint",
                simbad_type="skipped", vsx_type="skipped", exofop_status="skipped"
            )
            export_tools.save_candidates_csv_row(
                csv_p, "TIC_KNOWN_TOI", 120.0, -45.0, 1.0, 3.5, 0.01, 0.1, 11.0,
                "rejected_alias", "none.png", "none.fits", scan_mode="sector",
                simbad_type="*", vsx_type="none", exofop_status="known_toi"
            )
            export_tools.save_candidates_csv_row(
                csv_p, "TIC_6253850", 120.0, -45.0, 1.0, 3.5, 0.005, 0.1, 9.32,
                "rejected_variable", "none.png", "none.fits", oe_ratio=0.754, rstar_rsun=1.4,
                r_comp_rjup=1.146, scan_mode="faint",
                simbad_type="skipped", vsx_type="skipped", exofop_status="skipped"
            )
            orig_csv = exo_daemon.CANDIDATES_CSV
            orig_log = exo_daemon.LOG_FILE
            try:
                exo_daemon.CANDIDATES_CSV = csv_p
                exo_daemon.LOG_FILE = log_p
                report_html = exo_daemon.build_offline_report_html(relative_paths=False).decode("utf-8")
                self.assertNotIn("fetch(", report_html)
                self.assertIn("All (4)", report_html)
                self.assertIn("Positives (1)", report_html)
                self.assertIn("Unsure (1)", report_html)
                self.assertIn("Known (1)", report_html)
                self.assertIn("Negatives (1)", report_html)
                self.assertIn("Benchmark", report_html)
                self.assertIn("data-bucket='positive'", report_html)
                self.assertIn("data-bucket='unsure'", report_html)
                self.assertIn("data-bucket='known'", report_html)
                self.assertIn("data-bucket='negative'", report_html)
            finally:
                exo_daemon.CANDIDATES_CSV = orig_csv
                exo_daemon.LOG_FILE = orig_log

        with open(config.INDEX_HTML, "r", encoding="utf-8") as fh:
            ui_html = fh.read()
        for tab_lbl in ("Positives", "Unsure", "Known", "Negatives", "Benchmark"):
            self.assertIn(tab_lbl, ui_html)

    def test_catalog_tap_simbad_get_nasa_doh_and_vizier_timeout(self):
        """Verify SIMBAD GET+160-char 404 log, NASA Archive DoH query, and 20s VizieR timeout."""
        import json
        import tempfile
        from unittest.mock import patch

        class FakeProc:
            def __init__(self, rc, out_txt, err_txt=""):
                self.returncode = rc
                self.stdout = out_txt
                self.stderr = err_txt

        orig_active = getattr(data_fetch, "_ACTIVE_DOH_URL", "")
        orig_log = getattr(data_fetch, "_TELEMETRY_LOG_PATH", "")

        with tempfile.TemporaryDirectory() as tmp_d:
            log_p = os.path.join(tmp_d, "pipeline.log")
            try:
                data_fetch._ACTIVE_DOH_URL = ""
                data_fetch.set_telemetry_log_path(log_p)

                # 1. SIMBAD uses HTTP GET with lang=adql and logs first 160 chars on HTTP 404
                body_404 = "<!doctype html><title>Page unavailable - CDS</title>" + ("X" * 220)
                seen_simbad_cmds = []

                def fake_simbad_run(cmd, **kwargs):
                    seen_simbad_cmds.append(list(cmd))
                    url_arg = cmd[-1]
                    if "simbad.cds.unistra.fr" in url_arg:
                        return FakeProc(0, body_404, "HTTP/1.1 404 Not Found\r\n")
                    ok_json = json.dumps({"metadata": [{"name": "main_id"}, {"name": "otype"}], "data": [["V* Test", "EB*"]]})
                    return FakeProc(0, ok_json, "HTTP/1.1 200 OK\r\n")

                with patch.object(data_fetch.subprocess, "run", side_effect=fake_simbad_run):
                    otype = data_fetch.query_simbad_otype(120.0, -45.0)
                self.assertEqual(otype, "EB*")
                self.assertIn("lang=adql", seen_simbad_cmds[0][-1])
                self.assertIn("request=doQuery", seen_simbad_cmds[0][-1])
                self.assertNotIn("-X", seen_simbad_cmds[0])

                with open(log_p, "r", encoding="utf-8") as fl:
                    log_txt = fl.read()
                self.assertIn("http=404", log_txt)
                self.assertIn("Page unavailable - CDS", log_txt)
                self.assertNotIn("X" * 165, log_txt)

                # 2. NASA Exoplanet Archive TAP routes via run_curl_with_dns_fallback (DoH on rc=6)
                seen_nasa_cmds = []

                def fake_nasa_run(cmd, **kwargs):
                    seen_nasa_cmds.append(list(cmd))
                    if "--doh-url" in cmd:
                        return FakeProc(0, "pl_name\n\"TOI-1233 b\"\n", "HTTP/2 200\r\n")
                    return FakeProc(6, "", "Could not resolve host")

                data_fetch._ACTIVE_DOH_URL = ""
                with patch.object(data_fetch.subprocess, "run", side_effect=fake_nasa_run):
                    tab = data_fetch.query_exoplanet_archive("ps", "pl_name", "tic_id = 'TIC 260647166'")
                self.assertIsNotNone(tab)
                self.assertEqual(len(tab), 1)
                self.assertFalse(data_fetch.check_nasa_tap_novelty("TIC_260647166"))

                # 3. VizieR TAP uses 20s timeout
                seen_vsx_cmds = []

                def fake_vsx_run(cmd, **kwargs):
                    seen_vsx_cmds.append(list(cmd))
                    return FakeProc(0, json.dumps({"metadata": [{"name": "Type"}], "data": []}), "HTTP/1.1 200\r\n")

                with patch.object(data_fetch.subprocess, "run", side_effect=fake_vsx_run):
                    data_fetch.query_vsx_type(120.0, -45.0)
                self.assertIn("20", seen_vsx_cmds[0])
            finally:
                data_fetch._ACTIVE_DOH_URL = orig_active
                data_fetch.set_telemetry_log_path(orig_log)

    def test_vetting_centroid_before_stage_d_edge_trim_rstar_and_sharpness(self):
        """Verify centroid gate blocks Stage D, 0.25d edge trim, rstar<=0 sanitization, and sharpness."""
        import tempfile
        from unittest.mock import patch
        from astropy.table import Table

        # 1. Centroid-shift > 5 sigma (even small px shift) skips Stage D/E1/E2 for periodic & mono
        rng = np.random.RandomState(23)
        t, f = exo_worker.generate_simulated_star(3.52, 1.25, 0.012, 0.12, 0.0012)
        err = np.full_like(f, 0.0012, dtype=np.float64)
        shifted_tr = (t - 1.25) + (0.5 * 3.52)
        phase_tr = np.mod(shifted_tr, 3.52) - (0.5 * 3.52)
        in_tr = (np.abs(phase_tr) <= 0.06)

        c1 = 100.0 + rng.normal(0.0, 0.002, len(t))
        c2 = 200.0 + rng.normal(0.0, 0.002, len(t))
        # Small pixel shift (0.03 px < 0.05 px) yet huge >10 sigma offset like TIC_768070
        c1[in_tr] += 0.03

        with tempfile.TemporaryDirectory() as tmp_d:
            out_paths = exo_worker.build_output_paths(tmp_d)
            meta_neg_r = {
                "ra": 74.76,
                "dec": -28.89,
                "teff": 5800.0,
                "rstar": -1.0,
                "sector": 108,
                "ticid": 768070,
                "mom_centr1": c1,
                "mom_centr2": c2
            }
            with patch.object(data_fetch, "query_simbad_otype", side_effect=AssertionError("Stage D must skip")) as m_sim, \
                 patch.object(data_fetch, "query_vsx_type", side_effect=AssertionError("Stage D must skip")) as m_vsx, \
                 patch.object(data_fetch, "query_exofop_tess", side_effect=AssertionError("Stage E1 must skip")) as m_exo, \
                 patch.object(data_fetch, "fetch_other_tess_sector_urls", side_effect=AssertionError("Stage E2 must skip")) as m_sec:
                verdict = exo_worker.evaluate_transit_signal(
                    "TIC_768070", meta_neg_r, t, f, err, out_paths, scan_mode="sector", offline=False
                )
            self.assertEqual(verdict, "rejected_background_eb")
            m_sim.assert_not_called()
            m_vsx.assert_not_called()
            m_exo.assert_not_called()
            m_sec.assert_not_called()

            # 2. Negative rstar_rsun (-1.0) must sanitize to 0.0 in CSV and ECSV
            tab = Table.read(out_paths["candidates_ecsv"], format="ascii.ecsv")
            self.assertEqual(float(tab["rstar_rsun"][0]), 0.0)

        # 3. 0.25d edge trim removes spacecraft gap edges from each orbit segment
        t_seg1 = np.linspace(4180.0, 4185.0, 300)
        t_seg2 = np.linspace(4186.0, 4192.0, 300)
        t_gap = np.concatenate([t_seg1, t_seg2])
        f_gap = np.ones_like(t_gap)
        e_gap = np.full_like(t_gap, 0.001)
        tc_gap, _, _ = transit_math.clean_tess_outliers_and_gaps(t_gap, f_gap, e_gap)
        self.assertGreaterEqual(float(tc_gap[0]), 4180.25)
        self.assertLessEqual(float(tc_gap[-1]), 4191.75)
        left_seg = tc_gap[tc_gap < 4185.5]
        right_seg = tc_gap[tc_gap > 4185.5]
        self.assertLessEqual(float(left_seg[-1]), 4184.75)
        self.assertGreaterEqual(float(right_seg[0]), 4186.25)

        # 4. Clean flat-bottom transit with box_sharpness in 1.26-1.34 and raw_var <= 1.5 is NOT rejected_variable
        t_syn = np.linspace(0.0, 27.0, 3888)
        f_syn = np.ones_like(t_syn)
        p_syn = 4.0
        t0_syn = 1.5
        dur_syn = 0.16
        ph_syn = np.abs(t_syn - (t0_syn + (np.round((t_syn - t0_syn) / p_syn) * p_syn)))
        f_syn[ph_syn <= (dur_syn * 0.20)] = 0.985
        f_syn[(ph_syn > (dur_syn * 0.20)) & (ph_syn <= (dur_syn * 0.50))] = 0.990
        rng_syn = np.random.RandomState(99)
        f_syn = f_syn + rng_syn.normal(0.0, 0.0012, len(t_syn))
        # Modest baseline ripple keeping raw_var <= 1.5 while testing sharpness calibration
        f_syn = f_syn + (0.0012 * np.sin((2.0 * np.pi * t_syn) / 2.5))
        sharp_syn, _ = transit_math.calc_box_sharpness(t_syn, f_syn, p_syn, t0_syn, dur_syn)
        self.assertGreaterEqual(sharp_syn, 1.2)
        with tempfile.TemporaryDirectory() as tmp_d2:
            out_p2 = exo_worker.build_output_paths(tmp_d2)
            meta_syn = {"ra": 10.0, "dec": 20.0, "teff": 5500.0, "rstar": -1.0, "sector": 108, "ticid": 888999}
            v_syn = exo_worker.evaluate_transit_signal(
                "TIC_SHARP_SYN", meta_syn, t_syn, f_syn, np.full_like(t_syn, 0.0012),
                out_p2, scan_mode="sector", offline=True
            )
            self.assertNotEqual(v_syn, "rejected_variable")
            self.assertEqual(v_syn, "planet_candidate")

    def test_sync_catalog_new_sector_resets_and_unchanged_keeps_offset(self):
        """Verify POST /api/sync-catalog resets next_offset on new SPOC/QLP sectors and preserves unchanged offsets."""
        import http.server
        import json
        import tempfile
        import threading
        import urllib.request
        from unittest.mock import patch
        from xworlds import catalog_index

        def make_spoc_html(max_sec):
            links = []
            for s in range(106, max_sec + 1):
                links.append('<a href="tesscurl_sector_' + str(s) + '_lc.sh">S' + str(s) + '</a>')
            return "<html><body>" + "\n".join(links) + "</body></html>"

        def make_qlp_html(max_sec):
            links = []
            for s in range(102, max_sec + 1):
                s4 = str(s).zfill(4)
                links.append('<a href="hlsp_qlp_tess_ffi_s' + s4 + '_tess_v01_llc-fits.sh">Q' + str(s) + '</a>')
            return "<html><body>" + "\n".join(links) + "</body></html>"

        def make_tglc_html():
            return '<html><body><a href="hlsp_tglc_tess_ffi_s0055_tess_v1_llc.sh">T55</a></body></html>'

        def make_ogle_html(max_ev=5):
            rows = []
            for idx in range(1, max_ev + 1):
                n4 = str(idx).zfill(4)
                rows.append(
                    '<TR><TD><A HREF="blg-' + n4 + '.html">2026-BLG-' + n4 + '</A>'
                    + '<TD>17:50:00<TD>-29:00:00<TD>2461000.0<TD>2026-03-01<TD>12.0<TD>0.2<TD>3.0</TR>'
                )
            return "<HTML><BODY><H1>OGLE-IV EWS 2026 SEASON</H1><TABLE>" + "".join(rows) + "</TABLE></BODY></HTML>"

        toi_csv = (
            "TIC ID,TOI,TFOPWG Disposition,RA,Dec,Epoch (BJD),Period (days),Duration (hours),Depth (ppm),Stellar Eff Temp (K),Stellar Radius (R_Sun)\n"
            "100001,501.01,PC,120.0,-45.0,2459000.5,4.2,2.4,1200,5600,1.0\n"
            "100002,502.01,PC,121.0,-44.0,2459001.5,5.2,2.8,1400,5700,1.1\n"
        )

        with tempfile.TemporaryDirectory() as tmp_d:
            orig_cache = exo_daemon.CATALOG_CACHE_FILE
            orig_state = exo_daemon.STATE_JSON
            orig_csv = exo_daemon.CANDIDATES_CSV
            orig_ecsv = exo_daemon.ECSV_FILE
            orig_prog = getattr(exo_daemon, "SCAN_PROGRESS_JSON", "")
            orig_toi = getattr(exo_daemon, "TOI_CACHE_CSV", "")

            cache_p = os.path.join(tmp_d, "catalog_index.json")
            state_p = os.path.join(tmp_d, "state.json")
            prog_p = os.path.join(tmp_d, "scan_progress.json")
            toi_p = os.path.join(tmp_d, "toi_cache.csv")

            try:
                exo_daemon.CATALOG_CACHE_FILE = cache_p
                exo_daemon.STATE_JSON = state_p
                exo_daemon.CANDIDATES_CSV = os.path.join(tmp_d, "candidates.csv")
                exo_daemon.ECSV_FILE = os.path.join(tmp_d, "candidates_scientific.ecsv")
                exo_daemon.SCAN_PROGRESS_JSON = prog_p
                exo_daemon.TOI_CACHE_CSV = toi_p

                phase = {"spoc_max": 108, "qlp_max": 104}

                def fake_fetch(url, timeout_sec=12):
                    if "bulk_downloads" in url:
                        return make_spoc_html(phase["spoc_max"])
                    if "/hlsp/qlp" in url:
                        return make_qlp_html(phase["qlp_max"])
                    if "/hlsp/tglc" in url:
                        return make_tglc_html()
                    if "ogle" in url:
                        return make_ogle_html(5)
                    if "download_toi.php" in url:
                        return toi_csv
                    return ""

                httpd = http.server.HTTPServer(("127.0.0.1", 0), exo_daemon.ExoHandler)
                port = httpd.server_address[1]
                th = threading.Thread(target=httpd.serve_forever, daemon=True)
                th.start()
                base = "http://127.0.0.1:" + str(port)

                try:
                    with patch.object(catalog_index, "fetch_text_with_doh", side_effect=fake_fetch):
                        # Initial baseline sync (SPOC 108, QLP 104)
                        req1 = urllib.request.Request(base + "/api/sync-catalog", data=b"", method="POST")
                        res1 = json.loads(urllib.request.urlopen(req1, timeout=5).read().decode("utf-8"))
                        self.assertIn("scan_progress", res1)
                        self.assertIn("new_releases_summary", res1)
                        self.assertEqual(res1["sector"][0]["sector"], 108)

                        # Simulate user scanning offset 0->20 on SPOC 108 and 0->15 on QLP 104
                        catalog_index.update_scan_progress_record(
                            "sector", "spoc_108", "reverse", 0, 20, latest_release_id=108, total_count=5000, progress_path=prog_p
                        )
                        catalog_index.update_scan_progress_record(
                            "faint", "qlp_104", "reverse", 0, 15, latest_release_id=104, total_count=4000, progress_path=prog_p
                        )

                        # Second sync with unchanged sectors must preserve next_offset=20 and 15
                        req2 = urllib.request.Request(base + "/api/sync-catalog", data=b"", method="POST")
                        res2 = json.loads(urllib.request.urlopen(req2, timeout=5).read().decode("utf-8"))
                        self.assertEqual(res2["scan_progress"]["sector|spoc_108|reverse"]["next_offset"], 20)
                        self.assertEqual(res2["scan_progress"]["faint|qlp_104|reverse"]["next_offset"], 15)
                        self.assertFalse(res2["new_releases_summary"]["modes"]["sector"]["changed"])
                        self.assertFalse(res2["new_releases_summary"]["modes"]["faint"]["changed"])

                        # Third sync with SPOC 109 & QLP 105 resets newest sector defaults to next_offset=0
                        phase["spoc_max"] = 109
                        phase["qlp_max"] = 105
                        req3 = urllib.request.Request(base + "/api/sync-catalog", data=b"", method="POST")
                        res3 = json.loads(urllib.request.urlopen(req3, timeout=5).read().decode("utf-8"))
                        self.assertEqual(res3["sector"][0]["sector"], 109)
                        self.assertEqual(res3["default_datasets"]["sector"], "spoc_109")
                        self.assertEqual(res3["default_datasets"]["faint"], "qlp_105")
                        self.assertEqual(res3["scan_progress"]["sector|spoc_109|reverse"]["next_offset"], 0)
                        self.assertEqual(res3["scan_progress"]["faint|qlp_105|reverse"]["next_offset"], 0)
                        self.assertTrue(res3["new_releases_summary"]["modes"]["sector"]["changed"])
                        self.assertTrue(res3["new_releases_summary"]["modes"]["faint"]["changed"])

                        # GET /api/catalog also includes scan_progress and new_releases_summary
                        res_cat = json.loads(urllib.request.urlopen(base + "/api/catalog", timeout=5).read().decode("utf-8"))
                        self.assertIn("scan_progress", res_cat)
                        self.assertIn("new_releases_summary", res_cat)
                        self.assertEqual(res_cat["scan_progress"]["sector|spoc_109|reverse"]["next_offset"], 0)
                finally:
                    httpd.shutdown()
                    httpd.server_close()
            finally:
                exo_daemon.CATALOG_CACHE_FILE = orig_cache
                exo_daemon.STATE_JSON = orig_state
                exo_daemon.CANDIDATES_CSV = orig_csv
                exo_daemon.ECSV_FILE = orig_ecsv
                if orig_prog:
                    exo_daemon.SCAN_PROGRESS_JSON = orig_prog
                if orig_toi:
                    exo_daemon.TOI_CACHE_CSV = orig_toi

    def test_sync_catalog_ogle_and_toi_new_alerts_reset_reverse_offset(self):
        """Verify new OGLE alerts and TOIs reset reverse next_offset to 0 and report delta > 0."""
        import http.server
        import json
        import tempfile
        import threading
        import urllib.request
        from unittest.mock import patch
        from xworlds import catalog_index

        def make_toi_csv(max_idx):
            lines = [
                "TIC ID,TOI,TFOPWG Disposition,RA,Dec,Epoch (BJD),Period (days),Duration (hours),Depth (ppm),Stellar Eff Temp (K),Stellar Radius (R_Sun)"
            ]
            for i in range(1, max_idx + 1):
                lines.append(
                    str(200000 + i) + "," + str(500 + i) + ".01,PC,120.0,-45.0,2459000.5,4.2,2.4,1200,5600,1.0"
                )
            return "\n".join(lines) + "\n"

        def make_ogle_html(max_ev):
            rows = []
            for idx in range(1, max_ev + 1):
                n4 = str(idx).zfill(4)
                rows.append(
                    '<TR><TD><A HREF="blg-' + n4 + '.html">2026-BLG-' + n4 + '</A>'
                    + '<TD>17:50:00<TD>-29:00:00<TD>2461000.0<TD>2026-03-01<TD>12.0<TD>0.2<TD>3.0</TR>'
                )
            return "<HTML><BODY><H1>OGLE-IV EWS 2026 SEASON</H1><TABLE>" + "".join(rows) + "</TABLE></BODY></HTML>"

        with tempfile.TemporaryDirectory() as tmp_d:
            orig_cache = exo_daemon.CATALOG_CACHE_FILE
            orig_state = exo_daemon.STATE_JSON
            orig_prog = getattr(exo_daemon, "SCAN_PROGRESS_JSON", "")
            orig_toi = getattr(exo_daemon, "TOI_CACHE_CSV", "")

            cache_p = os.path.join(tmp_d, "catalog_index.json")
            state_p = os.path.join(tmp_d, "state.json")
            prog_p = os.path.join(tmp_d, "scan_progress.json")
            toi_p = os.path.join(tmp_d, "toi_cache.csv")

            try:
                exo_daemon.CATALOG_CACHE_FILE = cache_p
                exo_daemon.STATE_JSON = state_p
                exo_daemon.SCAN_PROGRESS_JSON = prog_p
                exo_daemon.TOI_CACHE_CSV = toi_p

                state = {"toi_n": 10, "ogle_n": 10}

                def fake_fetch(url, timeout_sec=12):
                    if "bulk_downloads" in url:
                        return '<a href="tesscurl_sector_108_lc.sh">S108</a>'
                    if "/hlsp/qlp" in url:
                        return '<a href="hlsp_qlp_tess_ffi_s0104_tess_v01_llc-fits.sh">Q104</a>'
                    if "/hlsp/tglc" in url:
                        return '<a href="hlsp_tglc_tess_ffi_s0055_tess_v1_llc.sh">T55</a>'
                    if "ogle" in url:
                        return make_ogle_html(state["ogle_n"])
                    if "download_toi.php" in url:
                        return make_toi_csv(state["toi_n"])
                    return ""

                httpd = http.server.HTTPServer(("127.0.0.1", 0), exo_daemon.ExoHandler)
                port = httpd.server_address[1]
                th = threading.Thread(target=httpd.serve_forever, daemon=True)
                th.start()
                base = "http://127.0.0.1:" + str(port)

                try:
                    with patch.object(catalog_index, "fetch_text_with_doh", side_effect=fake_fetch):
                        # Sync 1: Establish 10 TOIs and 10 OGLE alerts
                        req1 = urllib.request.Request(base + "/api/sync-catalog", data=b"", method="POST")
                        urllib.request.urlopen(req1, timeout=5).read()

                        # Simulate progress at non-zero reverse and forward offsets
                        catalog_index.update_scan_progress_record(
                            "sibling", "exofop_all_tois", "reverse", 0, 25,
                            latest_release_id="510.01", total_count=10, progress_path=prog_p
                        )
                        catalog_index.update_scan_progress_record(
                            "sibling", "exofop_all_tois", "forward", 0, 30,
                            latest_release_id="510.01", total_count=10, progress_path=prog_p
                        )
                        catalog_index.update_scan_progress_record(
                            "ogle", "ogle_live_2026", "reverse", 0, 14,
                            latest_release_id="OGLE-2026-BLG-0010", total_count=10, progress_path=prog_p
                        )
                        catalog_index.update_scan_progress_record(
                            "ogle", "ogle_live_2026", "forward", 0, 8,
                            latest_release_id="OGLE-2026-BLG-0010", total_count=10, progress_path=prog_p
                        )

                        # Sync 2: +5 new TOIs and +4 new OGLE alerts arrive
                        state["toi_n"] = 15
                        state["ogle_n"] = 14
                        req2 = urllib.request.Request(base + "/api/sync-catalog", data=b"", method="POST")
                        res2 = json.loads(urllib.request.urlopen(req2, timeout=5).read().decode("utf-8"))

                        self.assertEqual(res2["scan_progress"]["sibling|exofop_all_tois|reverse"]["next_offset"], 0)
                        self.assertEqual(res2["scan_progress"]["sibling|exofop_all_tois|reverse"]["new_items_detected"], 5)
                        self.assertEqual(res2["scan_progress"]["sibling|exofop_all_tois|forward"]["next_offset"], 30)
                        self.assertEqual(res2["new_releases_summary"]["modes"]["sibling"]["new_items_detected"], 5)

                        self.assertEqual(res2["scan_progress"]["ogle|ogle_live_2026|reverse"]["next_offset"], 0)
                        self.assertEqual(res2["scan_progress"]["ogle|ogle_live_2026|reverse"]["new_items_detected"], 4)
                        self.assertEqual(res2["scan_progress"]["ogle|ogle_live_2026|forward"]["next_offset"], 8)
                        self.assertEqual(res2["new_releases_summary"]["modes"]["ogle"]["new_items_detected"], 4)
                        self.assertTrue(os.path.exists(toi_p))
                        with open(toi_p, "r", encoding="utf-8") as ft:
                            self.assertIn("515.01", ft.read())
                finally:
                    httpd.shutdown()
                    httpd.server_close()
            finally:
                exo_daemon.CATALOG_CACHE_FILE = orig_cache
                exo_daemon.STATE_JSON = orig_state
                if orig_prog:
                    exo_daemon.SCAN_PROGRESS_JSON = orig_prog
                if orig_toi:
                    exo_daemon.TOI_CACHE_CSV = orig_toi

    def test_worker_skips_scanned_ecsv_targets_and_updates_progress(self):
        """Verify worker skips ECSV targets until count fresh targets are collected and saves next_offset."""
        import json
        import sys
        import tempfile
        from unittest.mock import patch
        from xworlds import catalog_index

        with tempfile.TemporaryDirectory() as tmp_d:
            out_paths = exo_worker.build_output_paths(tmp_d)
            ecsv_p = out_paths["candidates_ecsv"]
            with open(ecsv_p, "w", encoding="utf-8") as fe:
                fe.write("# %ECSV 1.0\n# ---\n# datatype:\n# - {name: target, datatype: string}\n")
                fe.write("target\n")
                fe.write("TIC_202\nTIC_203\nOGLE-2026-BLG-0003\nOGLE-2026-BLG-0004\n")

            scanned_set = data_fetch.load_scanned_targets_from_ecsv(ecsv_p)
            self.assertEqual(scanned_set, {"TIC_202", "TIC_203", "OGLE-2026-BLG-0003", "OGLE-2026-BLG-0004"})

            # 1. Sector slicing skips TIC_202 and TIC_203 and collects 2 fresh targets (TIC_204, TIC_205)
            manifest_txt = "\n".join([
                "curl -f -o 'tess-s0108-0000000000000201-0100-s_lc.fits' 'https://mast.stsci.edu/201_lc.fits'",
                "curl -f -o 'tess-s0108-0000000000000202-0100-s_lc.fits' 'https://mast.stsci.edu/202_lc.fits'",
                "curl -f -o 'tess-s0108-0000000000000203-0100-s_lc.fits' 'https://mast.stsci.edu/203_lc.fits'",
                "curl -f -o 'tess-s0108-0000000000000204-0100-s_lc.fits' 'https://mast.stsci.edu/204_lc.fits'",
                "curl -f -o 'tess-s0108-0000000000000205-0100-s_lc.fits' 'https://mast.stsci.edu/205_lc.fits'",
            ])
            sec_meta = {}
            with patch.object(data_fetch, "slice_manifest_range", return_value=manifest_txt):
                items_sec = data_fetch.fetch_sector_manifest_slice(
                    sector=108, offset=1, count=2, offline=False, order="forward",
                    skip_targets=scanned_set, scan_meta=sec_meta
                )
            self.assertEqual([it["tic_id"] for it in items_sec], ["TIC_204", "TIC_205"])
            self.assertEqual(sec_meta["skipped_count"], 2)
            self.assertEqual(sec_meta["next_offset"], 5)

            # 2. OGLE reverse slicing with skip_scanned=True skips 0004, 0003 and returns 0005, 0002
            class FakeProc:
                def __init__(self, rc, out_b, err_b=b""):
                    self.returncode = rc
                    self.stdout = out_b
                    self.stderr = err_b

            rows_ogle = []
            for idx in range(5, 0, -1):
                n4 = str(idx).zfill(4)
                rows_ogle.append(
                    '<TR><TD><A HREF="blg-' + n4 + '.html">2026-BLG-' + n4 + '</A>'
                    + '<TD>17:50:00<TD>-29:00:00<TD>2461000.0<TD>2026-03-01<TD>12.0<TD>0.2<TD>3.0</TR>'
                )
            ogle_html = ("<HTML><BODY><H1>OGLE-IV EWS 2026 SEASON</H1><TABLE>" + "".join(rows_ogle) + "</TABLE></BODY></HTML>").encode("latin1")
            og_meta_skip = {}
            with patch.object(data_fetch.subprocess, "run", return_value=FakeProc(0, ogle_html, b"HTTP/2 200\r\n")):
                alerts_skip = data_fetch.fetch_ogle_ews_alerts(
                    year=2026, count=2, offset=0, order="reverse",
                    skip_targets=scanned_set, scan_meta=og_meta_skip
                )
            self.assertEqual([a["event_id"] for a in alerts_skip], ["OGLE-2026-BLG-0005", "OGLE-2026-BLG-0002"])
            self.assertEqual(og_meta_skip["skipped_count"], 2)
            self.assertEqual(og_meta_skip["next_offset"], 4)

            # With skip_targets=None (skip_scanned unchecked), OGLE ongoing events 0005, 0004 are NOT skipped
            og_meta_noskip = {}
            with patch.object(data_fetch.subprocess, "run", return_value=FakeProc(0, ogle_html, b"HTTP/2 200\r\n")):
                alerts_all = data_fetch.fetch_ogle_ews_alerts(
                    year=2026, count=2, offset=0, order="reverse",
                    skip_targets=None, scan_meta=og_meta_noskip
                )
            self.assertEqual([a["event_id"] for a in alerts_all], ["OGLE-2026-BLG-0005", "OGLE-2026-BLG-0004"])
            self.assertEqual(og_meta_noskip["skipped_count"], 0)
            self.assertEqual(og_meta_noskip["next_offset"], 2)

            # 3. Worker scan logs exact skipped/queued line and updates scan_progress.json
            with patch.object(data_fetch.subprocess, "run", return_value=FakeProc(0, ogle_html, b"HTTP/2 200\r\n")), \
                 patch.object(data_fetch, "fetch_ogle_photometry", return_value=(None, None, None)):
                cli_argv = [
                    "exo_worker.py", "--mode", "ogle", "--sector", "2026", "--offset", "0",
                    "--targets", "2", "--order", "reverse", "--skip-scanned", "--output-dir", tmp_d
                ]
                with patch.object(sys, "argv", cli_argv):
                    exo_worker.run_worker_pipeline()

            with open(out_paths["log_file"], "r", encoding="utf-8") as fl:
                w_log = fl.read()
            self.assertIn("Skipped 2 already-scanned targets; queued 2 fresh targets.", w_log)

            prog_p = os.path.join(tmp_d, "scan_progress.json")
            self.assertTrue(os.path.exists(prog_p))
            prog_entries = catalog_index.load_scan_progress(prog_p)
            self.assertIn("ogle|ogle_live_2026|reverse", prog_entries)
            self.assertEqual(prog_entries["ogle|ogle_live_2026|reverse"]["next_offset"], 4)

    def test_daemon_and_ui_sync_progress_and_skip_scanned_controls(self):
        """Verify /api/scan forwards order and skip_scanned flags and UI restores saved offsets."""
        import http.server
        import json
        import tempfile
        import threading
        import urllib.request
        from unittest.mock import patch
        from xworlds import catalog_index

        with tempfile.TemporaryDirectory() as tmp_d:
            orig_cache = exo_daemon.CATALOG_CACHE_FILE
            orig_state = exo_daemon.STATE_JSON
            orig_csv = exo_daemon.CANDIDATES_CSV
            orig_ecsv = exo_daemon.ECSV_FILE
            orig_prog = getattr(exo_daemon, "SCAN_PROGRESS_JSON", "")
            cache_p = os.path.join(tmp_d, "catalog_index.json")

            try:
                exo_daemon.CATALOG_CACHE_FILE = cache_p
                exo_daemon.STATE_JSON = os.path.join(tmp_d, "state.json")
                exo_daemon.CANDIDATES_CSV = os.path.join(tmp_d, "candidates.csv")
                exo_daemon.ECSV_FILE = os.path.join(tmp_d, "candidates.ecsv")
                exo_daemon.SCAN_PROGRESS_JSON = os.path.join(tmp_d, "scan_progress.json")

                with patch.object(catalog_index, "fetch_text_with_doh", return_value=""):
                    catalog_index.discover_live_catalog_options(cache_p, force_refresh=True, ttl_hours=6)

                httpd = http.server.HTTPServer(("127.0.0.1", 0), exo_daemon.ExoHandler)
                port = httpd.server_address[1]
                th = threading.Thread(target=httpd.serve_forever, daemon=True)
                th.start()
                base = "http://127.0.0.1:" + str(port)
                try:
                    req = urllib.request.Request(
                        base + "/api/scan",
                        data=json.dumps({
                            "mode": "ogle", "sector": 2026, "offset": 5, "targets": 10,
                            "order": "forward", "skip_scanned": False, "offline": True
                        }).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST"
                    )
                    with patch.object(exo_daemon.subprocess, "Popen") as m_popen:
                        resp = urllib.request.urlopen(req, timeout=5)
                        self.assertEqual(resp.status, 200)
                        launched = m_popen.call_args[0][0]
                        self.assertIn("--order", launched)
                        self.assertIn("forward", launched)
                        self.assertIn("--no-skip-scanned", launched)
                finally:
                    httpd.shutdown()
                    httpd.server_close()
            finally:
                exo_daemon.CATALOG_CACHE_FILE = orig_cache
                exo_daemon.STATE_JSON = orig_state
                exo_daemon.CANDIDATES_CSV = orig_csv
                exo_daemon.ECSV_FILE = orig_ecsv
                if orig_prog:
                    exo_daemon.SCAN_PROGRESS_JSON = orig_prog

        with open(config.INDEX_HTML, "r", encoding="utf-8") as fh:
            ui_html = fh.read()
        self.assertIn('id="scan-order"', ui_html)
        self.assertIn('id="scan-skip-scanned"', ui_html)
        self.assertIn("Skip Already Scanned", ui_html)
        self.assertIn("/api/sync-catalog", ui_html)
        self.assertIn("/api/catalog", ui_html)
        self.assertIn("applySavedOffsetForSelection", ui_html)

    def test_ogle_false_positive_vetting_and_plot_sync(self):
        """Verify OGLE seeing/sky parsing, BaseMAD rescaling, active windowing, clustering, and plot sync."""
        import tempfile
        from unittest.mock import patch
        from astropy.io import fits
        from xworlds import microlensing_math

        # 1. Parse phot.dat column 4 (seeing_px) and column 5 (sky) while keeping 3-tuple API intact
        phot_rows = []
        for idx_p in range(60):
            h_v = 2461000.0 + float(idx_p)
            m_v = 18.0
            see_v = 1.4
            sky_v = 120.0
            if idx_p == 15:
                see_v = 9.5
            if idx_p == 30:
                sky_v = 450.0
            phot_rows.append(f"{h_v} {m_v} 0.020 {see_v} {sky_v}")
        h3, f3, e3 = data_fetch.parse_ogle_photometry("\n".join(phot_rows))
        self.assertEqual(len(h3), 60)
        h5, f5, e5, see5, sky5 = data_fetch.parse_ogle_photometry_with_quality("\n".join(phot_rows))
        self.assertEqual(len(see5), 60)
        self.assertAlmostEqual(float(see5[15]), 9.5, places=2)
        self.assertAlmostEqual(float(sky5[30]), 450.0, places=2)

        # 2. 10-year PSPL with noisy baseline (base_mad ~ 1.5) and 50 baseline spikes > 5 sigma -> pspl_normal
        rng = np.random.RandomState(101)
        t_10y = np.linspace(-3000.0, 650.0, 2000)
        a_10y = microlensing_math.vb_pspl_magnification(t_10y, 0.0, 0.25, 15.0)
        mod_10y = (0.8 * a_10y) + 0.2
        e_10y = np.full_like(t_10y, 0.010, dtype=np.float64)
        # Inject sigma=0.015 Gaussian scatter (1.5 * e_10y) on 0.010 error -> base_mad ~ 1.5
        f_10y = mod_10y + rng.normal(0.0, 0.015, len(t_10y))
        base_idx = np.where(np.abs(t_10y) > 250.0)[0]
        spike_picks = base_idx[:: max(1, len(base_idx) // 50)][:50]
        f_10y[spike_picks] += 0.10
        cls_base = microlensing_math.classify_microlensing_event(
            t_10y,
            f_10y,
            e_10y,
            {"t0_days": 0.0, "tE_days": 15.0, "max_mag": float(np.max(f_10y)), "delta_chi2_vs_flat": 8000.0},
            mod_10y
        )
        self.assertEqual(cls_base["decision"], "pspl_normal")
        self.assertAlmostEqual(cls_base["base_mad"], 1.5, delta=0.25)

        # 3. Points separated by a 150-day seasonal gap do NOT merge into a 3-point cluster
        t_gap = np.sort(np.concatenate([
            np.linspace(-400.0, -250.0, 40),
            np.array([-5.0, -4.0, 146.0]),
            np.linspace(150.0, 180.0, 25)
        ]))
        e_gap = np.full_like(t_gap, 0.01, dtype=np.float64)
        mod_gap = np.ones_like(t_gap, dtype=np.float64)
        f_gap = np.ones_like(t_gap, dtype=np.float64)
        f_gap[(t_gap == -5.0) | (t_gap == -4.0) | (t_gap == 146.0)] = 1.0 + 0.042
        cls_gap = microlensing_math.classify_microlensing_event(
            t_gap,
            f_gap,
            e_gap,
            {"t0_days": 0.0, "tE_days": 60.0, "max_mag": 1.042, "delta_chi2_vs_flat": 10.0},
            mod_gap
        )
        self.assertEqual(cls_gap["decision"], "pspl_normal")

        # 4. Extreme seeing spikes (seeing > 8.0 px) are masked before anomaly clustering
        t_see = np.linspace(-300.0, 40.0, 160)
        e_see = np.full_like(t_see, 0.01, dtype=np.float64)
        mod_see = np.ones_like(t_see, dtype=np.float64)
        f_see = np.ones_like(t_see, dtype=np.float64)
        see_arr = np.full_like(t_see, 1.3, dtype=np.float64)
        sky_arr = np.full_like(t_see, 110.0, dtype=np.float64)
        bad_idx = np.where((t_see >= -2.0) & (t_see <= 4.0))[0][:5]
        f_see[bad_idx] = 1.08
        see_arr[bad_idx] = 9.2
        cls_see = microlensing_math.classify_microlensing_event(
            t_see,
            f_see,
            e_see,
            {"t0_days": 0.0, "tE_days": 15.0, "max_mag": 1.08, "delta_chi2_vs_flat": 300.0},
            mod_see,
            seeing=see_arr,
            sky=sky_arr
        )
        self.assertEqual(cls_see["decision"], "pspl_normal")

        # 5. Real peak caustic with 2 consecutive points (sigma=8.0, -8.5, gap=1.0d, chi2=136.25) -> microlensing_anomaly
        t_pk = np.linspace(-30.0, 30.0, 61)
        e_pk = np.full_like(t_pk, 0.01, dtype=np.float64)
        mod_pk = np.ones_like(t_pk, dtype=np.float64)
        f_pk = np.ones_like(t_pk, dtype=np.float64)
        idx_c1 = int(np.argmin(np.abs(t_pk - 0.0)))
        idx_c2 = idx_c1 + 1  # step = 1.0 day
        f_pk[idx_c1] = 1.0 + (8.0 * 0.01)
        f_pk[idx_c2] = 1.0 - (8.5 * 0.01)
        cls_pk = microlensing_math.classify_microlensing_event(
            t_pk,
            f_pk,
            e_pk,
            {"t0_days": 0.0, "tE_days": 10.0, "max_mag": 1.5, "delta_chi2_vs_flat": 500.0},
            mod_pk
        )
        self.assertEqual(cls_pk["decision"], "microlensing_anomaly")
        self.assertGreaterEqual(cls_pk["anom_chi2"], 136.0)

        # 6. OGLE plot title displays "OGLE-IV Microlensing", BaseMAD legend, zoomed X-axis, and FITS headers
        import matplotlib.pyplot as plt
        captured_figs = []
        orig_subplots = plt.subplots

        def capture_subplots(*args, **kwargs):
            fig, axes = orig_subplots(*args, **kwargs)
            captured_figs.append((fig, axes))
            return fig, axes

        with tempfile.TemporaryDirectory() as tmp_d:
            out_paths = exo_worker.build_output_paths(tmp_d)
            live_alerts = [{
                "event_id": "OGLE-2026-BLG-0007",
                "ra": 268.5,
                "dec": -28.5,
                "t0_guess": 2461000.0,
                "tE_guess": 15.0,
                "u0_guess": 0.25,
                "phot_url": "https://ogle.example.test/phot.dat",
                "alt_phot_url": ""
            }]
            p_lines = []
            rng_w = np.random.RandomState(55)
            for idx_w, tw in enumerate(np.linspace(-600.0, 120.0, 220)):
                hjd_w = 2461000.0 + tw
                amp_w = float(microlensing_math.vb_pspl_magnification([tw], 0.0, 0.25, 15.0)[0])
                fl_w = (0.8 * amp_w) + 0.2 + float(rng_w.normal(0.0, 0.015))
                mag_w = 18.0 - (2.5 * np.log10(max(fl_w, 0.1)))
                p_lines.append(f"{hjd_w:.5f} {mag_w:.4f} 0.011 1.4 120.0")
            raw_phot_txt = "\n".join(p_lines)

            class FakeProc:
                def __init__(self, rc, out_b, err_b=b""):
                    self.returncode = rc
                    self.stdout = out_b
                    self.stderr = err_b

            with patch.object(data_fetch, "fetch_ogle_ews_alerts", return_value=live_alerts), \
                 patch.object(data_fetch.subprocess, "run", return_value=FakeProc(0, raw_phot_txt.encode("latin1"), b"HTTP/2 200\r\n")), \
                 patch.object(export_tools.plt, "subplots", side_effect=capture_subplots):
                exo_worker.scan_ogle_microlensing_targets(1, "", False, out_paths)

            self.assertEqual(len(captured_figs), 1)
            _, axes = captured_figs[0]
            title_txt = axes[0].get_title()
            self.assertIn("OGLE-IV Microlensing", title_txt)
            self.assertNotIn("Roman Microlensing", title_txt)
            x_lo, x_hi = axes[0].get_xlim()
            self.assertGreaterEqual(x_lo, -370.0)
            self.assertLessEqual(x_hi, 125.0)
            leg3_texts = [t.get_text() for t in axes[2].get_legend().get_texts()]
            self.assertTrue(any("|Residual| / (Error x " in s for s in leg3_texts), leg3_texts)

            with open(out_paths["log_file"], "r", encoding="utf-8") as fl:
                log_txt = fl.read()
            self.assertIn("BaseMAD=", log_txt)
            self.assertIn("SeeR=", log_txt)

            fits_p = os.path.join(out_paths["exports_dir"], "hlsp_exo_ogle-2026-blg-0007.fits")
            with fits.open(fits_p) as hdul:
                self.assertIn("BASE_MAD", hdul[1].header)
                self.assertIn("ANOM_CHI2", hdul[1].header)
                self.assertIn("RESIDUAL_SIGMA", hdul[1].columns.names)

    def test_ogle_no_live_fallback_host_retries_and_ui_clean(self):
        """Verify live OGLE blocks synthetic fallback, retries hosts/DoH, paces phot.dat, and cleans UI."""
        import json
        import tempfile
        from unittest.mock import patch

        class FakeProc:
            def __init__(self, rc, out_txt, err_txt=b""):
                self.returncode = rc
                self.stdout = out_txt
                self.stderr = err_txt

        # 1. Verify offline=False live OGLE scan blocks ROMAN_SIM fallback and preserves catalog rows
        with tempfile.TemporaryDirectory() as tmp_d:
            out_paths = exo_worker.build_output_paths(tmp_d)
            export_tools.save_candidates_csv_row(
                out_paths["candidates_csv"],
                "OGLE-2026-BLG-0920",
                268.1,
                -29.5,
                2461250.0,
                139.7,
                4.2,
                2.5,
                8.86,
                "microlensing_anomaly",
                "OGLE-2026-BLG-0920.png",
                "hlsp_exo_ogle-2026-blg-0920.fits",
                scan_mode="ogle",
                hlsp_source="OGLE"
            )
            export_tools.export_ecsv_catalog(out_paths["candidates_csv"], out_paths["candidates_ecsv"])

            with patch.object(data_fetch, "fetch_ogle_ews_alerts", return_value=[]):
                cnt = exo_worker.scan_ogle_microlensing_targets(10, "", False, out_paths)

            self.assertEqual(cnt, 0)
            self.assertEqual(export_tools.count_unique_candidates(out_paths["candidates_csv"]), 1)
            with open(out_paths["candidates_csv"], "r", encoding="utf-8") as fc:
                csv_txt = fc.read()
            self.assertNotIn("ROMAN_SIM_", csv_txt)
            self.assertIn("OGLE-2026-BLG-0920", csv_txt)
            with open(out_paths["log_file"], "r", encoding="utf-8") as fl:
                log_txt = fl.read()
            self.assertIn("Error: OGLE EWS unreachable; live scan stopped without synthetic fallback.", log_txt)
            self.assertNotIn("ROMAN_SIM_001", log_txt)

            # Live microlensing mode without offline=True must also refuse synthetic ROMAN_SIM injection
            n_mic_live = exo_worker.scan_microlensing_targets(2, out_paths, offline=False)
            self.assertEqual(n_mic_live, 0)

        # 2. Verify live phot.dat fetches pace requests with a 0.6s delay and skip safely on failure
        two_alerts = [
            {
                "event_id": "OGLE-2026-BLG-0010",
                "ra": 268.0,
                "dec": -29.0,
                "t0_guess": 2461000.0,
                "tE_guess": 20.0,
                "u0_guess": 0.2,
                "phot_url": "https://ogle.astrouw.edu.pl/ogle4/ews/data/2026/blg-0010/phot.dat",
                "alt_phot_url": "",
                "source": "ogle_ews"
            },
            {
                "event_id": "OGLE-2026-BLG-0011",
                "ra": 268.1,
                "dec": -29.1,
                "t0_guess": 2461001.0,
                "tE_guess": 25.0,
                "u0_guess": 0.3,
                "phot_url": "https://ogle.astrouw.edu.pl/ogle4/ews/data/2026/blg-0011/phot.dat",
                "alt_phot_url": "",
                "source": "ogle_ews"
            }
        ]
        with tempfile.TemporaryDirectory() as tmp_d2:
            out_paths2 = exo_worker.build_output_paths(tmp_d2)
            with patch.object(data_fetch, "fetch_ogle_ews_alerts", return_value=two_alerts), \
                 patch.object(data_fetch, "fetch_ogle_photometry", return_value=(None, None, None)), \
                 patch.object(exo_worker.time, "sleep") as m_sleep:
                n_none = exo_worker.scan_ogle_microlensing_targets(2, "", False, out_paths2)
            self.assertEqual(n_none, 0)
            self.assertEqual(export_tools.count_unique_candidates(out_paths2["candidates_csv"]), 0)
            sleep_args = [c[0][0] for c in m_sleep.call_args_list]
            self.assertIn(0.6, sleep_args)

        # 3. Verify ews.html retries across ogle.astrouw.edu.pl and www.astrouw.edu.pl with DoH on rc=28/rc=56
        ews_html = (
            "<HTML><BODY><TABLE>"
            + '<TR><TD><TD><A HREF="blg-0001.html">2026-BLG-0001</A>'
            + "<TD>BLG499<TD>100<TD>17:19:55.45<TD>-30:16:43.4"
            + "<TD>2461065.105<TD>2026-01-24.61<TD>42.900<TD>0.182<TD>5.551</TR>"
            + "</TABLE></BODY></HTML>"
        ).encode("latin1")
        seen_cmds = []
        orig_active = getattr(data_fetch, "_ACTIVE_DOH_URL", "")
        try:
            data_fetch._ACTIVE_DOH_URL = ""

            def fake_host_retry(cmd, **kwargs):
                seen_cmds.append(list(cmd))
                url_str = cmd[-1]
                if "ogle.astrouw.edu.pl" in url_str:
                    return FakeProc(28, b"", b"curl: (28) timeout")
                if "www.astrouw.edu.pl" in url_str:
                    if "--doh-url" in cmd and "1.1.1.1" in cmd[cmd.index("--doh-url") + 1]:
                        return FakeProc(0, ews_html, b"HTTP/1.1 200 OK\r\n")
                    return FakeProc(56, b"", b"curl: (56) reset")
                return FakeProc(28, b"")

            with patch.object(data_fetch.subprocess, "run", side_effect=fake_host_retry):
                alerts = data_fetch.fetch_ogle_ews_alerts(
                    count=2,
                    dataset_url="https://ogle.astrouw.edu.pl/ogle4/ews/ews.html"
                )
            self.assertEqual(len(alerts), 1)
            self.assertEqual(alerts[0]["event_id"], "OGLE-2026-BLG-0001")
            tried_urls = [c[-1] for c in seen_cmds]
            self.assertTrue(any("ogle.astrouw.edu.pl" in u for u in tried_urls))
            self.assertTrue(any("www.astrouw.edu.pl" in u for u in tried_urls))
            self.assertTrue(any("--doh-url" in c for c in seen_cmds))
        finally:
            data_fetch._ACTIVE_DOH_URL = orig_active

        # 4. Verify web UI removes "Roman-Prep Engine", updates title, and uses "Active Source URL:"
        web_files = [
            os.path.join(BASE_DIR, "web", "index.html"),
            os.path.join(BASE_DIR, "web", "app.js")
        ]
        checked_ui = False
        for wf in web_files:
            if os.path.exists(wf):
                checked_ui = True
                with open(wf, "r", encoding="utf-8") as fw:
                    wtxt = fw.read()
                self.assertNotIn("Roman-Prep Engine", wtxt, wf)
                self.assertNotIn("Active Dynamic MAST URL:", wtxt, wf)
                self.assertIn("Active Source URL:", wtxt, wf)
                if os.path.basename(wf) == "index.html":
                    self.assertIn("<title>XWorlds Discovery Center</title>", wtxt)
                    self.assertNotIn("Roman-Prep Transit", wtxt)
        self.assertTrue(checked_ui)

    def test_qlp_orbit_gap_pixel_dedup_buckets_teff_and_sync_state(self):
        """Verify QLP orbit trimming/gap vetoes/plot NaNs, 21\" dedup, strict buckets, Teff=-1 sanitization, and Sync+DoH+startup state."""
        import http.server
        import io
        import json
        import tempfile
        import threading
        import time
        import urllib.request
        from unittest.mock import patch
        import astropy.io.fits as fits
        import matplotlib.pyplot as plt
        from xworlds import catalog_index, transit_math, vetting

        # 1. Synthetic QLP light curve with 3 orbit gaps (0.75 d, 2.6 d, 0.75 d) and 2% scattered-light ramps -> no_transit + NaN plot break
        rng = np.random.RandomState(123)
        seg1 = np.linspace(1000.0, 1006.0, 300)
        seg2 = np.linspace(1006.75, 1012.75, 300)
        seg3 = np.linspace(1015.35, 1021.35, 300)
        seg4 = np.linspace(1022.10, 1028.10, 300)
        segs = [seg1, seg2, seg3, seg4]
        f_parts = []
        for sg in segs:
            fl = 1.0 + rng.normal(0.0, 0.0008, len(sg))
            left_ramp = np.maximum(0.0, 1.0 - ((sg - sg[0]) / 0.35))
            right_ramp = np.maximum(0.0, 1.0 - ((sg[-1] - sg) / 0.35))
            fl = fl - (0.020 * left_ramp) - (0.020 * right_ramp)
            f_parts.append(fl)
        t_qlp = np.concatenate(segs)
        f_qlp = np.concatenate(f_parts)
        e_qlp = np.full_like(t_qlp, 0.0008, dtype=np.float64)

        gap_edges = transit_math.extract_orbit_gap_edges(t_qlp, gap_days=0.3)
        t_tr, fn_tr, en_tr, tr_tr, fd_tr = transit_math.detrend_tess_orbit_segments(
            t_qlp, f_qlp, e_qlp, gap_days=0.3, trim_days=0.35, min_trim_dur=1.2, kernel_size=51
        )
        self.assertLess(len(t_tr), len(t_qlp))
        self.assertGreaterEqual(float(np.min(t_tr)), 1000.34)
        self.assertLess(float(np.max(np.abs(fd_tr - 1.0))), 0.006)

        with tempfile.TemporaryDirectory() as tmp_d:
            out_paths = exo_worker.build_output_paths(tmp_d)
            meta_qlp = {"ra": 120.5, "dec": -40.2, "teff": -1.0, "rstar": -1.0, "sector": 55, "ticid": 444555}
            plotted_lines = []
            orig_savefig = plt.Figure.savefig

            def capture_plot(fig_self, *a, **kw):
                for line in fig_self.axes[0].get_lines():
                    if line.get_label() == "Median Trend":
                        plotted_lines.append(np.copy(line.get_ydata()))
                return orig_savefig(fig_self, *a, **kw)

            with patch.object(plt.Figure, "savefig", capture_plot):
                verdict_qlp = exo_worker.evaluate_transit_signal(
                    "TIC_444555", meta_qlp, t_qlp, f_qlp, e_qlp, out_paths, scan_mode="faint", offline=True, hlsp_source="QLP"
                )
            self.assertEqual(verdict_qlp, "no_transit")
            self.assertTrue(len(plotted_lines) >= 1)
            self.assertTrue(bool(np.isnan(plotted_lines[0]).any()))

            # Check -1.0 Teff and Rstar sanitized to 0.0 in CSV/FITS and rendered as "N/A" in HTML
            with open(out_paths["candidates_csv"], "r", encoding="utf-8") as fc:
                csv_txt = fc.read()
            self.assertNotIn(",-1.0,", csv_txt)
            with fits.open(os.path.join(out_paths["exports_dir"], "hlsp_exo_tic_444555.fits")) as hdul:
                self.assertEqual(float(hdul[0].header["TEFF"]), 0.0)
                self.assertEqual(float(hdul[0].header["RAD"]), 0.0)
            html_rep = export_tools.build_offline_report_html(
                csv_path=out_paths["candidates_csv"],
                log_path=out_paths["log_file"],
                exports_dir=out_paths["exports_dir"]
            ).decode("utf-8")
            self.assertIn("faint | N/A", html_rep)
            self.assertIn("N/A", html_rep)
            self.assertNotIn("-1.0", html_rep)

        # 2. Asymmetric phase fold (n_left=83, n_right=10) -> vetoed as no_transit; >50% epochs near gap_edges -> no_transit
        p_asym = 4.0
        t0_asym = 2.0
        left_hrs = np.linspace(-3.9, -1.1, 83)
        right_hrs = np.linspace(1.1, 3.9, 10)
        t_left = np.concatenate([(t0_asym + (k * p_asym)) + (left_hrs / 24.0) for k in range(3)][:1])
        t_wings = np.concatenate([t0_asym + (left_hrs / 24.0), t0_asym + (right_hrs / 24.0)])
        is_veto_w, r_w = transit_math.check_gap_artifact_vetoes(t_wings, p_asym, t0_asym, np.array([]))
        self.assertTrue(is_veto_w)
        self.assertEqual(r_w, "asymmetric_phase_wing")

        t_sym = np.linspace(10.0, 22.0, 400)
        is_veto_g, r_g = transit_math.check_gap_artifact_vetoes(
            t_sym, 4.0, 12.1, np.array([12.0, 16.0, 20.0])
        )
        self.assertTrue(is_veto_g)
        self.assertEqual(r_g, "gap_epoch_overlap")

        # Full evaluate_transit_signal check on asymmetric flux fold
        t_as = np.concatenate([
            np.linspace(0.0, 5.0, 300),
            t0_asym + 8.0 + (left_hrs / 24.0),
            t0_asym + 8.0 + (right_hrs / 24.0),
            np.linspace(14.0, 24.0, 500)
        ])
        t_as = np.sort(t_as)
        f_as = 1.0 + np.random.RandomState(5).normal(0.0, 0.0005, len(t_as))
        # Inject deep periodic dips at t0_asym=2.0, p=4.0 ONLY where left wing points exist and right wing is gapped
        ph_as = (np.mod((t_as - 10.0) + 2.0, 4.0) - 2.0) * 24.0
        f_as[np.abs(ph_as) <= 0.8] -= 0.015
        # Construct explicit orbit gaps removing right wing [+1h, +4h] after t=10 so n_left >= 83, n_right == 10
        keep_asym = ~((ph_as >= 0.9) & (ph_as <= 4.1))
        t_as_gap = np.concatenate([t_as[keep_asym], np.array([10.0 + (h / 24.0) for h in right_hrs[:10]])])
        # Build clean multi-orbit series with exact wing ratio < 0.35 near t=10 (actually let's build directly with n_left=83, n_right=10 in [-4h,-1h] & [+1h,+4h])
        t_orb = []
        for k_ep in (2.0, 6.0, 10.0, 14.0, 18.0, 22.0):
            # Away from transit outside +-4h
            t_orb.append(np.linspace(k_ep - 1.8, k_ep - (4.5 / 24.0), 40))
            t_orb.append(np.linspace(k_ep + (4.5 / 24.0), k_ep + 1.8, 40))
            # Transit core +-0.7h
            t_orb.append(np.linspace(k_ep - (0.7 / 24.0), k_ep + (0.7 / 24.0), 12))
            if k_ep in (6.0, 10.0, 14.0, 18.0):
                t_orb.append(k_ep + np.linspace(-3.9 / 24.0, -1.1 / 24.0, 21))
            if k_ep == 10.0:
                t_orb.append(k_ep + np.linspace(1.1 / 24.0, 3.9 / 24.0, 10))
        t_asym_full = np.unique(np.concatenate(t_orb))
        f_asym_full = np.ones_like(t_asym_full)
        ph_af = (np.mod((t_asym_full - 2.0) + 2.0, 4.0) - 2.0) * 24.0
        f_asym_full[np.abs(ph_af) <= 0.8] = 0.985
        e_asym_full = np.full_like(t_asym_full, 0.0005)
        with tempfile.TemporaryDirectory() as tmp_asym:
            out_asym = exo_worker.build_output_paths(tmp_asym)
            v_asym = exo_worker.evaluate_transit_signal(
                "TIC_ASYM", {"ra": 10.0, "dec": 10.0, "teff": 5500.0, "rstar": 1.0, "sector": 55, "ticid": 77},
                t_asym_full, f_asym_full, e_asym_full, out_asym, scan_mode="faint", offline=True
            )
            self.assertEqual(v_asym, "no_transit")

        # 3. 21-arcsecond TESS pixel deduplication in QLP faint mode (1.5" skipped, 30" kept)
        with tempfile.TemporaryDirectory() as tmp_dedup:
            out_dd = exo_worker.build_output_paths(tmp_dedup)
            t_dd = np.linspace(0.0, 25.0, 500)
            f_dd = np.ones_like(t_dd)
            e_dd = np.full_like(t_dd, 0.001)
            ra_base = 150.0
            dec_base = -20.0
            d_dec_1p5 = 1.5 / 3600.0
            d_dec_30 = 30.0 / 3600.0

            hlsp_items = [
                {"tic_id": "TIC_900001", "url": "https://mast.example/1.fits", "sector": 55, "hlsp_source": "QLP"},
                {"tic_id": "TIC_900002", "url": "https://mast.example/2.fits", "sector": 55, "hlsp_source": "QLP"},
                {"tic_id": "TIC_900003", "url": "https://mast.example/3.fits", "sector": 55, "hlsp_source": "QLP"},
            ]

            def fake_parse_hlsp(stream):
                url_idx = getattr(stream, "idx", 1)
                if url_idx == 1:
                    meta_u = {"ra": ra_base, "dec": dec_base, "teff": 5200.0, "rstar": 0.9, "sector": 55, "ticid": 900001, "hlsp_source": "QLP"}
                elif url_idx == 2:
                    meta_u = {"ra": ra_base, "dec": dec_base + d_dec_1p5, "teff": 5200.0, "rstar": 0.9, "sector": 55, "ticid": 900002, "hlsp_source": "QLP"}
                else:
                    meta_u = {"ra": ra_base, "dec": dec_base + d_dec_30, "teff": 5300.0, "rstar": 0.95, "sector": 55, "ticid": 900003, "hlsp_source": "QLP"}
                return np.copy(t_dd), np.copy(f_dd), np.copy(e_dd), meta_u

            class DummyStream(io.BytesIO):
                def __init__(self, idx):
                    super().__init__(b"x")
                    self.idx = idx

            def fake_fetch_ram(u):
                if "1.fits" in u:
                    return DummyStream(1), ""
                if "2.fits" in u:
                    return DummyStream(2), ""
                return DummyStream(3), ""

            with patch.object(data_fetch, "fetch_faint_hlsp_targets", return_value=hlsp_items), \
                 patch.object(data_fetch, "check_nasa_tap_novelty", return_value=True), \
                 patch.object(data_fetch, "fetch_fits_to_ram_with_status", side_effect=fake_fetch_ram), \
                 patch.object(data_fetch, "parse_hlsp_lightcurve", side_effect=fake_parse_hlsp):
                exo_worker.scan_faint_hlsp_targets(55, 0, 3, "", False, out_dd)

            self.assertEqual(export_tools.count_unique_candidates(out_dd["candidates_csv"]), 2)
            with open(out_dd["candidates_csv"], "r", encoding="utf-8") as fc_dd:
                dd_csv = fc_dd.read()
            self.assertIn("TIC_900001", dd_csv)
            self.assertNotIn("TIC_900002", dd_csv)
            self.assertIn("TIC_900003", dd_csv)
            with open(out_dd["log_file"], "r", encoding="utf-8") as fl_dd:
                dd_log = fl_dd.read()
            self.assertIn("Skipped blended TESS pixel duplicate (current run): TIC_900002", dd_csv + dd_log)

        # 4. rejected_variable with sde=9.91 maps strictly to "negative" and teff_k=-1 sanitizes in FITS reader
        rec_rv = {
            "target": "TIC_RV_HIGH", "decision": "rejected_variable", "sde": "9.91",
            "oe_ratio": "0.85", "r_comp_rjup": "-1.0", "teff_k": "-1.0",
            "simbad_type": "skipped", "vsx_type": "skipped", "exofop_status": "skipped", "scan_mode": "faint"
        }
        self.assertEqual(export_tools.classify_candidate_bucket(rec_rv), "negative")
        html_rv = vetting.build_offline_report_html_from_records([rec_rv], "", "2026-11-29", "/nonexistent").decode("utf-8")
        self.assertIn("Negatives (1)", html_rv)
        self.assertIn("Unsure (0)", html_rv)
        self.assertIn("data-bucket='negative'", html_rv)
        self.assertIn("faint | N/A", html_rv)

        # Verify parse_hlsp_lightcurve and read_fits_light_curve_with_meta clamp TEFF=-1.0 / RAD=-1.0 to 0.0
        fits_buf = io.BytesIO()
        hdr_p = fits.Header()
        hdr_p["RA_OBJ"] = 123.4
        hdr_p["DEC_OBJ"] = -45.6
        hdr_p["TEFF"] = -1.0
        hdr_p["RADIUS"] = -1.0
        hdr_p["SECTOR"] = 55
        hdr_p["TICID"] = 555666
        hdr_p["ORIGIN"] = "QLP"
        col_t = fits.Column(name="TIME", format="D", array=np.linspace(0.0, 5.0, 120))
        col_f = fits.Column(name="KSPSAP_FLUX", format="D", array=np.ones(120))
        col_e = fits.Column(name="KSPSAP_FLUX_ERR", format="D", array=np.full(120, 0.001))
        hdul_mem = fits.HDUList([fits.PrimaryHDU(header=hdr_p), fits.BinTableHDU.from_columns([col_t, col_f, col_e])])
        hdul_mem.writeto(fits_buf)
        raw_fits_bytes = fits_buf.getvalue()
        _, _, _, meta_hlsp = data_fetch.parse_hlsp_lightcurve(io.BytesIO(raw_fits_bytes))
        self.assertEqual(meta_hlsp["teff"], 0.0)
        self.assertEqual(meta_hlsp["rstar"], 0.0)
        _, _, _, meta_spoc = data_fetch.read_fits_light_curve_with_meta(io.BytesIO(raw_fits_bytes))
        self.assertEqual(meta_spoc["teff"], 0.0)
        self.assertEqual(meta_spoc["rstar"], 0.0)

        with open(config.INDEX_HTML, "r", encoding="utf-8") as fui:
            ui_js = fui.read()
        self.assertIn('dec.indexOf("rejected_") === 0 || dec === "no_transit" || dec === "pspl_normal"', ui_js)
        self.assertIn('"N/A"', ui_js)

        # 5. Concurrent Sync Releases (< 15s), persisted doh_url, and daemon startup state preservation
        with tempfile.TemporaryDirectory() as tmp_s:
            orig_cache = exo_daemon.CATALOG_CACHE_FILE
            orig_state = exo_daemon.STATE_JSON
            orig_csv = exo_daemon.CANDIDATES_CSV
            orig_ecsv = exo_daemon.ECSV_FILE
            orig_prog = exo_daemon.SCAN_PROGRESS_JSON
            orig_toi = exo_daemon.TOI_CACHE_CSV
            orig_df_state = data_fetch._STATE_JSON_PATH
            orig_df_persist = data_fetch._PERSIST_DOH_ENABLED
            orig_active_doh = data_fetch._ACTIVE_DOH_URL
            orig_cat_last = catalog_index._LAST_WORKING_DOH_URL
            try:
                exo_daemon.CATALOG_CACHE_FILE = os.path.join(tmp_s, "catalog_index.json")
                exo_daemon.STATE_JSON = os.path.join(tmp_s, "state.json")
                exo_daemon.CANDIDATES_CSV = os.path.join(tmp_s, "candidates.csv")
                exo_daemon.ECSV_FILE = os.path.join(tmp_s, "candidates_scientific.ecsv")
                exo_daemon.SCAN_PROGRESS_JSON = os.path.join(tmp_s, "scan_progress.json")
                exo_daemon.TOI_CACHE_CSV = os.path.join(tmp_s, "toi_cache.csv")

                with open(exo_daemon.STATE_JSON, "w", encoding="utf-8") as fs:
                    json.dump({
                        "status": "running",
                        "pid": 99999999,
                        "current_target": "OGLE-2026-BLG-0001",
                        "candidates_count": 29,
                        "targets": 25,
                        "skip_scanned": False,
                        "mode": "ogle",
                        "dataset_label": "OGLE-IV Active Season",
                        "dataset_url": "https://ogle.astrouw.edu.pl/ogle4/ews/ews.html",
                        "doh_url": "https://8.8.8.8/dns-query"
                    }, fs)

                boot_st = exo_daemon.reconcile_startup_state()
                self.assertEqual(boot_st["status"], "idle")
                self.assertIsNone(boot_st["pid"])
                self.assertEqual(boot_st["candidates_count"], 29)
                self.assertEqual(boot_st["targets"], 25)
                self.assertFalse(boot_st["skip_scanned"])
                self.assertEqual(boot_st["mode"], "ogle")
                self.assertEqual(boot_st["dataset_label"], "OGLE-IV Active Season")
                self.assertEqual(boot_st["doh_url"], "https://8.8.8.8/dns-query")

                # Verify persisted doh_url loads directly into data_fetch
                loaded_doh = data_fetch.load_persisted_doh_url(exo_daemon.STATE_JSON)
                self.assertEqual(loaded_doh, "https://8.8.8.8/dns-query")

                # Verify parallel Sync Releases across 5 endpoints with 0.4s latency finishes in < 1.2s total
                def fake_slow_probe(url, timeout_sec=8):
                    time.sleep(0.35)
                    catalog_index._LAST_WORKING_DOH_URL = "https://1.1.1.1/dns-query"
                    if "bulk_downloads" in url:
                        return '<a href="tesscurl_sector_108_lc.sh">S108</a>'
                    if "/hlsp/qlp" in url:
                        return '<a href="hlsp_qlp_tess_ffi_s0104_tess_v01_llc-fits.sh">Q104</a>'
                    if "/hlsp/tglc" in url:
                        return '<a href="hlsp_tglc_tess_ffi_s0055_tess_v1_llc.sh">T55</a>'
                    if "ogle" in url:
                        return "<H1>2026 SEASON</H1>"
                    return "TIC ID,TOI\n100001,501.01\n"

                httpd = http.server.HTTPServer(("127.0.0.1", 0), exo_daemon.ExoHandler)
                port = httpd.server_address[1]
                th = threading.Thread(target=httpd.serve_forever, daemon=True)
                th.start()
                try:
                    t0_sync = time.time()
                    with patch.object(catalog_index, "fetch_text_with_doh", side_effect=fake_slow_probe):
                        req = urllib.request.Request("http://127.0.0.1:" + str(port) + "/api/sync-catalog", data=b"", method="POST")
                        urllib.request.urlopen(req, timeout=5).read()
                    elapsed_sync = time.time() - t0_sync
                    self.assertLess(elapsed_sync, 1.4)
                    with open(exo_daemon.STATE_JSON, "r", encoding="utf-8") as f_chk:
                        st_after = json.load(f_chk)
                    self.assertEqual(st_after["doh_url"], "https://1.1.1.1/dns-query")
                finally:
                    httpd.shutdown()
                    httpd.server_close()
            finally:
                exo_daemon.CATALOG_CACHE_FILE = orig_cache
                exo_daemon.STATE_JSON = orig_state
                exo_daemon.CANDIDATES_CSV = orig_csv
                exo_daemon.ECSV_FILE = orig_ecsv
                exo_daemon.SCAN_PROGRESS_JSON = orig_prog
                exo_daemon.TOI_CACHE_CSV = orig_toi
                data_fetch._STATE_JSON_PATH = orig_df_state
                data_fetch._PERSIST_DOH_ENABLED = orig_df_persist
                data_fetch._ACTIVE_DOH_URL = orig_active_doh
                catalog_index._LAST_WORKING_DOH_URL = orig_cat_last


    def test_worker_detach_watchdog_ui_persistence_and_strict_skip_scanned(self):
        """Verify detached worker Popen, dead-PID watchdog, UI persistence/wake lock, and strict skip_scanned."""
        import http.server
        import io
        import json
        import tempfile
        import threading
        import urllib.request
        from unittest.mock import patch
        from xworlds import catalog_index

        # 1. Verify daemon watchdog resets dead PID running state and reports worker_alive in /api/status
        with tempfile.TemporaryDirectory() as tmp_w:
            orig_state = exo_daemon.STATE_JSON
            orig_csv = exo_daemon.CANDIDATES_CSV
            orig_ecsv = exo_daemon.ECSV_FILE
            orig_cache = exo_daemon.CATALOG_CACHE_FILE
            orig_prog = exo_daemon.SCAN_PROGRESS_JSON
            orig_telem = exo_daemon.WORKER_TELEMETRY_LOG
            orig_log = exo_daemon.LOG_FILE
            try:
                exo_daemon.STATE_JSON = os.path.join(tmp_w, "state.json")
                exo_daemon.CANDIDATES_CSV = os.path.join(tmp_w, "candidates.csv")
                exo_daemon.ECSV_FILE = os.path.join(tmp_w, "candidates_scientific.ecsv")
                exo_daemon.CATALOG_CACHE_FILE = os.path.join(tmp_w, "catalog_index.json")
                exo_daemon.SCAN_PROGRESS_JSON = os.path.join(tmp_w, "scan_progress.json")
                exo_daemon.WORKER_TELEMETRY_LOG = os.path.join(tmp_w, "worker_telemetry.log")
                exo_daemon.LOG_FILE = os.path.join(tmp_w, "exo_worker.log")

                with open(exo_daemon.STATE_JSON, "w", encoding="utf-8") as fs:
                    json.dump(
                        {
                            "status": "running",
                            "pid": 999999,
                            "current_target": "TIC_STALE_GHOST",
                            "mode": "faint"
                        },
                        fs
                    )

                rec_st = exo_daemon._reconcile_worker_state()
                self.assertEqual(rec_st["status"], "idle")
                self.assertIsNone(rec_st["pid"])
                self.assertEqual(rec_st["current_target"], "none")
                self.assertFalse(rec_st["worker_alive"])

                with open(exo_daemon.STATE_JSON, "r", encoding="utf-8") as fs_chk:
                    saved_after = json.load(fs_chk)
                self.assertEqual(saved_after["status"], "idle")
                self.assertIsNone(saved_after["pid"])

                with open(exo_daemon.WORKER_TELEMETRY_LOG, "r", encoding="utf-8") as ft:
                    telem_txt = ft.read()
                self.assertIn("Warning: Worker process exited unexpectedly; state reset to idle.", telem_txt)

                # Test /api/status worker_alive=True for live PID and POST /api/scan start_new_session=True
                with open(exo_daemon.STATE_JSON, "w", encoding="utf-8") as fs_live:
                    json.dump({"status": "running", "pid": os.getpid(), "current_target": "TIC_LIVE", "mode": "faint"}, fs_live)

                with patch.object(catalog_index, "fetch_text_with_doh", return_value=""):
                    catalog_index.discover_live_catalog_options(exo_daemon.CATALOG_CACHE_FILE, force_refresh=True, ttl_hours=6)

                httpd = http.server.HTTPServer(("127.0.0.1", 0), exo_daemon.ExoHandler)
                port = httpd.server_address[1]
                th = threading.Thread(target=httpd.serve_forever, daemon=True)
                th.start()
                base = "http://127.0.0.1:" + str(port)
                try:
                    live_resp = json.loads(urllib.request.urlopen(base + "/api/status", timeout=5).read().decode("utf-8"))
                    self.assertTrue(live_resp["worker_alive"])
                    self.assertEqual(live_resp["status"], "running")

                    # Switch to dead PID and check /api/status watchdog auto-recovery + POST /api/scan start_new_session=True
                    with open(exo_daemon.STATE_JSON, "w", encoding="utf-8") as fs_dead2:
                        json.dump({"status": "running", "pid": 999999, "current_target": "TIC_DEAD2", "mode": "faint"}, fs_dead2)
                    dead_resp = json.loads(urllib.request.urlopen(base + "/api/status", timeout=5).read().decode("utf-8"))
                    self.assertFalse(dead_resp["worker_alive"])
                    self.assertEqual(dead_resp["status"], "idle")

                    app_js_resp = urllib.request.urlopen(base + "/app.js", timeout=5)
                    self.assertEqual(app_js_resp.status, 200)
                    self.assertIn("application/javascript", str(app_js_resp.headers.get("Content-Type", "")))

                    req_scan = urllib.request.Request(
                        base + "/api/scan",
                        data=json.dumps({
                            "mode": "ogle", "sector": 2026, "offset": 0, "targets": 1,
                            "order": "reverse", "skip_scanned": False, "offline": True
                        }).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST"
                    )
                    with patch.object(exo_daemon.subprocess, "Popen") as m_popen:
                        scan_resp = urllib.request.urlopen(req_scan, timeout=5)
                        self.assertEqual(scan_resp.status, 200)
                        self.assertTrue(m_popen.call_args[1].get("start_new_session"))
                finally:
                    httpd.shutdown()
                    httpd.server_close()
            finally:
                exo_daemon.STATE_JSON = orig_state
                exo_daemon.CANDIDATES_CSV = orig_csv
                exo_daemon.ECSV_FILE = orig_ecsv
                exo_daemon.CATALOG_CACHE_FILE = orig_cache
                exo_daemon.SCAN_PROGRESS_JSON = orig_prog
                exo_daemon.WORKER_TELEMETRY_LOG = orig_telem
                exo_daemon.LOG_FILE = orig_log

        # 2. Verify web/app.js and web/index.html provide visibilitychange, localStorage persistence, and wakeLock
        app_js_path = os.path.join(config.WEB_DIR, "app.js")
        self.assertTrue(os.path.exists(app_js_path))
        with open(app_js_path, "r", encoding="utf-8") as f_app:
            app_js_src = f_app.read()
        self.assertIn("visibilitychange", app_js_src)
        self.assertIn("localStorage", app_js_src)
        self.assertIn("scan-skip-scanned", app_js_src)
        self.assertIn("scan-offset", app_js_src)
        self.assertIn("wakeLock", app_js_src)
        self.assertIn("fetchStatus", app_js_src)
        self.assertIn("fetchLog", app_js_src)
        self.assertIn("fetchCandidates", app_js_src)

        with open(config.INDEX_HTML, "r", encoding="utf-8") as f_idx:
            idx_src = f_idx.read()
        self.assertIn('<script src="/app.js"></script>', idx_src)

        # 3. Verify skip_scanned=False re-scans TIC_2055742320 from CSV/ECSV and skips only same-run 1.5" neighbor TIC_2055742319
        with tempfile.TemporaryDirectory() as tmp_s:
            out_s = exo_worker.build_output_paths(tmp_s)
            ra_base = 120.0
            dec_base = -30.0
            d_dec_1p5 = 1.5 / 3600.0
            t_s, f_s = exo_worker.generate_simulated_star(3.10, 1.20, 0.015, 0.11, 0.0005)
            e_s = np.full_like(f_s, 0.0005)

            # Seed existing candidate TIC_2055742320 in candidates.csv and ECSV before skip_scanned=False run
            pre_meta = {"ra": ra_base, "dec": dec_base, "teff": 5200.0, "rstar": 0.9, "sector": 55, "ticid": 2055742320, "hlsp_source": "QLP"}
            exo_worker.evaluate_transit_signal(
                "TIC_2055742320", pre_meta, np.copy(t_s), np.copy(f_s), np.copy(e_s),
                out_s, primary_mask_list=None, scan_mode="faint", offline=True, hlsp_source="QLP"
            )

            # Reset log cleanly so we inspect only the skip_scanned=False batch logs
            with open(out_s["log_file"], "w", encoding="utf-8") as f_rst:
                f_rst.write("")

            # Test manifest slice returns TIC_2055742320 first and blended neighbor TIC_2055742319 second plus a failed URL
            fake_sh = (
                "curl -s -L -o hlsp_qlp_tess_ffi_s0055-0000002055742320_tess_v01_llc.fits https://mast.stsci.edu/hlsp_qlp_2055742320.fits\n"
                "curl -s -L -o hlsp_qlp_tess_ffi_s0055-0000002055742319_tess_v01_llc.fits https://mast.stsci.edu/hlsp_qlp_2055742319.fits\n"
                "curl -s -L -o hlsp_qlp_tess_ffi_s0055-0000002055749999_tess_v01_llc.fits https://mast.stsci.edu/hlsp_qlp_2055749999.fits\n"
            )

            class FakeStream(io.BytesIO):
                def __init__(self, idx):
                    super().__init__(b"SIMPLE")
                    self.idx = idx

            def fake_ram_fetch(u):
                if "2055742320" in u:
                    return FakeStream(1), ""
                if "2055742319" in u:
                    return FakeStream(2), ""
                return None, "rc=28, http=0"

            def fake_parse(st_obj):
                if st_obj.idx == 1:
                    m_obj = {"ra": ra_base, "dec": dec_base, "teff": 5200.0, "rstar": 0.9, "sector": 55, "ticid": 2055742320, "hlsp_source": "QLP"}
                else:
                    m_obj = {"ra": ra_base, "dec": dec_base + d_dec_1p5, "teff": 5200.0, "rstar": 0.9, "sector": 55, "ticid": 2055742319, "hlsp_source": "QLP"}
                return np.copy(t_s), np.copy(f_s), np.copy(e_s), m_obj

            class FakeProcHtml:
                def __init__(self, out_val):
                    self.returncode = 0
                    self.stdout = out_val
                    self.stderr = "HTTP/2 200\r\n"

            with patch.object(data_fetch, "run_curl_with_dns_fallback", return_value=FakeProcHtml(fake_sh)), \
                 patch.object(data_fetch, "check_nasa_tap_novelty", return_value=True), \
                 patch.object(data_fetch, "fetch_fits_to_ram_with_status", side_effect=fake_ram_fetch), \
                 patch.object(data_fetch, "parse_hlsp_lightcurve", side_effect=fake_parse):
                exo_worker.scan_faint_hlsp_targets(
                    55,
                    0,
                    3,
                    "",
                    False,
                    out_s,
                    dataset_url="https://archive.stsci.edu/hlsp/qlp/s0055.sh",
                    order="forward",
                    skip_targets={"TIC_2055742320"},
                    skip_scanned=False
                )

            with open(out_s["log_file"], "r", encoding="utf-8") as fl_s:
                batch_log = fl_s.read()
            self.assertIn("Queued 3 fresh targets (skip_scanned=False, offset=0).", batch_log)
            self.assertNotIn("already-scanned targets", batch_log)
            self.assertIn("Streaming QLP URL: https://mast.stsci.edu/hlsp_qlp_2055742320.fits", batch_log)
            self.assertIn("Skipped blended TESS pixel duplicate (current run): TIC_2055742319", batch_log)
            self.assertIn("Fetch failed (rc=28, http=0) for TIC_2055749999", batch_log)

    def test_ipv4_resilient_fetch_nasa_tap_toi_and_worker_timeout_stop(self):
        """Verify IPv4-only transport, NASA TAP primary TOI loading, local cache rule, and 3-timeout stop."""
        import json
        import tempfile
        import time
        from unittest.mock import patch
        from xworlds import catalog_index

        # 1. Verify no IPv6 DoH URLs or -6 remain in transport, catalog, daemon, or state.json
        for f_rel in (
            os.path.join("xworlds", "data_fetch.py"),
            os.path.join("xworlds", "catalog_index.py"),
            os.path.join("server", "exo_daemon.py"),
        ):
            with open(os.path.join(BASE_DIR, f_rel), "r", encoding="utf-8") as f_src:
                src_txt = f_src.read()
            self.assertNotIn("2001:4860", src_txt, f_rel)
            self.assertNotIn("2606:4700", src_txt, f_rel)
            self.assertNotIn('"-6"', src_txt, f_rel)
            self.assertNotIn("'-6'", src_txt, f_rel)

        with open(os.path.join(BASE_DIR, "data", "state.json"), "r", encoding="utf-8") as fst:
            live_state_txt = fst.read()
        self.assertNotIn("2001:4860", live_state_txt)
        self.assertNotIn("2606:4700", live_state_txt)

        # 2. Verify fetch_url_resilient passes -4 -L, fails over on rc=28, saves doh_url, and logs route once
        class FakeProc:
            def __init__(self, rc, out_val, err_val=b""):
                self.returncode = rc
                self.stdout = out_val
                self.stderr = err_val

        orig_active = getattr(data_fetch, "_ACTIVE_DOH_URL", "")
        orig_log = getattr(data_fetch, "_TELEMETRY_LOG_PATH", "")
        orig_state = getattr(data_fetch, "_STATE_JSON_PATH", "")
        orig_persist = getattr(data_fetch, "_PERSIST_DOH_ENABLED", False)
        orig_toi_cache = getattr(data_fetch, "TOI_CACHE_FILE", "")

        with tempfile.TemporaryDirectory() as tmp_d:
            st_p = os.path.join(tmp_d, "state.json")
            log_p = os.path.join(tmp_d, "pipeline.log")
            cache_p = os.path.join(tmp_d, "toi_cache.csv")
            with open(st_p, "w", encoding="utf-8") as fs:
                json.dump({"status": "idle", "doh_url": "https://[2001:4860:4860::8888]/dns-query"}, fs)

            try:
                data_fetch.set_state_json_path(st_p)
                data_fetch.set_telemetry_log_path(log_p)
                data_fetch.TOI_CACHE_FILE = cache_p
                data_fetch._ACTIVE_DOH_URL = ""
                if hasattr(data_fetch, "reset_network_route_log"):
                    data_fetch.reset_network_route_log()

                # Reject stale IPv6 doh_url from state.json
                self.assertEqual(data_fetch.get_persisted_doh_url(st_p), "")

                seen_cmds = []

                def fake_ipv4_failover(cmd, **kwargs):
                    seen_cmds.append(list(cmd))
                    if "--doh-url" in cmd:
                        doh_val = cmd[cmd.index("--doh-url") + 1]
                        if doh_val == "https://8.8.8.8/dns-query":
                            return FakeProc(28, b"", b"curl: (28) timeout")
                        if doh_val == "https://1.1.1.1/dns-query":
                            return FakeProc(0, b"ok-cf", b"HTTP/2 200\r\n")
                    return FakeProc(28, b"", b"curl: (28) timeout")

                with patch.object(data_fetch.subprocess, "run", side_effect=fake_ipv4_failover):
                    r1 = data_fetch.fetch_url_resilient(
                        "https://exoplanetarchive.ipac.caltech.edu/TAP/sync",
                        connect_timeout=6,
                        max_time=15,
                    )
                    r2 = data_fetch.fetch_url_resilient(
                        "https://mast.stsci.edu/api/v0.1/invoke",
                        connect_timeout=5,
                        max_time=8,
                        head_only=True,
                    )

                self.assertTrue(r1["ok"])
                self.assertEqual(r1["doh_url"], "https://1.1.1.1/dns-query")
                self.assertTrue(r2["ok"])
                self.assertEqual(len(seen_cmds), 4)
                for cmd_item in seen_cmds:
                    self.assertIn("-4", cmd_item)
                    self.assertIn("-L", cmd_item)
                    self.assertNotIn("-6", cmd_item)
                self.assertNotIn("--doh-url", seen_cmds[0])
                self.assertIn("https://8.8.8.8/dns-query", seen_cmds[1])
                self.assertIn("https://1.1.1.1/dns-query", seen_cmds[2])
                self.assertIn("https://1.1.1.1/dns-query", seen_cmds[3])

                with open(st_p, "r", encoding="utf-8") as fs_chk:
                    saved_st = json.load(fs_chk)
                self.assertEqual(saved_st["doh_url"], "https://1.1.1.1/dns-query")

                with open(log_p, "r", encoding="utf-8") as fl_chk:
                    route_log = fl_chk.read()
                self.assertEqual(route_log.count("Network route selected:"), 1)

                # 3. Verify fetch_toi_catalog queries NASA TAP first, writes cache, falls back to cache >=20, no 3 TIC fallback
                tap_rows = ["tid,toi,pl_orbper,pl_tranmid,pl_trandurh,pl_trandep,tfopwg_disp,ra,dec,st_teff,st_rad"]
                for idx in range(25):
                    tap_rows.append(
                        f"{300000 + idx},\"{900 + idx}.01\",4.5,2459500.5,3.0,1500.0,\"PC\",120.5,-45.5,5700.0,1.0"
                    )
                tap_csv = "\n".join(tap_rows) + "\n"
                called_urls = []

                def fake_tap_primary(url, **kwargs):
                    called_urls.append(url)
                    if "exoplanetarchive.ipac.caltech.edu/TAP/sync" in url:
                        return {
                            "ok": True, "rc": 0, "http_code": 200, "text": tap_csv,
                            "bytes": tap_csv.encode("utf-8"), "headers": "HTTP/2 200",
                            "route": "System IPv4", "doh_url": "", "error": ""
                        }
                    raise AssertionError("ExoFOP must not be queried when NASA TAP succeeds: " + url)

                with patch.object(data_fetch, "fetch_url_resilient", side_effect=fake_tap_primary):
                    tap_list = data_fetch.fetch_toi_catalog(limit=10, offline=False, cache_path=cache_p)
                self.assertEqual(len(tap_list), 10)
                self.assertEqual(tap_list[0]["tic_id"], "TIC_300000")
                self.assertAlmostEqual(tap_list[0]["period"], 4.5, places=4)
                self.assertAlmostEqual(tap_list[0]["duration"], 3.0 / 24.0, places=4)
                self.assertTrue(os.path.exists(cache_p))
                self.assertTrue(any("exoplanetarchive.ipac.caltech.edu/TAP/sync" in u for u in called_urls))

                # Expire cache (>24h) and fail both NASA TAP & ExoFOP -> load cache (>=20 rows)
                old_ts = time.time() - (26 * 3600)
                os.utime(cache_p, (old_ts, old_ts))
                called_urls_fail = []

                def fake_both_fail(url, **kwargs):
                    called_urls_fail.append(url)
                    return {
                        "ok": False, "rc": 28, "http_code": 0, "text": "",
                        "bytes": b"", "headers": "", "route": "", "doh_url": "",
                        "error": "rc=28, http=0"
                    }

                with patch.object(data_fetch, "fetch_url_resilient", side_effect=fake_both_fail):
                    cached_fb = data_fetch.fetch_toi_catalog(limit=15, offline=False, cache_path=cache_p)
                self.assertEqual(len(cached_fb), 15)
                self.assertTrue(any("exoplanetarchive.ipac.caltech.edu/TAP/sync" in u for u in called_urls_fail))
                self.assertTrue(any("exofop.ipac.caltech.edu/tess/download_toi.php" in u for u in called_urls_fail))
                with open(log_p, "r", encoding="utf-8") as fl_c:
                    self.assertIn("TOI catalog loaded from local cache", fl_c.read())

                # Too-small cache (<20 rows) + live fail + offline=False -> empty [], NO 3 hardcoded TICs
                small_csv = "\n".join(tap_rows[:6]) + "\n"
                with open(cache_p, "w", encoding="utf-8") as f_sm:
                    f_sm.write(small_csv)
                os.utime(cache_p, (old_ts, old_ts))
                with patch.object(data_fetch, "fetch_url_resilient", side_effect=fake_both_fail):
                    empty_live = data_fetch.fetch_toi_catalog(limit=10, offline=False, cache_path=cache_p)
                self.assertEqual(empty_live, [])
                with open(log_p, "r", encoding="utf-8") as fl_e:
                    self.assertIn("Error: Live TOI catalogs unreachable; scan stopped without fallback.", fl_e.read())
            finally:
                data_fetch._ACTIVE_DOH_URL = orig_active
                data_fetch.set_telemetry_log_path(orig_log)
                data_fetch.set_state_json_path(orig_state if orig_state else "")
                data_fetch._PERSIST_DOH_ENABLED = orig_persist
                data_fetch.TOI_CACHE_FILE = orig_toi_cache

        # 4. Verify exo_worker pre-flight probe and fast stop after 3 consecutive rc=28, http=0 failures
        with tempfile.TemporaryDirectory() as tmp_w:
            out_w = exo_worker.build_output_paths(tmp_w)
            five_tois = []
            for k in range(5):
                five_tois.append({
                    "tic_id": "TIC_" + str(800001 + k),
                    "tid": 800001 + k,
                    "toi": str(700 + k) + ".01",
                    "period": 5.0,
                    "epoch": 1500.0,
                    "duration": 0.1,
                    "depth": 0.001,
                    "ra": 120.0 + k,
                    "dec": -30.0,
                    "source": "nasa_tap"
                })
            probe_calls = []

            def fake_preflight_and_timeout(url, **kwargs):
                probe_calls.append((url, kwargs))
                if "api/v0.1/invoke" in url:
                    return {
                        "ok": False, "rc": 0, "http_code": 404, "text": "",
                        "bytes": b"", "headers": "HTTP/2 404", "route": "System IPv4",
                        "doh_url": "", "error": "rc=0, http=404"
                    }
                return {
                    "ok": False, "rc": 28, "http_code": 0, "text": "",
                    "bytes": b"", "headers": "", "route": "", "doh_url": "",
                    "error": "rc=28, http=0"
                }

            with patch.object(data_fetch, "fetch_url_resilient", side_effect=fake_preflight_and_timeout), \
                 patch.object(data_fetch, "fetch_toi_targets_for_dataset", return_value=five_tois):
                exo_worker.run_live_preflight_probe("sibling", out_w["log_file"], offline=False)
                n_res = exo_worker.scan_toi_siblings(5, "", False, out_w)

            self.assertEqual(n_res, 0)
            self.assertEqual(probe_calls[0][0], "https://mast.stsci.edu/api/v0.1/invoke")
            self.assertEqual(probe_calls[0][1].get("connect_timeout"), 5)
            self.assertEqual(probe_calls[0][1].get("max_time"), 8)
            # 1 preflight + 3 target CAOM lookups before fast stop (targets 4 and 5 never queried)
            self.assertEqual(len(probe_calls), 4)
            with open(out_w["log_file"], "r", encoding="utf-8") as fl_w:
                w_txt = fl_w.read()
            self.assertIn("Error: Network unreachable (3 consecutive timeouts); stopping scan.", w_txt)

            # Verify OGLE preflight probes ogle.astrouw.edu.pl
            ogle_probe_calls = []

            def fake_ogle_probe(url, **kwargs):
                ogle_probe_calls.append((url, kwargs))
                return {
                    "ok": True, "rc": 0, "http_code": 200, "text": "",
                    "bytes": b"", "headers": "HTTP/1.1 200 OK", "route": "System IPv4",
                    "doh_url": "", "error": ""
                }

            with patch.object(data_fetch, "fetch_url_resilient", side_effect=fake_ogle_probe):
                ogle_ok = exo_worker.run_live_preflight_probe("ogle", out_w["log_file"], offline=False)
            self.assertTrue(ogle_ok)
            self.assertEqual(ogle_probe_calls[0][0], "https://ogle.astrouw.edu.pl/ogle4/ews/ews.html")
            self.assertEqual(ogle_probe_calls[0][1].get("connect_timeout"), 5)
            self.assertEqual(ogle_probe_calls[0][1].get("max_time"), 8)

    def test_offset_storage_sync_and_test_log_toi_cache_isolation(self):
        """Verify applySavedOffsetForSelection persists offset and tests stay isolated from data files."""
        import re
        import tempfile
        from unittest.mock import patch

        # 1. Verify web/index.html calls saveScanFormToStorage() inside applySavedOffsetForSelection()
        with open(config.INDEX_HTML, "r", encoding="utf-8") as f_idx:
            html_src = f_idx.read()
        fn_start = html_src.find("function applySavedOffsetForSelection()")
        fn_end = html_src.find("function renderSyncStatusBanner", fn_start)
        self.assertGreaterEqual(fn_start, 0)
        self.assertGreater(fn_end, fn_start)
        fn_body = html_src[fn_start:fn_end]
        self.assertIn("saveScanFormToStorage()", fn_body)

        # Verify web/app.js exposes window.saveScanFormToStorage before loadCatalogOptions or runPollCycle
        app_js_path = os.path.join(config.WEB_DIR, "app.js")
        with open(app_js_path, "r", encoding="utf-8") as f_app:
            app_src = f_app.read()
        expose_pos = app_src.find("window.saveScanFormToStorage")
        load_pos = app_src.find("loadCatalogOptions(")
        poll_pos = app_src.find("runPollCycle(")
        self.assertGreaterEqual(expose_pos, 0)
        self.assertGreater(load_pos, expose_pos)
        self.assertGreater(poll_pos, expose_pos)

        # Verify runtime JS execution persists updated offset into localStorage
        import json
        import shutil
        import subprocess
        node_bin = shutil.which("node")
        if node_bin:
            script_start = html_src.find("<script>") + len("<script>")
            script_end = html_src.find("</script>", script_start)
            inline_js = html_src[script_start:script_end]
            node_driver = (
                "const vm = require('vm');\n"
                "const store = {};\n"
                "const elems = {\n"
                "  'scan-mode': { value: 'sibling', options: [{ value: 'sibling' }], addEventListener: () => {} },\n"
                "  'datasetSelect': { value: 'exofop_all_tois', options: [{ value: 'exofop_all_tois' }], addEventListener: () => {}, appendChild: () => {}, innerHTML: '' },\n"
                "  'scan-offset': { value: '0', addEventListener: () => {} },\n"
                "  'scan-targets': { value: '20', addEventListener: () => {} },\n"
                "  'scan-order': { value: 'reverse', addEventListener: () => {} },\n"
                "  'scan-offline': { checked: false, addEventListener: () => {} },\n"
                "  'scan-skip-scanned': { checked: true, addEventListener: () => {} },\n"
                "  'sync-status': { textContent: '' },\n"
                "  'attached-url': { value: '' }\n"
                "};\n"
                "const ctx = {\n"
                "  window: null,\n"
                "  addEventListener: () => {},\n"
                "  document: { getElementById: (id) => elems[id] || null, addEventListener: () => {}, visibilityState: 'visible', createElement: () => ({}), querySelector: () => null, querySelectorAll: () => [] },\n"
                "  localStorage: { getItem: (k) => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); } },\n"
                "  navigator: {},\n"
                "  fetch: () => new Promise(() => {}),\n"
                "  setInterval: () => 1,\n"
                "  clearInterval: () => {},\n"
                "  console,\n"
                "  Promise,\n"
                "  Number,\n"
                "  String,\n"
                "  Boolean,\n"
                "  Math,\n"
                "  Date,\n"
                "  parseInt,\n"
                "  parseFloat,\n"
                "  isNaN\n"
                "};\n"
                "ctx.window = ctx;\n"
                "vm.createContext(ctx);\n"
                "vm.runInContext(" + json.dumps(inline_js) + ", ctx);\n"
                "vm.runInContext(" + json.dumps(app_src) + ", ctx);\n"
                "ctx.scanProgressMap['sibling|exofop_all_tois|reverse'] = { next_offset: 40 };\n"
                "ctx.applySavedOffsetForSelection();\n"
                "if (String(elems['scan-offset'].value) !== '40') throw new Error('offset not updated');\n"
                "if (store['xworlds_form_scan-offset'] !== '40') throw new Error('offset not saved: ' + store['xworlds_form_scan-offset']);\n"
            )
            node_res = subprocess.run([node_bin, "-e", node_driver], capture_output=True, text=True)
            self.assertEqual(node_res.returncode, 0, node_res.stderr)

        # 2. Verify set_toi_cache_path toggles path and _TELEMETRY_LOG_PATH=None skips config.LOG_FILE
        self.assertTrue(hasattr(data_fetch, "set_toi_cache_path"))
        orig_cfg_log = config.LOG_FILE
        orig_cache = data_fetch.TOI_CACHE_FILE
        orig_log = getattr(data_fetch, "_TELEMETRY_LOG_PATH", None)
        with tempfile.TemporaryDirectory() as tmp_d:
            dummy_cfg_log = os.path.join(tmp_d, "cfg_pipeline.log")
            custom_cache = os.path.join(tmp_d, "custom_toi_cache.csv")
            try:
                config.LOG_FILE = dummy_cfg_log
                data_fetch.set_telemetry_log_path(None)
                self.assertIsNone(getattr(data_fetch, "_TELEMETRY_LOG_PATH", "MISSING"))
                data_fetch._log_telemetry("ISOLATION_CHECK_NO_FALLBACK")
                self.assertFalse(os.path.exists(dummy_cfg_log))

                data_fetch.set_toi_cache_path(custom_cache)
                self.assertEqual(data_fetch._resolve_toi_cache_path(), custom_cache)
                data_fetch.set_toi_cache_path(None)
                self.assertEqual(
                    os.path.abspath(data_fetch._resolve_toi_cache_path()),
                    os.path.abspath(os.path.join(config.DATA_DIR, "toi_cache.csv"))
                )
            finally:
                config.LOG_FILE = orig_cfg_log
                data_fetch.TOI_CACHE_FILE = orig_cache
                data_fetch.set_telemetry_log_path(orig_log)

        # 3. Verify running TOI catalog and TIC_111222 evaluation does not write to data/ files
        real_log_path = os.path.join(BASE_DIR, "data", "pipeline.log")
        real_toi_path = os.path.join(BASE_DIR, "data", "toi_cache.csv")
        before_log = ""
        if os.path.exists(real_log_path):
            with open(real_log_path, "r", encoding="utf-8", errors="replace") as fl_b:
                before_log = fl_b.read()
        before_toi = ""
        if os.path.exists(real_toi_path):
            with open(real_toi_path, "r", encoding="utf-8", errors="replace") as ft_b:
                before_toi = ft_b.read()

        class FakeProcIso:
            def __init__(self, rc, out_val, err_val=b""):
                self.returncode = rc
                self.stdout = out_val
                self.stderr = err_val

        csv_rows = ["tid,toi,pl_orbper,pl_tranmid,pl_trandurh,pl_trandep,tfopwg_disp,ra,dec,st_teff,st_rad"]
        for idx in range(22):
            csv_rows.append(
                f"{111222 + idx},\"{810 + idx}.01\",3.5,2459500.5,2.5,1200.0,\"PC\",120.0,-45.0,5500.0,0.9"
            )
        fake_csv_bytes = ("\n".join(csv_rows) + "\n").encode("utf-8")

        with patch.object(
            data_fetch.subprocess,
            "run",
            return_value=FakeProcIso(0, fake_csv_bytes, b"HTTP/2 200\r\n")
        ):
            data_fetch.fetch_toi_catalog(limit=5, offline=False)

        with patch.object(
            data_fetch.subprocess,
            "run",
            return_value=FakeProcIso(28, b"", b"curl: (28) timeout")
        ):
            t_iso, f_raw_iso = exo_worker.generate_simulated_star(3.52, 1.25, 0.012, 0.12, 0.0015)
            f_iso = f_raw_iso * 25000.0
            e_iso = np.full_like(f_iso, 55.0)
            with tempfile.TemporaryDirectory() as tmp_eval:
                out_iso = exo_worker.build_output_paths(tmp_eval)
                meta_iso = {"ra": 120.0, "dec": -45.0, "teff": 5500.0, "rstar": 0.9, "sector": 55, "ticid": 111222}
                exo_worker.evaluate_transit_signal(
                    "TIC_111222", meta_iso, t_iso, f_iso, e_iso, out_iso, primary_mask_list=None, scan_mode="sector"
                )

        after_log = ""
        if os.path.exists(real_log_path):
            with open(real_log_path, "r", encoding="utf-8", errors="replace") as fl_a:
                after_log = fl_a.read()
        after_toi = ""
        if os.path.exists(real_toi_path):
            with open(real_toi_path, "r", encoding="utf-8", errors="replace") as ft_a:
                after_toi = ft_a.read()

        self.assertEqual(after_log, before_log)
        self.assertEqual(after_toi, before_toi)
        self.assertNotIn("TIC_111222", after_log)
        self.assertNotIn("111222", after_toi)

    def test_daemon_idle_timeout_exits_and_cleans_pid(self):
        """Verify exo_daemon.py exits automatically when idle timeout is reached."""
        import socket
        import subprocess
        import time
        import urllib.request

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()

        with tempfile.TemporaryDirectory() as tmp_d:
            env = dict(os.environ)
            env["EXO_IDLE_TIMEOUT_SEC"] = "2"
            env["EXO_PORT"] = str(port)
            env["EXO_FOREGROUND"] = "1"
            env["EXO_DATA_DIR"] = tmp_d

            daemon_script = os.path.join(config.SERVER_DIR, "exo_daemon.py")
            proc = subprocess.Popen(
                [sys.executable, daemon_script],
                cwd=BASE_DIR,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True
            )
            pid_file = os.path.join(tmp_d, ".exo_daemon.pid")
            log_file = os.path.join(tmp_d, "pipeline.log")
            base_url = "http://127.0.0.1:" + str(port)
            ready = False
            try:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    try:
                        resp = urllib.request.urlopen(base_url + "/api/status", timeout=1)
                        if resp.status == 200:
                            ready = True
                            break
                    except Exception:
                        time.sleep(0.1)

                self.assertTrue(ready, "Daemon failed to become ready on test port.")
                self.assertTrue(os.path.exists(pid_file), "Daemon PID file was not created.")
                with open(pid_file, "r", encoding="utf-8") as fp:
                    self.assertEqual(fp.read().strip(), str(proc.pid))

                exit_code = proc.wait(timeout=12)
                out_text = proc.stdout.read()
                self.assertEqual(exit_code, 0)
                self.assertFalse(os.path.exists(pid_file), "Daemon PID file remained after idle shutdown.")
                log_text = out_text
                if os.path.exists(log_file):
                    with open(log_file, "r", encoding="utf-8", errors="replace") as fl:
                        log_text = log_text + "\n" + fl.read()
                self.assertIn("Idle timeout reached; shutting down exo_daemon.", log_text)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=3)
                if proc.stdout is not None:
                    proc.stdout.close()

    def test_daemon_idle_watchdog_activity_and_active_worker_guard(self):
        """Verify watchdog updates activity on requests and ignores idle exit during active worker scans."""
        import json
        import subprocess
        import threading
        import time
        import urllib.request
        from http.server import HTTPServer

        orig_state = exo_daemon.STATE_JSON
        orig_log = exo_daemon.LOG_FILE
        orig_telem = exo_daemon.WORKER_TELEMETRY_LOG
        orig_local_pid = exo_daemon.LOCAL_PID_DAEMON
        orig_tmp_pid = exo_daemon.PID_DAEMON
        orig_env_timeout = os.environ.get("EXO_IDLE_TIMEOUT_SEC")

        with tempfile.TemporaryDirectory() as tmp_d:
            state_p = os.path.join(tmp_d, "state.json")
            log_p = os.path.join(tmp_d, "pipeline.log")
            telem_p = os.path.join(tmp_d, "worker_telemetry.log")
            local_pid_p = os.path.join(tmp_d, ".exo_daemon.pid")
            tmp_pid_p = os.path.join(tmp_d, "tmp_exo_daemon.pid")
            with open(local_pid_p, "w", encoding="utf-8") as fp:
                fp.write(str(os.getpid()))

            worker_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
            with open(state_p, "w", encoding="utf-8") as fs:
                json.dump({"status": "running", "pid": worker_proc.pid, "current_target": "TIC_GUARD"}, fs)

            exo_daemon.STATE_JSON = state_p
            exo_daemon.LOG_FILE = log_p
            exo_daemon.WORKER_TELEMETRY_LOG = telem_p
            exo_daemon.LOCAL_PID_DAEMON = local_pid_p
            exo_daemon.PID_DAEMON = tmp_pid_p

            httpd = HTTPServer(("127.0.0.1", 0), exo_daemon.ExoHandler)
            port = httpd.server_address[1]
            t_srv = threading.Thread(target=httpd.serve_forever, daemon=True)
            t_srv.start()
            base_url = "http://127.0.0.1:" + str(port)
            stop_evt = None
            try:
                os.environ["EXO_IDLE_TIMEOUT_SEC"] = "0"
                disabled_res = exo_daemon.start_idle_watchdog(httpd)
                self.assertIsNone(disabled_res)

                prev_activity = exo_daemon.LAST_ACTIVITY_TIME
                time.sleep(0.05)
                st_resp = json.loads(urllib.request.urlopen(base_url + "/api/status", timeout=5).read().decode("utf-8"))
                self.assertTrue(st_resp["worker_alive"])
                self.assertGreater(exo_daemon.LAST_ACTIVITY_TIME, prev_activity)

                os.environ["EXO_IDLE_TIMEOUT_SEC"] = "1"
                exo_daemon.LAST_ACTIVITY_TIME = time.monotonic() - 5.0
                stop_evt = exo_daemon.start_idle_watchdog(httpd)
                time.sleep(1.2)
                self.assertTrue(t_srv.is_alive(), "Daemon shut down while worker process was active.")

                worker_proc.terminate()
                worker_proc.wait(timeout=3)
                with open(state_p, "w", encoding="utf-8") as fs_idle:
                    json.dump({"status": "idle", "pid": None, "current_target": "none"}, fs_idle)
                exo_daemon.LAST_ACTIVITY_TIME = time.monotonic() - 5.0

                t_srv.join(timeout=5.0)
                self.assertFalse(t_srv.is_alive(), "Daemon stayed alive after worker ended and idle timeout elapsed.")
                self.assertFalse(os.path.exists(local_pid_p))
            finally:
                if stop_evt is not None:
                    stop_evt.set()
                if worker_proc.poll() is None:
                    worker_proc.terminate()
                    worker_proc.wait(timeout=3)
                if t_srv.is_alive():
                    httpd.shutdown()
                    t_srv.join(timeout=3)
                httpd.server_close()
                exo_daemon.STATE_JSON = orig_state
                exo_daemon.LOG_FILE = orig_log
                exo_daemon.WORKER_TELEMETRY_LOG = orig_telem
                exo_daemon.LOCAL_PID_DAEMON = orig_local_pid
                exo_daemon.PID_DAEMON = orig_tmp_pid
                if orig_env_timeout is None:
                    os.environ.pop("EXO_IDLE_TIMEOUT_SEC", None)
                else:
                    os.environ["EXO_IDLE_TIMEOUT_SEC"] = orig_env_timeout

    def test_post_api_shutdown_terminates_worker_and_stops_server(self):
        """Verify POST /api/shutdown stops active workers, returns 200 JSON, and shuts down server."""
        import json
        import subprocess
        import threading
        import urllib.request
        from http.server import HTTPServer

        orig_state = exo_daemon.STATE_JSON
        orig_log = exo_daemon.LOG_FILE
        orig_telem = exo_daemon.WORKER_TELEMETRY_LOG
        orig_local_pid = exo_daemon.LOCAL_PID_DAEMON
        orig_tmp_pid = exo_daemon.PID_DAEMON
        orig_local_wpid = exo_daemon.LOCAL_PID_WORKER
        orig_tmp_wpid = exo_daemon.PID_WORKER
        orig_procs = list(exo_daemon._ACTIVE_WORKER_PROCS)

        with tempfile.TemporaryDirectory() as tmp_d:
            state_p = os.path.join(tmp_d, "state.json")
            log_p = os.path.join(tmp_d, "pipeline.log")
            telem_p = os.path.join(tmp_d, "worker_telemetry.log")
            local_pid_p = os.path.join(tmp_d, ".exo_daemon.pid")
            tmp_pid_p = os.path.join(tmp_d, "tmp_exo_daemon.pid")
            local_wpid_p = os.path.join(tmp_d, ".exo_worker.pid")
            tmp_wpid_p = os.path.join(tmp_d, "tmp_exo_worker.pid")

            worker_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
            with open(local_wpid_p, "w", encoding="utf-8") as fw:
                fw.write(str(worker_proc.pid))
            with open(local_pid_p, "w", encoding="utf-8") as fd:
                fd.write(str(os.getpid()))
            with open(state_p, "w", encoding="utf-8") as fs:
                json.dump({"status": "running", "pid": worker_proc.pid, "current_target": "TIC_SHUTDOWN"}, fs)

            exo_daemon.STATE_JSON = state_p
            exo_daemon.LOG_FILE = log_p
            exo_daemon.WORKER_TELEMETRY_LOG = telem_p
            exo_daemon.LOCAL_PID_DAEMON = local_pid_p
            exo_daemon.PID_DAEMON = tmp_pid_p
            exo_daemon.LOCAL_PID_WORKER = local_wpid_p
            exo_daemon.PID_WORKER = tmp_wpid_p
            exo_daemon._ACTIVE_WORKER_PROCS.append(worker_proc)

            httpd = HTTPServer(("127.0.0.1", 0), exo_daemon.ExoHandler)
            port = httpd.server_address[1]
            t_srv = threading.Thread(target=httpd.serve_forever, daemon=True)
            t_srv.start()
            base_url = "http://127.0.0.1:" + str(port)
            try:
                req = urllib.request.Request(base_url + "/api/shutdown", data=b"", method="POST")
                resp = urllib.request.urlopen(req, timeout=5)
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body, {"status": "shutting_down"})

                rc = worker_proc.wait(timeout=5)
                self.assertIsNotNone(rc)
                self.assertFalse(os.path.exists(local_wpid_p))

                with open(state_p, "r", encoding="utf-8") as fs_after:
                    saved = json.load(fs_after)
                self.assertEqual(saved["status"], "idle")
                self.assertIsNone(saved["pid"])

                t_srv.join(timeout=5.0)
                self.assertFalse(t_srv.is_alive(), "Server did not shut down after POST /api/shutdown.")
                self.assertFalse(os.path.exists(local_pid_p))
            finally:
                if worker_proc.poll() is None:
                    worker_proc.terminate()
                    worker_proc.wait(timeout=3)
                if t_srv.is_alive():
                    httpd.shutdown()
                    t_srv.join(timeout=3)
                httpd.server_close()
                exo_daemon._ACTIVE_WORKER_PROCS[:] = orig_procs
                exo_daemon.STATE_JSON = orig_state
                exo_daemon.LOG_FILE = orig_log
                exo_daemon.WORKER_TELEMETRY_LOG = orig_telem
                exo_daemon.LOCAL_PID_DAEMON = orig_local_pid
                exo_daemon.PID_DAEMON = orig_tmp_pid
                exo_daemon.LOCAL_PID_WORKER = orig_local_wpid
                exo_daemon.PID_WORKER = orig_tmp_wpid

    def test_watchdog_shuts_down_when_base_dir_vanishes(self):
        """Verify orphaned daemon exits when BASE_DIR disappears even while activity stays fresh."""
        import threading
        import time
        from http.server import HTTPServer

        orig_base = exo_daemon.BASE_DIR
        orig_state = exo_daemon.STATE_JSON
        orig_log = exo_daemon.LOG_FILE
        orig_telem = exo_daemon.WORKER_TELEMETRY_LOG
        orig_local_pid = exo_daemon.LOCAL_PID_DAEMON
        orig_tmp_pid = exo_daemon.PID_DAEMON
        orig_env_timeout = os.environ.get("EXO_IDLE_TIMEOUT_SEC")

        with tempfile.TemporaryDirectory() as tmp_d:
            vanishing_base = os.path.join(tmp_d, "mounted_repo")
            os.makedirs(vanishing_base, exist_ok=True)
            local_pid_p = os.path.join(tmp_d, ".exo_daemon.pid")
            tmp_pid_p = os.path.join(tmp_d, "tmp_exo_daemon.pid")
            log_p = os.path.join(tmp_d, "pipeline.log")
            telem_p = os.path.join(tmp_d, "worker_telemetry.log")
            with open(local_pid_p, "w", encoding="utf-8") as fp:
                fp.write(str(os.getpid()))

            exo_daemon.BASE_DIR = vanishing_base
            exo_daemon.STATE_JSON = os.path.join(tmp_d, "state.json")
            exo_daemon.LOG_FILE = log_p
            exo_daemon.WORKER_TELEMETRY_LOG = telem_p
            exo_daemon.LOCAL_PID_DAEMON = local_pid_p
            exo_daemon.PID_DAEMON = tmp_pid_p
            os.environ["EXO_IDLE_TIMEOUT_SEC"] = "1"
            exo_daemon.LAST_ACTIVITY_TIME = time.monotonic() + 300.0

            httpd = HTTPServer(("127.0.0.1", 0), exo_daemon.ExoHandler)
            t_srv = threading.Thread(target=httpd.serve_forever, daemon=True)
            t_srv.start()
            stop_evt = None
            try:
                stop_evt = exo_daemon.start_idle_watchdog(httpd)
                self.assertIsNotNone(stop_evt)
                os.rmdir(vanishing_base)
                t_srv.join(timeout=4.0)
                self.assertFalse(t_srv.is_alive(), "Orphaned daemon did not shut down after BASE_DIR vanished.")
                self.assertFalse(os.path.exists(local_pid_p))
                with open(telem_p, "r", encoding="utf-8") as ft:
                    self.assertIn("Project directory vanished; shutting down orphaned exo_daemon.", ft.read())
            finally:
                if stop_evt is not None:
                    stop_evt.set()
                if t_srv.is_alive():
                    httpd.shutdown()
                    t_srv.join(timeout=3)
                httpd.server_close()
                exo_daemon.BASE_DIR = orig_base
                exo_daemon.STATE_JSON = orig_state
                exo_daemon.LOG_FILE = orig_log
                exo_daemon.WORKER_TELEMETRY_LOG = orig_telem
                exo_daemon.LOCAL_PID_DAEMON = orig_local_pid
                exo_daemon.PID_DAEMON = orig_tmp_pid
                if orig_env_timeout is None:
                    os.environ.pop("EXO_IDLE_TIMEOUT_SEC", None)
                else:
                    os.environ["EXO_IDLE_TIMEOUT_SEC"] = orig_env_timeout

    def test_daemon_static_route_confinement_and_scripts_audit(self):
        """Verify static routes, path traversal protection, and lifecycle script checks."""
        import threading
        import urllib.error
        import urllib.request
        from http.server import HTTPServer

        httpd = HTTPServer(("127.0.0.1", 0), exo_daemon.ExoHandler)
        port = httpd.server_address[1]
        t_srv = threading.Thread(target=httpd.serve_forever, daemon=True)
        t_srv.start()
        base = "http://127.0.0.1:" + str(port)
        try:
            for path_item, min_len in (("/", 40000), ("/index.html", 40000), ("/app.js", 1000), ("/sw.js", 500)):
                resp = urllib.request.urlopen(base + path_item, timeout=5)
                self.assertEqual(resp.status, 200)
                body = resp.read()
                self.assertGreater(len(body), min_len, path_item)

            with self.assertRaises(urllib.error.HTTPError) as ctx_trav:
                urllib.request.urlopen(base + "/../../etc/passwd", timeout=5)
            self.assertEqual(ctx_trav.exception.code, 404)
        finally:
            httpd.shutdown()
            httpd.server_close()

        with open(os.path.join(BASE_DIR, "run_exo.sh"), "r", encoding="utf-8") as fr:
            run_txt = fr.read()
        self.assertIn("--foreground", run_txt)
        self.assertIn("stop_exo.sh", run_txt)

        with open(os.path.join(BASE_DIR, "start_exo.sh"), "r", encoding="utf-8") as fs:
            start_txt = fs.read()
        self.assertIn("size_download", start_txt)
        self.assertIn("1024", start_txt)
        self.assertIn("stop_exo.sh", start_txt)

        with open(os.path.join(BASE_DIR, "stop_exo.sh"), "r", encoding="utf-8") as fst:
            stop_txt = fst.read()
        self.assertIn("/tmp/exo_daemon.pid", stop_txt)
        self.assertIn("/tmp/exo_worker.pid", stop_txt)
        self.assertIn(".exo_worker.pid", stop_txt)
        self.assertNotIn('"/workspace/swift-curie/data/.exo_daemon.pid"', stop_txt)

    def test_frontend_idle_polling_microlensing_and_sw_guard(self):
        """Verify idle log polling, microlensing offline toggle without breaking OGLE, and sw.js guard."""
        import json
        import shutil
        import subprocess

        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("node runtime unavailable")

        with open(config.INDEX_HTML, "r", encoding="utf-8") as fh:
            html_src = fh.read()
        with open(os.path.join(config.WEB_DIR, "app.js"), "r", encoding="utf-8") as fa:
            app_src = fa.read()
        with open(os.path.join(config.WEB_DIR, "sw.js"), "r", encoding="utf-8") as fsw:
            sw_src = fsw.read()

        script_start = html_src.find("<script>") + len("<script>")
        script_end = html_src.find("</script>", script_start)
        inline_js = html_src[script_start:script_end]

        node_script = (
            "const vm = require('vm');\n"
            "(async () => {\n"
            "  const store = {};\n"
            "  function makeEl(init) {\n"
            "    const listeners = {};\n"
            "    return Object.assign({\n"
            "      value: '', checked: false, textContent: '', innerHTML: '', scrollTop: 0, scrollHeight: 100,\n"
            "      disabled: false, className: '', options: [], appendChild: () => {},\n"
            "      addEventListener: (ev, fn) => { (listeners[ev] = listeners[ev] || []).push(fn); },\n"
            "      trigger: (ev) => { (listeners[ev] || []).forEach(fn => fn({ target: this })); }\n"
            "    }, init || {});\n"
            "  }\n"
            "  const elems = {\n"
            "    'scan-mode': makeEl({ value: 'sibling', options: [{ value: 'sibling' }, { value: 'ogle' }, { value: 'microlensing' }] }),\n"
            "    'datasetSelect': makeEl({ value: 'exofop_all_tois', options: [{ value: 'exofop_all_tois' }] }),\n"
            "    'scan-offset': makeEl({ value: '0' }),\n"
            "    'scan-targets': makeEl({ value: '15' }),\n"
            "    'scan-order': makeEl({ value: 'reverse' }),\n"
            "    'scan-offline': makeEl({ checked: false }),\n"
            "    'scan-skip-scanned': makeEl({ checked: true }),\n"
            "    'custom-url': makeEl({ value: '' }),\n"
            "    'run-scan-btn': makeEl({}),\n"
            "    'worker-log': makeEl({}),\n"
            "    'status-badge': makeEl({}),\n"
            "    'status-detail': makeEl({}),\n"
            "    'active-mast-url': makeEl({}),\n"
            "    'cand-count': makeEl({}),\n"
            "    'cards-container': makeEl({}),\n"
            "    'sync-status': makeEl({}),\n"
            "    'attached-url': makeEl({})\n"
            "  };\n"
            "  let pollFn = null;\n"
            "  let currentStatus = 'idle';\n"
            "  let fetchCounts = {};\n"
            "  let lastScanBody = null;\n"
            "  const resetCounts = () => { fetchCounts = {}; };\n"
            "  const flush = () => new Promise(r => setTimeout(r, 15));\n"
            "  const ctx = {\n"
            "    window: null, addEventListener: () => {},\n"
            "    document: {\n"
            "      getElementById: (id) => elems[id] || null,\n"
            "      addEventListener: () => {}, visibilityState: 'visible',\n"
            "      createElement: () => makeEl({}), querySelector: () => null, querySelectorAll: () => []\n"
            "    },\n"
            "    localStorage: { getItem: (k) => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); } },\n"
            "    navigator: {}, alert: () => {},\n"
            "    setInterval: (fn) => { pollFn = fn; return 1; }, clearInterval: () => {}, setTimeout,\n"
            "    fetch: (url, opts) => {\n"
            "      fetchCounts[url] = (fetchCounts[url] || 0) + 1;\n"
            "      if (url === '/api/scan' && opts && opts.body) { lastScanBody = JSON.parse(opts.body); return Promise.resolve({ ok: true, status: 200, text: () => Promise.resolve('OK') }); }\n"
            "      if (url === '/api/status') { return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ status: currentStatus, active_url: '' }) }); }\n"
            "      if (url === '/api/logs') { return Promise.resolve({ ok: true, status: 200, text: () => Promise.resolve('log line') }); }\n"
            "      if (url === '/api/candidates_json' || url === '/api/catalog') { return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve([]) }); }\n"
            "      return Promise.resolve({ ok: true, status: 200, text: () => Promise.resolve(''), json: () => Promise.resolve({}) });\n"
            "    },\n"
            "    console, Promise, Number, String, Boolean, Math, Date, JSON, parseInt, parseFloat, isNaN, Error\n"
            "  };\n"
            "  ctx.window = ctx;\n"
            "  vm.createContext(ctx);\n"
            "  vm.runInContext(" + json.dumps(inline_js) + ", ctx);\n"
            "  vm.runInContext(" + json.dumps(app_src) + ", ctx);\n"
            "  await flush();\n"
            "  if ((fetchCounts['/api/logs'] || 0) !== 1) throw new Error('expected initial log fetch');\n"
            "  if ((fetchCounts['/api/candidates_json'] || 0) !== 1) throw new Error('expected initial candidates fetch');\n"
            "  resetCounts();\n"
            "  pollFn(); pollFn(); await flush();\n"
            "  if ((fetchCounts['/api/status'] || 0) !== 2) throw new Error('expected 2 idle status polls');\n"
            "  if ((fetchCounts['/api/logs'] || 0) !== 0) throw new Error('idle poll must skip /api/logs');\n"
            "  if ((fetchCounts['/api/candidates_json'] || 0) !== 0) throw new Error('idle poll must skip /api/candidates_json');\n"
            "  resetCounts();\n"
            "  currentStatus = 'running';\n"
            "  pollFn(); await flush();\n"
            "  if ((fetchCounts['/api/logs'] || 0) < 1 || (fetchCounts['/api/candidates_json'] || 0) < 1) throw new Error('transition to running must fetch logs and candidates');\n"
            "  resetCounts();\n"
            "  pollFn(); await flush();\n"
            "  if ((fetchCounts['/api/logs'] || 0) !== 1 || (fetchCounts['/api/candidates_json'] || 0) !== 1) throw new Error('active poll must fetch logs and candidates');\n"
            "  resetCounts();\n"
            "  currentStatus = 'idle';\n"
            "  pollFn(); await flush();\n"
            "  if ((fetchCounts['/api/logs'] || 0) < 1 || (fetchCounts['/api/candidates_json'] || 0) < 1) throw new Error('transition to idle must fetch logs and candidates');\n"
            "  resetCounts();\n"
            "  pollFn(); await flush();\n"
            "  if ((fetchCounts['/api/logs'] || 0) !== 0 || (fetchCounts['/api/candidates_json'] || 0) !== 0) throw new Error('back to idle must stop log/candidate polling');\n"
            "  elems['scan-mode'].value = 'microlensing'; elems['scan-mode'].trigger('change');\n"
            "  elems['scan-offline'].checked = false;\n"
            "  ctx.launchScan(); await flush();\n"
            "  if (!lastScanBody || lastScanBody.mode !== 'microlensing' || lastScanBody.offline !== true) throw new Error('microlensing must force offline=true');\n"
            "  if (elems['scan-offline'].checked !== true || store['xworlds_form_scan-offline'] !== 'true') throw new Error('microlensing must check and persist #scan-offline');\n"
            "  elems['scan-mode'].value = 'ogle'; elems['scan-mode'].trigger('change');\n"
            "  if (elems['scan-offline'].checked !== false) throw new Error('switching to ogle must clear auto-checked offline');\n"
            "  ctx.launchScan(); await flush();\n"
            "  if (lastScanBody.mode !== 'ogle' || lastScanBody.offline !== false) throw new Error('live ogle scan must stay offline=false');\n"
            "  elems['scan-offline'].checked = true; elems['scan-offline'].trigger('change');\n"
            "  ctx.launchScan(); await flush();\n"
            "  if (lastScanBody.offline !== true) throw new Error('manual offline on ogle must still work');\n"
            "\n"
            "  // Verify sw.js install/fetch cache size guard and offline fallback\n"
            "  const cacheStore = {};\n"
            "  const openCache = (name) => Promise.resolve({\n"
            "    put: (k, v) => { const key = typeof k === 'string' ? k : k.url; (cacheStore[name] = cacheStore[name] || {})[key] = v; return Promise.resolve(); }\n"
            "  });\n"
            "  function makeRes(body, status) {\n"
            "    return {\n"
            "      ok: (status || 200) >= 200 && (status || 200) < 300, status: status || 200, body,\n"
            "      headers: { get: (h) => h.toLowerCase() === 'content-length' ? String(body.length) : null },\n"
            "      clone: function() { return makeRes(body, status); },\n"
            "      text: () => Promise.resolve(body)\n"
            "    };\n"
            "  }\n"
            "  let htmlPayload = '<html><body><h2>XWorlds</h2></body></html>';\n"
            "  let offlineMode = false;\n"
            "  const swListeners = {};\n"
            "  const swCtx = {\n"
            "    self: null, URL, Promise, parseInt, console,\n"
            "    Request: function(u) { this.url = u; },\n"
            "    Response: function(body, init) { return makeRes(body || '', (init && init.status) || 200); },\n"
            "    caches: {\n"
            "      open: openCache,\n"
            "      keys: () => Promise.resolve(Object.keys(cacheStore)),\n"
            "      delete: (k) => { delete cacheStore[k]; return Promise.resolve(true); },\n"
            "      match: (req) => {\n"
            "        const rawKey = typeof req === 'string' ? req : req.url;\n"
            "        const pathKey = rawKey.startsWith('http') ? new URL(rawKey).pathname : rawKey;\n"
            "        const c = cacheStore['xworlds-shell-v3'] || {};\n"
            "        return Promise.resolve(c[rawKey] || c[pathKey] || undefined);\n"
            "      }\n"
            "    },\n"
            "    fetch: (req) => {\n"
            "      if (offlineMode) return Promise.reject(new Error('offline'));\n"
            "      const u = typeof req === 'string' ? req : req.url;\n"
            "      if (u.endsWith('/') || u.endsWith('/index.html')) return Promise.resolve(makeRes(htmlPayload, 200));\n"
            "      return Promise.resolve(makeRes('asset-ok', 200));\n"
            "    }\n"
            "  };\n"
            "  swCtx.self = {\n"
            "    location: { origin: 'http://127.0.0.1:8080' },\n"
            "    skipWaiting: () => Promise.resolve(),\n"
            "    clients: { claim: () => Promise.resolve() },\n"
            "    addEventListener: (k, fn) => { swListeners[k] = fn; }\n"
            "  };\n"
            "  vm.createContext(swCtx);\n"
            "  vm.runInContext(" + json.dumps(sw_src) + ", swCtx);\n"
            "  let installDone = null;\n"
            "  swListeners.install({ waitUntil: (p) => { installDone = p; } });\n"
            "  await installDone;\n"
            "  const c3 = cacheStore['xworlds-shell-v3'] || {};\n"
            "  if (c3['/'] || c3['/index.html']) throw new Error('sw install cached 42-byte fallback HTML');\n"
            "  if (!c3['/app.js']) throw new Error('sw install missed /app.js');\n"
            "  let fetchResP = null;\n"
            "  swListeners.fetch({ request: { method: 'GET', url: 'http://127.0.0.1:8080/' }, respondWith: (p) => { fetchResP = p; } });\n"
            "  await fetchResP; await flush();\n"
            "  if (c3['http://127.0.0.1:8080/']) throw new Error('sw fetch cached 42-byte fallback HTML');\n"
            "  htmlPayload = 'X'.repeat(2048);\n"
            "  swListeners.fetch({ request: { method: 'GET', url: 'http://127.0.0.1:8080/' }, respondWith: (p) => { fetchResP = p; } });\n"
            "  await fetchResP; await flush();\n"
            "  if (!c3['http://127.0.0.1:8080/']) throw new Error('sw fetch failed to cache valid >1024 HTML');\n"
            "  offlineMode = true;\n"
            "  swListeners.fetch({ request: { method: 'GET', url: 'http://127.0.0.1:8080/index.html' }, respondWith: (p) => { fetchResP = p; } });\n"
            "  const offResp = await fetchResP;\n"
            "  if (!offResp || offResp.status !== 503) throw new Error('sw offline uncached route must return 503 Response, not undefined');\n"
            "})().catch(err => { console.error(err); process.exit(1); });\n"
        )
        res = subprocess.run([node_bin, "-e", node_script], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr + "\n" + res.stdout)


if __name__ == "__main__":
    unittest.main()
