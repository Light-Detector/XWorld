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


if __name__ == "__main__":
    unittest.main()
