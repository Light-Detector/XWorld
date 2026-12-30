"""Deterministic offline unit tests for xworlds.microlensing_physics."""

import math

import numpy as np
import pytest

from xworlds import microlensing_physics as mp


def test_binary_topology_equal_mass_limits_and_regimes():
    """Verify exact equal-mass limits d_c = 2^(-1/2), d_w = 2.0, mirrors, and warning."""
    eq_res = mp.classify_binary_topology(s=1.0, q=1.0, a_max_obs=2.5)
    assert eq_res["d_c"] == pytest.approx(2.0 ** (-0.5), rel=1e-12, abs=1e-12)
    assert eq_res["d_w"] == pytest.approx(2.0, rel=1e-12, abs=1e-12)
    assert eq_res["topology"] == "resonant"
    assert eq_res["u_c"] == pytest.approx(0.0, abs=1e-12)
    assert eq_res["s_mirror"] == pytest.approx(1.0, rel=1e-12)
    assert eq_res["s_w"] == pytest.approx(math.sqrt(2.0), rel=1e-12)
    assert eq_res["blend_warning"] is True
    assert "A_max < 3.0" in eq_res["warning"]

    close_res = mp.classify_binary_topology(s=0.6, q=1e-3, a_max_obs=10.0)
    assert close_res["topology"] == "close"
    assert close_res["d_c"] < close_res["d_w"]
    assert close_res["u_c"] == pytest.approx(0.6 - (1.0 / 0.6), rel=1e-12)
    assert close_res["s_mirror"] == pytest.approx(1.0 / 0.6, rel=1e-12)
    assert close_res["blend_warning"] is False

    wide_res = mp.classify_binary_topology(s=2.5, q=1e-3)
    assert wide_res["topology"] == "wide"
    assert wide_res["s_w"] == pytest.approx((1.0 / 2.5) * math.sqrt(1.001), rel=1e-12)
    assert wide_res["blend_warning"] is False

    with pytest.raises(ValueError, match="positive"):
        mp.classify_binary_topology(s=0.0, q=1e-3)
    with pytest.raises(ValueError, match="positive"):
        mp.classify_binary_topology(s=1.2, q=-1e-3)


def test_solve_lens_physical_params_benchmark():
    """Verify M=0.3 Msun, D_l=4.0 kpc, D_s=8.0 kpc, theta_E~0.5526 mas, pi_E~0.2262."""
    res = mp.solve_lens_physical_params(
        theta_E_mas=0.5526,
        pi_E=0.2262,
        q=1e-3,
        s=1.2,
        D_s_kpc=8.0,
    )
    assert res["theta_E_source"] == "direct"
    assert res["M_Msun"] == pytest.approx(0.3, rel=1e-3)
    assert res["D_l_kpc"] == pytest.approx(4.0, rel=1e-3)
    assert res["r_E_AU"] == pytest.approx(2.21, rel=1e-2)
    assert res["r_E_tilde_AU"] == pytest.approx(1.0 / 0.2262, rel=1e-6)
    assert res["r_perp_AU"] == pytest.approx(1.2 * res["r_E_AU"], rel=1e-12)
    assert res["M_p_Mearth"] == pytest.approx(1e-3 * res["M_Msun"] * 332946.0487, rel=1e-9)

    # Derive theta_E from theta_star / rho
    res_rho = mp.solve_lens_physical_params(
        theta_star_mas=0.0005526,
        rho=0.001,
        pi_E=0.2262,
        D_s_kpc=8.0,
    )
    assert res_rho["theta_E_source"] == "theta_star_over_rho"
    assert res_rho["theta_E_mas"] == pytest.approx(0.5526, rel=1e-12)
    assert res_rho["M_Msun"] == pytest.approx(0.3, rel=1e-3)

    # Derive theta_E from mu_rel * (t_E / 365.25)
    mu_rel = 0.5526 / (20.0 / 365.25)
    res_mu = mp.solve_lens_physical_params(
        mu_rel_mas_yr=mu_rel,
        t_E_days=20.0,
        pi_E=0.2262,
        D_s_kpc=8.0,
    )
    assert res_mu["theta_E_source"] == "mu_rel_t_E"
    assert res_mu["theta_E_mas"] == pytest.approx(0.5526, rel=1e-12)
    assert res_mu["D_l_kpc"] == pytest.approx(4.0, rel=1e-3)


def test_fit_binary_source_1l2s_recovers_fluxes_and_flags_fp():
    """Verify exact 3x3 linear recovery of synthetic 1L2S fluxes and Δχ² flag."""
    t = np.linspace(-30.0, 30.0, 300)
    t0_1, u0_1 = -2.0, 0.25
    t0_2, u0_2 = 5.0, 0.15
    tE = 10.0
    fs1_true, fs2_true, fb_true = 1.2, 0.45, 0.35

    u1 = np.sqrt((u0_1 ** 2) + (((t - t0_1) / tE) ** 2))
    u2 = np.sqrt((u0_2 ** 2) + (((t - t0_2) / tE) ** 2))
    a1 = ((u1 ** 2) + 2.0) / (u1 * np.sqrt((u1 ** 2) + 4.0))
    a2 = ((u2 ** 2) + 2.0) / (u2 * np.sqrt((u2 ** 2) + 4.0))

    flux_clean = (fs1_true * a1) + (fs2_true * a2) + fb_true
    rng = np.random.default_rng(7)
    err = np.full_like(t, 0.005)
    flux_obs = flux_clean + rng.normal(0.0, err)

    fit = mp.fit_binary_source_1l2s(t, flux_obs, err, t0_1, u0_1, t0_2, u0_2, tE)
    assert fit["fs1"] == pytest.approx(fs1_true, abs=0.02)
    assert fit["fs2"] == pytest.approx(fs2_true, abs=0.02)
    assert fit["fb"] == pytest.approx(fb_true, abs=0.03)
    assert fit["both_sources_positive"] is True
    assert fit["delta_chi2"] > 100.0
    assert fit["is_binary_source_fp"] is True
    assert fit["chi2"] < fit["chi2_pspl"]


def test_espl_mag2_peak_smoothing_and_short_ffp_classifier():
    """Verify VBMicrolensing ESPLMag2 smooths peaks as rho increases and FFP gates work."""
    t = np.linspace(-2.0, 2.0, 81)
    mag_pt = mp.evaluate_fspl_ffp(t, t0=0.0, u0=0.02, tE=0.8, rho=0.0)
    mag_small = mp.evaluate_fspl_ffp(t, t0=0.0, u0=0.02, tE=0.8, rho=0.05)
    mag_med = mp.evaluate_fspl_ffp(t, t0=0.0, u0=0.02, tE=0.8, rho=0.20)
    mag_large = mp.evaluate_fspl_ffp(t, t0=0.0, u0=0.02, tE=0.8, rho=0.50)
    mag_ld = mp.evaluate_fspl_ffp(t, t0=0.0, u0=0.02, tE=0.8, rho=0.20, u1=0.6)

    peak_idx = 40
    assert t[peak_idx] == pytest.approx(0.0)
    assert mag_pt[peak_idx] > mag_small[peak_idx] > mag_med[peak_idx] > mag_large[peak_idx] > 1.0
    assert mag_ld[peak_idx] > mag_med[peak_idx]
    assert np.all(np.isfinite(mag_med))
    # Verify exact u=0 finite-source call succeeds without NaN/Inf.
    mag_zero = mp.evaluate_fspl_ffp(np.array([0.0]), t0=0.0, u0=0.0, tE=0.8, rho=0.1)
    assert np.isfinite(mag_zero[0]) and mag_zero[0] > 10.0

    ffp_fs = mp.classify_short_ffp_candidate(t_E_days=0.6, rho=0.15, dchi2=120.0, a_max=5.0)
    assert ffp_fs["is_ffp_candidate"] is True
    assert ffp_fs["decision"] == "short_ffp_finite_source"

    ffp_pt = mp.classify_short_ffp_candidate(t_E_days=1.4, rho=0.01, dchi2=80.0, a_max=2.5)
    assert ffp_pt["is_ffp_candidate"] is True
    assert ffp_pt["decision"] == "short_ffp_point_source"

    not_short = mp.classify_short_ffp_candidate(t_E_days=2.5, rho=0.15, dchi2=120.0, a_max=5.0)
    assert not_short["is_ffp_candidate"] is False
    assert not_short["decision"] == "not_short_ffp"
