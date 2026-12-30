"""Offline known-answer, validation and no-truth-leakage tests."""

import importlib
import inspect
import json
import subprocess
import sys

import numpy as np
import pytest
from astropy.table import Table

from lab.demonstration import ROOT
from lab.demonstration.core import (analyze_light_curve, magnification,
                                longest_residual_run, prepare_light_curve, read_light_curve)
from lab.demonstration.run import output_directory
from lab.demonstration.simulate import simulate_light_curve


@pytest.mark.parametrize("seed", [42, 7])
@pytest.mark.parametrize("kind,decision", [("planet", "anomaly_candidate"),
                                          ("single", "single_lens_like"),
                                          ("flat", "no_event_candidate"),
                                          ("artifact", "anomaly_candidate")])
def test_known_cases(seed, kind, decision):
    raw = simulate_light_curve(kind, seed, cadence_minutes=30)
    time, flux, error, _ = prepare_light_curve(*raw[:4])
    result, prediction, residual = analyze_light_curve(time, flux, error)
    assert result["decision"] == decision
    assert np.all(np.isfinite(prediction))
    np.testing.assert_allclose(residual, (flux - prediction) / error)


def test_magnification_symmetry_and_baseline():
    np.testing.assert_allclose(magnification(np.array([-2, 2]), 0, 0.1, 10),
                               magnification(np.array([2, -2]), 0, 0.1, 10))
    assert magnification(1e6, 0, 0.1, 10) == pytest.approx(1)


def test_seed_reproducible():
    first, second = simulate_light_curve(), simulate_light_curve()
    for a, b in zip(first[:4], second[:4]):
        # The binary-lens solver can differ at machine roundoff (~1e-16).
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)


def test_detector_accepts_no_labels():
    assert list(inspect.signature(analyze_light_curve).parameters) == ["time", "flux", "error"]


def test_quality_masks_without_clipping_anomaly():
    t = np.arange(40.0)
    f, e, q = np.ones(40), np.full(40, 0.1), np.zeros(40)
    f[2], e[3], q[4], f[5] = np.nan, 0, 1, 100
    time, flux, error, report = prepare_light_curve(t[::-1], f[::-1], e[::-1], q[::-1])
    assert report["removed_rows"] == 3
    assert np.max(flux) == 100  # a large unflagged anomaly must survive
    assert np.all(np.diff(time) > 0)
    assert np.all(error > 0)


def test_duplicates_and_bad_shapes():
    with pytest.raises(ValueError, match="unique"):
        prepare_light_curve(np.zeros(40), np.ones(40), np.ones(40), np.zeros(40))
    with pytest.raises(ValueError, match="equal-length"):
        prepare_light_curve(np.arange(40), np.ones(39), np.ones(40), np.zeros(40))
    with pytest.raises(ValueError, match="at least 30"):
        prepare_light_curve(np.arange(40), np.ones(40), np.ones(40), np.ones(40))


def test_gaps_and_sign_changes_break_runs():
    time = np.array([0, 1, 2, 10, 11, 12, 13, 14], dtype=float)
    run = longest_residual_run(time, np.array([4, 4, 4, 4, 4, 4, -4, -4]))
    assert run["points"] == 3
    assert run["start_days"] == 0
    assert longest_residual_run(time, np.zeros(8))["points"] == 0


@pytest.mark.parametrize("kwargs", [{"noise": 0}, {"noise": float("nan")},
                                    {"cadence_minutes": 0}, {"seed": -1}, {"kind": "unknown"}])
def test_invalid_simulation_settings(kwargs):
    with pytest.raises(ValueError):
        simulate_light_curve(**kwargs)


def test_csv_contract(tmp_path):
    path = tmp_path / "wrong.csv"
    path.write_text("time,brightness\n1,2\n")
    with pytest.raises(ValueError, match="CSV needs"):
        read_light_curve(path)


def test_output_protection():
    with pytest.raises(ValueError, match="outputs"):
        output_directory(ROOT / "lab/demonstration")
    with pytest.raises(ValueError, match="outputs"):
        output_directory(ROOT.parent / "outputs")


def test_mast_selection_is_bounded_and_public():
    select = importlib.import_module("lab.practice.06_mast").choose_small_light_curves
    table = Table({"productFilename": ["a_llc.fits", "b_llc.fits", "c_llc.fits", "pixel.fits"],
                   "size": [100, 6_000_000, 100, 100],
                   "dataRights": ["PUBLIC", "PUBLIC", "EXCLUSIVE_ACCESS", "PUBLIC"]})
    chosen = select(table)
    assert list(chosen["productFilename"]) == ["a_llc.fits"]


def test_cli_end_to_end(tmp_path):
    # pytest's configured basetemp is inside this repository.
    out = tmp_path / "outputs"
    subprocess.run([sys.executable, "-m", "lab.demonstration.run", "--cadence-minutes", "30",
                    "--output", str(out)], check=True, cwd=ROOT, capture_output=True, text=True)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert len(manifest["inputs"]) == 4
    assert len(list(out.glob("*.png"))) == 4
    truth = json.loads((out / "simulation_truth.json").read_text())
    assert truth["event_001"]["kind"] == "planet"
    result = json.loads((out / "event_001_result.json").read_text())
    assert result["decision"] == "anomaly_candidate"
    # Import must not depend on labels or the simulation_truth file.
    (out / "simulation_truth.json").unlink()
    imported = tmp_path / "outputs/imported"
    subprocess.run([sys.executable, "-m", "lab.demonstration.run", "--input", str(out / "event_001.csv"),
                    "--output", str(imported)], check=True, cwd=ROOT, capture_output=True, text=True)
    assert json.loads((imported / "event_001_result.json").read_text())["decision"] == "anomaly_candidate"


@pytest.mark.parametrize("option,value", [("--noise", "nan"), ("--noise", "0"),
                                         ("--cadence-minutes", "inf"), ("--seed", "-1")])
def test_cli_bad_settings_fail_cleanly(tmp_path, option, value):
    completed = subprocess.run([sys.executable, "-m", "lab.demonstration.run", option, value,
                                "--output", str(tmp_path / "outputs")],
                               cwd=ROOT, capture_output=True, text=True)
    assert completed.returncode != 0
    assert "Traceback" not in completed.stderr


def test_missing_input_records_failure(tmp_path):
    out = tmp_path / "outputs"
    completed = subprocess.run([sys.executable, "-m", "lab.demonstration.run",
                                "--input", str(tmp_path / "missing.csv"), "--output", str(out)],
                               cwd=ROOT, capture_output=True, text=True)
    assert completed.returncode != 0
    assert json.loads((out / "manifest.json").read_text())["status"] == "failed"


def test_mast_cone_search_excludes_neighboring_targets():
    select = importlib.import_module("lab.practice.06_mast").select_kepler10
    observations = Table({"obs_collection": ["Kepler", "Kepler", "TESS"],
                          "target_name": ["kplr011904151", "kplr011904148", "kplr011904151"]})
    assert len(select(observations)) == 1
    assert select(observations)[0]["target_name"] == "kplr011904151"


def test_flux_and_time_reference_invariance():
    raw = simulate_light_curve("single", seed=42, cadence_minutes=30)
    time, flux, error, _ = prepare_light_curve(*raw[:4])
    result, prediction, _ = analyze_light_curve(time, flux, error)
    t2, f2, e2, _ = prepare_light_curve(raw[0] + 2460000, raw[1] * 1000,
                                       raw[2] * 1000, raw[3])
    shifted, prediction2, _ = analyze_light_curve(t2, f2, e2)
    assert shifted["decision"] == result["decision"]
    np.testing.assert_allclose(prediction, prediction2, rtol=1e-6, atol=1e-6)
    fit = result["fit"]["parameters"]
    assert abs(fit["t0_days"]) < 0.03
    assert fit["u0"] == pytest.approx(0.15, rel=0.1)
    assert fit["tE_days"] == pytest.approx(12.0, rel=0.1)


@pytest.mark.parametrize(
    "mode,expected_verdict",
    [
        ("sibling", "sibling_candidate"),
        ("sector", "planet_candidate"),
        ("microlensing", "microlensing_anomaly"),
    ],
)
def test_dual_mode_exo_worker_offline(tmp_path, mode, expected_verdict):
    """Verify worker executes sibling, sector, and microlensing scans cleanly."""
    cmd = [
        sys.executable,
        "server/exo_worker.py",
        "--mode",
        mode,
        "--targets",
        "1",
        "--offline",
        "--output-dir",
        str(tmp_path),
    ]
    completed = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    csv_text = (tmp_path / "candidates.csv").read_text()
    assert expected_verdict in csv_text
    assert (tmp_path / "candidates_scientific.ecsv").exists()
    log_text = (tmp_path / "pipeline.log").read_text()
    assert "IST]" in log_text
    state_obj = json.loads((tmp_path / "state.json").read_text())
    assert state_obj["status"] == "idle"
    assert state_obj["mode"] == mode
    assert state_obj["candidates_count"] == 1
    png_files = list((tmp_path / "exports" / "permanent").rglob("*.png"))
    fits_files = list((tmp_path / "exports" / "permanent").rglob("*.fits"))
    assert len(png_files) == 1
    assert len(fits_files) == 1

    import astropy.io.fits as fits
    with fits.open(str(fits_files[0])) as hdul:
        if mode == "microlensing":
            assert hdul[0].header["TELESCOP"] == "ROMAN"
            t_r = np.asarray(hdul[1].data["TIME_REL_D"], dtype=float)
            m_r = np.asarray(hdul[1].data["MAGNIFICATION"], dtype=float)
            t0_d = float(hdul[1].header["T0_D"])
            te_d = float(hdul[1].header["TE_D"])
            wings = m_r[np.abs(t_r - t0_d) > (2.5 * te_d)]
            assert abs(float(np.median(wings)) - 1.0) <= 0.02
            dt_d = float(np.median(np.diff(t_r)))
            expected_dur = float(hdul[1].header["ANOM_PTS"]) * dt_d
            assert expected_dur < 5.0
        else:
            assert hdul[0].header["TELESCOP"] == "TESS"
            err_med = float(np.median(hdul[1].data["FLUX_ERR_NORM"]))
            assert 0.0 < err_med < 0.05


def test_microlensing_peak_sigma_and_fallback_limits(tmp_path):
    """Verify full-curve peak sigma exceeds negative wing bias and OGLE fallback is single-event."""
    from unittest.mock import patch
    from xworlds import data_fetch, export_tools, microlensing_math
    from server import exo_worker

    rt, rf, re, rq, _ = simulate_light_curve("planet", seed=42, cadence_minutes=30.0)
    ok = rq == 0
    fit_res = microlensing_math.fit_pspl_emcee(rt[ok], rf[ok], re[ok], seed=42)
    cls_res = microlensing_math.classify_microlensing_event(
        fit_res["t_sorted"], fit_res["flux_norm"], fit_res["err_norm"], fit_res, fit_res["pspl_model"]
    )
    assert cls_res["decision"] == "microlensing_anomaly"
    assert cls_res["max_sigma"] > 150.0

    out_paths = exo_worker.build_output_paths(str(tmp_path))
    with patch.object(data_fetch, "fetch_ogle_ews_alerts", return_value=[]):
        cnt = exo_worker.scan_ogle_microlensing_targets(10, "", True, out_paths)
    assert cnt == 1
    assert export_tools.count_unique_candidates(out_paths["candidates_csv"]) == 1


def test_worker_dataset_url_cli_and_fetch_routing(tmp_path):
    """Verify --dataset-url CLI logging and mode-specific routing in data_fetch."""
    from unittest.mock import patch
    from xworlds import data_fetch

    ds_url = "https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_108_lc.sh"
    cmd = [
        sys.executable,
        "server/exo_worker.py",
        "--mode",
        "sector",
        "--sector",
        "108",
        "--targets",
        "1",
        "--dataset-url",
        ds_url,
        "--dataset-label",
        "TESS SPOC Sector 108",
        "--offline",
        "--output-dir",
        str(tmp_path),
    ]
    completed = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    log_text = (tmp_path / "pipeline.log").read_text()
    assert "Dataset selected:" in log_text
    assert ds_url in log_text

    qlp_sh = "https://archive.stsci.edu/hlsps/qlp/download_scripts/hlsp_qlp_tess_ffi_s0104_tess_v01_llc-fits.sh"
    qlp_line = "curl -f -o 's0104/hlsp_qlp_tess_ffi_s0104-0000000006252939_tess_v01_llc.fits' 'https://mast.stsci.edu/api/v0.1/Download/file/?uri=mast:HLSP/qlp/s0104/6252939_llc.fits'\n"
    with patch.object(data_fetch, "slice_manifest_range", return_value=qlp_line) as m_slice:
        qlp_items = data_fetch.fetch_faint_hlsp_targets(104, 0, 2, offline=False, dataset_url=qlp_sh)
    m_slice.assert_called_once()
    assert m_slice.call_args[0][0] == qlp_sh
    assert len(qlp_items) == 1
    assert qlp_items[0]["hlsp_source"] == "QLP"

    with patch.object(data_fetch, "_query_hlsp_caom_api", return_value=[]) as m_caom:
        caom_items = data_fetch.fetch_faint_hlsp_targets(10, 0, 2, offline=False, dataset_url="mast_caom://HLSP/TGLC/10")
    m_caom.assert_called_once()
    assert m_caom.call_args[1]["provenance_list"] == ["TGLC"]
    assert caom_items == []


def test_roman_mast_worker_offline_and_mocked_live(tmp_path):
    """Verify roman_mast worker uses ROMAN_SIM offline and safe MAST/Parquet ingestion live."""
    from unittest.mock import patch
    import pyarrow as pa
    import pyarrow.parquet as pq
    from server import exo_worker
    from xworlds import data_fetch

    # 1. Offline fallback runs synthetic ROMAN_SIM benchmark
    out_off = exo_worker.build_output_paths(str(tmp_path / "offline"))
    found_off = exo_worker.scan_roman_mast_targets(1, "", True, out_off)
    assert found_off == 1
    st_off = json.loads((tmp_path / "offline" / "state.json").read_text())
    assert st_off["roman_mast_status"] == "offline_fallback"
    assert "ROMAN_SIM_001" in (tmp_path / "offline" / "candidates.csv").read_text()

    # 2. Live mode calls query_roman_mast + list_roman_products(safe_only=True) and loads local _cat.parquet
    cat_path = tmp_path / "gbtds_l4_cat.parquet"
    pq.write_table(
        pa.table(
            {
                "label": ["S1", "S2"],
                "ra": [268.9100, 268.9102],
                "dec": [-28.1100, -28.1102],
                "ra_psf": [268.9100, 268.9102],
                "dec_psf": [-28.1100, -28.1102],
                "psf_flags": [0, 0],
                "is_extended": [False, True],
                "det_significance": [30.0, 20.0],
            }
        ),
        cat_path,
    )
    out_live = exo_worker.build_output_paths(str(tmp_path / "live"))
    mock_ds = [{"fileSetName": "r0001_gbtds_cat"}]
    mock_prods = [{"productFilename": str(cat_path), "size": cat_path.stat().st_size}]
    with patch.object(data_fetch, "query_roman_mast", return_value=mock_ds) as m_q:
        with patch.object(data_fetch, "list_roman_products", return_value=mock_prods) as m_l:
            found_live = exo_worker.scan_roman_mast_targets(
                5, "", False, out_live, ra_val=268.91, dec_val=-28.11, radius_arcmin=10.0, filters="F146"
            )
    m_q.assert_called_once()
    m_l.assert_called_once()
    assert m_l.call_args.kwargs["safe_only"] is True
    assert found_live == 0
    st_live = json.loads((tmp_path / "live" / "state.json").read_text())
    assert st_live["roman_mast_status"] == "ok"
    assert st_live["roman_mast_datasets_count"] == 1
    assert st_live["roman_mast_safe_products_count"] == 1
    assert "Roman L4 catalog loaded:" in (tmp_path / "live" / "pipeline.log").read_text()

    # 3. Direct local Parquet light curve ingestion
    t_lc = np.linspace(-5.0, 5.0, 80)
    u_lc = np.sqrt((0.2 ** 2) + ((t_lc / 1.5) ** 2))
    f_lc = 0.8 * (((u_lc ** 2) + 2.0) / (u_lc * np.sqrt((u_lc ** 2) + 4.0))) + 0.2
    lc_path = tmp_path / "roman_event_lc.parquet"
    pq.write_table(
        pa.table({"bjd": t_lc, "psf_flux": f_lc, "psf_flux_err": np.full_like(t_lc, 0.005)}),
        lc_path,
    )
    out_lc = exo_worker.build_output_paths(str(tmp_path / "local_lc"))
    found_lc = exo_worker.scan_roman_mast_targets(1, str(lc_path), False, out_lc)
    assert found_lc >= 0
    st_lc = json.loads((tmp_path / "local_lc" / "state.json").read_text())
    assert st_lc["roman_mast_status"] == "local_parquet_ok"
    assert "ROMAN_EVENT_LC" in (tmp_path / "local_lc" / "candidates.csv").read_text()

    # 4. Multi-visit _cat.parquet matching inside scan_roman_mast_targets()
    n_visits = 14
    ra_s, dec_s = 268.9100, -28.1100
    mv_dir = tmp_path / "mv_visits"
    mv_dir.mkdir()
    mv_datasets = []
    mv_products = []
    for vi in range(n_visits):
        mjd_v = 61200.0 + float(vi) * 0.5
        u_v = np.sqrt((0.25 ** 2) + (((mjd_v - 61203.0) / 1.5) ** 2))
        mag_v = ((u_v ** 2) + 2.0) / (u_v * np.sqrt((u_v ** 2) + 4.0))
        flux_v = 100.0 * (0.8 * mag_v + 0.2)
        p_v = mv_dir / ("gbtds_v" + str(vi).zfill(2) + "_cat.parquet")
        pq.write_table(
            pa.table(
                {
                    "label": ["MV_STAR_1"],
                    "ra": [ra_s],
                    "dec": [dec_s],
                    "ra_psf": [ra_s + (0.01 / 3600.0) * ((vi % 2) * 2 - 1)],
                    "dec_psf": [dec_s],
                    "psf_flux": [flux_v],
                    "psf_flux_err": [1.0],
                    "psf_flags": [0],
                    "is_extended": [False],
                    "dust_ebv": [0.3],
                    "nn_distance": [0.8],
                    "det_significance": [35.0],
                }
            ),
            p_v,
        )
        fs_v = "r_mv_" + str(vi).zfill(2)
        mv_datasets.append({"fileSetName": fs_v, "skycell_name": "SC_001", "exposure_start_time": mjd_v})
        mv_products.append({"fileSetName": fs_v, "productFilename": str(p_v), "size": p_v.stat().st_size})

    out_mv = exo_worker.build_output_paths(str(tmp_path / "mv_out"))
    with patch.object(data_fetch, "query_roman_mast", return_value=mv_datasets):
        with patch.object(data_fetch, "list_roman_products", return_value=mv_products):
            found_mv = exo_worker.scan_roman_mast_targets(
                5, "", False, out_mv, ra_val=ra_s, dec_val=dec_s, radius_arcmin=10.0
            )
    assert found_mv >= 0
    st_mv = json.loads((tmp_path / "mv_out" / "state.json").read_text())
    assert st_mv["roman_mast_status"] == "ok"
    assert st_mv["roman_mast_multivisit_curves"] == 1
    assert "ROMAN_MV_STAR_1" in (tmp_path / "mv_out" / "candidates.csv").read_text()
    assert "Roman multi-visit match complete:" in (tmp_path / "mv_out" / "pipeline.log").read_text()


def test_microlensing_physics_vetting_daemon_and_exports(tmp_path):
    """Verify physics enrichment flows through vetting, ECSV meta, daemon JSON, and HTML report."""
    from server import exo_daemon, exo_worker
    from xworlds import export_tools, vetting

    t_arr = np.linspace(-2.0, 2.0, 120)
    u1 = np.sqrt((0.15 ** 2) + ((t_arr / 1.2) ** 2))
    u2 = np.sqrt((0.20 ** 2) + (((t_arr - 0.5) / 1.2) ** 2))
    a1 = ((u1 ** 2) + 2.0) / (u1 * np.sqrt((u1 ** 2) + 4.0))
    a2 = ((u2 ** 2) + 2.0) / (u2 * np.sqrt((u2 ** 2) + 4.0))
    f_arr = (1.0 * a1) + (0.4 * a2) + 0.2
    e_arr = np.full_like(t_arr, 0.005)
    pspl_mod = (1.0 * a1) + 0.2
    resid = (f_arr - pspl_mod) / e_arr

    fit_res = {
        "t_sorted": t_arr,
        "flux_norm": f_arr,
        "err_norm": e_arr,
        "t0_days": 0.0,
        "u0": 0.15,
        "tE_days": 1.2,
        "fb": 0.2,
        "max_mag": float(np.max(f_arr)),
        "delta_chi2_vs_flat": 500.0,
        "piEN": 0.18,
        "piEE": 0.137,
    }
    cls_res = {"resid_sigma": resid}
    enrich = exo_worker.compute_microlensing_physics_enrichment(
        fit_res,
        cls_res,
        "microlensing_anomaly",
        s_val=1.2,
        q_val=1e-3,
        theta_E_mas=0.5526,
        rho=0.08,
    )
    assert enrich["binary_topology"] == "wide"
    assert enrich["M_Msun"] == pytest.approx(0.3, rel=0.02)
    assert enrich["D_l_kpc"] == pytest.approx(4.0, rel=0.02)
    assert enrich["bs_1l2s_fp"] is True
    assert enrich["bs_1l2s_delta_chi2"] > 25.0
    assert enrich["short_ffp_flag"] is True
    assert enrich["short_ffp_decision"] == "short_ffp_finite_source"
    assert enrich["fspl_peak_mag"] > 1.0

    # Persist into CSV, microlensing_meta.json, and 26-column ECSV with # meta:
    out_paths = exo_worker.build_output_paths(str(tmp_path))
    export_tools.save_candidates_csv_row(
        out_paths["candidates_csv"],
        "ROMAN_PHYS_001",
        268.91,
        -28.11,
        0.0,
        1.2,
        3.5,
        0.1,
        12.0,
        "microlensing_anomaly",
        "none.png",
        "none.fits",
        scan_mode="roman_mast",
        hlsp_source="ROMAN",
    )
    vetting.save_microlensing_meta_entry(
        out_paths["microlensing_meta_json"],
        "ROMAN_PHYS_001",
        sampler_used="nested",
        binary_topology=enrich["binary_topology"],
        u_c=enrich["u_c"],
        s_mirror=enrich["s_mirror"],
        s_w=enrich["s_w"],
        blend_warning=enrich["blend_warning"],
        theta_E_mas=enrich["theta_E_mas"],
        pi_E=enrich["pi_E"],
        M_Msun=enrich["M_Msun"],
        D_l_kpc=enrich["D_l_kpc"],
        r_E_AU=enrich["r_E_AU"],
        r_perp_AU=enrich["r_perp_AU"],
        M_p_Mearth=enrich["M_p_Mearth"],
        bs_1l2s_fp=enrich["bs_1l2s_fp"],
        bs_1l2s_delta_chi2=enrich["bs_1l2s_delta_chi2"],
        short_ffp_flag=enrich["short_ffp_flag"],
        short_ffp_decision=enrich["short_ffp_decision"],
        short_ffp_is_finite_source=enrich["short_ffp_is_finite_source"],
        short_ffp_rho=enrich["short_ffp_rho"],
        fspl_peak_mag=enrich["fspl_peak_mag"],
    )
    export_tools.export_ecsv_catalog(
        out_paths["candidates_csv"],
        out_paths["candidates_ecsv"],
        microlensing_meta_path=out_paths["microlensing_meta_json"],
        roman_mast_status="ok",
    )
    tab = Table.read(out_paths["candidates_ecsv"], format="ascii.ecsv")
    assert len(tab.colnames) == 26
    assert tab.meta["roman_mast_status"] == "ok"
    assert tab.meta["microlensing_meta"]["ROMAN_PHYS_001"]["binary_topology"] == "wide"

    # Verify daemon JSON enrichment, state defaults, roman_mast validation, and HTML report rendering
    orig_csv = exo_daemon.CANDIDATES_CSV
    orig_meta = exo_daemon.MICROLENSING_META_JSON
    orig_state = exo_daemon.STATE_JSON
    try:
        exo_daemon.CANDIDATES_CSV = out_paths["candidates_csv"]
        exo_daemon.MICROLENSING_META_JSON = out_paths["microlensing_meta_json"]
        exo_daemon.STATE_JSON = out_paths["state_json"]
        st = exo_daemon.load_synchronized_state()
        assert st["roman_mast_status"] == "idle"
        dicts = exo_daemon.parse_candidates_dicts()
        assert len(dicts) == 1
        rec = dicts[0]
        assert rec["binary_topology"] == "wide"
        assert rec["bs_1l2s_fp"] is True
        assert rec["short_ffp_decision"] == "short_ffp_finite_source"
        assert float(rec["M_Msun"]) == pytest.approx(0.3, rel=0.02)

        html_bytes = vetting.build_offline_report_html_from_records(
            dicts, "ok", "2026-12-30", out_paths["exports_dir"], relative_paths=True
        )
        html_txt = html_bytes.decode("utf-8")
        assert "Topology / Mirrors" in html_txt
        assert "Physical Weighing" in html_txt
        assert "1L2S Veto" in html_txt
        assert "short_ffp_finite_source" in html_txt

        handler = object.__new__(exo_daemon.ExoHandler)
        resolved, err_msg = handler._validate_and_resolve_scan(
            {"mode": ["roman_mast"], "ra": ["268.91"], "dec": ["-28.11"], "radius_arcmin": ["15"], "filters": ["F146"]}
        )
        assert err_msg == ""
        assert resolved["mode"] == "roman_mast"
        assert resolved["filters"] == "F146"
    finally:
        exo_daemon.CANDIDATES_CSV = orig_csv
        exo_daemon.MICROLENSING_META_JSON = orig_meta
        exo_daemon.STATE_JSON = orig_state



