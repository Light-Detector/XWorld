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


def test_roman_mast_download_roman_cli_and_category_grouping(tmp_path):
    """Verify --download-roman CLI wiring, metadata-only default, and skycell/detector separation."""
    import os
    import sys
    from unittest.mock import patch
    import pyarrow as pa
    import pyarrow.parquet as pq
    from server import exo_worker
    from xworlds import data_fetch

    # 1. CLI defaults and explicit flags
    with patch.object(sys, "argv", ["exo_worker.py", "--mode", "roman_mast"]):
        args_def = exo_worker.parse_worker_args()
    assert args_def.download_roman is False
    assert args_def.roman_cache_dir == ""
    assert args_def.roman_max_mb == pytest.approx(150.0)

    custom_cache = str(tmp_path / "my_roman_cache")
    with patch.object(
        sys,
        "argv",
        [
            "exo_worker.py",
            "--mode",
            "roman_mast",
            "--download-roman",
            "--roman-cache-dir",
            custom_cache,
            "--roman-max-mb",
            "120",
        ],
    ):
        args_dl = exo_worker.parse_worker_args()
    assert args_dl.download_roman is True
    assert args_dl.roman_cache_dir == custom_cache
    assert args_dl.roman_max_mb == pytest.approx(120.0)

    # 2. Offline mode never calls download_safe_roman_products even if download_roman=True
    out_off = exo_worker.build_output_paths(str(tmp_path / "dl_offline"))
    with patch.object(data_fetch, "download_safe_roman_products") as spy_dl_off:
        exo_worker.scan_roman_mast_targets(1, "", True, out_off, download_roman=True)
    spy_dl_off.assert_not_called()
    st_off = json.loads((tmp_path / "dl_offline" / "state.json").read_text())
    assert st_off["roman_mast_downloaded_count"] == 0

    # 3. Build 12 skycell + 2 wfi14 + 1 wfi13 catalog parquet files sharing skycell_name
    cat_dir = tmp_path / "cat_src"
    cat_dir.mkdir()
    ra_s, dec_s = 268.9100, -28.1100

    def _make_cat(fname, label, flux_v):
        p = cat_dir / fname
        pq.write_table(
            pa.table(
                {
                    "label": [label],
                    "ra": [ra_s],
                    "dec": [dec_s],
                    "ra_psf": [ra_s],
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
            p,
        )
        return p

    datasets = []
    det_products = []
    sc_products = []
    file_map = {}

    for di in range(2):
        fs_d = "d14_v" + str(di).zfill(2)
        p_d = _make_cat(fs_d + "_cat.parquet", "WFI14_STAR", 100.0 + di)
        file_map[fs_d] = str(p_d)
        datasets.append(
            {
                "fileSetName": fs_d,
                "dataset_category": "detector",
                "detector": "wfi14",
                "skycell_name": "267m27x51y29",
                "exposure_start_time": 61200.0 + float(di),
            }
        )
        det_products.append({"fileSetName": fs_d, "productFilename": p_d.name, "size": p_d.stat().st_size})

    fs_d13 = "d13_v00"
    p_d13 = _make_cat(fs_d13 + "_cat.parquet", "WFI13_STAR", 150.0)
    file_map[fs_d13] = str(p_d13)
    datasets.append(
        {
            "fileSetName": fs_d13,
            "dataset_category": "detector",
            "detector": "wfi13",
            "skycell_name": "267m27x51y29",
            "exposure_start_time": 61205.0,
        }
    )
    det_products.append({"fileSetName": fs_d13, "productFilename": p_d13.name, "size": p_d13.stat().st_size})

    for si in range(12):
        fs_s = "sc_v" + str(si).zfill(2)
        mjd_s = 61210.0 + float(si) * 0.5
        u_s = np.sqrt((0.25 ** 2) + (((mjd_s - 61212.5) / 1.5) ** 2))
        mag_s = ((u_s ** 2) + 2.0) / (u_s * np.sqrt((u_s ** 2) + 4.0))
        flux_s = 100.0 * (0.8 * mag_s + 0.2)
        p_s = _make_cat(fs_s + "_cat.parquet", "SC_STAR_1", flux_s)
        file_map[fs_s] = str(p_s)
        datasets.append(
            {
                "fileSetName": fs_s,
                "dataset_category": "skycell",
                "skycell_name": "267m27x51y29",
                "exposure_start_time": mjd_s,
            }
        )
        sc_products.append({"fileSetName": fs_s, "productFilename": p_s.name, "size": p_s.stat().st_size})

    # Place detector products first to confirm skycell catalogs are prioritized.
    all_products = det_products + sc_products

    # 4. Metadata-only default does not download
    out_meta = exo_worker.build_output_paths(str(tmp_path / "dl_meta"))
    with patch.object(data_fetch, "query_roman_mast", return_value=datasets):
        with patch.object(data_fetch, "list_roman_products", return_value=all_products):
            with patch.object(data_fetch, "download_safe_roman_products") as spy_dl_meta:
                exo_worker.scan_roman_mast_targets(5, "", False, out_meta, ra_val=ra_s, dec_val=dec_s)
    spy_dl_meta.assert_not_called()
    st_meta = json.loads((tmp_path / "dl_meta" / "state.json").read_text())
    assert st_meta["roman_mast_downloaded_count"] == 0

    # 5. download_roman=True downloads prioritized safe products and separates skycell vs wfi14/wfi13
    def _fake_safe_dl(prods, download_dir, **kwargs):
        out_list = []
        for item in prods:
            cp = dict(item)
            cp["local_path"] = file_map[item["fileSetName"]]
            out_list.append(cp)
        return out_list

    out_dl = exo_worker.build_output_paths(str(tmp_path / "dl_live"))
    with patch.object(data_fetch, "query_roman_mast", return_value=datasets):
        with patch.object(data_fetch, "list_roman_products", return_value=all_products):
            with patch.object(data_fetch, "download_safe_roman_products", side_effect=_fake_safe_dl) as spy_dl:
                with patch.object(
                    data_fetch,
                    "build_roman_multivisit_lightcurves",
                    wraps=data_fetch.build_roman_multivisit_lightcurves,
                ) as spy_mv:
                    exo_worker.scan_roman_mast_targets(
                        5,
                        "",
                        False,
                        out_dl,
                        ra_val=ra_s,
                        dec_val=dec_s,
                        radius_arcmin=10.0,
                        download_roman=True,
                        roman_cache_dir=custom_cache,
                        roman_max_mb=120.0,
                    )

    spy_dl.assert_called_once()
    dl_args = spy_dl.call_args.args
    dl_kwargs = spy_dl.call_args.kwargs
    assert dl_args[1] == os.path.abspath(custom_cache)
    assert dl_kwargs["max_files"] == 15
    assert dl_kwargs["max_bytes_per_file"] == 100_000_000
    assert dl_kwargs["max_total_bytes"] == 120_000_000
    assert [it["fileSetName"] for it in dl_args[0][:12]] == ["sc_v" + str(i).zfill(2) for i in range(12)]

    # build_roman_multivisit_lightcurves called separately for skycell (12 visits) and wfi14 (2 visits)
    group_sets = [sorted([v["fileSetName"] for v in c.args[0]]) for c in spy_mv.call_args_list]
    assert len(group_sets) == 2
    assert ["sc_v" + str(i).zfill(2) for i in range(12)] in group_sets
    assert ["d14_v00", "d14_v01"] in group_sets

    st_dl = json.loads((tmp_path / "dl_live" / "state.json").read_text())
    assert st_dl["roman_mast_status"] == "ok"
    assert st_dl["roman_mast_downloaded_count"] == 15
    assert st_dl["roman_mast_multivisit_curves"] >= 1
    assert "ROMAN_SC_STAR_1" in (tmp_path / "dl_live" / "candidates.csv").read_text()


def test_roman_mast_live_schema_lookup_and_skycell_parsing(tmp_path):
    """Mirror live MAST product/dataset schemas and verify skycell priority, MJD, and grouping."""
    import datetime
    import math
    from unittest.mock import patch
    from astropy.time import Time
    import pyarrow as pa
    import pyarrow.parquet as pq
    from server import exo_worker
    from xworlds import data_fetch

    cat_dir = tmp_path / "live_cats"
    cat_dir.mkdir()
    ra_s, dec_s = 268.9100, -28.1100

    def _make_live_cat(fname, label, flux_v):
        p = cat_dir / fname
        pq.write_table(
            pa.table(
                {
                    "label": [label],
                    "ra": [ra_s],
                    "dec": [dec_s],
                    "ra_psf": [ra_s],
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
            p,
        )
        return p

    base_dt = datetime.datetime(2026, 10, 1, 0, 0, 0, tzinfo=datetime.timezone.utc)
    datasets = []
    det_products = []
    sc_products = []
    file_map = {}
    expected_mjd_by_fs = {}

    for di in range(2):
        fs_d = "r01054_p_v010020010000" + str(di).zfill(2) + "_wfi14_f146"
        iso_d = (base_dt + datetime.timedelta(days=di)).strftime("%Y-%m-%dT%H:%M:%SZ")
        p_d = _make_live_cat(fs_d + "_cat.parquet", "WFI14_LIVE", 100.0 + di)
        file_map[p_d.name] = str(p_d)
        expected_mjd_by_fs[fs_d] = float(Time(iso_d).mjd)
        datasets.append(
            {
                "fileSetName": fs_d,
                "dataset_category": "detector",
                "detector": "wfi14",
                "exposure_start_time": iso_d,
            }
        )
        det_products.append(
            {
                "dataset": fs_d,
                "filename": p_d.name,
                "size": p_d.stat().st_size,
            }
        )

    fs_d13 = "r01054_p_v01002001000100_wfi13_f146"
    iso_d13 = (base_dt + datetime.timedelta(days=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
    p_d13 = _make_live_cat(fs_d13 + "_cat.parquet", "WFI13_LIVE", 150.0)
    file_map[p_d13.name] = str(p_d13)
    datasets.append(
        {
            "fileSetName": fs_d13,
            "dataset_category": "detector",
            "detector": "wfi13",
            "exposure_start_time": iso_d13,
        }
    )
    det_products.append(
        {
            "dataset": fs_d13,
            "filename": p_d13.name,
            "size": p_d13.stat().st_size,
        }
    )

    sc_fs_list = []
    for si in range(12):
        fs_s = "r01054_p_v010020010010" + str(si).zfill(2) + "_267m27x51y29_f146"
        sc_fs_list.append(fs_s)
        iso_s = (base_dt + datetime.timedelta(days=10.0 + float(si) * 0.5)).strftime("%Y-%m-%dT%H:%M:%SZ")
        mjd_s = float(Time(iso_s).mjd)
        expected_mjd_by_fs[fs_s] = mjd_s
        u_s = np.sqrt((0.25 ** 2) + (((float(si) * 0.5 - 2.5) / 1.5) ** 2))
        mag_s = ((u_s ** 2) + 2.0) / (u_s * np.sqrt((u_s ** 2) + 4.0))
        flux_s = 100.0 * (0.8 * mag_s + 0.2)
        fname_s = fs_s + "_cat.parquet"
        if si == 11:
            fname_s = fs_s + "_extra_cat.parquet"
        p_s = _make_live_cat(fname_s, "SC_LIVE_1", flux_s)
        file_map[p_s.name] = str(p_s)
        datasets.append(
            {
                "fileSetName": fs_s,
                "dataset_category": "skycell",
                "exposure_start_time": iso_s,
            }
        )
        prod_row = {
            "dataset": fs_s,
            "filename": p_s.name,
            "size": p_s.stat().st_size,
        }
        if si >= 10:
            # Verify stem (si==10) and prefix (si==11) filename fallbacks when dataset misses
            prod_row["dataset"] = "UNMATCHED_GROUP"
        sc_products.append(prod_row)

    # Confirm schema mirrors live MAST (no fileSetName/exposure_start_time on products, no skycell_name on datasets)
    for pr in det_products + sc_products:
        assert "fileSetName" not in pr
        assert "exposure_start_time" not in pr
    for ds in datasets:
        assert "skycell_name" not in ds

    # Put detector rows first to verify skycell catalogs are still prioritized ahead of wfi13/wfi14
    all_products = det_products + sc_products

    def _fake_live_dl(prods, download_dir, **kwargs):
        out_list = []
        for item in prods:
            cp = dict(item)
            cp["local_path"] = file_map[item["filename"]]
            out_list.append(cp)
        return out_list

    out_live = exo_worker.build_output_paths(str(tmp_path / "live_out"))
    with patch.object(data_fetch, "query_roman_mast", return_value=datasets):
        with patch.object(data_fetch, "list_roman_products", return_value=all_products):
            with patch.object(data_fetch, "download_safe_roman_products", side_effect=_fake_live_dl) as spy_dl:
                with patch.object(
                    data_fetch,
                    "build_roman_multivisit_lightcurves",
                    wraps=data_fetch.build_roman_multivisit_lightcurves,
                ) as spy_mv:
                    exo_worker.scan_roman_mast_targets(
                        5,
                        "",
                        False,
                        out_live,
                        ra_val=ra_s,
                        dec_val=dec_s,
                        radius_arcmin=10.0,
                        download_roman=True,
                        roman_cache_dir=str(tmp_path / "live_cache"),
                        roman_max_mb=120.0,
                    )

    spy_dl.assert_called_once()
    prioritized = spy_dl.call_args.args[0]
    assert [it["filename"] for it in prioritized[:12]] == [it["filename"] for it in sc_products]

    assert len(spy_mv.call_args_list) == 2
    by_size = {len(c.args[0]): c.args[0] for c in spy_mv.call_args_list}
    assert set(by_size.keys()) == {12, 2}

    sc_visits = by_size[12]
    assert sorted([v["fileSetName"] for v in sc_visits]) == sorted(sc_fs_list)
    for v_item in sc_visits:
        assert math.isfinite(v_item["time_mjd"])
        assert v_item["time_mjd"] == pytest.approx(expected_mjd_by_fs[v_item["fileSetName"]], abs=1e-6)

    det_visits = by_size[2]
    assert sorted([v["fileSetName"] for v in det_visits]) == [
        "r01054_p_v01002001000000_wfi14_f146",
        "r01054_p_v01002001000001_wfi14_f146",
    ]
    for v_item in det_visits:
        assert math.isfinite(v_item["time_mjd"])
        assert v_item["time_mjd"] == pytest.approx(expected_mjd_by_fs[v_item["fileSetName"]], abs=1e-6)

    log_text = (tmp_path / "live_out" / "pipeline.log").read_text()
    assert "field=skycell::267m27x51y29 | visits=12" in log_text
    assert "field=detector::wfi14 | visits=2" in log_text

    st_live = json.loads((tmp_path / "live_out" / "state.json").read_text())
    assert st_live["roman_mast_status"] == "ok"
    assert st_live["roman_mast_downloaded_count"] == 15
    assert st_live["roman_mast_multivisit_curves"] > 0
    csv_live = (tmp_path / "live_out" / "candidates.csv").read_text()
    assert "ROMAN_SC_LIVE_1" in csv_live
    assert "permanent/roman/" in csv_live
    assert "permanent/simulated/" not in csv_live


def test_roman_systematics_ffp_wing_emcee_warnings_and_permanent_roman(tmp_path):
    """Verify FFP/wing false-positive guards, warning-free emcee, and permanent/roman/ routing."""
    import warnings
    from server import exo_worker
    from xworlds import microlensing_math, microlensing_physics

    # 1. Noisy 15-epoch curve (PeakSig < 3.0, unconstrained tE) must not trigger ffp_candidate or short_ffp_flag
    t_15 = np.linspace(61200.0, 61214.0, 15, dtype=np.float64)
    rng = np.random.RandomState(7)
    e_15 = np.full(15, 0.025, dtype=np.float64)
    f_noisy = 1.0 + rng.normal(0.0, 0.018, 15)
    f_noisy[7] = 1.0 + (2.06 * 0.025)
    pspl_noisy_params = {
        "t0_days": 61207.0,
        "tE_days": 1.87,
        "tE_err": 33.93,
        "u0": 0.9,
        "reduced_chi2": 1.0,
        "delta_chi2_vs_flat": 40.0,
        "max_mag": float(np.max(f_noisy)),
        "err_scale_k": 1.0,
    }
    cls_noisy = microlensing_math.classify_microlensing_event(
        t_15, f_noisy, e_15, pspl_noisy_params, np.ones(15, dtype=np.float64)
    )
    assert cls_noisy["decision"] == "pspl_normal"
    assert cls_noisy["is_ffp"] is False
    enr_noisy = exo_worker.compute_microlensing_physics_enrichment(
        {
            "t_sorted": t_15,
            "flux_norm": f_noisy,
            "err_norm": e_15,
            "t0_days": 61207.0,
            "u0": 0.9,
            "tE_days": 1.87,
            "tE_err": 33.93,
            "fb": 0.0,
            "max_mag": float(np.max(f_noisy)),
            "delta_chi2_vs_flat": 40.0,
        },
        cls_noisy,
        cls_noisy["decision"],
    )
    assert enr_noisy["short_ffp_flag"] is False
    assert enr_noisy["short_ffp_decision"] == "not_short_ffp"

    direct_bad = microlensing_physics.classify_short_ffp_candidate(
        t_E_days=1.87, rho=0.0, dchi2=40.0, a_max=1.06, peak_sig=2.06, t_E_err=33.93
    )
    assert direct_bad["is_ffp_candidate"] is False
    assert direct_bad["decision"] == "not_short_ffp"

    # 2. 15-epoch curve with deep negative dip (A = 0.10) must not trigger microlensing_wing_anomaly
    f_dip = np.ones(15, dtype=np.float64)
    e_dip = np.full(15, 0.02, dtype=np.float64)
    f_dip[11] = 0.10
    f_dip[12] = 0.10
    cls_dip = microlensing_math.classify_microlensing_event(
        t_15,
        f_dip,
        e_dip,
        {
            "t0_days": 61203.0,
            "tE_days": 2.0,
            "tE_err": 5.0,
            "u0": 0.8,
            "reduced_chi2": 1.0,
            "delta_chi2_vs_flat": 0.0,
            "max_mag": float(np.max(f_dip)),
            "err_scale_k": 1.0,
        },
        np.ones(15, dtype=np.float64),
    )
    assert cls_dip["decision"] != "microlensing_wing_anomaly"
    assert cls_dip["is_wing_anomaly"] is False

    # 3. Running emcee on a noisy 15-epoch curve emits zero 'invalid value encountered in scalar subtract' warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit_noisy = microlensing_math.fit_pspl_emcee(t_15, f_noisy, e_15, seed=42)
    bad_sub = [
        str(w.message)
        for w in caught
        if issubclass(w.category, RuntimeWarning) and ("invalid value encountered in scalar subtract" in str(w.message))
    ]
    assert bad_sub == []
    cls_fit_noisy = microlensing_math.classify_microlensing_event(
        fit_noisy["t_sorted"], fit_noisy["flux_norm"], fit_noisy["err_norm"], fit_noisy, fit_noisy["pspl_model"]
    )
    assert cls_fit_noisy["decision"] != "ffp_candidate"
    assert cls_fit_noisy["decision"] != "microlensing_wing_anomaly"

    # 4. Live roman_mast FITS and corner exports route to permanent/roman/ while ogle/tess/simulated stay intact
    assert exo_worker.classify_saved_target(
        "ROMAN_SC_LIVE_99", None, {"scan_mode": "roman_mast", "hlsp_source": "ROMAN", "telescop": "ROMAN", "is_simulated": False}
    ) == {"category": "roman", "data_kind": "microlensing", "is_simulated": False}
    assert exo_worker.classify_saved_target(
        "ROMAN_SIM_001", None, {"hlsp_source": "ROMAN"}
    ) == {"category": "simulated", "data_kind": "microlensing", "is_simulated": True}
    assert exo_worker.classify_saved_target(
        "OGLE-2026-BLG-0920", None, {"hlsp_source": "OGLE"}
    ) == {"category": "ogle", "data_kind": "microlensing", "is_simulated": False}
    assert exo_worker.classify_saved_target(
        "TIC_259377017_TOI_270.01", None, {"hlsp_source": "SPOC"}
    ) == {"category": "tess", "data_kind": "transit", "is_simulated": False}

    out_rom = exo_worker.build_output_paths(str(tmp_path / "rom_perm"))
    t_ev = np.linspace(61200.0, 61214.0, 15, dtype=np.float64)
    u_ev = np.sqrt((0.25 ** 2) + (((t_ev - 61207.0) / 1.5) ** 2))
    a_ev = ((u_ev ** 2) + 2.0) / (u_ev * np.sqrt((u_ev ** 2) + 4.0))
    f_ev = 0.8 * a_ev + 0.2
    e_ev = np.full(15, 0.01, dtype=np.float64)
    dec_ev = exo_worker._evaluate_and_export_microlensing(
        "ROMAN_LIVE_EXPORT_1",
        t_ev,
        f_ev,
        e_ev,
        out_rom,
        fit_telescop="ROMAN",
        scan_mode="roman_mast",
        ml_sampler="emcee",
        is_simulated=False,
    )
    assert dec_ev == "ffp_candidate"
    roman_perm_dir = tmp_path / "rom_perm" / "exports" / "permanent" / "roman"
    sim_perm_dir = tmp_path / "rom_perm" / "exports" / "permanent" / "simulated"
    assert (roman_perm_dir / "hlsp_exo_roman_live_export_1.fits").is_file()
    assert (roman_perm_dir / "ROMAN_LIVE_EXPORT_1.png").is_file()
    assert (roman_perm_dir / "ROMAN_LIVE_EXPORT_1_corner.png").is_file()
    assert list(sim_perm_dir.iterdir()) == []
    csv_rom = (tmp_path / "rom_perm" / "candidates.csv").read_text()
    assert "permanent/roman/ROMAN_LIVE_EXPORT_1.png" in csv_rom
    assert "permanent/roman/hlsp_exo_roman_live_export_1.fits" in csv_rom


def test_roman_175_and_12161_guards_and_twosided_ffp():
    """Verify ROMAN_175/ROMAN_12161 false positives are blocked while genuine two-sided FFPs pass."""
    from server import exo_worker
    from xworlds import microlensing_math

    # 1. ROMAN_175-like curve: deep negative drop (A=0.22, z=-11.5) and oscillating high reduced_chi2=22.18
    t_175 = np.linspace(61200.0, 61214.0, 15, dtype=np.float64)
    f_175 = np.array(
        [1.00, 1.03, 0.96, 1.15, 0.85, 1.12, 0.22, 1.18, 0.82, 1.10, 0.88, 1.04, 0.97, 1.02, 0.99],
        dtype=np.float64,
    )
    e_175 = np.full(15, 0.0678, dtype=np.float64)
    m_175 = np.ones(15, dtype=np.float64)
    m_175[5] = 1.65
    m_175[6] = 1.95
    m_175[7] = 1.65
    cls_175 = microlensing_math.classify_microlensing_event(
        t_175,
        f_175,
        e_175,
        {
            "t0_days": 61206.0,
            "tE_days": 1.2,
            "tE_err": 0.4,
            "u0": 0.55,
            "fs": 1.0,
            "fb": 0.0,
            "reduced_chi2": 22.18,
            "delta_chi2_vs_flat": 120.0,
            "max_mag": float(np.max(f_175)),
            "err_scale_k": 1.0,
        },
        m_175,
    )
    assert cls_175["z_min_unity"] <= -5.0
    assert cls_175["decision"] != "microlensing_anomaly"
    assert cls_175["is_core_anomaly"] is False

    # 2. ROMAN_12161-like curve: A_min=0.706 (z=-7.3) rising to A=1.566 directly into a 13.87-day gap
    t_12161 = np.array(
        [
            61200.00, 61200.05, 61200.10, 61200.15, 61200.20,
            61200.25, 61200.30, 61200.35, 61200.40, 61200.45,
            61200.50, 61200.55, 61200.60,
            61214.47, 61214.52,
        ],
        dtype=np.float64,
    )
    f_12161 = np.array(
        [
            1.00, 0.99, 1.01, 0.98, 1.02,
            0.99, 0.706, 1.01, 1.03, 1.08,
            1.18, 1.35, 1.566,
            1.00, 0.99,
        ],
        dtype=np.float64,
    )
    e_12161 = np.full(15, 0.04027, dtype=np.float64)
    m_12161 = np.ones(15, dtype=np.float64)
    m_12161[12] = 1.57
    p_12161 = {
        "t0_days": 61200.90,
        "tE_days": 0.05,
        "tE_err": 0.03,
        "u0": 0.09,
        "fs": 1.0,
        "fb": 0.0,
        "reduced_chi2": 5.95,
        "delta_chi2_vs_flat": 140.0,
        "max_mag": 1.566,
        "a_max_model": 11.01,
        "err_scale_k": 1.0,
    }
    cls_12161 = microlensing_math.classify_microlensing_event(
        t_12161, f_12161, e_12161, p_12161, m_12161
    )
    assert cls_12161["z_min_unity"] <= -5.0
    assert cls_12161["has_two_sided_bracket"] is False
    assert cls_12161["a_max_model"] > 10.0
    assert cls_12161["decision"] != "ffp_candidate"
    assert cls_12161["decision"] != "microlensing_anomaly"
    assert cls_12161["is_ffp"] is False

    enr_12161 = exo_worker.compute_microlensing_physics_enrichment(
        {
            "t_sorted": t_12161,
            "flux_norm": f_12161,
            "err_norm": e_12161,
            "t0_days": 61200.90,
            "u0": 0.09,
            "tE_days": 0.05,
            "tE_err": 0.03,
            "fb": 0.0,
            "reduced_chi2": 5.95,
            "max_mag": 1.566,
            "a_max_model": 11.01,
            "delta_chi2_vs_flat": 140.0,
        },
        cls_12161,
        cls_12161["decision"],
    )
    assert enr_12161["short_ffp_flag"] is False
    assert enr_12161["short_ffp_decision"] == "not_short_ffp"

    # 3. Genuine two-sided high-SNR short-timescale FFP still triggers ffp_candidate and short_ffp_flag
    t_ffp = np.linspace(61200.0, 61214.0, 29, dtype=np.float64)
    u_ffp = np.sqrt((0.20 ** 2) + (((t_ffp - 61207.0) / 1.2) ** 2))
    a_ffp = ((u_ffp ** 2) + 2.0) / (u_ffp * np.sqrt((u_ffp ** 2) + 4.0))
    f_ffp = 0.85 * a_ffp + 0.15
    e_ffp = np.full(len(t_ffp), 0.015, dtype=np.float64)
    fit_ffp = microlensing_math.fit_pspl_emcee(t_ffp, f_ffp, e_ffp, seed=42)
    cls_ffp = microlensing_math.classify_microlensing_event(
        fit_ffp["t_sorted"], fit_ffp["flux_norm"], fit_ffp["err_norm"], fit_ffp, fit_ffp["pspl_model"]
    )
    assert cls_ffp["has_two_sided_bracket"] is True
    assert cls_ffp["decision"] == "ffp_candidate"
    assert cls_ffp["is_ffp"] is True
    enr_ffp = exo_worker.compute_microlensing_physics_enrichment(fit_ffp, cls_ffp, cls_ffp["decision"])
    assert enr_ffp["short_ffp_flag"] is True


def test_roman_175_single_epoch_wall_unblended_peak_guard_and_twosided_ffp():
    """Verify ROMAN_175 13-point live false positive is blocked while two-sided FFPs pass."""
    from server import exo_worker
    from xworlds import microlensing_math

    # Exact ROMAN_175 live pattern:
    # 1 positive outlier (+0.0003 d, A=1.6156, z=+7.20), 1 negative dip (+0.0280 d, A=0.6896, z=-4.07),
    # 1 noise point (z=+1.23), and 10 flat v02 epochs (|z| <= 0.81), zero pre-peak epochs.
    t0_175 = 61200.0
    t_175 = np.array(
        [
            t0_175 + 0.0003,
            t0_175 + 0.0280,
            t0_175 + 0.0557,
            t0_175 + 14.00,
            t0_175 + 14.05,
            t0_175 + 14.10,
            t0_175 + 14.15,
            t0_175 + 14.20,
            t0_175 + 14.25,
            t0_175 + 14.30,
            t0_175 + 14.35,
            t0_175 + 14.40,
            t0_175 + 14.45,
        ],
        dtype=np.float64,
    )
    e_175 = np.array(
        [
            0.6156 / 7.20,
            0.3104 / 4.07,
            0.0800,
            0.0500, 0.0500, 0.0500, 0.0500, 0.0500,
            0.0500, 0.0500, 0.0500, 0.0500, 0.0500,
        ],
        dtype=np.float64,
    )
    f_175 = np.array(
        [
            1.6156,
            0.6896,
            1.0 + (1.23 * 0.0800),
            1.0 + (0.40 * 0.0500),
            1.0 - (0.35 * 0.0500),
            1.0 + (0.81 * 0.0500),
            1.0 - (0.60 * 0.0500),
            1.0 + (0.20 * 0.0500),
            1.0 - (0.15 * 0.0500),
            1.0 + (0.50 * 0.0500),
            1.0 - (0.75 * 0.0500),
            1.0 + (0.10 * 0.0500),
            1.0 - (0.25 * 0.0500),
        ],
        dtype=np.float64,
    )
    m_175 = np.ones(13, dtype=np.float64)
    m_175[0] = 1.6156
    p_175 = {
        "t0_days": t0_175,
        "tE_days": 0.05,
        "tE_err": 0.03,
        "u0": 0.0136,
        "fs": 0.0085,
        "fb": 0.9915,
        "reduced_chi2": 2.311,
        "delta_chi2_vs_flat": 70.0,
        "max_mag": 1.6156,
        "fspl_peak_mag": 65.834,
        "err_scale_k": 1.0,
    }
    cls_175 = microlensing_math.classify_microlensing_event(t_175, f_175, e_175, p_175, m_175)
    assert cls_175["n_pos_3sig"] == 1
    assert cls_175["has_two_sided_bracket"] is False
    assert cls_175["a_unblended_peak"] > 65.0
    assert cls_175["decision"] != "ffp_candidate"
    assert cls_175["is_ffp"] is False

    fit_175 = dict(p_175)
    fit_175["t_sorted"] = t_175
    fit_175["flux_norm"] = f_175
    fit_175["err_norm"] = e_175
    enr_175 = exo_worker.compute_microlensing_physics_enrichment(fit_175, cls_175, cls_175["decision"])
    assert enr_175["short_ffp_flag"] is False
    assert enr_175["short_ffp_decision"] == "not_short_ffp"
    assert enr_175["fspl_peak_mag"] > 60.0

    # Individual guard checks in classify_microlensing_event:
    # 1) Single positive outlier rejected even when bracketed with good t_E and reduced_chi2
    t_br = np.linspace(61199.0, 61201.0, 13, dtype=np.float64)
    f_one = np.ones(13, dtype=np.float64)
    f_one[6] = 1.62
    e_one = np.full(13, 0.086, dtype=np.float64)
    cls_one = microlensing_math.classify_microlensing_event(
        t_br,
        f_one,
        e_one,
        {
            "t0_days": 61200.0,
            "tE_days": 0.8,
            "tE_err": 0.1,
            "u0": 0.5,
            "fs": 1.0,
            "fb": 0.0,
            "reduced_chi2": 1.1,
            "delta_chi2_vs_flat": 60.0,
            "max_mag": 1.62,
            "err_scale_k": 1.0,
        },
        np.ones(13, dtype=np.float64),
    )
    assert cls_one["has_two_sided_bracket"] is True
    assert cls_one["n_pos_3sig"] == 1
    assert cls_one["is_ffp"] is False
    assert cls_one["decision"] != "ffp_candidate"

    # 2) Unbracketed prior-wall fit (t_E <= 0.06 d) rejected even with >= 2 positive 3-sigma epochs and reduced_chi2 <= 3.0
    f_two_unbr = np.ones(13, dtype=np.float64)
    f_two_unbr[0] = 1.62
    f_two_unbr[1] = 1.35
    e_two_unbr = np.full(13, 0.08, dtype=np.float64)
    cls_wall_unbr = microlensing_math.classify_microlensing_event(
        t_175,
        f_two_unbr,
        e_two_unbr,
        {
            "t0_days": t0_175,
            "tE_days": 0.05,
            "tE_err": 0.03,
            "u0": 0.6,
            "fs": 1.0,
            "fb": 0.0,
            "reduced_chi2": 2.31,
            "delta_chi2_vs_flat": 70.0,
            "max_mag": 1.62,
            "err_scale_k": 1.0,
        },
        np.ones(13, dtype=np.float64),
    )
    assert cls_wall_unbr["n_pos_3sig"] == 2
    assert cls_wall_unbr["has_two_sided_bracket"] is False
    assert cls_wall_unbr["is_ffp"] is False
    assert cls_wall_unbr["decision"] != "ffp_candidate"

    # 3) Tiny blend fraction cannot hide 65.8x unblended peak extrapolation when unbracketed
    cls_blend_hide = microlensing_math.classify_microlensing_event(
        t_175,
        f_two_unbr,
        e_two_unbr,
        {
            "t0_days": t0_175,
            "tE_days": 0.25,
            "tE_err": 0.05,
            "u0": 0.0136,
            "fs": 0.0085,
            "fb": 0.9915,
            "reduced_chi2": 1.4,
            "delta_chi2_vs_flat": 70.0,
            "max_mag": 1.62,
            "fspl_peak_mag": 65.8,
            "err_scale_k": 1.0,
        },
        m_175,
    )
    assert cls_blend_hide["n_pos_3sig"] == 2
    assert cls_blend_hide["has_two_sided_bracket"] is False
    assert cls_blend_hide["a_unblended_peak"] > 65.0
    assert cls_blend_hide["is_ffp"] is False
    assert cls_blend_hide["decision"] != "ffp_candidate"

    # Genuine two-sided short-timescale FFP with >= 2 epochs at z >= 3.0 still triggers ffp_candidate and short_ffp_flag
    t_gen = np.linspace(61200.0, 61214.0, 29, dtype=np.float64)
    u_gen = np.sqrt((0.22 ** 2) + (((t_gen - 61207.0) / 1.0) ** 2))
    a_gen = ((u_gen ** 2) + 2.0) / (u_gen * np.sqrt((u_gen ** 2) + 4.0))
    f_gen = (0.85 * a_gen) + 0.15
    e_gen = np.full(len(t_gen), 0.02, dtype=np.float64)
    fit_gen = microlensing_math.fit_pspl_emcee(t_gen, f_gen, e_gen, seed=42)
    cls_gen = microlensing_math.classify_microlensing_event(
        fit_gen["t_sorted"], fit_gen["flux_norm"], fit_gen["err_norm"], fit_gen, fit_gen["pspl_model"]
    )
    assert cls_gen["n_pos_3sig"] >= 2
    assert cls_gen["has_two_sided_bracket"] is True
    assert cls_gen["decision"] == "ffp_candidate"
    assert cls_gen["is_ffp"] is True
    enr_gen_pt = exo_worker.compute_microlensing_physics_enrichment(fit_gen, cls_gen, cls_gen["decision"])
    assert enr_gen_pt["short_ffp_flag"] is True
    enr_gen_fs = exo_worker.compute_microlensing_physics_enrichment(fit_gen, cls_gen, cls_gen["decision"], rho=0.12)
    assert enr_gen_fs["short_ffp_flag"] is True
    assert enr_gen_fs["short_ffp_decision"] == "short_ffp_finite_source"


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



