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


