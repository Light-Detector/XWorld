"""Offline unit tests for Roman MAST metadata queries and Parquet light-curve ingestion."""

from unittest.mock import MagicMock, patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from astropy import units as u
from astropy.table import Table

from xworlds import data_fetch


def test_query_roman_mast_clamps_radius_and_cleans_records():
    """Verify >30 arcmin radius clamping, optical_element mapping, and clean dict output."""
    mock_table = Table(
        {
            "fileSetName": ["r0001_wfi_f146", "r0002_wfi_f146", "r0003_wfi_f146"],
            "optical_element": ["F146", "F146", "F087"],
            "productLevel": ["4", "4", "2"],
            "program_category": ["CCS", "CCS", "GI"],
            "ra": np.ma.masked_array([268.91, 268.92, 0.0], mask=[False, False, True]),
            "dec": [-28.11, float("nan"), -28.12],
            "tag": [b"gbtds", b"gbtds", b"other"],
        }
    )
    mock_client = MagicMock()
    mock_client.query_criteria.return_value = mock_table

    with patch("astroquery.mast.MastMissions", return_value=mock_client) as mock_cls:
        records = data_fetch.query_roman_mast(
            268.91,
            -28.11,
            radius_arcmin=75.0,
            mission="roman_wfi",
            filters="F146",
            max_rows=2,
            productLevel="4",
            program_category="CCS",
        )

    mock_cls.assert_called_once_with(mission="roman_wfi")
    kwargs = mock_client.query_criteria.call_args.kwargs
    assert kwargs["radius"].to_value(u.arcmin) == pytest.approx(30.0)
    assert kwargs["limit"] == 2
    assert kwargs["optical_element"] == "F146"
    assert kwargs["productLevel"] == "4"
    assert kwargs["program_category"] == "CCS"
    assert "268.910000 -28.110000" == kwargs["coordinates"]

    assert len(records) == 2
    assert records[0]["fileSetName"] == "r0001_wfi_f146"
    assert records[0]["ra"] == pytest.approx(268.91)
    assert records[0]["tag"] == "gbtds"
    assert records[1]["dec"] is None


def test_query_roman_mast_empty_and_validation():
    """Verify empty responses return [] and invalid coordinates or radius raise ValueError."""
    mock_client = MagicMock()
    mock_client.query_criteria.return_value = Table()

    with patch("astroquery.mast.MastMissions", return_value=mock_client):
        records = data_fetch.query_roman_mast(
            268.91, -28.11, radius_arcmin=12.0, filters=["F146", "F213"], optical_element="F087"
        )
    assert records == []
    # Explicit optical_element in **criteria must not be overwritten by filters.
    assert mock_client.query_criteria.call_args.kwargs["optical_element"] == "F087"
    assert mock_client.query_criteria.call_args.kwargs["radius"].to_value(u.arcmin) == pytest.approx(12.0)

    with pytest.raises(ValueError, match="finite"):
        data_fetch.query_roman_mast(float("nan"), -28.11)
    with pytest.raises(ValueError, match="out of range"):
        data_fetch.query_roman_mast(268.91, -95.0)
    with pytest.raises(ValueError, match="positive"):
        data_fetch.query_roman_mast(268.91, -28.11, radius_arcmin=0.0)


def test_filter_safe_roman_products_table_blocks_asdf_and_oversize():
    """Verify Astropy Table filtering blocks .asdf, oversized, disallowed, and unknown-size rows."""
    products = Table(
        {
            "productFilename": [
                "lc_good.parquet",
                "img_cal.asdf",
                "img_upper.ASDF",
                "img_gz.asdf.gz",
                "lc_huge.parquet",
                "cat_ok.ecsv",
                "notes.csv",
                "readme.txt",
                "raw_cube.fits",
                "lc_no_size.parquet",
            ],
            "dataURI": [
                "mast:ROMAN/lc_good.parquet",
                "mast:ROMAN/img_cal.asdf",
                "mast:ROMAN/img_upper.ASDF",
                "mast:ROMAN/img_gz.asdf.gz",
                "mast:ROMAN/lc_huge.parquet",
                "mast:ROMAN/cat_ok.ecsv",
                "mast:ROMAN/notes.csv",
                "mast:ROMAN/readme.txt",
                "mast:ROMAN/raw_cube.fits",
                "mast:ROMAN/lc_no_size.parquet",
            ],
            "size": np.ma.masked_array(
                [500_000, 1_000, 1_000, 1_000, 100_000_001, 250_000, 10_000, 512, 5_000, 0],
                mask=[False, False, False, False, False, False, False, False, False, True],
            ),
        }
    )

    safe = data_fetch.filter_safe_roman_products(products, max_bytes=100_000_000)
    assert isinstance(safe, Table)
    assert list(safe["productFilename"]) == [
        "lc_good.parquet",
        "cat_ok.ecsv",
        "notes.csv",
        "readme.txt",
    ]


def test_filter_safe_roman_products_dicts_and_explicit_asdf_block():
    """Verify dict filtering blocks .asdf even if listed in allowed_ext or hidden in dataURL."""
    rows = [
        {"filename": "lc_ok.parquet?download=1", "size": 1_024},
        {"filename": "sneaky.parquet", "dataURL": "https://mast.stsci.edu/x/img.asdf?sig=1", "size": 500},
        {"filename": "forced.asdf", "size": 100},
        {"filename": "too_big.csv", "file_size": 150_000_000},
        {"filename": "exact_limit.txt", "size_bytes": 100_000_000},
        {"filename": "negative.parquet", "size": -5},
    ]

    safe = data_fetch.filter_safe_roman_products(
        rows,
        max_bytes=100_000_000,
        allowed_ext=(".parquet", ".csv", ".txt", ".asdf"),
    )
    assert [r["filename"] for r in safe] == ["lc_ok.parquet?download=1", "exact_limit.txt"]

    assert data_fetch.filter_safe_roman_products(None) == []
    with pytest.raises(ValueError, match="positive"):
        data_fetch.filter_safe_roman_products(rows, max_bytes=0)


def _write_test_roman_parquet(path, n_per_target=60):
    rng = np.random.default_rng(123)
    times_a = np.linspace(2461000.0, 2461060.0, n_per_target)
    times_b = np.linspace(2461005.0, 2461065.0, n_per_target)
    flux_a = 1.0 + 0.5 * np.exp(-0.5 * ((times_a - 2461030.0) / 3.0) ** 2)
    flux_b = 2.0 + 0.1 * np.sin(times_b)
    err_a = np.full(n_per_target, 0.01, dtype=np.float64)
    err_b = np.full(n_per_target, 0.02, dtype=np.float64)

    # Shuffle order and inject NaN/Inf/non-positive values for target A.
    flux_a[3] = np.nan
    err_a[7] = 0.0
    times_a[11] = np.inf
    flux_a[15] = -0.25

    t_all = np.concatenate([times_a, times_b])
    f_all = np.concatenate([flux_a, flux_b])
    e_all = np.concatenate([err_a, err_b])
    m_all = 18.0 - 2.5 * np.log10(np.maximum(np.where(np.isfinite(f_all) & (f_all > 0), f_all, 1.0), 1e-6))
    m_all[3] = np.nan
    merr_all = np.full_like(e_all, 0.01)
    merr_all[7] = -0.01
    ids = np.array(["ROMAN_A"] * n_per_target + ["ROMAN_B"] * n_per_target)
    extra_col = rng.normal(0.0, 1.0, len(t_all))

    perm = rng.permutation(len(t_all))
    table = pa.table(
        {
            "target_id": ids[perm],
            "bjd": t_all[perm],
            "psf_flux": f_all[perm],
            "psf_flux_err": e_all[perm],
            "f146_mag": m_all[perm],
            "mag_err": merr_all[perm],
            "unused_payload": extra_col[perm],
        }
    )
    pq.write_table(table, path, row_group_size=40)
    return path


def test_load_roman_parquet_direct_vs_streamed_flux(tmp_path):
    """Verify direct read and streamed iter_batches return identical projected flux curves."""
    pq_path = _write_test_roman_parquet(tmp_path / "roman_lc.parquet", n_per_target=60)
    file_size = pq_path.stat().st_size
    assert file_size > 100

    with patch.object(pq, "read_table", wraps=pq.read_table) as spy_read:
        t_dir, f_dir, e_dir, meta_dir = data_fetch.load_roman_parquet_lightcurve(
            pq_path,
            time_col="bjd",
            flux_col="psf_flux",
            err_col="psf_flux_err",
            max_full_load_bytes=file_size + 1024,
            id_col="target_id",
            target_id="ROMAN_A",
        )
    spy_read.assert_called_once()
    assert spy_read.call_args.kwargs["columns"] == ["bjd", "psf_flux", "psf_flux_err", "target_id"]
    assert meta_dir["streamed"] is False
    assert meta_dir["batches_read"] == 0
    assert "unused_payload" not in meta_dir["projected_columns"]
    assert len(t_dir) == 56  # 60 rows minus 4 injected bad points (NaN, 0 err, Inf, negative flux)
    assert np.all(np.diff(t_dir) >= 0.0)
    assert np.all(np.isfinite(t_dir) & np.isfinite(f_dir) & np.isfinite(e_dir))
    assert np.all((f_dir > 0.0) & (e_dir > 0.0))

    # Force streaming via a tiny max_full_load_bytes threshold and small batch_size.
    orig_read_table = pq.read_table
    with patch.object(pq, "read_table", side_effect=AssertionError("read_table must not run when streaming")):
        t_str, f_str, e_str, meta_str = data_fetch.load_roman_parquet_lightcurve(
            pq_path,
            time_col="bjd",
            flux_col="psf_flux",
            err_col="psf_flux_err",
            max_full_load_bytes=16,
            batch_size=25,
            id_col="target_id",
            target_id="ROMAN_A",
        )
    assert orig_read_table is not None
    assert meta_str["streamed"] is True
    assert meta_str["batches_read"] == 5  # ceil(120 / 25)
    assert meta_str["projected_columns"] == ["bjd", "psf_flux", "psf_flux_err", "target_id"]
    np.testing.assert_allclose(t_str, t_dir)
    np.testing.assert_allclose(f_str, f_dir)
    np.testing.assert_allclose(e_str, e_dir)


def test_load_roman_parquet_mag_streamed_and_minimal_projection(tmp_path):
    """Verify mag->flux conversion matches across direct/streamed modes and skips id_col when unused."""
    pq_path = _write_test_roman_parquet(tmp_path / "roman_mag.parquet", n_per_target=50)

    t_dir, f_dir, e_dir, meta_dir = data_fetch.load_roman_parquet_lightcurve(
        pq_path,
        time_col="bjd",
        mag_col="f146_mag",
        err_col="mag_err",
        max_full_load_bytes=10_000_000,
        target_id="ROMAN_B",
    )
    t_str, f_str, e_str, meta_str = data_fetch.load_roman_parquet_lightcurve(
        pq_path,
        time_col="bjd",
        mag_col="f146_mag",
        err_col="mag_err",
        max_full_load_bytes=10,
        batch_size=30,
        target_id="ROMAN_B",
    )
    assert meta_dir["streamed"] is False
    assert meta_str["streamed"] is True
    assert meta_str["batches_read"] == 4  # ceil(100 / 30)
    assert meta_dir["mag_ref"] == pytest.approx(meta_str["mag_ref"])
    assert np.median(f_str) == pytest.approx(1.0)
    np.testing.assert_allclose(t_str, t_dir)
    np.testing.assert_allclose(f_str, f_dir)
    np.testing.assert_allclose(e_str, e_dir)

    # Without target_id, id_col must not be projected.
    t_all, f_all, e_all, meta_all = data_fetch.load_roman_parquet_lightcurve(
        pq_path,
        max_full_load_bytes=10_000_000,
    )
    assert "target_id" not in meta_all["projected_columns"]
    assert "unused_payload" not in meta_all["projected_columns"]
    assert len(t_all) == len(f_all) == len(e_all) == 96

    # Missing file and missing target return expected behaviors.
    t_empty, f_empty, e_empty, meta_empty = data_fetch.load_roman_parquet_lightcurve(
        pq_path,
        time_col="bjd",
        flux_col="psf_flux",
        target_id="DOES_NOT_EXIST",
    )
    assert len(t_empty) == len(f_empty) == len(e_empty) == 0
    assert meta_empty["n_points"] == 0

    with pytest.raises(FileNotFoundError):
        data_fetch.load_roman_parquet_lightcurve(tmp_path / "missing.parquet")
    with pytest.raises(ValueError, match="not found in Parquet schema"):
        data_fetch.load_roman_parquet_lightcurve(pq_path, time_col="no_such_time")


def test_list_roman_products_safe_and_raw():
    """Verify list_roman_products accepts dicts/strings, deduplicates IDs, and filters unsafe files."""
    mock_products = Table(
        {
            "productFilename": ["lc_01.parquet", "img_01.asdf", "lc_big.parquet", "cat_01.ecsv"],
            "dataURI": [
                "mast:ROMAN/lc_01.parquet",
                "mast:ROMAN/img_01.asdf",
                "mast:ROMAN/lc_big.parquet",
                "mast:ROMAN/cat_01.ecsv",
            ],
            "size": [250_000, 1_000, 200_000_000, 50_000],
        }
    )
    mock_client = MagicMock()
    mock_client.get_product_list.return_value = mock_products

    datasets = [
        {"fileSetName": "r0001_wfi_f146", "optical_element": "F146"},
        {"fileSetName": "r0001_wfi_f146", "optical_element": "F146"},
        {"fileSetName": "  "},
        {"fileSetName": "r0002_wfi_f146", "optical_element": "F146"},
    ]

    with patch("astroquery.mast.MastMissions", return_value=mock_client) as mock_cls:
        safe_prods = data_fetch.list_roman_products(datasets, mission="roman_wfi", safe_only=True)
        raw_prods = data_fetch.list_roman_products(["r0001_wfi_f146"], safe_only=False)

    assert mock_cls.call_args_list[0].kwargs == {"mission": "roman_wfi"}
    assert mock_client.get_product_list.call_args_list[0].args == (["r0001_wfi_f146", "r0002_wfi_f146"],)
    assert [p["productFilename"] for p in safe_prods] == ["lc_01.parquet", "cat_01.ecsv"]
    assert len(raw_prods) == 4
    assert data_fetch.list_roman_products([{"fileSetName": ""}]) == []
    assert data_fetch.list_roman_products(None) == []

