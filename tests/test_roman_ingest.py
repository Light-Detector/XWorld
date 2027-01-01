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


def _write_test_roman_catalog_parquet(path, n_rows=45):
    ra_base = np.full(n_rows, 268.9100, dtype=np.float64)
    dec_base = np.full(n_rows, -28.1100, dtype=np.float64)
    ra_psf = ra_base.copy()
    dec_psf = dec_base.copy()
    is_ext = np.zeros(n_rows, dtype=bool)
    psf_flags = np.zeros(n_rows, dtype=np.int32)
    det_sig = np.linspace(5.0, 50.0, n_rows)

    # Place row 0 very close via fallback ra/dec (null ra_psf/dec_psf)
    ra_psf[0] = np.nan
    dec_psf[0] = np.nan
    ra_base[0] = 268.91005
    dec_base[0] = -28.11000

    # Place row 1 inside cone (2 arcsec away), point source, clean flag
    ra_psf[1] = 268.9100
    dec_psf[1] = -28.1100 + (2.0 / 3600.0)

    # Place row 2 inside cone (1 arcsec) but extended -> dropped by point_sources_only
    dec_psf[2] = -28.1100 + (1.0 / 3600.0)
    is_ext[2] = True

    # Place row 3 inside cone (1.5 arcsec) but flagged PSF -> dropped by point_sources_only
    dec_psf[3] = -28.1100 + (1.5 / 3600.0)
    psf_flags[3] = 4

    # Place rows 4..n_rows-1 outside the 5 arcsec cone (30+ arcsec away)
    dec_psf[4:] = -28.1100 + np.linspace(30.0, 120.0, n_rows - 4) / 3600.0

    labels = ["SRC_" + str(i).zfill(3) for i in range(n_rows)]
    table = pa.table(
        {
            "label": labels,
            "ra": ra_base,
            "dec": dec_base,
            "ra_psf": ra_psf,
            "dec_psf": dec_psf,
            "ra_psf_err": np.full(n_rows, 0.001),
            "dec_psf_err": np.full(n_rows, 0.001),
            "fwhm": np.full(n_rows, 0.11),
            "psf_flux": np.full(n_rows, 100.0),
            "psf_flux_err": np.full(n_rows, 1.0),
            "psf_flags": psf_flags,
            "psf_gof": np.full(n_rows, 1.0),
            "psf_cfit": np.full(n_rows, 0.0),
            "kron_abmag": np.full(n_rows, 20.5),
            "kron_abmag_err": np.full(n_rows, 0.02),
            "kron_flux": np.full(n_rows, 95.0),
            "kron_flux_err": np.full(n_rows, 1.5),
            "aper_bkg_flux": np.full(n_rows, 2.0),
            "nn_label": ["NN_" + str(i) for i in range(n_rows)],
            "nn_distance": np.full(n_rows, 0.8),
            "is_extended": is_ext,
            "det_significance": det_sig,
            "dust_ebv": np.full(n_rows, 0.4),
            "warning_flags": np.zeros(n_rows, dtype=np.int32),
            "image_flags": np.zeros(n_rows, dtype=np.int32),
            "image_flags2": np.zeros(n_rows, dtype=np.int32),
            "unused_extra_col": np.arange(n_rows, dtype=np.int64),
            "unused_blob": ["blob"] * n_rows,
        }
    )
    pq.write_table(table, path, row_group_size=15)
    return path


def test_load_roman_source_catalog_projection_cone_and_streaming(tmp_path):
    """Verify L4 catalog column projection, cone fallback, point_sources_only, and streaming."""
    cat_path = _write_test_roman_catalog_parquet(tmp_path / "roman_l4_cat.parquet", n_rows=45)
    file_size = cat_path.stat().st_size

    with patch.object(pq, "read_table", wraps=pq.read_table) as spy_read:
        rows_dir, meta_dir = data_fetch.load_roman_source_catalog(
            cat_path,
            ra_deg=268.9100,
            dec_deg=-28.1100,
            radius_arcsec=5.0,
            point_sources_only=True,
            max_rows=10,
            max_full_load_bytes=file_size + 1024,
        )
    spy_read.assert_called_once()
    proj_cols = spy_read.call_args.kwargs["columns"]
    assert "unused_extra_col" not in proj_cols
    assert "unused_blob" not in proj_cols
    assert "ra_psf" in proj_cols and "psf_flags" in proj_cols and "is_extended" in proj_cols
    assert meta_dir["streamed"] is False
    assert meta_dir["total_matched"] == 2
    assert [r["label"] for r in rows_dir] == ["SRC_000", "SRC_001"]
    assert rows_dir[0]["sep_arcsec"] < rows_dir[1]["sep_arcsec"]

    # Force streaming via tiny max_full_load_bytes and verify check_ram_limit() runs per batch.
    with patch.object(pq, "read_table", side_effect=AssertionError("read_table must not run when streaming")):
        with patch.object(data_fetch.config, "check_ram_limit", return_value=True) as spy_ram:
            rows_str, meta_str = data_fetch.load_roman_source_catalog(
                cat_path,
                ra_deg=268.9100,
                dec_deg=-28.1100,
                radius_arcsec=5.0,
                point_sources_only=True,
                max_rows=10,
                max_full_load_bytes=16,
                batch_size=15,
            )
    assert meta_str["streamed"] is True
    assert meta_str["batches_read"] == 3
    assert spy_ram.call_count == 3
    assert [r["label"] for r in rows_str] == ["SRC_000", "SRC_001"]

    # Without cone filter, sort by det_significance descending and cap to max_rows.
    top_rows, top_meta = data_fetch.load_roman_source_catalog(
        cat_path,
        point_sources_only=False,
        max_rows=3,
    )
    assert top_meta["returned_rows"] == 3
    assert top_rows[0]["det_significance"] > top_rows[1]["det_significance"] > top_rows[2]["det_significance"]
    assert top_rows[0]["label"] == "SRC_044"

    with pytest.raises(FileNotFoundError):
        data_fetch.load_roman_source_catalog(tmp_path / "missing_cat.parquet")
    with pytest.raises(ValueError, match="together"):
        data_fetch.load_roman_source_catalog(cat_path, ra_deg=268.91)
    with pytest.raises(ValueError, match="positive"):
        data_fetch.load_roman_source_catalog(cat_path, max_rows=0)


def _write_visit_catalog_parquet(path, rows):
    table = pa.table(
        {
            "label": [r["label"] for r in rows],
            "ra": [r["ra"] for r in rows],
            "dec": [r["dec"] for r in rows],
            "ra_psf": [r["ra_psf"] for r in rows],
            "dec_psf": [r["dec_psf"] for r in rows],
            "psf_flux": [r["psf_flux"] for r in rows],
            "psf_flux_err": [r["psf_flux_err"] for r in rows],
            "psf_flags": [r.get("psf_flags", 0) for r in rows],
            "is_extended": [r.get("is_extended", False) for r in rows],
            "dust_ebv": [r.get("dust_ebv", 0.35) for r in rows],
            "nn_distance": [r.get("nn_distance", 0.9) for r in rows],
            "det_significance": [r.get("det_significance", 25.0) for r in rows],
        }
    )
    pq.write_table(table, path)
    return path


def test_build_roman_multivisit_lightcurves_matching_and_sorting(tmp_path):
    """Verify <=0.05\" jitter matching, >radius rejection, chronological sorting, and min_visits."""
    ra0, dec0 = 268.9100, -28.1100
    arcsec_deg = 1.0 / 3600.0
    cos_dec = float(np.cos(np.radians(dec0)))

    # Anchor coordinates for 3 stars:
    # S_ALL: observed in all 3 visits with <= 0.04" jitter
    # S_TWO: observed in visits 1 and 3 only (shifted 0.40" in visit 2 -> rejected)
    # S_ONE: observed only in visit 1 (shifted 0.50" in visits 2 & 3 -> dropped by min_visits=2)
    v1_path = _write_visit_catalog_parquet(
        tmp_path / "visit1_cat.parquet",
        [
            {"label": "S_ALL", "ra": ra0, "dec": dec0, "ra_psf": ra0, "dec_psf": dec0, "psf_flux": 100.0, "psf_flux_err": 1.0, "dust_ebv": 0.42, "nn_distance": 0.75},
            {"label": "S_TWO", "ra": ra0 + 0.002, "dec": dec0, "ra_psf": ra0 + 0.002, "dec_psf": dec0, "psf_flux": 50.0, "psf_flux_err": 0.8},
            {"label": "S_ONE", "ra": ra0, "dec": dec0 + 0.002, "ra_psf": ra0, "dec_psf": dec0 + 0.002, "psf_flux": 25.0, "psf_flux_err": 0.5},
        ],
    )
    # Visit 2 (middle epoch, intentionally passed out of order in visit_entries)
    v2_path = _write_visit_catalog_parquet(
        tmp_path / "visit2_cat.parquet",
        [
            # Small 0.04" jitter -> matched
            {"label": "V2_ALL", "ra": ra0, "dec": dec0, "ra_psf": ra0 + (0.03 * arcsec_deg / cos_dec), "dec_psf": dec0 + (0.02 * arcsec_deg), "psf_flux": 140.0, "psf_flux_err": 1.2},
            # Shifted 0.40" > 0.15" -> rejected
            {"label": "V2_TWO_FAR", "ra": ra0 + 0.002, "dec": dec0 + (0.40 * arcsec_deg), "ra_psf": ra0 + 0.002, "dec_psf": dec0 + (0.40 * arcsec_deg), "psf_flux": 999.0, "psf_flux_err": 1.0},
            # Extended source sitting right on S_ONE -> filtered by point_sources_only=True
            {"label": "V2_ONE_EXT", "ra": ra0, "dec": dec0 + 0.002, "ra_psf": ra0, "dec_psf": dec0 + 0.002, "psf_flux": 500.0, "psf_flux_err": 1.0, "is_extended": True},
        ],
    )
    # Visit 3 (latest epoch)
    v3_path = _write_visit_catalog_parquet(
        tmp_path / "visit3_cat.parquet",
        [
            # Fallback to ra/dec when ra_psf/dec_psf are NaN; 0.05" jitter -> matched
            {"label": "V3_ALL", "ra": ra0 - (0.04 * arcsec_deg / cos_dec), "dec": dec0 + (0.03 * arcsec_deg), "ra_psf": np.nan, "dec_psf": np.nan, "psf_flux": 110.0, "psf_flux_err": 1.1},
            {"label": "V3_TWO", "ra": ra0 + 0.002, "dec": dec0 + (0.02 * arcsec_deg), "ra_psf": ra0 + 0.002, "dec_psf": dec0 + (0.02 * arcsec_deg), "psf_flux": 55.0, "psf_flux_err": 0.9},
            {"label": "V3_ONE_FAR", "ra": ra0, "dec": dec0 + 0.002 + (0.50 * arcsec_deg), "ra_psf": ra0, "dec_psf": dec0 + 0.002 + (0.50 * arcsec_deg), "psf_flux": 80.0, "psf_flux_err": 1.0},
        ],
    )

    # Pass visits unsorted (v3, v1, v2)
    visits = [
        {"path": str(v3_path), "time_mjd": 61202.5, "fileSetName": "fs_v3", "optical_element": "F146"},
        {"path": str(v1_path), "time_mjd": 61200.5, "fileSetName": "fs_v1", "optical_element": "F146"},
        {"path": str(v2_path), "time_mjd": 61201.5, "fileSetName": "fs_v2", "optical_element": "F146"},
    ]

    with patch.object(data_fetch.config, "check_ram_limit", return_value=True) as spy_ram:
        lcs = data_fetch.build_roman_multivisit_lightcurves(
            visits,
            match_radius_arcsec=0.15,
            point_sources_only=True,
            min_visits=2,
            max_stars=50,
            visit_point_sources_only=True,
        )
    assert spy_ram.call_count == 3

    by_label = {meta["label"]: (t, f, e, meta) for t, f, e, meta in lcs}
    assert set(by_label.keys()) == {"S_ALL", "S_TWO"}

    t_all, f_all, e_all, m_all = by_label["S_ALL"]
    np.testing.assert_allclose(t_all, [61200.5, 61201.5, 61202.5])
    np.testing.assert_allclose(f_all, [100.0, 140.0, 110.0])
    np.testing.assert_allclose(e_all, [1.0, 1.2, 1.1])
    assert m_all["visit_count"] == 3
    assert m_all["fileSetName"] == ["fs_v1", "fs_v2", "fs_v3"]
    assert m_all["match_radius_arcsec"] == pytest.approx(0.15)
    assert m_all["anchor_point_sources_only"] is True
    assert m_all["visit_point_sources_only"] is True
    assert m_all["ra_psf"] == pytest.approx(ra0)
    assert m_all["dec_psf"] == pytest.approx(dec0)
    assert m_all["dust_ebv"] == pytest.approx(0.42)
    assert m_all["nn_distance"] == pytest.approx(0.75)

    t_two, f_two, _, m_two = by_label["S_TWO"]
    np.testing.assert_allclose(t_two, [61200.5, 61202.5])
    np.testing.assert_allclose(f_two, [50.0, 55.0])
    assert m_two["fileSetName"] == ["fs_v1", "fs_v3"]

    # min_visits=3 keeps only S_ALL and uses default visit_point_sources_only=False
    lcs_3 = data_fetch.build_roman_multivisit_lightcurves(visits, min_visits=3)
    assert [m["label"] for _, _, _, m in lcs_3] == ["S_ALL"]
    assert lcs_3[0][3]["match_radius_arcsec"] == pytest.approx(0.15)
    assert lcs_3[0][3]["anchor_point_sources_only"] is True
    assert lcs_3[0][3]["visit_point_sources_only"] is False


def test_build_roman_multivisit_lightcurves_recovers_flagged_visit_source(tmp_path):
    """Verify visit_point_sources_only=False retains stars whose psf_flags turn non-zero in visit 1."""
    ra0, dec0 = 268.9100, -28.1100
    arcsec_deg = 1.0 / 3600.0

    v0_path = _write_visit_catalog_parquet(
        tmp_path / "flag_v0.parquet",
        [
            {"label": "S_FLAG_FLIP", "ra": ra0, "dec": dec0, "ra_psf": ra0, "dec_psf": dec0, "psf_flux": 100.0, "psf_flux_err": 1.0, "psf_flags": 0},
            {"label": "S_ANCHOR_FLAGGED", "ra": ra0 + 0.002, "dec": dec0, "ra_psf": ra0 + 0.002, "dec_psf": dec0, "psf_flux": 200.0, "psf_flux_err": 2.0, "psf_flags": 4},
            {"label": "S_WIDE_MATCH", "ra": ra0, "dec": dec0 + 0.002, "ra_psf": ra0, "dec_psf": dec0 + 0.002, "psf_flux": 80.0, "psf_flux_err": 0.9, "psf_flags": 0},
        ],
    )
    v1_path = _write_visit_catalog_parquet(
        tmp_path / "flag_v1.parquet",
        [
            # psf_flags flips to non-zero (8) in visit 1
            {"label": "V1_FLAG_FLIP", "ra": ra0, "dec": dec0 + (0.02 * arcsec_deg), "ra_psf": ra0, "dec_psf": dec0 + (0.02 * arcsec_deg), "psf_flux": 135.0, "psf_flux_err": 1.3, "psf_flags": 8},
            # Clean counterpart for anchor-flagged star -> must stay excluded by anchor point_sources_only=True
            {"label": "V1_ANCHOR_FLAGGED", "ra": ra0 + 0.002, "dec": dec0, "ra_psf": ra0 + 0.002, "dec_psf": dec0, "psf_flux": 210.0, "psf_flux_err": 2.0, "psf_flags": 0},
            # 0.35" offset star -> misses default 0.15", matches 0.50"
            {"label": "V1_WIDE_MATCH", "ra": ra0, "dec": dec0 + 0.002 + (0.35 * arcsec_deg), "ra_psf": ra0, "dec_psf": dec0 + 0.002 + (0.35 * arcsec_deg), "psf_flux": 90.0, "psf_flux_err": 1.0, "psf_flags": 0},
        ],
    )
    visits = [
        {"path": str(v0_path), "time_mjd": 61210.0, "fileSetName": "fs_a", "optical_element": "F146"},
        {"path": str(v1_path), "time_mjd": 61211.0, "fileSetName": "fs_b", "optical_element": "F146"},
    ]

    # Default call: drop_flagged_visit_points=True drops the flagged visit-1 match
    lcs_drop = data_fetch.build_roman_multivisit_lightcurves(visits, min_visits=2)
    assert lcs_drop == []

    # Opt-in drop_flagged_visit_points=False retains stars whose psf_flags flip non-zero in visit 1
    lcs_default = data_fetch.build_roman_multivisit_lightcurves(
        visits,
        min_visits=2,
        drop_flagged_visit_points=False,
    )
    assert len(lcs_default) == 1
    t_arr, f_arr, e_arr, meta = lcs_default[0]
    assert meta["label"] == "S_FLAG_FLIP"
    np.testing.assert_allclose(t_arr, [61210.0, 61211.0])
    np.testing.assert_allclose(f_arr, [100.0, 135.0])
    np.testing.assert_allclose(e_arr, [1.0, 1.3])
    assert meta["match_radius_arcsec"] == pytest.approx(0.15)
    assert meta["anchor_point_sources_only"] is True
    assert meta["visit_point_sources_only"] is False
    assert meta["drop_flagged_visit_points"] is False

    # Passing visit_point_sources_only=True drops the flagged visit-1 match even when drop_flagged_visit_points=False
    lcs_strict = data_fetch.build_roman_multivisit_lightcurves(
        visits,
        point_sources_only=True,
        visit_point_sources_only=True,
        drop_flagged_visit_points=False,
        min_visits=2,
    )
    assert lcs_strict == []

    # Passing match_radius_arcsec=0.50 with drop_flagged_visit_points=False also recovers S_WIDE_MATCH
    lcs_wide = data_fetch.build_roman_multivisit_lightcurves(
        visits,
        match_radius_arcsec=0.50,
        drop_flagged_visit_points=False,
        min_visits=2,
    )
    assert [m["label"] for _, _, _, m in lcs_wide] == ["S_FLAG_FLIP", "S_WIDE_MATCH"]
    assert lcs_wide[1][3]["match_radius_arcsec"] == pytest.approx(0.50)


def test_build_roman_multivisit_ensemble_calibration_and_flagged_drop(tmp_path):
    """Verify ensemble zero-point calibration removes 0.5x step and flagged 0.1x epochs are dropped."""
    ra0, dec0 = 268.9100, -28.1100
    base_fluxes = [50000.0, 65000.0, 80000.0, 100000.0, 120000.0, 140000.0]
    visit_scales = [0.5, 0.5, 1.0, 1.0, 1.0]
    visits = []

    for vi, sc_v in enumerate(visit_scales):
        rows = []
        for si, bf in enumerate(base_fluxes):
            ra_s = ra0 + (0.002 * si)
            dec_s = dec0
            flx = bf * sc_v
            err = (0.01 * bf) * sc_v
            flag = 0
            # Star 0 gets a corrupted 0.1x flagged drop in visit 2
            if vi == 2 and si == 0:
                flx = 0.1 * bf * sc_v
                flag = 8
            # Star 5 gets a real brightening in visit 3 (must not bias median scale)
            if vi == 3 and si == 5:
                flx = 4.0 * bf * sc_v
            rows.append(
                {
                    "label": "ENS_S" + str(si),
                    "ra": ra_s,
                    "dec": dec_s,
                    "ra_psf": ra_s,
                    "dec_psf": dec_s,
                    "psf_flux": flx,
                    "psf_flux_err": err,
                    "psf_flags": flag,
                    "det_significance": 50.0 + si,
                }
            )
        vp = _write_visit_catalog_parquet(tmp_path / ("ens_v" + str(vi) + ".parquet"), rows)
        visits.append(
            {
                "path": str(vp),
                "time_mjd": 61230.0 + float(vi),
                "fileSetName": "ens_fs_" + str(vi),
                "optical_element": "F146",
            }
        )

    lcs_cal = data_fetch.build_roman_multivisit_lightcurves(
        visits,
        min_visits=2,
        ensemble_calibrate=True,
        drop_flagged_visit_points=True,
    )
    by_lbl = {m["label"]: (t, f, e, m) for t, f, e, m in lcs_cal}
    assert len(by_lbl) == 6

    # Star 0 drops the corrupted flagged 0.1x epoch in visit 2 and keeps the 4 clean epochs at 1.0x
    t0, f0, e0, m0 = by_lbl["ENS_S0"]
    np.testing.assert_allclose(t0, [61230.0, 61231.0, 61233.0, 61234.0])
    np.testing.assert_allclose(f0, [base_fluxes[0]] * 4, rtol=1e-6)
    np.testing.assert_allclose(e0, [0.01 * base_fluxes[0]] * 4, rtol=1e-6)
    assert m0["ensemble_calibrated"] is True
    assert m0["visit_scale_min"] == pytest.approx(0.5, rel=1e-6)
    assert m0["visit_scale_max"] == pytest.approx(1.0, rel=1e-6)
    assert m0["drop_flagged_visit_points"] is True

    # Flat comparison star has all 5 epochs aligned after removing the 0.5x step
    t1, f1, _, m1 = by_lbl["ENS_S1"]
    np.testing.assert_allclose(t1, [61230.0, 61231.0, 61232.0, 61233.0, 61234.0])
    np.testing.assert_allclose(f1, [base_fluxes[1]] * 5, rtol=1e-6)
    assert m1["ensemble_calibrated"] is True

    # Disabling calibration and flagged-point dropping preserves raw 0.5x step and 0.1x drop
    lcs_raw = data_fetch.build_roman_multivisit_lightcurves(
        visits,
        min_visits=2,
        ensemble_calibrate=False,
        drop_flagged_visit_points=False,
    )
    raw_by_lbl = {m["label"]: (t, f, e, m) for t, f, e, m in lcs_raw}
    _, f0_raw, _, m0_raw = raw_by_lbl["ENS_S0"]
    assert len(f0_raw) == 5
    assert f0_raw[0] == pytest.approx(0.5 * base_fluxes[0])
    assert f0_raw[2] == pytest.approx(0.1 * base_fluxes[0])
    assert m0_raw["ensemble_calibrated"] is False
    assert m0_raw["visit_scale_min"] == pytest.approx(1.0)
    assert m0_raw["visit_scale_max"] == pytest.approx(1.0)


def test_build_roman_multivisit_drops_extended_visit_points(tmp_path):
    """Verify is_extended=True drop epochs (psf_flags=0) are dropped by default when point_sources_only=True."""
    ra0, dec0 = 268.9100, -28.1100
    v0_path = _write_visit_catalog_parquet(
        tmp_path / "ext_v0.parquet",
        [
            {"label": "EXT_S0", "ra": ra0, "dec": dec0, "ra_psf": ra0, "dec_psf": dec0, "psf_flux": 1000.0, "psf_flux_err": 10.0, "psf_flags": 0, "is_extended": False},
            {"label": "EXT_S1", "ra": ra0 + 0.002, "dec": dec0, "ra_psf": ra0 + 0.002, "dec_psf": dec0, "psf_flux": 1200.0, "psf_flux_err": 12.0, "psf_flags": 0, "is_extended": False},
        ],
    )
    v1_path = _write_visit_catalog_parquet(
        tmp_path / "ext_v1.parquet",
        [
            # ROMAN_175-like deblend split: all flags 0, is_extended=True, corrupted 0.1x flux drop
            {"label": "V1_EXT_S0", "ra": ra0, "dec": dec0, "ra_psf": ra0, "dec_psf": dec0, "psf_flux": 100.0, "psf_flux_err": 10.0, "psf_flags": 0, "is_extended": True},
            {"label": "V1_EXT_S1", "ra": ra0 + 0.002, "dec": dec0, "ra_psf": ra0 + 0.002, "dec_psf": dec0, "psf_flux": 1205.0, "psf_flux_err": 12.0, "psf_flags": 0, "is_extended": False},
        ],
    )
    v2_path = _write_visit_catalog_parquet(
        tmp_path / "ext_v2.parquet",
        [
            {"label": "V2_EXT_S0", "ra": ra0, "dec": dec0, "ra_psf": ra0, "dec_psf": dec0, "psf_flux": 1010.0, "psf_flux_err": 10.0, "psf_flags": 0, "is_extended": False},
            {"label": "V2_EXT_S1", "ra": ra0 + 0.002, "dec": dec0, "ra_psf": ra0 + 0.002, "dec_psf": dec0, "psf_flux": 1195.0, "psf_flux_err": 12.0, "psf_flags": 0, "is_extended": False},
        ],
    )
    visits = [
        {"path": str(v0_path), "time_mjd": 61240.0, "fileSetName": "ext_fs_0", "optical_element": "F146"},
        {"path": str(v1_path), "time_mjd": 61241.0, "fileSetName": "ext_fs_1", "optical_element": "F146"},
        {"path": str(v2_path), "time_mjd": 61242.0, "fileSetName": "ext_fs_2", "optical_element": "F146"},
    ]

    # Default with point_sources_only=True drops the extended 0.1x epoch on v1 while keeping clean visits
    lcs_def = data_fetch.build_roman_multivisit_lightcurves(visits, point_sources_only=True, min_visits=2)
    by_lbl = {m["label"]: (t, f, e, m) for t, f, e, m in lcs_def}
    t0, f0, _, m0 = by_lbl["EXT_S0"]
    np.testing.assert_allclose(t0, [61240.0, 61242.0])
    np.testing.assert_allclose(f0, [1000.0, 1010.0])
    assert m0["drop_extended_visit_points"] is True
    assert len(by_lbl["EXT_S1"][0]) == 3

    # Opt-in drop_extended_visit_points=False preserves recovery of the extended visit row
    lcs_keep = data_fetch.build_roman_multivisit_lightcurves(
        visits,
        point_sources_only=True,
        drop_extended_visit_points=False,
        min_visits=2,
    )
    keep_by_lbl = {m["label"]: (t, f, e, m) for t, f, e, m in lcs_keep}
    t0_k, f0_k, _, m0_k = keep_by_lbl["EXT_S0"]
    np.testing.assert_allclose(t0_k, [61240.0, 61241.0, 61242.0])
    np.testing.assert_allclose(f0_k, [1000.0, 100.0, 1010.0])
    assert m0_k["drop_extended_visit_points"] is False

    # point_sources_only=False defaults drop_extended_visit_points to False
    lcs_nops = data_fetch.build_roman_multivisit_lightcurves(visits, point_sources_only=False, min_visits=2)
    nops_by_lbl = {m["label"]: (t, f, e, m) for t, f, e, m in lcs_nops}
    assert nops_by_lbl["EXT_S0"][3]["drop_extended_visit_points"] is False
    assert len(nops_by_lbl["EXT_S0"][0]) == 3


def test_build_roman_multivisit_lightcurves_visit_not_capped_by_max_stars(tmp_path):
    """Verify subsequent visits use visit_max_rows instead of truncating to anchor max_stars."""
    ra0, dec0 = 268.9100, -28.1100
    v0_path = _write_visit_catalog_parquet(
        tmp_path / "cap_v0.parquet",
        [
            {"label": "S_TARGET", "ra": ra0, "dec": dec0, "ra_psf": ra0, "dec_psf": dec0, "psf_flux": 100.0, "psf_flux_err": 1.0, "det_significance": 100.0},
            {"label": "S_DIM_1", "ra": ra0 + 0.005, "dec": dec0, "ra_psf": ra0 + 0.005, "dec_psf": dec0, "psf_flux": 20.0, "psf_flux_err": 0.5, "det_significance": 20.0},
        ],
    )
    v1_rows = []
    for i in range(5):
        ra_d = ra0 + 0.01 * (i + 1)
        v1_rows.append(
            {
                "label": "V1_BRIGHT_" + str(i),
                "ra": ra_d,
                "dec": dec0,
                "ra_psf": ra_d,
                "dec_psf": dec0,
                "psf_flux": 900.0 + i,
                "psf_flux_err": 2.0,
                "det_significance": 500.0 + i,
            }
        )
    # Matching star has low det_significance so truncating visit 1 to max_stars=1 would drop it.
    v1_rows.append(
        {
            "label": "V1_TARGET",
            "ra": ra0,
            "dec": dec0,
            "ra_psf": ra0,
            "dec_psf": dec0,
            "psf_flux": 120.0,
            "psf_flux_err": 1.1,
            "det_significance": 10.0,
        }
    )
    v1_path = _write_visit_catalog_parquet(tmp_path / "cap_v1.parquet", v1_rows)

    visits = [
        {"path": str(v0_path), "time_mjd": 61220.0, "fileSetName": "fs_c0", "optical_element": "F146"},
        {"path": str(v1_path), "time_mjd": 61221.0, "fileSetName": "fs_c1", "optical_element": "F146"},
    ]

    with patch.object(
        data_fetch,
        "load_roman_source_catalog",
        wraps=data_fetch.load_roman_source_catalog,
    ) as spy_load:
        lcs = data_fetch.build_roman_multivisit_lightcurves(
            visits,
            min_visits=2,
            max_stars=1,
        )

    assert len(spy_load.call_args_list) == 2
    assert spy_load.call_args_list[0].kwargs["max_rows"] == 1
    assert spy_load.call_args_list[1].kwargs["max_rows"] == 50000
    assert len(lcs) == 1
    t_arr, f_arr, e_arr, meta = lcs[0]
    assert meta["label"] == "S_TARGET"
    np.testing.assert_allclose(t_arr, [61220.0, 61221.0])
    np.testing.assert_allclose(f_arr, [100.0, 120.0])
    np.testing.assert_allclose(e_arr, [1.0, 1.1])

    # Explicit small visit_max_rows=1 drops V1_TARGET because V1_BRIGHT_* rank higher.
    lcs_capped = data_fetch.build_roman_multivisit_lightcurves(
        visits,
        min_visits=2,
        max_stars=1,
        visit_max_rows=1,
    )
    assert lcs_capped == []

    with pytest.raises(ValueError, match="visit_max_rows"):
        data_fetch.build_roman_multivisit_lightcurves(visits, visit_max_rows=0)


def test_download_safe_roman_products_blocks_asdf_and_caps(tmp_path):
    """Verify .asdf blocking, .parquet-only filtering, max_files, and max_total_bytes caps."""
    dl_dir = tmp_path / "roman_dl"
    unsafe_only = [
        {"productFilename": "img_01.asdf", "size": 1_000},
        {"productFilename": "img_02.ASDF", "size": 1_000},
        {"productFilename": "sneaky.parquet", "dataURL": "https://mast.stsci.edu/a/b.asdf?sig=1", "size": 1_000},
        {"productFilename": "notes.csv", "size": 1_000},
        {"productFilename": "huge.parquet", "size": 120_000_000},
    ]

    mock_client = MagicMock()
    with patch("astroquery.mast.MastMissions", return_value=mock_client):
        res_empty = data_fetch.download_safe_roman_products(
            unsafe_only,
            dl_dir,
            max_files=5,
            max_bytes_per_file=100_000_000,
            max_total_bytes=150_000_000,
        )
    assert res_empty == []
    mock_client.download_products.assert_not_called()

    def _make_fake_download(target_base):
        def _fake_download(items, *, download_dir=None, flat=False, cache=True, verbose=False):
            assert flat is True
            assert cache is True
            rows = []
            for item in items:
                out_p = target_base / item["filename"]
                out_p.write_bytes(b"parquet-bytes")
                rows.append((str(out_p), "COMPLETE", "", "https://mast.example/" + item["filename"]))
            return Table(rows=rows, names=("Local Path", "Status", "Message", "URL"))
        return _fake_download

    mixed_products = unsafe_only + [
        {"productFilename": "v01_cat.parquet", "size": 30_000_000, "fileSetName": "fs1"},
        {"productFilename": "v02_cat.parquet", "size": 30_000_000, "fileSetName": "fs2"},
        {"productFilename": "v03_cat.parquet", "size": 30_000_000, "fileSetName": "fs3"},
        {"productFilename": "v04_cat.parquet", "size": 30_000_000, "fileSetName": "fs4"},
    ]

    # Cap by max_files=2
    dir_files = tmp_path / "cap_files"
    client_files = MagicMock()
    client_files.download_products.side_effect = _make_fake_download(dir_files)
    with patch("astroquery.mast.MastMissions", return_value=client_files):
        got_files = data_fetch.download_safe_roman_products(
            mixed_products,
            dir_files,
            max_files=2,
            max_bytes_per_file=100_000_000,
            max_total_bytes=150_000_000,
        )
    sent_files = client_files.download_products.call_args.args[0]
    assert [r["filename"] for r in sent_files] == ["v01_cat.parquet", "v02_cat.parquet"]
    assert [r["productFilename"] for r in got_files] == ["v01_cat.parquet", "v02_cat.parquet"]
    assert got_files[0]["local_path"] == str((dir_files / "v01_cat.parquet").resolve())

    # Cap by cumulative max_total_bytes=70 MB (fits 2 x 30 MB = 60 MB, stops before 3rd)
    dir_bytes = tmp_path / "cap_bytes"
    client_bytes = MagicMock()
    client_bytes.download_products.side_effect = _make_fake_download(dir_bytes)
    with patch("astroquery.mast.MastMissions", return_value=client_bytes):
        got_bytes = data_fetch.download_safe_roman_products(
            mixed_products,
            dir_bytes,
            max_files=10,
            max_bytes_per_file=100_000_000,
            max_total_bytes=70_000_000,
        )
    sent_bytes = client_bytes.download_products.call_args.args[0]
    assert [r["filename"] for r in sent_bytes] == ["v01_cat.parquet", "v02_cat.parquet"]
    assert len(got_bytes) == 2

    # Validation and None handling
    assert data_fetch.download_safe_roman_products(None, dl_dir) == []
    with pytest.raises(ValueError, match="max_files"):
        data_fetch.download_safe_roman_products(mixed_products, dl_dir, max_files=0)
    with pytest.raises(ValueError, match="max_bytes_per_file"):
        data_fetch.download_safe_roman_products(mixed_products, dl_dir, max_bytes_per_file=0)
    with pytest.raises(ValueError, match="max_total_bytes"):
        data_fetch.download_safe_roman_products(mixed_products, dl_dir, max_total_bytes=0)


def test_download_safe_roman_products_reuses_cache(tmp_path):
    """Verify existing local .parquet files (flat and nested) are reused without re-downloading."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    v1_cached = cache_dir / "v01_cat.parquet"
    v1_cached.write_bytes(b"cached-v1")
    nested_dir = cache_dir / "mastDownload" / "roman_wfi" / "fs2"
    nested_dir.mkdir(parents=True)
    v2_cached = nested_dir / "v02_cat.parquet"
    v2_cached.write_bytes(b"cached-v2")

    products = [
        {"productFilename": "v01_cat.parquet", "size": 10_000_000, "fileSetName": "fs1"},
        {"productFilename": "v02_cat.parquet", "size": 10_000_000, "fileSetName": "fs2"},
        {"productFilename": "v03_cat.parquet", "size": 10_000_000, "fileSetName": "fs3"},
    ]

    def _dl_only_v3(items, *, download_dir=None, flat=False, cache=True, verbose=False):
        assert [it["filename"] for it in items] == ["v03_cat.parquet"]
        out_p = cache_dir / "v03_cat.parquet"
        out_p.write_bytes(b"downloaded-v3")
        return Table(
            rows=[(str(out_p), "COMPLETE", "", "https://mast.example/v03_cat.parquet")],
            names=("Local Path", "Status", "Message", "URL"),
        )

    client_first = MagicMock()
    client_first.download_products.side_effect = _dl_only_v3
    with patch("astroquery.mast.MastMissions", return_value=client_first):
        first_res = data_fetch.download_safe_roman_products(products, cache_dir)
    client_first.download_products.assert_called_once()
    assert [r["local_path"] for r in first_res] == [
        str(v1_cached.resolve()),
        str(v2_cached.resolve()),
        str((cache_dir / "v03_cat.parquet").resolve()),
    ]

    # Repeat call must not call download_products at all.
    client_repeat = MagicMock()
    with patch("astroquery.mast.MastMissions", return_value=client_repeat):
        repeat_res = data_fetch.download_safe_roman_products(products, cache_dir)
    client_repeat.download_products.assert_not_called()
    assert [r["local_path"] for r in repeat_res] == [r["local_path"] for r in first_res]





