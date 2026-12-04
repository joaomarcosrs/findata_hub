from pathlib import Path

import polars as pl
import pytest

from findata_hub.bronze import BronzeError
from findata_hub.pipeline import (
    IngestResult,
    TransformResult,
    ingest,
    ingest_silver,
)

EXPECTED_SILVER_ROWS = 40


def test_ingest_writes_and_skips_existing(
    data_dir: Path,
    cfg: dict[str, object],
    source_rows: int,
    vale_sheet: str,
) -> None:
    output = (
        data_dir.parent
        / 'parquet_data'
        / 'vale3'
        / vale_sheet
        / 'bronze.parquet'
    )

    first = ingest(data_dir=data_dir, cfg=cfg)

    assert isinstance(first, IngestResult)
    assert first.bronze.path == output
    assert first.bronze.skipped is False
    assert first.bronze.rows == source_rows
    assert output.exists()

    second = ingest(data_dir=data_dir, cfg=cfg)

    assert second.bronze.path == output
    assert second.bronze.skipped is True
    assert second.bronze.rows == source_rows


def test_ingest_force_rewrites(
    data_dir: Path,
    cfg: dict[str, object],
) -> None:
    first = ingest(data_dir=data_dir, cfg=cfg)
    first.bronze.path.write_bytes(b'broken')

    second = ingest(data_dir=data_dir, cfg=cfg, force=True)

    assert second.bronze.skipped is False
    assert second.bronze.rows == first.bronze.rows
    assert pl.read_parquet(second.bronze.path).height == first.bronze.rows


def test_ingest_requires_cfg(data_dir: Path) -> None:
    with pytest.raises(ValueError, match='Config is required'):
        ingest(data_dir=data_dir)


def test_ingest_requires_source_file(
    data_dir: Path,
    vale_sheet: str,
) -> None:
    cfg = {
        'company': {'ticker': 'VALE3'},
        'income_statement': {'sheet': vale_sheet},
    }

    with pytest.raises(ValueError, match='file'):
        ingest(data_dir=data_dir, cfg=cfg)


def test_ingest_requires_non_empty_config_values(
    data_dir: Path,
    vale_sheet: str,
) -> None:
    cfg = {
        'company': {'ticker': 'VALE3', 'file': ''},
        'income_statement': {'sheet': vale_sheet},
    }

    with pytest.raises(ValueError, match='file'):
        ingest(data_dir=data_dir, cfg=cfg)


def test_ingest_missing_source_raises_bronze_error(
    data_dir: Path,
    vale_sheet: str,
) -> None:
    cfg = {
        'company': {'ticker': 'VALE3', 'file': 'missing.xlsx'},
        'income_statement': {'sheet': vale_sheet},
    }

    with pytest.raises(BronzeError):
        ingest(data_dir=data_dir, cfg=cfg)


def test_ingest_silver_after_bronze(
    data_dir: Path,
    silver_cfg: dict[str, object],
) -> None:
    bronze = ingest(data_dir=data_dir, cfg=silver_cfg)
    result = ingest_silver(bronze.bronze.path, cfg=silver_cfg)

    assert isinstance(result, TransformResult)
    assert result.silver.path == bronze.bronze.path.with_name('silver.parquet')
    assert result.silver.rows == EXPECTED_SILVER_ROWS
    assert result.silver.skipped is False


def test_ingest_silver_requires_cfg(
    data_dir: Path,
    silver_cfg: dict[str, object],
) -> None:
    bronze = ingest(data_dir=data_dir, cfg=silver_cfg)

    with pytest.raises(ValueError, match='Config is required'):
        ingest_silver(bronze.bronze.path)
