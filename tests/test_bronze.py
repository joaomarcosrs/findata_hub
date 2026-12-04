from pathlib import Path

import polars as pl
import pytest

from findata_hub.bronze import (
    BronzeError,
    BronzeResult,
    count_rows,
    write_bronze,
)


def test_count_rows_reads_parquet(tmp_path: Path) -> None:
    frame = pl.DataFrame({'value': [1, 2, 3]})
    path = tmp_path / 'frame.parquet'
    frame.write_parquet(path)

    assert count_rows(path) == frame.height


def test_count_rows_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(BronzeError):
        count_rows(tmp_path / 'missing.parquet')


def test_write_bronze_persists_raw_rows(
    source_file: Path,
    vale_sheet: str,
    source_rows: int,
    tmp_path: Path,
) -> None:
    output = tmp_path / 'nested' / 'bronze.parquet'

    result = write_bronze(source_file, output, vale_sheet)

    assert isinstance(result, BronzeResult)
    assert result.path == output
    assert result.rows == source_rows
    assert result.skipped is False

    frame = pl.read_parquet(output)
    assert frame.height == source_rows
    assert frame.columns[0] == '_row_index'
    assert frame.columns[-3:] == [
        '_source_file',
        '_source_sheet',
        '_ingested_at',
    ]
    assert frame['_source_file'].unique().to_list() == [source_file.name]
    assert frame['_source_sheet'].unique().to_list() == [vale_sheet]
    assert frame['_row_index'].to_list() == list(range(source_rows))
    assert isinstance(frame.schema['_ingested_at'], pl.Datetime)
    assert not [
        item for item in output.parent.iterdir() if item.suffix == '.tmp'
    ]


def test_write_bronze_skips_existing_without_force(
    vale_file: Path,
    vale_sheet: str,
    tmp_path: Path,
) -> None:
    output = tmp_path / 'bronze.parquet'
    frame = pl.DataFrame({'sentinel': [1, 2]})
    frame.write_parquet(output)
    before = output.stat().st_mtime_ns

    result = write_bronze(vale_file, output, vale_sheet)

    assert result.skipped is True
    assert result.rows == frame.height
    assert output.stat().st_mtime_ns == before


def test_write_bronze_force_overwrites(
    source_file: Path,
    vale_sheet: str,
    tmp_path: Path,
) -> None:
    output = tmp_path / 'bronze.parquet'
    pl.DataFrame({'sentinel': [1]}).write_parquet(output)

    result = write_bronze(source_file, output, vale_sheet, force=True)

    assert result.skipped is False
    frame = pl.read_parquet(output)
    assert 'sentinel' not in frame.columns
    assert frame.height == result.rows


def test_write_bronze_accepts_string_paths(
    source_file: Path,
    vale_sheet: str,
    tmp_path: Path,
) -> None:
    output = tmp_path / 'bronze.parquet'

    result = write_bronze(str(source_file), str(output), vale_sheet)

    assert result.path == output
    assert output.exists()


def test_write_bronze_missing_sheet_raises(
    source_file: Path,
    tmp_path: Path,
) -> None:
    with pytest.raises(BronzeError):
        write_bronze(
            source_file,
            tmp_path / 'bronze.parquet',
            'Missing Sheet',
        )


def test_write_bronze_missing_file_raises(
    vale_sheet: str,
    tmp_path: Path,
) -> None:
    with pytest.raises(BronzeError):
        write_bronze(
            tmp_path / 'missing.xlsx',
            tmp_path / 'bronze.parquet',
            vale_sheet,
        )


def test_write_bronze_empty_sheet_raises(
    monkeypatch: pytest.MonkeyPatch,
    vale_sheet: str,
    tmp_path: Path,
) -> None:
    def empty_read_excel(**_: object) -> pl.DataFrame:
        return pl.DataFrame()

    monkeypatch.setattr('findata_hub.bronze.pl.read_excel', empty_read_excel)

    with pytest.raises(BronzeError, match='No rows'):
        write_bronze(
            tmp_path / 'empty.xlsx',
            tmp_path / 'bronze.parquet',
            vale_sheet,
        )
