from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from ._parquet import count_parquet_rows, write_parquet_atomic


class BronzeError(RuntimeError):
    """A bronze ingestion operation failed."""


@dataclass(frozen=True, slots=True)
class BronzeResult:
    path: Path
    rows: int
    skipped: bool


def count_rows(path: str | Path) -> int:
    return count_parquet_rows(Path(path), BronzeError, 'bronze')


def write_bronze(
    excel_path: str | Path,
    output_path: str | Path,
    sheet: str,
    force: bool = False,
) -> BronzeResult:
    excel = Path(excel_path)
    path = Path(output_path)

    if path.exists() and not force:
        return BronzeResult(
            path=path,
            rows=count_rows(path),
            skipped=True,
        )

    try:
        raw = pl.read_excel(
            source=excel,
            sheet_name=sheet,
            has_header=False,
            raise_if_empty=False,
        )
        df_raw = raw.with_row_index(name='_row_index').with_columns(
            pl.lit(excel.name).alias('_source_file'),
            pl.lit(sheet).alias('_source_sheet'),
            pl.lit(datetime.now(timezone.utc)).alias('_ingested_at'),
        )
    except (OSError, ValueError, pl.exceptions.PolarsError) as error:
        raise BronzeError(f'Cannot read {excel} [{sheet}]: {error}') from error

    if df_raw.height == 0:
        raise BronzeError(f'No rows found in {excel} [{sheet}]')

    write_parquet_atomic(df_raw, path, BronzeError, 'bronze')

    return BronzeResult(
        path=path,
        rows=df_raw.height,
        skipped=False,
    )
