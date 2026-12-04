import os
import tempfile
from pathlib import Path

import polars as pl


def count_parquet_rows(
    path: Path,
    error_cls: type[RuntimeError],
    layer: str,
) -> int:
    """Count rows in an existing Parquet file."""
    try:
        return int(
            pl.scan_parquet(source=path).select(pl.len()).collect().item()
        )
    except (OSError, pl.exceptions.PolarsError) as error:
        raise error_cls(f'Cannot read {layer} {path}: {error}') from error


def write_parquet_atomic(
    frame: pl.DataFrame,
    path: Path,
    error_cls: type[RuntimeError],
    layer: str,
) -> None:
    """Persist a Polars DataFrame atomically via a temporary file."""
    temp_path: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f'.{path.name}.',
            suffix='.tmp',
            delete=False,
        ) as temp:
            temp_path = Path(temp.name)
        frame.write_parquet(temp_path)
        os.replace(temp_path, path)
    except (OSError, pl.exceptions.PolarsError) as error:
        raise error_cls(f'Cannot write {layer} {path}: {error}') from error
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
