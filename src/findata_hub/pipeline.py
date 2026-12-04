from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .bronze import BronzeResult, write_bronze
from .models import ContractConfig, IngestConfig
from .silver import SilverResult, transform_silver


@dataclass(frozen=True, slots=True)
class IngestResult:
    bronze: BronzeResult


@dataclass(frozen=True, slots=True)
class TransformResult:
    silver: SilverResult


def ingest(
    data_dir: str | Path = 'data',
    force: bool = False,
    cfg: Mapping[str, Any] | IngestConfig | ContractConfig | None = None,
) -> IngestResult:
    config = IngestConfig.parse(cfg)
    ticker = config.company.ticker
    source_name = config.company.file
    sheet = config.income_statement.sheet

    root = Path(data_dir)
    output_path = (
        root.parent
        / 'parquet_data'
        / ticker.lower()
        / sheet
        / 'bronze.parquet'
    )

    return IngestResult(
        bronze=write_bronze(
            excel_path=root / source_name,
            output_path=output_path,
            sheet=sheet,
            force=force,
        )
    )


ingest_bronze = ingest


def ingest_silver(
    bronze_path: str | Path,
    cfg: Mapping[str, Any] | ContractConfig | None = None,
    force: bool = False,
) -> TransformResult:
    return TransformResult(
        silver=transform_silver(
            bronze_path=Path(bronze_path),
            cfg=cfg,
            force=force,
        )
    )
