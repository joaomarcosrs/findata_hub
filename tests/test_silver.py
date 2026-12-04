from copy import deepcopy
from decimal import Decimal
from pathlib import Path

import polars as pl
import pytest

from findata_hub.bronze import write_bronze
from findata_hub.silver import (
    SilverError,
    SilverResult,
    build_silver,
    transform_silver,
)

EXPECTED_ROWS = 40
EXPECTED_QUARTERS = 20
FIRST_YEAR = 2021
REVENUE_1T21 = Decimal('12553.0000')
COST_1T21 = Decimal('-4298.0000')
REVENUE_ROW = 4
COST_ROW = 5
EXPECTED_DECIMAL_DTYPE = pl.Decimal(precision=18, scale=4)

EXPECTED_COLUMNS = [
    'ticker',
    'short_name',
    'currency',
    'scale',
    'quarter',
    'year',
    'quarter_num',
    'cvm_code',
    'origin',
    'label_pt',
    'label_en',
    'leverage',
    'value',
    '_row_index',
    '_source_file',
    '_source_sheet',
    '_transformed_at',
]


@pytest.fixture
def bronze_path(
    vale_file: Path,
    vale_sheet: str,
    tmp_path: Path,
) -> Path:
    return write_bronze(
        vale_file,
        tmp_path / 'bronze.parquet',
        vale_sheet,
    ).path


def test_transform_silver_writes_tidy_facts(
    bronze_path: Path,
    silver_cfg: dict[str, object],
    vale_file: Path,
    vale_sheet: str,
) -> None:
    result = transform_silver(bronze_path, silver_cfg)

    assert isinstance(result, SilverResult)
    assert result.path == bronze_path.with_name('silver.parquet')
    assert result.skipped is False
    assert result.rows == EXPECTED_ROWS

    frame = pl.read_parquet(result.path)
    assert frame.columns == EXPECTED_COLUMNS
    assert frame.schema['value'] == EXPECTED_DECIMAL_DTYPE
    assert frame.height == EXPECTED_ROWS
    assert frame['quarter'].n_unique() == EXPECTED_QUARTERS
    assert frame['value'].null_count() == 0
    assert frame['ticker'].unique().to_list() == ['VALE3']
    assert frame['currency'].unique().to_list() == ['USD']
    assert frame['scale'].unique().to_list() == [1_000_000]
    assert frame['_source_file'].unique().to_list() == [vale_file.name]
    assert frame['_source_sheet'].unique().to_list() == [vale_sheet]
    assert frame['quarter'][0] == '1T21'
    assert frame['year'][0] == FIRST_YEAR
    assert frame['quarter_num'][0] == 1

    revenue = frame.filter(
        (pl.col('quarter') == '1T21') & (pl.col('cvm_code') == '3.01')
    )
    assert revenue.height == 1
    revenue_value = revenue['value'].item()
    assert isinstance(revenue_value, Decimal)
    assert revenue_value == REVENUE_1T21
    assert revenue['_row_index'].item() == REVENUE_ROW
    assert revenue['leverage'].item() == 'C'

    cost = frame.filter(
        (pl.col('quarter') == '1T21') & (pl.col('cvm_code') == '3.02')
    )
    assert cost.height == 1
    cost_value = cost['value'].item()
    assert isinstance(cost_value, Decimal)
    assert cost_value == COST_1T21
    assert cost['_row_index'].item() == COST_ROW
    assert cost['leverage'].item() == 'D'


def test_transform_silver_skips_existing_without_force(
    bronze_path: Path,
    silver_cfg: dict[str, object],
) -> None:
    first = transform_silver(bronze_path, silver_cfg)
    before = first.path.stat().st_mtime_ns

    second = transform_silver(bronze_path, silver_cfg)

    assert second.skipped is True
    assert second.rows == first.rows
    assert second.path.stat().st_mtime_ns == before


def test_transform_silver_force_overwrites(
    bronze_path: Path,
    silver_cfg: dict[str, object],
) -> None:
    output = bronze_path.with_name('silver.parquet')
    pl.DataFrame({'sentinel': [1]}).write_parquet(output)

    result = transform_silver(bronze_path, silver_cfg, force=True)

    assert result.skipped is False
    assert result.rows == EXPECTED_ROWS
    assert pl.read_parquet(output).columns == EXPECTED_COLUMNS


def test_transform_silver_matches_alias(
    bronze_path: Path,
    silver_cfg: dict[str, object],
) -> None:
    cfg = deepcopy(silver_cfg)
    cfg['income_statement']['leaves'][0]['label'] = 'Receita canônica'
    cfg['income_statement']['leaves'][0]['label_aliases'] = [
        'Receita de vendas, líquida'
    ]

    result = transform_silver(bronze_path, cfg)

    frame = pl.read_parquet(result.path)
    revenue = frame.filter(pl.col('cvm_code') == '3.01')
    assert revenue.height == EXPECTED_QUARTERS
    assert revenue['label_pt'].unique().to_list() == ['Receita canônica']
    assert revenue['label_en'].unique().to_list() == ['Net operating revenue']


def test_transform_silver_rejects_ambiguous_alias(
    bronze_path: Path,
    silver_cfg: dict[str, object],
) -> None:
    cfg = deepcopy(silver_cfg)
    cfg['income_statement']['leaves'][0]['label_aliases'] = [
        'Custo dos produtos vendidos e serviços prestados'
    ]

    with pytest.raises(ValueError, match='duplicate labels or aliases'):
        transform_silver(bronze_path, cfg)


def test_transform_silver_missing_contract_label_raises(
    bronze_path: Path,
    silver_cfg: dict[str, object],
) -> None:
    cfg = deepcopy(silver_cfg)
    cfg['income_statement']['leaves'][0]['label'] = 'Receita inexistente'

    with pytest.raises(SilverError, match='Contract labels not found'):
        transform_silver(bronze_path, cfg)


def test_transform_silver_reconciliation_mismatch_raises(
    bronze_path: Path,
    silver_cfg: dict[str, object],
) -> None:
    cfg = deepcopy(silver_cfg)
    cfg['income_statement']['reconciliation']['target_label'] = (
        'Lucro operacional'
    )

    with pytest.raises(SilverError, match='Reconciliation failed'):
        transform_silver(bronze_path, cfg)


def test_transform_silver_requires_cfg(bronze_path: Path) -> None:
    with pytest.raises(ValueError, match='Config is required'):
        transform_silver(bronze_path)


def test_transform_silver_requires_non_empty_leaves(
    bronze_path: Path,
    silver_cfg: dict[str, object],
) -> None:
    cfg = deepcopy(silver_cfg)
    cfg['income_statement']['leaves'] = []

    with pytest.raises(ValueError, match='at least 1 item'):
        transform_silver(bronze_path, cfg)


@pytest.mark.parametrize(
    ('empty_as_zero', 'expected_empty'),
    [(False, None), (True, Decimal('0.0000'))],
)
def test_build_silver_parses_decimal_values(
    empty_as_zero: bool,
    expected_empty: Decimal | None,
) -> None:
    frame = (
        pl
        .DataFrame({
            'column_0': ['Linha', 'Receita', 'Custo', 'Lucro'],
            'column_1': ['1T24', '1.234,56', '(234,56)', '1.000,00'],
            'column_2': ['2T24', '-', '(R$ 50,25)', '-50,25'],
        })
        .with_row_index('_row_index')
        .with_columns(
            pl.lit('f.xlsx').alias('_source_file'),
            pl.lit('Sheet1').alias('_source_sheet'),
        )
    )
    cfg = {
        'company': {'ticker': 'TEST3', 'file': 'f.xlsx'},
        'income_statement': {
            'sheet': 'Sheet1',
            'label_pt_column': 0,
            'quarter_regex': r'^[1-4]T\d{2}$',
            'normalization': {'empty_as_zero': empty_as_zero},
            'reconciliation': {'target_label': 'Lucro', 'tolerance': 0.0},
            'leaves': [
                {
                    'label': 'Receita',
                    'origin': 'Op',
                    'cvm_code': '3.01',
                    'leverage': 'C',
                },
                {
                    'label': 'Custo',
                    'origin': 'Op',
                    'cvm_code': '3.02',
                    'leverage': 'D',
                },
            ],
        },
    }

    silver = build_silver(frame, cfg)

    assert silver.schema['value'] == EXPECTED_DECIMAL_DTYPE
    values = {
        (row['quarter'], row['cvm_code']): row['value']
        for row in silver.iter_rows(named=True)
    }
    assert values[('1T24', '3.01')] == Decimal('1234.5600')
    assert values[('1T24', '3.02')] == Decimal('-234.5600')
    assert values[('2T24', '3.01')] == expected_empty
    assert values[('2T24', '3.02')] == Decimal('-50.2500')


def test_build_silver_rejects_non_numeric_values() -> None:
    frame = (
        pl
        .DataFrame({
            'column_0': ['Linha', 'Receita'],
            'column_1': ['1T24', 'abc'],
            'column_2': ['2T24', '100'],
        })
        .with_row_index('_row_index')
        .with_columns(
            pl.lit('f.xlsx').alias('_source_file'),
            pl.lit('Sheet1').alias('_source_sheet'),
        )
    )
    cfg = {
        'company': {'ticker': 'TEST3', 'file': 'f.xlsx'},
        'income_statement': {
            'sheet': 'Sheet1',
            'label_pt_column': 0,
            'quarter_regex': r'^[1-4]T\d{2}$',
            'leaves': [
                {
                    'label': 'Receita',
                    'origin': 'Op',
                    'cvm_code': '3.01',
                    'leverage': 'C',
                },
            ],
        },
    }

    with pytest.raises(SilverError, match='Non-numeric values found'):
        build_silver(frame, cfg)
