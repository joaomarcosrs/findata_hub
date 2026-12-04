import difflib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import polars as pl

from ._parquet import count_parquet_rows, write_parquet_atomic
from .models import ContractConfig, NormalizationConfig


class SilverError(RuntimeError):
    """A silver transformation operation failed."""


@dataclass(frozen=True, slots=True)
class SilverResult:
    path: Path
    rows: int
    skipped: bool


_EMPTY_VALUE_TOKENS = ('', '-', '--', '—', '–')
_NON_NUMERIC_EMPTY_TOKENS = ('n/a', 'na', 'n.a.', 'n/d')
_MIN_QUARTER_COLUMNS = 2
_TWO_DIGIT_YEAR_LIMIT = 100
_YEAR_BASE = 2000
_DECIMAL_DTYPE = pl.Decimal(precision=18, scale=4)


def _normalize_raw_columns(
    frame: pl.DataFrame,
    raw_columns: list[str],
    normalization: NormalizationConfig,
) -> pl.DataFrame:
    # Normaliza as colunas brutas uma única vez no início do silver
    exprs: list[pl.Expr] = [pl.col('_row_index').cast(pl.Int64)]
    for column in raw_columns:
        text = pl.col(column).cast(pl.String)
        if normalization.strip_nbsp:
            text = text.str.replace_all('\u00a0', ' ', literal=True)
        if normalization.trim_whitespace:
            text = text.str.replace_all(
                r'\s+', ' ', literal=False
            ).str.strip_chars()
        exprs.append(text.alias(column))
    return frame.with_columns(exprs)


def _is_empty_value_expr(text: pl.Expr) -> pl.Expr:
    lowered = text.str.to_lowercase()
    return (
        text.is_null()
        | text.is_in(list(_EMPTY_VALUE_TOKENS))
        | lowered.is_in(list(_NON_NUMERIC_EMPTY_TOKENS))
    )


def _numeric_value_expr(text: pl.Expr) -> pl.Expr:
    parenthesized = (
        text.str.starts_with('(') & text.str.ends_with(')')
    ).fill_null(False)
    unsigned = text.str.strip_chars('()')
    signed = (
        pl
        .when(parenthesized)
        .then(pl.concat_str([pl.lit('-'), unsigned]))
        .otherwise(unsigned)
    )
    signed = (
        signed.str
        .replace_all('R$', '', literal=True)
        .str.replace_all('US$', '', literal=True)
        .str.replace_all('$', '', literal=True)
        .str.replace_all(' ', '', literal=True)
    )

    # pt-BR: "1.234,56" -> 1234.56. O padrão americano "1,234.56" não é
    # suportado.
    has_comma = signed.str.contains(',', literal=True).fill_null(False)
    has_dot = signed.str.contains('.', literal=True).fill_null(False)
    normalized = (
        pl
        .when(has_comma & has_dot)
        .then(
            signed.str.replace_all('.', '', literal=True).str.replace(
                ',', '.', literal=True
            )
        )
        .when(has_comma)
        .then(signed.str.replace(',', '.', literal=True))
        .otherwise(signed)
    )
    return normalized.cast(_DECIMAL_DTYPE, strict=False)


def _value_expr(text: pl.Expr, *, empty_as_zero: bool) -> pl.Expr:
    empty = _is_empty_value_expr(text)
    parsed = _numeric_value_expr(text)
    if empty_as_zero:
        return (
            pl
            .when(empty)
            .then(pl.lit(value=Decimal(0), dtype=_DECIMAL_DTYPE))
            .otherwise(parsed)
        )
    return (
        pl
        .when(empty)
        .then(pl.lit(value=None, dtype=_DECIMAL_DTYPE))
        .otherwise(parsed)
    )


def _raw_column(
    frame: pl.DataFrame,
    index: int,
    role: str,
) -> str:
    name = f'column_{index}'
    if name not in frame.columns:
        available = sorted(
            column for column in frame.columns if column.startswith('column_')
        )
        raise SilverError(
            f'{role} column index {index} ({name!r}) not found. '
            f'Available raw columns: {available}.'
        )
    return name


def _metadata_value(
    frame: pl.DataFrame,
    column: str,
) -> str | None:
    values = frame[column].drop_nulls().unique().to_list()
    if not values:
        return None
    if len(values) > 1:
        raise SilverError(
            f'Bronze has multiple values for {column!r}: {values}.'
        )
    return str(values[0])


def _validate_bronze(frame: pl.DataFrame) -> None:
    required = ('_row_index', '_source_file', '_source_sheet')
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise SilverError(f'Bronze is missing metadata columns: {missing}.')


def _find_stop_row(
    frame: pl.DataFrame,
    stop_before_label: str | None,
    pt_column: str,
) -> int:
    if stop_before_label is None:
        return int(frame['_row_index'].max()) + 1

    stop_row = (
        frame
        .filter(pl.col(pt_column) == stop_before_label)
        .select(pl.col('_row_index').min())
        .item()
    )
    if stop_row is None:
        raise SilverError(
            f'Stop label {stop_before_label!r} not found in column '
            f'{pt_column!r}.'
        )
    return int(stop_row)


def _find_header_row(
    frame: pl.DataFrame,
    pattern: str,
    raw_columns: list[str],
    stop_row: int,
) -> int:
    hits = [
        pl.col(column).str.contains(pattern).fill_null(False).cast(pl.Int64)
        for column in raw_columns
    ]
    try:
        candidates = (
            frame
            .filter(pl.col('_row_index') < stop_row)
            .select(
                pl.col('_row_index'),
                pl.sum_horizontal(*hits).alias('_quarter_hits'),
            )
            .filter(pl.col('_quarter_hits') >= _MIN_QUARTER_COLUMNS)
        )
    except pl.exceptions.PolarsError as error:
        raise SilverError(
            f'Invalid quarter regex {pattern!r}: {error}'
        ) from error

    if candidates.height == 0:
        raise SilverError(
            'Could not find a header row with at least two quarter '
            f'labels matching {pattern!r} before row {stop_row}.'
        )

    max_hits = candidates['_quarter_hits'].max()
    header_row = (
        candidates
        .filter(pl.col('_quarter_hits') == max_hits)
        .select(pl.col('_row_index').min())
        .item()
    )
    return int(header_row)


def _find_quarter_columns(
    frame: pl.DataFrame,
    header_row: int,
    raw_columns: list[str],
    quarter_pattern: re.Pattern[str],
) -> dict[str, str]:
    header = frame.filter(pl.col('_row_index') == header_row).row(
        0, named=True
    )

    quarters: dict[str, str] = {}
    for column in raw_columns:
        label = header.get(column)
        if not label or not quarter_pattern.fullmatch(label):
            continue
        if label in quarters.values():
            raise SilverError(
                f'Duplicate quarter label {label!r} in header row '
                f'{header_row}.'
            )
        quarters[column] = label

    if len(quarters) < _MIN_QUARTER_COLUMNS:
        raise SilverError(
            f'Header row {header_row} has fewer than '
            f'{_MIN_QUARTER_COLUMNS} quarter columns.'
        )
    return quarters


def _parse_quarter(label: str) -> tuple[int, int]:
    match = re.fullmatch(r'([1-4])[TQ](\d{2}|\d{4})', label)
    if match is None:
        raise SilverError(
            f'Cannot parse quarter label {label!r}; expected e.g. 1T21.'
        )
    quarter = int(match.group(1))
    year = int(match.group(2))
    if year < _TWO_DIGIT_YEAR_LIMIT:
        year += _YEAR_BASE
    return quarter, year


def _period_dimension(
    quarter_columns: dict[str, str],
) -> pl.DataFrame:
    rows = []
    for column, label in quarter_columns.items():
        quarter, year = _parse_quarter(label)
        rows.append({
            '_column': column,
            'quarter': label,
            'year': year,
            'quarter_num': quarter,
        })
    return pl.DataFrame(
        rows,
        schema={
            '_column': pl.String,
            'quarter': pl.String,
            'year': pl.Int64,
            'quarter_num': pl.Int8,
        },
    )


def _contract_frame(config: ContractConfig) -> pl.DataFrame:
    rows = [
        {
            'label_pt': item.label,
            '_label_match': variant,
            'label_en': item.label_en,
            'origin': item.origin,
            'cvm_code': item.cvm_code,
            'leverage': item.leverage,
        }
        for item in config.income_statement.leaves
        for variant in (item.label, *item.label_aliases)
    ]
    return pl.DataFrame(
        rows,
        schema={
            'label_pt': pl.String,
            '_label_match': pl.String,
            'label_en': pl.String,
            'origin': pl.String,
            'cvm_code': pl.String,
            'leverage': pl.String,
        },
    )


def _validate_contract_labels(
    block: pl.DataFrame,
    contract: pl.DataFrame,
) -> None:
    sheet_labels = sorted(set(block['label_pt'].drop_nulls().to_list()))

    available = contract.filter(pl.col('_label_match').is_in(sheet_labels))
    matched = set(available['label_pt'].to_list())
    canonical_labels = (
        contract['label_pt'].unique(maintain_order=True).to_list()
    )
    missing = [label for label in canonical_labels if label not in matched]

    if missing:
        variants: dict[str, list[str]] = {}
        for row in contract.iter_rows(named=True):
            variants.setdefault(row['label_pt'], []).append(
                row['_label_match']
            )

        details = []
        for label in missing:
            tried = variants[label]
            suggestions = difflib.get_close_matches(
                label,
                sheet_labels,
                n=1,
                cutoff=0.6,
            )
            detail = f'{label!r}'
            if len(tried) > 1:
                aliases = ', '.join(repr(alias) for alias in tried[1:])
                detail += f' (aliases tried: {aliases})'
            if suggestions:
                detail += f' (did you mean {suggestions[0]!r}?)'
            details.append(detail)

        raise SilverError(
            'Contract labels not found in sheet: ' + '; '.join(details)
        )

    duplicated = (
        block
        .select(pl.col('label_pt').alias('_label_sheet'))
        .join(
            contract.select('_label_match', 'label_pt'),
            left_on='_label_sheet',
            right_on='_label_match',
            how='inner',
        )
        .group_by('label_pt')
        .len()
        .filter(pl.col('len') > 1)
    )
    if duplicated.height:
        raise SilverError(
            'Contract labels/aliases match more than one row in the sheet: '
            f'{duplicated["label_pt"].to_list()}.'
        )


def _unpivot_values(
    frame: pl.DataFrame,
    index_columns: list[str],
    quarter_columns: dict[str, str],
    period_dim: pl.DataFrame,
    *,
    empty_as_zero: bool,
) -> pl.DataFrame:
    columns = list(quarter_columns)
    long = frame.select(index_columns + columns).unpivot(
        index=index_columns,
        on=columns,
        variable_name='_column',
        value_name='raw_value',
    )
    long = long.join(period_dim, on='_column', how='left').drop('_column')

    text = pl.col('raw_value')
    long = long.with_columns(
        _is_empty_value_expr(text).alias('_empty'),
        _value_expr(text, empty_as_zero=empty_as_zero).alias('value'),
    )

    invalid = long.filter(
        text.is_not_null() & ~pl.col('_empty') & pl.col('value').is_null()
    )
    if invalid.height:
        sample_columns = [
            column
            for column in ('label_pt', 'quarter', 'raw_value')
            if column in invalid.columns
        ]
        sample = invalid.select(sample_columns).head(10).to_dicts()
        raise SilverError(f'Non-numeric values found: {sample}')

    return long.drop('raw_value', '_empty')


def _reconcile(
    facts: pl.DataFrame,
    target: pl.DataFrame,
    tolerance: float,
) -> None:
    sums = facts.group_by(['quarter', 'year', 'quarter_num']).agg(
        pl.col('value').sum().alias('sum_value')
    )

    target = target.select(
        'quarter',
        'year',
        'quarter_num',
        pl.col('value').alias('target_value'),
    )
    if sums.height != target.height:
        raise SilverError(
            'Reconciliation failed: the mapped facts and the target '
            f'label cover different periods ({sums.height} vs '
            f'{target.height}).'
        )

    check = sums.join(
        target,
        on=['quarter', 'year', 'quarter_num'],
        how='inner',
    ).with_columns(
        (pl.col('sum_value') - pl.col('target_value')).alias('difference')
    )
    tol_expr = pl.lit(value=Decimal(str(tolerance)), dtype=_DECIMAL_DTYPE)
    bad = check.filter(pl.col('difference').abs() > tol_expr)
    if bad.height:
        sample = bad.sort(['year', 'quarter_num']).head(10).to_dicts()
        raise SilverError(
            f'Reconciliation failed for {bad.height} period(s) '
            f'with tolerance {tolerance}: {sample}'
        )


def _reconcile_from_block(
    block: pl.DataFrame,
    facts: pl.DataFrame,
    quarter_columns: dict[str, str],
    period_dim: pl.DataFrame,
    config: ContractConfig,
) -> None:
    reconciliation = config.income_statement.reconciliation
    if reconciliation is None:
        return

    target_label = reconciliation.target_label
    target_rows = block.filter(pl.col('label_pt') == target_label)
    if target_rows.height == 0:
        raise SilverError(
            f'Reconciliation label {target_label!r} not found in the sheet.'
        )
    if target_rows.height > 1:
        raise SilverError(
            f'Reconciliation label {target_label!r} appears more '
            'than once in the sheet.'
        )

    target = _unpivot_values(
        target_rows,
        [],
        quarter_columns,
        period_dim,
        empty_as_zero=config.income_statement.normalization.empty_as_zero,
    )
    _reconcile(
        facts,
        target,
        float(reconciliation.tolerance),
    )


def _build_output(
    facts: pl.DataFrame,
    frame: pl.DataFrame,
    config: ContractConfig,
) -> pl.DataFrame:
    source_file = _metadata_value(frame, '_source_file')
    source_sheet = _metadata_value(frame, '_source_sheet')
    company = config.company
    return facts.select(
        pl.lit(company.ticker, dtype=pl.String).alias('ticker'),
        pl.lit(company.short_name, dtype=pl.String).alias('short_name'),
        pl.lit(company.currency, dtype=pl.String).alias('currency'),
        pl.lit(company.unit_scale, dtype=pl.Int64).alias('scale'),
        pl.col('quarter'),
        pl.col('year').cast(pl.Int64),
        pl.col('quarter_num').cast(pl.Int8),
        pl.col('cvm_code'),
        pl.col('origin'),
        pl.col('label_pt'),
        pl.col('label_en'),
        pl.col('leverage'),
        pl.col('value'),
        pl.col('_row_index').cast(pl.Int64),
        pl.lit(source_file, dtype=pl.String).alias('_source_file'),
        pl.lit(source_sheet, dtype=pl.String).alias('_source_sheet'),
        pl.lit(datetime.now(timezone.utc)).alias('_transformed_at'),
    ).sort(['year', 'quarter_num', '_row_index'])


def build_silver(
    frame: pl.DataFrame,
    cfg: Mapping[str, Any] | ContractConfig | None,
) -> pl.DataFrame:
    """Transform a raw bronze frame into the tidy silver fact table."""
    config = ContractConfig.parse(cfg)
    _validate_bronze(frame)

    raw_columns = [
        column for column in frame.columns if column.startswith('column_')
    ]
    if not raw_columns:
        raise SilverError('Bronze frame has no raw columns named column_*.')

    statement = config.income_statement
    pt_column = _raw_column(
        frame,
        statement.label_pt_column,
        'PT label',
    )
    normalized = _normalize_raw_columns(
        frame,
        raw_columns,
        statement.normalization,
    )
    stop_row = _find_stop_row(
        normalized,
        statement.stop_before_label,
        pt_column,
    )
    header_row = _find_header_row(
        normalized,
        statement.quarter_regex,
        raw_columns,
        stop_row,
    )
    quarter_columns = _find_quarter_columns(
        normalized,
        header_row,
        raw_columns,
        statement.quarter_pattern,
    )
    period_dim = _period_dimension(quarter_columns)

    block = (
        normalized
        .filter(
            (pl.col('_row_index') > header_row)
            & (pl.col('_row_index') < stop_row)
        )
        .with_columns(pl.col(pt_column).alias('label_pt'))
        .filter(
            pl.col('label_pt').is_not_null() & ~pl.col('label_pt').is_in([''])
        )
    )

    contract = _contract_frame(config)
    _validate_contract_labels(block, contract)
    matched = (
        block
        .rename({'label_pt': '_label_sheet'})
        .join(
            contract,
            left_on='_label_sheet',
            right_on='_label_match',
            how='inner',
        )
        .drop('_label_sheet')
    )

    index_columns = [
        '_row_index',
        'label_pt',
        'label_en',
        'origin',
        'cvm_code',
        'leverage',
    ]
    facts = _unpivot_values(
        matched,
        index_columns,
        quarter_columns,
        period_dim,
        empty_as_zero=statement.normalization.empty_as_zero,
    )

    _reconcile_from_block(
        block,
        facts,
        quarter_columns,
        period_dim,
        config,
    )
    return _build_output(facts, normalized, config)


def transform_silver(
    bronze_path: str | Path,
    cfg: Mapping[str, Any] | ContractConfig | None = None,
    output_path: str | Path | None = None,
    force: bool = False,
) -> SilverResult:
    """Read bronze, build the tidy silver facts and write the parquet."""
    bronze = Path(bronze_path)
    output = (
        Path(output_path)
        if output_path is not None
        else bronze.with_name('silver.parquet')
    )

    if output.exists() and not force:
        return SilverResult(
            path=output,
            rows=count_parquet_rows(output, SilverError, 'silver'),
            skipped=True,
        )

    try:
        frame = pl.read_parquet(bronze)
    except (OSError, pl.exceptions.PolarsError) as error:
        raise SilverError(f'Cannot read bronze {bronze}: {error}') from error

    silver = build_silver(frame, cfg)
    write_parquet_atomic(silver, output, SilverError, 'silver')

    return SilverResult(
        path=output,
        rows=silver.height,
        skipped=False,
    )
