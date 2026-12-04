from copy import deepcopy

import pytest
from pydantic import ValidationError

from findata_hub.models import (
    CompanyConfig,
    ContractConfig,
    IngestConfig,
    NormalizationConfig,
    ReconciliationConfig,
    SheetConfig,
)


def test_company_config_defaults_and_strictness() -> None:
    company = CompanyConfig(ticker='VALE3', file='vale.xlsx')

    assert company.unit_scale == 1
    assert company.short_name is None
    assert company.currency is None

    normalized = CompanyConfig(
        ticker=' vale3 ',
        file=' vale.xlsx ',
        short_name=' Vale ',
        currency=' usd ',
    )
    assert normalized.ticker == 'VALE3'
    assert normalized.file == 'vale.xlsx'
    assert normalized.short_name == 'Vale'
    assert normalized.currency == 'usd'

    with pytest.raises(ValidationError):
        CompanyConfig(ticker='   ', file='vale.xlsx')

    with pytest.raises(ValidationError):
        CompanyConfig(ticker='VALE3', file='vale.xlsx', unit_scale=0)

    with pytest.raises(ValidationError):
        CompanyConfig(ticker='VALE3', file='vale.xlsx', unknown='x')


def test_normalization_and_reconciliation_defaults() -> None:
    norm = NormalizationConfig()
    assert norm.strip_nbsp is True
    assert norm.trim_whitespace is True
    assert norm.empty_as_zero is False
    assert norm.normalize_text('Receita\u00a0  líquida ') == 'Receita líquida'

    rec = ReconciliationConfig(target_label='Net income')
    assert rec.tolerance == 0.0

    with pytest.raises(ValidationError):
        ReconciliationConfig(target_label='   ', tolerance=0.1)

    with pytest.raises(ValidationError):
        ReconciliationConfig(target_label='Net income', tolerance=-0.1)


def test_sheet_config_normalizes_and_validates() -> None:
    sheet = SheetConfig(
        label='Receita líquida',
        origin=' Operacional ',
        cvm_code=' 3.01 ',
        leverage=' c ',
        label_aliases=['Receita de vendas'],
    )

    assert sheet.label_en == 'Receita líquida'
    assert sheet.origin == 'Operacional'
    assert sheet.cvm_code == '3.01'
    assert sheet.leverage == 'C'

    with pytest.raises(ValidationError, match='differ from label'):
        SheetConfig(
            label='Receita',
            origin='Operacional',
            cvm_code='3.01',
            leverage='C',
            label_aliases=['Receita'],
        )

    with pytest.raises(ValidationError, match='unique'):
        SheetConfig(
            label='Receita',
            origin='Operacional',
            cvm_code='3.01',
            leverage='C',
            label_aliases=['Alias', 'Alias'],
        )

    with pytest.raises(ValidationError):
        SheetConfig(
            label='Receita',
            origin='Operacional',
            cvm_code=3.01,  # type: ignore[arg-type]
            leverage='C',
        )


def test_contract_and_ingest_config_validation(
    silver_cfg: dict[str, object],
) -> None:
    contract = ContractConfig.parse(silver_cfg)
    assert contract.company.ticker == 'VALE3'
    assert contract.income_statement.quarter_pattern.fullmatch('1T21')
    assert ContractConfig.parse(contract) is contract

    ingest_cfg = IngestConfig.parse(contract)
    assert ingest_cfg.income_statement.sheet == contract.income_statement.sheet

    invalid = deepcopy(silver_cfg)
    invalid['income_statement']['quarter_regex'] = '['  # type: ignore[index]
    with pytest.raises(ValueError, match='Invalid quarter_regex'):
        ContractConfig.parse(invalid)


def test_contract_normalizes_labels_and_rejects_normalized_duplicates(
    silver_cfg: dict[str, object],
) -> None:
    cfg = deepcopy(silver_cfg)
    statement = cfg['income_statement']
    assert isinstance(statement, dict)
    statement['stop_before_label'] = 'Operações\u00a0  descontinuadas'
    statement['reconciliation']['target_label'] = 'Lucro\u00a0 bruto'
    statement['leaves'][0]['label'] = 'Receita  de\u00a0vendas, líquida'

    contract = ContractConfig.parse(cfg)
    assert contract.income_statement.stop_before_label == (
        'Operações descontinuadas'
    )
    assert contract.income_statement.reconciliation is not None
    assert (
        contract.income_statement.reconciliation.target_label == 'Lucro bruto'
    )
    assert (
        contract.income_statement.leaves[0].label
        == 'Receita de vendas, líquida'
    )

    duplicate = deepcopy(silver_cfg)
    duplicate['income_statement']['leaves'][1]['label'] = (  # type: ignore[index]
        'Receita  de vendas, líquida'
    )
    with pytest.raises(ValueError, match='duplicate labels'):
        ContractConfig.parse(duplicate)


def test_contract_rejects_equal_label_columns(
    silver_cfg: dict[str, object],
) -> None:
    cfg = deepcopy(silver_cfg)
    statement = cfg['income_statement']
    assert isinstance(statement, dict)
    statement['label_en_column'] = statement['label_pt_column']

    with pytest.raises(ValueError, match='label_en_column must differ'):
        ContractConfig.parse(cfg)


def test_contract_rejects_unsupported_version(
    silver_cfg: dict[str, object],
) -> None:
    cfg = deepcopy(silver_cfg)
    cfg['version'] = 2

    with pytest.raises(ValueError, match='Unsupported contract version'):
        ContractConfig.parse(cfg)


def test_ingest_config_rejects_unsupported_version(
    silver_cfg: dict[str, object],
) -> None:
    cfg = deepcopy(silver_cfg)
    cfg['version'] = 2

    with pytest.raises(ValueError, match='Unsupported contract version'):
        IngestConfig.parse(cfg)
