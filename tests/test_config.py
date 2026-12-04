from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from findata_hub.config import load_contract, load_contracts, load_yaml
from findata_hub.models import (
    ConfigParseError,
    ConfigReadError,
    ConfigValidationError,
    ContractConfig,
)


def _write_yaml(path: Path, data: object) -> Path:
    path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding='utf-8',
    )
    return path


def test_load_contract_reads_valid_yaml(
    tmp_path: Path,
    silver_cfg: dict[str, object],
) -> None:
    path = _write_yaml(tmp_path / 'contract.yaml', silver_cfg)

    contract = load_contract(path)

    assert contract == ContractConfig.parse(silver_cfg)
    assert load_yaml(path)['company']['ticker'] == 'VALE3'  # type: ignore[index]


def test_load_yaml_rejects_empty_file(tmp_path: Path) -> None:
    path = tmp_path / 'empty.yaml'
    path.write_text('', encoding='utf-8')

    with pytest.raises(ConfigParseError, match='cannot be empty'):
        load_yaml(path)


@pytest.mark.parametrize('content', ['- item\n', 'value\n'])
def test_load_yaml_rejects_non_mapping_root(
    tmp_path: Path,
    content: str,
) -> None:
    path = tmp_path / 'root.yaml'
    path.write_text(content, encoding='utf-8')

    with pytest.raises(ConfigParseError, match='root must be a mapping'):
        load_yaml(path)


def test_load_yaml_rejects_non_string_root_keys(tmp_path: Path) -> None:
    path = tmp_path / 'keys.yaml'
    path.write_text('1: value\n', encoding='utf-8')

    with pytest.raises(ConfigParseError, match='keys must be strings'):
        load_yaml(path)


def test_load_yaml_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / 'duplicate.yaml'
    path.write_text(
        'company:\n  ticker: VALE3\n  ticker: B3SA3\n',
        encoding='utf-8',
    )

    with pytest.raises(ConfigParseError, match='duplicate key'):
        load_yaml(path)


def test_load_yaml_reports_parse_location(tmp_path: Path) -> None:
    path = tmp_path / 'broken.yaml'
    path.write_text('company: [\n', encoding='utf-8')

    with pytest.raises(ConfigParseError, match='line') as error:
        load_yaml(path)

    assert str(path) in str(error.value)


def test_load_contract_reports_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigReadError, match='Could not read'):
        load_contract(tmp_path / 'missing.yaml')


def test_load_yaml_reports_decode_error(tmp_path: Path) -> None:
    path = tmp_path / 'latin1.yaml'
    path.write_bytes(b'company:\n  ticker: VALE3\n  file: "caf\xe9.xlsx"\n')

    with pytest.raises(ConfigReadError, match='UTF-8'):
        load_yaml(path)


def test_load_yaml_accepts_utf8_bom(
    tmp_path: Path,
    silver_cfg: dict[str, object],
) -> None:
    path = tmp_path / 'bom.yaml'
    path.write_text(
        '\ufeff' + yaml.safe_dump(silver_cfg, allow_unicode=True),
        encoding='utf-8',
    )

    assert load_contract(path).company.ticker == 'VALE3'


def test_load_contract_reports_validation_error_with_path(
    tmp_path: Path,
    silver_cfg: dict[str, object],
) -> None:
    invalid = deepcopy(silver_cfg)
    del invalid['company']['ticker']  # type: ignore[index]
    path = _write_yaml(tmp_path / 'invalid.yaml', invalid)

    with pytest.raises(ConfigValidationError) as error:
        load_contract(path)

    assert str(path) in str(error.value)
    assert 'ticker' in str(error.value)


def test_load_contract_rejects_unsupported_version(
    tmp_path: Path,
    silver_cfg: dict[str, object],
) -> None:
    invalid = deepcopy(silver_cfg)
    invalid['version'] = 2
    path = _write_yaml(tmp_path / 'version.yaml', invalid)

    with pytest.raises(
        ConfigValidationError,
        match='Unsupported contract version',
    ):
        load_contract(path)


def test_load_contracts_rejects_duplicate_ticker_version(
    tmp_path: Path,
    silver_cfg: dict[str, object],
) -> None:
    first = _write_yaml(tmp_path / 'first.yaml', silver_cfg)
    second = _write_yaml(tmp_path / 'second.yaml', silver_cfg)

    with pytest.raises(ConfigValidationError, match='Duplicate contract'):
        load_contracts([first, second])


def test_load_contracts_accepts_single_path(
    tmp_path: Path,
    silver_cfg: dict[str, object],
) -> None:
    path = _write_yaml(tmp_path / 'contract.yaml', silver_cfg)

    contracts = load_contracts(str(path))

    assert [contract.company.ticker for contract in contracts] == ['VALE3']


def test_load_contracts_sorts_paths(
    tmp_path: Path,
    silver_cfg: dict[str, object],
) -> None:
    first_data = deepcopy(silver_cfg)
    first_data['company']['ticker'] = 'B3SA3'  # type: ignore[index]
    second_data = deepcopy(silver_cfg)
    second_data['company']['ticker'] = 'VALE3'  # type: ignore[index]
    first = _write_yaml(tmp_path / 'z.yaml', first_data)
    second = _write_yaml(tmp_path / 'a.yaml', second_data)

    contracts = load_contracts([first, second])

    assert [contract.company.ticker for contract in contracts] == [
        'VALE3',
        'B3SA3',
    ]
