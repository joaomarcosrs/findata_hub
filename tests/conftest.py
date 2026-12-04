import shutil
from pathlib import Path

import polars as pl
import pytest

VALE_FILE = (
    Path(__file__).resolve().parents[1]
    / 'data'
    / 'Desempenho da Vale no 4T25 e 2025 - xls.xlsx'
)
VALE_SHEET = 'Anexo 1 Demonstrações de result'


def _read_vale(path: Path) -> pl.DataFrame:
    return pl.read_excel(
        source=path,
        sheet_name=VALE_SHEET,
        has_header=False,
        raise_if_empty=False,
    )


@pytest.fixture(scope='session')
def vale_file() -> Path:
    return VALE_FILE


@pytest.fixture(scope='session')
def vale_sheet() -> str:
    return VALE_SHEET


@pytest.fixture(scope='session')
def source_rows() -> int:
    return _read_vale(VALE_FILE).height


@pytest.fixture
def source_file(tmp_path: Path) -> Path:
    destination = tmp_path / VALE_FILE.name
    shutil.copyfile(VALE_FILE, destination)
    return destination


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    root = tmp_path / 'data'
    root.mkdir()
    shutil.copyfile(VALE_FILE, root / VALE_FILE.name)
    return root


@pytest.fixture
def cfg() -> dict[str, object]:
    return {
        'company': {
            'ticker': 'VALE3',
            'file': VALE_FILE.name,
        },
        'income_statement': {'sheet': VALE_SHEET},
    }


@pytest.fixture
def silver_cfg() -> dict[str, object]:
    return {
        'company': {
            'ticker': 'VALE3',
            'file': VALE_FILE.name,
            'short_name': 'Vale',
            'currency': 'USD',
            'unit_scale': 1_000_000,
        },
        'income_statement': {
            'sheet': VALE_SHEET,
            'label_pt_column': 2,
            'label_en_column': 1,
            'quarter_regex': r'^[1-4]T\d{2}$',
            'stop_before_label': 'Operações descontinuadas',
            'normalization': {
                'strip_nbsp': True,
                'trim_whitespace': True,
                'empty_as_zero': True,
            },
            'reconciliation': {
                'target_label': 'Lucro bruto',
                'tolerance': 0.01,
            },
            'leaves': [
                {
                    'label': 'Receita de vendas, líquida',
                    'label_en': 'Net operating revenue',
                    'origin': 'Operacional',
                    'cvm_code': '3.01',
                    'leverage': 'C',
                },
                {
                    'label': (
                        'Custo dos produtos vendidos e serviços prestados'
                    ),
                    'label_en': 'Cost of goods sold and services rendered',
                    'origin': 'Operacional',
                    'cvm_code': '3.02',
                    'leverage': 'D',
                },
            ],
        },
    }
