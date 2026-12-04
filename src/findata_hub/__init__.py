from pathlib import Path

from .config import load_contracts
from .pipeline import ingest as ingest


def main() -> None:
    data_dir = Path('data')
    if not any(data_dir.glob('*')):
        raise FileNotFoundError('No files to read.')

    config_dir = Path('src/configs')
    contract_paths = sorted([
        *config_dir.glob('*.yaml'),
        *config_dir.glob('*.yml'),
    ])
    if not contract_paths:
        raise FileNotFoundError('No contracts to read.')

    contracts = load_contracts(contract_paths)
    for contract in contracts:
        print(f'{contract.company.ticker} v{contract.version}')
