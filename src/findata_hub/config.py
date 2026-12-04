from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode

from .models import (
    ConfigParseError,
    ConfigReadError,
    ConfigValidationError,
    ContractConfig,
)


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe loader that rejects duplicate keys in a mapping."""

    def construct_mapping(
        self,
        node: MappingNode,
        deep: bool = False,
    ) -> dict[Any, Any]:
        if isinstance(node, MappingNode):
            self._reject_duplicate_keys(node)
        return super().construct_mapping(node, deep=deep)

    def _reject_duplicate_keys(self, node: MappingNode) -> None:
        seen: set[Any] = set()
        for key_node, _ in node.value:
            # Merge keys are expanded by PyYAML; explicit keys may override.
            if key_node.tag == 'tag:yaml.org,2002:merge':
                continue

            key = self.construct_object(key_node, deep=True)
            try:
                duplicate = key in seen
            except TypeError as error:
                raise ConstructorError(
                    'while constructing a mapping',
                    node.start_mark,
                    'found unhashable key',
                    key_node.start_mark,
                ) from error

            if duplicate:
                raise ConstructorError(
                    'while constructing a mapping',
                    node.start_mark,
                    f'found duplicate key {key!r}',
                    key_node.start_mark,
                )
            seen.add(key)


def _yaml_error_location(error: yaml.YAMLError) -> str:
    mark = getattr(error, 'problem_mark', None)
    if mark is None:
        return ''
    return f' at line {mark.line + 1}, column {mark.column + 1}'


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a single YAML mapping from disk."""
    source = Path(path)
    try:
        with source.open(encoding='utf-8-sig') as stream:
            raw = yaml.load(stream, Loader=_UniqueKeyLoader)
    except OSError as error:
        raise ConfigReadError(f'Could not read {source}: {error}') from error
    except UnicodeError as error:
        raise ConfigReadError(
            f'Could not decode {source} as UTF-8: {error}'
        ) from error
    except yaml.YAMLError as error:
        location = _yaml_error_location(error)
        raise ConfigParseError(
            f'Invalid YAML in {source}{location}: {error}'
        ) from error

    if raw is None:
        raise ConfigParseError(f'{source}: YAML cannot be empty.')

    if not isinstance(raw, Mapping):
        raise ConfigParseError(f'{source}: YAML root must be a mapping.')

    if not all(isinstance(key, str) for key in raw):
        raise ConfigParseError(f'{source}: YAML root keys must be strings.')

    return dict(raw)


def load_contract(path: str | Path) -> ContractConfig:
    """Load and validate one contract YAML file."""
    source = Path(path)
    raw = load_yaml(source)
    try:
        return ContractConfig.parse(raw)
    except ValueError as error:
        raise ConfigValidationError(
            f'Invalid contract in {source}:\n{error}'
        ) from error


def load_contracts(
    paths: str | Path | Iterable[str | Path],
) -> list[ContractConfig]:
    """Load contracts, rejecting duplicate ticker/version pairs."""
    if isinstance(paths, (str, Path)):
        paths = [paths]

    contracts: list[ContractConfig] = []
    sources: dict[tuple[str, int], Path] = {}
    for path in sorted({Path(item) for item in paths}, key=str):
        contract = load_contract(path)
        key = (contract.company.ticker, contract.version)
        if key in sources:
            raise ConfigValidationError(
                f'Duplicate contract for {key[0]} version {key[1]}: '
                f'{sources[key]} and {path}'
            )
        sources[key] = path
        contracts.append(contract)

    return contracts


def search_contracts(
    paths: str | Path | Iterable[str | Path],
) -> list[ContractConfig]:
    """Backward-compatible alias for :func:`load_contracts`."""
    return load_contracts(paths)
