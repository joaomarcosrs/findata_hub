from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Annotated, Any, ClassVar, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationError,
    field_validator,
    model_validator,
)


def _require_non_blank(value: str) -> str:
    # Rejeita strings compostas apenas por espaços em branco
    if not value.strip():
        raise ValueError('Must be a non-empty string.')
    return value


NonEmptyString = Annotated[
    StrictStr,
    Field(min_length=1),
    AfterValidator(_require_non_blank),
]


class ConfigError(Exception):
    """A loaded config operation failed."""


class ConfigReadError(ConfigError):
    """A read config operation failed."""


class ConfigParseError(ConfigError):
    """A parse config operation failed."""


class ConfigValidationError(ConfigError):
    """A validation config operation failed."""


class _ConfigModel(BaseModel):
    _config_label: ClassVar[str] = 'config'

    @classmethod
    def parse(cls, cfg: Mapping[str, Any] | Self | None) -> Self:
        """Validate a raw config mapping or pass through a valid model."""
        if cfg is None:
            raise ValueError('Config is required.')
        if isinstance(cfg, cls):
            return cfg
        try:
            return cls.model_validate(cfg)
        except ValidationError as error:
            raise ValueError(
                f'Invalid {cls._config_label} config:\n{error}'
            ) from error


class CompanyConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    ticker: NonEmptyString
    file: NonEmptyString
    short_name: NonEmptyString | None = None
    currency: NonEmptyString | None = None
    unit_scale: Annotated[StrictInt, Field(gt=0)] = 1

    @field_validator('ticker', mode='before')
    @classmethod
    def _normalize_ticker(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator('file', 'short_name', 'currency', mode='before')
    @classmethod
    def _strip_company_strings(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value


class NormalizationConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    strip_nbsp: StrictBool = True
    trim_whitespace: StrictBool = True
    empty_as_zero: StrictBool = False

    def normalize_text(self, value: str) -> str:
        """Normalize text according to configured whitespace rules."""
        text = value
        if self.strip_nbsp:
            text = text.replace('\u00a0', ' ')
        if self.trim_whitespace:
            text = ' '.join(text.split())
        return text


class ReconciliationConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    target_label: NonEmptyString
    tolerance: Annotated[StrictInt | StrictFloat, Field(ge=0)] = 0.0


class SheetConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    label: NonEmptyString
    label_en: NonEmptyString | None = None
    label_aliases: tuple[NonEmptyString, ...] = ()
    origin: NonEmptyString
    cvm_code: NonEmptyString
    leverage: Literal['C', 'D']

    @field_validator('leverage', mode='before')
    @classmethod
    def _normalize_leverage(cls, value: object) -> object:
        # Normaliza 'c'/'d' com espaços ou minúsculo antes da checagem literal
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator('cvm_code', 'origin')
    @classmethod
    def _strip_sheet_strings(cls, value: str) -> str:
        return value.strip()

    @model_validator(mode='before')
    @classmethod
    def _default_label_en(cls, data: object) -> object:
        # Preenche label_en com label antes do congelamento do modelo
        if isinstance(data, dict) and data.get('label_en') is None:
            label = data.get('label')
            if isinstance(label, str) and label.strip():
                return {**data, 'label_en': label}
        return data

    @model_validator(mode='after')
    def _validate_aliases(self) -> SheetConfig:
        if self.label in self.label_aliases:
            raise ValueError('label_aliases must differ from label.')
        if len(set(self.label_aliases)) != len(self.label_aliases):
            raise ValueError('label_aliases must be unique.')
        return self


def _normalize_leaf(
    leaf: SheetConfig,
    normalization: NormalizationConfig,
) -> SheetConfig:
    label = _require_non_blank(normalization.normalize_text(leaf.label))
    raw_en = leaf.label_en if leaf.label_en is not None else label
    label_en = normalization.normalize_text(raw_en) or label
    aliases = tuple(
        _require_non_blank(normalization.normalize_text(alias))
        for alias in leaf.label_aliases
    )
    if label in aliases:
        raise ValueError('label_aliases must differ from label.')
    if len(set(aliases)) != len(aliases):
        raise ValueError('label_aliases must be unique.')
    return leaf.model_copy(
        update={
            'label': label,
            'label_en': label_en,
            'label_aliases': aliases,
        }
    )


class IngestIncomeStatementConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra='ignore')

    sheet: NonEmptyString


class IncomeStatementConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    sheet: NonEmptyString
    default_language: NonEmptyString | None = None
    label_pt_column: Annotated[StrictInt, Field(ge=0)]
    label_en_column: Annotated[StrictInt, Field(ge=0)] | None = None
    quarter_regex: NonEmptyString
    sign_convention: NonEmptyString | None = None
    result_scope: NonEmptyString | None = None
    normalization: NormalizationConfig = Field(
        default_factory=NormalizationConfig,
    )
    stop_before_label: NonEmptyString | None = None
    reconciliation: ReconciliationConfig | None = None
    leaves: Annotated[tuple[SheetConfig, ...], Field(min_length=1)]

    @field_validator('normalization', mode='before')
    @classmethod
    def _default_normalization(cls, value: object) -> object:
        if value is None:
            return {}
        return value

    @field_validator('quarter_regex')
    @classmethod
    def _validate_quarter_regex(cls, value: str) -> str:
        try:
            re.compile(value)
        except re.error as error:
            raise ValueError(f'Invalid quarter_regex: {error}') from error
        return value

    @model_validator(mode='after')
    def _normalize_and_validate_contract(self) -> IncomeStatementConfig:
        # Normaliza e valida unicidade dos rótulos já na construção do contrato
        if (
            self.label_en_column is not None
            and self.label_en_column == self.label_pt_column
        ):
            raise ValueError(
                'label_en_column must differ from label_pt_column.'
            )

        norm = self.normalization
        stop_label = (
            _require_non_blank(norm.normalize_text(self.stop_before_label))
            if self.stop_before_label is not None
            else None
        )
        reconciliation = (
            self.reconciliation.model_copy(
                update={
                    'target_label': _require_non_blank(
                        norm.normalize_text(self.reconciliation.target_label)
                    )
                }
            )
            if self.reconciliation is not None
            else None
        )

        seen_labels: set[str] = set()
        seen_matches: set[str] = set()
        normalized_leaves: list[SheetConfig] = []
        for raw_leaf in self.leaves:
            leaf = _normalize_leaf(raw_leaf, norm)
            if leaf.label in seen_labels:
                raise ValueError(
                    f'Contract has duplicate labels: {leaf.label!r}.'
                )
            seen_labels.add(leaf.label)

            variants = (leaf.label, *leaf.label_aliases)
            collisions = [item for item in variants if item in seen_matches]
            if collisions:
                raise ValueError(
                    f'Contract has duplicate labels or aliases: {collisions}.'
                )
            seen_matches.update(variants)
            normalized_leaves.append(leaf)

        return self.model_copy(
            update={
                'stop_before_label': stop_label,
                'reconciliation': reconciliation,
                'leaves': tuple(normalized_leaves),
            }
        )

    @property
    def quarter_pattern(self) -> re.Pattern[str]:
        return re.compile(self.quarter_regex)


class ContractConfig(_ConfigModel):
    model_config = ConfigDict(frozen=True, extra='forbid')
    _config_label: ClassVar[str] = 'contract'
    SUPPORTED_VERSIONS: ClassVar[frozenset[int]] = frozenset({1})

    version: Annotated[StrictInt, Field(gt=0)] = 1
    company: CompanyConfig
    income_statement: IncomeStatementConfig

    @field_validator('version')
    @classmethod
    def _validate_version(cls, value: int) -> int:
        if value not in cls.SUPPORTED_VERSIONS:
            supported = sorted(cls.SUPPORTED_VERSIONS)
            raise ValueError(
                f'Unsupported contract version: {value}. '
                f'Supported versions: {supported}.'
            )
        return value


class IngestConfig(_ConfigModel):
    model_config = ConfigDict(frozen=True, extra='ignore')
    _config_label: ClassVar[str] = 'ingest'

    version: Annotated[StrictInt, Field(gt=0)] = 1
    company: CompanyConfig
    income_statement: IngestIncomeStatementConfig

    @field_validator('version')
    @classmethod
    def _validate_version(cls, value: int) -> int:
        if value not in ContractConfig.SUPPORTED_VERSIONS:
            supported = sorted(ContractConfig.SUPPORTED_VERSIONS)
            raise ValueError(
                f'Unsupported contract version: {value}. '
                f'Supported versions: {supported}.'
            )
        return value

    @classmethod
    def parse(
        cls,
        cfg: Mapping[str, Any] | Self | ContractConfig | None,
    ) -> Self:
        if isinstance(cfg, ContractConfig):
            return cls(
                version=cfg.version,
                company=cfg.company,
                income_statement=IngestIncomeStatementConfig(
                    sheet=cfg.income_statement.sheet,
                ),
            )
        return super().parse(cfg)
