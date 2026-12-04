"""Loading and validation of the shared audit rules in ``config/rules.yaml``.

This module only parses and validates configuration. It has no knowledge of the audit
engine, so any component (data generator, detectors, API) can use it.
"""

from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError, field_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RULES_PATH = PROJECT_ROOT / "config" / "rules.yaml"


class RulesConfigError(ValueError):
    """Raised when the rules file is missing required content or has invalid values."""


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Settings(_StrictModel):
    approval_limit: Decimal = Field(gt=0, allow_inf_nan=False)

    @field_validator("approval_limit", mode="before")
    @classmethod
    def require_numeric_value(cls, value: Any) -> Any:
        # YAML booleans and quoted strings would otherwise be coerced to numbers.
        if isinstance(value, bool) or not isinstance(value, int | float | Decimal):
            raise ValueError(f"must be a number, got {type(value).__name__}")
        return value


class RuleToggle(_StrictModel):
    enabled: StrictBool


class Rules(_StrictModel):
    duplicate_invoices: RuleToggle
    split_payments: RuleToggle
    three_way_mismatch: RuleToggle
    vendor_outliers: RuleToggle
    segregation_of_duties: RuleToggle
    benford: RuleToggle


class RulesConfig(_StrictModel):
    settings: Settings
    rules: Rules

    def enabled_rule_names(self) -> list[str]:
        return [name for name, toggle in self.rules if toggle.enabled]


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate mapping keys instead of keeping the last one."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        seen_keys: set[Any] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in seen_keys:
                raise yaml.constructor.ConstructorError(
                    None, None, f"duplicate key {key!r}", key_node.start_mark
                )
            seen_keys.add(key)
        return super().construct_mapping(node, deep=deep)


def _format_validation_error(error: ValidationError) -> str:
    lines = []
    for issue in error.errors():
        location = ".".join(str(part) for part in issue["loc"])
        lines.append(f"  - {location}: {issue['msg']}")
    return "\n".join(lines)


def load_rules(path: Path = DEFAULT_RULES_PATH) -> RulesConfig:
    """Read and validate the rules file.

    Raises:
        FileNotFoundError: if the file does not exist.
        RulesConfigError: if the file is not valid YAML, is not a mapping, or fails
            validation. The message names every invalid field.
    """
    raw_text = path.read_text(encoding="utf-8")

    try:
        # _UniqueKeySafeLoader subclasses SafeLoader, so this is as safe as yaml.safe_load.
        parsed = yaml.load(raw_text, Loader=_UniqueKeySafeLoader)
    except yaml.YAMLError as error:
        raise RulesConfigError(f"Invalid YAML in {path}: {error}") from error

    if not isinstance(parsed, dict):
        raise RulesConfigError(f"{path} must contain a YAML mapping, got {type(parsed).__name__}")

    try:
        return RulesConfig.model_validate(parsed)
    except ValidationError as error:
        raise RulesConfigError(
            f"Invalid rules configuration in {path}:\n{_format_validation_error(error)}"
        ) from error
