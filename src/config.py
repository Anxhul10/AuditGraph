"""Loading and validation of the shared audit rules in ``config/rules.yaml``."""

from decimal import Decimal
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RULES_PATH = PROJECT_ROOT / "config" / "rules.yaml"


class ApprovalRules(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    threshold_inr: Decimal = Field(gt=0)


class RulesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    approval: ApprovalRules


class RulesConfigError(ValueError):
    """Raised when the rules file cannot be parsed into a mapping."""


def load_rules(path: Path = DEFAULT_RULES_PATH) -> RulesConfig:
    """Read and validate the rules file.

    Raises:
        FileNotFoundError: if the file does not exist.
        RulesConfigError: if the file is not a YAML mapping.
        pydantic.ValidationError: if required fields are missing or invalid.
    """
    raw_text = path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw_text)
    if not isinstance(parsed, dict):
        raise RulesConfigError(f"{path} must contain a YAML mapping, got {type(parsed).__name__}")
    return RulesConfig.model_validate(parsed)
