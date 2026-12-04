import copy
import re
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import yaml

from src.config import DEFAULT_RULES_PATH, PROJECT_ROOT, RulesConfigError, load_rules

RULE_NAMES = [
    "duplicate_invoices",
    "split_payments",
    "three_way_mismatch",
    "vendor_outliers",
    "segregation_of_duties",
    "benford",
]

VALID_CONFIG: dict[str, Any] = {
    "settings": {"approval_limit": 250},
    "rules": {name: {"enabled": True} for name in RULE_NAMES},
}


def valid_config() -> dict[str, Any]:
    return copy.deepcopy(VALID_CONFIG)


def write_config(tmp_path: Path, config: Any) -> Path:
    path = tmp_path / "rules.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def write_text(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "rules.yaml"
    path.write_text(content, encoding="utf-8")
    return path


# --- Valid configurations -------------------------------------------------------------


def test_project_rules_file_is_valid_and_enables_all_rules() -> None:
    config = load_rules()

    assert config.settings.approval_limit == Decimal("100000")
    assert config.enabled_rule_names() == RULE_NAMES


def test_default_rules_path_points_to_config_directory() -> None:
    assert DEFAULT_RULES_PATH == PROJECT_ROOT / "config" / "rules.yaml"


def test_loads_custom_valid_config(tmp_path: Path) -> None:
    config = load_rules(write_config(tmp_path, valid_config()))

    assert config.settings.approval_limit == Decimal("250")


def test_accepts_decimal_approval_limit(tmp_path: Path) -> None:
    raw = valid_config()
    raw["settings"]["approval_limit"] = 99999.5

    assert load_rules(write_config(tmp_path, raw)).settings.approval_limit == Decimal("99999.5")


def test_disabled_rules_are_excluded_from_enabled_rule_names(tmp_path: Path) -> None:
    raw = valid_config()
    raw["rules"]["benford"]["enabled"] = False
    raw["rules"]["split_payments"]["enabled"] = False

    config = load_rules(write_config(tmp_path, raw))

    assert config.rules.benford.enabled is False
    assert config.enabled_rule_names() == [
        "duplicate_invoices",
        "three_way_mismatch",
        "vendor_outliers",
        "segregation_of_duties",
    ]


# --- File-level errors ----------------------------------------------------------------


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_rules(tmp_path / "does_not_exist.yaml")


@pytest.mark.parametrize("content", ["", "- a\n- list\n", "plain string\n"])
def test_non_mapping_file_raises(tmp_path: Path, content: str) -> None:
    with pytest.raises(RulesConfigError, match="must contain a YAML mapping"):
        load_rules(write_text(tmp_path, content))


def test_malformed_yaml_raises(tmp_path: Path) -> None:
    with pytest.raises(RulesConfigError, match="Invalid YAML"):
        load_rules(write_text(tmp_path, "settings: [unclosed\n"))


def test_duplicate_keys_are_rejected(tmp_path: Path) -> None:
    content = "settings:\n  approval_limit: 100\n  approval_limit: 200\n"

    with pytest.raises(RulesConfigError, match="duplicate key 'approval_limit'"):
        load_rules(write_text(tmp_path, content))


# --- approval_limit validation --------------------------------------------------------


@pytest.mark.parametrize(
    "approval_limit",
    [0, -1, -0.01, "100000", True, None, float("inf"), float("nan")],
    ids=["zero", "negative", "negative-fraction", "string", "bool", "null", "inf", "nan"],
)
def test_invalid_approval_limit_raises(tmp_path: Path, approval_limit: Any) -> None:
    raw = valid_config()
    raw["settings"]["approval_limit"] = approval_limit

    with pytest.raises(RulesConfigError, match=r"settings\.approval_limit"):
        load_rules(write_config(tmp_path, raw))


def test_missing_approval_limit_raises(tmp_path: Path) -> None:
    raw = valid_config()
    del raw["settings"]["approval_limit"]

    with pytest.raises(RulesConfigError, match=r"settings\.approval_limit: Field required"):
        load_rules(write_config(tmp_path, raw))


# --- Rule validation ------------------------------------------------------------------


@pytest.mark.parametrize("rule_name", RULE_NAMES)
def test_missing_rule_raises(tmp_path: Path, rule_name: str) -> None:
    raw = valid_config()
    del raw["rules"][rule_name]

    with pytest.raises(RulesConfigError, match=rf"rules\.{rule_name}: Field required"):
        load_rules(write_config(tmp_path, raw))


def test_missing_enabled_flag_raises(tmp_path: Path) -> None:
    raw = valid_config()
    raw["rules"]["benford"] = {}

    with pytest.raises(RulesConfigError, match=r"rules\.benford\.enabled: Field required"):
        load_rules(write_config(tmp_path, raw))


@pytest.mark.parametrize("enabled", ["yes", "true", 1, 0, None], ids=repr)
def test_non_boolean_enabled_raises(tmp_path: Path, enabled: Any) -> None:
    raw = valid_config()
    raw["rules"]["vendor_outliers"]["enabled"] = enabled

    with pytest.raises(RulesConfigError, match=r"rules\.vendor_outliers\.enabled"):
        load_rules(write_config(tmp_path, raw))


@pytest.mark.parametrize(
    ("section", "key"),
    [(None, "unexpected"), ("settings", "approval_limt"), ("rules", "benfords")],
)
def test_unknown_keys_are_rejected(tmp_path: Path, section: str | None, key: str) -> None:
    raw = valid_config()
    target = raw if section is None else raw[section]
    target[key] = 1

    with pytest.raises(RulesConfigError, match="Extra inputs are not permitted"):
        load_rules(write_config(tmp_path, raw))


def test_error_message_lists_every_invalid_field(tmp_path: Path) -> None:
    raw = valid_config()
    raw["settings"]["approval_limit"] = -5
    raw["rules"]["benford"]["enabled"] = "no"

    with pytest.raises(RulesConfigError) as excinfo:
        load_rules(write_config(tmp_path, raw))

    message = str(excinfo.value)
    assert "settings.approval_limit" in message
    assert "rules.benford.enabled" in message
    assert str(tmp_path / "rules.yaml") in message


# --- Single source of truth -----------------------------------------------------------


def test_approval_limit_is_not_hardcoded_in_source() -> None:
    """The approval limit must only be defined in config/rules.yaml."""
    hardcoded_limit = re.compile(r"(?<![\d_.])1_?00_?000(?![\d_])")
    offending_files = [
        str(path.relative_to(PROJECT_ROOT))
        for path in (PROJECT_ROOT / "src").rglob("*")
        if path.suffix in {".py", ".sql"}
        and hardcoded_limit.search(path.read_text(encoding="utf-8"))
    ]

    assert offending_files == []


def test_loaded_config_round_trips_through_model_dump() -> None:
    from src.config import RulesConfig

    config = load_rules()

    assert RulesConfig.model_validate(config.model_dump()) == config


def test_decimal_approval_limit_is_accepted_when_built_in_code() -> None:
    from src.config import RulesConfig

    raw = valid_config()
    raw["settings"]["approval_limit"] = Decimal("12345.67")

    assert RulesConfig.model_validate(raw).settings.approval_limit == Decimal("12345.67")
