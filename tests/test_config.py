import re
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.config import DEFAULT_RULES_PATH, PROJECT_ROOT, RulesConfigError, load_rules


def write_rules(tmp_path: Path, content: str) -> Path:
    rules_path = tmp_path / "rules.yaml"
    rules_path.write_text(content, encoding="utf-8")
    return rules_path


def test_default_rules_file_defines_approval_threshold() -> None:
    rules = load_rules()

    assert rules.approval.threshold_inr == Decimal("100000")


def test_default_rules_path_points_to_config_directory() -> None:
    assert DEFAULT_RULES_PATH == PROJECT_ROOT / "config" / "rules.yaml"


def test_missing_rules_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_rules(tmp_path / "does_not_exist.yaml")


@pytest.mark.parametrize("content", ["", "- just\n- a list\n", "plain string\n"])
def test_non_mapping_rules_file_raises(tmp_path: Path, content: str) -> None:
    with pytest.raises(RulesConfigError):
        load_rules(write_rules(tmp_path, content))


def test_missing_threshold_raises(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        load_rules(write_rules(tmp_path, "approval: {}\n"))


@pytest.mark.parametrize("threshold", ["0", "-5", "not-a-number"])
def test_invalid_threshold_raises(tmp_path: Path, threshold: str) -> None:
    with pytest.raises(ValidationError):
        load_rules(write_rules(tmp_path, f"approval:\n  threshold_inr: {threshold}\n"))


def test_unknown_keys_are_rejected(tmp_path: Path) -> None:
    content = "approval:\n  threshold_inr: 100000\n  threshhold_typo: 5\n"
    with pytest.raises(ValidationError):
        load_rules(write_rules(tmp_path, content))


def test_threshold_is_not_hardcoded_in_source() -> None:
    """The approval threshold must only be defined in config/rules.yaml."""
    hardcoded_threshold = re.compile(r"(?<![\d_])1_?00_?000(?![\d_])")
    offending_files = [
        str(path.relative_to(PROJECT_ROOT))
        for path in (PROJECT_ROOT / "src").rglob("*")
        if path.suffix in {".py", ".sql"}
        and hardcoded_threshold.search(path.read_text(encoding="utf-8"))
    ]

    assert offending_files == []
