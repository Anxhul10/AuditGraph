"""Tests for scripts/build_analytical_database.py."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from src.storage.analytical_db import AnalyticalDatabase

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "build_analytical_database.py"


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_analytical_database", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_builds_detector_tables_only(tmp_path: Path) -> None:
    output = tmp_path / "financial.duckdb"

    assert load_script().main([str(output), "--seed", "7"]) == 0

    with AnalyticalDatabase.open(output, read_only=True) as database:
        assert "ground_truth" not in database.table_names()
        assert database.row_counts()["payments"] > 0


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--seed", "-1"], "seed must be"),
        (["--seed", "7", "--size", "huge"], "invalid choice"),
        ([], "--seed"),
    ],
)
def test_invalid_arguments_are_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], arguments: list[str], message: str
) -> None:
    with pytest.raises(SystemExit):
        load_script().main([str(tmp_path / "x.duckdb"), *arguments])

    assert message in capsys.readouterr().err
    assert not (tmp_path / "x.duckdb").exists()


def test_existing_files_and_missing_directories_are_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    existing = tmp_path / "existing.duckdb"
    existing.write_bytes(b"keep me")

    with pytest.raises(SystemExit):
        load_script().main([str(existing), "--seed", "7"])
    with pytest.raises(SystemExit):
        load_script().main([str(tmp_path / "missing" / "x.duckdb"), "--seed", "7"])

    errors = capsys.readouterr().err
    assert "already exists" in errors and "does not exist" in errors
    assert existing.read_bytes() == b"keep me"
