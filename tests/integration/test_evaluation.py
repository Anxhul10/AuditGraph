"""Integration tests for the evaluation pipeline and its ground-truth boundary."""

import ast
import json
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.audit.engine import AuditRunResult
from src.config import PROJECT_ROOT, RulesConfig, load_rules
from src.evaluation import evaluate
from src.evaluation.evaluate import (
    DEVELOPMENT_SEEDS,
    EVALUATION_TARGETS,
    GENERATION_METADATA_FILE,
    GROUND_TRUTH_FILE,
    NOT_EVALUATED_ANOMALY_TYPES,
    TEST_SEEDS,
    DatasetPaths,
    Split,
    detect,
    evaluate_seed,
    load_ground_truth,
    main,
    materialize_dataset,
    run_evaluation,
    save_results,
)
from src.generate.generator import GeneratorConfig
from src.generate.scenarios import GROUND_TRUTH_DTYPES
from src.ingestion.validation import DETECTOR_TABLE_SCHEMAS, LABEL_COLUMNS
from src.storage.analytical_db import AnalyticalDatabase

SMALL = {
    "vendor_count": 60,
    "employee_count": 15,
    "purchase_order_count": 500,
    "similar_name_related_count": 2,
    "similar_name_decoy_count": 1,
    "duplicate_invoice_count": 4,
    "benford_vendor_count": 1,
    "benford_transactions_per_vendor": 320,
    "split_payment_count": 3,
    "invoice_exceeds_po_count": 2,
    "payment_differs_count": 2,
    "segregation_of_duties_count": 3,
    "shared_bank_account_group_count": 1,
    "vendor_outlier_count": 2,
}
SEED = DEVELOPMENT_SEEDS[0]


@pytest.fixture(scope="module")
def stored(tmp_path_factory: pytest.TempPathFactory) -> DatasetPaths:
    paths = DatasetPaths.for_seed(tmp_path_factory.mktemp("stored"), SEED)
    materialize_dataset(GeneratorConfig(seed=SEED, **SMALL), paths)
    return paths


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return run_evaluation(
        Split.DEVELOPMENT, tmp_path_factory.mktemp("run"), seeds=[SEED], generator_settings=SMALL
    )


# --- The engine cannot reach ground truth ---------------------------------------------


def test_financial_database_holds_only_detector_tables_without_labels(stored: DatasetPaths) -> None:
    ground_truth = load_ground_truth(stored.ground_truth_directory)
    with AnalyticalDatabase.open(stored.financial_database, read_only=True) as database:
        tables = database.connection.execute(
            "SELECT table_name FROM information_schema.tables ORDER BY table_name"
        ).fetchall()
        columns = database.connection.execute(
            "SELECT table_name, column_name FROM information_schema.columns"
        ).fetchall()
        text_values = set()
        for table, column in columns:
            text_values |= {
                str(row[0])
                for row in database.connection.execute(
                    f"SELECT DISTINCT {column} FROM {table}"
                ).fetchall()
            }

    assert [t[0] for t in tables] == sorted(DETECTOR_TABLE_SCHEMAS)
    assert not {column for _, column in columns} & LABEL_COLUMNS
    assert not text_values & set(ground_truth["scenario_id"])
    assert not text_values & set(ground_truth["anomaly_type"])


def test_ground_truth_is_stored_outside_the_financial_database(stored: DatasetPaths) -> None:
    assert stored.ground_truth_directory.is_dir()
    assert not stored.financial_database.is_relative_to(stored.ground_truth_directory)
    assert {p.name for p in stored.ground_truth_directory.iterdir()} == {
        GROUND_TRUTH_FILE,
        GENERATION_METADATA_FILE,
    }


def test_detection_does_not_need_the_ground_truth_to_exist(
    stored: DatasetPaths, tmp_path: Path
) -> None:
    with_labels = detect(stored.financial_database, load_rules())
    hidden = tmp_path / "hidden"
    shutil.move(stored.ground_truth_directory, hidden)
    try:
        without_labels = detect(stored.financial_database, load_rules())
    finally:
        shutil.move(hidden, stored.ground_truth_directory)

    assert without_labels.audit.findings == with_labels.audit.findings
    assert without_labels.populations == with_labels.populations


class _OpenRecorder:
    """Records Python-level file opens under a directory while active."""

    def __init__(self) -> None:
        self.watched: Path | None = None
        self.opened: list[str] = []

    def __call__(self, event: str, arguments: tuple[Any, ...]) -> None:
        if self.watched is None or event != "open" or not arguments:
            return
        target = arguments[0]
        if isinstance(target, str | Path) and str(self.watched) in str(target):
            self.opened.append(str(target))


_RECORDER = _OpenRecorder()
sys.addaudithook(_RECORDER)


@pytest.fixture
def open_recorder() -> Iterator[_OpenRecorder]:
    _RECORDER.opened.clear()
    yield _RECORDER
    _RECORDER.watched = None


def test_detection_opens_no_ground_truth_file(
    stored: DatasetPaths, open_recorder: _OpenRecorder
) -> None:
    open_recorder.watched = stored.ground_truth_directory
    detection = detect(stored.financial_database, load_rules())
    during_detection = list(open_recorder.opened)
    load_ground_truth(stored.ground_truth_directory)

    assert detection.audit.findings
    assert during_detection == []
    assert any(GROUND_TRUTH_FILE in path for path in open_recorder.opened)


def test_ground_truth_is_loaded_only_after_detection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []
    real_detect, real_load = evaluate.detect, evaluate.load_ground_truth

    def recording_detect(*args: Any, **kwargs: Any) -> Any:
        calls.append("detect")
        return real_detect(*args, **kwargs)

    def recording_load(*args: Any, **kwargs: Any) -> Any:
        calls.append("load_ground_truth")
        return real_load(*args, **kwargs)

    monkeypatch.setattr(evaluate, "detect", recording_detect)
    monkeypatch.setattr(evaluate, "load_ground_truth", recording_load)

    evaluate_seed(SEED, tmp_path, load_rules(), SMALL)

    assert calls == ["detect", "load_ground_truth"]


def test_engine_receives_only_the_database_and_the_rules(
    monkeypatch: pytest.MonkeyPatch, stored: DatasetPaths
) -> None:
    received: list[tuple[Any, ...]] = []
    real_run_audit = evaluate.run_audit

    def spy(*args: Any, **kwargs: Any) -> AuditRunResult:
        received.append(args + tuple(kwargs.values()))
        return real_run_audit(*args, **kwargs)

    monkeypatch.setattr(evaluate, "run_audit", spy)
    detect(stored.financial_database, load_rules())

    ((database, rules),) = received
    assert isinstance(database, AnalyticalDatabase)
    assert isinstance(rules, RulesConfig)


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


@pytest.mark.parametrize("package", ["audit", "storage", "ingestion", "generate"])
def test_detection_side_packages_never_import_evaluation(package: str) -> None:
    for path in (PROJECT_ROOT / "src" / package).rglob("*.py"):
        assert not any(name.startswith("src.evaluation") for name in _imports(path)), path


def test_audit_package_never_imports_the_generator() -> None:
    for path in (PROJECT_ROOT / "src" / "audit").rglob("*.py"):
        assert not any(name.startswith("src.generate") for name in _imports(path)), path


def test_only_evaluate_reads_ground_truth_files() -> None:
    readers = [
        path.relative_to(PROJECT_ROOT).as_posix()
        for path in (PROJECT_ROOT / "src").rglob("*.py")
        if "GROUND_TRUTH_FILE" in path.read_text(encoding="utf-8")
        or "ground_truth.csv" in path.read_text(encoding="utf-8")
    ]

    assert readers == ["src/evaluation/evaluate.py"]


# --- Seeds ----------------------------------------------------------------------------


def test_development_and_test_seeds_are_disjoint() -> None:
    assert DEVELOPMENT_SEEDS and TEST_SEEDS
    assert not set(DEVELOPMENT_SEEDS) & set(TEST_SEEDS)


@pytest.mark.parametrize(
    ("split", "seeds"),
    [
        (Split.DEVELOPMENT, [TEST_SEEDS[0]]),
        (Split.TEST, [DEVELOPMENT_SEEDS[0]]),
        (Split.DEVELOPMENT, []),
    ],
)
def test_seeds_from_the_other_split_are_refused(
    split: Split, seeds: list[int], tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="seeds"):
        run_evaluation(split, tmp_path, seeds=seeds, generator_settings=SMALL)


def test_work_directory_must_exist(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="work directory"):
        run_evaluation(Split.DEVELOPMENT, tmp_path / "missing", seeds=[SEED])


# --- Pipeline results -----------------------------------------------------------------


def test_results_describe_the_run(results: dict[str, Any]) -> None:
    assert results["split"] == "development"
    assert results["seeds"] == [SEED]
    assert len(results["rules_config_sha256"]) == 64
    assert results["generator_settings"] == SMALL
    assert results["evaluated_anomaly_types"] == [t.anomaly_type for t in EVALUATION_TARGETS]
    assert results["not_evaluated_anomaly_types"] == list(NOT_EVALUATED_ANOMALY_TYPES)


def test_transaction_counts_are_consistent_with_the_labels(
    results: dict[str, Any], tmp_path: Path
) -> None:
    paths = DatasetPaths.for_seed(tmp_path, SEED)
    materialize_dataset(GeneratorConfig(seed=SEED, **SMALL), paths)
    ground_truth = load_ground_truth(paths.ground_truth_directory)
    (seed_result,) = results["per_seed"]

    for target in EVALUATION_TARGETS:
        rule = seed_result["rules"][target.rule_id]
        labelled = ground_truth[
            (ground_truth["anomaly_type"] == target.anomaly_type)
            & (ground_truth["entity_type"] == target.entity_type.value)
        ]
        assert rule["true_positives"] + rule["false_negatives"] == labelled["entity_id"].nunique()
        assert rule["population_size"] == (
            rule["true_positives"]
            + rule["false_positives"]
            + rule["false_negatives"]
            + rule["true_negatives"]
        )
        for ratio in ("precision", "recall", "false_positive_rate"):
            assert rule[ratio] is None or 0.0 <= rule[ratio] <= 1.0


def test_scenario_results_cover_every_evaluated_anomaly_type(results: dict[str, Any]) -> None:
    (seed_result,) = results["per_seed"]
    by_type = seed_result["scenarios"]["by_anomaly_type"]

    assert set(by_type) == {t.anomaly_type for t in EVALUATION_TARGETS}
    assert seed_result["scenarios"]["overall"]["total"] == sum(v["total"] for v in by_type.values())
    assert set(seed_result["not_evaluated_anomaly_types"]) == set(NOT_EVALUATED_ANOMALY_TYPES)


def test_runtime_is_recorded_per_rule(results: dict[str, Any]) -> None:
    (seed_result,) = results["per_seed"]

    assert set(seed_result["runtime_seconds"]) == {t.rule_id for t in EVALUATION_TARGETS}
    assert all(value > 0 for value in seed_result["runtime_seconds"].values())
    assert results["pooled"]["runtime"]["benford"]["runs"] == 1


def test_pooled_results_equal_the_single_seed(results: dict[str, Any]) -> None:
    (seed_result,) = results["per_seed"]

    for rule_id, pooled in results["pooled"]["rules"].items():
        for field in ("true_positives", "false_positives", "false_negatives", "true_negatives"):
            assert pooled[field] == seed_result["rules"][rule_id][field]


def test_same_seed_gives_the_same_scores(results: dict[str, Any], tmp_path: Path) -> None:
    again = run_evaluation(Split.DEVELOPMENT, tmp_path, seeds=[SEED], generator_settings=SMALL)

    strip = lambda r: {k: v for k, v in r["per_seed"][0].items() if k != "runtime_seconds"}  # noqa: E731
    assert strip(again) == strip(results)


def test_label_and_detection_datasets_must_match(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        evaluate, "load_generation_metadata", lambda directory: {"dataset_id": "another"}
    )

    with pytest.raises(RuntimeError, match="does not match"):
        evaluate_seed(SEED, tmp_path, load_rules(), SMALL)


# --- Storage of datasets and results --------------------------------------------------


def test_materialize_refuses_to_overwrite(stored: DatasetPaths) -> None:
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        materialize_dataset(GeneratorConfig(seed=SEED, **SMALL), stored)


def test_missing_or_malformed_ground_truth_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="ground-truth file not found"):
        load_ground_truth(tmp_path)

    pd.DataFrame({"scenario_id": ["s"], "label": ["x"]}).to_csv(
        tmp_path / GROUND_TRUTH_FILE, index=False
    )
    with pytest.raises(ValueError, match="not the ground-truth schema"):
        load_ground_truth(tmp_path)


def test_loaded_ground_truth_has_the_expected_types(stored: DatasetPaths) -> None:
    ground_truth = load_ground_truth(stored.ground_truth_directory)

    assert list(ground_truth.columns) == list(GROUND_TRUTH_DTYPES)
    assert ground_truth["injected"].dtype == bool


def test_results_are_saved_as_json_without_overwriting(
    results: dict[str, Any], tmp_path: Path
) -> None:
    path = tmp_path / "results.json"
    save_results(results, path)

    assert json.loads(path.read_text(encoding="utf-8"))["seeds"] == [SEED]
    with pytest.raises(FileExistsError):
        save_results(results, path)
    with pytest.raises(FileNotFoundError, match="results directory"):
        save_results(results, tmp_path / "missing" / "results.json")


def test_non_finite_numbers_are_not_written(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="non-finite"):
        save_results({"value": float("nan")}, tmp_path / "bad.json")


def test_command_line_writes_results(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    real_run = evaluate.run_evaluation
    monkeypatch.setattr(
        evaluate,
        "run_evaluation",
        lambda split, work, rules: real_run(
            split, work, rules, seeds=[SEED], generator_settings=SMALL
        ),
    )
    work, output = tmp_path / "work", tmp_path / "out.json"
    work.mkdir()

    assert main(["--split", "development", "--work-dir", str(work), "--output", str(output)]) == 0
    assert json.loads(output.read_text(encoding="utf-8"))["split"] == "development"
    assert "wrote development results" in capsys.readouterr().out


def test_work_directory_must_be_a_path_object() -> None:
    with pytest.raises(TypeError, match="pathlib.Path"):
        run_evaluation(Split.DEVELOPMENT, "work", seeds=[SEED])  # type: ignore[arg-type]
