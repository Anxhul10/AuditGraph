"""Evaluation of the deterministic audit engine against injected ground truth.

This is the **only** module permitted to load ground-truth data.

Evaluation boundary
-------------------
For each seed the pipeline keeps detection and labels physically apart:

1. ``materialize_dataset`` generates a dataset and immediately splits it: validated
   detector tables go into a DuckDB file, ground truth and generation metadata into a
   separate directory.
2. ``detect`` opens **only** the DuckDB file, read-only, and runs the audit engine. The
   engine receives an analytical database and the rules configuration - nothing else.
3. ``load_ground_truth`` reads the label directory, and is called only after detection
   has finished.
4. ``score_seed`` compares findings with labels using ``src.evaluation.metrics``.

Seeds and tuning
----------------
Development seeds and test seeds are disjoint. Rule thresholds may be tuned only by
looking at development results; test results are produced once the rules are frozen.
Every result records its split and the SHA-256 of the rules file used.

Label-to-rule mapping
---------------------
``EVALUATION_TARGETS`` fixes, per anomaly type, the rule that should detect it, the
entity type its transaction-level metrics are measured on (every entity of that type
in the dataset is the population) and the entity types whose flagging counts as
detecting a scenario instance. Anomaly types without a rule are reported as not
evaluated rather than given numbers.
"""

import argparse
import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import pandas as pd

from src.audit.engine import AuditRunResult, run_audit
from src.audit.models import ENTITY_TABLE, EntityType, Finding
from src.config import DEFAULT_RULES_PATH, RulesConfig, load_rules
from src.evaluation.metrics import (
    ConfusionCounts,
    DetectionRate,
    EntityKey,
    ScenarioInstance,
    scenario_level_metrics,
    summarize_runtimes,
    transaction_level_metrics,
)
from src.generate.generator import GenerationMetadata, GeneratorConfig, generate_dataset
from src.generate.scenarios import GROUND_TRUTH_DTYPES
from src.ingestion.validation import detector_tables_from, validate_detector_tables
from src.storage.analytical_db import AnalyticalDatabase

DEVELOPMENT_SEEDS: tuple[int, ...] = (101, 102, 103)
TEST_SEEDS: tuple[int, ...] = (901, 902, 903)

FINANCIAL_DATABASE_FILE = "financial.duckdb"
GROUND_TRUTH_DIRECTORY = "ground_truth"
GROUND_TRUTH_FILE = "ground_truth.csv"
GENERATION_METADATA_FILE = "generation_metadata.json"
RESULTS_SCHEMA_VERSION = "1"


class Split(StrEnum):
    DEVELOPMENT = "development"
    TEST = "test"


SPLIT_SEEDS: dict[Split, tuple[int, ...]] = {
    Split.DEVELOPMENT: DEVELOPMENT_SEEDS,
    Split.TEST: TEST_SEEDS,
}
if set(DEVELOPMENT_SEEDS) & set(TEST_SEEDS):  # pragma: no cover - guards edits to the constants
    raise RuntimeError("development and test seeds must not overlap")


@dataclass(frozen=True)
class EvaluationTarget:
    anomaly_type: str
    rule_id: str
    entity_type: EntityType
    designated_entity_types: frozenset[EntityType]


EVALUATION_TARGETS: tuple[EvaluationTarget, ...] = (
    EvaluationTarget(
        "duplicate_invoice",
        "duplicate_invoices",
        EntityType.INVOICE,
        frozenset({EntityType.INVOICE}),
    ),
    EvaluationTarget(
        "split_payment", "split_payments", EntityType.PAYMENT, frozenset({EntityType.PAYMENT})
    ),
    EvaluationTarget(
        "three_way_mismatch",
        "three_way_mismatch",
        EntityType.INVOICE,
        frozenset({EntityType.PURCHASE_ORDER, EntityType.INVOICE, EntityType.PAYMENT}),
    ),
    EvaluationTarget(
        "vendor_outlier", "vendor_outliers", EntityType.PAYMENT, frozenset({EntityType.PAYMENT})
    ),
    EvaluationTarget(
        "segregation_of_duties",
        "segregation_of_duties",
        EntityType.PAYMENT,
        frozenset({EntityType.PAYMENT}),
    ),
    EvaluationTarget(
        "benford_deviation", "benford", EntityType.VENDOR, frozenset({EntityType.VENDOR})
    ),
)
# Injected patterns that no deterministic rule detects yet (graph analysis is later).
NOT_EVALUATED_ANOMALY_TYPES: tuple[str, ...] = ("shared_bank_account", "similar_vendor_name")


@dataclass(frozen=True)
class DatasetPaths:
    financial_database: Path
    ground_truth_directory: Path

    @classmethod
    def for_seed(cls, work_directory: Path, seed: int) -> "DatasetPaths":
        seed_directory = work_directory / f"seed-{seed}"
        return cls(
            financial_database=seed_directory / FINANCIAL_DATABASE_FILE,
            ground_truth_directory=seed_directory / GROUND_TRUTH_DIRECTORY,
        )


@dataclass(frozen=True)
class DetectionRun:
    """Everything detection produced, gathered without any ground truth."""

    audit: AuditRunResult
    populations: dict[EntityType, frozenset[EntityKey]]


# --- 1. Generate and split ------------------------------------------------------------


def _require_directory(path: Path, purpose: str) -> None:
    if not isinstance(path, Path):
        raise TypeError(f"{purpose} must be a pathlib.Path, got {type(path).__name__}")
    if not path.is_dir():
        raise FileNotFoundError(f"{purpose} does not exist: {path}")


def materialize_dataset(config: GeneratorConfig, paths: DatasetPaths) -> GenerationMetadata:
    """Generate a dataset and store detector data and labels in separate places.

    Raises:
        FileExistsError: if either destination already exists (nothing is overwritten).
        DatasetValidationError: if the generated detector tables fail validation.
    """
    for target in (paths.financial_database, paths.ground_truth_directory):
        if target.exists():
            raise FileExistsError(f"refusing to overwrite existing {target}")
    dataset = generate_dataset(config)
    tables = detector_tables_from(dataset.financial)
    validate_detector_tables(tables).raise_if_invalid()

    paths.financial_database.parent.mkdir(parents=True, exist_ok=True)
    with AnalyticalDatabase.open(paths.financial_database) as database:
        database.load_tables(tables)

    paths.ground_truth_directory.mkdir(parents=True)
    dataset.evaluation.ground_truth.to_csv(
        paths.ground_truth_directory / GROUND_TRUTH_FILE, index=False
    )
    (paths.ground_truth_directory / GENERATION_METADATA_FILE).write_text(
        json.dumps(dataset.evaluation.generation_metadata.__dict__, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return dataset.evaluation.generation_metadata


# --- 2. Detect (no ground truth in reach) ---------------------------------------------


def detect(financial_database: Path, rules: RulesConfig) -> DetectionRun:
    """Run the audit engine on a stored financial database, opened read-only."""
    with AnalyticalDatabase.open(financial_database, read_only=True) as database:
        audit = run_audit(database, rules)
        populations = {
            entity_type: frozenset(
                (entity_type.value, row["entity_id"])
                for row in database.fetch_records(
                    f"SELECT {_id_column(entity_type)} AS entity_id "
                    f"FROM {ENTITY_TABLE[entity_type].value}"
                )
            )
            for entity_type in EntityType
        }
    return DetectionRun(audit=audit, populations=populations)


def _id_column(entity_type: EntityType) -> str:
    return {
        EntityType.VENDOR: "vendor_id",
        EntityType.EMPLOYEE: "employee_id",
        EntityType.PURCHASE_ORDER: "po_id",
        EntityType.INVOICE: "invoice_id",
        EntityType.PAYMENT: "payment_id",
    }[entity_type]


# --- 3. Load ground truth (only here, only after detection) ---------------------------


def load_ground_truth(ground_truth_directory: Path) -> pd.DataFrame:
    """Read the ground-truth labels written by ``materialize_dataset``.

    Raises:
        FileNotFoundError: if the label file is missing.
        ValueError: if its columns are not the ground-truth schema.
    """
    path = ground_truth_directory / GROUND_TRUTH_FILE
    if not path.is_file():
        raise FileNotFoundError(f"ground-truth file not found: {path}")
    frame = pd.read_csv(
        path, dtype={c: "str" for c, t in GROUND_TRUTH_DTYPES.items() if t == "str"}
    )
    if list(frame.columns) != list(GROUND_TRUTH_DTYPES):
        raise ValueError(f"{path} columns {list(frame.columns)} are not the ground-truth schema")
    return frame.astype(GROUND_TRUTH_DTYPES)


def load_generation_metadata(ground_truth_directory: Path) -> dict[str, Any]:
    return json.loads(
        (ground_truth_directory / GENERATION_METADATA_FILE).read_text(encoding="utf-8")
    )


# --- 4. Score -------------------------------------------------------------------------


def flagged_entities(findings: Iterable[Finding], rule_id: str) -> frozenset[EntityKey]:
    return frozenset(
        (entity.entity_type.value, entity.entity_id)
        for finding in findings
        if finding.rule_id == rule_id
        for entity in finding.entities
    )


def _labelled(ground_truth: pd.DataFrame, anomaly_type: str) -> pd.DataFrame:
    return ground_truth[ground_truth["anomaly_type"] == anomaly_type]


def _keys(rows: pd.DataFrame, entity_types: Iterable[EntityType]) -> frozenset[EntityKey]:
    wanted = {entity_type.value for entity_type in entity_types}
    selected = rows[rows["entity_type"].isin(wanted)]
    return frozenset(zip(selected["entity_type"], selected["entity_id"], strict=True))


def _counts_dict(counts: ConfusionCounts) -> dict[str, Any]:
    return {
        "population_size": counts.population_size,
        "true_positives": counts.true_positives,
        "false_positives": counts.false_positives,
        "false_negatives": counts.false_negatives,
        "true_negatives": counts.true_negatives,
        "precision": counts.precision,
        "recall": counts.recall,
        "false_positive_rate": counts.false_positive_rate,
    }


def _rate_dict(rate: DetectionRate) -> dict[str, Any]:
    return {"detected": rate.detected, "total": rate.total, "detection_rate": rate.rate}


def score_seed(detection: DetectionRun, ground_truth: pd.DataFrame) -> dict[str, Any]:
    """Transaction-level and scenario-level results for one seed."""
    rules: dict[str, Any] = {}
    instances: list[ScenarioInstance] = []
    all_flagged: set[EntityKey] = set()

    for target in EVALUATION_TARGETS:
        labelled = _labelled(ground_truth, target.anomaly_type)
        flagged = flagged_entities(detection.audit.findings, target.rule_id)
        all_flagged |= flagged
        population = detection.populations[target.entity_type]
        predicted = frozenset(key for key in flagged if key[0] == target.entity_type.value)
        actual = _keys(labelled, [target.entity_type])
        counts = transaction_level_metrics(population, actual, predicted)
        other_labels = _keys(
            ground_truth[ground_truth["anomaly_type"] != target.anomaly_type], [target.entity_type]
        )
        rules[target.rule_id] = {
            "anomaly_type": target.anomaly_type,
            "entity_type": target.entity_type.value,
            "finding_count": len(detection.audit.findings_for(target.rule_id)),
            **_counts_dict(counts),
            "false_positives_labelled_as_other_anomalies": len((predicted - actual) & other_labels),
        }
        for scenario_id, rows in labelled.groupby("scenario_id", sort=True):
            instances.append(
                ScenarioInstance(
                    str(scenario_id),
                    target.anomaly_type,
                    _keys(rows, target.designated_entity_types),
                )
            )

    scenarios = scenario_level_metrics(instances, all_flagged)
    return {
        "dataset_id": detection.audit.dataset_id,
        "finding_count": len(detection.audit.findings),
        "rules": rules,
        "scenarios": {
            "overall": _rate_dict(scenarios.overall),
            "by_anomaly_type": {k: _rate_dict(v) for k, v in scenarios.by_anomaly_type.items()},
            "missed_scenario_ids": list(scenarios.missed_scenario_ids),
        },
        "runtime_seconds": {
            s.rule_id: s.runtime_seconds for s in detection.audit.rule_summaries if s.enabled
        },
        "not_evaluated_anomaly_types": {
            anomaly_type: int(_labelled(ground_truth, anomaly_type)["scenario_id"].nunique())
            for anomaly_type in NOT_EVALUATED_ANOMALY_TYPES
        },
    }


# --- Seeds, aggregation and output ----------------------------------------------------


def evaluate_seed(
    seed: int,
    work_directory: Path,
    rules: RulesConfig,
    generator_settings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate, store, detect, then load labels and score one seed."""
    paths = DatasetPaths.for_seed(work_directory, seed)
    materialize_dataset(GeneratorConfig(seed=seed, **dict(generator_settings or {})), paths)
    detection = detect(paths.financial_database, rules)
    ground_truth = load_ground_truth(paths.ground_truth_directory)
    generation = load_generation_metadata(paths.ground_truth_directory)
    if generation["dataset_id"] != detection.audit.dataset_id:
        raise RuntimeError(
            f"label dataset {generation['dataset_id']} does not match detected dataset "
            f"{detection.audit.dataset_id}"
        )
    return {"seed": seed, **score_seed(detection, ground_truth)}


def _pooled(per_seed: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rules: dict[str, Any] = {}
    for target in EVALUATION_TARGETS:
        totals = ConfusionCounts(
            *(
                sum(seed["rules"][target.rule_id][field] for seed in per_seed)
                for field in (
                    "true_positives",
                    "false_positives",
                    "false_negatives",
                    "true_negatives",
                )
            )
        )
        rules[target.rule_id] = {
            "anomaly_type": target.anomaly_type,
            **_counts_dict(totals),
            "false_positives_labelled_as_other_anomalies": sum(
                seed["rules"][target.rule_id]["false_positives_labelled_as_other_anomalies"]
                for seed in per_seed
            ),
        }
    by_type: dict[str, Any] = {}
    for target in EVALUATION_TARGETS:
        detected = sum(
            s["scenarios"]["by_anomaly_type"].get(target.anomaly_type, {}).get("detected", 0)
            for s in per_seed
        )
        total = sum(
            s["scenarios"]["by_anomaly_type"].get(target.anomaly_type, {}).get("total", 0)
            for s in per_seed
        )
        by_type[target.anomaly_type] = _rate_dict(DetectionRate(detected, total))
    overall = DetectionRate(
        sum(s["scenarios"]["overall"]["detected"] for s in per_seed),
        sum(s["scenarios"]["overall"]["total"] for s in per_seed),
    )
    runtimes = summarize_runtimes(
        {
            rule_id: [
                seed["runtime_seconds"][rule_id]
                for seed in per_seed
                if rule_id in seed["runtime_seconds"]
            ]
            for rule_id in {r for seed in per_seed for r in seed["runtime_seconds"]}
        }
    )
    return {
        "rules": rules,
        "scenarios": {"overall": _rate_dict(overall), "by_anomaly_type": by_type},
        "runtime": {rule_id: summary.__dict__ for rule_id, summary in runtimes.items()},
    }


def run_evaluation(
    split: Split,
    work_directory: Path,
    rules_path: Path = DEFAULT_RULES_PATH,
    seeds: Sequence[int] | None = None,
    generator_settings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate every seed of ``split`` and pool the results.

    ``seeds`` may narrow the split's seeds but never mix in seeds from the other split.

    Raises:
        ValueError: if a requested seed does not belong to ``split``.
        FileNotFoundError: if ``work_directory`` does not exist.
    """
    split = Split(split)
    _require_directory(work_directory, "work directory")
    chosen = tuple(seeds) if seeds is not None else SPLIT_SEEDS[split]
    foreign = sorted(set(chosen) - set(SPLIT_SEEDS[split]))
    if foreign or not chosen:
        raise ValueError(
            f"seeds {foreign or list(chosen)} are not {split.value} seeds "
            f"{list(SPLIT_SEEDS[split])}"
        )
    rules = load_rules(rules_path)
    per_seed = [evaluate_seed(seed, work_directory, rules, generator_settings) for seed in chosen]
    return {
        "schema_version": RESULTS_SCHEMA_VERSION,
        "split": split.value,
        "seeds": list(chosen),
        "rules_config_sha256": hashlib.sha256(rules_path.read_bytes()).hexdigest(),
        "generator_settings": dict(generator_settings or {}),
        "evaluated_anomaly_types": [t.anomaly_type for t in EVALUATION_TARGETS],
        "not_evaluated_anomaly_types": list(NOT_EVALUATED_ANOMALY_TYPES),
        "per_seed": per_seed,
        "pooled": _pooled(per_seed),
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"refusing to write non-finite number {value} to results")
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    return value


def save_results(results: Mapping[str, Any], path: Path) -> None:
    """Write results as JSON. The parent directory must exist; files are not overwritten."""
    _require_directory(path.parent, "results directory")
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing results file {path}")
    path.write_text(
        json.dumps(_json_safe(dict(results)), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate audit rules against ground truth.")
    parser.add_argument("--split", choices=[s.value for s in Split], required=True)
    parser.add_argument("--work-dir", type=Path, required=True, help="existing, empty directory")
    parser.add_argument("--output", type=Path, required=True, help="results JSON to create")
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES_PATH)
    arguments = parser.parse_args(argv)
    results = run_evaluation(Split(arguments.split), arguments.work_dir, arguments.rules)
    save_results(results, arguments.output)
    print(f"wrote {arguments.split} results for seeds {results['seeds']} to {arguments.output}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
