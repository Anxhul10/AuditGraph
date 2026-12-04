"""Evaluation metrics for audit-rule output. Pure functions on in-memory values.

This module never reads files or databases and never loads ground truth; the caller
(``src/evaluation/evaluate.py``) prepares the inputs.

Entities are identified by an ``EntityKey`` of ``(entity_type, entity_id)`` so that,
for example, a vendor ID and a payment ID can never be confused.

Transaction-level metrics
-------------------------
Computed over one explicit **population**: every entity that could have been flagged,
for example all payment IDs in the dataset.

* Actual positives: entities in the population labelled as anomalous.
* Actual negatives: every other entity in the population.
* Predicted positives: entities in the population that a rule flagged.

Both the actual and the predicted sets must lie inside the population; anything else
raises ``ValueError`` instead of being silently dropped.

* precision = TP / (TP + FP)
* recall = TP / (TP + FN)
* false-positive rate = FP / (FP + TN)

Scenario-level metrics
----------------------
Kept separate from transaction-level metrics. Each injected scenario instance names
its *designated* affected entities. An instance counts as **detected** when at least
one designated entity is flagged - for a split payment, at least one of its payments.
detection rate = detected instances / instances, overall and per anomaly type.

Zero denominators
-----------------
A ratio whose denominator is zero is undefined and reported as ``None``, never as 0 or
NaN: 0 would claim total failure and 1 total success where nothing could be measured.
"""

import math
import statistics
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

EntityKey = tuple[str, str]


def safe_ratio(numerator: int | float, denominator: int | float) -> float | None:
    """``numerator / denominator``, or ``None`` when the denominator is zero."""
    if denominator < 0 or numerator < 0:
        raise ValueError("ratio terms must be non-negative")
    if denominator == 0:
        return None
    return numerator / denominator


def _require_keys(keys: Iterable[EntityKey], name: str) -> frozenset[EntityKey]:
    items = list(keys)
    for key in items:
        if (
            not isinstance(key, tuple)
            or len(key) != 2
            or not all(isinstance(part, str) and part for part in key)
        ):
            raise ValueError(
                f"{name} must contain (entity_type, entity_id) string pairs, got {key!r}"
            )
    unique = frozenset(items)
    if len(unique) != len(items):
        repeated = [key for key, count in Counter(items).items() if count > 1]
        raise ValueError(f"{name} contains repeated entities: {repeated[:5]}")
    return unique


# --- Transaction level ----------------------------------------------------------------


@dataclass(frozen=True)
class ConfusionCounts:
    """Confusion counts for one population, with ratios derived from them."""

    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int

    @property
    def population_size(self) -> int:
        return (
            self.true_positives + self.false_positives + self.false_negatives + self.true_negatives
        )

    @property
    def actual_positives(self) -> int:
        return self.true_positives + self.false_negatives

    @property
    def actual_negatives(self) -> int:
        return self.false_positives + self.true_negatives

    @property
    def predicted_positives(self) -> int:
        return self.true_positives + self.false_positives

    @property
    def precision(self) -> float | None:
        return safe_ratio(self.true_positives, self.predicted_positives)

    @property
    def recall(self) -> float | None:
        return safe_ratio(self.true_positives, self.actual_positives)

    @property
    def false_positive_rate(self) -> float | None:
        return safe_ratio(self.false_positives, self.actual_negatives)


def transaction_level_metrics(
    population: Iterable[EntityKey],
    actual_positives: Iterable[EntityKey],
    predicted_positives: Iterable[EntityKey],
) -> ConfusionCounts:
    """Confusion counts for flagged vs labelled entities within ``population``.

    Raises:
        ValueError: if any key is malformed or repeated, or if an actual or predicted
            entity is not in the population.
    """
    universe = _require_keys(population, "population")
    actual = _require_keys(actual_positives, "actual_positives")
    predicted = _require_keys(predicted_positives, "predicted_positives")
    for name, keys in (("actual_positives", actual), ("predicted_positives", predicted)):
        outside = sorted(keys - universe)
        if outside:
            raise ValueError(f"{name} contains entities outside the population: {outside[:5]}")

    true_positives = len(actual & predicted)
    false_positives = len(predicted - actual)
    false_negatives = len(actual - predicted)
    return ConfusionCounts(
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        true_negatives=len(universe) - true_positives - false_positives - false_negatives,
    )


# --- Scenario level -------------------------------------------------------------------


@dataclass(frozen=True)
class ScenarioInstance:
    """One injected scenario and the entities whose flagging counts as detecting it."""

    scenario_id: str
    anomaly_type: str
    designated_entities: frozenset[EntityKey]

    def __post_init__(self) -> None:
        if not self.scenario_id or not self.anomaly_type:
            raise ValueError("scenario_id and anomaly_type must be non-empty")
        if not self.designated_entities:
            raise ValueError(
                f"scenario {self.scenario_id} has no designated entities and could never "
                "be detected"
            )
        _require_keys(self.designated_entities, f"designated_entities of {self.scenario_id}")


@dataclass(frozen=True)
class DetectionRate:
    detected: int
    total: int

    @property
    def rate(self) -> float | None:
        return safe_ratio(self.detected, self.total)


@dataclass(frozen=True)
class ScenarioDetectionSummary:
    overall: DetectionRate
    by_anomaly_type: dict[str, DetectionRate]
    detected_scenario_ids: tuple[str, ...]
    missed_scenario_ids: tuple[str, ...]


def is_detected(instance: ScenarioInstance, flagged: frozenset[EntityKey]) -> bool:
    """True when at least one designated entity of ``instance`` is flagged."""
    return not instance.designated_entities.isdisjoint(flagged)


def scenario_level_metrics(
    instances: Iterable[ScenarioInstance], flagged_entities: Iterable[EntityKey]
) -> ScenarioDetectionSummary:
    """Detection rate over scenario instances, overall and per anomaly type.

    Raises:
        ValueError: if scenario IDs repeat or a flagged key is malformed or repeated.
    """
    scenarios = list(instances)
    flagged = _require_keys(flagged_entities, "flagged_entities")
    scenario_ids = [instance.scenario_id for instance in scenarios]
    repeated = [sid for sid, count in Counter(scenario_ids).items() if count > 1]
    if repeated:
        raise ValueError(f"scenario IDs repeat: {repeated[:5]}")

    ordered = sorted(scenarios, key=lambda instance: instance.scenario_id)
    detected = [instance for instance in ordered if is_detected(instance, flagged)]
    detected_ids = {instance.scenario_id for instance in detected}
    by_type: dict[str, DetectionRate] = {}
    for anomaly_type in sorted({instance.anomaly_type for instance in ordered}):
        of_type = [instance for instance in ordered if instance.anomaly_type == anomaly_type]
        by_type[anomaly_type] = DetectionRate(
            detected=sum(instance.scenario_id in detected_ids for instance in of_type),
            total=len(of_type),
        )
    return ScenarioDetectionSummary(
        overall=DetectionRate(detected=len(detected), total=len(ordered)),
        by_anomaly_type=by_type,
        detected_scenario_ids=tuple(instance.scenario_id for instance in detected),
        missed_scenario_ids=tuple(
            instance.scenario_id for instance in ordered if instance.scenario_id not in detected_ids
        ),
    )


# --- Runtime --------------------------------------------------------------------------


@dataclass(frozen=True)
class RuntimeSummary:
    rule_id: str
    runs: int
    total_seconds: float
    mean_seconds: float | None
    median_seconds: float | None
    min_seconds: float | None
    max_seconds: float | None


def summarize_runtimes(runtimes: Mapping[str, Sequence[float]]) -> dict[str, RuntimeSummary]:
    """Per-rule runtime statistics over repeated runs, keyed and ordered by rule ID.

    Raises:
        ValueError: if a runtime is negative, infinite or NaN.
    """
    summaries: dict[str, RuntimeSummary] = {}
    for rule_id in sorted(runtimes):
        values = [float(value) for value in runtimes[rule_id]]
        for value in values:
            if not math.isfinite(value) or value < 0:
                raise ValueError(
                    f"runtime for {rule_id} must be finite and non-negative, got {value}"
                )
        summaries[rule_id] = RuntimeSummary(
            rule_id=rule_id,
            runs=len(values),
            total_seconds=sum(values),
            mean_seconds=statistics.fmean(values) if values else None,
            median_seconds=statistics.median(values) if values else None,
            min_seconds=min(values) if values else None,
            max_seconds=max(values) if values else None,
        )
    return summaries
