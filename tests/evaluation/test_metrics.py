"""Hand-calculated examples for the evaluation metrics."""

import math
from pathlib import Path

import pytest

from src.evaluation import metrics
from src.evaluation.metrics import (
    ConfusionCounts,
    DetectionRate,
    ScenarioInstance,
    is_detected,
    safe_ratio,
    scenario_level_metrics,
    summarize_runtimes,
    transaction_level_metrics,
)


def payments(*numbers: int) -> list[tuple[str, str]]:
    return [("payment", f"PAY{n}") for n in numbers]


# --- safe_ratio -----------------------------------------------------------------------


def test_safe_ratio_divides_normally() -> None:
    assert safe_ratio(1, 4) == 0.25
    assert safe_ratio(0, 3) == 0.0


def test_safe_ratio_with_zero_denominator_is_undefined() -> None:
    assert safe_ratio(0, 0) is None


def test_safe_ratio_rejects_negative_terms() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        safe_ratio(-1, 3)
    with pytest.raises(ValueError, match="non-negative"):
        safe_ratio(1, -3)


# --- Transaction level: hand-calculated -----------------------------------------------


def test_worked_example() -> None:
    """Population 1..10; actual {1,2,3}; flagged {2,3,4,5}.

    TP = {2,3} = 2, FP = {4,5} = 2, FN = {1} = 1, TN = {6..10} = 5.
    precision = 2/4, recall = 2/3, false-positive rate = 2/7.
    """
    counts = transaction_level_metrics(
        payments(*range(1, 11)), payments(1, 2, 3), payments(2, 3, 4, 5)
    )

    assert counts == ConfusionCounts(
        true_positives=2, false_positives=2, false_negatives=1, true_negatives=5
    )
    assert counts.population_size == 10
    assert counts.actual_positives == 3
    assert counts.actual_negatives == 7
    assert counts.predicted_positives == 4
    assert counts.precision == pytest.approx(0.5)
    assert counts.recall == pytest.approx(2 / 3)
    assert counts.false_positive_rate == pytest.approx(2 / 7)


def test_perfect_detection() -> None:
    counts = transaction_level_metrics(payments(1, 2, 3, 4), payments(1, 2), payments(1, 2))

    assert (counts.precision, counts.recall, counts.false_positive_rate) == (1.0, 1.0, 0.0)


def test_everything_flagged() -> None:
    """Population 1..4, actual {1}: flagging all gives precision 1/4, recall 1, FPR 3/3."""
    counts = transaction_level_metrics(payments(1, 2, 3, 4), payments(1), payments(1, 2, 3, 4))

    assert counts.precision == pytest.approx(0.25)
    assert counts.recall == 1.0
    assert counts.false_positive_rate == 1.0


def test_same_id_under_different_entity_types_is_not_confused() -> None:
    population = [("vendor", "X1"), ("payment", "X1")]

    counts = transaction_level_metrics(population, [("vendor", "X1")], [("payment", "X1")])

    assert (counts.true_positives, counts.false_positives, counts.false_negatives) == (0, 1, 1)


# --- Transaction level: zero denominators ---------------------------------------------


def test_nothing_flagged_makes_precision_undefined() -> None:
    counts = transaction_level_metrics(payments(1, 2, 3), payments(1), [])

    assert counts.precision is None
    assert counts.recall == 0.0
    assert counts.false_positive_rate == 0.0


def test_no_actual_positives_makes_recall_undefined() -> None:
    counts = transaction_level_metrics(payments(1, 2, 3), [], payments(2))

    assert counts.recall is None
    assert counts.precision == 0.0
    assert counts.false_positive_rate == pytest.approx(1 / 3)


def test_population_with_no_negatives_makes_false_positive_rate_undefined() -> None:
    counts = transaction_level_metrics(payments(1, 2), payments(1, 2), payments(1))

    assert counts.false_positive_rate is None
    assert counts.recall == 0.5


def test_empty_population_makes_every_ratio_undefined() -> None:
    counts = transaction_level_metrics([], [], [])

    assert counts.population_size == 0
    assert (counts.precision, counts.recall, counts.false_positive_rate) == (None, None, None)


# --- Transaction level: invalid input -------------------------------------------------


@pytest.mark.parametrize("argument", ["actual", "predicted"])
def test_entities_outside_the_population_are_rejected(argument: str) -> None:
    outside = payments(99)
    actual = outside if argument == "actual" else []
    predicted = outside if argument == "predicted" else []

    with pytest.raises(ValueError, match="outside the population"):
        transaction_level_metrics(payments(1, 2), actual, predicted)


def test_repeated_entities_are_rejected() -> None:
    with pytest.raises(ValueError, match="repeated entities"):
        transaction_level_metrics(payments(1, 1, 2), [], [])


@pytest.mark.parametrize(
    "bad_key", [("payment",), ("payment", ""), "PAY1", ("payment", 1), ("a", "b", "c")]
)
def test_malformed_entity_keys_are_rejected(bad_key: object) -> None:
    with pytest.raises(ValueError, match="string pairs"):
        transaction_level_metrics([bad_key], [], [])  # type: ignore[list-item]


# --- Scenario level -------------------------------------------------------------------


def split_scenario(scenario_id: str, *payment_numbers: int) -> ScenarioInstance:
    return ScenarioInstance(scenario_id, "split_payment", frozenset(payments(*payment_numbers)))


def test_split_payment_counts_as_detected_when_one_designated_payment_is_flagged() -> None:
    scenario = split_scenario("split_payment-0001", 1, 2, 3)

    assert is_detected(scenario, frozenset(payments(2)))
    assert is_detected(scenario, frozenset(payments(1, 2, 3)))
    assert not is_detected(scenario, frozenset(payments(4, 5)))
    assert not is_detected(scenario, frozenset())


def test_worked_scenario_example() -> None:
    """Three split scenarios and one duplicate; flagged payments 2 and 7, invoice I9.

    split-1 {1,2,3}: payment 2 flagged -> detected
    split-2 {4,5}:   nothing flagged   -> missed
    split-3 {6,7}:   payment 7 flagged -> detected
    dup-1   {I8,I9}: invoice I9 flagged -> detected
    overall 3/4; split 2/3; duplicate 1/1.
    """
    instances = [
        split_scenario("split_payment-0001", 1, 2, 3),
        split_scenario("split_payment-0002", 4, 5),
        split_scenario("split_payment-0003", 6, 7),
        ScenarioInstance(
            "duplicate_invoice-0001",
            "duplicate_invoice",
            frozenset({("invoice", "I8"), ("invoice", "I9")}),
        ),
    ]
    flagged = payments(2, 7) + [("invoice", "I9")]

    summary = scenario_level_metrics(instances, flagged)

    assert summary.overall == DetectionRate(detected=3, total=4)
    assert summary.overall.rate == pytest.approx(0.75)
    assert summary.by_anomaly_type["split_payment"] == DetectionRate(detected=2, total=3)
    assert summary.by_anomaly_type["split_payment"].rate == pytest.approx(2 / 3)
    assert summary.by_anomaly_type["duplicate_invoice"].rate == 1.0
    assert summary.detected_scenario_ids == (
        "duplicate_invoice-0001",
        "split_payment-0001",
        "split_payment-0003",
    )
    assert summary.missed_scenario_ids == ("split_payment-0002",)


def test_scenario_metrics_are_independent_of_transaction_metrics() -> None:
    """One flagged payment detects the scenario but leaves transaction recall at 1/3."""
    scenario = split_scenario("split_payment-0001", 1, 2, 3)
    flagged = payments(2)

    summary = scenario_level_metrics([scenario], flagged)
    counts = transaction_level_metrics(payments(1, 2, 3, 4), payments(1, 2, 3), flagged)

    assert summary.overall.rate == 1.0
    assert counts.recall == pytest.approx(1 / 3)


def test_no_scenarios_gives_an_undefined_detection_rate() -> None:
    summary = scenario_level_metrics([], payments(1))

    assert summary.overall == DetectionRate(detected=0, total=0)
    assert summary.overall.rate is None
    assert summary.by_anomaly_type == {}


def test_scenario_without_designated_entities_is_rejected() -> None:
    with pytest.raises(ValueError, match="could never be detected"):
        ScenarioInstance("split_payment-0001", "split_payment", frozenset())


@pytest.mark.parametrize(("scenario_id", "anomaly_type"), [("", "split_payment"), ("s-1", "")])
def test_scenario_needs_an_id_and_type(scenario_id: str, anomaly_type: str) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        ScenarioInstance(scenario_id, anomaly_type, frozenset(payments(1)))


def test_scenario_with_malformed_designated_entities_is_rejected() -> None:
    with pytest.raises(ValueError, match="string pairs"):
        ScenarioInstance("s-1", "split_payment", frozenset({("payment", "")}))


def test_repeated_scenario_ids_are_rejected() -> None:
    instances = [split_scenario("split_payment-0001", 1), split_scenario("split_payment-0001", 2)]

    with pytest.raises(ValueError, match="scenario IDs repeat"):
        scenario_level_metrics(instances, [])


# --- Runtime --------------------------------------------------------------------------


def test_runtime_summary_by_hand() -> None:
    """Runs of 0.1, 0.3, 0.2 s: total 0.6, mean 0.2, median 0.2, min 0.1, max 0.3."""
    summaries = summarize_runtimes({"split_payments": [0.1, 0.3, 0.2], "benford": [0.05]})

    split = summaries["split_payments"]
    assert list(summaries) == ["benford", "split_payments"]
    assert split.runs == 3
    assert split.total_seconds == pytest.approx(0.6)
    assert split.mean_seconds == pytest.approx(0.2)
    assert split.median_seconds == pytest.approx(0.2)
    assert (split.min_seconds, split.max_seconds) == (0.1, 0.3)
    assert summaries["benford"].median_seconds == 0.05


def test_runtime_summary_of_an_even_number_of_runs_uses_the_middle_average() -> None:
    summary = summarize_runtimes({"rule": [1.0, 4.0, 2.0, 3.0]})["rule"]

    assert summary.median_seconds == 2.5


def test_rule_without_runs_has_undefined_statistics() -> None:
    summary = summarize_runtimes({"benford": []})["benford"]

    assert summary.runs == 0
    assert summary.total_seconds == 0.0
    assert (summary.mean_seconds, summary.median_seconds) == (None, None)
    assert (summary.min_seconds, summary.max_seconds) == (None, None)


@pytest.mark.parametrize("bad", [-0.1, math.inf, math.nan])
def test_invalid_runtimes_are_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="finite and non-negative"):
        summarize_runtimes({"rule": [0.1, bad]})


# --- Boundaries -----------------------------------------------------------------------


def test_metrics_module_does_no_input_or_output() -> None:
    source = Path(metrics.__file__).read_text(encoding="utf-8")

    for forbidden in ("open(", "read_", "duckdb", "pandas", "Path(", "load_", "import os"):
        assert forbidden not in source, forbidden
