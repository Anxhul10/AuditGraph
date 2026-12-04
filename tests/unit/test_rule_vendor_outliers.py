import logging
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.audit.models import EntityType, Finding, Severity, SourceTable
from src.audit.rules import vendor_outliers
from src.audit.rules.vendor_outliers import (
    MIN_POPULATION,
    RULE_ID,
    Z_THRESHOLD,
    describe_population,
    detect_vendor_outliers,
)
from src.config import RulesConfig, load_rules
from tests.unit.rule_fixtures import VENDOR_IDS, invoice, load_database, payment

START = datetime(2025, 6, 2, 10, 0)


def rules_with(enabled: bool) -> RulesConfig:
    settings = load_rules().model_dump()
    settings["rules"]["vendor_outliers"]["enabled"] = enabled
    return RulesConfig.model_validate(settings)


def normal_amounts(count: int = 60) -> list[float]:
    """Amounts spread evenly on a log scale between 1,000 and 100,000."""
    return [round(float(a), 2) for a in np.geomspace(1_000, 100_000, count)]


def transactions(
    amounts: list[float], vendors: list[str] | None = None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    vendors = vendors or [VENDOR_IDS[n % len(VENDOR_IDS)] for n in range(len(amounts))]
    invoices, payments = [], []
    for n, (amount, vendor_id) in enumerate(zip(amounts, vendors, strict=True), start=1):
        invoices.append(invoice(f"INV{n:04d}", f"N-{n}", vendor_id=vendor_id, amount=amount))
        payments.append(
            payment(
                f"PAY{n:04d}",
                f"INV{n:04d}",
                vendor_id=vendor_id,
                amount=amount,
                paid_at=START + timedelta(days=n),
            )
        )
    return invoices, payments


def detect(
    amounts: list[float], vendors: list[str] | None = None, rules: RulesConfig | None = None
) -> list[Finding]:
    with load_database(*transactions(amounts, vendors)) as database:
        return detect_vendor_outliers(database, rules or load_rules())


def payment_ids(finding: Finding) -> list[str]:
    return [e.entity_id for e in finding.entities if e.entity_type is EntityType.PAYMENT]


def numpy_outlier_indices(amounts: list[float]) -> set[int]:
    logs = np.log(np.array(amounts))
    median = np.median(logs)
    sigma = np.median(np.abs(logs - median)) / 0.6745
    return {i for i, z in enumerate((logs - median) / sigma) if z > Z_THRESHOLD}


# --- Normal data ----------------------------------------------------------------------


def test_ordinary_spread_of_amounts_has_no_outliers() -> None:
    assert detect(normal_amounts()) == []


def test_unusually_small_payments_are_not_flagged() -> None:
    assert detect(normal_amounts() + [0.01, 0.05]) == []


# --- Outliers -------------------------------------------------------------------------


def test_large_payments_to_one_vendor_produce_one_vendor_finding() -> None:
    amounts = normal_amounts() + [50_000_000.0, 40_000_000.0]
    vendors = [VENDOR_IDS[n % 3] for n in range(60)] + ["V000002", "V000002"]

    (finding,) = detect(amounts, vendors)

    assert finding.rule_id == RULE_ID
    assert [e.entity_id for e in finding.entities if e.entity_type is EntityType.VENDOR] == [
        "V000002"
    ]
    assert payment_ids(finding) == ["PAY0061", "PAY0062"]
    assert finding.metric("outlier_payment_count") == 2
    assert finding.metric("vendor_payment_count") == 22
    assert finding.metric("population_size") == 62
    assert finding.metric("scale_method") == "mad"


def test_calculated_values_and_threshold_are_reported() -> None:
    amounts = normal_amounts() + [50_000_000.0]
    vendors = [VENDOR_IDS[n % 3] for n in range(60)] + ["V000003"]

    (finding,) = detect(amounts, vendors)

    logs = np.log(np.array(amounts))
    median = np.median(logs)
    sigma = np.median(np.abs(logs - median)) / 0.6745
    expected_z = (logs[-1] - median) / sigma
    threshold = finding.metric("threshold_amount")

    assert finding.metric("z_threshold") == Z_THRESHOLD
    assert finding.metric("robust_z_pay0061") == pytest.approx(expected_z, abs=1e-3)
    assert finding.metric("max_robust_z") == pytest.approx(expected_z, abs=1e-3)
    assert threshold == Decimal(str(round(float(np.exp(median + Z_THRESHOLD * sigma)), 2)))
    assert finding.metric("population_median_amount") == Decimal(
        str(round(float(np.exp(median)), 2))
    )
    (evidence,) = finding.evidence
    assert evidence.source_table is SourceTable.PAYMENTS
    assert evidence.source_record_id == "PAY0061"
    assert evidence.value_of("amount") == Decimal("50000000.00") > threshold
    assert evidence.value_of("vendor_id") == "V000003"
    assert f"{expected_z:.2f}" in evidence.explanation
    assert str(threshold) in evidence.explanation


def test_outliers_at_several_vendors_give_one_finding_each_in_vendor_order() -> None:
    amounts = normal_amounts() + [60_000_000.0, 70_000_000.0]
    vendors = [VENDOR_IDS[n % 3] for n in range(60)] + ["V000003", "V000001"]

    findings = detect(amounts, vendors)

    assert [f.entities[0].entity_id for f in findings] == ["V000001", "V000003"]


def test_flagged_payments_match_an_independent_numpy_calculation() -> None:
    rng = np.random.default_rng(0)
    amounts = [round(float(a), 2) for a in rng.lognormal(10.5, 1.2, size=300)]
    amounts += [round(float(a), 2) for a in rng.lognormal(18.0, 0.3, size=6)]

    findings = detect(amounts)

    flagged = {pid for f in findings for pid in payment_ids(f)}
    assert flagged == {f"PAY{i + 1:04d}" for i in numpy_outlier_indices(amounts)}
    assert flagged


def test_severity_depends_on_the_largest_z_score() -> None:
    amounts = normal_amounts() + [500_000_000.0]
    vendors = [VENDOR_IDS[n % 3] for n in range(60)] + ["V000001"]

    (finding,) = detect(amounts, vendors)

    assert finding.metric("max_robust_z") >= 5
    assert (finding.severity, finding.risk_score) == (Severity.HIGH, 0.8)


def test_moderate_outlier_is_medium_severity() -> None:
    amounts = normal_amounts()
    population = np.log(np.array(amounts + [1.0]))
    median = np.median(population)
    sigma = np.median(np.abs(population - median)) / 0.6745
    moderate = round(float(np.exp(median + 4.2 * sigma)), 2)

    (finding,) = detect(amounts + [moderate])

    assert Z_THRESHOLD < finding.metric("max_robust_z") < 5
    assert (finding.severity, finding.risk_score) == (Severity.MEDIUM, 0.6)


# --- Small and degenerate populations -------------------------------------------------


def test_population_below_the_minimum_returns_nothing_and_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    amounts = normal_amounts(MIN_POPULATION - 2) + [90_000_000.0]

    with caplog.at_level(logging.WARNING, logger=vendor_outliers.__name__):
        findings = detect(amounts)

    assert findings == []
    assert f"below the minimum population of {MIN_POPULATION}" in caplog.text


def test_population_at_the_minimum_is_evaluated() -> None:
    amounts = normal_amounts(MIN_POPULATION - 1) + [90_000_000.0]

    (finding,) = detect(amounts)

    assert finding.metric("population_size") == MIN_POPULATION


def test_no_payments_returns_nothing_and_logs(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger=vendor_outliers.__name__):
        assert detect([]) == []

    assert "0 payments" in caplog.text


def test_zero_mad_falls_back_to_mean_absolute_deviation() -> None:
    amounts = [1_000.0] * 40 + normal_amounts(20) + [80_000_000.0]

    with load_database(*transactions(amounts)) as database:
        population = describe_population(database)
        findings = detect_vendor_outliers(database, load_rules())

    assert population is not None
    assert population.scale_method == "mean_absolute_deviation"
    assert population.robust_sigma > 0
    assert any("PAY0061" in payment_ids(f) for f in findings)
    assert all(f.metric("scale_method") == "mean_absolute_deviation" for f in findings)


def test_identical_amounts_return_nothing_and_log(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger=vendor_outliers.__name__):
        assert detect([2_500.0] * 40) == []

    assert "identical" in caplog.text


# --- Configuration, determinism and safety --------------------------------------------


def test_disabled_rule_returns_no_findings() -> None:
    amounts = normal_amounts() + [50_000_000.0]

    assert detect(amounts, rules=rules_with(False)) == []
    assert len(detect(amounts, rules=rules_with(True))) == 1


def test_output_is_deterministic() -> None:
    amounts = normal_amounts() + [50_000_000.0, 60_000_000.0]

    assert detect(amounts) == detect(amounts)


def test_rule_module_does_not_touch_ground_truth() -> None:
    source = Path(vendor_outliers.__file__).read_text(encoding="utf-8").lower()
    source = source.replace("never contains ground\ntruth", "")

    for forbidden in ("ground_truth", "src.evaluation", "src.generate", "injected"):
        assert forbidden not in source, forbidden


def test_findings_use_neutral_wording() -> None:
    (finding,) = detect(normal_amounts() + [50_000_000.0])

    assert "fraud" not in finding.description.lower()
    assert "should be checked" in finding.description
