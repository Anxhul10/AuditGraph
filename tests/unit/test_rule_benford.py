import math
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pytest

from src.audit.models import EntityType, Finding, Severity, SourceTable
from src.audit.rules import benford
from src.audit.rules.benford import (
    EXPECTED_PROPORTIONS,
    FIRST_DIGIT_SQL,
    GROUP_STATISTICS_SQL,
    MAD_THRESHOLD,
    MIN_GROUP_SIZE,
    P_VALUE_THRESHOLD,
    RULE_ID,
    BenfordAssessment,
    _finding,
    assess_benford_groups,
    detect_benford_deviations,
)
from src.config import RulesConfig, load_rules
from tests.unit.rule_fixtures import invoice, load_database, payment

START = datetime(2025, 4, 2, 10, 0)
UNIFORM = tuple([1 / 9] * 9)


def rules_with(enabled: bool) -> RulesConfig:
    settings = load_rules().model_dump()
    settings["rules"]["benford"]["enabled"] = enabled
    return RulesConfig.model_validate(settings)


def benford_amounts(rng: np.random.Generator, size: int, sigma: float = 1.5) -> list[float]:
    """Log-normal amounts over several orders of magnitude (close to Benford)."""
    return [max(0.01, round(float(a), 2)) for a in rng.lognormal(10.5, sigma, size=size)]


def amounts_with_digits(
    rng: np.random.Generator, size: int, digit_probabilities: tuple[float, ...]
) -> list[float]:
    """Amounts whose first digits follow ``digit_probabilities``, over 10^2 to 10^6."""
    digits = rng.choice(np.arange(1, 10), size=size, p=np.array(digit_probabilities))
    fractions = rng.uniform(0, 0.99, size=size)
    exponents = rng.integers(2, 6, size=size)
    return [
        round(float((d + f) * 10.0**e), 2)
        for d, f, e in zip(digits, fractions, exponents, strict=True)
    ]


def database_for(groups: dict[str, list[float]]):  # noqa: ANN201 - returns a context manager
    invoices: list[dict[str, Any]] = []
    payments: list[dict[str, Any]] = []
    number = 0
    for vendor_id, amounts in groups.items():
        for amount in amounts:
            number += 1
            invoices.append(
                invoice(f"INV{number:05d}", f"N-{number}", vendor_id=vendor_id, amount=amount)
            )
            payments.append(
                payment(
                    f"PAY{number:05d}",
                    f"INV{number:05d}",
                    vendor_id=vendor_id,
                    amount=amount,
                    paid_at=START + timedelta(hours=number),
                )
            )
    return load_database(invoices, payments)


def detect(groups: dict[str, list[float]], rules: RulesConfig | None = None) -> list[Finding]:
    with database_for(groups) as database:
        return detect_benford_deviations(database, rules or load_rules())


def assessments(groups: dict[str, list[float]]) -> dict[str, BenfordAssessment]:
    with database_for(groups) as database:
        return {a.vendor_id: a for a in assess_benford_groups(database)}


# --- Digit extraction and eligibility -------------------------------------------------


def test_first_significant_digit_is_extracted_exactly() -> None:
    connection = duckdb.connect()
    connection.execute("CREATE TABLE amounts (amount DECIMAL(18, 2))")
    values = ["1000.00", "9.99", "0.05", "10.00", "999999.99", "0.10", "100000.00", "47.30"]
    connection.executemany("INSERT INTO amounts VALUES (?)", [[Decimal(v)] for v in values])

    rows = connection.execute(f"SELECT {FIRST_DIGIT_SQL} FROM amounts").fetchall()

    assert [row[0] for row in rows] == [1, 9, 5, 1, 9, 1, 1, 4]


def test_zero_and_negative_amounts_are_excluded() -> None:
    connection = duckdb.connect()
    connection.execute("CREATE TABLE vendors (vendor_id VARCHAR, name VARCHAR)")
    connection.execute("CREATE TABLE payments (vendor_id VARCHAR, amount DECIMAL(18, 2))")
    connection.execute("INSERT INTO vendors VALUES ('V1', 'Vendor One')")
    connection.executemany(
        "INSERT INTO payments VALUES ('V1', ?)",
        [[Decimal(v)] for v in ("150.00", "2500.00", "0.00", "-300.00", "-0.01")],
    )

    (row,) = connection.execute(GROUP_STATISTICS_SQL).fetchall()
    columns = [d[0] for d in connection.description]
    stats = dict(zip(columns, row, strict=True))

    assert stats["group_size"] == 2
    assert stats["digit_1"] == 1 and stats["digit_2"] == 1
    assert sum(stats[f"digit_{d}"] for d in range(1, 10)) == 2


def test_expected_benford_proportions() -> None:
    assert sum(EXPECTED_PROPORTIONS) == pytest.approx(1.0)
    assert EXPECTED_PROPORTIONS[0] == pytest.approx(0.30103, abs=1e-5)
    assert EXPECTED_PROPORTIONS[8] == pytest.approx(0.04576, abs=1e-5)


# --- Suitable populations that conform ------------------------------------------------


def test_large_conforming_population_is_not_flagged() -> None:
    groups = {"V000001": benford_amounts(np.random.default_rng(1), 1_500)}

    assessment = assessments(groups)["V000001"]

    assert assessment.suitable
    assert assessment.mad is not None and assessment.mad < MAD_THRESHOLD
    assert not assessment.deviates
    assert detect(groups) == []


@pytest.mark.parametrize("seed", range(5))
def test_conforming_groups_at_the_minimum_size_are_not_flagged(seed: int) -> None:
    """Small conforming samples often exceed the MAD band by chance; the p-value guards."""
    digits_from_benford = amounts_with_digits(
        np.random.default_rng(seed), MIN_GROUP_SIZE, EXPECTED_PROPORTIONS
    )

    assert detect({"V000001": digits_from_benford}) == []


# --- Deliberately distorted populations -----------------------------------------------


def test_uniform_first_digits_are_flagged_with_full_evidence() -> None:
    distorted = amounts_with_digits(np.random.default_rng(2), 400, UNIFORM)
    conforming = benford_amounts(np.random.default_rng(3), 400)

    (finding,) = detect({"V000001": conforming, "V000002": distorted})

    assert finding.rule_id == RULE_ID
    assert [e.entity_id for e in finding.entities] == ["V000002"]
    assert finding.entities[0].entity_type is EntityType.VENDOR
    assert finding.metric("population_size") == 400
    assert finding.metric("mad") > MAD_THRESHOLD
    assert finding.metric("p_value") < P_VALUE_THRESHOLD
    assert finding.metric("mad_threshold") == MAD_THRESHOLD
    assert finding.metric("p_value_threshold") == P_VALUE_THRESHOLD
    observed = [finding.metric(f"observed_digit_{d}") for d in range(1, 10)]
    expected = [finding.metric(f"expected_digit_{d}") for d in range(1, 10)]
    assert sum(observed) == pytest.approx(Decimal("1"), abs=Decimal("0.001"))
    assert expected[0] == Decimal("0.3010")
    assert observed[0] < Decimal("0.2")
    (evidence,) = finding.evidence
    assert evidence.source_table is SourceTable.VENDORS
    assert evidence.source_record_id == "V000002"
    assert "400 positive payments" in evidence.explanation
    assert "expected 30.1%" in evidence.explanation


def test_reported_statistics_match_an_independent_calculation() -> None:
    amounts = amounts_with_digits(np.random.default_rng(4), 500, UNIFORM)
    digits = [int(str(f"{a:.2f}").lstrip("0.")[0]) for a in amounts]
    counts = np.bincount(digits, minlength=10)[1:]
    observed = counts / counts.sum()
    expected_mad = float(np.abs(observed - np.array(EXPECTED_PROPORTIONS)).mean())

    (finding,) = detect({"V000001": amounts})

    assert finding.metric("mad") == pytest.approx(expected_mad, abs=1e-6)
    for d in range(1, 10):
        assert finding.metric(f"observed_digit_{d}") == Decimal(f"{observed[d - 1]:.4f}")


def test_strong_distortion_is_medium_and_milder_distortion_is_low() -> None:
    mild_mix = tuple(0.6 * b + 0.4 / 9 for b in EXPECTED_PROPORTIONS)
    strong = amounts_with_digits(np.random.default_rng(5), 600, UNIFORM)
    mild = amounts_with_digits(np.random.default_rng(6), 3_000, mild_mix)

    findings = {f.entities[0].entity_id: f for f in detect({"V000001": strong, "V000002": mild})}

    assert findings["V000001"].metric("mad") > 0.03
    assert (findings["V000001"].severity, findings["V000001"].risk_score) == (Severity.MEDIUM, 0.5)
    assert MAD_THRESHOLD < findings["V000002"].metric("mad") <= 0.03
    assert (findings["V000002"].severity, findings["V000002"].risk_score) == (Severity.LOW, 0.35)


def test_screening_language_is_explicit_and_never_claims_fraud() -> None:
    (finding,) = detect({"V000001": amounts_with_digits(np.random.default_rng(7), 400, UNIFORM)})

    assert "screening indicator" in finding.description
    assert "not proof of fraud" in finding.description
    assert finding.severity in {Severity.LOW, Severity.MEDIUM}


# --- Unsuitable populations are never flagged -----------------------------------------


def test_small_group_is_unsuitable_even_when_distorted() -> None:
    distorted = amounts_with_digits(np.random.default_rng(8), MIN_GROUP_SIZE - 1, UNIFORM)
    groups = {"V000001": distorted}

    assessment = assessments(groups)["V000001"]

    assert not assessment.suitable
    assert f"at least {MIN_GROUP_SIZE}" in (assessment.unsuitable_reason or "")
    assert assessment.mad is None
    assert detect(groups) == []


def test_narrow_amount_range_is_unsuitable() -> None:
    rng = np.random.default_rng(9)
    narrow = [round(float(a), 2) for a in rng.uniform(5_000, 9_000, size=500)]
    groups = {"V000001": narrow}

    assessment = assessments(groups)["V000001"]

    assert "orders of magnitude" in (assessment.unsuitable_reason or "")
    assert assessment.orders_of_magnitude < 1
    assert detect(groups) == []


def test_population_dominated_by_one_amount_is_unsuitable() -> None:
    rng = np.random.default_rng(10)
    recurring = [1_234.00] * 200 + benford_amounts(rng, 300)
    groups = {"V000001": recurring}

    assessment = assessments(groups)["V000001"]

    assert "one amount makes up" in (assessment.unsuitable_reason or "")
    assert assessment.most_common_amount_share == pytest.approx(0.4)
    assert detect(groups) == []


def test_dataset_without_payments_has_no_findings() -> None:
    assert detect({}) == []


# --- Configuration and safety ---------------------------------------------------------


def test_disabled_rule_returns_no_findings() -> None:
    groups = {"V000001": amounts_with_digits(np.random.default_rng(11), 400, UNIFORM)}

    assert detect(groups, rules_with(False)) == []
    assert len(detect(groups, rules_with(True))) == 1


def test_finding_cannot_be_built_for_a_conforming_group() -> None:
    assessment = BenfordAssessment(
        vendor_id="V000001",
        vendor_name="Vendor",
        group_size=400,
        digit_counts=(120, 70, 50, 39, 32, 27, 23, 21, 18),
        orders_of_magnitude=3.0,
        most_common_amount_share=0.01,
        unsuitable_reason=None,
        mad=0.002,
        chi_square=1.0,
        p_value=0.9,
    )

    with pytest.raises(ValueError, match="not assessed as deviating"):
        _finding("ds", assessment)


def test_output_is_deterministic() -> None:
    groups = {"V000001": amounts_with_digits(np.random.default_rng(12), 400, UNIFORM)}

    assert detect(groups) == detect(groups)


def test_rule_module_does_not_touch_ground_truth() -> None:
    source = Path(benford.__file__).read_text(encoding="utf-8").lower()
    source = source.replace("never contains ground\ntruth", "")

    for forbidden in ("ground_truth", "src.evaluation", "src.generate", "injected"):
        assert forbidden not in source, forbidden


def test_minimum_size_gives_every_digit_an_expected_count_of_at_least_ten() -> None:
    assert math.floor(MIN_GROUP_SIZE * EXPECTED_PROPORTIONS[8]) >= 10
