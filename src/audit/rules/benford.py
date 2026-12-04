"""Benford's Law screening of first significant digits, per vendor.

Benford's Law describes the leading digits of many naturally occurring amounts that
span several orders of magnitude (about 30.1% start with 1, 4.6% with 9). A deviation
is a **screening indicator** that a group of amounts deserves a closer look - for
example because amounts were typed in rather than arising from real transactions. It
is not proof of fraud, and many legitimate populations do not follow the law.

Comparison groups
-----------------
Each vendor's payments are one group (data dictionary Q14). Only strictly positive
amounts are eligible; zero and negative values are excluded.

Suitability - groups that fail any check are never flagged
-----------------------------------------------------------
1. At least 300 eligible payments, so every digit has an expected count of at least 13.
2. The amounts span at least one order of magnitude between their 5th and 95th
   percentiles. Narrow ranges (for example a fixed fee band) cannot follow the law.
3. No single amount makes up more than 10% of the group, which would indicate recurring
   fixed charges rather than naturally varying amounts.

Deviation statistic and threshold
---------------------------------
A group is flagged only when **both** hold:

* first-digit MAD (mean absolute deviation between observed and expected digit
  proportions) > 0.015 - Nigrini's "nonconformity" band, i.e. the deviation is large;
* a chi-square goodness-of-fit test against Benford gives p < 0.001 - the deviation is
  unlikely to be sampling noise.

MAD alone is not enough: Nigrini's bands assume large samples, and for groups of a few
hundred amounts conforming data regularly exceeds 0.015 by chance. Chi-square alone is
not enough either: on very large groups it flags deviations too small to matter.

Scoring reflects a screening signal and never exceeds medium: MAD > 0.03 -> medium,
risk 0.5; otherwise low, risk 0.35.

Digit extraction and group statistics run in DuckDB SQL; only the nine-digit test runs
in Python. The rule reads only the analytical database, which never contains ground
truth.
"""

import math
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from scipy.stats import chisquare

from src.audit.dataset import current_dataset_id
from src.audit.models import (
    EntityReference,
    EntityType,
    Evidence,
    FieldValue,
    Finding,
    Metric,
    Severity,
    SourceTable,
    make_evidence_id,
    make_finding_id,
)
from src.config import RulesConfig
from src.storage.analytical_db import AnalyticalDatabase

RULE_ID = "benford"
DIGITS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9)
EXPECTED_PROPORTIONS: tuple[float, ...] = tuple(math.log10(1 + 1 / d) for d in DIGITS)

MIN_GROUP_SIZE = 300
MIN_ORDERS_OF_MAGNITUDE = 1.0
MAX_SINGLE_AMOUNT_SHARE = 0.10
MAD_THRESHOLD = 0.015
P_VALUE_THRESHOLD = 0.001
MEDIUM_MAD = 0.03
MEDIUM_RISK = (Severity.MEDIUM, 0.5)
LOW_RISK = (Severity.LOW, 0.35)
VENDOR_FIELDS: tuple[str, ...] = ("name",)

# First significant digit: the first non-zero character of the decimal text, which
# avoids floating-point log10 errors at exact powers of ten.
FIRST_DIGIT_SQL = "CAST(regexp_extract(CAST(amount AS VARCHAR), '[1-9]') AS INTEGER)"

GROUP_STATISTICS_SQL = f"""
WITH eligible AS (
    SELECT vendor_id, amount, {FIRST_DIGIT_SQL} AS first_digit
    FROM payments
    WHERE amount > 0
),
repeated AS (
    SELECT vendor_id, max(amount_count) AS most_common_amount_count
    FROM (SELECT vendor_id, amount, count(*) AS amount_count FROM eligible
          GROUP BY vendor_id, amount)
    GROUP BY vendor_id
)
SELECT
    e.vendor_id,
    v.name,
    count(*) AS group_size,
    quantile_cont(e.amount, 0.05) AS p05_amount,
    quantile_cont(e.amount, 0.95) AS p95_amount,
    any_value(r.most_common_amount_count) AS most_common_amount_count,
    {", ".join(f"count(*) FILTER (WHERE e.first_digit = {d}) AS digit_{d}" for d in DIGITS)}
FROM eligible AS e
JOIN repeated AS r USING (vendor_id)
JOIN vendors AS v USING (vendor_id)
GROUP BY e.vendor_id, v.name
ORDER BY e.vendor_id
"""


@dataclass(frozen=True)
class BenfordAssessment:
    """Suitability and, where suitable, the deviation of one vendor's payments."""

    vendor_id: str
    vendor_name: str
    group_size: int
    digit_counts: tuple[int, ...]
    orders_of_magnitude: float
    most_common_amount_share: float
    unsuitable_reason: str | None
    mad: float | None = None
    chi_square: float | None = None
    p_value: float | None = None

    @property
    def suitable(self) -> bool:
        return self.unsuitable_reason is None

    @property
    def observed_proportions(self) -> tuple[float, ...]:
        return tuple(count / self.group_size for count in self.digit_counts)

    @property
    def deviates(self) -> bool:
        return (
            self.suitable
            and self.mad is not None
            and self.p_value is not None
            and self.mad > MAD_THRESHOLD
            and self.p_value < P_VALUE_THRESHOLD
        )


def _unsuitable_reason(size: int, orders: float, repeated_share: float) -> str | None:
    if size < MIN_GROUP_SIZE:
        return f"only {size} eligible payments; at least {MIN_GROUP_SIZE} are needed"
    if orders < MIN_ORDERS_OF_MAGNITUDE:
        return (
            f"amounts span {orders:.2f} orders of magnitude between the 5th and 95th "
            f"percentiles; at least {MIN_ORDERS_OF_MAGNITUDE} is needed"
        )
    if repeated_share > MAX_SINGLE_AMOUNT_SHARE:
        return (
            f"one amount makes up {repeated_share:.1%} of payments; at most "
            f"{MAX_SINGLE_AMOUNT_SHARE:.0%} is allowed"
        )
    return None


def _assess(row: dict[str, Any]) -> BenfordAssessment:
    size = int(row["group_size"])
    counts = tuple(int(row[f"digit_{d}"]) for d in DIGITS)
    orders = math.log10(float(row["p95_amount"]) / float(row["p05_amount"]))
    repeated_share = int(row["most_common_amount_count"]) / size
    reason = _unsuitable_reason(size, orders, repeated_share)
    assessment = BenfordAssessment(
        vendor_id=row["vendor_id"],
        vendor_name=row["name"],
        group_size=size,
        digit_counts=counts,
        orders_of_magnitude=orders,
        most_common_amount_share=repeated_share,
        unsuitable_reason=reason,
    )
    if reason is not None:
        return assessment
    observed = assessment.observed_proportions
    mad = sum(abs(o - e) for o, e in zip(observed, EXPECTED_PROPORTIONS, strict=True)) / 9
    test = chisquare(counts, [p * size for p in EXPECTED_PROPORTIONS])
    return BenfordAssessment(
        **{
            **assessment.__dict__,
            "mad": mad,
            "chi_square": float(test.statistic),
            "p_value": float(test.pvalue),
        }
    )


def assess_benford_groups(database: AnalyticalDatabase) -> list[BenfordAssessment]:
    """Suitability and deviation for every vendor with eligible payments."""
    return [_assess(row) for row in database.fetch_records(GROUP_STATISTICS_SQL)]


def _finding(dataset_id: str, assessment: BenfordAssessment) -> Finding:
    if not assessment.deviates or assessment.mad is None or assessment.p_value is None:
        raise ValueError(f"vendor {assessment.vendor_id} was not assessed as deviating")
    severity, risk_score = MEDIUM_RISK if assessment.mad > MEDIUM_MAD else LOW_RISK
    vendor = EntityReference(entity_type=EntityType.VENDOR, entity_id=assessment.vendor_id)
    observed = assessment.observed_proportions
    distribution = ", ".join(
        f"{d}: {o:.1%} (expected {e:.1%})"
        for d, o, e in zip(DIGITS, observed, EXPECTED_PROPORTIONS, strict=True)
    )
    return Finding(
        finding_id=make_finding_id(RULE_ID, dataset_id, [vendor]),
        rule_id=RULE_ID,
        dataset_id=dataset_id,
        severity=severity,
        risk_score=risk_score,
        title=f"First digits of payments to {assessment.vendor_id} deviate from Benford's Law",
        description=(
            f"The {assessment.group_size} payments to vendor {assessment.vendor_id} have a "
            f"first-digit distribution that deviates from Benford's Law (MAD "
            f"{assessment.mad:.4f} > {MAD_THRESHOLD}; chi-square p = {assessment.p_value:.2e} "
            f"< {P_VALUE_THRESHOLD}). This is a screening indicator only: it is not proof of "
            "fraud, and some legitimate amounts do not follow Benford's Law. A sample of "
            "these payments should be reviewed to understand how the amounts arise."
        ),
        entities=(vendor,),
        evidence=(
            Evidence(
                evidence_id=make_evidence_id(
                    SourceTable.VENDORS, assessment.vendor_id, VENDOR_FIELDS
                ),
                source_table=SourceTable.VENDORS,
                source_record_id=assessment.vendor_id,
                fields=(FieldValue(field="name", value=assessment.vendor_name),),
                explanation=(
                    f"The tested population is all {assessment.group_size} positive payments "
                    f"to this vendor. Observed vs expected first digits: {distribution}."
                ),
            ),
        ),
        metrics=(
            Metric(name="population_size", value=assessment.group_size),
            Metric(name="mad", value=round(assessment.mad, 6)),
            Metric(name="mad_threshold", value=MAD_THRESHOLD),
            Metric(name="chi_square", value=round(assessment.chi_square or 0.0, 4)),
            Metric(name="p_value", value=assessment.p_value),
            Metric(name="p_value_threshold", value=P_VALUE_THRESHOLD),
            Metric(name="orders_of_magnitude", value=round(assessment.orders_of_magnitude, 4)),
            *(
                Metric(name=f"observed_digit_{d}", value=Decimal(f"{o:.4f}"))
                for d, o in zip(DIGITS, observed, strict=True)
            ),
            *(
                Metric(name=f"expected_digit_{d}", value=Decimal(f"{e:.4f}"))
                for d, e in zip(DIGITS, EXPECTED_PROPORTIONS, strict=True)
            ),
        ),
    )


def detect_benford_deviations(database: AnalyticalDatabase, rules: RulesConfig) -> list[Finding]:
    """Return one screening finding per suitable vendor group that deviates.

    Returns an empty list when the rule is disabled. Unsuitable groups are never
    flagged; ``assess_benford_groups`` reports why each was skipped.
    """
    if not rules.rules.benford.enabled:
        return []
    dataset_id = current_dataset_id(database)
    return [
        _finding(dataset_id, assessment)
        for assessment in assess_benford_groups(database)
        if assessment.deviates
    ]
