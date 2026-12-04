"""Vendor outlier rule: payments far above the organisation's normal payment amounts.

Method
------
Modified (robust) z-score on the natural log of payment amounts (Iglewicz & Hoaglin):

    z = (ln(amount) - median) / robust_sigma,   robust_sigma = MAD / 0.6745

where ``median`` and ``MAD`` (median absolute deviation) are taken over the comparison
population. A payment is an outlier when ``z > 3.5``, the method's conventional
cut-off. The threshold is expressed back in rupees as
``exp(median + 3.5 * robust_sigma)`` so reviewers can see the line that was crossed.

Assumptions
-----------
1. Comparison population: every payment in the dataset. Per-vendor populations are too
   small for stable statistics (most vendors have only a handful of payments), so each
   payment is compared with the organisation as a whole and outliers are then grouped
   by vendor - one finding per vendor.
2. Logs: transaction amounts are roughly log-normal and span orders of magnitude; on a
   raw scale every large-but-ordinary payment would look extreme.
3. Median and MAD rather than mean and standard deviation, so the outliers themselves
   do not inflate the baseline.
4. One-sided: only unusually *large* payments are flagged.
5. Small samples: with fewer than 30 payments the population is too small to describe,
   so the rule logs a warning and returns no findings.
6. Zero spread: if MAD is 0 (half or more of the amounts identical), robust_sigma falls
   back to 1.253314 x the mean absolute deviation. If that is also 0, every amount is
   identical, nothing can stand out, and the rule logs and returns no findings. No
   division by zero is possible.

Scoring is fixed: a vendor whose largest z is at least 5 -> high severity, risk 0.8;
otherwise medium, risk 0.6. Statistics and outlier selection run in DuckDB SQL.
Findings are concerns for review, not conclusions. The rule reads only the analytical
database, which never contains ground truth.
"""

import logging
import math
from dataclasses import dataclass
from decimal import Decimal
from itertools import groupby
from typing import Any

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

logger = logging.getLogger(__name__)

RULE_ID = "vendor_outliers"
Z_THRESHOLD = 3.5
MAD_TO_SIGMA = 0.6745
MEAN_AD_TO_SIGMA = 1.253314
MIN_POPULATION = 30
HIGH_Z = 5.0
HIGH_RISK = (Severity.HIGH, 0.8)
MEDIUM_RISK = (Severity.MEDIUM, 0.6)
EVIDENCE_FIELDS: tuple[str, ...] = ("vendor_id", "invoice_id", "amount", "paid_at")

POPULATION_SQL = """
WITH logged AS (
    SELECT ln(amount) AS log_amount FROM payments
),
centre AS (
    SELECT count(*) AS population_size, median(log_amount) AS median_log FROM logged
)
SELECT
    c.population_size,
    c.median_log,
    median(abs(l.log_amount - c.median_log)) AS mad_log,
    avg(abs(l.log_amount - c.median_log)) AS mean_abs_dev_log
FROM centre AS c
LEFT JOIN logged AS l ON true
GROUP BY c.population_size, c.median_log
"""

OUTLIERS_SQL = """
WITH scored AS (
    SELECT
        payment_id,
        vendor_id,
        invoice_id,
        amount,
        paid_at,
        (ln(amount) - $median_log) / $robust_sigma AS robust_z
    FROM payments
),
vendor_totals AS (
    SELECT vendor_id, count(*) AS vendor_payment_count FROM payments GROUP BY vendor_id
)
SELECT s.*, v.vendor_payment_count
FROM scored AS s
JOIN vendor_totals AS v USING (vendor_id)
WHERE s.robust_z > $z_threshold
ORDER BY s.vendor_id, s.robust_z DESC, s.payment_id
"""


@dataclass(frozen=True)
class PaymentPopulation:
    """Robust description of log payment amounts across the dataset."""

    size: int
    median_log: float
    robust_sigma: float
    scale_method: str

    @property
    def median_amount(self) -> Decimal:
        return _money(math.exp(self.median_log))

    def threshold_amount(self, z_threshold: float = Z_THRESHOLD) -> Decimal:
        return _money(math.exp(self.median_log + z_threshold * self.robust_sigma))


def _money(value: float) -> Decimal:
    return Decimal(str(round(value, 2)))


def describe_population(database: AnalyticalDatabase) -> PaymentPopulation | None:
    """Robust statistics of log payment amounts, or None if they cannot be used.

    Returns None (and logs why) when there are fewer than 30 payments or every amount
    is identical.
    """
    (row,) = database.fetch_records(POPULATION_SQL)
    size = int(row["population_size"])
    if size < MIN_POPULATION:
        logger.warning(
            "vendor_outliers: %d payments is below the minimum population of %d; "
            "no outlier findings produced",
            size,
            MIN_POPULATION,
        )
        return None
    if row["mad_log"] > 0:
        return PaymentPopulation(size, row["median_log"], row["mad_log"] / MAD_TO_SIGMA, "mad")
    if row["mean_abs_dev_log"] > 0:
        return PaymentPopulation(
            size,
            row["median_log"],
            row["mean_abs_dev_log"] * MEAN_AD_TO_SIGMA,
            "mean_absolute_deviation",
        )
    logger.warning(
        "vendor_outliers: all %d payment amounts are identical; no outlier findings produced",
        size,
    )
    return None


def _evidence(row: dict[str, Any], population: PaymentPopulation) -> Evidence:
    return Evidence(
        evidence_id=make_evidence_id(SourceTable.PAYMENTS, row["payment_id"], EVIDENCE_FIELDS),
        source_table=SourceTable.PAYMENTS,
        source_record_id=row["payment_id"],
        fields=tuple(FieldValue(field=name, value=row[name]) for name in EVIDENCE_FIELDS),
        explanation=(
            f"Payment {row['payment_id']} of {row['amount']} has a robust z-score of "
            f"{row['robust_z']:.2f} against {population.size} payments (median "
            f"{population.median_amount}); the outlier threshold is z > {Z_THRESHOLD}, "
            f"i.e. amounts above {population.threshold_amount()}."
        ),
    )


def _finding(dataset_id: str, rows: list[dict[str, Any]], population: PaymentPopulation) -> Finding:
    first = rows[0]
    vendor_id = first["vendor_id"]
    max_z = max(row["robust_z"] for row in rows)
    severity, risk_score = HIGH_RISK if max_z >= HIGH_Z else MEDIUM_RISK
    payment_ids = [row["payment_id"] for row in rows]
    entities = (
        EntityReference(entity_type=EntityType.VENDOR, entity_id=vendor_id),
        *(EntityReference(entity_type=EntityType.PAYMENT, entity_id=p) for p in payment_ids),
    )
    threshold = population.threshold_amount()
    largest = max(row["amount"] for row in rows)
    return Finding(
        finding_id=make_finding_id(RULE_ID, dataset_id, entities),
        rule_id=RULE_ID,
        dataset_id=dataset_id,
        severity=severity,
        risk_score=risk_score,
        title=f"{len(rows)} unusually large payment(s) to {vendor_id}",
        description=(
            f"{len(rows)} of {first['vendor_payment_count']} payments to vendor {vendor_id} "
            f"exceed the outlier threshold of {threshold} (robust z > {Z_THRESHOLD} on log "
            f"amounts across {population.size} payments, median {population.median_amount}). "
            f"The largest is {largest} (z = {max_z:.2f}). Unusually large payments should be "
            "checked against contracts and deliveries."
        ),
        entities=entities,
        evidence=tuple(_evidence(row, population) for row in rows),
        metrics=(
            Metric(name="outlier_payment_count", value=len(rows)),
            Metric(name="vendor_payment_count", value=int(first["vendor_payment_count"])),
            Metric(name="max_robust_z", value=round(max_z, 4)),
            Metric(name="z_threshold", value=Z_THRESHOLD),
            Metric(name="threshold_amount", value=threshold),
            Metric(name="population_size", value=population.size),
            Metric(name="population_median_amount", value=population.median_amount),
            Metric(name="robust_sigma_log", value=round(population.robust_sigma, 6)),
            Metric(name="scale_method", value=population.scale_method),
            *(
                Metric(
                    name=f"robust_z_{row['payment_id'].lower()}", value=round(row["robust_z"], 4)
                )
                for row in rows
            ),
        ),
    )


def detect_vendor_outliers(database: AnalyticalDatabase, rules: RulesConfig) -> list[Finding]:
    """Return one finding per vendor that received outlier payments.

    See the module docstring for the method and assumptions. Returns an empty list when
    the rule is disabled or the payment population cannot be described.
    """
    if not rules.rules.vendor_outliers.enabled:
        return []
    dataset_id = current_dataset_id(database)
    population = describe_population(database)
    if population is None:
        return []
    rows = database.fetch_records(
        OUTLIERS_SQL,
        {
            "median_log": population.median_log,
            "robust_sigma": population.robust_sigma,
            "z_threshold": Z_THRESHOLD,
        },
    )
    return [
        _finding(dataset_id, list(group), population)
        for _, group in groupby(rows, key=lambda row: row["vendor_id"])
    ]
