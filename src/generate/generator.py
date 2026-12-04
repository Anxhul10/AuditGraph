"""Orchestrates normal data generation and all anomaly injections into one dataset.

This module only sequences calls; every record is built by the entity, transaction,
scenario and relationship modules.

Seeding: one seed feeds a ``numpy.random.SeedSequence`` that is split into one
independent stream per step. The same seed and configuration always give the same
dataset, and changing one scenario's count does not change the normal data or the
other scenarios.

Injection order matters because some injectors resample or summarise existing records:

1. Similar vendor names - mirrors *normal* payments.
2. Duplicate invoices - duplicates existing invoices.
3. Benford deviation - places amounts within the existing payment range.
4. Split payments, three-way mismatches, segregation of duties, shared bank accounts -
   new chains with ordinary amounts.
5. Vendor outliers last - so no later step resamples their extreme amounts into
   unlabelled records.

Output keeps detector input and evaluation data in separate objects. Only
``EvaluationData`` holds the ground truth, scenario metadata and the seed (data
dictionary Q11). Nothing is written to disk.
"""

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from datetime import date, datetime, time, timedelta
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import DEFAULT_RULES_PATH, load_rules
from src.generate.distributions import LogNormalAmountDistribution
from src.generate.entities import (
    generate_employees,
    generate_purchase_orders,
    generate_vendors,
)
from src.generate.relationships import (
    inject_shared_bank_account_groups,
    inject_similar_vendor_names,
)
from src.generate.scenarios import (
    DEFAULT_BENFORD_TRANSACTIONS_PER_VENDOR,
    GROUND_TRUTH_DTYPES,
    ScenarioMetadata,
    inject_benford_deviation,
    inject_duplicate_invoices,
    inject_segregation_of_duties_violations,
    inject_split_payments,
    inject_three_way_mismatches,
    inject_vendor_outliers,
)
from src.generate.transactions import generate_invoices, generate_payments
from src.generate.validation import require_count

SCHEMA_VERSION = "1"
DATASET_SOURCE = "synthetic"
DATASET_METADATA_DTYPES: dict[str, str] = {
    "dataset_id": "str",
    "source": "str",
    "created_at": "datetime64[us]",
    "period_start": "datetime64[us]",
    "period_end": "datetime64[us]",
    "schema_version": "str",
}

# Independent random streams, one per step. Append new steps at the end so existing
# streams keep their seeds.
RANDOM_STREAMS: tuple[str, ...] = (
    "vendors",
    "employees",
    "purchase_orders",
    "invoices",
    "payments",
    "similar_vendor_names",
    "duplicate_invoices",
    "benford_deviation",
    "split_payments",
    "three_way_mismatch",
    "segregation_of_duties",
    "shared_bank_accounts",
    "vendor_outliers",
)

DEFAULT_PO_AMOUNTS = LogNormalAmountDistribution(
    median=50_000, sigma=1.2, minimum=500, maximum=20_000_000
)


@dataclass(frozen=True)
class GeneratorConfig:
    """Everything that determines a generated dataset, apart from the rules file."""

    seed: int
    vendor_count: int = 200
    employee_count: int = 40
    purchase_order_count: int = 3_000
    period_start: date = date(2025, 4, 1)
    period_end: date = date(2026, 3, 31)
    po_amounts: LogNormalAmountDistribution = DEFAULT_PO_AMOUNTS
    similar_name_related_count: int = 6
    similar_name_decoy_count: int = 6
    duplicate_invoice_count: int = 25
    benford_vendor_count: int = 2
    benford_transactions_per_vendor: int = DEFAULT_BENFORD_TRANSACTIONS_PER_VENDOR
    split_payment_count: int = 20
    invoice_exceeds_po_count: int = 15
    payment_differs_count: int = 15
    segregation_of_duties_count: int = 20
    shared_bank_account_group_count: int = 5
    vendor_outlier_count: int = 5
    rules_path: Path = field(default=DEFAULT_RULES_PATH)

    def __post_init__(self) -> None:
        for config_field in fields(self):
            value = getattr(self, config_field.name)
            if config_field.name == "seed" or config_field.name.endswith("_count"):
                require_count(config_field.name, value)
        require_count("benford_transactions_per_vendor", self.benford_transactions_per_vendor)
        for name in ("period_start", "period_end"):
            value = getattr(self, name)
            if not isinstance(value, date) or isinstance(value, datetime):
                raise TypeError(f"{name} must be a datetime.date, got {type(value).__name__}")
        if self.period_start > self.period_end:
            raise ValueError(
                f"period_start {self.period_start} is after period_end {self.period_end}"
            )
        if not isinstance(self.po_amounts, LogNormalAmountDistribution):
            raise TypeError("po_amounts must be a LogNormalAmountDistribution")
        if not isinstance(self.rules_path, Path):
            raise TypeError(
                f"rules_path must be a pathlib.Path, got {type(self.rules_path).__name__}"
            )

    def fingerprint(self) -> str:
        """Stable hash of every setting except the rules file location."""
        settings = asdict(self)
        settings.pop("rules_path")
        encoded = json.dumps(settings, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class FinancialTables:
    """Detector input: financial records plus the detector-safe dataset metadata."""

    vendors: pd.DataFrame
    employees: pd.DataFrame
    purchase_orders: pd.DataFrame
    invoices: pd.DataFrame
    payments: pd.DataFrame
    dataset_metadata: pd.DataFrame


@dataclass(frozen=True)
class GenerationMetadata:
    """Evaluation-only description of how a dataset was generated."""

    dataset_id: str
    seed: int
    generator_version: str
    config_sha256: str
    rules_config_sha256: str
    approval_limit: str
    row_counts: dict[str, int]
    scenario_counts: dict[str, int]


@dataclass(frozen=True)
class EvaluationData:
    """Ground truth and generation details. Never passed to detectors."""

    ground_truth: pd.DataFrame
    generation_metadata: GenerationMetadata
    scenario_metadata: tuple[ScenarioMetadata, ...]


@dataclass(frozen=True)
class GeneratedDataset:
    financial: FinancialTables
    evaluation: EvaluationData


def make_dataset_id(config: GeneratorConfig, rules_sha256: str) -> str:
    """Deterministic ID: the same seed, settings and rules file give the same ID."""
    digest = hashlib.sha256(f"{config.fingerprint()}:{rules_sha256}".encode()).hexdigest()
    return f"{DATASET_SOURCE}-{config.seed}-{digest[:12]}"


def _random_streams(seed: int) -> dict[str, np.random.Generator]:
    children = np.random.SeedSequence(seed).spawn(len(RANDOM_STREAMS))
    return {
        name: np.random.default_rng(child)
        for name, child in zip(RANDOM_STREAMS, children, strict=True)
    }


def _dataset_metadata(config: GeneratorConfig, dataset_id: str) -> pd.DataFrame:
    # created_at is derived from the configuration, not the wall clock, so the same
    # configuration reproduces the same record.
    created_at = datetime.combine(config.period_end + timedelta(days=1), time.min)
    record = {
        "dataset_id": dataset_id,
        "source": DATASET_SOURCE,
        "created_at": created_at,
        "period_start": datetime.combine(config.period_start, time.min),
        "period_end": datetime.combine(config.period_end, time.min),
        "schema_version": SCHEMA_VERSION,
    }
    return pd.DataFrame([record], columns=list(DATASET_METADATA_DTYPES)).astype(
        DATASET_METADATA_DTYPES
    )


def generate_dataset(config: GeneratorConfig) -> GeneratedDataset:
    """Generate normal data, inject every scenario and pattern, and package the result.

    Raises:
        TypeError, ValueError: for an invalid configuration.
        InsufficientDataError: if the configured sizes are too small for the requested
            scenario counts (raised by the injector concerned).
        FileNotFoundError, RulesConfigError: if the rules file is missing or invalid.
    """
    if not isinstance(config, GeneratorConfig):
        raise TypeError(f"config must be a GeneratorConfig, got {type(config).__name__}")

    rules = load_rules(config.rules_path)
    rules_sha256 = hashlib.sha256(config.rules_path.read_bytes()).hexdigest()
    approval_limit = rules.settings.approval_limit
    streams = _random_streams(config.seed)

    vendors = generate_vendors(streams["vendors"], config.vendor_count)
    employees = generate_employees(streams["employees"], config.employee_count)
    purchase_orders = generate_purchase_orders(
        streams["purchase_orders"],
        config.purchase_order_count,
        vendors,
        config.po_amounts,
        config.period_start,
        config.period_end,
    )
    invoices = generate_invoices(streams["invoices"], purchase_orders)
    payments = generate_payments(streams["payments"], invoices, employees)

    ground_truth_parts: list[pd.DataFrame] = []
    scenario_metadata: list[ScenarioMetadata] = []

    def record(result: Any) -> None:
        nonlocal vendors, purchase_orders, invoices, payments
        vendors = getattr(result, "vendors", vendors)
        purchase_orders, invoices, payments = (
            result.purchase_orders,
            result.invoices,
            result.payments,
        )
        ground_truth_parts.append(result.ground_truth)
        scenario_metadata.append(result.metadata)

    record(
        inject_similar_vendor_names(
            streams["similar_vendor_names"],
            vendors,
            purchase_orders,
            invoices,
            payments,
            employees,
            config.similar_name_related_count,
            config.similar_name_decoy_count,
        )
    )
    record(
        inject_duplicate_invoices(
            streams["duplicate_invoices"],
            purchase_orders,
            invoices,
            payments,
            employees,
            config.duplicate_invoice_count,
        )
    )
    record(
        inject_benford_deviation(
            streams["benford_deviation"],
            purchase_orders,
            invoices,
            payments,
            employees,
            config.benford_vendor_count,
            config.benford_transactions_per_vendor,
        )
    )
    record(
        inject_split_payments(
            streams["split_payments"],
            purchase_orders,
            invoices,
            payments,
            employees,
            config.split_payment_count,
            approval_limit=approval_limit,
        )
    )
    record(
        inject_three_way_mismatches(
            streams["three_way_mismatch"],
            purchase_orders,
            invoices,
            payments,
            employees,
            invoice_exceeds_po_count=config.invoice_exceeds_po_count,
            payment_differs_count=config.payment_differs_count,
        )
    )
    record(
        inject_segregation_of_duties_violations(
            streams["segregation_of_duties"],
            purchase_orders,
            invoices,
            payments,
            employees,
            config.segregation_of_duties_count,
        )
    )
    record(
        inject_shared_bank_account_groups(
            streams["shared_bank_accounts"],
            vendors,
            purchase_orders,
            invoices,
            payments,
            employees,
            config.shared_bank_account_group_count,
        )
    )
    record(
        inject_vendor_outliers(
            streams["vendor_outliers"],
            purchase_orders,
            invoices,
            payments,
            employees,
            config.vendor_outlier_count,
        )
    )

    dataset_id = make_dataset_id(config, rules_sha256)
    financial = FinancialTables(
        vendors=vendors,
        employees=employees,
        purchase_orders=purchase_orders,
        invoices=invoices,
        payments=payments,
        dataset_metadata=_dataset_metadata(config, dataset_id),
    )
    ground_truth = pd.concat(ground_truth_parts, ignore_index=True).astype(GROUND_TRUTH_DTYPES)
    generation_metadata = GenerationMetadata(
        dataset_id=dataset_id,
        seed=config.seed,
        generator_version=version("auditgraph"),
        config_sha256=config.fingerprint(),
        rules_config_sha256=rules_sha256,
        approval_limit=str(approval_limit),
        row_counts={
            "vendors": len(vendors),
            "employees": len(employees),
            "purchase_orders": len(purchase_orders),
            "invoices": len(invoices),
            "payments": len(payments),
        },
        scenario_counts={
            metadata.anomaly_type: metadata.injected_count for metadata in scenario_metadata
        },
    )
    return GeneratedDataset(
        financial=financial,
        evaluation=EvaluationData(
            ground_truth=ground_truth,
            generation_metadata=generation_metadata,
            scenario_metadata=tuple(scenario_metadata),
        ),
    )
