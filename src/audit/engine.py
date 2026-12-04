"""Deterministic audit engine: runs every enabled rule and collects the findings.

The engine only orchestrates. Each rule lives in ``src/audit/rules/`` and is called
through its public ``detect_*`` function with the analytical database and the rules
configuration; rules know nothing about the engine.

Inputs are detector data only: an ``AnalyticalDatabase`` or a mapping of detector-input
tables. Tables are validated first, so a ground-truth table or label column is refused.
The engine never reads ground truth and never calls a language model.

Output is predictable: rule summaries in registry order, then findings grouped by rule
in that order (each rule returns its findings in a fixed order). Finding IDs are derived
from content by the rules and checked here for uniqueness across the run.
"""

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum

import pandas as pd

from src.audit.dataset import current_dataset_id
from src.audit.models import Finding
from src.audit.rules.benford import detect_benford_deviations
from src.audit.rules.duplicate_invoices import detect_duplicate_invoices
from src.audit.rules.segregation_of_duties import detect_segregation_of_duties_violations
from src.audit.rules.split_payments import detect_split_payments
from src.audit.rules.three_way_mismatch import detect_three_way_mismatches
from src.audit.rules.vendor_outliers import detect_vendor_outliers
from src.config import RulesConfig
from src.ingestion.validation import validate_detector_tables
from src.storage.analytical_db import AnalyticalDatabase

RuleFunction = Callable[[AnalyticalDatabase, RulesConfig], list[Finding]]

# Execution order. Keys must match the rule names in config/rules.yaml.
RULE_REGISTRY: tuple[tuple[str, RuleFunction], ...] = (
    ("duplicate_invoices", detect_duplicate_invoices),
    ("split_payments", detect_split_payments),
    ("three_way_mismatch", detect_three_way_mismatches),
    ("vendor_outliers", detect_vendor_outliers),
    ("segregation_of_duties", detect_segregation_of_duties_violations),
    ("benford", detect_benford_deviations),
)


class RuleStatus(StrEnum):
    COMPLETED = "completed"
    DISABLED = "disabled"


class RuleExecutionError(RuntimeError):
    """A rule failed; the original exception is chained as ``__cause__``."""

    def __init__(self, rule_id: str) -> None:
        self.rule_id = rule_id
        super().__init__(f"audit rule {rule_id!r} failed")


class AuditConsistencyError(RuntimeError):
    """Rule output broke an engine invariant (wrong rule or dataset ID, repeated ID)."""


@dataclass(frozen=True)
class RuleRunSummary:
    rule_id: str
    enabled: bool
    status: RuleStatus
    finding_count: int
    runtime_seconds: float


@dataclass(frozen=True)
class AuditRunResult:
    dataset_id: str
    rule_summaries: tuple[RuleRunSummary, ...]
    findings: tuple[Finding, ...]

    def findings_for(self, rule_id: str) -> tuple[Finding, ...]:
        return tuple(finding for finding in self.findings if finding.rule_id == rule_id)

    def summary_for(self, rule_id: str) -> RuleRunSummary:
        for summary in self.rule_summaries:
            if summary.rule_id == rule_id:
                return summary
        raise KeyError(f"no rule {rule_id!r} in this run")

    @property
    def total_runtime_seconds(self) -> float:
        return sum(summary.runtime_seconds for summary in self.rule_summaries)


def _is_enabled(rules: RulesConfig, rule_id: str) -> bool:
    return bool(getattr(rules.rules, rule_id).enabled)


def _check_findings(rule_id: str, dataset_id: str, findings: list[Finding]) -> None:
    for finding in findings:
        if not isinstance(finding, Finding):
            raise AuditConsistencyError(
                f"rule {rule_id!r} returned {type(finding).__name__}, not a Finding"
            )
        if finding.rule_id != rule_id:
            raise AuditConsistencyError(
                f"rule {rule_id!r} returned a finding labelled {finding.rule_id!r}"
            )
        if finding.dataset_id != dataset_id:
            raise AuditConsistencyError(
                f"rule {rule_id!r} returned a finding for dataset {finding.dataset_id!r}, "
                f"expected {dataset_id!r}"
            )


def run_audit(
    database: AnalyticalDatabase,
    rules: RulesConfig,
    registry: tuple[tuple[str, RuleFunction], ...] = RULE_REGISTRY,
) -> AuditRunResult:
    """Run every enabled rule against ``database`` and collect the findings.

    Raises:
        TypeError: for a non-database or non-config argument.
        RuleExecutionError: if a rule raises (the cause is chained).
        AuditConsistencyError: if rule output breaks an engine invariant.
        DatasetContextError: if the database does not describe exactly one dataset.
    """
    if not isinstance(database, AnalyticalDatabase):
        raise TypeError(f"database must be an AnalyticalDatabase, got {type(database).__name__}")
    if not isinstance(rules, RulesConfig):
        raise TypeError(f"rules must be a RulesConfig, got {type(rules).__name__}")

    dataset_id = current_dataset_id(database)
    summaries: list[RuleRunSummary] = []
    findings: list[Finding] = []
    seen_ids: dict[str, str] = {}

    for rule_id, detect in registry:
        if not _is_enabled(rules, rule_id):
            summaries.append(RuleRunSummary(rule_id, False, RuleStatus.DISABLED, 0, 0.0))
            continue
        started = time.perf_counter()
        try:
            rule_findings = detect(database, rules)
        except Exception as error:
            raise RuleExecutionError(rule_id) from error
        runtime = time.perf_counter() - started

        _check_findings(rule_id, dataset_id, rule_findings)
        for finding in rule_findings:
            if finding.finding_id in seen_ids:
                raise AuditConsistencyError(
                    f"finding ID {finding.finding_id} produced by both "
                    f"{seen_ids[finding.finding_id]!r} and {rule_id!r}"
                )
            seen_ids[finding.finding_id] = rule_id
        findings.extend(rule_findings)
        summaries.append(
            RuleRunSummary(rule_id, True, RuleStatus.COMPLETED, len(rule_findings), runtime)
        )

    return AuditRunResult(
        dataset_id=dataset_id, rule_summaries=tuple(summaries), findings=tuple(findings)
    )


def run_audit_on_tables(
    tables: Mapping[str, pd.DataFrame],
    rules: RulesConfig,
    *,
    require_vendor_consistency: bool = True,
) -> AuditRunResult:
    """Validate detector-input tables, load them into a private in-memory database and
    run the audit.

    Raises:
        DatasetValidationError: if the tables fail validation (including any ground
            truth or label columns).
        Everything ``run_audit`` raises.
    """
    validate_detector_tables(
        tables, require_vendor_consistency=require_vendor_consistency
    ).raise_if_invalid()
    with AnalyticalDatabase.in_memory() as database:
        database.load_tables(tables)
        return run_audit(database, rules)
