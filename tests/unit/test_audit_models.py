import dataclasses
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from src.audit.models import (
    ENTITY_TABLE,
    EntityReference,
    EntityType,
    Evidence,
    FieldValue,
    Finding,
    Metric,
    Severity,
    SourceTable,
    ValueKind,
    infer_value_kind,
    make_evidence_id,
    make_finding_id,
)
from src.ingestion.validation import DETECTOR_TABLE_SCHEMAS


def payment_evidence(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "evidence_id": "E-1",
        "source_table": "payments",
        "source_record_id": "PAY000101",
        "fields": [
            {"field": "vendor_id", "value": "V000007"},
            {"field": "amount", "value": Decimal("95000.00")},
            {"field": "approver_id", "value": "E000003"},
        ],
        "explanation": "Payment sits just below the approval limit.",
    }
    data.update(overrides)
    return data


def second_payment_evidence() -> dict[str, Any]:
    return payment_evidence(
        evidence_id="E-2",
        source_record_id="PAY000102",
        fields=[
            {"field": "vendor_id", "value": "V000007"},
            {"field": "amount", "value": Decimal("97000.00")},
        ],
    )


def finding_data(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "finding_id": "F-1",
        "rule_id": "split_payment",
        "dataset_id": "synthetic-1-abc",
        "severity": "high",
        "risk_score": 0.8,
        "title": "Payments structured below the approval limit",
        "description": "Two payments to one vendor within three days each sit just below "
        "the approval limit and together exceed it.",
        "entities": [
            {"entity_type": "vendor", "entity_id": "V000007"},
            {"entity_type": "payment", "entity_id": "PAY000101"},
        ],
        "evidence": [payment_evidence(), second_payment_evidence()],
        "metrics": [{"name": "combined_amount", "value": Decimal("192000.00")}],
    }
    data.update(overrides)
    return data


def make_finding(**overrides: Any) -> Finding:
    return Finding.model_validate(finding_data(**overrides))


# --- Valid models ---------------------------------------------------------------------


def test_valid_finding_is_built_with_typed_fields() -> None:
    finding = make_finding()

    assert finding.severity is Severity.HIGH
    assert finding.entities[0].entity_type is EntityType.VENDOR
    assert finding.evidence[0].source_table is SourceTable.PAYMENTS
    assert finding.evidence[0].value_of("amount") == Decimal("95000.00")
    assert finding.metric("combined_amount") == Decimal("192000.00")


def test_models_are_immutable() -> None:
    finding = make_finding()

    with pytest.raises(ValidationError):
        finding.risk_score = 0.1  # type: ignore[misc]
    with pytest.raises(ValidationError):
        finding.evidence[0].explanation = "changed"  # type: ignore[misc]


def test_json_round_trip_preserves_every_value_type() -> None:
    finding = make_finding(
        evidence=[
            payment_evidence(
                fields=[
                    {"field": "vendor_id", "value": "V000007"},
                    {"field": "amount", "value": Decimal("95000.00")},
                    {"field": "paid_at", "value": datetime(2025, 5, 1, 10, 30)},
                ]
            ),
            second_payment_evidence(),
        ],
        metrics=[
            {"name": "combined_amount", "value": Decimal("192000.00")},
            {"name": "payment_count", "value": 2},
            {"name": "robust_z", "value": 4.25},
            {"name": "window_start", "value": date(2025, 5, 1)},
            {"name": "same_approver", "value": True},
            {"name": "note", "value": None},
        ],
        detected_at=datetime(2026, 1, 2, 3, 4, tzinfo=UTC),
    )

    restored = Finding.model_validate_json(finding.model_dump_json())

    assert restored == finding
    assert isinstance(restored.metric("combined_amount"), Decimal)
    assert isinstance(restored.metric("payment_count"), int)
    assert isinstance(restored.metric("window_start"), date)
    assert isinstance(restored.evidence[0].value_of("paid_at"), datetime)


def test_whitespace_is_stripped_from_text() -> None:
    finding = make_finding(title="  Payments below limit  ", dataset_id=" ds-1 ")

    assert finding.title == "Payments below limit"
    assert finding.dataset_id == "ds-1"


def test_metrics_are_optional() -> None:
    assert make_finding(metrics=[]).metrics == ()


# --- Value kinds ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "kind"),
    [
        ("V000001", ValueKind.TEXT),
        (3, ValueKind.INTEGER),
        (Decimal("1.50"), ValueKind.DECIMAL),
        (1.5, ValueKind.FLOAT),
        (True, ValueKind.BOOLEAN),
        (date(2025, 1, 1), ValueKind.DATE),
        (datetime(2025, 1, 1, 9), ValueKind.DATETIME),
        (None, ValueKind.NULL),
        (np.int64(4), ValueKind.INTEGER),
        (np.float64(2.5), ValueKind.FLOAT),
        (np.bool_(False), ValueKind.BOOLEAN),
        (pd.Timestamp("2025-01-01 09:00"), ValueKind.DATETIME),
    ],
)
def test_value_kind_is_inferred(value: Any, kind: ValueKind) -> None:
    assert infer_value_kind(value) is kind
    assert FieldValue(field="amount", value=value).kind is kind


def test_numpy_and_pandas_values_become_plain_python() -> None:
    assert type(FieldValue(field="amount", value=np.float64(2.5)).value) is float
    assert type(FieldValue(field="paid_at", value=pd.Timestamp("2025-01-01")).value) is datetime


@pytest.mark.parametrize("value", [[1, 2], {"a": 1}, object()], ids=["list", "dict", "object"])
def test_unsupported_value_types_are_rejected(value: Any) -> None:
    with pytest.raises(ValidationError, match="unsupported evidence value type"):
        FieldValue(field="amount", value=value)


@pytest.mark.parametrize(
    ("value", "kind"),
    [("abc", "decimal"), (1.5, "integer"), ("x", "date"), (1, "null"), ("yes", "boolean")],
)
def test_value_must_match_declared_kind(value: Any, kind: str) -> None:
    with pytest.raises(ValidationError):
        FieldValue.model_validate({"field": "amount", "value": value, "kind": kind})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), Decimal("NaN"), Decimal("Infinity")])
def test_non_finite_numbers_are_rejected(value: Any) -> None:
    with pytest.raises(ValidationError, match="finite"):
        Metric(name="robust_z", value=value)


# --- Evidence -------------------------------------------------------------------------


def test_evidence_fields_must_be_columns_of_the_source_table() -> None:
    with pytest.raises(ValidationError, match=r"\['invoice_number'\] are not columns of payments"):
        Evidence.model_validate(
            payment_evidence(fields=[{"field": "invoice_number", "value": "ABC-000001"}])
        )


def test_every_column_of_every_source_table_is_accepted() -> None:
    for table in SourceTable:
        for column in DETECTOR_TABLE_SCHEMAS[table.value].columns:
            Evidence.model_validate(
                payment_evidence(source_table=table.value, fields=[{"field": column, "value": "x"}])
            )


def test_evidence_must_quote_at_least_one_field() -> None:
    with pytest.raises(ValidationError, match="at least 1"):
        Evidence.model_validate(payment_evidence(fields=[]))


def test_evidence_must_not_quote_a_field_twice() -> None:
    fields = [
        {"field": "amount", "value": Decimal("1")},
        {"field": "amount", "value": Decimal("2")},
    ]

    with pytest.raises(ValidationError, match="only once"):
        Evidence.model_validate(payment_evidence(fields=fields))


@pytest.mark.parametrize("field", ["evidence_id", "source_record_id", "explanation"])
@pytest.mark.parametrize("value", ["", "   "])
def test_evidence_text_fields_must_not_be_blank(field: str, value: str) -> None:
    with pytest.raises(ValidationError):
        Evidence.model_validate(payment_evidence(**{field: value}))


@pytest.mark.parametrize("table", ["ground_truth", "dataset_metadata", "cases"])
def test_evidence_source_must_be_a_financial_table(table: str) -> None:
    with pytest.raises(ValidationError):
        Evidence.model_validate(payment_evidence(source_table=table))


def test_evidence_rejects_unknown_attributes() -> None:
    with pytest.raises(ValidationError, match="Extra inputs"):
        Evidence.model_validate(payment_evidence(is_fraud=True))


def test_value_of_missing_field_raises() -> None:
    evidence = Evidence.model_validate(payment_evidence())

    with pytest.raises(KeyError, match="paid_at"):
        evidence.value_of("paid_at")


def test_evidence_mentions_its_own_record_and_referenced_ids() -> None:
    evidence = Evidence.model_validate(payment_evidence())

    assert evidence.mentions(EntityReference(entity_type="payment", entity_id="PAY000101"))
    assert evidence.mentions(EntityReference(entity_type="vendor", entity_id="V000007"))
    assert evidence.mentions(EntityReference(entity_type="employee", entity_id="E000003"))
    assert not evidence.mentions(EntityReference(entity_type="vendor", entity_id="V000999"))
    assert not evidence.mentions(EntityReference(entity_type="invoice", entity_id="PAY000101"))


# --- Finding validation ---------------------------------------------------------------


@pytest.mark.parametrize("score", [-0.01, 1.01, float("nan")])
def test_risk_score_must_be_between_zero_and_one(score: float) -> None:
    with pytest.raises(ValidationError):
        make_finding(risk_score=score)


@pytest.mark.parametrize("severity", ["critical", "confirmed", "fraud", ""])
def test_severity_must_be_a_known_level(severity: str) -> None:
    with pytest.raises(ValidationError):
        make_finding(severity=severity)


@pytest.mark.parametrize("rule_id", ["", "Split Payment", "split-payment", "1rule", "rule;drop"])
def test_rule_id_must_be_a_snake_case_identifier(rule_id: str) -> None:
    with pytest.raises(ValidationError):
        make_finding(rule_id=rule_id)


@pytest.mark.parametrize("field", ["finding_id", "dataset_id", "title", "description"])
def test_required_text_must_not_be_blank(field: str) -> None:
    with pytest.raises(ValidationError):
        make_finding(**{field: "  "})


@pytest.mark.parametrize("field", ["entities", "evidence"])
def test_finding_needs_entities_and_evidence(field: str) -> None:
    with pytest.raises(ValidationError, match="at least 1"):
        make_finding(**{field: []})


def test_every_entity_must_be_supported_by_evidence() -> None:
    entities = finding_data()["entities"] + [{"entity_type": "vendor", "entity_id": "V000999"}]

    with pytest.raises(ValidationError, match=r"without supporting evidence: \['vendor:V000999'\]"):
        make_finding(entities=entities)


def test_entities_must_not_repeat() -> None:
    entity = {"entity_type": "vendor", "entity_id": "V000007"}

    with pytest.raises(ValidationError, match="must not repeat"):
        make_finding(entities=[entity, entity])


def test_evidence_ids_must_be_unique() -> None:
    with pytest.raises(ValidationError, match="evidence_id values must be unique"):
        make_finding(evidence=[payment_evidence(), payment_evidence()])


def test_metric_names_must_be_unique_and_snake_case() -> None:
    with pytest.raises(ValidationError, match="metric names must be unique"):
        make_finding(metrics=[{"name": "total", "value": 1}, {"name": "total", "value": 2}])
    with pytest.raises(ValidationError):
        make_finding(metrics=[{"name": "Total Amount", "value": 1}])


def test_missing_metric_raises() -> None:
    with pytest.raises(KeyError, match="robust_z"):
        make_finding().metric("robust_z")


def test_detected_at_must_be_timezone_aware() -> None:
    with pytest.raises(ValidationError, match="timezone-aware"):
        make_finding(detected_at=datetime(2026, 1, 1, 12))

    aware = make_finding(
        detected_at=datetime(2026, 1, 1, 12, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    )
    assert aware.detected_at is not None


def test_finding_rejects_verdict_or_status_fields() -> None:
    for field, value in (("is_fraud", True), ("status", "confirmed"), ("verdict", "fraud")):
        with pytest.raises(ValidationError, match="Extra inputs"):
            make_finding(**{field: value})


@pytest.mark.parametrize(
    "text",
    [
        "Confirmed fraud by vendor V000007",
        "This payment is fraudulent",
        "Fraud confirmed after review",
        "The vendor committed fraud",
        "Proven FRAUD in split payments",
    ],
)
def test_findings_must_not_assert_fraud(text: str) -> None:
    with pytest.raises(ValidationError, match="must not assert fraud"):
        make_finding(description=text)
    with pytest.raises(ValidationError, match="must not assert fraud"):
        make_finding(title=text)


def test_neutral_mention_of_fraud_risk_is_allowed() -> None:
    finding = make_finding(description="Pattern is a known fraud risk indicator; needs review.")

    assert "fraud risk" in finding.description


def test_evidence_for_returns_supporting_items() -> None:
    finding = make_finding()
    vendor = EntityReference(entity_type="vendor", entity_id="V000007")
    payment = EntityReference(entity_type="payment", entity_id="PAY000101")

    assert [e.evidence_id for e in finding.evidence_for(vendor)] == ["E-1", "E-2"]
    assert [e.evidence_id for e in finding.evidence_for(payment)] == ["E-1"]


def test_entity_reference_knows_its_table() -> None:
    for entity_type, table in ENTITY_TABLE.items():
        assert EntityReference(entity_type=entity_type, entity_id="X").source_table is table


# --- Deterministic identifiers --------------------------------------------------------


def test_finding_id_is_stable_and_order_independent() -> None:
    vendor = EntityReference(entity_type="vendor", entity_id="V000007")
    payment = EntityReference(entity_type="payment", entity_id="PAY000101")

    first = make_finding_id("split_payment", "ds-1", [vendor, payment])

    assert first == make_finding_id("split_payment", "ds-1", (payment, vendor))
    assert first.startswith("F-split_payment-")
    assert first != make_finding_id("split_payment", "ds-2", [vendor, payment])
    assert first != make_finding_id("duplicate_invoice", "ds-1", [vendor, payment])
    assert first != make_finding_id("split_payment", "ds-1", [vendor])


def test_evidence_id_is_stable_and_order_independent() -> None:
    first = make_evidence_id(SourceTable.PAYMENTS, "PAY000101", ["amount", "vendor_id"])

    assert first == make_evidence_id(SourceTable.PAYMENTS, "PAY000101", ("vendor_id", "amount"))
    assert first.startswith("E-")
    assert first != make_evidence_id(SourceTable.PAYMENTS, "PAY000102", ["amount", "vendor_id"])
    assert first != make_evidence_id(SourceTable.INVOICES, "PAY000101", ["amount", "vendor_id"])


def test_generated_ids_are_accepted_by_the_models() -> None:
    entities = [EntityReference(entity_type="payment", entity_id="PAY000101")]
    evidence = payment_evidence(
        evidence_id=make_evidence_id(SourceTable.PAYMENTS, "PAY000101", ["vendor_id", "amount"])
    )

    finding = make_finding(
        finding_id=make_finding_id("split_payment", "ds-1", entities),
        entities=entities,
        evidence=[evidence],
    )

    assert finding.finding_id.startswith("F-split_payment-")


def test_models_are_pydantic_not_dataclasses() -> None:
    assert not dataclasses.is_dataclass(Finding)
    assert Finding.model_config["extra"] == "forbid"


def test_integer_is_widened_when_float_kind_is_declared() -> None:
    value = FieldValue.model_validate({"field": "amount", "value": 3, "kind": "float"})

    assert value.value == 3.0
    assert type(value.value) is float


def test_typed_value_requires_a_value() -> None:
    with pytest.raises(ValidationError, match="value"):
        FieldValue.model_validate({"field": "amount", "kind": "text"})
