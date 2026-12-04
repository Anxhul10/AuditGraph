"""Finding and evidence models for the deterministic audit engine.

A ``Finding`` is a documented audit concern raised by a rule, for a human to review. It
is never a fraud determination: there is no verdict field, and wording that asserts
confirmed fraud is rejected. Review outcomes belong to the application database.

Every finding is backed by ``Evidence`` items. Each item points to one record in a
financial table, quotes the relevant field values from it, and says why it supports
the finding. Every affected entity must appear in the evidence, so each claim can be
traced back to stored data.

IDs can be derived deterministically from content (``make_finding_id``,
``make_evidence_id``), so the same rule run on the same dataset yields the same IDs.
"""

import hashlib
import json
import math
import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Annotated, Self

import numpy as np
import pandas as pd
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from src.ingestion.validation import DETECTOR_TABLE_SCHEMAS

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Identifier = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
RuleId = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$", max_length=64)]
MetricName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$", max_length=64)]

# A field value quoted from a record, or a computed metric. Money stays Decimal.
EvidenceValue = str | bool | int | Decimal | float | date | datetime | None

# Phrases that would present a finding as a fraud verdict rather than a concern.
VERDICT_PATTERN = re.compile(
    r"\b(confirmed\s+fraud|fraud\s+(?:is\s+)?confirmed|proven\s+fraud|is\s+fraud(?:ulent)?|"
    r"committed\s+fraud)\b",
    re.IGNORECASE,
)


class EntityType(StrEnum):
    VENDOR = "vendor"
    EMPLOYEE = "employee"
    PURCHASE_ORDER = "purchase_order"
    INVOICE = "invoice"
    PAYMENT = "payment"


class SourceTable(StrEnum):
    VENDORS = "vendors"
    EMPLOYEES = "employees"
    PURCHASE_ORDERS = "purchase_orders"
    INVOICES = "invoices"
    PAYMENTS = "payments"


class Severity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


ENTITY_TABLE: dict[EntityType, SourceTable] = {
    EntityType.VENDOR: SourceTable.VENDORS,
    EntityType.EMPLOYEE: SourceTable.EMPLOYEES,
    EntityType.PURCHASE_ORDER: SourceTable.PURCHASE_ORDERS,
    EntityType.INVOICE: SourceTable.INVOICES,
    EntityType.PAYMENT: SourceTable.PAYMENTS,
}
TABLE_ENTITY: dict[SourceTable, EntityType] = {
    table: entity for entity, table in ENTITY_TABLE.items()
}
# Columns whose values are references to entities of the given type.
REFERENCE_COLUMNS: dict[str, EntityType] = {
    "vendor_id": EntityType.VENDOR,
    "employee_id": EntityType.EMPLOYEE,
    "approver_id": EntityType.EMPLOYEE,
    "creator_id": EntityType.EMPLOYEE,
    "po_id": EntityType.PURCHASE_ORDER,
    "invoice_id": EntityType.INVOICE,
    "payment_id": EntityType.PAYMENT,
}


class _FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)


class ValueKind(StrEnum):
    TEXT = "text"
    INTEGER = "integer"
    DECIMAL = "decimal"
    FLOAT = "float"
    BOOLEAN = "boolean"
    DATE = "date"
    DATETIME = "datetime"
    NULL = "null"


def _to_python(value: object) -> object:
    """Unwrap NumPy and pandas scalars into plain Python values."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    return value


def infer_value_kind(value: object) -> ValueKind:
    value = _to_python(value)
    if value is None:
        return ValueKind.NULL
    if isinstance(value, bool):
        return ValueKind.BOOLEAN
    if isinstance(value, int):
        return ValueKind.INTEGER
    if isinstance(value, Decimal):
        return ValueKind.DECIMAL
    if isinstance(value, float):
        return ValueKind.FLOAT
    if isinstance(value, datetime):
        return ValueKind.DATETIME
    if isinstance(value, date):
        return ValueKind.DATE
    if isinstance(value, str):
        return ValueKind.TEXT
    raise ValueError(f"unsupported evidence value type {type(value).__name__}")


def _coerce(kind: ValueKind, value: object) -> EvidenceValue:
    """Restore a value's type from its kind (JSON carries dates and decimals as text)."""
    value = _to_python(value)
    if kind is ValueKind.NULL:
        if value is not None:
            raise ValueError("a null value must be None")
        return None
    if (
        kind is ValueKind.DECIMAL
        and isinstance(value, str | int | Decimal)
        and not isinstance(value, bool)
    ):
        try:
            result: EvidenceValue = Decimal(str(value))
        except InvalidOperation as error:
            raise ValueError(f"value {value!r} is not a valid decimal") from error
    elif kind is ValueKind.DATETIME and isinstance(value, str):
        result = datetime.fromisoformat(value)
    elif kind is ValueKind.DATE and isinstance(value, str):
        result = date.fromisoformat(value)
    elif kind is ValueKind.FLOAT and isinstance(value, int) and not isinstance(value, bool):
        result = float(value)
    else:
        result = value  # type: ignore[assignment]
    if infer_value_kind(result) is not kind:
        raise ValueError(f"value {value!r} is not of kind {kind.value}")
    if isinstance(result, float) and not math.isfinite(result):
        raise ValueError("value must be finite")
    if isinstance(result, Decimal) and not result.is_finite():
        raise ValueError("value must be finite")
    return result


class _TypedValue(_FrozenModel):
    """A value plus its kind, so the exact type survives a JSON round trip."""

    value: EvidenceValue
    kind: ValueKind

    @model_validator(mode="before")
    @classmethod
    def infer_and_coerce(cls, data: object) -> object:
        if not isinstance(data, dict) or "value" not in data:
            return data
        kind = ValueKind(data["kind"]) if "kind" in data else infer_value_kind(data["value"])
        return {**data, "kind": kind, "value": _coerce(kind, data["value"])}

    @field_validator("value", mode="wrap")
    @classmethod
    def keep_value_as_coerced(cls, value: object, handler: object) -> object:
        # Coercion already happened in infer_and_coerce; the union must not re-parse
        # (for example turn a Decimal back into a float).
        return value


class EntityReference(_FrozenModel):
    """An entity affected by a finding."""

    entity_type: EntityType
    entity_id: Identifier

    @property
    def source_table(self) -> SourceTable:
        return ENTITY_TABLE[self.entity_type]


class FieldValue(_TypedValue):
    """One field of a source record, quoted as evidence."""

    field: Identifier


class Metric(_TypedValue):
    """A value computed by the rule, such as a combined amount or a z-score."""

    name: MetricName


class Evidence(_FrozenModel):
    """A pointer to one stored record, with the field values that matter."""

    evidence_id: Identifier
    source_table: SourceTable
    source_record_id: Identifier
    fields: tuple[FieldValue, ...] = Field(min_length=1)
    explanation: NonEmptyText

    @model_validator(mode="after")
    def check_fields_exist_in_source_table(self) -> Self:
        columns = DETECTOR_TABLE_SCHEMAS[self.source_table.value].columns
        names = [item.field for item in self.fields]
        unknown = [name for name in names if name not in columns]
        if unknown:
            raise ValueError(f"fields {unknown} are not columns of {self.source_table.value}")
        if len(set(names)) != len(names):
            raise ValueError("each field may be quoted only once per evidence item")
        return self

    def value_of(self, field: str) -> EvidenceValue:
        for item in self.fields:
            if item.field == field:
                return item.value
        raise KeyError(f"evidence {self.evidence_id} does not quote field {field!r}")

    def mentions(self, entity: EntityReference) -> bool:
        """True if this evidence is the entity's record or quotes a reference to it."""
        if TABLE_ENTITY[self.source_table] == entity.entity_type and (
            self.source_record_id == entity.entity_id
        ):
            return True
        return any(
            REFERENCE_COLUMNS.get(item.field) == entity.entity_type
            and item.value == entity.entity_id
            for item in self.fields
        )


class Finding(_FrozenModel):
    """An audit concern raised by a deterministic rule, for human review.

    Not a fraud determination: an anomaly is not automatically fraud.
    """

    finding_id: Identifier
    rule_id: RuleId
    dataset_id: Identifier
    severity: Severity
    risk_score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    title: NonEmptyText = Field(max_length=200)
    description: NonEmptyText
    entities: tuple[EntityReference, ...] = Field(min_length=1)
    evidence: tuple[Evidence, ...] = Field(min_length=1)
    metrics: tuple[Metric, ...] = ()
    detected_at: datetime | None = None

    @field_validator("metrics")
    @classmethod
    def metric_names_are_unique(cls, metrics: tuple[Metric, ...]) -> tuple[Metric, ...]:
        names = [metric.name for metric in metrics]
        if len(set(names)) != len(names):
            raise ValueError("metric names must be unique within a finding")
        return metrics

    def metric(self, name: str) -> EvidenceValue:
        for item in self.metrics:
            if item.name == name:
                return item.value
        raise KeyError(f"finding {self.finding_id} has no metric {name!r}")

    @field_validator("detected_at")
    @classmethod
    def detected_at_has_timezone(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.utcoffset() is None:
            raise ValueError("detected_at must be timezone-aware")
        return value

    @field_validator("title", "description")
    @classmethod
    def no_fraud_verdict(cls, text: str) -> str:
        if VERDICT_PATTERN.search(text):
            raise ValueError(
                "findings describe audit concerns for review and must not assert fraud"
            )
        return text

    @model_validator(mode="after")
    def check_references(self) -> Self:
        if len(set(self.entities)) != len(self.entities):
            raise ValueError("entities must not repeat")
        evidence_ids = [item.evidence_id for item in self.evidence]
        if len(set(evidence_ids)) != len(evidence_ids):
            raise ValueError("evidence_id values must be unique within a finding")
        unsupported = [
            f"{entity.entity_type.value}:{entity.entity_id}"
            for entity in self.entities
            if not any(item.mentions(entity) for item in self.evidence)
        ]
        if unsupported:
            raise ValueError(f"entities without supporting evidence: {unsupported}")
        return self

    def evidence_for(self, entity: EntityReference) -> tuple[Evidence, ...]:
        return tuple(item for item in self.evidence if item.mentions(entity))


# --- Deterministic identifiers --------------------------------------------------------


def _digest(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def make_finding_id(
    rule_id: str, dataset_id: str, entities: tuple[EntityReference, ...] | list[EntityReference]
) -> str:
    """Same rule, dataset and set of entities (in any order) give the same ID."""
    keys = sorted(f"{entity.entity_type.value}:{entity.entity_id}" for entity in entities)
    return f"F-{rule_id}-{_digest([rule_id, dataset_id, keys])}"


def make_evidence_id(
    source_table: SourceTable, source_record_id: str, fields: tuple[str, ...] | list[str]
) -> str:
    """Same record and set of quoted fields (in any order) give the same ID."""
    return f"E-{_digest([source_table.value, source_record_id, sorted(fields)])}"
