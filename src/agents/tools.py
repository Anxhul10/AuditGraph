"""Read-only tools for the AI investigator. No LLM is connected yet.

An ``InvestigatorTools`` instance is scoped to the findings of one investigation (usually
one case, see ``for_case``). A model may only *request* a tool by name with JSON-like
arguments through ``call``; everything else is enforced here:

* **Allowlist.** Only the tools in ``TOOL_REGISTRY`` exist, and each instance may narrow
  them further with ``allowed_tools``. Names are looked up in that registry, never with
  ``getattr``, so no other method or attribute can be reached.
* **Validated arguments.** Each tool has a strict Pydantic model: unknown fields, wrong
  types (no coercion of ``"5"`` to ``5``), malformed identifiers and out-of-range limits
  are rejected with ``InvalidToolArgumentsError``.
* **No SQL from callers.** Tools run only the fixed, parameterised ``SELECT`` statements
  in ``_SQL``; identifiers are bound as parameters.
* **Read-only.** No tool writes to DuckDB, SQLite or the graph. Open the analytical
  database with ``read_only=True`` in production; the tools never need more.
* **Scope.** A tool can read only the findings in scope, the vendors those findings name,
  and vendors directly linked to them by a shared bank account, a shared tax ID or a
  similar-name match. Anything else - including records that do not exist - gets the
  same ``OutOfScopeError``, so the tools cannot be used to probe for other records.
* **No ground truth.** Tools read only the detector-input tables; construction fails if
  the analytical database holds any other table. This module never imports evaluation
  code.
* **Structured, bounded results.** Every result is a JSON-ready ``dict``. Lists are paged
  (``MAX_LIMIT`` items) with ``total`` and ``truncated``; strings are cut at
  ``MAX_TEXT_LENGTH``; a whole result may not exceed ``MAX_RESULT_BYTES``.
* **Identifier masking.** Bank-account and tax-ID values are replaced everywhere in a
  result - structured fields and free text alike - by a stable reference such as
  ``bank_account#1a2b3c4d5e6f`` (plus the last four characters in structured fields).
  Equal identifiers get equal references, so sharing is still visible. Employee names
  are not returned; employee IDs and departments are.

Findings are anomalies for human review, not fraud determinations, and results say so.
"""

import hashlib
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from types import MappingProxyType
from typing import Annotated, Any, ClassVar, Final

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from src.audit.dataset import current_dataset_id
from src.audit.models import EntityType, Finding, SourceTable
from src.graph.builder import EdgeType, NodeType, build_vendor_graph, node_key
from src.graph.matching import IdentifierType, find_vendor_matches, normalize_identifier
from src.graph.risk_analysis import RelationshipRisk, analyze_relationship_risk
from src.storage.analytical_db import TABLES_BY_NAME, AnalyticalDatabase
from src.storage.application_db import ApplicationDatabase

MAX_LIMIT: Final = 50
DEFAULT_LIMIT: Final = 20
MAX_OFFSET: Final = 10_000
MAX_TEXT_LENGTH: Final = 1_000
MAX_RESULT_BYTES: Final = 64_000
MAX_FINDINGS_IN_SCOPE: Final = 500
IDENTIFIER_PATTERN: Final = r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$"
TRUNCATION_MARK: Final = "...[truncated]"
FINDING_NOTE: Final = (
    "A finding is an anomaly identified by a deterministic rule for human review. "
    "It is not a determination of fraud."
)

# --- Errors ---------------------------------------------------------------------------


class ToolRequestError(Exception):
    """A tool request that is refused. ``to_dict`` is safe to show to a model."""

    code: ClassVar[str] = "invalid_request"

    def __init__(self, message: str, details: tuple[dict[str, str], ...] = ()) -> None:
        super().__init__(message)
        self.message = message
        self.details = details

    def to_dict(self) -> dict[str, Any]:
        return {"error": self.code, "message": self.message, "details": list(self.details)}


class UnknownToolError(ToolRequestError):
    code = "unknown_tool"


class ToolNotAllowedError(ToolRequestError):
    code = "tool_not_allowed"


class InvalidToolArgumentsError(ToolRequestError):
    code = "invalid_arguments"


class OutOfScopeError(ToolRequestError):
    code = "out_of_scope"


class InvestigationContextError(ValueError):
    """The tools cannot be set up safely for the given data."""


class ToolResultTooLargeError(RuntimeError):
    """A result exceeded ``MAX_RESULT_BYTES`` despite the per-list limits (a bug)."""


# --- Arguments ------------------------------------------------------------------------

RecordId = Annotated[str, StringConstraints(pattern=IDENTIFIER_PATTERN)]


class _Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class FindingArguments(_Arguments):
    finding_id: RecordId = Field(description="ID of a finding in this investigation")


class FindingEvidenceArguments(FindingArguments):
    offset: int = Field(default=0, ge=0, le=MAX_OFFSET, description="Evidence items to skip")
    limit: int = Field(default=DEFAULT_LIMIT, ge=1, le=MAX_LIMIT)


class RelatedTransactionsArguments(FindingArguments):
    limit: int = Field(
        default=DEFAULT_LIMIT, ge=1, le=MAX_LIMIT, description="Records returned per table"
    )


class VendorArguments(_Arguments):
    vendor_id: RecordId = Field(description="ID of a vendor related to this investigation")


class VendorRelationshipsArguments(VendorArguments):
    limit: int = Field(
        default=DEFAULT_LIMIT, ge=1, le=MAX_LIMIT, description="Items returned per list"
    )


# --- Fixed queries --------------------------------------------------------------------

# The only SQL the tools run. ``$ids`` is always a list of VARCHAR identifiers.
_SQL: Final[Mapping[str, str]] = MappingProxyType(
    {
        "vendor": "SELECT vendor_id, name, bank_account, tax_id FROM vendors "
        "WHERE vendor_id = $vendor_id",
        "vendor_activity": "SELECT count(*) AS payment_count, "
        "coalesce(sum(amount), 0) AS total_paid, min(paid_at) AS first_paid_at, "
        "max(paid_at) AS last_paid_at, count(DISTINCT approver_id) AS approver_count, "
        "count(DISTINCT creator_id) AS creator_count FROM payments WHERE vendor_id = $vendor_id",
        "vendor_documents": "SELECT "
        "(SELECT count(*) FROM invoices WHERE vendor_id = $vendor_id) AS invoice_count, "
        "(SELECT count(*) FROM purchase_orders WHERE vendor_id = $vendor_id) "
        "AS purchase_order_count",
        "pos_of_invoices": "SELECT DISTINCT po_id AS id FROM invoices "
        "WHERE list_contains($ids, invoice_id)",
        "invoices_of_pos": "SELECT invoice_id AS id FROM invoices WHERE list_contains($ids, po_id)",
        "invoices_of_payments": "SELECT DISTINCT invoice_id AS id FROM payments "
        "WHERE list_contains($ids, payment_id)",
        "payments_of_invoices": "SELECT payment_id AS id FROM payments "
        "WHERE list_contains($ids, invoice_id)",
        "purchase_orders": "SELECT po_id, vendor_id, approved_amount, created_at "
        "FROM purchase_orders WHERE list_contains($ids, po_id) ORDER BY po_id",
        "invoices": "SELECT invoice_id, invoice_number, vendor_id, po_id, amount, invoice_date "
        "FROM invoices WHERE list_contains($ids, invoice_id) ORDER BY invoice_id",
        "payments": "SELECT payment_id, invoice_id, vendor_id, amount, approver_id, creator_id, "
        "paid_at FROM payments WHERE list_contains($ids, payment_id) ORDER BY payment_id",
        "employees": "SELECT employee_id, department FROM employees "
        "WHERE list_contains($ids, employee_id) ORDER BY employee_id",
    }
)

# Transaction tables in link order, with their ID column and finding entity type.
_TRANSACTION_TABLES: Final = (
    (SourceTable.PURCHASE_ORDERS, "po_id", EntityType.PURCHASE_ORDER),
    (SourceTable.INVOICES, "invoice_id", EntityType.INVOICE),
    (SourceTable.PAYMENTS, "payment_id", EntityType.PAYMENT),
)

# --- Results --------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolResult:
    tool: str
    arguments: dict[str, Any]
    data: dict[str, Any]

    def to_json(self) -> str:
        return json.dumps(
            {"tool": self.tool, "arguments": self.arguments, "data": self.data}, sort_keys=True
        )


def _page(items: Sequence[Any], *, limit: int, offset: int = 0) -> dict[str, Any]:
    return {
        "items": list(items[offset : offset + limit]),
        "total": len(items),
        "offset": offset,
        "truncated": offset + limit < len(items),
    }


# --- Identifier masking ---------------------------------------------------------------


class _IdentifierMask:
    """Replaces bank-account and tax-ID values with stable, non-reversible references."""

    def __init__(self, dataset_id: str, vendors: Iterable[Mapping[str, Any]]) -> None:
        self._dataset_id = dataset_id
        replacements: dict[str, str] = {}
        for vendor in vendors:
            for identifier_type in IdentifierType:
                raw = vendor[identifier_type.value]
                normalized = normalize_identifier(raw)
                if normalized is None:
                    continue
                reference = self.reference(identifier_type, normalized)
                replacements[normalized] = reference
                replacements[str(raw).strip()] = reference
        self._replacements = replacements
        self._pattern = (
            re.compile(
                "|".join(re.escape(value) for value in sorted(replacements, key=len, reverse=True))
            )
            if replacements
            else None
        )

    def reference(self, identifier_type: IdentifierType, normalized: str) -> str:
        payload = f"{self._dataset_id}|{identifier_type.value}|{normalized}".encode()
        return f"{identifier_type.value}#{hashlib.sha256(payload).hexdigest()[:12]}"

    def masked(self, identifier_type: IdentifierType, raw: object) -> dict[str, str] | None:
        normalized = normalize_identifier(raw)
        if normalized is None:
            return None
        return {"ref": self.reference(identifier_type, normalized), "last4": normalized[-4:]}

    def redact(self, text: str) -> str:
        if self._pattern is None:
            return text
        return self._pattern.sub(lambda match: self._replacements[match.group(0)], text)


def _bounded_text(text: str) -> str:
    if len(text) <= MAX_TEXT_LENGTH:
        return text
    return text[: MAX_TEXT_LENGTH - len(TRUNCATION_MARK)] + TRUNCATION_MARK


def _json_ready(value: Any, mask: _IdentifierMask) -> Any:
    """Convert to JSON types, masking identifiers and bounding every string."""
    if isinstance(value, Enum):
        value = value.value
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, str):
        return _bounded_text(mask.redact(value))
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {_json_ready(str(k), mask): _json_ready(v, mask) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_ready(item, mask) for item in value]
    raise TypeError(f"tool results cannot contain {type(value).__name__}")


# --- Tools ----------------------------------------------------------------------------


class InvestigatorTools:
    """Read-only, allowlisted tools over the findings of one investigation."""

    def __init__(
        self,
        database: AnalyticalDatabase,
        findings: Iterable[Finding],
        *,
        allowed_tools: Iterable[str] | None = None,
    ) -> None:
        """Set up the tools for ``findings`` on the dataset in ``database``.

        Raises:
            InvestigationContextError: for no or too many findings, findings from another
                dataset, or tables beyond the detector inputs (such as ground truth).
            ValueError: for an allowlist naming tools that do not exist.
        """
        allowed = frozenset(TOOL_REGISTRY if allowed_tools is None else allowed_tools)
        unknown = sorted(allowed - set(TOOL_REGISTRY))
        if unknown:
            raise ValueError(f"allowed_tools names unknown tools: {unknown}")
        self._allowed_tools = allowed

        self._findings = self._index_findings(findings)
        unexpected = sorted(set(database.table_names()) - set(TABLES_BY_NAME))
        if unexpected:
            raise InvestigationContextError(
                f"the analytical database holds tables the investigator must not read: {unexpected}"
            )
        self._dataset_id = current_dataset_id(database)
        other_datasets = sorted(
            {f.dataset_id for f in self._findings.values()} - {self._dataset_id}
        )
        if other_datasets:
            raise InvestigationContextError(
                f"findings come from {other_datasets}, but the analytical database holds "
                f"{self._dataset_id}"
            )
        self._database = database

        tables = {name: database.read_table(name) for name in TABLES_BY_NAME}
        self._mask = _IdentifierMask(self._dataset_id, tables["vendors"].to_dict("records"))
        self._graph = build_vendor_graph(
            tables, find_vendor_matches(tables["vendors"], tables["payments"])
        )
        # Structural indicators only: supporting findings are already in scope, and a base
        # rate computed from one case's findings would mislead.
        self._risks = analyze_relationship_risk(self._graph)
        self._named_vendors = {
            entity.entity_id
            for finding in self._findings.values()
            for entity in finding.entities
            if entity.entity_type is EntityType.VENDOR
        }
        self._vendor_scope = self._related_vendors(self._named_vendors)

    @classmethod
    def for_case(
        cls,
        application_database: ApplicationDatabase,
        case_id: str,
        database: AnalyticalDatabase,
        *,
        allowed_tools: Iterable[str] | None = None,
    ) -> "InvestigatorTools":
        """Tools scoped to the findings stored in one case (read, not changed)."""
        findings = [record.finding for record in application_database.case_findings(case_id)]
        if not findings:
            raise InvestigationContextError(f"case {case_id} has no findings to investigate")
        return cls(database, findings, allowed_tools=allowed_tools)

    # --- Public interface ---------------------------------------------------------------

    @property
    def allowed_tools(self) -> tuple[str, ...]:
        return tuple(name for name in TOOL_REGISTRY if name in self._allowed_tools)

    @property
    def finding_ids(self) -> tuple[str, ...]:
        return tuple(self._findings)

    def tool_schemas(self) -> list[dict[str, Any]]:
        """Name, description and JSON Schema of each allowed tool, for a model's tool list."""
        return [TOOL_REGISTRY[name].schema() for name in self.allowed_tools]

    def call(self, name: object, arguments: object = None) -> ToolResult:
        """Run an allowed tool with validated arguments.

        Raises:
            UnknownToolError, ToolNotAllowedError, InvalidToolArgumentsError,
            OutOfScopeError: for refused requests (``ToolRequestError.to_dict`` describes
                them safely).
        """
        if not isinstance(name, str) or name not in TOOL_REGISTRY:
            raise UnknownToolError(
                f"unknown tool {_preview(name)}; available tools: {list(self.allowed_tools)}"
            )
        if name not in self._allowed_tools:
            raise ToolNotAllowedError(f"tool {name} is not allowed in this investigation")
        spec = TOOL_REGISTRY[name]
        parsed = spec.parse(arguments)
        data = _json_ready(spec.handler(self, parsed), self._mask)
        size = len(json.dumps(data).encode())
        if size > MAX_RESULT_BYTES:
            raise ToolResultTooLargeError(
                f"{name} produced {size} bytes, above the {MAX_RESULT_BYTES}-byte limit"
            )
        return ToolResult(tool=name, arguments=parsed.model_dump(), data=data)

    # --- Scope --------------------------------------------------------------------------

    @staticmethod
    def _index_findings(findings: Iterable[Finding]) -> dict[str, Finding]:
        indexed: dict[str, Finding] = {}
        for finding in findings:
            if not isinstance(finding, Finding):
                raise TypeError(f"findings must be Finding objects, got {type(finding).__name__}")
            if finding.finding_id in indexed:
                raise InvestigationContextError(f"finding {finding.finding_id} is repeated")
            indexed[finding.finding_id] = finding
        if not indexed:
            raise InvestigationContextError("an investigation needs at least one finding")
        if len(indexed) > MAX_FINDINGS_IN_SCOPE:
            raise InvestigationContextError(
                f"an investigation may cover at most {MAX_FINDINGS_IN_SCOPE} findings"
            )
        return indexed

    def _vendor_node(self, vendor_id: str) -> str:
        node = node_key(NodeType.VENDOR, vendor_id)
        if node not in self._graph:
            raise InvestigationContextError(f"vendor {vendor_id} is not in the analytical data")
        return node

    def _shared_identifier_vendors(self, vendor_node: str) -> dict[str, list[str]]:
        """Identifier node -> other vendors linked to it, for one vendor's identifiers."""
        shared: dict[str, list[str]] = {}
        for _, identifier, key in self._graph.out_edges(vendor_node, keys=True):
            if key not in (EdgeType.HAS_BANK_ACCOUNT, EdgeType.HAS_TAX_ID):
                continue
            shared[identifier] = sorted(
                self._graph.nodes[owner]["entity_id"]
                for owner, _, owner_key in self._graph.in_edges(identifier, keys=True)
                if owner_key == key and owner != vendor_node
            )
        return shared

    def _similar_name_edges(self, vendor_node: str) -> list[tuple[str, dict[str, Any]]]:
        edges = [
            (target, data)
            for _, target, key, data in self._graph.out_edges(vendor_node, keys=True, data=True)
            if key == EdgeType.SIMILAR_NAME
        ] + [
            (source, data)
            for source, _, key, data in self._graph.in_edges(vendor_node, keys=True, data=True)
            if key == EdgeType.SIMILAR_NAME
        ]
        return sorted(edges, key=lambda edge: edge[0])

    def _related_vendors(self, vendor_ids: set[str]) -> frozenset[str]:
        """The vendors, plus vendors one identifier or similar-name link away."""
        scope = set(vendor_ids)
        for vendor_id in vendor_ids:
            node = self._vendor_node(vendor_id)
            for others in self._shared_identifier_vendors(node).values():
                scope.update(others)
            scope.update(
                self._graph.nodes[other]["entity_id"] for other, _ in self._similar_name_edges(node)
            )
        return frozenset(scope)

    def _finding(self, finding_id: str) -> Finding:
        finding = self._findings.get(finding_id)
        if finding is None:
            raise OutOfScopeError(f"finding {finding_id} is not part of this investigation")
        return finding

    def _scoped_vendor(self, vendor_id: str) -> str:
        if vendor_id not in self._vendor_scope:
            raise OutOfScopeError(
                f"vendor {vendor_id} is not related to the findings in this investigation"
            )
        return self._vendor_node(vendor_id)

    def _ids(self, query: str, ids: Iterable[str]) -> set[str]:
        id_list = sorted(set(ids))
        if not id_list:
            return set()
        return {row["id"] for row in self._database.fetch_records(_SQL[query], {"ids": id_list})}

    def _records(self, query: str, ids: Sequence[str]) -> list[dict[str, Any]]:
        if not ids:
            return []
        return self._database.fetch_records(_SQL[query], {"ids": list(ids)})

    # --- Tool implementations -----------------------------------------------------------

    def _get_finding(self, args: FindingArguments) -> dict[str, Any]:
        finding = self._finding(args.finding_id)
        return {
            "finding_id": finding.finding_id,
            "rule_id": finding.rule_id,
            "dataset_id": finding.dataset_id,
            "severity": finding.severity,
            "risk_score": finding.risk_score,
            "title": finding.title,
            "description": finding.description,
            "entities": _page(
                [
                    {"entity_type": e.entity_type, "entity_id": e.entity_id}
                    for e in finding.entities
                ],
                limit=MAX_LIMIT,
            ),
            "metrics": _page(
                [{"name": m.name, "value": m.value, "kind": m.kind} for m in finding.metrics],
                limit=MAX_LIMIT,
            ),
            "evidence_count": len(finding.evidence),
            "detected_at": finding.detected_at,
            "note": FINDING_NOTE,
        }

    def _get_finding_evidence(self, args: FindingEvidenceArguments) -> dict[str, Any]:
        finding = self._finding(args.finding_id)
        evidence = [
            {
                "evidence_id": item.evidence_id,
                "source_table": item.source_table,
                "source_record_id": item.source_record_id,
                "fields": [
                    {"field": field.field, "value": field.value, "kind": field.kind}
                    for field in item.fields
                ],
                "explanation": item.explanation,
            }
            for item in finding.evidence
        ]
        return {
            "finding_id": finding.finding_id,
            "evidence": _page(evidence, limit=args.limit, offset=args.offset),
        }

    def _get_related_transactions(self, args: RelatedTransactionsArguments) -> dict[str, Any]:
        finding = self._finding(args.finding_id)
        referenced: dict[SourceTable, set[str]] = {
            table: set() for table, _, _ in _TRANSACTION_TABLES
        }
        for table, _, entity_type in _TRANSACTION_TABLES:
            referenced[table].update(
                e.entity_id for e in finding.entities if e.entity_type is entity_type
            )
            referenced[table].update(
                item.source_record_id for item in finding.evidence if item.source_table is table
            )
        po_ids = referenced[SourceTable.PURCHASE_ORDERS]
        invoice_ids = referenced[SourceTable.INVOICES]
        payment_ids = referenced[SourceTable.PAYMENTS]
        # One hop along purchase order -> invoice -> payment keys, never chained further.
        linked = {
            SourceTable.PURCHASE_ORDERS: self._ids("pos_of_invoices", invoice_ids),
            SourceTable.INVOICES: self._ids("invoices_of_pos", po_ids)
            | self._ids("invoices_of_payments", payment_ids),
            SourceTable.PAYMENTS: self._ids("payments_of_invoices", invoice_ids),
        }

        result: dict[str, Any] = {"finding_id": finding.finding_id}
        listed_payments: list[dict[str, Any]] = []
        for table, id_column, _ in _TRANSACTION_TABLES:
            all_ids = sorted(referenced[table] | linked[table])
            records = self._records(table.value, all_ids[: args.limit])
            for record in records:
                record["referenced_by_finding"] = record[id_column] in referenced[table]
            if table is SourceTable.PAYMENTS:
                listed_payments = records
            result[table.value] = {
                "items": records,
                "total": len(all_ids),
                "offset": 0,
                "truncated": len(all_ids) > args.limit,
            }
        employee_ids = {
            e.entity_id for e in finding.entities if e.entity_type is EntityType.EMPLOYEE
        } | {p[role] for p in listed_payments for role in ("approver_id", "creator_id")}
        employees = sorted(employee_ids)
        result["employees"] = {
            "items": self._records("employees", employees[: args.limit]),
            "total": len(employees),
            "offset": 0,
            "truncated": len(employees) > args.limit,
        }
        result["note"] = (
            "Records the finding references, plus records one purchase order, invoice or "
            "payment link away from them."
        )
        return result

    def _get_vendor_details(self, args: VendorArguments) -> dict[str, Any]:
        node = self._scoped_vendor(args.vendor_id)
        parameters = {"vendor_id": args.vendor_id}
        (vendor,) = self._database.fetch_records(_SQL["vendor"], parameters)
        (activity,) = self._database.fetch_records(_SQL["vendor_activity"], parameters)
        (documents,) = self._database.fetch_records(_SQL["vendor_documents"], parameters)
        shared = self._shared_identifier_vendors(node)
        return {
            "vendor_id": vendor["vendor_id"],
            "name": vendor["name"],
            "bank_account": self._mask.masked(IdentifierType.BANK_ACCOUNT, vendor["bank_account"]),
            "tax_id": self._mask.masked(IdentifierType.TAX_ID, vendor["tax_id"]),
            "vendors_sharing_an_identifier": len({v for others in shared.values() for v in others}),
            "similar_name_matches": len(self._similar_name_edges(node)),
            "activity": activity | documents,
            "named_in_findings": sorted(
                f.finding_id
                for f in self._findings.values()
                if any(
                    e.entity_type is EntityType.VENDOR and e.entity_id == args.vendor_id
                    for e in f.entities
                )
            )[:MAX_LIMIT],
            "in_scope_because": (
                "named in a finding"
                if args.vendor_id in self._named_vendors
                else "linked to a vendor named in a finding"
            ),
        }

    def _get_vendor_relationships(self, args: VendorRelationshipsArguments) -> dict[str, Any]:
        node = self._scoped_vendor(args.vendor_id)
        graph = self._graph
        shared = [
            {
                "identifier_type": graph.nodes[identifier]["node_type"],
                "identifier_ref": self._mask.reference(
                    IdentifierType(graph.nodes[identifier]["node_type"].value),
                    graph.nodes[identifier]["entity_id"],
                ),
                "other_vendor_ids": others[:MAX_LIMIT],
                "other_vendor_count": len(others),
            }
            for identifier, others in sorted(self._shared_identifier_vendors(node).items())
            if others
        ]
        similar = [
            {
                "other_vendor_id": graph.nodes[other]["entity_id"],
                "other_vendor_name": graph.nodes[other].get("name"),
                "similarity": data["similarity"],
                "status": data["status"],
                "confidence": data["confidence"],
                "requires_review": data["requires_review"],
                "corroborating_evidence": list(data["corroborating_evidence"]),
                "conflicting_evidence": list(data["conflicting_evidence"]),
            }
            for other, data in self._similar_name_edges(node)
        ]
        payment_roles = sorted(
            (
                {
                    "employee_id": graph.nodes[employee]["entity_id"],
                    "department": graph.nodes[employee].get("department"),
                    "role": "approver" if key == EdgeType.APPROVED_PAYMENTS_TO else "creator",
                    "payment_count": data["payment_count"],
                    "total_amount": data["total_amount"],
                }
                for employee, _, key, data in graph.in_edges(node, keys=True, data=True)
                if key in (EdgeType.APPROVED_PAYMENTS_TO, EdgeType.CREATED_PAYMENTS_TO)
            ),
            key=lambda item: (-item["payment_count"], item["employee_id"], item["role"]),
        )
        risks = [_risk_summary(risk) for risk in self._risks if args.vendor_id in risk.vendor_ids]
        return {
            "vendor_id": args.vendor_id,
            "shared_identifiers": _page(shared, limit=args.limit),
            "similar_names": _page(similar, limit=args.limit),
            "payment_roles": _page(payment_roles, limit=args.limit),
            "relationship_risks": _page(risks, limit=args.limit),
            "note": (
                "Relationships and risk indicators are prompts for human review. Sharing an "
                "identifier or approver is not in itself evidence of wrongdoing."
            ),
        }


def _risk_summary(risk: RelationshipRisk) -> dict[str, Any]:
    return {
        "relationship_id": risk.relationship_id,
        "basis": risk.basis,
        "vendor_ids": list(risk.vendor_ids),
        "risk_level": risk.risk_level,
        "components": [
            {
                "component": component.component,
                "score": component.score,
                "contributes": component.contributes,
                "explanation": component.explanation,
            }
            for component in risk.components
        ],
        "note": risk.note,
    }


def _preview(value: object) -> str:
    text = repr(value)
    return text if len(text) <= 64 else text[:61] + "..."


# --- Registry (the allowlist) ---------------------------------------------------------


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    arguments: type[_Arguments]
    handler: Callable[[InvestigatorTools, Any], dict[str, Any]]

    def schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.arguments.model_json_schema(),
        }

    def parse(self, arguments: object) -> _Arguments:
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, Mapping) or not all(isinstance(k, str) for k in arguments):
            raise InvalidToolArgumentsError(
                f"arguments for {self.name} must be an object with text keys"
            )
        try:
            return self.arguments.model_validate(dict(arguments))
        except ValidationError as error:
            details = tuple(
                {"field": ".".join(str(part) for part in item["loc"]), "message": item["msg"]}
                for item in error.errors()[:10]
            )
            raise InvalidToolArgumentsError(
                f"invalid arguments for {self.name}", details
            ) from error


TOOL_REGISTRY: Final[Mapping[str, ToolSpec]] = MappingProxyType(
    {
        spec.name: spec
        for spec in (
            ToolSpec(
                "get_finding",
                "Summary of one finding in this investigation: rule, severity, risk score, "
                "description, entities and metrics.",
                FindingArguments,
                InvestigatorTools._get_finding,
            ),
            ToolSpec(
                "get_finding_evidence",
                "The evidence records behind one finding, with source table, record ID, "
                "typed field values and explanation. Paged.",
                FindingEvidenceArguments,
                InvestigatorTools._get_finding_evidence,
            ),
            ToolSpec(
                "get_related_transactions",
                "Purchase orders, invoices and payments the finding references, plus those "
                "one key link away, and the employees on them. Limited per table.",
                RelatedTransactionsArguments,
                InvestigatorTools._get_related_transactions,
            ),
            ToolSpec(
                "get_vendor_details",
                "Vendor record with masked bank account and tax ID, payment activity and "
                "the findings that name it.",
                VendorArguments,
                InvestigatorTools._get_vendor_details,
            ),
            ToolSpec(
                "get_vendor_relationships",
                "Graph relationships of a vendor: shared identifiers, similar-name matches, "
                "approving and creating employees, and relationship risk indicators.",
                VendorRelationshipsArguments,
                InvestigatorTools._get_vendor_relationships,
            ),
        )
    }
)
