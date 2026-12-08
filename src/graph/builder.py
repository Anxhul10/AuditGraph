"""Explainable vendor-relationship graph built with NetworkX.

The graph is a ``networkx.MultiDiGraph``. Nothing in it is inferred beyond what the
validated financial tables and the approved resolution results state, and no vendors are
ever merged: two vendors sharing a bank account are linked *through* the shared account
node, and a similar-name candidate is an edge, not a contraction. No edge is derived
transitively (A~B and B~C never produce A~C).

Nodes - key ``"<node_type>:<original id>"``; attributes ``node_type`` and ``entity_id``
(the original identifier), plus:

* ``vendor``: ``name`` (original vendor name)
* ``employee``: ``name``, ``department``
* ``bank_account`` / ``tax_id``: ``entity_id`` is the normalized identifier used for
  linking; ``raw_values`` lists every original spelling seen in the vendor table.

Edges - every edge has ``edge_type``, ``confidence`` (0-1), ``provenance`` (the table
column or resolution step that produced it) and ``source_refs`` (``table/record_id``):

* ``has_bank_account``, ``has_tax_id``: vendor -> identifier, confidence 1.0, from the
  vendor record.
* ``approved_payments_to``, ``created_payments_to``: employee -> vendor, confidence 1.0,
  one edge per employee-vendor pair with ``payment_count`` and exact ``total_amount``;
  ``source_refs`` lists every payment.
* ``similar_name``: vendor -> vendor for each resolution ``NameMatch``, carrying its
  confidence, ``status``, ``requires_review``, ``similarity`` and evidence. Direction
  only records the pair order; the relationship is symmetric.

The graph is built from detector data only; ground truth is never read.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from typing import Any

import networkx as nx
import pandas as pd

from src.graph.matching import (
    IdentifierType,
    NameMatch,
    VendorMatchResult,
    normalize_identifier,
)
from src.ingestion.validation import validate_detector_tables

NAME_MATCH_PROVENANCE = "graph.matching.find_vendor_matches"


class NodeType(StrEnum):
    VENDOR = "vendor"
    EMPLOYEE = "employee"
    BANK_ACCOUNT = "bank_account"
    TAX_ID = "tax_id"


class EdgeType(StrEnum):
    HAS_BANK_ACCOUNT = "has_bank_account"
    HAS_TAX_ID = "has_tax_id"
    APPROVED_PAYMENTS_TO = "approved_payments_to"
    CREATED_PAYMENTS_TO = "created_payments_to"
    SIMILAR_NAME = "similar_name"


IDENTIFIER_EDGES: dict[IdentifierType, tuple[NodeType, EdgeType]] = {
    IdentifierType.BANK_ACCOUNT: (NodeType.BANK_ACCOUNT, EdgeType.HAS_BANK_ACCOUNT),
    IdentifierType.TAX_ID: (NodeType.TAX_ID, EdgeType.HAS_TAX_ID),
}
PAYMENT_ROLE_EDGES: dict[str, EdgeType] = {
    "approver_id": EdgeType.APPROVED_PAYMENTS_TO,
    "creator_id": EdgeType.CREATED_PAYMENTS_TO,
}


class GraphConsistencyError(ValueError):
    """Resolution results disagree with the financial data the graph is built from."""


def node_key(node_type: NodeType, entity_id: str) -> str:
    return f"{node_type.value}:{entity_id}"


@dataclass(frozen=True)
class EdgeRecord:
    """Typed view of one edge, as returned by ``edges_of_type``."""

    source: str
    target: str
    edge_type: EdgeType
    confidence: float
    provenance: str
    source_refs: tuple[str, ...]
    attributes: dict[str, Any]


def _add_node(
    graph: nx.MultiDiGraph, node_type: NodeType, entity_id: str, **attributes: Any
) -> str:
    key = node_key(node_type, entity_id)
    graph.add_node(key, node_type=node_type, entity_id=entity_id, **attributes)
    return key


def _add_edge(
    graph: nx.MultiDiGraph,
    source: str,
    target: str,
    edge_type: EdgeType,
    *,
    confidence: float,
    provenance: str,
    source_refs: tuple[str, ...],
    **attributes: Any,
) -> None:
    for endpoint in (source, target):
        if endpoint not in graph:
            raise GraphConsistencyError(f"edge {edge_type.value} refers to unknown node {endpoint}")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(f"edge confidence must be between 0 and 1, got {confidence}")
    if not provenance or not source_refs:
        raise ValueError(f"edge {edge_type.value} needs provenance and source references")
    graph.add_edge(
        source,
        target,
        key=edge_type.value,
        edge_type=edge_type,
        confidence=confidence,
        provenance=provenance,
        source_refs=source_refs,
        **attributes,
    )


# --- Entities and identifiers ---------------------------------------------------------


def _add_vendors_and_identifiers(graph: nx.MultiDiGraph, vendors: pd.DataFrame) -> None:
    for row in vendors.sort_values("vendor_id").itertuples(index=False):
        vendor = _add_node(graph, NodeType.VENDOR, row.vendor_id, name=row.name)
        for identifier_type, (node_type, edge_type) in IDENTIFIER_EDGES.items():
            raw = getattr(row, identifier_type.value)
            value = normalize_identifier(raw)
            if value is None:
                continue
            key = node_key(node_type, value)
            if key not in graph:
                _add_node(graph, node_type, value, raw_values=[])
            if raw not in graph.nodes[key]["raw_values"]:
                graph.nodes[key]["raw_values"].append(raw)
            _add_edge(
                graph,
                vendor,
                key,
                edge_type,
                confidence=1.0,
                provenance=f"vendors.{identifier_type.value}",
                source_refs=(f"vendors/{row.vendor_id}",),
                raw_value=raw,
            )


def _add_employees(graph: nx.MultiDiGraph, employees: pd.DataFrame) -> None:
    for row in employees.sort_values("employee_id").itertuples(index=False):
        _add_node(
            graph, NodeType.EMPLOYEE, row.employee_id, name=row.name, department=row.department
        )


# --- Transaction relationships --------------------------------------------------------


def _add_payment_relationships(graph: nx.MultiDiGraph, payments: pd.DataFrame) -> None:
    paise = (payments["amount"] * 100).round().astype("int64")
    for role, edge_type in PAYMENT_ROLE_EDGES.items():
        frame = pd.DataFrame(
            {
                "employee_id": payments[role],
                "vendor_id": payments["vendor_id"],
                "payment_id": payments["payment_id"],
                "paise": paise,
            }
        ).sort_values(["employee_id", "vendor_id", "payment_id"])
        for (employee_id, vendor_id), rows in frame.groupby(
            ["employee_id", "vendor_id"], sort=True
        ):
            _add_edge(
                graph,
                node_key(NodeType.EMPLOYEE, str(employee_id)),
                node_key(NodeType.VENDOR, str(vendor_id)),
                edge_type,
                confidence=1.0,
                provenance=f"payments.{role}",
                source_refs=tuple(f"payments/{payment_id}" for payment_id in rows["payment_id"]),
                payment_count=len(rows),
                total_amount=Decimal(int(rows["paise"].sum())) / 100,
            )


# --- Resolution results ---------------------------------------------------------------


def _check_identifier_matches(graph: nx.MultiDiGraph, matches: VendorMatchResult) -> None:
    """Every identifier match must be visible as a shared identifier node."""
    for match in matches.identifier_matches:
        node_type, edge_type = IDENTIFIER_EDGES[match.identifier_type]
        identifier = node_key(node_type, match.identifier_value)
        for vendor_id in (match.vendor_id_a, match.vendor_id_b):
            vendor = node_key(NodeType.VENDOR, vendor_id)
            if not graph.has_edge(vendor, identifier, key=edge_type.value):
                raise GraphConsistencyError(
                    f"identifier match {match.identifier_type.value} {match.identifier_value} "
                    f"for vendor {vendor_id} is not supported by the vendor table"
                )


def _add_name_match(graph: nx.MultiDiGraph, match: NameMatch) -> None:
    source = node_key(NodeType.VENDOR, match.vendor_id_a)
    target = node_key(NodeType.VENDOR, match.vendor_id_b)
    _add_edge(
        graph,
        source,
        target,
        EdgeType.SIMILAR_NAME,
        confidence=match.confidence,
        provenance=NAME_MATCH_PROVENANCE,
        source_refs=(f"vendors/{match.vendor_id_a}", f"vendors/{match.vendor_id_b}"),
        status=match.status,
        requires_review=match.requires_review,
        similarity=match.similarity,
        corroborating_evidence=match.corroborating_evidence,
        conflicting_evidence=match.conflicting_evidence,
    )


# --- Public API -----------------------------------------------------------------------


def build_vendor_graph(
    tables: Mapping[str, pd.DataFrame], matches: VendorMatchResult
) -> nx.MultiDiGraph:
    """Build the graph from validated detector tables and resolution results.

    Raises:
        DatasetValidationError: if the tables fail validation (including ground truth or
            label columns being present).
        TypeError: if ``matches`` is not a ``VendorMatchResult``.
        GraphConsistencyError: if a match refers to an unknown vendor or an identifier
            link the vendor table does not support.
    """
    validate_detector_tables(tables).raise_if_invalid()
    if not isinstance(matches, VendorMatchResult):
        raise TypeError(f"matches must be a VendorMatchResult, got {type(matches).__name__}")

    graph = nx.MultiDiGraph(name="auditgraph-vendor-relationships")
    _add_vendors_and_identifiers(graph, tables["vendors"])
    _add_employees(graph, tables["employees"])
    _add_payment_relationships(graph, tables["payments"])
    _check_identifier_matches(graph, matches)
    for match in matches.name_matches:
        _add_name_match(graph, match)
    return graph


def nodes_of_type(graph: nx.MultiDiGraph, node_type: NodeType) -> list[str]:
    return sorted(node for node, data in graph.nodes(data=True) if data["node_type"] is node_type)


def edges_of_type(graph: nx.MultiDiGraph, edge_type: EdgeType) -> list[EdgeRecord]:
    standard = {"edge_type", "confidence", "provenance", "source_refs"}
    records = [
        EdgeRecord(
            source=source,
            target=target,
            edge_type=data["edge_type"],
            confidence=data["confidence"],
            provenance=data["provenance"],
            source_refs=data["source_refs"],
            attributes={k: v for k, v in data.items() if k not in standard},
        )
        for source, target, data in graph.edges(data=True)
        if data["edge_type"] is edge_type
    ]
    return sorted(records, key=lambda record: (record.source, record.target))
