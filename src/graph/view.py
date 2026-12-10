"""A bounded, display-ready view of vendor relationships for the API.

Everything shown comes from the graph builder and the relationship risk analysis; the
view only selects and labels it, so a client never has to infer a relationship:

* **Nodes** - vendors that take part in a relationship (a shared bank account or a
  similar-name match of any status), the shared bank-account nodes, and employees the
  risk analysis names as a common approver of a relationship.
* **Edges** - ``has_bank_account`` (exact, from the vendor table), ``similar_name``
  (fuzzy, with its resolution status, similarity and evidence) and
  ``approved_payments_to`` for those common approvers (exact, from payments).
* **Relationships** - each risk assessment with its components and explanations.

Bank-account and tax-ID values are masked (``src.graph.masking``). Connected vendors
are not labelled as anything but connected: relationships are prompts for review.
"""

from collections.abc import Mapping
from decimal import Decimal
from typing import Final, Literal

import networkx as nx
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.graph.builder import EdgeType, NodeType, build_vendor_graph, edges_of_type, node_key
from src.graph.masking import IdentifierMask
from src.graph.matching import IdentifierType, find_vendor_matches
from src.graph.risk_analysis import (
    RelationshipRisk,
    RiskComponentType,
    analyze_relationship_risk,
)

MAX_RELATIONSHIPS: Final = 100
MAX_SOURCE_REFS: Final = 20
VIEW_NOTE: Final = (
    "Connections are prompts for human review. A shared identifier, approver or similar "
    "name is not in itself evidence of wrongdoing."
)


class _View(BaseModel):
    model_config = ConfigDict(frozen=True)


class GraphNode(_View):
    id: str
    node_type: Literal["vendor", "employee", "bank_account"]
    entity_id: str
    label: str
    department: str | None = None


class GraphEdge(_View):
    id: str
    source: str
    target: str
    edge_type: Literal["has_bank_account", "similar_name", "approved_payments_to"]
    match: Literal["exact", "fuzzy"]
    confidence: float
    provenance: str
    source_refs: tuple[str, ...]
    source_ref_count: int
    status: str | None = None
    similarity: float | None = None
    corroborating_evidence: tuple[str, ...] = ()
    conflicting_evidence: tuple[str, ...] = ()
    payment_count: int | None = None
    total_amount: str | None = None


class RelationshipComponent(_View):
    component: str
    score: float
    contributes: bool
    explanation: str


class RelationshipSummary(_View):
    relationship_id: str
    basis: str
    vendor_ids: tuple[str, ...]
    vendor_names: tuple[str | None, ...]
    risk_level: str
    components: tuple[RelationshipComponent, ...]


class VendorRelationshipView(_View):
    dataset_id: str
    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...]
    relationships: tuple[RelationshipSummary, ...]
    relationships_total: int
    truncated: bool
    note: str = VIEW_NOTE


def _refs(refs: tuple[str, ...]) -> tuple[tuple[str, ...], int]:
    return refs[:MAX_SOURCE_REFS], len(refs)


def build_relationship_view(
    dataset_id: str, tables: Mapping[str, pd.DataFrame]
) -> VendorRelationshipView:
    graph = build_vendor_graph(tables, find_vendor_matches(tables["vendors"], tables["payments"]))
    mask = IdentifierMask(dataset_id, tables["vendors"].to_dict("records"))
    risks = analyze_relationship_risk(graph)
    shown = risks[:MAX_RELATIONSHIPS]

    vendor_ids: set[str] = {v for risk in shown for v in risk.vendor_ids}
    similar = edges_of_type(graph, EdgeType.SIMILAR_NAME)
    for edge in similar:
        vendor_ids.update(graph.nodes[n]["entity_id"] for n in (edge.source, edge.target))
    approvers: dict[str, set[str]] = {}
    for risk in shown:
        component = risk.component(RiskComponentType.COMMON_APPROVER)
        if component is not None:
            for employee_id in component.details["approver_ids"]:
                approvers.setdefault(employee_id, set()).update(risk.vendor_ids)

    nodes: dict[str, GraphNode] = {}
    edges: list[GraphEdge] = []
    for vendor_id in sorted(vendor_ids):
        key = node_key(NodeType.VENDOR, vendor_id)
        nodes[key] = GraphNode(
            id=key,
            node_type="vendor",
            entity_id=vendor_id,
            label=graph.nodes[key].get("name") or vendor_id,
        )
    _add_shared_accounts(graph, mask, nodes, edges)
    for edge in similar:
        refs, count = _refs(edge.source_refs)
        edges.append(
            GraphEdge(
                id=f"{edge.source}->{edge.target}:similar_name",
                source=edge.source,
                target=edge.target,
                edge_type="similar_name",
                match="fuzzy",
                confidence=edge.confidence,
                provenance=edge.provenance,
                source_refs=refs,
                source_ref_count=count,
                status=edge.attributes["status"].value,
                similarity=edge.attributes["similarity"],
                corroborating_evidence=tuple(
                    mask.redact(text) for text in edge.attributes["corroborating_evidence"]
                ),
                conflicting_evidence=tuple(
                    mask.redact(text) for text in edge.attributes["conflicting_evidence"]
                ),
            )
        )
    for employee_id in sorted(approvers):
        employee = node_key(NodeType.EMPLOYEE, employee_id)
        nodes[employee] = GraphNode(
            id=employee,
            node_type="employee",
            entity_id=employee_id,
            label=employee_id,
            department=graph.nodes[employee].get("department"),
        )
        for vendor_id in sorted(approvers[employee_id]):
            vendor = node_key(NodeType.VENDOR, vendor_id)
            data = graph.edges[employee, vendor, EdgeType.APPROVED_PAYMENTS_TO.value]
            refs, count = _refs(data["source_refs"])
            edges.append(
                GraphEdge(
                    id=f"{employee}->{vendor}:approved_payments_to",
                    source=employee,
                    target=vendor,
                    edge_type="approved_payments_to",
                    match="exact",
                    confidence=data["confidence"],
                    provenance=data["provenance"],
                    source_refs=refs,
                    source_ref_count=count,
                    payment_count=data["payment_count"],
                    total_amount=str(Decimal(data["total_amount"]).quantize(Decimal("0.01"))),
                )
            )

    return VendorRelationshipView(
        dataset_id=dataset_id,
        nodes=tuple(nodes[key] for key in sorted(nodes)),
        edges=tuple(sorted(edges, key=lambda e: e.id)),
        relationships=tuple(_summary(risk, mask) for risk in shown),
        relationships_total=len(risks),
        truncated=len(risks) > len(shown),
    )


def _add_shared_accounts(
    graph: nx.MultiDiGraph,
    mask: IdentifierMask,
    nodes: dict[str, GraphNode],
    edges: list[GraphEdge],
) -> None:
    for account in sorted(
        n for n, d in graph.nodes(data=True) if d["node_type"] is NodeType.BANK_ACCOUNT
    ):
        owners = sorted(
            source
            for source, _, key in graph.in_edges(account, keys=True)
            if key == EdgeType.HAS_BANK_ACCOUNT
        )
        if len(owners) < 2:
            continue
        normalized = graph.nodes[account]["entity_id"]
        reference = mask.reference(IdentifierType.BANK_ACCOUNT, normalized)
        nodes[reference] = GraphNode(
            id=reference,
            node_type="bank_account",
            entity_id=reference,
            label=f"Bank account ending {normalized[-4:]}",
        )
        for owner in owners:
            nodes.setdefault(
                owner,
                GraphNode(
                    id=owner,
                    node_type="vendor",
                    entity_id=graph.nodes[owner]["entity_id"],
                    label=graph.nodes[owner].get("name") or graph.nodes[owner]["entity_id"],
                ),
            )
            data = graph.edges[owner, account, EdgeType.HAS_BANK_ACCOUNT.value]
            refs, count = _refs(data["source_refs"])
            edges.append(
                GraphEdge(
                    id=f"{owner}->{reference}:has_bank_account",
                    source=owner,
                    target=reference,
                    edge_type="has_bank_account",
                    match="exact",
                    confidence=data["confidence"],
                    provenance=data["provenance"],
                    source_refs=refs,
                    source_ref_count=count,
                )
            )


def _summary(risk: RelationshipRisk, mask: IdentifierMask) -> RelationshipSummary:
    return RelationshipSummary(
        relationship_id=mask.redact(risk.relationship_id),
        basis=risk.basis.value,
        vendor_ids=risk.vendor_ids,
        vendor_names=risk.vendor_names,
        risk_level=risk.risk_level.value,
        components=tuple(
            RelationshipComponent(
                component=c.component.value,
                score=c.score,
                contributes=c.contributes,
                explanation=mask.redact(c.explanation),
            )
            for c in risk.components
        ),
    )
