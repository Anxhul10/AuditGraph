"""Explainable vendor-relationship risk indicators from the vendor graph.

Unit of analysis - a *relationship*, never a connected component:

* ``shared_bank_account``: one bank-account node with two or more vendors;
* ``similar_name``: one ``similar_name`` edge whose match is ``corroborated`` or ``mixed``.

A vendor in two relationships appears in two separate assessments; relationships are
never chained together (A~B and B~C stay two pairs). Being connected in the graph is not
itself an indicator, and no assessment calls anything fraudulent: every result is an
indicator for human review.

Each assessment lists separate components, each with a 0-1 ``score``, a ``contributes``
flag, an explanation, provenance and supporting source references:

* ``shared_bank_account`` - score 1.0 (exact identifier); notes whether names differ.
* ``common_approver`` - share of the relationship's payments approved by employees who
  approved payments to *every* vendor in it. Approvers usually serve many vendors, so a
  shared approver alone is common; it contributes only from ``COMMON_APPROVER_MIN_SHARE``.
* ``relationship_concentration`` - share of the relationship's payments approved by its
  single most frequent approver; needs ``MIN_PAYMENTS_FOR_CONCENTRATION`` payments and
  contributes from ``CONCENTRATION_MIN_SHARE``.
* ``corroborated_name_similarity`` - the name match's confidence, status and evidence.
* ``supporting_findings`` - deterministic audit findings that name any of the vendors.

``risk_level`` counts contributing components (1 low, 2 medium, 3+ high). Ground truth is
never read.
"""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import networkx as nx

from src.audit.models import EntityType, Finding
from src.graph.builder import EdgeType, NodeType, edges_of_type, nodes_of_type
from src.graph.matching import DISSIMILAR_NAME_SCORE, NameMatchStatus, name_similarity

COMMON_APPROVER_MIN_SHARE = 0.5
CONCENTRATION_MIN_SHARE = 0.8
MIN_PAYMENTS_FOR_CONCENTRATION = 3
RELATIONSHIP_NAME_STATUSES = frozenset({NameMatchStatus.CORROBORATED, NameMatchStatus.MIXED})
FINDINGS_PROVENANCE = "audit.engine"
REVIEW_NOTE = (
    "Risk indicators for human review. They describe relationships in the data; they are "
    "not a determination of fraud or wrongdoing."
)


class RelationshipBasis(StrEnum):
    SHARED_BANK_ACCOUNT = "shared_bank_account"
    SIMILAR_NAME = "similar_name"


class RiskComponentType(StrEnum):
    SHARED_BANK_ACCOUNT = "shared_bank_account"
    COMMON_APPROVER = "common_approver"
    RELATIONSHIP_CONCENTRATION = "relationship_concentration"
    CORROBORATED_NAME_SIMILARITY = "corroborated_name_similarity"
    SUPPORTING_FINDINGS = "supporting_findings"


class RiskLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass(frozen=True)
class RiskComponent:
    component: RiskComponentType
    score: float
    contributes: bool
    explanation: str
    provenance: tuple[str, ...]
    source_refs: tuple[str, ...]
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RelationshipRisk:
    relationship_id: str
    basis: RelationshipBasis
    vendor_ids: tuple[str, ...]
    vendor_names: tuple[str | None, ...]
    components: tuple[RiskComponent, ...]
    note: str = REVIEW_NOTE

    @property
    def contributing_components(self) -> tuple[RiskComponent, ...]:
        return tuple(component for component in self.components if component.contributes)

    @property
    def risk_level(self) -> RiskLevel:
        count = len(self.contributing_components)
        if count >= 3:
            return RiskLevel.HIGH
        if count == 2:
            return RiskLevel.MEDIUM
        return RiskLevel.LOW

    def component(self, component_type: RiskComponentType) -> RiskComponent | None:
        for component in self.components:
            if component.component is component_type:
                return component
        return None


@dataclass(frozen=True)
class _Approvals:
    """Payments approved per (employee, vendor): count and payment references."""

    counts: dict[tuple[str, str], int]
    refs: dict[tuple[str, str], tuple[str, ...]]
    vendors_per_employee: dict[str, int]


def _approvals(graph: nx.MultiDiGraph) -> _Approvals:
    counts: dict[tuple[str, str], int] = {}
    refs: dict[tuple[str, str], tuple[str, ...]] = {}
    vendors_per_employee: dict[str, int] = defaultdict(int)
    for edge in edges_of_type(graph, EdgeType.APPROVED_PAYMENTS_TO):
        employee, vendor = (
            graph.nodes[edge.source]["entity_id"],
            graph.nodes[edge.target]["entity_id"],
        )
        counts[(employee, vendor)] = int(edge.attributes["payment_count"])
        refs[(employee, vendor)] = edge.source_refs
        vendors_per_employee[employee] += 1
    return _Approvals(counts, refs, dict(vendors_per_employee))


# --- Components -----------------------------------------------------------------------


def _threshold_note(score: float, threshold: float) -> str:
    if score >= threshold:
        return ""
    return f" At {score:.0%} this is below the {threshold:.0%} level at which it counts."


def _approval_components(vendor_ids: tuple[str, ...], approvals: _Approvals) -> list[RiskComponent]:
    per_employee: dict[str, int] = defaultdict(int)
    approvers_of: dict[str, set[str]] = defaultdict(set)
    for (employee, vendor), count in approvals.counts.items():
        if vendor in vendor_ids:
            per_employee[employee] += count
            approvers_of[vendor].add(employee)
    total = sum(per_employee.values())
    if total == 0:
        return []

    components = []
    common = sorted(set.intersection(*(approvers_of[v] for v in vendor_ids)))
    if common:
        share = sum(per_employee[e] for e in common) / total
        refs = tuple(
            ref for e in common for v in vendor_ids for ref in approvals.refs.get((e, v), ())
        )
        context = ", ".join(
            f"{e} approves payments to {approvals.vendors_per_employee[e]} vendors" for e in common
        )
        components.append(
            RiskComponent(
                component=RiskComponentType.COMMON_APPROVER,
                score=round(share, 4),
                contributes=share >= COMMON_APPROVER_MIN_SHARE,
                explanation=(
                    f"{', '.join(common)} approved payments to every vendor here, covering "
                    f"{share:.0%} of their {total} payments ({context}). A shared approver is "
                    "common on its own; it matters when that person handles most of the "
                    "related vendors' payments." + _threshold_note(share, COMMON_APPROVER_MIN_SHARE)
                ),
                provenance=("payments.approver_id",),
                source_refs=refs,
                details={"approver_ids": tuple(common), "payment_share": round(share, 4)},
            )
        )

    if total >= MIN_PAYMENTS_FOR_CONCENTRATION:
        top_employee = max(sorted(per_employee), key=lambda e: per_employee[e])
        share = per_employee[top_employee] / total
        components.append(
            RiskComponent(
                component=RiskComponentType.RELATIONSHIP_CONCENTRATION,
                score=round(share, 4),
                contributes=share >= CONCENTRATION_MIN_SHARE,
                explanation=(
                    f"{top_employee} approved {per_employee[top_employee]} of the {total} "
                    f"payments to these vendors ({share:.0%}). One person approving most "
                    "payments to related vendors reduces independent oversight."
                    + _threshold_note(share, CONCENTRATION_MIN_SHARE)
                ),
                provenance=("payments.approver_id",),
                source_refs=tuple(
                    ref for v in vendor_ids for ref in approvals.refs.get((top_employee, v), ())
                ),
                details={"approver_id": top_employee, "payment_count": total},
            )
        )
    return components


def _vendors_named_in_findings(findings: tuple[Finding, ...]) -> set[str]:
    return {
        entity.entity_id
        for finding in findings
        for entity in finding.entities
        if entity.entity_type is EntityType.VENDOR
    }


def _findings_component(
    vendor_ids: tuple[str, ...], findings: tuple[Finding, ...], base_rate: float
) -> RiskComponent | None:
    related = [
        finding
        for finding in findings
        if any(
            entity.entity_type is EntityType.VENDOR and entity.entity_id in vendor_ids
            for entity in finding.entities
        )
    ]
    if not related:
        return None
    rules = sorted({finding.rule_id for finding in related})
    return RiskComponent(
        component=RiskComponentType.SUPPORTING_FINDINGS,
        score=1.0,
        contributes=True,
        explanation=(
            f"{len(related)} audit finding(s) from rule(s) {', '.join(rules)} name these "
            f"vendors, giving independent reasons to review them. For context, "
            f"{base_rate:.0%} of all vendors are named in at least one finding."
        ),
        provenance=(FINDINGS_PROVENANCE,),
        source_refs=tuple(f"findings/{finding.finding_id}" for finding in related),
        details={
            "finding_ids": tuple(f.finding_id for f in related),
            "rule_ids": tuple(rules),
            "vendors_with_findings_share": round(base_rate, 4),
        },
    )


# --- Relationships --------------------------------------------------------------------


def _vendor(graph: nx.MultiDiGraph, node: str) -> tuple[str, str | None]:
    data = graph.nodes[node]
    return data["entity_id"], data.get("name")


def _shared_account_relationships(
    graph: nx.MultiDiGraph, approvals: _Approvals, findings: tuple[Finding, ...], base_rate: float
) -> list[RelationshipRisk]:
    relationships = []
    for account in nodes_of_type(graph, NodeType.BANK_ACCOUNT):
        owners = sorted(
            source
            for source, _, key in graph.in_edges(account, keys=True)
            if key == EdgeType.HAS_BANK_ACCOUNT.value
        )
        if len(owners) < 2:
            continue
        vendors = [_vendor(graph, owner) for owner in owners]
        vendor_ids = tuple(v for v, _ in vendors)
        names = tuple(n for _, n in vendors)
        edges = [graph.edges[owner, account, EdgeType.HAS_BANK_ACCOUNT.value] for owner in owners]
        lowest_similarity = min(
            name_similarity(a, b) for i, a in enumerate(names) for b in names[i + 1 :]
        )
        name_note = (
            "Their names are unrelated, so this is not a simple duplicate record."
            if lowest_similarity < DISSIMILAR_NAME_SCORE
            else "Their names are similar; this may be one supplier recorded more than once."
        )
        components = [
            RiskComponent(
                component=RiskComponentType.SHARED_BANK_ACCOUNT,
                score=1.0,
                contributes=True,
                explanation=(
                    f"{len(vendor_ids)} vendors ({', '.join(vendor_ids)}) are paid into the "
                    f"same bank account {graph.nodes[account]['entity_id']}. {name_note}"
                ),
                provenance=tuple(sorted({edge["provenance"] for edge in edges})),
                source_refs=tuple(ref for edge in edges for ref in edge["source_refs"]),
                details={
                    "bank_account": graph.nodes[account]["entity_id"],
                    "raw_values": tuple(graph.nodes[account]["raw_values"]),
                    "lowest_name_similarity": round(lowest_similarity, 1),
                },
            ),
            *_approval_components(vendor_ids, approvals),
        ]
        if (findings_component := _findings_component(vendor_ids, findings, base_rate)) is not None:
            components.append(findings_component)
        relationships.append(
            RelationshipRisk(
                relationship_id=f"shared_bank_account:{graph.nodes[account]['entity_id']}",
                basis=RelationshipBasis.SHARED_BANK_ACCOUNT,
                vendor_ids=vendor_ids,
                vendor_names=names,
                components=tuple(components),
            )
        )
    return relationships


def _similar_name_relationships(
    graph: nx.MultiDiGraph, approvals: _Approvals, findings: tuple[Finding, ...], base_rate: float
) -> list[RelationshipRisk]:
    relationships = []
    for edge in edges_of_type(graph, EdgeType.SIMILAR_NAME):
        status = edge.attributes["status"]
        if status not in RELATIONSHIP_NAME_STATUSES:
            continue
        (id_a, name_a), (id_b, name_b) = _vendor(graph, edge.source), _vendor(graph, edge.target)
        vendor_ids = (id_a, id_b)
        corroborating = edge.attributes["corroborating_evidence"]
        conflicting = edge.attributes["conflicting_evidence"]
        explanation = (
            f"{name_a!r} and {name_b!r} have similar names (similarity "
            f"{edge.attributes['similarity']:.1f}) supported by: {'; '.join(corroborating)}."
        )
        if conflicting:
            explanation += f" Contradicted by: {'; '.join(conflicting)}."
        components = [
            RiskComponent(
                component=RiskComponentType.CORROBORATED_NAME_SIMILARITY,
                score=edge.confidence,
                contributes=True,
                explanation=explanation,
                provenance=(edge.provenance,),
                source_refs=edge.source_refs,
                details={
                    "status": status,
                    "similarity": edge.attributes["similarity"],
                    "corroborating_evidence": corroborating,
                    "conflicting_evidence": conflicting,
                },
            ),
            *_approval_components(vendor_ids, approvals),
        ]
        if (findings_component := _findings_component(vendor_ids, findings, base_rate)) is not None:
            components.append(findings_component)
        relationships.append(
            RelationshipRisk(
                relationship_id=f"similar_name:{id_a}|{id_b}",
                basis=RelationshipBasis.SIMILAR_NAME,
                vendor_ids=vendor_ids,
                vendor_names=(name_a, name_b),
                components=tuple(components),
            )
        )
    return relationships


def analyze_relationship_risk(
    graph: nx.MultiDiGraph, findings: Iterable[Finding] = ()
) -> tuple[RelationshipRisk, ...]:
    """Risk indicators for every shared-account and corroborated similar-name relationship.

    Results are ordered by number of contributing components (most first), then ID.

    Raises:
        TypeError: if ``graph`` is not a ``networkx.MultiDiGraph`` or a finding is not a
            ``Finding``.
    """
    if not isinstance(graph, nx.MultiDiGraph):
        raise TypeError(f"graph must be a networkx.MultiDiGraph, got {type(graph).__name__}")
    finding_list = tuple(findings)
    for finding in finding_list:
        if not isinstance(finding, Finding):
            raise TypeError(f"findings must be Finding objects, got {type(finding).__name__}")
    approvals = _approvals(graph)
    vendors = nodes_of_type(graph, NodeType.VENDOR)
    named = _vendors_named_in_findings(finding_list)
    base_rate = (
        len(named & {graph.nodes[v]["entity_id"] for v in vendors}) / len(vendors)
        if vendors
        else 0.0
    )
    relationships = _shared_account_relationships(
        graph, approvals, finding_list, base_rate
    ) + _similar_name_relationships(graph, approvals, finding_list, base_rate)
    return tuple(
        sorted(
            relationships,
            key=lambda r: (-len(r.contributing_components), r.relationship_id),
        )
    )
