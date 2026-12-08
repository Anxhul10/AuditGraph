import ast
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd
import pytest

from src.audit.models import Finding
from src.generate.entities import VENDOR_DTYPES
from src.generate.generator import GeneratedDataset, GeneratorConfig, generate_dataset
from src.graph import risk_analysis
from src.graph.builder import build_vendor_graph
from src.graph.matching import NameMatchStatus, find_vendor_matches
from src.graph.risk_analysis import (
    CONCENTRATION_MIN_SHARE,
    REVIEW_NOTE,
    RelationshipBasis,
    RelationshipRisk,
    RiskComponentType,
    RiskLevel,
    analyze_relationship_risk,
)
from src.ingestion.validation import detector_tables_from
from tests.unit.rule_fixtures import build_tables, invoice, payment

# --- The two synthetic relationship patterns ------------------------------------------

PATTERN_ONLY = {
    "vendor_count": 60,
    "employee_count": 15,
    "purchase_order_count": 400,
    "similar_name_related_count": 4,
    "similar_name_decoy_count": 3,
    "duplicate_invoice_count": 0,
    "benford_vendor_count": 0,
    "split_payment_count": 0,
    "invoice_exceeds_po_count": 0,
    "payment_differs_count": 0,
    "segregation_of_duties_count": 0,
    "shared_bank_account_group_count": 3,
    "vendor_outlier_count": 0,
}


@pytest.fixture(scope="module")
def generated() -> tuple[GeneratedDataset, tuple[RelationshipRisk, ...]]:
    dataset = generate_dataset(GeneratorConfig(seed=101, **PATTERN_ONLY))
    tables = detector_tables_from(dataset.financial)
    graph = build_vendor_graph(tables, find_vendor_matches(tables["vendors"], tables["payments"]))
    return dataset, analyze_relationship_risk(graph)


def pattern_parameters(dataset: GeneratedDataset, anomaly_type: str) -> dict[str, Any]:
    (metadata,) = [
        m for m in dataset.evaluation.scenario_metadata if m.anomaly_type == anomaly_type
    ]
    return metadata.parameters


def by_vendors(risks: tuple[RelationshipRisk, ...]) -> dict[frozenset[str], RelationshipRisk]:
    return {frozenset(r.vendor_ids): r for r in risks}


def test_each_shared_account_group_is_one_high_risk_relationship(generated: Any) -> None:
    dataset, risks = generated
    groups = pattern_parameters(dataset, "shared_bank_account")["groups"]
    found = by_vendors(risks)

    for group in groups.values():
        risk = found[frozenset(group["vendor_ids"])]
        assert risk.basis is RelationshipBasis.SHARED_BANK_ACCOUNT
        assert risk.relationship_id == f"shared_bank_account:{group['bank_account']}"
        shared = risk.component(RiskComponentType.SHARED_BANK_ACCOUNT)
        approver = risk.component(RiskComponentType.COMMON_APPROVER)
        concentration = risk.component(RiskComponentType.RELATIONSHIP_CONCENTRATION)
        assert shared is not None and shared.contributes and shared.score == 1.0
        assert "names are unrelated" in shared.explanation
        assert approver is not None and approver.contributes
        assert approver.details["approver_ids"] == (group["common_approver_id"],)
        assert concentration is not None and concentration.score == 1.0
        assert risk.risk_level is RiskLevel.HIGH


def test_corroborated_look_alikes_are_similar_name_relationships(generated: Any) -> None:
    dataset, risks = generated
    pairs = pattern_parameters(dataset, "similar_vendor_name")["pairs"]
    found = by_vendors(risks)

    for pair in pairs.values():
        risk = found[frozenset((pair["original_vendor_id"], pair["lookalike_vendor_id"]))]
        component = risk.component(RiskComponentType.CORROBORATED_NAME_SIMILARITY)
        assert risk.basis is RelationshipBasis.SIMILAR_NAME
        assert component is not None and component.contributes
        if pair["corroboration"] == "shared_tax_id":
            assert component.details["status"] is NameMatchStatus.CORROBORATED
            assert "same tax_id" in component.explanation
        else:
            assert component.details["status"] is NameMatchStatus.MIXED
            assert "identical payment amounts" in component.explanation
            assert "Contradicted by: different tax_id" in component.explanation


def test_decoys_and_unrelated_vendors_produce_no_relationships(generated: Any) -> None:
    dataset, risks = generated
    groups = pattern_parameters(dataset, "shared_bank_account")["groups"]
    similar = pattern_parameters(dataset, "similar_vendor_name")
    expected = {frozenset(g["vendor_ids"]) for g in groups.values()} | {
        frozenset((p["original_vendor_id"], p["lookalike_vendor_id"]))
        for p in similar["pairs"].values()
    }
    decoys = {
        frozenset((c["original_vendor_id"], c["decoy_vendor_id"]))
        for c in similar["negative_controls"]
    }

    assert set(by_vendors(risks)) == expected
    assert not set(by_vendors(risks)) & decoys


def test_every_component_preserves_provenance_and_real_source_records(generated: Any) -> None:
    dataset, risks = generated
    known = {f"vendors/{v}" for v in dataset.financial.vendors["vendor_id"]} | {
        f"payments/{p}" for p in dataset.financial.payments["payment_id"]
    }

    for risk in risks:
        assert risk.note == REVIEW_NOTE
        for component in risk.components:
            assert component.provenance
            assert component.source_refs
            assert set(component.source_refs) <= known, component.component


def test_explanations_never_claim_fraud(generated: Any) -> None:
    _, risks = generated

    for risk in risks:
        for component in risk.components:
            assert "fraud" not in component.explanation.lower()
        assert "not a determination of fraud" in risk.note


# --- Hand-built graphs ----------------------------------------------------------------


def graph_from(
    vendor_rows: list[tuple[str, str, str, str | None]],
    payment_rows: list[tuple[str, str, float, str]],
) -> nx.MultiDiGraph:
    """payment_rows: (payment_id, vendor_id, amount, approver_id)."""
    invoices = [invoice(f"INV-{p}", f"N-{p}", vendor_id=v, amount=a) for p, v, a, _ in payment_rows]
    payments = [
        payment(
            p,
            f"INV-{p}",
            vendor_id=v,
            amount=a,
            approver_id=e,
            creator_id="E000003",
            paid_at=datetime(2025, 6, 2, 10) + timedelta(days=n),
        )
        for n, (p, v, a, e) in enumerate(payment_rows)
    ]
    tables = build_tables(invoices, payments)
    tables["vendors"] = pd.DataFrame(vendor_rows, columns=list(VENDOR_DTYPES)).astype(VENDOR_DTYPES)
    return build_vendor_graph(tables, find_vendor_matches(tables["vendors"], tables["payments"]))


CHAIN_VENDORS = [
    ("V000001", "Apex Steel Pvt Ltd", "111", "TIN-1"),
    ("V000002", "Zenith Logistics LLP", "111", "TIN-2"),
    ("V000003", "ZENITH LOGISTICS L.L.P.", "333", "TIN-2"),
]


def test_connected_vendors_are_not_merged_into_one_relationship() -> None:
    """V1 shares an account with V2; V2 resembles V3. V1 and V3 are never grouped."""
    graph = graph_from(
        CHAIN_VENDORS,
        [("P1", "V000001", 100.0, "E000001"), ("P2", "V000003", 200.0, "E000002")],
    )

    risks = analyze_relationship_risk(graph)

    assert sorted(r.relationship_id for r in risks) == [
        "shared_bank_account:111",
        "similar_name:V000002|V000003",
    ]
    assert all({"V000001", "V000003"} - set(r.vendor_ids) for r in risks)
    assert nx.is_weakly_connected(
        graph.subgraph(["vendor:V000001", "vendor:V000002", "vendor:V000003", "bank_account:111"])
    )


def test_similar_names_on_a_shared_account_are_described_as_possible_duplicates() -> None:
    graph = graph_from(
        [("V000001", "Apex Steel", "111", None), ("V000002", "Apex Steel.", "111", None)], []
    )

    (shared, *_) = [
        r
        for r in analyze_relationship_risk(graph)
        if r.basis is RelationshipBasis.SHARED_BANK_ACCOUNT
    ]

    assert "may be one supplier recorded more than once" in shared.components[0].explanation


def test_shared_approver_with_a_small_payment_share_does_not_contribute() -> None:
    rows = [
        ("P1", "V000001", 100.0, "E000001"),
        ("P2", "V000001", 100.0, "E000002"),
        ("P3", "V000001", 100.0, "E000002"),
        ("P4", "V000002", 100.0, "E000001"),
        ("P5", "V000002", 100.0, "E000003"),
        ("P6", "V000002", 100.0, "E000003"),
    ]
    graph = graph_from(
        [("V000001", "Apex Steel", "111", None), ("V000002", "Zenith Tools", "111", None)], rows
    )

    (risk,) = analyze_relationship_risk(graph)

    approver = risk.component(RiskComponentType.COMMON_APPROVER)
    concentration = risk.component(RiskComponentType.RELATIONSHIP_CONCENTRATION)
    assert approver is not None and approver.score == pytest.approx(2 / 6, abs=1e-4)
    assert not approver.contributes
    assert "below the 50% level" in approver.explanation
    assert concentration is not None and not concentration.contributes
    assert concentration.score < CONCENTRATION_MIN_SHARE
    assert risk.risk_level is RiskLevel.LOW
    assert [c.component for c in risk.contributing_components] == [
        RiskComponentType.SHARED_BANK_ACCOUNT
    ]


def test_concentration_needs_enough_payments() -> None:
    rows = [("P1", "V000001", 100.0, "E000001"), ("P2", "V000002", 100.0, "E000001")]
    graph = graph_from(
        [("V000001", "Apex Steel", "111", None), ("V000002", "Zenith Tools", "111", None)], rows
    )

    (risk,) = analyze_relationship_risk(graph)

    assert risk.component(RiskComponentType.RELATIONSHIP_CONCENTRATION) is None
    assert risk.component(RiskComponentType.COMMON_APPROVER) is not None


def test_relationship_without_payments_has_only_the_identifier_component() -> None:
    graph = graph_from(
        [("V000001", "Apex Steel", "111", None), ("V000002", "Zenith Tools", "111", None)], []
    )

    (risk,) = analyze_relationship_risk(graph)

    assert [c.component for c in risk.components] == [RiskComponentType.SHARED_BANK_ACCOUNT]


def finding_for(vendor_id: str, finding_id: str = "F-test-1") -> Finding:
    return Finding.model_validate(
        {
            "finding_id": finding_id,
            "rule_id": "duplicate_invoices",
            "dataset_id": "test-dataset",
            "severity": "medium",
            "risk_score": 0.6,
            "title": "Test finding",
            "description": "Concern raised for review.",
            "entities": [{"entity_type": "vendor", "entity_id": vendor_id}],
            "evidence": [
                {
                    "evidence_id": "E-1",
                    "source_table": "vendors",
                    "source_record_id": vendor_id,
                    "fields": [{"field": "name", "value": "x"}],
                    "explanation": "Vendor record.",
                }
            ],
        }
    )


def test_findings_naming_a_vendor_become_a_supporting_component() -> None:
    graph = graph_from(CHAIN_VENDORS, [])

    risks = {
        r.relationship_id: r for r in analyze_relationship_risk(graph, [finding_for("V000001")])
    }

    supporting = risks["shared_bank_account:111"].component(RiskComponentType.SUPPORTING_FINDINGS)
    assert supporting is not None and supporting.contributes
    assert supporting.source_refs == ("findings/F-test-1",)
    assert supporting.provenance == ("audit.engine",)
    assert supporting.details["rule_ids"] == ("duplicate_invoices",)
    assert supporting.details["vendors_with_findings_share"] == pytest.approx(1 / 3, abs=1e-4)
    assert "33% of all vendors" in supporting.explanation
    other = risks["similar_name:V000002|V000003"]
    assert other.component(RiskComponentType.SUPPORTING_FINDINGS) is None


def test_name_matches_needing_review_or_conflicting_are_not_relationships() -> None:
    graph = graph_from(
        [
            ("V000001", "Lotus Agro Traders", "111", "TIN-1"),
            ("V000002", "Lotus Agro Trader", "222", "TIN-2"),
            ("V000003", "Zenith Tools", "333", None),
        ],
        [],
    )

    assert analyze_relationship_risk(graph) == ()


def test_results_are_ordered_by_contributing_components() -> None:
    rows = [
        ("P1", "V000001", 100.0, "E000001"),
        ("P2", "V000002", 100.0, "E000001"),
        ("P3", "V000002", 50.0, "E000001"),
    ]
    graph = graph_from(CHAIN_VENDORS, rows)

    risks = analyze_relationship_risk(graph)

    counts = [len(r.contributing_components) for r in risks]
    assert counts == sorted(counts, reverse=True)
    assert risks[0].relationship_id == "shared_bank_account:111"


@pytest.mark.parametrize(
    ("graph", "findings", "message"),
    [
        (nx.Graph(), (), "MultiDiGraph"),
        (nx.MultiDiGraph(), ({"finding_id": "x"},), "Finding objects"),
    ],
)
def test_invalid_input_is_rejected(graph: Any, findings: Any, message: str) -> None:
    with pytest.raises(TypeError, match=message):
        analyze_relationship_risk(graph, findings)


def test_empty_graph_has_no_relationships() -> None:
    assert analyze_relationship_risk(nx.MultiDiGraph()) == ()


def test_risk_module_depends_on_no_generator_or_evaluation_code() -> None:
    tree = ast.parse(Path(risk_analysis.__file__).read_text(encoding="utf-8"))
    imported = {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module
    } | {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }

    assert not {name for name in imported if name.startswith(("src.generate", "src.evaluation"))}


def test_two_contributing_components_give_medium_risk() -> None:
    rows = [("P1", "V000001", 100.0, "E000001"), ("P2", "V000002", 100.0, "E000001")]
    graph = graph_from(
        [("V000001", "Apex Steel", "111", None), ("V000002", "Zenith Tools", "111", None)], rows
    )

    (risk,) = analyze_relationship_risk(graph)

    assert [c.component for c in risk.contributing_components] == [
        RiskComponentType.SHARED_BANK_ACCOUNT,
        RiskComponentType.COMMON_APPROVER,
    ]
    assert risk.risk_level is RiskLevel.MEDIUM


def test_findings_also_support_similar_name_relationships() -> None:
    graph = graph_from(CHAIN_VENDORS, [])

    risks = {
        r.relationship_id: r
        for r in analyze_relationship_risk(graph, [finding_for("V000003", "F-test-3")])
    }

    supporting = risks["similar_name:V000002|V000003"].component(
        RiskComponentType.SUPPORTING_FINDINGS
    )
    assert supporting is not None and supporting.source_refs == ("findings/F-test-3",)
    assert risks["shared_bank_account:111"].component(RiskComponentType.SUPPORTING_FINDINGS) is None
