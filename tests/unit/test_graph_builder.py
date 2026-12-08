import ast
import dataclasses
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.generate.entities import VENDOR_DTYPES
from src.graph import builder
from src.graph.builder import (
    NAME_MATCH_PROVENANCE,
    EdgeType,
    GraphConsistencyError,
    NodeType,
    build_vendor_graph,
    edges_of_type,
    node_key,
    nodes_of_type,
)
from src.graph.matching import (
    IdentifierMatch,
    IdentifierType,
    NameMatch,
    NameMatchStatus,
    VendorMatchResult,
    find_vendor_matches,
)
from src.ingestion.validation import DatasetValidationError
from tests.unit.rule_fixtures import build_tables, invoice, payment

Tables = dict[str, pd.DataFrame]


def vendors_frame(rows: list[tuple[str, str, str, str | None]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=list(VENDOR_DTYPES)).astype(VENDOR_DTYPES)


def tables_with(vendor_rows: list[tuple[str, str, str, str | None]]) -> Tables:
    """Fixture tables whose vendor table is replaced; vendor IDs V000001-V000003 only."""
    invoices = [
        invoice("INV1", "N-1", vendor_id="V000001", amount=1_000.0),
        invoice("INV2", "N-2", vendor_id="V000001", amount=250.5),
        invoice("INV3", "N-3", vendor_id="V000002", amount=400.0),
    ]
    payments = [
        payment(
            "PAY1",
            "INV1",
            vendor_id="V000001",
            amount=1_000.0,
            approver_id="E000001",
            creator_id="E000002",
        ),
        payment(
            "PAY2",
            "INV2",
            vendor_id="V000001",
            amount=250.5,
            approver_id="E000001",
            creator_id="E000003",
            paid_at=datetime(2025, 6, 9, 10),
        ),
        payment(
            "PAY3",
            "INV3",
            vendor_id="V000002",
            amount=400.0,
            approver_id="E000002",
            creator_id="E000003",
        ),
    ]
    tables = build_tables(invoices, payments)
    tables["vendors"] = vendors_frame(vendor_rows)
    return tables


SHARED_ACCOUNT_VENDORS = [
    ("V000001", "Apex Steel Pvt Ltd", "1111-2222-3333", "TIN-001"),
    ("V000002", "Zenith Logistics LLP", "111122223333", "TIN-002"),
    ("V000003", "Lotus Agro Traders", "999988887777", None),
]


def graph_for(vendor_rows: list[tuple[str, str, str, str | None]] = SHARED_ACCOUNT_VENDORS):  # noqa: ANN201
    tables = tables_with(vendor_rows)
    matches = find_vendor_matches(tables["vendors"], tables["payments"])
    return build_vendor_graph(tables, matches), matches, tables


# --- Typed nodes and original identifiers ---------------------------------------------


def test_nodes_are_typed_and_keyed_by_type_and_original_id() -> None:
    graph, _, _ = graph_for()

    assert nodes_of_type(graph, NodeType.VENDOR) == [
        "vendor:V000001",
        "vendor:V000002",
        "vendor:V000003",
    ]
    assert nodes_of_type(graph, NodeType.EMPLOYEE) == [
        "employee:E000001",
        "employee:E000002",
        "employee:E000003",
    ]
    assert nodes_of_type(graph, NodeType.BANK_ACCOUNT) == [
        "bank_account:111122223333",
        "bank_account:999988887777",
    ]
    assert nodes_of_type(graph, NodeType.TAX_ID) == ["tax_id:TIN001", "tax_id:TIN002"]
    for _, data in graph.nodes(data=True):
        assert isinstance(data["node_type"], NodeType)
        assert data["entity_id"]


def test_original_names_and_identifier_spellings_are_preserved() -> None:
    graph, _, _ = graph_for()

    assert graph.nodes["vendor:V000001"]["name"] == "Apex Steel Pvt Ltd"
    assert graph.nodes["vendor:V000001"]["entity_id"] == "V000001"
    assert graph.nodes["employee:E000002"]["department"] == "Finance"
    account = graph.nodes["bank_account:111122223333"]
    assert account["entity_id"] == "111122223333"
    assert account["raw_values"] == ["1111-2222-3333", "111122223333"]


def test_vendor_without_tax_id_has_no_tax_node_or_edge() -> None:
    graph, _, _ = graph_for()

    assert not [t for _, t, k in graph.out_edges("vendor:V000003", keys=True) if k == "has_tax_id"]


# --- Edges preserve type, confidence, provenance and sources --------------------------


def test_every_edge_has_type_confidence_provenance_and_sources() -> None:
    graph, _, _ = graph_for()

    assert graph.number_of_edges() > 0
    for _, _, key, data in graph.edges(keys=True, data=True):
        assert isinstance(data["edge_type"], EdgeType)
        assert key == data["edge_type"].value
        assert 0.0 <= data["confidence"] <= 1.0
        assert data["provenance"]
        assert data["source_refs"] and all("/" in ref for ref in data["source_refs"])


def test_identifier_edges_point_from_vendor_to_identifier_with_vendor_provenance() -> None:
    graph, _, _ = graph_for()

    accounts = edges_of_type(graph, EdgeType.HAS_BANK_ACCOUNT)
    assert [(e.source, e.target) for e in accounts] == [
        ("vendor:V000001", "bank_account:111122223333"),
        ("vendor:V000002", "bank_account:111122223333"),
        ("vendor:V000003", "bank_account:999988887777"),
    ]
    first = accounts[0]
    assert first.confidence == 1.0
    assert first.provenance == "vendors.bank_account"
    assert first.source_refs == ("vendors/V000001",)
    assert first.attributes["raw_value"] == "1111-2222-3333"
    assert edges_of_type(graph, EdgeType.HAS_TAX_ID)[0].provenance == "vendors.tax_id"


def test_shared_bank_account_links_vendors_through_one_node_without_merging() -> None:
    graph, matches, _ = graph_for()

    account = "bank_account:111122223333"
    assert sorted(graph.predecessors(account)) == ["vendor:V000001", "vendor:V000002"]
    assert len(nodes_of_type(graph, NodeType.VENDOR)) == 3
    assert [m.identifier_value for m in matches.identifier_matches] == ["111122223333"]


def test_payment_relationships_are_aggregated_with_exact_totals_and_payment_sources() -> None:
    graph, _, _ = graph_for()

    approved = {
        (e.source, e.target): e for e in edges_of_type(graph, EdgeType.APPROVED_PAYMENTS_TO)
    }
    created = {(e.source, e.target): e for e in edges_of_type(graph, EdgeType.CREATED_PAYMENTS_TO)}

    e1_v1 = approved[("employee:E000001", "vendor:V000001")]
    assert e1_v1.attributes["payment_count"] == 2
    assert e1_v1.attributes["total_amount"] == Decimal("1250.50")
    assert e1_v1.source_refs == ("payments/PAY1", "payments/PAY2")
    assert e1_v1.provenance == "payments.approver_id"
    assert e1_v1.confidence == 1.0
    assert set(approved) == {
        ("employee:E000001", "vendor:V000001"),
        ("employee:E000002", "vendor:V000002"),
    }
    assert set(created) == {
        ("employee:E000002", "vendor:V000001"),
        ("employee:E000003", "vendor:V000001"),
        ("employee:E000003", "vendor:V000002"),
    }
    assert created[("employee:E000003", "vendor:V000002")].provenance == "payments.creator_id"


def test_payment_edges_account_for_every_payment() -> None:
    graph, _, tables = graph_for()

    for edge_type in (EdgeType.APPROVED_PAYMENTS_TO, EdgeType.CREATED_PAYMENTS_TO):
        refs = [ref for e in edges_of_type(graph, edge_type) for ref in e.source_refs]
        assert sorted(refs) == sorted(f"payments/{p}" for p in tables["payments"]["payment_id"])


# --- Resolution results ---------------------------------------------------------------


SIMILAR_NAME_VENDORS = [
    ("V000001", "Deccan Polymers Pvt Ltd", "111", "TIN-7"),
    ("V000002", "DECCAN POLYMERS PRIVATE LIMITED", "222", "TIN-7"),
    ("V000003", "Decan Polymers Pvt Ltd", "333", "TIN-9"),
]


def test_name_matches_become_similar_name_edges_with_match_details() -> None:
    graph, matches, _ = graph_for(SIMILAR_NAME_VENDORS)

    edges = {(e.source, e.target): e for e in edges_of_type(graph, EdgeType.SIMILAR_NAME)}
    assert len(edges) == len(matches.name_matches) == 3
    corroborated = edges[("vendor:V000001", "vendor:V000002")]
    assert corroborated.provenance == NAME_MATCH_PROVENANCE
    assert corroborated.source_refs == ("vendors/V000001", "vendors/V000002")
    assert corroborated.confidence == 1.0
    assert corroborated.attributes["status"] is NameMatchStatus.CORROBORATED
    assert corroborated.attributes["requires_review"] is False
    assert corroborated.attributes["corroborating_evidence"] == ("same tax_id TIN7",)
    conflicting = edges[("vendor:V000001", "vendor:V000003")]
    assert conflicting.attributes["status"] is NameMatchStatus.CONFLICTING
    assert conflicting.attributes["requires_review"] is True


def test_no_transitive_edges_are_added() -> None:
    tables = tables_with(SIMILAR_NAME_VENDORS)
    full = find_vendor_matches(tables["vendors"])
    only_chain = VendorMatchResult(
        identifier_matches=full.identifier_matches,
        name_matches=tuple(
            m for m in full.name_matches if (m.vendor_id_a, m.vendor_id_b) != ("V000002", "V000003")
        ),
    )

    graph = build_vendor_graph(tables, only_chain)

    pairs = {(e.source, e.target) for e in edges_of_type(graph, EdgeType.SIMILAR_NAME)}
    assert pairs == {("vendor:V000001", "vendor:V000002"), ("vendor:V000001", "vendor:V000003")}
    assert not graph.has_edge("vendor:V000002", "vendor:V000003")
    assert len(nodes_of_type(graph, NodeType.VENDOR)) == 3


def test_graph_without_name_matches_has_no_similarity_edges() -> None:
    tables = tables_with(SIMILAR_NAME_VENDORS)

    graph = build_vendor_graph(tables, VendorMatchResult((), ()))

    assert edges_of_type(graph, EdgeType.SIMILAR_NAME) == []


def test_name_match_for_unknown_vendor_is_rejected() -> None:
    tables = tables_with(SHARED_ACCOUNT_VENDORS)
    stray = NameMatch(
        "V000001",
        "V999999",
        "Apex",
        "Apex",
        "apex",
        "apex",
        100.0,
        NameMatchStatus.NEEDS_REVIEW,
        0.6,
        (),
        (),
    )

    with pytest.raises(GraphConsistencyError, match="unknown node vendor:V999999"):
        build_vendor_graph(tables, VendorMatchResult((), (stray,)))


def test_identifier_match_not_supported_by_vendor_table_is_rejected() -> None:
    tables = tables_with(SHARED_ACCOUNT_VENDORS)
    unsupported = IdentifierMatch(
        "V000001",
        "V000003",
        IdentifierType.BANK_ACCOUNT,
        "999988887777",
        "Apex Steel Pvt Ltd",
        "Lotus Agro Traders",
        20.0,
        1.0,
        ("same bank_account",),
    )

    with pytest.raises(GraphConsistencyError, match="not supported by the vendor table"):
        build_vendor_graph(tables, VendorMatchResult((unsupported,), ()))


def test_matches_must_come_from_resolution() -> None:
    with pytest.raises(TypeError, match="VendorMatchResult"):
        build_vendor_graph(tables_with(SHARED_ACCOUNT_VENDORS), {"name_matches": []})  # type: ignore[arg-type]


# --- Validated input only -------------------------------------------------------------


def test_invalid_financial_data_is_rejected_before_building() -> None:
    tables = tables_with(SHARED_ACCOUNT_VENDORS)
    tables["payments"] = tables["payments"].copy()
    tables["payments"].loc[0, "amount"] = -5.0

    with pytest.raises(DatasetValidationError, match="non_positive_amount"):
        build_vendor_graph(tables, VendorMatchResult((), ()))


def test_ground_truth_is_refused() -> None:
    tables: dict[str, Any] = tables_with(SHARED_ACCOUNT_VENDORS)
    tables["ground_truth"] = pd.DataFrame({"scenario_id": ["s"]})

    with pytest.raises(DatasetValidationError, match="label_leak"):
        build_vendor_graph(tables, VendorMatchResult((), ()))


# --- Determinism and boundaries -------------------------------------------------------


def test_graph_is_deterministic() -> None:
    first, _, _ = graph_for(SIMILAR_NAME_VENDORS)
    second, _, _ = graph_for(SIMILAR_NAME_VENDORS)

    assert list(first.nodes(data=True)) == list(second.nodes(data=True))
    assert list(first.edges(keys=True, data=True)) == list(second.edges(keys=True, data=True))


def test_edge_records_are_typed() -> None:
    graph, _, _ = graph_for()
    record = edges_of_type(graph, EdgeType.HAS_BANK_ACCOUNT)[0]

    assert dataclasses.is_dataclass(record)
    assert record.edge_type is EdgeType.HAS_BANK_ACCOUNT
    assert node_key(NodeType.VENDOR, "V000001") == record.source


def test_edge_confidence_and_provenance_are_enforced() -> None:
    import networkx as nx

    graph = nx.MultiDiGraph()
    graph.add_node("vendor:A")
    graph.add_node("vendor:B")

    with pytest.raises(ValueError, match="between 0 and 1"):
        builder._add_edge(
            graph,
            "vendor:A",
            "vendor:B",
            EdgeType.SIMILAR_NAME,
            confidence=1.2,
            provenance="x",
            source_refs=("vendors/A",),
        )
    with pytest.raises(ValueError, match="provenance and source references"):
        builder._add_edge(
            graph,
            "vendor:A",
            "vendor:B",
            EdgeType.SIMILAR_NAME,
            confidence=0.5,
            provenance="",
            source_refs=("vendors/A",),
        )
    with pytest.raises(ValueError, match="provenance and source references"):
        builder._add_edge(
            graph,
            "vendor:A",
            "vendor:B",
            EdgeType.SIMILAR_NAME,
            confidence=0.5,
            provenance="x",
            source_refs=(),
        )


def test_builder_depends_on_no_generator_or_evaluation_code() -> None:
    tree = ast.parse(Path(builder.__file__).read_text(encoding="utf-8"))
    imported = {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module
    } | {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }

    assert not {name for name in imported if name.startswith(("src.generate", "src.evaluation"))}
