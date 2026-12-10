"""Unit tests for the display-ready vendor relationship view."""

import json

import pandas as pd
import pytest
from fastapi import HTTPException

from src.api.datasets import open_dataset
from src.api.schemas.audit import AuditRunRequest, DatasetSource
from src.api.settings import ApiSettings
from src.graph import view as view_module
from src.graph.view import build_relationship_view
from tests.unit.rule_fixtures import DATASET_ID, build_tables, invoice, payment

DISTINCT_NAMES = ["Indus Chemicals", "Kaveri Logistics", "Summit Office Supplies"]


def distinct(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    vendors = tables["vendors"].copy()
    vendors["name"] = DISTINCT_NAMES[: len(vendors)]
    return tables | {"vendors": vendors}


def tables_with_shared_account(approvers: tuple[str, str]) -> dict[str, pd.DataFrame]:
    tables = build_tables(
        [invoice("INV1", "A-1", vendor_id="V000001"), invoice("INV2", "B-1", vendor_id="V000002")],
        [
            payment("PAY1", "INV1", vendor_id="V000001", approver_id=approvers[0]),
            payment("PAY2", "INV2", vendor_id="V000002", approver_id=approvers[1]),
        ],
    )
    vendors = tables["vendors"].copy()
    vendors.loc[vendors["vendor_id"] == "V000002", "bank_account"] = vendors.loc[
        vendors["vendor_id"] == "V000001", "bank_account"
    ].iloc[0]
    return distinct(tables | {"vendors": vendors})


def test_shared_account_without_a_common_approver_shows_no_employees() -> None:
    view = build_relationship_view(DATASET_ID, tables_with_shared_account(("E000001", "E000003")))

    assert {n.node_type for n in view.nodes} == {"vendor", "bank_account"}
    assert [(e.edge_type, e.match) for e in view.edges] == [("has_bank_account", "exact")] * 2
    (relationship,) = view.relationships
    assert relationship.basis == "shared_bank_account"
    assert "common_approver" not in {c.component for c in relationship.components}
    assert "100000000001" not in json.dumps(view.model_dump(mode="json"))


def test_common_approver_is_drawn_from_the_risk_analysis() -> None:
    view = build_relationship_view(DATASET_ID, tables_with_shared_account(("E000001", "E000001")))

    (employee,) = [n for n in view.nodes if n.node_type == "employee"]
    assert employee.entity_id == "E000001" and employee.department == "Finance"
    approvals = [e for e in view.edges if e.edge_type == "approved_payments_to"]
    assert {e.target for e in approvals} == {"vendor:V000001", "vendor:V000002"}
    assert all(e.payment_count == 1 and e.total_amount == "1000.00" for e in approvals)


def test_unconnected_vendors_produce_an_empty_view() -> None:
    view = build_relationship_view(DATASET_ID, distinct(build_tables([invoice("INV1", "A-1")])))

    assert (view.nodes, view.edges, view.relationships) == ((), (), ())
    assert view.relationships_total == 0 and not view.truncated


def test_source_references_and_relationships_are_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(view_module, "MAX_RELATIONSHIPS", 0)

    view = build_relationship_view(DATASET_ID, tables_with_shared_account(("E000001", "E000001")))

    assert view.relationships == () and view.relationships_total == 1 and view.truncated


def test_open_dataset_refuses_an_unvalidated_reference_without_seed() -> None:
    reference = AuditRunRequest.model_construct(source=DatasetSource.GENERATED, seed=None)

    with pytest.raises(HTTPException) as excinfo, open_dataset(reference, ApiSettings()):
        pass

    assert excinfo.value.status_code == 422
