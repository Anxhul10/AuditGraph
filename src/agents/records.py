"""Read-only record lookups shared by the investigator tools and the claim verifier.

Defines which transactions relate to a finding, so the tools (what the investigator may
see) and the verifier (what a claim may cite) apply the same rule:

* *referenced* - purchase orders, invoices and payments the finding names as entities or
  quotes as evidence;
* *linked* - records one purchase order -> invoice -> payment key away from a referenced
  record. Links are never chained further.

Every query is a fixed, parameterised ``SELECT``; identifiers are bound as parameters.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final

from src.audit.models import EntityType, Finding, SourceTable
from src.storage.analytical_db import TABLES_BY_NAME, AnalyticalDatabase

# Transaction tables in link order, with their ID column and finding entity type.
TRANSACTION_TABLES: Final = (
    (SourceTable.PURCHASE_ORDERS, "po_id", EntityType.PURCHASE_ORDER),
    (SourceTable.INVOICES, "invoice_id", EntityType.INVOICE),
    (SourceTable.PAYMENTS, "payment_id", EntityType.PAYMENT),
)

# Primary-key column of every table a finding may quote as evidence.
PRIMARY_KEYS: Final[Mapping[SourceTable, str]] = MappingProxyType(
    {table: TABLES_BY_NAME[table.value].column_names[0] for table in SourceTable}
)

LINK_SQL: Final[Mapping[str, str]] = MappingProxyType(
    {
        "pos_of_invoices": "SELECT DISTINCT po_id AS id FROM invoices "
        "WHERE list_contains($ids, invoice_id)",
        "invoices_of_pos": "SELECT invoice_id AS id FROM invoices WHERE list_contains($ids, po_id)",
        "invoices_of_payments": "SELECT DISTINCT invoice_id AS id FROM payments "
        "WHERE list_contains($ids, payment_id)",
        "payments_of_invoices": "SELECT payment_id AS id FROM payments "
        "WHERE list_contains($ids, invoice_id)",
    }
)

# Whole records by primary key, for every table a claim may cite. Built from the fixed
# schema, never from caller input.
RECORD_SQL: Final[Mapping[SourceTable, str]] = MappingProxyType(
    {
        table: f"SELECT * FROM {table.value} WHERE list_contains($ids, {key}) ORDER BY {key}"
        for table, key in PRIMARY_KEYS.items()
    }
)


@dataclass(frozen=True)
class RelatedTransactions:
    referenced: Mapping[SourceTable, frozenset[str]]
    linked: Mapping[SourceTable, frozenset[str]]

    def all_ids(self, table: SourceTable) -> frozenset[str]:
        return self.referenced[table] | self.linked[table]

    def table_of(self, record_id: str) -> list[SourceTable]:
        """Every transaction table in which ``record_id`` is related to the finding."""
        return [table for table, _, _ in TRANSACTION_TABLES if record_id in self.all_ids(table)]


def referenced_transaction_ids(finding: Finding) -> dict[SourceTable, frozenset[str]]:
    referenced: dict[SourceTable, frozenset[str]] = {}
    for table, _, entity_type in TRANSACTION_TABLES:
        referenced[table] = frozenset(
            {e.entity_id for e in finding.entities if e.entity_type is entity_type}
            | {item.source_record_id for item in finding.evidence if item.source_table is table}
        )
    return referenced


def _linked_ids(database: AnalyticalDatabase, query: str, ids: Iterable[str]) -> frozenset[str]:
    id_list = sorted(set(ids))
    if not id_list:
        return frozenset()
    rows = database.fetch_records(LINK_SQL[query], {"ids": id_list})
    return frozenset(row["id"] for row in rows)


def related_transactions(database: AnalyticalDatabase, finding: Finding) -> RelatedTransactions:
    referenced = referenced_transaction_ids(finding)
    po_ids = referenced[SourceTable.PURCHASE_ORDERS]
    invoice_ids = referenced[SourceTable.INVOICES]
    payment_ids = referenced[SourceTable.PAYMENTS]
    linked = {
        SourceTable.PURCHASE_ORDERS: _linked_ids(database, "pos_of_invoices", invoice_ids),
        SourceTable.INVOICES: _linked_ids(database, "invoices_of_pos", po_ids)
        | _linked_ids(database, "invoices_of_payments", payment_ids),
        SourceTable.PAYMENTS: _linked_ids(database, "payments_of_invoices", invoice_ids),
    }
    return RelatedTransactions(
        referenced=MappingProxyType(referenced), linked=MappingProxyType(linked)
    )


def fetch_records(
    database: AnalyticalDatabase, table: SourceTable, ids: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """Records of ``table`` with the given IDs, keyed by ID (missing IDs are absent)."""
    if not ids:
        return {}
    key = PRIMARY_KEYS[table]
    rows = database.fetch_records(RECORD_SQL[table], {"ids": sorted(set(ids))})
    return {row[key]: row for row in rows}
