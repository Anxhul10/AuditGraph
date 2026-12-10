"""Read-only endpoints behind the dashboard: related transactions, vendor relationships,
recent activity and the human review summary.

Dataset-based endpoints take the dataset reference as query parameters
(``source``, ``seed``, ``size``). Results are bounded.
"""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Path, Query, status

from src.agents.records import TRANSACTION_TABLES, fetch_records, related_transactions
from src.api.datasets import dataset_query, open_dataset
from src.api.routes.audit import get_rules, get_settings
from src.api.routes.cases import Database
from src.api.schemas.audit import AuditRunRequest, ErrorResponse
from src.api.schemas.workflow import (
    ActivityEntryResponse,
    RelatedTransactionsResponse,
    ReviewSummaryResponse,
    TransactionPage,
)
from src.api.settings import ApiSettings
from src.audit.dataset import current_dataset_id
from src.audit.engine import run_audit
from src.config import RulesConfig
from src.graph.view import VendorRelationshipView, build_relationship_view
from src.storage.analytical_db import TABLES_BY_NAME
from src.storage.application_db import CaseStatus, ReviewStatus

router = APIRouter(tags=["explore"])

Dataset = Annotated[AuditRunRequest, Depends(dataset_query)]
Settings = Annotated[ApiSettings, Depends(get_settings)]
DATASET_ERRORS = {
    404: {"model": ErrorResponse, "description": "Finding not produced for this dataset"},
    409: {"model": ErrorResponse, "description": "No analytical database configured"},
    503: {"model": ErrorResponse, "description": "Analytical database unavailable"},
}
# Fields returned for transactions; vendors' bank details are never part of these tables.
_TRANSACTION_FIELDS = {
    table: TABLES_BY_NAME[table.value].column_names for table, _, _ in TRANSACTION_TABLES
}


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)  # Decimal: exact text


@router.get(
    "/findings/{finding_id}/transactions",
    response_model=RelatedTransactionsResponse,
    responses=DATASET_ERRORS,
)
def finding_transactions(
    finding_id: Annotated[str, Path(min_length=1, max_length=128)],
    dataset: Dataset,
    settings: Settings,
    rules: Annotated[RulesConfig, Depends(get_rules)],
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
) -> RelatedTransactionsResponse:
    """Transactions a finding references, and those one key link away (bounded)."""
    with open_dataset(dataset, settings) as database:
        findings = {f.finding_id: f for f in run_audit(database, rules).findings}
        finding = findings.get(finding_id)
        if finding is None:
            raise HTTPException(
                status.HTTP_404_NOT_FOUND,
                f"finding {finding_id} is not produced by the audit of this dataset",
            )
        related = related_transactions(database, finding)
        pages: dict[str, TransactionPage] = {}
        for table, _, _ in TRANSACTION_TABLES:
            ids = sorted(related.all_ids(table))
            rows = fetch_records(database, table, ids[:limit])
            pages[table.value] = TransactionPage(
                items=[
                    {
                        **{f: _json_value(rows[i][f]) for f in _TRANSACTION_FIELDS[table]},
                        "referenced_by_finding": i in related.referenced[table],
                    }
                    for i in ids[:limit]
                    if i in rows
                ],
                total=len(ids),
                truncated=len(ids) > limit,
            )
        return RelatedTransactionsResponse(
            finding_id=finding_id,
            dataset_id=finding.dataset_id,
            purchase_orders=pages["purchase_orders"],
            invoices=pages["invoices"],
            payments=pages["payments"],
        )


@router.get(
    "/graph/vendor-relationships",
    response_model=VendorRelationshipView,
    responses=DATASET_ERRORS,
)
def vendor_relationships(dataset: Dataset, settings: Settings) -> VendorRelationshipView:
    """Vendor relationship graph and risk indicators, computed by the backend."""
    with open_dataset(dataset, settings) as database:
        tables = {name: database.read_table(name) for name in TABLES_BY_NAME}
        return build_relationship_view(current_dataset_id(database), tables)


@router.get("/activity", response_model=list[ActivityEntryResponse])
def recent_activity(
    database: Database, limit: Annotated[int, Query(ge=1, le=100)] = 20
) -> list[ActivityEntryResponse]:
    """The newest investigation and review events across all cases."""
    return [
        ActivityEntryResponse(
            history_id=entry.history_id,
            case_id=entry.case_id,
            action=entry.action,
            actor=entry.actor,
            entity_type=entry.entity_type,
            entity_id=entry.entity_id,
            details=entry.details,
            occurred_at=entry.occurred_at,
        )
        for entry in database.recent_history(limit)
    ]


@router.get("/reviews/summary", response_model=ReviewSummaryResponse)
def review_summary(database: Database) -> ReviewSummaryResponse:
    """Counts of human review outcomes recorded in cases."""
    counts = database.review_status_counts()
    case_counts = dict.fromkeys(CaseStatus, 0)
    for case in database.list_cases():
        case_counts[case.status] += 1
    return ReviewSummaryResponse(
        finding_review_status_counts=counts,
        case_status_counts=case_counts,
        reviewed_finding_count=sum(n for s, n in counts.items() if s is not ReviewStatus.OPEN),
        case_finding_count=sum(counts.values()),
    )
