"""Case management endpoints, persisted in the SQLite application database.

Findings are attached by ID. The server re-runs the deterministic audit on the named
dataset and stores its own copy of each finding, so clients cannot inject altered
findings. Workflow events (case created, finding added, review recorded, status changed)
are written to ``audit_history`` by the application database in the same transaction as
the change.

Review decisions are made only by people, through ``POST .../reviews``; nothing here sets
a review status automatically, and no status means fraud.
"""

from collections.abc import Iterator
from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query, status

from src.api.routes.audit import (
    audit_configured_database,
    audit_generated_dataset,
    get_rules,
    get_settings,
)
from src.api.schemas.audit import AuditRunRequest, DatasetSource, ErrorResponse
from src.api.schemas.cases import (
    CASE_ID_PATTERN,
    AssignFindingsRequest,
    AssignFindingsResponse,
    CaseFindingResponse,
    CaseResponse,
    CloseCaseRequest,
    CreateCaseRequest,
    HistoryEntryResponse,
    RecordReviewRequest,
    ReviewResponse,
)
from src.api.settings import ApiSettings
from src.audit.engine import AuditRunResult
from src.config import RulesConfig
from src.storage.application_db import ApplicationDatabase, CaseRecord, CaseStatus

router = APIRouter(prefix="/cases", tags=["cases"])

CaseId = Annotated[str, Path(pattern=CASE_ID_PATTERN, description="Case identifier")]
FindingIdPath = Annotated[str, Path(min_length=1, max_length=128, description="Finding identifier")]
NOT_FOUND = {404: {"model": ErrorResponse, "description": "Case or finding not found"}}


def get_application_database(
    settings: Annotated[ApiSettings, Depends(get_settings)],
) -> Iterator[ApplicationDatabase]:
    if settings.application_database is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="no application database is configured for this server",
        )
    if not settings.application_database.parent.is_dir():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="the configured application database is not available",
        )
    with ApplicationDatabase.open(settings.application_database) as database:
        yield database


Database = Annotated[ApplicationDatabase, Depends(get_application_database)]


def _case_response(database: ApplicationDatabase, case: CaseRecord) -> CaseResponse:
    return CaseResponse(
        case_id=case.case_id,
        dataset_id=case.dataset_id,
        title=case.title,
        status=case.status,
        created_by=case.created_by,
        created_at=case.created_at,
        updated_at=case.updated_at,
        finding_count=len(database.case_findings(case.case_id)),
    )


def _run_audit(
    reference: AuditRunRequest, settings: ApiSettings, rules: RulesConfig
) -> AuditRunResult:
    if reference.source is DatasetSource.GENERATED:
        if reference.seed is None:  # rejected by AuditRunRequest; kept as a safeguard
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "seed is required")
        return audit_generated_dataset(reference.seed, reference.size, rules)
    return audit_configured_database(settings, rules)


@router.post("", response_model=CaseResponse, status_code=status.HTTP_201_CREATED)
def create_case(body: CreateCaseRequest, database: Database) -> CaseResponse:
    """Open a new, empty investigation case for one dataset."""
    case_id = database.create_case(
        title=body.title, dataset_id=body.dataset_id, created_by=body.created_by
    )
    return _case_response(database, database.get_case(case_id))


@router.get("", response_model=list[CaseResponse])
def list_cases(
    database: Database,
    finding_id: Annotated[
        str | None, Query(min_length=1, max_length=128, description="Only cases holding it")
    ] = None,
) -> list[CaseResponse]:
    return [_case_response(database, case) for case in database.list_cases(finding_id)]


@router.get(
    "/{case_id}",
    response_model=CaseResponse,
    responses={404: {"model": ErrorResponse, "description": "Case not found"}},
)
def get_case(case_id: CaseId, database: Database) -> CaseResponse:
    return _case_response(database, database.get_case(case_id))


@router.post(
    "/{case_id}/findings",
    response_model=AssignFindingsResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        404: {"model": ErrorResponse, "description": "Case or findings not found"},
        409: {"model": ErrorResponse, "description": "Duplicate, dataset mismatch or closed case"},
    },
)
def assign_findings(
    case_id: CaseId,
    body: AssignFindingsRequest,
    database: Database,
    settings: Annotated[ApiSettings, Depends(get_settings)],
    rules: Annotated[RulesConfig, Depends(get_rules)],
) -> AssignFindingsResponse:
    """Attach findings, verified by re-running the audit on the named dataset."""
    case = database.get_case(case_id)
    if case.status is CaseStatus.CLOSED:
        raise HTTPException(status.HTTP_409_CONFLICT, f"case {case_id} is closed")
    already = {record.finding.finding_id for record in database.case_findings(case_id)}
    duplicates = sorted(set(body.finding_ids) & already)
    if duplicates:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"findings already assigned to case {case_id}: {duplicates}",
        )

    audit = _run_audit(body.dataset, settings, rules)
    if audit.dataset_id != case.dataset_id:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"the referenced dataset is {audit.dataset_id}, but case {case_id} is for "
            f"{case.dataset_id}",
        )
    by_id = {finding.finding_id: finding for finding in audit.findings}
    missing = [finding_id for finding_id in body.finding_ids if finding_id not in by_id]
    if missing:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            f"findings not produced by the audit of {audit.dataset_id}: {missing}",
        )

    database.add_findings(
        case_id, [by_id[finding_id] for finding_id in body.finding_ids], actor=body.assigned_by
    )
    return AssignFindingsResponse(case_id=case_id, assigned_finding_ids=list(body.finding_ids))


@router.get(
    "/{case_id}/findings",
    response_model=list[CaseFindingResponse],
    responses={404: {"model": ErrorResponse, "description": "Case not found"}},
)
def list_case_findings(case_id: CaseId, database: Database) -> list[CaseFindingResponse]:
    return [
        CaseFindingResponse(
            finding=record.finding,
            added_by=record.added_by,
            added_at=record.added_at,
            review_status=record.review_status,
        )
        for record in database.case_findings(case_id)
    ]


# --- Human review ---------------------------------------------------------------------


@router.post(
    "/{case_id}/findings/{finding_id}/reviews",
    response_model=ReviewResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        **NOT_FOUND,
        409: {
            "model": ErrorResponse,
            "description": "Closed case, stale expected_status or a move that is not allowed",
        },
    },
)
def record_review(
    case_id: CaseId, finding_id: FindingIdPath, body: RecordReviewRequest, database: Database
) -> ReviewResponse:
    """Record a reviewer's decision on one finding. Earlier reviews are kept unchanged."""
    review_id = database.record_review(
        case_id,
        finding_id,
        reviewer=body.reviewer,
        decision=body.decision,
        comment=body.comment,
        expected_status=body.expected_status,
    )
    (review,) = [r for r in database.reviews(case_id, finding_id) if r.review_id == review_id]
    return ReviewResponse(**asdict(review))


@router.get(
    "/{case_id}/findings/{finding_id}/reviews",
    response_model=list[ReviewResponse],
    responses=NOT_FOUND,
)
def list_finding_reviews(
    case_id: CaseId, finding_id: FindingIdPath, database: Database
) -> list[ReviewResponse]:
    return [ReviewResponse(**asdict(r)) for r in database.reviews(case_id, finding_id)]


@router.get("/{case_id}/reviews", response_model=list[ReviewResponse], responses=NOT_FOUND)
def list_case_reviews(case_id: CaseId, database: Database) -> list[ReviewResponse]:
    return [ReviewResponse(**asdict(r)) for r in database.reviews(case_id)]


@router.post(
    "/{case_id}/close",
    response_model=CaseResponse,
    responses={
        **NOT_FOUND,
        409: {"model": ErrorResponse, "description": "Already closed or findings not closed"},
    },
)
def close_case(case_id: CaseId, body: CloseCaseRequest, database: Database) -> CaseResponse:
    """Close a case. Every finding must first have been closed by a reviewer."""
    database.close_case(case_id, actor=body.closed_by, reason=body.reason)
    return _case_response(database, database.get_case(case_id))


@router.get("/{case_id}/history", response_model=list[HistoryEntryResponse], responses=NOT_FOUND)
def case_history(case_id: CaseId, database: Database) -> list[HistoryEntryResponse]:
    """The case's append-only audit history, oldest first."""
    database.get_case(case_id)
    return [HistoryEntryResponse(**asdict(entry)) for entry in database.audit_history(case_id)]
