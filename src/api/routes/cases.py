"""Case management endpoints, persisted in the SQLite application database.

Findings are attached by ID. The server re-runs the deterministic audit on the named
dataset and stores its own copy of each finding, so clients cannot inject altered
findings. Workflow events (case created, finding added) are written to
``audit_history`` by the application database in the same transaction as the change.
"""

from collections.abc import Iterator
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, status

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
    CreateCaseRequest,
)
from src.api.settings import ApiSettings
from src.audit.engine import AuditRunResult
from src.config import RulesConfig
from src.storage.application_db import ApplicationDatabase, CaseRecord, CaseStatus

router = APIRouter(prefix="/cases", tags=["cases"])

CaseId = Annotated[str, Path(pattern=CASE_ID_PATTERN, description="Case identifier")]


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
def list_cases(database: Database) -> list[CaseResponse]:
    return [_case_response(database, case) for case in database.list_cases()]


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
            finding=record.finding, added_by=record.added_by, added_at=record.added_at
        )
        for record in database.case_findings(case_id)
    ]
