"""AI investigation endpoints for findings in a case.

``POST /cases/{case_id}/findings/{finding_id}/investigations`` runs the investigator on
the stored finding and records the run (completed or failed) as an append-only
investigation. It never records a review decision: the investigator's recommendation is
advice, and only ``POST .../reviews`` by a person changes a finding's status.

The LLM client comes from ``app.state.llm_client_factory`` (``src.agents.llm`` by
default, configured from environment variables), so provider settings stay out of the
API settings and tests can supply a fake.
"""

from collections.abc import Callable
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Path, Request, status
from fastapi.responses import PlainTextResponse

from src.agents.investigator import InvestigationResult, Investigator
from src.agents.llm import LLMClient, LLMConfigurationError
from src.agents.report import InvestigationReport
from src.agents.tools import InvestigatorTools
from src.agents.verifier import ClaimVerifier, VerificationReport
from src.api.datasets import open_dataset
from src.api.routes.audit import get_settings
from src.api.routes.cases import CaseId, Database, FindingIdPath
from src.api.schemas.audit import ErrorResponse
from src.api.schemas.workflow import (
    InvestigationResponse,
    InvestigationSummaryResponse,
    RunInvestigationRequest,
)
from src.api.settings import ApiSettings
from src.audit.dataset import current_dataset_id
from src.storage.application_db import CaseClosedError, CaseStatus, InvestigationRecord

router = APIRouter(prefix="/cases", tags=["investigations"])

InvestigationId = Annotated[
    str, Path(pattern=r"^IR-[0-9a-f]{12}$", description="Investigation identifier")
]
ERRORS = {
    404: {"model": ErrorResponse, "description": "Case, finding or investigation not found"},
    409: {"model": ErrorResponse, "description": "Closed case or dataset mismatch"},
    503: {"model": ErrorResponse, "description": "AI investigator not configured"},
}


def get_llm_client(request: Request) -> LLMClient:
    factory: Callable[[], LLMClient] = request.app.state.llm_client_factory
    try:
        return factory()
    except LLMConfigurationError as error:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, f"the AI investigator is not configured: {error}"
        ) from error


def _stored_result(result: InvestigationResult) -> dict[str, Any]:
    return {
        "tool_calls": [
            {"tool": call.tool, "arguments": call.arguments, "data": call.data}
            for call in result.tool_calls
        ],
        "response": (
            result.response.model_dump(mode="json", exclude_computed_fields=True)
            if result.response
            else None
        ),
        "verification": result.verification.model_dump(mode="json")
        if result.verification
        else None,
        "report": result.report.model_dump(mode="json") if result.report else None,
        "reply_excerpt": result.reply_excerpt,
    }


def _summary_fields(record: InvestigationRecord) -> dict[str, Any]:
    verification = record.result.get("verification") or {}
    return {
        "investigation_id": record.investigation_id,
        "case_id": record.case_id,
        "finding_id": record.finding_id,
        "requested_by": record.requested_by,
        "status": record.status,
        "provider": record.provider,
        "model": record.model,
        "prompt_version": record.prompt_version,
        "error": record.error,
        "created_at": record.created_at,
        "verified_claim_count": len(verification.get("verified_claims", [])),
        "rejected_claim_count": len(verification.get("rejected_claims", [])),
        "not_verifiable_claim_count": len(verification.get("not_verifiable_claims", [])),
    }


def _response(record: InvestigationRecord) -> InvestigationResponse:
    report = record.result.get("report")
    verification = record.result.get("verification")
    return InvestigationResponse(
        **_summary_fields(record),
        report=InvestigationReport.model_validate(report) if report else None,
        verification=VerificationReport.model_validate(verification) if verification else None,
        reply_excerpt=record.result.get("reply_excerpt"),
    )


@router.post(
    "/{case_id}/findings/{finding_id}/investigations",
    response_model=InvestigationResponse,
    status_code=status.HTTP_201_CREATED,
    responses=ERRORS,
)
def run_investigation(
    case_id: CaseId,
    finding_id: FindingIdPath,
    body: RunInvestigationRequest,
    database: Database,
    settings: Annotated[ApiSettings, Depends(get_settings)],
    client: Annotated[LLMClient, Depends(get_llm_client)],
) -> InvestigationResponse:
    """Run the AI investigator on one finding and store the run.

    Provider failures and malformed model replies are stored too (status
    ``provider_error`` / ``malformed_response``) and returned with HTTP 201.
    """
    case = database.get_case(case_id)
    if case.status is CaseStatus.CLOSED:
        raise CaseClosedError(f"case {case_id} is closed")
    records = {r.finding.finding_id: r for r in database.case_findings(case_id)}
    if finding_id not in records:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, f"finding {finding_id} is not part of case {case_id}"
        )
    with open_dataset(body.dataset, settings) as analytical:
        dataset_id = current_dataset_id(analytical)
        if dataset_id != case.dataset_id:
            raise HTTPException(
                status.HTTP_409_CONFLICT,
                f"the referenced dataset is {dataset_id}, but case {case_id} is for "
                f"{case.dataset_id}",
            )
        investigator = Investigator(
            InvestigatorTools.for_case(database, case_id, analytical),
            ClaimVerifier.for_case(database, case_id, analytical),
            client,
        )
        result = investigator.investigate(finding_id, records[finding_id].finding)
    investigation_id = database.record_investigation(
        case_id,
        finding_id,
        requested_by=body.requested_by,
        status=result.status.value,
        provider=result.provider,
        model=result.model,
        prompt_version=result.prompt_version,
        error=result.error,
        result=_stored_result(result),
    )
    return _response(database.get_investigation(case_id, investigation_id))


@router.get(
    "/{case_id}/investigations",
    response_model=list[InvestigationSummaryResponse],
    responses=ERRORS,
)
def list_investigations(case_id: CaseId, database: Database) -> list[InvestigationSummaryResponse]:
    return [
        InvestigationSummaryResponse(**_summary_fields(record))
        for record in database.investigations(case_id)
    ]


@router.get(
    "/{case_id}/investigations/{investigation_id}",
    response_model=InvestigationResponse,
    responses=ERRORS,
)
def get_investigation(
    case_id: CaseId, investigation_id: InvestigationId, database: Database
) -> InvestigationResponse:
    return _response(database.get_investigation(case_id, investigation_id))


@router.get(
    "/{case_id}/investigations/{investigation_id}/report.md",
    response_class=PlainTextResponse,
    responses={**ERRORS, 200: {"content": {"text/markdown": {}}}},
)
def get_investigation_markdown(
    case_id: CaseId, investigation_id: InvestigationId, database: Database
) -> PlainTextResponse:
    """The investigation report as Markdown, rendered from the stored report."""
    record = database.get_investigation(case_id, investigation_id)
    report = record.result.get("report")
    if not report:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            f"investigation {investigation_id} did not complete, so it has no report",
        )
    markdown = InvestigationReport.model_validate(report).to_markdown()
    return PlainTextResponse(markdown, media_type="text/markdown; charset=utf-8")
