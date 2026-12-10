"""``POST /audit/runs``: run the deterministic audit engine and return its findings.

For a generated dataset only the detector tables are used; the generator's ground truth
is discarded inside ``_audit_generated`` and never leaves it.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated, Any

import duckdb
from fastapi import APIRouter, Depends, HTTPException, Request, status

from src.api.schemas.audit import (
    AuditRunRequest,
    AuditRunResponse,
    DatasetSize,
    DatasetSource,
    ErrorResponse,
    RuleSummaryResponse,
)
from src.api.settings import ApiSettings
from src.audit.engine import AuditRunResult, run_audit, run_audit_on_tables
from src.config import RulesConfig, load_rules
from src.generate.generator import GeneratorConfig, generate_dataset
from src.ingestion.validation import detector_tables_from
from src.storage.analytical_db import AnalyticalDatabase

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/audit", tags=["audit"])

# Dataset sizes offered by the API. "small" keeps a request to about a second.
SIZE_SETTINGS: dict[DatasetSize, dict[str, Any]] = {
    DatasetSize.SMALL: {
        "vendor_count": 60,
        "employee_count": 15,
        "purchase_order_count": 500,
        "similar_name_related_count": 2,
        "similar_name_decoy_count": 1,
        "duplicate_invoice_count": 4,
        "benford_vendor_count": 1,
        "benford_transactions_per_vendor": 320,
        "split_payment_count": 3,
        "invoice_exceeds_po_count": 2,
        "payment_differs_count": 2,
        "segregation_of_duties_count": 3,
        "shared_bank_account_group_count": 1,
        "vendor_outlier_count": 2,
    },
    DatasetSize.STANDARD: {},
}


def get_settings(request: Request) -> ApiSettings:
    return request.app.state.settings


def get_rules(settings: Annotated[ApiSettings, Depends(get_settings)]) -> RulesConfig:
    return load_rules(settings.rules_path)


def audit_generated_dataset(seed: int, size: DatasetSize, rules: RulesConfig) -> AuditRunResult:
    dataset = generate_dataset(GeneratorConfig(seed=seed, **SIZE_SETTINGS[size]))
    tables = detector_tables_from(dataset.financial)
    del dataset  # ground truth is not used beyond this point
    return run_audit_on_tables(tables, rules)


UNAVAILABLE_DATABASE = "the configured analytical database is not available"


@contextmanager
def open_configured_database(settings: ApiSettings) -> Iterator[AnalyticalDatabase]:
    """The configured analytical database, opened read-only.

    409 if none is configured; 503 if it is missing or cannot be opened (for example
    unreadable). The path is never included in a response.
    """
    if settings.financial_database is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="no analytical database is configured for this server",
        )
    if not settings.financial_database.is_file():
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, UNAVAILABLE_DATABASE)
    try:
        database = AnalyticalDatabase.open(settings.financial_database, read_only=True)
    except (OSError, duckdb.Error) as error:
        logger.warning("cannot open the configured analytical database (%s)", type(error).__name__)
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, UNAVAILABLE_DATABASE) from error
    with database:
        yield database


def audit_configured_database(settings: ApiSettings, rules: RulesConfig) -> AuditRunResult:
    with open_configured_database(settings) as database:
        return run_audit(database, rules)


def _response(result: AuditRunResult, source: DatasetSource) -> AuditRunResponse:
    return AuditRunResponse(
        dataset_id=result.dataset_id,
        source=source,
        rule_summaries=[
            RuleSummaryResponse(
                rule_id=summary.rule_id,
                enabled=summary.enabled,
                status=summary.status.value,
                finding_count=summary.finding_count,
                runtime_seconds=summary.runtime_seconds,
            )
            for summary in result.rule_summaries
        ],
        finding_count=len(result.findings),
        findings=list(result.findings),
    )


@router.post(
    "/runs",
    response_model=AuditRunResponse,
    responses={
        409: {"model": ErrorResponse, "description": "No analytical database configured"},
        422: {"description": "Invalid request or unusable generated dataset"},
        500: {"model": ErrorResponse, "description": "An audit rule failed"},
        503: {"model": ErrorResponse, "description": "Analytical database unavailable"},
    },
)
def run_audit_endpoint(
    request_body: AuditRunRequest,
    settings: Annotated[ApiSettings, Depends(get_settings)],
    rules: Annotated[RulesConfig, Depends(get_rules)],
) -> AuditRunResponse:
    """Run every enabled deterministic rule and return findings with evidence."""
    if request_body.source is DatasetSource.GENERATED:
        if request_body.seed is None:  # rejected by AuditRunRequest; kept as a safeguard
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "seed is required")
        result = audit_generated_dataset(request_body.seed, request_body.size, rules)
    else:
        result = audit_configured_database(settings, rules)
    return _response(result, request_body.source)
