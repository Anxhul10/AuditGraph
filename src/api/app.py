"""FastAPI application: audit runs, cases, human review, AI investigations and the
read-only data behind the dashboard.

No authentication yet. The AI investigator only advises: it is configured from
environment variables (``src.agents.llm``) and never records review decisions. Create the app with
``create_app(ApiSettings(...))``; ``app`` below reads its settings from the environment
(see ``src.api.settings``).
"""

import logging
import sqlite3
from collections.abc import Callable

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from src.agents.llm import LLMClient, client_from_environment
from src.agents.tools import InvestigationContextError
from src.agents.verifier import VerifierContextError
from src.api.routes import audit, cases, explore, health, investigations
from src.api.security import install_security
from src.api.settings import ApiSettings
from src.audit.dataset import DatasetContextError
from src.audit.engine import AuditConsistencyError, RuleExecutionError
from src.generate.scenarios import InsufficientDataError
from src.ingestion.validation import DatasetValidationError
from src.storage.application_db import (
    CaseClosedError,
    CaseNotFoundError,
    CaseNotResolvedError,
    FindingNotInCaseError,
    InvestigationNotFoundError,
    ReviewTransitionError,
    StaleReviewStatusError,
)

logger = logging.getLogger(__name__)


async def _unprocessable_dataset(request: Request, error: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={"detail": f"dataset cannot be audited: {error}"},
    )


async def _unusable_database(request: Request, error: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": "the configured analytical database is not usable"},
    )


async def _rule_failed(request: Request, error: Exception) -> JSONResponse:
    rule_id = error.rule_id if isinstance(error, RuleExecutionError) else None
    logger.error("audit run failed", exc_info=error)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "an audit rule failed", "rule_id": rule_id},
    )


async def _not_found(request: Request, error: Exception) -> JSONResponse:
    return JSONResponse(status_code=status.HTTP_404_NOT_FOUND, content={"detail": str(error)})


async def _workflow_conflict(request: Request, error: Exception) -> JSONResponse:
    return JSONResponse(status_code=status.HTTP_409_CONFLICT, content={"detail": str(error)})


async def _integrity_error(request: Request, error: Exception) -> JSONResponse:
    # A concurrent request may assign the same finding between the duplicate check and
    # the insert; the primary key then rejects it. Other integrity errors are bugs.
    if "UNIQUE constraint failed" in str(error):
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={"detail": "the change conflicts with records that already exist"},
        )
    logger.error("integrity error", exc_info=error)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "the change violated a data integrity rule"},
    )


def create_app(
    settings: ApiSettings | None = None,
    llm_client_factory: Callable[[], LLMClient] = client_from_environment,
) -> FastAPI:
    application = FastAPI(
        title="AuditGraph API",
        description="Runs AuditGraph's deterministic audit rules. Findings are concerns "
        "for human review, not fraud determinations.",
        version="0.1.0",
    )
    application.state.settings = settings or ApiSettings()
    application.state.llm_client_factory = llm_client_factory
    install_security(application, application.state.settings.allowed_hosts)
    application.include_router(health.router)
    application.include_router(audit.router)
    application.include_router(cases.router)
    application.include_router(investigations.router)
    application.include_router(explore.router)
    application.add_exception_handler(CaseNotFoundError, _not_found)
    application.add_exception_handler(FindingNotInCaseError, _not_found)
    application.add_exception_handler(InvestigationNotFoundError, _not_found)
    application.add_exception_handler(InvestigationContextError, _workflow_conflict)
    application.add_exception_handler(VerifierContextError, _workflow_conflict)
    application.add_exception_handler(CaseClosedError, _workflow_conflict)
    application.add_exception_handler(ReviewTransitionError, _workflow_conflict)
    application.add_exception_handler(StaleReviewStatusError, _workflow_conflict)
    application.add_exception_handler(CaseNotResolvedError, _workflow_conflict)
    application.add_exception_handler(sqlite3.IntegrityError, _integrity_error)
    application.add_exception_handler(DatasetValidationError, _unprocessable_dataset)
    application.add_exception_handler(InsufficientDataError, _unprocessable_dataset)
    application.add_exception_handler(DatasetContextError, _unusable_database)
    application.add_exception_handler(RuleExecutionError, _rule_failed)
    application.add_exception_handler(AuditConsistencyError, _rule_failed)
    return application


app = create_app(ApiSettings.from_environment())
