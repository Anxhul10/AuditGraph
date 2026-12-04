"""FastAPI application: health check and on-demand deterministic audit runs.

No authentication yet, no case management and no AI. Create the app with
``create_app(ApiSettings(...))``; ``app`` below reads its settings from the environment
(see ``src.api.settings``).
"""

import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from src.api.routes import audit, health
from src.api.settings import ApiSettings
from src.audit.dataset import DatasetContextError
from src.audit.engine import AuditConsistencyError, RuleExecutionError
from src.generate.scenarios import InsufficientDataError
from src.ingestion.validation import DatasetValidationError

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


def create_app(settings: ApiSettings | None = None) -> FastAPI:
    application = FastAPI(
        title="AuditGraph API",
        description="Runs AuditGraph's deterministic audit rules. Findings are concerns "
        "for human review, not fraud determinations.",
        version="0.1.0",
    )
    application.state.settings = settings or ApiSettings()
    application.include_router(health.router)
    application.include_router(audit.router)
    application.add_exception_handler(DatasetValidationError, _unprocessable_dataset)
    application.add_exception_handler(InsufficientDataError, _unprocessable_dataset)
    application.add_exception_handler(DatasetContextError, _unusable_database)
    application.add_exception_handler(RuleExecutionError, _rule_failed)
    application.add_exception_handler(AuditConsistencyError, _rule_failed)
    return application


app = create_app(ApiSettings.from_environment())
