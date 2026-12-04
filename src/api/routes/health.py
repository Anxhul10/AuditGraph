from importlib.metadata import version

from fastapi import APIRouter

from src.api.schemas.audit import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", service="auditgraph", version=version("auditgraph"))
