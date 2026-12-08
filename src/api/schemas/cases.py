"""Request and response schemas for case management."""

from datetime import datetime
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from src.api.schemas.audit import AuditRunRequest
from src.audit.models import Finding
from src.storage.application_db import CaseStatus

CASE_ID_PATTERN = r"^CASE-[0-9a-f]{12}$"

Actor = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
DatasetId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
FindingId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CreateCaseRequest(_Request):
    title: Title
    dataset_id: DatasetId
    created_by: Actor


class AssignFindingsRequest(_Request):
    """Finding IDs to attach, plus the dataset they come from.

    The server re-runs the deterministic audit on ``dataset`` and stores its own copy of
    each finding, so a client cannot submit altered findings.
    """

    dataset: AuditRunRequest
    finding_ids: list[FindingId] = Field(min_length=1, max_length=500)
    assigned_by: Actor

    @model_validator(mode="after")
    def finding_ids_are_unique(self) -> Self:
        repeated = sorted({i for i in self.finding_ids if self.finding_ids.count(i) > 1})
        if repeated:
            raise ValueError(f"finding_ids repeat: {repeated}")
        return self


class CaseResponse(BaseModel):
    case_id: str
    dataset_id: str
    title: str
    status: CaseStatus
    created_by: str
    created_at: datetime
    updated_at: datetime
    finding_count: int


class AssignFindingsResponse(BaseModel):
    case_id: str
    assigned_finding_ids: list[str]


class CaseFindingResponse(BaseModel):
    finding: Finding
    added_by: str
    added_at: datetime
