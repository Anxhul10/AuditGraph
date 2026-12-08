"""Request and response schemas for case management."""

from datetime import datetime
from typing import Annotated, Any, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from src.api.schemas.audit import AuditRunRequest
from src.audit.models import Finding
from src.storage.application_db import CaseStatus, HistoryAction, ReviewStatus

CASE_ID_PATTERN = r"^CASE-[0-9a-f]{12}$"

Actor = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
DatasetId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
FindingId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
Comment = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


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


class RecordReviewRequest(_Request):
    """A reviewer's decision on one finding.

    ``expected_status`` is the status the reviewer saw; if another reviewer has changed
    it since, the request is refused instead of overwriting their decision.
    ``confirmed_concern`` means the reviewer confirmed the control concern the finding
    raised. It is not a fraud determination.
    """

    reviewer: Actor
    decision: ReviewStatus
    expected_status: ReviewStatus
    comment: Comment


class CloseCaseRequest(_Request):
    closed_by: Actor
    reason: Comment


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
    review_status: ReviewStatus


class ReviewResponse(BaseModel):
    review_id: int
    case_id: str
    finding_id: str
    reviewer: str
    previous_status: ReviewStatus
    decision: ReviewStatus
    comment: str
    reviewed_at: datetime


class HistoryEntryResponse(BaseModel):
    history_id: int
    case_id: str | None
    action: HistoryAction
    actor: str
    entity_type: str
    entity_id: str
    details: dict[str, Any]
    occurred_at: datetime
