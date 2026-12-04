"""Request and response schemas for the audit API.

Responses carry detector output only: rule summaries and findings with their evidence.
They have no field for ground truth or generation details such as the seed's labels.
"""

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.audit.models import Finding


class DatasetSource(StrEnum):
    GENERATED = "generated"
    DATABASE = "database"


class DatasetSize(StrEnum):
    SMALL = "small"
    STANDARD = "standard"


class AuditRunRequest(BaseModel):
    """Which dataset to audit.

    ``generated`` builds a synthetic dataset from ``seed``; ``database`` uses the
    analytical database the server was configured with.
    """

    model_config = ConfigDict(extra="forbid")

    source: DatasetSource
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    size: DatasetSize = DatasetSize.SMALL

    @model_validator(mode="after")
    def seed_matches_source(self) -> Self:
        if self.source is DatasetSource.GENERATED and self.seed is None:
            raise ValueError("seed is required when source is 'generated'")
        if self.source is DatasetSource.DATABASE and self.seed is not None:
            raise ValueError("seed is only allowed when source is 'generated'")
        return self


class RuleSummaryResponse(BaseModel):
    rule_id: str
    enabled: bool
    status: str
    finding_count: int
    runtime_seconds: float


class AuditRunResponse(BaseModel):
    dataset_id: str
    source: DatasetSource
    rule_summaries: list[RuleSummaryResponse]
    finding_count: int
    findings: list[Finding]


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str


class ErrorResponse(BaseModel):
    detail: str
    rule_id: str | None = None
