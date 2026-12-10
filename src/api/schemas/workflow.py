"""Schemas for investigations, activity, review summaries and related transactions."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from src.agents.report import InvestigationReport
from src.agents.verifier import VerificationReport
from src.api.schemas.audit import AuditRunRequest
from src.api.schemas.cases import Actor
from src.storage.application_db import CaseStatus, HistoryAction, ReviewStatus


class RunInvestigationRequest(BaseModel):
    """Run the AI investigator on one finding of a case.

    ``dataset`` names the analytical data the case was built from; the server checks it
    matches the case before any tool runs.
    """

    model_config = ConfigDict(extra="forbid")

    dataset: AuditRunRequest
    requested_by: Actor


InvestigationStatusName = Literal["completed", "provider_error", "malformed_response"]


class InvestigationSummaryResponse(BaseModel):
    investigation_id: str
    case_id: str
    finding_id: str
    requested_by: str
    status: InvestigationStatusName
    provider: str
    model: str
    prompt_version: str
    error: str | None
    created_at: datetime
    verified_claim_count: int
    rejected_claim_count: int
    not_verifiable_claim_count: int


class InvestigationResponse(InvestigationSummaryResponse):
    """A stored investigation. ``report`` exists only for completed runs.

    Everything in it is advice for a human reviewer: AI output is labelled unverified
    unless the deterministic verifier verified it, and no review decision is ever made
    by an investigation.
    """

    report: InvestigationReport | None
    verification: VerificationReport | None
    reply_excerpt: str | None


class ActivityEntryResponse(BaseModel):
    history_id: int
    case_id: str | None
    action: HistoryAction
    actor: str
    entity_type: str
    entity_id: str
    details: dict[str, Any]
    occurred_at: datetime


class ReviewSummaryResponse(BaseModel):
    """Human review outcomes recorded in cases - distinct from rule-raised anomalies."""

    finding_review_status_counts: dict[ReviewStatus, int]
    case_status_counts: dict[CaseStatus, int]
    reviewed_finding_count: int
    case_finding_count: int


class TransactionPage(BaseModel):
    items: list[dict[str, Any]]
    total: int
    truncated: bool


class RelatedTransactionsResponse(BaseModel):
    finding_id: str
    dataset_id: str
    purchase_orders: TransactionPage
    invoices: TransactionPage
    payments: TransactionPage
    note: str = (
        "Records the finding references, plus records one purchase order, invoice or "
        "payment link away from them."
    )
