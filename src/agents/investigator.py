"""The AI investigator: gathers evidence with approved tools, asks an LLM for structured
claims, validates them, has them verified, and builds an evidence-backed report.

Workflow for one finding ID:

1. Check the finding is in scope (the tools refuse anything else).
2. Retrieve the finding, its evidence, related transactions and the named vendors'
   details and relationships through the read-only, allowlisted tools in
   ``src.agents.tools``. The model never calls tools or sees SQL; it only receives the
   tools' masked, bounded output.
3. Ask the LLM (``src.agents.llm``) for one JSON object matching
   ``InvestigatorResponse``.
4. Validate the reply with Pydantic. A reply about another finding, with extra fields
   (such as a review decision), or otherwise malformed is not used.
5. Check every claim with the deterministic ``ClaimVerifier``.
6.-7. Build the report (``src.agents.report``): only verified claims appear as facts;
   rejected and unsupported claims are listed with their reasons.

The investigator has no write access to anything: it cannot change financial data, and
it cannot record a review decision or change a finding's status. Its output is advice
for a human reviewer, who makes the decision. Persisting a run is the caller's job.

Provider failures and malformed replies do not raise; they produce an
``InvestigationResult`` with status ``provider_error`` or ``malformed_response`` and an
explanatory ``error``, so a failed run is recorded rather than lost.
"""

import json
import logging
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final

from pydantic import ValidationError

from src.agents.claims import InvestigatorResponse
from src.agents.llm import LLMClient, LLMError
from src.agents.report import EvidenceContext, InvestigationReport, build_report
from src.agents.tools import MAX_LIMIT, InvestigatorTools, ToolResult
from src.agents.verifier import ClaimVerifier, VerificationReport
from src.audit.models import EntityType, Finding

logger = logging.getLogger(__name__)

PROMPT_VERSION: Final = "investigator-v1"
MAX_VENDORS_IN_CONTEXT: Final = 3
MAX_PROMPT_CHARACTERS: Final = 200_000
MAX_REPLY_EXCERPT: Final = 2_000

SYSTEM_PROMPT: Final = """\
You are an assistant to a financial audit reviewer. You examine one anomaly raised by a
deterministic audit rule and describe what the stored records show.

Rules you must follow:
- Use only the data in the user message. Cite evidence IDs (E-...) and transaction IDs
  (purchase orders, invoices, payments) exactly as given. Never invent IDs or values.
- Every number in a statement must appear in that claim's numerical_values. A value
  copied from a record names source_record_id and source_field; a derived value must
  use the name of one of the finding's metrics.
- Use claim_type "interpretation" for opinions or possible explanations; they carry no
  numbers.
- An anomaly is not proof of wrongdoing. Do not accuse anyone and do not use words such
  as fraud, theft, bribery or collusion.
- You do not decide the outcome. recommended_action is a suggestion to the human
  reviewer and must be one of the allowed values.
- Reply with a single JSON object that matches the JSON Schema provided, and nothing else.
"""


class InvestigationStatus(StrEnum):
    COMPLETED = "completed"
    PROVIDER_ERROR = "provider_error"
    MALFORMED_RESPONSE = "malformed_response"


@dataclass(frozen=True)
class InvestigationResult:
    finding_id: str
    status: InvestigationStatus
    provider: str
    model: str
    prompt_version: str
    tool_calls: tuple[ToolResult, ...]
    response: InvestigatorResponse | None = None
    verification: VerificationReport | None = None
    report: InvestigationReport | None = None
    error: str | None = None
    reply_excerpt: str | None = None


class Investigator:
    def __init__(self, tools: InvestigatorTools, verifier: ClaimVerifier, client: LLMClient):
        self._tools = tools
        self._verifier = verifier
        self._client = client

    def investigate(self, finding_id: str, finding: Finding) -> InvestigationResult:
        """Investigate one finding (``finding`` is the stored copy for ``finding_id``).

        Raises:
            ToolRequestError: if the finding is not in this investigation's scope.
            ValueError: if ``finding`` does not match ``finding_id``.
        """
        if finding.finding_id != finding_id:
            raise ValueError("finding does not match finding_id")
        tool_calls, context = self._gather(finding_id, finding)
        base = {
            "finding_id": finding_id,
            "provider": self._client.provider,
            "model": self._client.model,
            "prompt_version": PROMPT_VERSION,
            "tool_calls": tool_calls,
        }
        user_prompt = build_user_prompt(tool_calls)

        try:
            reply = self._client.complete_json(SYSTEM_PROMPT, user_prompt)
        except LLMError as error:
            logger.warning("investigation of %s failed at the provider: %s", finding_id, error)
            return InvestigationResult(
                status=InvestigationStatus.PROVIDER_ERROR, error=str(error), **base
            )

        response, problem = parse_response(reply, finding_id)
        if response is None:
            logger.warning(
                "investigation of %s returned a malformed reply: %s", finding_id, problem
            )
            return InvestigationResult(
                status=InvestigationStatus.MALFORMED_RESPONSE,
                error=problem,
                reply_excerpt=reply[:MAX_REPLY_EXCERPT],
                **base,
            )

        verification = self._verifier.verify(response)
        report = build_report(
            finding=finding,
            context=context,
            response=response,
            verification=verification,
            provider=self._client.provider,
            model=self._client.model,
            prompt_version=PROMPT_VERSION,
        )
        return InvestigationResult(
            status=InvestigationStatus.COMPLETED,
            response=response,
            verification=verification,
            report=report,
            **base,
        )

    def _gather(
        self, finding_id: str, finding: Finding
    ) -> tuple[tuple[ToolResult, ...], EvidenceContext]:
        calls = [
            self._tools.call("get_finding", {"finding_id": finding_id}),
            self._tools.call(
                "get_finding_evidence", {"finding_id": finding_id, "limit": MAX_LIMIT}
            ),
            self._tools.call("get_related_transactions", {"finding_id": finding_id}),
        ]
        vendor_ids = sorted(
            {e.entity_id for e in finding.entities if e.entity_type is EntityType.VENDOR}
        )[:MAX_VENDORS_IN_CONTEXT]
        relationships = []
        for vendor_id in vendor_ids:
            calls.append(self._tools.call("get_vendor_details", {"vendor_id": vendor_id}))
            result = self._tools.call(
                "get_vendor_relationships", {"vendor_id": vendor_id, "limit": 10}
            )
            calls.append(result)
            relationships.append(result.data)
        context = EvidenceContext(
            related_transactions=calls[2].data, vendor_relationships=tuple(relationships)
        )
        return tuple(calls), context


def build_user_prompt(tool_calls: tuple[ToolResult, ...]) -> str:
    payload = {
        "instructions": "Describe this finding as structured claims for the reviewer.",
        "tool_results": [
            {"tool": call.tool, "arguments": call.arguments, "data": call.data}
            for call in tool_calls
        ],
        "response_json_schema": InvestigatorResponse.model_json_schema(),
    }
    prompt = json.dumps(payload, sort_keys=True)
    if len(prompt) > MAX_PROMPT_CHARACTERS:
        raise ValueError(f"investigation context exceeds {MAX_PROMPT_CHARACTERS} characters")
    return prompt


def parse_response(reply: str, finding_id: str) -> tuple[InvestigatorResponse | None, str | None]:
    """Validate the model's reply. Returns the response, or None and a reason."""
    try:
        data: Any = json.loads(reply)
    except json.JSONDecodeError as error:
        return None, f"the reply is not JSON ({error.msg} at position {error.pos})"
    if not isinstance(data, dict):
        return None, "the reply is not a JSON object"
    try:
        response = InvestigatorResponse.model_validate(data)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in item['loc']) or 'response'}: {item['msg']}"
            for item in error.errors()[:10]
        )
        return None, f"the reply does not match the claim schema: {problems}"
    if response.finding_id != finding_id:
        return None, f"the reply is about {response.finding_id}, not {finding_id}"
    return response, None
