# AuditGraph architecture

> **Status:** this document describes the *intended* design. Apart from the shared
> rules configuration (`config/rules.yaml` and `src/config.py`), none of the components
> below are implemented yet. See the status table in the [README](../README.md).

## Data flow

```mermaid
flowchart TD
    A[Synthetic financial data] --> B[Validation and loading]
    B --> C[DuckDB audit engine]
    C --> D[Entity resolution and graph analysis]
    C --> E[Findings and evidence]
    D --> E
    E --> F[AI investigator + deterministic verifier]
    F --> G[FastAPI]
    G --> H[React dashboard]
    H --> I[Human review]
    I -->|decisions recorded| G

    A -. ground-truth labels .-> GT[(data/ground_truth)]
    GT -. read only by .-> EV[src/evaluation/evaluate.py]
    E -. findings .-> EV
```

| Stage | Responsibility | Planned location |
|-------|----------------|------------------|
| Synthetic financial data | Seeded generator for vendors, employees, purchase orders, invoices and payments, with controlled injected anomalies. Writes ground-truth labels separately. | `src/generate/` |
| Validation and loading | Validate generated or imported records against Pydantic schemas, reject invalid input with explicit errors, load into DuckDB. | `src/ingestion/`, `src/storage/` |
| DuckDB audit engine | Run deterministic SQL rules and statistical tests; emit findings with links to the records involved. | `src/audit/`, `src/audit/rules/` |
| Entity resolution and graph analysis | Match similar vendor names (RapidFuzz), build vendor–employee–bank-account graphs (NetworkX), flag shared identifiers and suspicious clusters. | `src/graph/` |
| Findings and evidence | Store each finding with its rule ID, parameters, and the record IDs and values it rests on. | `src/storage/` |
| AI investigator + deterministic verifier | LLM drafts a case narrative using read-only tools; a deterministic verifier checks each claim against stored evidence. | `src/agents/` |
| FastAPI | Serve cases, findings, evidence and review actions. | `src/api/` |
| React dashboard | Overview, findings explorer, vendor relationship graph (ECharts) and case workspace. Layout components hold no business logic; the frontend draws only relationships the backend supplies. | `frontend/` |
| Human review | A reviewer moves each finding in a case through the review workflow below; every decision is recorded and kept. | SQLite via `src/api/` |

## DuckDB versus SQLite

The two databases have separate jobs and are never used interchangeably.

**DuckDB — financial analytical data**

- Tables: `vendors`, `employees`, `purchase_orders`, `invoices`, `payments`.
- Columnar and built for scans, joins and aggregations over many transactions, which is
  what audit rules do (e.g. grouping payments by vendor and approver over a time window).
- Treated as read-only by detection: rules query it and never modify it.
- Can be rebuilt at any time from the generator (or source files) and a seed.

**SQLite — application state**

- Tables: `cases`, `case_findings`, `reviews`, `audit_history`.
- Row-oriented and transactional, suited to many small inserts and updates as reviewers
  work through cases.
- Holds what people did and decided. This cannot be regenerated, so it is kept apart
  from data that can.

Keeping them separate means analytical data can be dropped and rebuilt without losing
review history, and review activity never changes the data that findings were derived
from.

## Human review workflow

Each finding in a case has a review status. It starts at `open` and changes only when a
person records a review (`POST /cases/{case_id}/findings/{finding_id}/reviews`):

| From | Allowed next statuses |
|------|-----------------------|
| `open` | `under_review` |
| `under_review` | `open`, `confirmed_concern`, `false_positive` |
| `confirmed_concern` | `under_review`, `closed` |
| `false_positive` | `under_review`, `closed` |
| `closed` | `under_review` (reopen) |

- Every review is a new row in `reviews` with the reviewer, previous and new status, a
  required comment, the server's timestamp, and the case and finding it concerns. The
  current status is the latest review's. Rows are never updated or deleted (database
  triggers enforce this, as for `audit_history`), so reopening a finding adds to its
  history rather than replacing it.
- A review names the status the reviewer saw (`expected_status`). If another reviewer has
  changed it since, the request is refused (409) instead of overwriting their decision.
- A finding reaches `closed` only after a human conclusion (`confirmed_concern` or
  `false_positive`), and a case can be closed only when all of its findings are closed.
- Nothing sets a review status automatically: not the audit rules, not risk scores, and
  not adding findings to a case. There is no fraud status. `confirmed_concern` means a
  reviewer confirmed the control concern the finding raised; deciding whether anything
  amounts to fraud is outside this system.
- Each review and case status change also writes an `audit_history` entry in the same
  transaction (`GET /cases/{case_id}/history`).
- Reviewer identity is taken from the request body. There is no authentication yet, so
  it is recorded as given and not verified.

## Why audit detection is deterministic

Audit findings have to be defensible. A reviewer, auditor or regulator must be able to
ask "why was this flagged?" and get the same answer every time.

- **Reproducible.** The same data and the same `config/rules.yaml` always produce the same
  findings. Synthetic data uses seeded random generators, so whole runs can be repeated.
- **Explainable.** Each finding comes from a named SQL rule or statistical test with
  explicit parameters (such as the ₹100,000 approval threshold), and records the IDs of
  the rows that triggered it.
- **Testable.** Deterministic rules can be unit-tested against small hand-built datasets
  with known expected output.
- **Measurable.** Precision and recall against ground truth only mean something if
  detection does not vary between runs.

The LLM is therefore not part of detection. It works downstream, on findings that already
exist.

Thresholds are defined once in `config/rules.yaml`. The generator (to place split
payments just below the threshold) and the split-payment detector (to look for them) both
read the same value, so they cannot drift apart.

## Why ground truth is isolated

The generator knows which records it altered to create each anomaly. Those labels are the
ground truth used to measure detection quality.

- If detectors could see the labels, even indirectly, evaluation would measure leakage
  rather than detection, and the metrics would be meaningless.
- Ground truth is therefore stored separately (`data/ground_truth/`, never in the DuckDB
  analytical database), and **only `src/evaluation/evaluate.py` may load it**.
- Evaluation compares stored findings with the labels after detection has finished;
  nothing flows back from evaluation into detection.
- Generated labels are ignored by Git (`data/**` in `.gitignore`), so they are rebuilt
  from a seed rather than committed.

Metrics are reported only when they come from an actual evaluation run. They are never
estimated or invented.

## Why AI claims require verification

Language models can produce fluent statements that the data does not support: wrong
amounts, invented invoice numbers, or relationships that do not exist. In an audit
context an unsupported claim is worse than no claim.

The planned controls:

1. **Read-only, approved tools** (implemented in `src/agents/tools.py`; no model is
   connected yet). The investigator can request only five allowlisted tools, by name with
   JSON arguments: `get_finding`, `get_finding_evidence`, `get_related_transactions`,
   `get_vendor_details` and `get_vendor_relationships`.
   - Arguments are validated strictly (unknown fields, wrong types, malformed IDs and
     out-of-range limits are refused).
   - Tools run only fixed, parameterised `SELECT` statements; there is no SQL input and
     no write path.
   - Each tool set is scoped to one case's findings, the vendors they name, and vendors
     one shared-identifier or similar-name link away. Out-of-scope and nonexistent
     records get the same refusal.
   - Setup fails if the analytical database holds any table beyond the detector inputs,
     so ground truth can never be read.
   - Results are JSON-ready, paged (at most 50 items per list, with totals), with
     strings and whole results size-capped. Bank-account and tax-ID values are replaced
     by stable references, and employee names are left out.
2. **Structured claims** (Pydantic models in `src/agents/claims.py`). An
   `InvestigatorResponse` names one finding and lists claims. Each claim has a type
   (`record_fact`, `relationship`, `calculation` or `interpretation`), a statement, the
   evidence and transaction IDs it cites, any numerical values (with unit, and the
   source record and field for quoted values), and an explanation.
   - Every response is fixed as `generated_by: ai_investigator` and
     `verification_status: unverified`; a model cannot mark its output verified.
   - Each claim gets a computed `support_status`. A factual claim citing nothing, or
     quoting a value without its source record and field, is `unsupported`;
     interpretations are never treated as fact and may not carry numbers.
   - `recommended_action` is one of a closed list of review steps for the human
     reviewer (for example `review_approval_records`). None changes a review status or
     acts against a vendor or employee.
   - Accusatory wording (such as "fraud" or "kickback") is rejected.
3. **Deterministic verification** (`src/agents/verifier.py`). Ordinary code checks each
   claim against the case's stored findings and the analytical database, and returns
   verified, rejected and not-verifiable (interpretation) claims separately, each
   rejection with explicit reasons. A claim is verified only if:
   - its finding is in scope, and every evidence ID exists and belongs to that finding;
   - every transaction ID exists and is related to the finding (referenced by it, or
     one purchase order, invoice or payment link away);
   - every quoted value equals the named field of a cited record exactly (money in
     INR), and every derived value equals the finding's stored metric of that name;
   - every record ID, date and number in the statement is a declared value or appears
     in the cited records;
   - its type suits the finding's rule and it cites enough records (two for a
     relationship).

   The recommended action must be allowed and suit the finding (for example, comparing
   with a purchase order needs a related one); escalation needs at least one verified
   claim. The verifier does not judge the statement's wording or the explanations,
   which stay labelled unverified.
4. **Human decision.** The reviewer sees verified claims alongside the raw evidence and
   makes the call. AI output is an aid to review, never a verdict.

### Investigation workflow (`src/agents/investigator.py`)

For one finding in a case, the investigator calls the read-only tools itself (finding,
evidence, related transactions, and the named vendors' details and relationships), sends
their masked, bounded output to the model in a single request, and validates the JSON
reply against `InvestigatorResponse`. The model is never given tools, SQL or write
access. Replies with extra fields (such as a review decision or `verified: true`), about
another finding, or otherwise malformed are not used. Provider configuration lives in
`src/agents/llm.py` and comes only from environment variables (`GROQ_API_KEY`, ...).

Every run, including provider failures and malformed replies, is stored append-only in
the SQLite `investigations` table with an `audit_history` entry. A run never changes a
finding's review status.

### Reports (`src/agents/report.py`)

A report is built from the stored finding, the tool data the model saw, the model's
response and the verifier's report, and nothing else, so the same inputs always give
the same JSON and Markdown (its `report_id` is a digest of the inputs). Verified facts
list their supporting evidence and transactions; AI interpretation, explanations and the
recommendation rationale are labelled unverified; rejected and unsupported claims are
listed with the verifier's reasons. The recommended action is presented as a suggestion,
with the decision left to a human reviewer, and the rendered report is checked never to
call an anomaly confirmed fraud. Model text is escaped so it cannot add links or HTML.

This keeps the AI layer useful for summarising and connecting findings while making sure
every statement shown to a reviewer can be traced to a record.

## Principles

- An anomaly is not automatically fraud. Findings are evidence for review, not accusations.
- Detection is deterministic; AI is advisory and verified.
- Ground truth is visible only to evaluation.
- Analytical data is rebuildable; human decisions are durable.
