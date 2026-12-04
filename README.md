# AuditGraph

AuditGraph is an AI-assisted financial audit and risk intelligence platform, currently in
early development. It is designed to detect suspicious transaction patterns with
deterministic audit rules, surface potentially risky vendor relationships through entity
resolution and graph analysis, and produce evidence-backed investigation reports that a
human reviewer accepts or rejects.

> An anomaly is not automatically fraud. AuditGraph produces findings and evidence for a
> human reviewer; it does not make fraud determinations.

## Problem statement

Accounts-payable fraud and control failures — duplicate invoices, payments split to stay
under an approval limit, mismatches between purchase orders, invoices and payments,
conflicts of duty, and shell or related vendors — are usually found by manual sampling or
by rule engines that flag issues without explaining them. Auditors then have to rebuild
the evidence trail by hand, and AI assistants that summarise such data can state things
that the underlying records do not support.

## Proposed solution

AuditGraph combines three layers, each with a clear responsibility:

1. **Deterministic detection.** SQL rules on DuckDB plus statistical tests produce
   reproducible findings, each linked to the exact records that triggered it.
2. **Relationship analysis.** Fuzzy entity resolution (RapidFuzz) and graph analysis
   (NetworkX) connect vendors through shared bank accounts, approvers and similar names.
3. **Verified AI investigation.** An LLM investigator drafts case narratives using only
   approved read-only tools. A deterministic verifier checks every claim against stored
   evidence before it reaches the reviewer.

Detection quality will be measured against synthetic data with known, injected
anomalies. The planned anomaly scenarios are:

| # | Scenario |
|---|----------|
| 1 | Duplicate invoices |
| 2 | Split payments below the approval threshold |
| 3 | Three-way mismatch between purchase order, invoice and payment |
| 4 | Vendor outliers |
| 5 | Segregation-of-duties violations |
| 6 | Benford's Law deviation |

Plus two vendor-relationship patterns: vendors sharing bank-account identifiers and
approvers, and similar vendor names with corroborating identifiers or transactions.

## Technology stack

| Area | Technology |
|------|------------|
| Language | Python 3.12+ |
| Data processing | pandas, NumPy, SciPy |
| Analytical store and audit rules | DuckDB, SQL |
| Application store | SQLite |
| API and validation | FastAPI, Pydantic |
| Entity resolution | RapidFuzz *(planned)* |
| Graph analysis | NetworkX *(planned)* |
| AI investigator | Gemini or Groq *(planned)* |
| Frontend | React, TypeScript, Vite, ECharts *(planned)* |
| Quality | pytest, pytest-cov, Ruff, GitHub Actions |
| Packaging | uv, Docker and Docker Compose *(Docker planned)* |

## High-level architecture

```
Synthetic financial data
  → Validation and loading
  → DuckDB audit engine
  → Entity resolution and graph analysis
  → Findings and evidence
  → AI investigator + deterministic verifier
  → FastAPI
  → React dashboard
  → Human review
```

- **DuckDB** holds the financial analytical data: vendors, employees, purchase orders,
  invoices and payments.
- **SQLite** holds application state: cases, case findings, reviews and audit history.
- **Ground-truth labels** are kept separate and are read only by the evaluation module.

See [docs/architecture.md](docs/architecture.md) for the full design and the reasoning
behind it.

## Current development status

AuditGraph is at the **scaffolding stage**. None of the audit, graph, AI, API or
frontend features exist yet.

| Component | Status |
|-----------|--------|
| Repository structure and Python packaging (uv, `pyproject.toml`) | Done |
| Shared rules config (`config/rules.yaml`) with a validated loader and tests | Done |
| CI: Ruff lint, Ruff format check, pytest on GitHub Actions | Done |
| Synthetic data generator with injected anomalies | Not started |
| Validation and loading into DuckDB | Not started |
| Deterministic audit rules | Not started |
| Entity resolution and graph analysis | Not started |
| Evaluation against ground truth | Not started |
| Cases and reviews in SQLite | Not started |
| AI investigator and verifier | Not started |
| FastAPI service | Not started |
| React dashboard | Not started |
| Docker / Docker Compose | Not started |

No detection metrics are reported because no detectors exist yet.

## Local setup

Requirements: [uv](https://docs.astral.sh/uv/) and Git. uv installs the Python version
pinned in `.python-version` (3.12) if it is not already available.

```bash
git clone git@github.com:Anxhul10/AuditGraph.git
cd AuditGraph
uv sync
```

`uv sync` creates `.venv/` if needed and installs runtime and development dependencies
from `uv.lock`.

## Testing

```bash
uv run pytest            # run the test suite
uv run pytest --cov      # with coverage for src/
uv run ruff check .      # lint
uv run ruff format --check .   # formatting check (use `ruff format .` to apply)
```

CI runs the same checks on every push and pull request to `main`; see
[.github/workflows/ci.yml](.github/workflows/ci.yml).

## Frontend

A React + TypeScript + Vite app in `frontend/` (Node.js 22.12 or newer). It currently has
one page that runs the audit on a generated dataset and lists findings with their
evidence.

```bash
cd frontend
cp .env.example .env.local   # sets VITE_API_BASE_URL and the dev proxy target
npm install
npm run dev                  # http://localhost:5173
npm run typecheck
npm test
npm run build
```

`VITE_API_BASE_URL` is required; the app shows a configuration error without it. In
development the Vite server forwards `/api/*` to `VITE_DEV_PROXY_TARGET`. The backend API
must be running there for the page to show findings.

## Configuration

Shared audit rule parameters live in [config/rules.yaml](config/rules.yaml). The ₹100,000
approval threshold is defined there once. The planned data generator and split-payment
detector will both read it from there, and a test fails if the value is hardcoded in
`src/`.
