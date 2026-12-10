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

AuditGraph is in **early development**. The deterministic audit pipeline runs end to end
on synthetic data: generate, validate, load into DuckDB, run six rules, and show findings
with evidence through the API and a basic web page. Vendor graph analysis runs as library
code, and cases with human review are available through the API. The AI investigator's
read-only tools exist; no model is connected yet.

| Component | Status |
|-----------|--------|
| Repository structure and Python packaging (uv, `pyproject.toml`) | Done |
| Shared rules config (`config/rules.yaml`) with a validated loader and tests | Done |
| CI: Ruff lint, Ruff format check, pytest on GitHub Actions | Done (backend only; the frontend is not checked in CI yet) |
| Synthetic data generator: six anomaly scenarios and two vendor-relationship patterns | Done |
| Validation and loading into DuckDB | Done |
| Deterministic audit rules (six) and audit engine | Done |
| Entity resolution and graph analysis | Done as library code (`src/graph/`); not yet exposed through the API |
| Evaluation against ground truth | Done for the development split; test split pending |
| Cases and human review in SQLite | Done: cases, finding assignment, per-finding review workflow, append-only review and audit history |
| AI investigator and verifier | Partial: allowlisted read-only investigator tools and structured claim models; no LLM or verifier yet |
| FastAPI service | Partial: health, audit runs, cases, reviews and case history; no authentication |
| React frontend | Partial: one findings page; no dashboard |
| Docker / Docker Compose | Not started |

Development-split results on synthetic data are in [docs/benchmark.md](docs/benchmark.md).
They describe behaviour on AuditGraph's own generated data, not performance on real
ledgers, and the detectors have not been independently validated.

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

## Running the application locally

The backend (FastAPI) and the frontend (React + Vite, Node.js 22.12 or newer) run as two
processes. Use two terminals from the repository root.

**1. Backend API** on http://127.0.0.1:8000:

```bash
uv sync
uv run uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Check it with `curl http://127.0.0.1:8000/health`. Interactive API docs are at
http://127.0.0.1:8000/docs.

By default the API audits datasets it generates from a seed. To also audit a stored
analytical database, set `AUDITGRAPH_FINANCIAL_DATABASE` to the path of a DuckDB file
before starting it. Optionally set `AUDITGRAPH_RULES_PATH` to use another rules file.

**2. Frontend** on http://localhost:5173:

```bash
cd frontend
cp .env.example .env.local   # first time only
npm install                  # first time only
npm run dev
```

`.env.local` sets two variables:

- `VITE_API_BASE_URL=/api` is the base URL the browser calls. It is required; the app
  shows a configuration error without it.
- `VITE_DEV_PROXY_TARGET=http://localhost:8000` is where the Vite dev server forwards
  `/api/*`. With the proxy, the backend needs no cross-origin (CORS) setup.

Open http://localhost:5173, enter a seed (for example `7`) and choose **Run audit**. The
page shows each finding's ID, rule, severity, description and evidence references;
**Show evidence** lists the quoted record fields and metrics. Ground truth is never sent
to the browser.

**Frontend checks:**

```bash
cd frontend
npm run typecheck
npm test
npm run build
```

## Configuration

Shared audit rule parameters live in [config/rules.yaml](config/rules.yaml). The ₹100,000
approval threshold is defined there once. The planned data generator and split-payment
detector will both read it from there, and a test fails if the value is hardcoded in
`src/`.
