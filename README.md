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
| Packaging | uv, Docker and Docker Compose |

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
on synthetic data: generate, validate, load into DuckDB, run six rules, and explore
findings, evidence, related transactions and vendor relationships in a web dashboard.
Cases support human review decisions and AI investigations (Groq), whose claims are
checked by a deterministic verifier before they appear as facts in a report.

| Component | Status |
|-----------|--------|
| Repository structure and Python packaging (uv, `pyproject.toml`) | Done |
| Shared rules config (`config/rules.yaml`) with a validated loader and tests | Done |
| CI: Ruff lint, Ruff format check, pytest on GitHub Actions | Done (backend only; the frontend is not checked in CI yet) |
| Synthetic data generator: six anomaly scenarios and two vendor-relationship patterns | Done |
| Validation and loading into DuckDB | Done |
| Deterministic audit rules (six) and audit engine | Done |
| Entity resolution and graph analysis | Done; exposed as a bounded relationship view (`GET /graph/vendor-relationships`) |
| Evaluation against ground truth | Done for the development split; test split pending |
| Cases and human review in SQLite | Done: cases, finding assignment, per-finding review workflow, append-only review and audit history |
| AI investigator and verifier | Done for one provider (Groq): read-only tools, structured claims, deterministic verifier, evidence-backed JSON/Markdown reports. Tested with a mocked model only |
| FastAPI service | Done for current scope: audit runs, cases, reviews, investigations, reports, explorer and graph data; no authentication |
| React frontend | Done for current scope: overview, findings explorer, vendor graph, case workspace; not yet in CI |
| Docker / Docker Compose | Done: backend and nginx-served frontend with health checks and a persistent SQLite volume. Tested with Docker Compose v5 on Podman 5.8; images are not built in CI |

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

By default the API audits datasets it generates from a seed. Optional environment
variables:

| Variable | Purpose |
|----------|---------|
| `AUDITGRAPH_FINANCIAL_DATABASE` | DuckDB file to audit as the "configured database" (opened read-only) |
| `AUDITGRAPH_APPLICATION_DATABASE` | SQLite file for cases, reviews and investigations; the directory must exist. Without it, case features return 409 |
| `AUDITGRAPH_RULES_PATH` | Another rules file |
| `GROQ_API_KEY` | Enables the AI investigator (never commit it; without it, investigations return 503) |
| `AUDITGRAPH_LLM_MODEL` | Groq model, default `llama-3.3-70b-versatile` |
| `AUDITGRAPH_LLM_TIMEOUT_SECONDS` | Provider timeout, default 60 |

For example, to enable cases with a local, git-ignored database:
`AUDITGRAPH_APPLICATION_DATABASE=data/application.sqlite uv run uvicorn src.api.app:app`.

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

Open http://localhost:5173, enter a seed (for example `7`) in the header and choose
**Run audit**. Every page then works on that dataset:

- **Overview**: totals, findings by rule, severity, vendor relationship indicators, and
  (separately) human review outcomes and recent case activity.
- **Findings**: filter by rule and severity; open a finding for its evidence, related
  transactions and the cases that contain it.
- **Vendor graph**: shared bank accounts, similar names and common approvers as computed
  by the backend, with confidence and provenance for each connection.
- **Cases**: the investigation workspace (evidence, AI reports with verified and
  rejected claims, human review decisions and history). Cases are created through the
  API (`POST /cases`, `POST /cases/{id}/findings`).

Ground truth is never sent to the browser. There is no sign-in yet: reviewer names are
recorded as entered.

**Frontend checks:**

```bash
cd frontend
npm run typecheck
npm test
npm run build
```

## Configuration

Shared audit rule parameters live in [config/rules.yaml](config/rules.yaml). The ₹100,000
approval threshold is defined there once. The data generator and the split-payment
detector both read it from there, and a test fails if the value is hardcoded in `src/`.

## Running with Docker

`docker compose` builds two images from the [Dockerfile](Dockerfile) and runs them with
read-only filesystems, as non-root users, bound to `127.0.0.1` only:

- **backend**: the FastAPI app on port 8000 (`/docs` for the API reference);
- **frontend**: the built React app served by nginx on port 8080, which forwards
  `/api/*` to the backend.

Start, check and stop:

```bash
cp .env.example .env                   # optional: settings and the Groq key (never committed)
docker compose up --build -d --wait    # build, start, and wait until both are healthy
docker compose ps                      # both services should show "healthy"
docker compose logs -f backend         # follow the API log
docker compose down                    # stop; cases and reviews are kept
docker compose down -v                 # stop and delete the case data volume
```

Then open http://localhost:8080.

Data and configuration:

- **Cases, reviews and investigations** (SQLite) live in the named volume
  `auditgraph_app-data` and survive `down` / `up`. `down -v` deletes them.
- **An analytical database** (optional) is mounted read-only from
  `AUDITGRAPH_FINANCIAL_DIR` (default `./data/processed`) at `/data/financial`. To try it:

  ```bash
  uv run python scripts/build_analytical_database.py --seed 7 data/processed/financial.duckdb
  AUDITGRAPH_FINANCIAL_DATABASE=/data/financial/financial.duckdb docker compose up -d --wait
  ```

- **Configuration** is read from the environment or `.env` (see [.env.example](.env.example)).
  `GROQ_API_KEY` is passed to the running container only: it is never copied into an
  image or used as a build argument, and `.dockerignore` keeps `.env` files out of the
  build context.
- **Health checks**: the backend checks `GET /health`; the frontend checks nginx's
  `/healthz`. The frontend starts only once the backend is healthy.
- To reach the API from another machine, set `AUDITGRAPH_ALLOWED_HOSTS` (see
  [docs/security.md](docs/security.md)) and change the port bindings.
