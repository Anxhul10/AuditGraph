# AuditGraph

AuditGraph is an AI-assisted financial audit and risk intelligence platform. It detects
suspicious transaction patterns with deterministic, reproducible audit rules, identifies
potentially risky vendor relationships, and produces evidence-backed investigation reports
for human review.

> An anomaly is not automatically fraud. Every finding is evidence for a human reviewer.

## Status

Early development — project scaffolding only.

## Development setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

## Configuration

Shared audit rules live in `config/rules.yaml`. The ₹100,000 approval threshold is defined
there once and read by every component that needs it.
