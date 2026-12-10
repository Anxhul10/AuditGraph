# Security notes

AuditGraph is a single-user, local application with **no authentication**. These notes
record how it limits exposure within that design, what the security review of
December 2026 found, and what remains open.

## Protections in place

| Area | Protection |
|------|------------|
| Network exposure | Docker publishes ports on `127.0.0.1` only. The API answers only to host names in `AUDITGRAPH_ALLOWED_HOSTS` (default `localhost,127.0.0.1`), which blocks DNS-rebinding attacks from web pages. |
| Cross-site requests | JSON bodies must be sent as `application/json`, so plain cross-site form posts are refused (422). No CORS origins are allowed. |
| Response headers | API: `nosniff`, `Cache-Control: no-store`, `frame-ancestors 'none'`, `no-referrer`. nginx adds a Content-Security-Policy for the dashboard. |
| Input validation | Every request body is a Pydantic model that rejects unknown fields; IDs, text lengths, list sizes, seeds and limits are bounded. Path IDs use strict patterns. |
| SQL | All SQL is fixed text with bound parameters. Table and column names come only from the schema constants in `src/storage/analytical_db.py`, never from requests. |
| Database access | The API opens the analytical DuckDB file read-only; an unreadable or corrupt file gives 503 without revealing its path. SQLite audit history, reviews and investigations are append-only (triggers abort `UPDATE`/`DELETE`). |
| AI tools | The model receives tool output only; it cannot call tools, run SQL or write anything. Tools are allowlisted, argument-validated, scoped to one case and size-bounded; bank-account and tax-ID values are masked; employee names are not sent. Replies are schema-validated, and every claim is checked by the deterministic verifier. |
| Secrets | `GROQ_API_KEY` is read from the environment only, never logged or included in errors, and never built into an image. `.env` files are ignored by Git and Docker. `VITE_*` variables are public by design and must never hold secrets. |
| Ground truth | Only `src/evaluation/evaluate.py` loads it. The analytical database refuses ground-truth tables, and the AI tools and verifier refuse to start if one is present. API responses are tested for ground-truth keys. |
| Reports | Model text is escaped in Markdown (no links, HTML or headings), reports are checked never to call an anomaly confirmed fraud, and the Markdown endpoint is served with `nosniff`. |
| Frontend | React escapes all text (no `innerHTML`), path segments are URL-encoded, the API base URL is validated, and only the dataset choice and reviewer name are kept in `localStorage`. |

## Review findings (December 2026)

| Finding | Severity | Fix |
|---------|----------|-----|
| API accepted any `Host` header, so a malicious page could use DNS rebinding to read data from, or start paid AI investigations on, a locally running API. | High for the local threat model | Host allowlist (`src/api/security.py`), tested. |
| An unreadable analytical database file raised an unhandled error (HTTP 500, stack trace in logs). | Low | One read-only opener returns 503 for missing, unreadable or corrupt files, tested. |
| API responses had no `nosniff` or `no-store` headers when called directly. | Low | Security header middleware, tested. |
| SQLite connections failed when FastAPI used a different worker thread (found in the previous task). | Availability | Per-request connections may cross threads; tested. |
| nginx kept a stale backend address after the backend container was recreated (HTTP 502). | Availability | nginx re-resolves the backend through the network's DNS. |

Checked and found sound: YAML loading (safe loader), SQL construction, cross-site form
posts, secret-shaped strings in Git history (none), frontend HTML injection, ground-truth
references outside evaluation, and masking of identifiers in AI context and graph data.

## Remaining limitations

- **No authentication or authorisation.** Anyone who can reach the API can read all data,
  record review decisions under any name, and start AI investigations (which cost money
  with a real key). Keep it on `localhost`; add authentication before any shared use.
- **No rate limiting.** Audit, graph and transaction requests regenerate or re-audit a
  dataset each time, and investigations call the LLM provider.
- **Prompt injection.** Vendor names and other record text reach the model. Its output
  cannot act on anything and factual claims must pass the verifier, but AI
  interpretation text could still be misleading; it is always labelled unverified.
- **Plain HTTP.** Docker serves HTTP on loopback. Use a TLS-terminating proxy for any
  other deployment.
- **Request size** is limited by nginx (1 MB) in Docker, but not when the API is called
  directly.
