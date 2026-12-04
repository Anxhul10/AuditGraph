# AuditGraph data dictionary

> **Status:** design document. No schema, generator or loader exists yet. This file
> defines what those components should implement. Items marked **Open question** need a
> decision before the schema is written; the proposed defaults are suggestions, not
> settled rules.

## Overview

The data is split into two zones that must never be mixed:

| Zone | Tables | Stored in | Who may read it |
|------|--------|-----------|-----------------|
| **Detector input** (financial data) | `vendors`, `employees`, `purchase_orders`, `invoices`, `payments`, `dataset_metadata` | DuckDB analytical database | Ingestion, audit engine, graph analysis, AI tools, API |
| **Evaluation only** | `ground_truth`, `generation_metadata` | Separate files under `data/ground_truth/` | Only `src/evaluation/evaluate.py` |

Financial tables carry no column, flag, naming pattern or ordering that reveals whether a
row was injected. Everything about injection lives in the evaluation zone.

## Conventions

| Topic | Convention |
|-------|------------|
| Identifiers | `VARCHAR`, opaque string IDs (e.g. `V000123`). IDs must not encode anomaly information. |
| Money | `DECIMAL(18, 2)`, in Indian rupees (INR). Never floating point. |
| Dates | `DATE` for calendar dates; `TIMESTAMP` for points in time. |
| Time zone | Timestamps are stored without a time zone and interpreted as IST. **Open question Q10.** |
| Text | `VARCHAR`, trimmed. Empty strings are not used in place of `NULL`. |
| Nullability | Columns are `NOT NULL` unless listed as nullable below. |
| Approval threshold | ₹100,000, defined only in `config/rules.yaml` (`settings.approval_limit`); never copied into the schema or data. |

Types are given as DuckDB SQL types.

## Entity relationships

```mermaid
erDiagram
    vendors ||--o{ purchase_orders : "issued to"
    vendors ||--o{ invoices : "bills"
    vendors ||--o{ payments : "receives"
    purchase_orders ||--o{ invoices : "billed against"
    invoices ||--o{ payments : "settled by"
    employees ||--o{ payments : "creates (creator_id)"
    employees ||--o{ payments : "approves (approver_id)"
```

- A vendor can have many purchase orders, invoices and payments.
- A purchase order can be billed by many invoices (partial billing is allowed).
- An invoice can be settled by many payments (instalments are allowed).
- Each payment has one creator and one approver, both employees.
- There is no direct link from purchase orders or invoices to employees.

## Detector-input tables

### `vendors`

Suppliers that can be paid.

| Column | Type | Null | Key | Description |
|--------|------|------|-----|-------------|
| `vendor_id` | `VARCHAR` | No | PK | Unique vendor identifier. |
| `name` | `VARCHAR` | No | | Registered vendor name, as recorded. Not normalised; similar or near-duplicate names are expected. |
| `bank_account` | `VARCHAR` | No | | Bank account identifier payments are sent to. Stored as text to keep leading zeros. **Not unique:** shared accounts are a planned risk pattern. |
| `tax_id` | `VARCHAR` | Yes | | Tax registration identifier (e.g. GSTIN or PAN). **Not unique.** Nullable pending Q3. |

### `employees`

People who create or approve payments.

| Column | Type | Null | Key | Description |
|--------|------|------|-----|-------------|
| `employee_id` | `VARCHAR` | No | PK | Unique employee identifier. |
| `name` | `VARCHAR` | No | | Employee name. |
| `department` | `VARCHAR` | No | | Department name. Free text vs fixed list: see Q8. |

### `purchase_orders`

Approved commitments to buy from a vendor.

| Column | Type | Null | Key | Description |
|--------|------|------|-----|-------------|
| `po_id` | `VARCHAR` | No | PK | Unique purchase order identifier. |
| `vendor_id` | `VARCHAR` | No | FK → `vendors.vendor_id` | Vendor the PO was issued to. |
| `approved_amount` | `DECIMAL(18,2)` | No | | Maximum amount approved for this PO, INR. Must be > 0. |
| `created_at` | `TIMESTAMP` | No | | When the PO was created. |

### `invoices`

Bills received from vendors.

| Column | Type | Null | Key | Description |
|--------|------|------|-----|-------------|
| `invoice_id` | `VARCHAR` | No | PK | Unique internal identifier for the invoice record. |
| `invoice_number` | `VARCHAR` | No | | Number printed on the vendor's invoice. **Required, but not unique:** duplicate invoices are a planned scenario, so no uniqueness constraint applies, not even per vendor. |
| `vendor_id` | `VARCHAR` | No | FK → `vendors.vendor_id` | Vendor that issued the invoice. |
| `po_id` | `VARCHAR` | Pending Q1 | FK → `purchase_orders.po_id` | Purchase order the invoice bills against. |
| `amount` | `DECIMAL(18,2)` | No | | Invoice total, INR. Must be > 0 (see Q6). |
| `invoice_date` | `DATE` | No | | Date on the invoice. |

`invoices.vendor_id` repeats information reachable through `po_id`. It is kept on purpose:
a mismatch between the invoice's vendor and its PO's vendor is evidence for detection, so
the schema does **not** enforce that they agree.

### `payments`

Money sent to vendors.

| Column | Type | Null | Key | Description |
|--------|------|------|-----|-------------|
| `payment_id` | `VARCHAR` | No | PK | Unique payment identifier. |
| `invoice_id` | `VARCHAR` | Pending Q2 | FK → `invoices.invoice_id` | Invoice this payment settles. |
| `vendor_id` | `VARCHAR` | No | FK → `vendors.vendor_id` | Vendor the payment was sent to. Not required to match the invoice's vendor (a mismatch is evidence). |
| `amount` | `DECIMAL(18,2)` | No | | Amount paid, INR. Must be > 0. |
| `approver_id` | `VARCHAR` | No | FK → `employees.employee_id` | Employee who approved the payment. |
| `creator_id` | `VARCHAR` | No | FK → `employees.employee_id` | Employee who created (entered) the payment. |
| `paid_at` | `TIMESTAMP` | No | | When the payment was made. |

The schema does **not** enforce `creator_id <> approver_id`. A payment created and approved
by the same person is a segregation-of-duties finding, so it must be storable.

### `dataset_metadata`

One row describing the dataset loaded into this DuckDB database. It holds only
information that is safe for detectors to see.

| Column | Type | Null | Key | Description |
|--------|------|------|-----|-------------|
| `dataset_id` | `VARCHAR` | No | PK | Unique identifier for this generated or imported dataset. Also written in the matching `generation_metadata` record so evaluation can pair findings with labels. |
| `source` | `VARCHAR` | No | | `synthetic` or `imported`. |
| `created_at` | `TIMESTAMP` | No | | When the dataset was produced. |
| `period_start` | `DATE` | No | | First business date covered. |
| `period_end` | `DATE` | No | | Last business date covered. |
| `schema_version` | `VARCHAR` | No | | Version of this data dictionary the data follows. |

The seed, generator settings and per-scenario counts are **not** stored here; see
`generation_metadata` and Q11.

## Evaluation-only tables

These are written by the generator to `data/ground_truth/`, never loaded into the DuckDB
analytical database, and read only by `src/evaluation/evaluate.py`.

### `ground_truth`

One row per entity affected by an injected scenario.

| Column | Type | Null | Key | Description |
|--------|------|------|-----|-------------|
| `scenario_id` | `VARCHAR` | No | PK (with `entity_id`) | Identifies one injected scenario instance. All rows of the same instance (e.g. the original and duplicate invoice) share this ID. |
| `entity_id` | `VARCHAR` | No | PK (with `scenario_id`) | ID of the affected record in a financial table. Which table: see Q12. |
| `anomaly_type` | `VARCHAR` | No | | One of the values listed below. |
| `injected` | `BOOLEAN` | No | | Meaning to be confirmed: see Q13. |

`entity_id` is a logical reference only. There is no database-level foreign key, because
the two zones are stored separately.

Planned `anomaly_type` values:

| Value | Scenario | Typical affected entities |
|-------|----------|---------------------------|
| `duplicate_invoice` | Duplicate invoices | invoices |
| `split_payment` | Payments split to stay below the approval threshold | payments |
| `three_way_mismatch` | PO, invoice and payment do not agree | purchase orders, invoices, payments |
| `vendor_outlier` | Vendor activity far outside normal patterns | vendors, payments |
| `segregation_of_duties` | Same employee creates and approves a payment | payments |
| `benford_deviation` | Leading-digit distribution deviates from Benford's Law | vendor or dataset level (see Q14) |
| `shared_bank_account` | Vendors sharing bank accounts and common approvers | vendors |
| `similar_vendor_name` | Similar vendor names with corroborating identifiers or transactions | vendors |

### `generation_metadata`

One record per generated dataset (e.g. a JSON file next to the ground-truth labels).

| Field | Type | Null | Description |
|-------|------|------|-------------|
| `dataset_id` | `VARCHAR` | No | Matches `dataset_metadata.dataset_id`. |
| `seed` | `BIGINT` | No | Random seed used by the generator. |
| `generator_version` | `VARCHAR` | No | Version of the generator code (e.g. Git commit). |
| `rules_config_sha256` | `VARCHAR` | No | Hash of `config/rules.yaml` at generation time, so evaluation can confirm the threshold used. |
| `row_counts` | `JSON` | No | Rows per financial table. |
| `scenario_counts` | `JSON` | No | Injected scenario instances per `anomaly_type`. |

## Business assumptions

These follow from the project requirements. Anything beyond them is listed under open
questions.

1. All amounts are in INR. There is no multi-currency handling.
2. Normal (non-anomalous) amounts follow a wide log-normal distribution with business
   bounds. The bounds are a generator setting, not a schema constraint.
3. The approval threshold is ₹100,000 and is read from `config/rules.yaml` by both the
   generator and the split-payment detector.
4. Every invoice has an `invoice_number`.
5. Constraints the anomalies need to break are **not** enforced by the schema:
   uniqueness of `invoice_number`, `creator_id <> approver_id`, matching vendors across
   PO, invoice and payment, payment totals not exceeding invoice or PO amounts, and
   uniqueness of `bank_account` and `tax_id`. The schema enforces only structural
   validity (types, required fields, primary keys, foreign keys, positive amounts).
6. An anomaly is not automatically fraud. Ground-truth labels mark injected *patterns*,
   not wrongdoing.
7. IDs are assigned after injection and in an order unrelated to it, so position or
   numbering cannot reveal injected rows (for example, injected rows must not all get the
   highest IDs).
8. Each DuckDB analytical database holds exactly one dataset (see Q9).

## Open questions

Each needs a decision before the schema and generator are written.

| # | Question | Proposed default | Why it matters |
|---|----------|------------------|----------------|
| Q1 | Can an invoice exist without a purchase order (`invoices.po_id` nullable)? | Nullable. Non-PO invoices exist in practice. | Three-way matching only applies to PO-backed invoices; "invoice without PO" could itself be a finding. |
| Q2 | Can a payment exist without an invoice (`payments.invoice_id` nullable)? | `NOT NULL` for now. | Advance or unreferenced payments are a separate risk pattern that is not in the six scenarios. |
| Q3 | Is `tax_id` always present? | Nullable. | Affects how strongly a missing tax ID can corroborate a similar-name match. |
| Q4 | What format do `bank_account` and `tax_id` use (e.g. account number + IFSC, GSTIN vs PAN)? | Opaque text; normalise (trim, uppercase) before comparing. | Shared-identifier detection depends on how values are compared. |
| Q5 | Are split payments split across several invoices, or several payments against one invoice? | Support both; generator choice to be decided in Phase 1. | Determines the detector's grouping key and time window. |
| Q6 | Are credit notes, refunds or reversals (negative or zero amounts) in scope? | Out of scope; all amounts > 0. | Negative amounts would distort Benford and outlier analysis. |
| Q7 | Do employees have roles or individual approval limits? | Not modelled. Only "creator = approver" is detectable. | Without them, "approved above own authority" cannot be detected. |
| Q8 | Is `department` a fixed list? | Fixed list chosen by the generator, stored as `VARCHAR`. | Affects grouping in outlier analysis. |
| Q9 | One dataset per database, or a `dataset_id` column on every financial table? | One dataset per database file; no `dataset_id` column on financial tables. | Simpler queries, and avoids cross-dataset mixing in rules. |
| Q10 | Time zone for `created_at` and `paid_at`? | Treat as IST, stored without a time zone. | Same-day or time-window rules depend on it. |
| Q11 | Should the seed be visible to detectors? | No. Store it only in `generation_metadata`. Detection is reproducible from the loaded data alone; with the seed and generator code, a component could regenerate the labels. | Prevents an indirect ground-truth leak. |
| Q12 | `entity_id` can point to rows in several tables. How is the table identified? | Add an `entity_type` column (`vendor`, `employee`, `purchase_order`, `invoice`, `payment`) **or** use table-unique ID prefixes. Needs a decision. | Without it, `V0001` (vendor) and an invoice ID could be confused during evaluation. |
| Q13 | What does `injected` mean if every ground-truth row is an injected anomaly? | Either drop it, or keep it to also record *near-miss* negatives (e.g. legitimate payments just under the threshold, `injected = false`) for measuring false positives. Needs a decision. | Changes how precision is computed. |
| Q14 | Benford deviation is a property of a group of amounts, not a single record. What does `entity_id` refer to for it? | The vendor whose amounts were manipulated. | Determines how Benford findings are matched to labels. |
| Q15 | Can one record appear in more than one scenario (e.g. a split payment that is also an SoD violation)? | Yes; the composite key `(scenario_id, entity_id)` allows it. | Affects per-scenario metrics. |
| Q16 | Are there status fields (cancelled PO, voided invoice, failed payment)? | Not modelled. | Cancelled records could otherwise look like duplicates or mismatches. |
