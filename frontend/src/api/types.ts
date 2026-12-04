/**
 * Types mirroring the backend's Pydantic response schemas
 * (src/api/schemas/audit.py and src/audit/models.py).
 *
 * Decimal amounts arrive as strings so no precision is lost; "kind" says how to read a value.
 */

export type Severity = "low" | "medium" | "high";
export type EntityType = "vendor" | "employee" | "purchase_order" | "invoice" | "payment";
export type SourceTable = "vendors" | "employees" | "purchase_orders" | "invoices" | "payments";
export type ValueKind =
  | "text"
  | "integer"
  | "decimal"
  | "float"
  | "boolean"
  | "date"
  | "datetime"
  | "null";

export interface TypedValue {
  value: string | number | boolean | null;
  kind: ValueKind;
}

export interface FieldValue extends TypedValue {
  field: string;
}

export interface Metric extends TypedValue {
  name: string;
}

export interface EntityReference {
  entity_type: EntityType;
  entity_id: string;
}

export interface Evidence {
  evidence_id: string;
  source_table: SourceTable;
  source_record_id: string;
  fields: FieldValue[];
  explanation: string;
}

export interface Finding {
  finding_id: string;
  rule_id: string;
  dataset_id: string;
  severity: Severity;
  risk_score: number;
  title: string;
  description: string;
  entities: EntityReference[];
  evidence: Evidence[];
  metrics: Metric[];
  detected_at: string | null;
}

export interface RuleSummary {
  rule_id: string;
  enabled: boolean;
  status: string;
  finding_count: number;
  runtime_seconds: number;
}

export type DatasetSource = "generated" | "database";
export type DatasetSize = "small" | "standard";

export type AuditRunRequest =
  | { source: "generated"; seed: number; size?: DatasetSize }
  | { source: "database" };

export interface AuditRunResponse {
  dataset_id: string;
  source: DatasetSource;
  rule_summaries: RuleSummary[];
  finding_count: number;
  findings: Finding[];
}

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
}
