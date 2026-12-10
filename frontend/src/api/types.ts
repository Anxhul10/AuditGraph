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

// --- Cases and human review (src/api/schemas/cases.py) ---------------------------------

export type CaseStatus = "open" | "in_review" | "closed";
export type ReviewStatus =
  | "open"
  | "under_review"
  | "confirmed_concern"
  | "false_positive"
  | "closed";

export interface Case {
  case_id: string;
  dataset_id: string;
  title: string;
  status: CaseStatus;
  created_by: string;
  created_at: string;
  updated_at: string;
  finding_count: number;
}

export interface CaseFinding {
  finding: Finding;
  added_by: string;
  added_at: string;
  review_status: ReviewStatus;
}

export interface Review {
  review_id: number;
  case_id: string;
  finding_id: string;
  reviewer: string;
  previous_status: ReviewStatus;
  decision: ReviewStatus;
  comment: string;
  reviewed_at: string;
}

export interface RecordReviewRequest {
  reviewer: string;
  decision: ReviewStatus;
  expected_status: ReviewStatus;
  comment: string;
}

export type HistoryAction =
  | "case_created"
  | "finding_added"
  | "review_recorded"
  | "status_changed"
  | "investigation_recorded";

export interface HistoryEntry {
  history_id: number;
  case_id: string | null;
  action: HistoryAction;
  actor: string;
  entity_type: string;
  entity_id: string;
  details: Record<string, unknown>;
  occurred_at: string;
}

export interface ReviewSummary {
  finding_review_status_counts: Record<ReviewStatus, number>;
  case_status_counts: Record<CaseStatus, number>;
  reviewed_finding_count: number;
  case_finding_count: number;
}

// --- AI investigations (src/api/schemas/workflow.py, src/agents/report.py) ------------

export type InvestigationStatus = "completed" | "provider_error" | "malformed_response";
export type ClaimType = "record_fact" | "relationship" | "calculation" | "interpretation";
export type ClaimStatus = "verified" | "rejected" | "not_verifiable";

export interface VerifierIssue {
  reason: string;
  message: string;
  reference: string | null;
}

export interface ClaimVerdict {
  claim_id: string;
  claim_type: ClaimType;
  status: ClaimStatus;
  statement: string;
  issues: VerifierIssue[];
  checks_passed: string[];
  unverified_explanation: string;
}

export interface VerificationReport {
  finding_id: string;
  dataset_id: string;
  verified_claims: ClaimVerdict[];
  rejected_claims: ClaimVerdict[];
  not_verifiable_claims: ClaimVerdict[];
  recommendation: {
    action: string;
    accepted: boolean;
    issues: VerifierIssue[];
    unverified_rationale: string;
  };
  verified_by: "deterministic_verifier";
  note: string;
}

export interface ReportEvidenceReference {
  evidence_id: string;
  source_table: string;
  source_record_id: string;
  explanation: string;
}

export interface InvestigationReport {
  report_version: string;
  report_id: string;
  finding: {
    finding_id: string;
    dataset_id: string;
    rule_id: string;
    severity: Severity;
    risk_score: number;
    title: string;
    description: string;
  };
  verified_facts: {
    claim_id: string;
    claim_type: ClaimType;
    statement: string;
    supporting_evidence: ReportEvidenceReference[];
    supporting_transactions: string[];
    values: { name: string; value: string; unit: string; source: string | null }[];
    checks_passed: string[];
  }[];
  evidence_references: ReportEvidenceReference[];
  related_transactions: {
    table: string;
    record_id: string;
    referenced_by_finding: boolean;
    fields: Record<string, unknown>;
  }[];
  related_transactions_truncated: boolean;
  risk_indicators: {
    relationship_id: string;
    basis: string;
    vendor_ids: string[];
    risk_level: string;
    contributing: string[];
    explanations: string[];
  }[];
  ai_interpretation: {
    source: "interpretation" | "claim_explanation" | "recommendation_rationale";
    claim_id: string | null;
    text: string;
  }[];
  rejected_claims: {
    claim_id: string;
    claim_type: ClaimType;
    statement: string;
    unsupported: boolean;
    reasons: string[];
  }[];
  recommendation: {
    suggested_action: string;
    accepted_by_verifier: boolean;
    verifier_issues: string[];
    human_decision: string;
  };
  provenance: {
    provider: string;
    model: string;
    prompt_version: string;
    generated_by: "ai_investigator";
    verified_by: "deterministic_verifier";
  };
  disclaimer: string;
}

export interface InvestigationSummary {
  investigation_id: string;
  case_id: string;
  finding_id: string;
  requested_by: string;
  status: InvestigationStatus;
  provider: string;
  model: string;
  prompt_version: string;
  error: string | null;
  created_at: string;
  verified_claim_count: number;
  rejected_claim_count: number;
  not_verifiable_claim_count: number;
}

export interface Investigation extends InvestigationSummary {
  report: InvestigationReport | null;
  verification: VerificationReport | null;
  reply_excerpt: string | null;
}

// --- Explorer data (src/api/routes/explore.py, src/graph/view.py) ----------------------

export interface TransactionPage {
  items: Record<string, string | number | boolean | null>[];
  total: number;
  truncated: boolean;
}

export interface RelatedTransactions {
  finding_id: string;
  dataset_id: string;
  purchase_orders: TransactionPage;
  invoices: TransactionPage;
  payments: TransactionPage;
  note: string;
}

export type GraphNodeType = "vendor" | "employee" | "bank_account";
export type GraphEdgeType = "has_bank_account" | "similar_name" | "approved_payments_to";

export interface GraphNode {
  id: string;
  node_type: GraphNodeType;
  entity_id: string;
  label: string;
  department: string | null;
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  edge_type: GraphEdgeType;
  match: "exact" | "fuzzy";
  confidence: number;
  provenance: string;
  source_refs: string[];
  source_ref_count: number;
  status: string | null;
  similarity: number | null;
  corroborating_evidence: string[];
  conflicting_evidence: string[];
  payment_count: number | null;
  total_amount: string | null;
}

export interface RelationshipSummary {
  relationship_id: string;
  basis: string;
  vendor_ids: string[];
  vendor_names: (string | null)[];
  risk_level: "low" | "medium" | "high";
  components: { component: string; score: number; contributes: boolean; explanation: string }[];
}

export interface VendorRelationshipView {
  dataset_id: string;
  nodes: GraphNode[];
  edges: GraphEdge[];
  relationships: RelationshipSummary[];
  relationships_total: number;
  truncated: boolean;
  note: string;
}
