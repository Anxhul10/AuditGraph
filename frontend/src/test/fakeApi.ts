/**
 * Test helpers: an ApiClient backed by a table of canned responses.
 * The data here exists only in tests; the application never contains findings.
 */
import { vi } from "vitest";

import { ApiClient } from "../api/client";
import type { AuditRunResponse, Finding } from "../api/types";

export type Handler = unknown | ((init: RequestInit | undefined) => { status: number; body: unknown });

export function respond(status: number, body: unknown): { status: number; body: unknown } {
  return { status, body };
}

/** Routes are "METHOD /path?query" (query optional); unknown routes return 404. */
export function fakeClient(routes: Record<string, Handler>) {
  const fetchMock = vi.fn(async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input).replace(/^\/api/, "");
    const method = init?.method ?? "GET";
    const path = url.split("?")[0];
    const handler = routes[`${method} ${url}`] ?? routes[`${method} ${path}`];
    if (handler === undefined) {
      return new Response(JSON.stringify({ detail: `no route for ${method} ${url}` }), { status: 404 });
    }
    const { status, body } =
      typeof handler === "function"
        ? (handler as (init: RequestInit | undefined) => { status: number; body: unknown })(init)
        : { status: 200, body: handler };
    return new Response(JSON.stringify(body), { status });
  });
  return { client: new ApiClient("/api", fetchMock), fetchMock };
}

export function finding(overrides: Partial<Finding> = {}): Finding {
  return {
    finding_id: "F-split_payments-0000000000000001",
    rule_id: "split_payments",
    dataset_id: "synthetic-7-test",
    severity: "high",
    risk_score: 0.85,
    title: "2 below-limit payments on invoice INV1",
    description: "Invoice INV1 was paid in 2 payments.",
    entities: [
      { entity_type: "vendor", entity_id: "V000001" },
      { entity_type: "payment", entity_id: "PAY1" },
    ],
    evidence: [
      {
        evidence_id: "E-0000000000000001",
        source_table: "payments",
        source_record_id: "PAY1",
        fields: [{ field: "amount", value: "81318.13", kind: "decimal" }],
        explanation: "Payment PAY1 is below the approval limit.",
      },
    ],
    metrics: [{ name: "payment_count", value: 2, kind: "integer" }],
    detected_at: null,
    ...overrides,
  };
}

export function auditRun(findings: Finding[]): AuditRunResponse {
  const rules = ["duplicate_invoices", "split_payments", "benford"];
  return {
    dataset_id: "synthetic-7-test",
    source: "generated",
    rule_summaries: rules.map((rule_id) => ({
      rule_id,
      enabled: true,
      status: "completed",
      finding_count: findings.filter((f) => f.rule_id === rule_id).length,
      runtime_seconds: 0.01,
    })),
    finding_count: findings.length,
    findings,
  };
}

export const SEED_7 = { source: "generated", seed: 7, size: "small" } as const;

export function storeDataset(dataset: unknown = SEED_7): void {
  window.localStorage.setItem("auditgraph.dataset", JSON.stringify(dataset));
}
