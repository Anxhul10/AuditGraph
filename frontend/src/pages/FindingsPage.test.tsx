import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { ApiError } from "../api/client";
import type { AuditRunResponse, Finding } from "../api/types";
import { FindingsPage } from "./FindingsPage";

// ECharts needs a real canvas; the chart itself is not under test here.
vi.mock("../components/RuleSummaryChart", () => ({
  RuleSummaryChart: ({ summaries }: { summaries: unknown[] }) => (
    <div data-testid="chart">{summaries.length} rules</div>
  ),
}));

afterEach(cleanup);

// Test data only - the application itself never contains findings.
const FINDING: Finding = {
  finding_id: "F-duplicate_invoices-1",
  rule_id: "duplicate_invoices",
  dataset_id: "synthetic-7-test",
  severity: "high",
  risk_score: 0.9,
  title: "Invoice number ABC-1 used 2 times by V000001",
  description: "Vendor V000001 has 2 invoice records with invoice number 'ABC-1'.",
  entities: [
    { entity_type: "vendor", entity_id: "V000001" },
    { entity_type: "invoice", entity_id: "INV000001" },
  ],
  evidence: [
    {
      evidence_id: "E-1",
      source_table: "invoices",
      source_record_id: "INV000001",
      fields: [
        { field: "invoice_number", value: "ABC-1", kind: "text" },
        { field: "amount", value: "5000.00", kind: "decimal" },
      ],
      explanation: "Invoice INV000001 carries invoice number 'ABC-1'.",
    },
  ],
  metrics: [{ name: "invoice_count", value: 2, kind: "integer" }],
  detected_at: null,
};

function response(findings: Finding[]): AuditRunResponse {
  return {
    dataset_id: "synthetic-7-test",
    source: "generated",
    rule_summaries: [
      {
        rule_id: "duplicate_invoices",
        enabled: true,
        status: "completed",
        finding_count: findings.length,
        runtime_seconds: 0.01,
      },
    ],
    finding_count: findings.length,
    findings,
  };
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function submit(seed: string) {
  fireEvent.change(screen.getByLabelText("Dataset seed"), { target: { value: seed } });
  fireEvent.click(screen.getByRole("button", { name: "Run audit" }));
}

describe("FindingsPage", () => {
  it("starts in an empty state without fetching anything", () => {
    const runAudit = vi.fn();
    render(<FindingsPage client={{ runAudit }} />);

    expect(screen.getByText("No audit has been run yet")).toBeTruthy();
    expect(runAudit).not.toHaveBeenCalled();
  });

  it("shows a loading state, then the findings and their evidence", async () => {
    const pending = deferred<AuditRunResponse>();
    const runAudit = vi.fn().mockReturnValue(pending.promise);
    render(<FindingsPage client={{ runAudit }} />);

    submit("7");

    expect(runAudit).toHaveBeenCalledWith({ source: "generated", seed: 7, size: "small" });
    expect(screen.getByText("Running audit rules…")).toBeTruthy();
    expect((screen.getByRole("button", { name: "Running…" }) as HTMLButtonElement).disabled).toBe(true);

    await act(async () => pending.resolve(response([FINDING])));

    expect(screen.queryByText("Running audit rules…")).toBeNull();
    expect(screen.getByText(FINDING.title)).toBeTruthy();
    expect(screen.getByText(FINDING.finding_id)).toBeTruthy();
    expect(screen.getByText(FINDING.rule_id)).toBeTruthy();
    expect(screen.getByText(FINDING.description)).toBeTruthy();
    expect(screen.getByText("high")).toBeTruthy();
    expect(screen.getByText("invoices/INV000001")).toBeTruthy();
    expect(screen.getByText(/1 finding from 1 rules/).textContent).toContain("synthetic-7-test");
    expect(screen.getByTestId("chart").textContent).toBe("1 rules");

    fireEvent.click(screen.getByRole("button", { name: "Show evidence" }));
    expect(screen.getByText(FINDING.evidence[0]!.explanation)).toBeTruthy();
    expect(screen.getByText("5000.00")).toBeTruthy();
  });

  it("shows an empty state when the audit returns no findings", async () => {
    const runAudit = vi.fn().mockResolvedValue(response([]));
    render(<FindingsPage client={{ runAudit }} />);

    await act(async () => submit("3"));

    expect(screen.getByText("No findings")).toBeTruthy();
    expect(screen.queryByTestId("chart")).toBeNull();
  });

  it("shows an error state and retries the same request", async () => {
    const runAudit = vi
      .fn()
      .mockRejectedValueOnce(new ApiError("an audit rule failed", 500, "benford"))
      .mockResolvedValueOnce(response([FINDING]));
    render(<FindingsPage client={{ runAudit }} />);

    await act(async () => submit("9"));

    expect(screen.getByRole("alert").textContent).toContain("an audit rule failed (rule: benford)");

    await act(async () => fireEvent.click(screen.getByRole("button", { name: "Try again" })));

    expect(runAudit).toHaveBeenCalledTimes(2);
    expect(runAudit.mock.calls[1]).toEqual(runAudit.mock.calls[0]);
    expect(screen.getByText(FINDING.title)).toBeTruthy();
  });

  it.each([0, 502, 504])("labels an unreachable API clearly (status %i)", async (status) => {
    const runAudit = vi.fn().mockRejectedValue(new ApiError("Could not reach the AuditGraph API.", status));
    render(<FindingsPage client={{ runAudit }} />);

    await act(async () => submit("1"));

    expect(screen.getByText("API unreachable")).toBeTruthy();
  });

  it.each(["", "-1", "1.5", "abc", "4294967296"])("rejects the seed %j without calling the API", (seed) => {
    const runAudit = vi.fn();
    render(<FindingsPage client={{ runAudit }} />);

    submit(seed);

    expect(runAudit).not.toHaveBeenCalled();
    expect(screen.getByRole("alert").textContent).toMatch(/whole number/);
  });

});
