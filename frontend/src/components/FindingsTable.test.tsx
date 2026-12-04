import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { Finding } from "../api/types";
import { evidenceReference, formatValue } from "../format";
import { FindingsTable } from "./FindingsTable";

afterEach(cleanup);

// Test data only - the application itself never contains findings.
function finding(id: string, overrides: Partial<Finding> = {}): Finding {
  return {
    finding_id: id,
    rule_id: "split_payments",
    dataset_id: "synthetic-1-test",
    severity: "medium",
    risk_score: 0.65,
    title: `Title ${id}`,
    description: `Description ${id}`,
    entities: [{ entity_type: "payment", entity_id: `PAY-${id}` }],
    evidence: [
      {
        evidence_id: `E-${id}-1`,
        source_table: "invoices",
        source_record_id: `INV-${id}`,
        fields: [{ field: "amount", value: "100.00", kind: "decimal" }],
        explanation: `Invoice for ${id}`,
      },
      {
        evidence_id: `E-${id}-2`,
        source_table: "payments",
        source_record_id: `PAY-${id}`,
        fields: [{ field: "approver_id", value: "E000001", kind: "text" }],
        explanation: `Payment for ${id}`,
      },
    ],
    metrics: [{ name: "payment_count", value: 2, kind: "integer" }],
    detected_at: null,
    ...overrides,
  };
}

describe("evidenceReference", () => {
  it("names the source table and record", () => {
    expect(evidenceReference(finding("A").evidence[0]!)).toBe("invoices/INV-A");
  });
});

describe("FindingsTable", () => {
  it("shows ID, rule, severity, description and evidence references on every row", () => {
    render(<FindingsTable findings={[finding("A"), finding("B", { severity: "high", rule_id: "benford" })]} />);

    const rows = screen.getAllByRole("row").slice(1);
    expect(rows).toHaveLength(2);
    const second = within(rows[1]!);
    expect(second.getByText("B")).toBeTruthy();
    expect(second.getByText("benford")).toBeTruthy();
    expect(second.getByText("high")).toBeTruthy();
    expect(second.getByText("Description B")).toBeTruthy();
    expect(second.getByText("invoices/INV-B")).toBeTruthy();
    expect(second.getByText("payments/PAY-B")).toBeTruthy();
    expect(second.getByText("0.65")).toBeTruthy();
  });

  it("expands one finding at a time to show evidence fields and metrics", () => {
    render(<FindingsTable findings={[finding("A"), finding("B")]} />);
    const [showA, showB] = screen.getAllByRole("button", { name: "Show evidence" });

    fireEvent.click(showA!);
    expect(screen.getByText("Invoice for A")).toBeTruthy();
    expect(screen.getByText("100.00")).toBeTruthy();
    expect(screen.getByText("payment_count")).toBeTruthy();

    fireEvent.click(showB!);
    expect(screen.queryByText("Invoice for A")).toBeNull();
    expect(screen.getByText("Invoice for B")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Hide evidence" }));
    expect(screen.queryByText("Invoice for B")).toBeNull();
  });
});

describe("formatValue", () => {
  it.each([
    [{ value: "170853.71", kind: "decimal" }, "170853.71"],
    [{ value: null, kind: "null" }, "—"],
    [{ value: true, kind: "boolean" }, "yes"],
    [{ value: false, kind: "boolean" }, "no"],
    [{ value: 2, kind: "integer" }, "2"],
    [{ value: "2025-05-01", kind: "date" }, "2025-05-01"],
  ] as const)("formats %j as %j", (typed, expected) => {
    expect(formatValue(typed)).toBe(expected);
  });
});
