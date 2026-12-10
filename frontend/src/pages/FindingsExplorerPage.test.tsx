import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { DatasetProvider } from "../app/DatasetContext";
import { auditRun, fakeClient, finding, respond, storeDataset } from "../test/fakeApi";
import { FindingDetailPage } from "./FindingDetailPage";
import { FindingsExplorerPage, PAGE_SIZE } from "./FindingsExplorerPage";

beforeEach(() => window.localStorage.clear());
afterEach(cleanup);

const MANY = Array.from({ length: PAGE_SIZE + 5 }, (_, i) =>
  finding({
    finding_id: `F-split_payments-${String(i).padStart(16, "0")}`,
    title: `Finding ${i}`,
    severity: i % 2 === 0 ? "high" : "low",
    rule_id: i < 3 ? "benford" : "split_payments",
  }),
);

function renderExplorer(findings = MANY) {
  storeDataset();
  const { client } = fakeClient({ "POST /audit/runs": auditRun(findings) });
  render(
    <DatasetProvider runner={client}>
      <FindingsExplorerPage />
    </DatasetProvider>,
  );
}

function rows(): HTMLElement[] {
  return within(screen.getByRole("table")).getAllByRole("row").slice(1);
}

describe("FindingsExplorerPage", () => {
  it("pages through findings with a bounded page size", async () => {
    renderExplorer();

    expect(await screen.findByText(`${MANY.length} of ${MANY.length} findings`)).toBeTruthy();
    expect(rows()).toHaveLength(PAGE_SIZE);
    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    expect(rows()).toHaveLength(5);
    expect(screen.getByText(`Showing ${PAGE_SIZE + 1}–${MANY.length} of ${MANY.length}`)).toBeTruthy();
  });

  it("filters by rule and severity and links to the detail page", async () => {
    renderExplorer();
    await screen.findByText(`${MANY.length} of ${MANY.length} findings`);

    fireEvent.click(screen.getByRole("button", { name: "Benford (3)" }));
    expect(rows()).toHaveLength(3);
    fireEvent.click(screen.getByRole("button", { name: "Low" }));
    expect(rows()).toHaveLength(1);
    const link = within(rows()[0] as HTMLElement).getByRole("link");
    expect(link.getAttribute("href")).toBe(`#/findings/${MANY[1]?.finding_id}`);

    fireEvent.click(screen.getByRole("button", { name: "Benford (3)" }));
    fireEvent.click(screen.getByRole("button", { name: "High" }));
    fireEvent.click(screen.getByRole("button", { name: "Low" }));
    fireEvent.click(screen.getByRole("button", { name: "Clear filters" }));
    expect(rows()).toHaveLength(PAGE_SIZE);
  });

  it("says when filters match nothing", async () => {
    renderExplorer([finding({ severity: "high" })]);
    await screen.findByText("1 of 1 findings");

    fireEvent.click(screen.getByRole("button", { name: "Medium" }));

    expect(screen.getByText("No findings match these filters")).toBeTruthy();
  });

  it("shows an empty state when the audit raised nothing", async () => {
    renderExplorer([]);

    expect(await screen.findByText("No findings")).toBeTruthy();
  });
});

describe("FindingDetailPage", () => {
  const TRANSACTIONS = {
    finding_id: "F-split_payments-0000000000000001",
    dataset_id: "synthetic-7-test",
    payments: {
      items: [{ payment_id: "PAY1", amount: "81318.13", referenced_by_finding: true }],
      total: 3,
      truncated: true,
    },
    invoices: { items: [{ invoice_id: "INV1", amount: "176997.56", referenced_by_finding: false }], total: 1, truncated: false },
    purchase_orders: { items: [], total: 0, truncated: false },
    note: "n",
  };

  function renderDetail(findingId: string, routes: Record<string, unknown>) {
    storeDataset();
    const { client, fetchMock } = fakeClient({ "POST /audit/runs": auditRun([finding()]), ...routes });
    render(
      <DatasetProvider runner={client}>
        <FindingDetailPage client={client} findingId={findingId} />
      </DatasetProvider>,
    );
    return fetchMock;
  }

  it("shows evidence, related transactions and linked cases", async () => {
    renderDetail("F-split_payments-0000000000000001", {
      "GET /findings/F-split_payments-0000000000000001/transactions": TRANSACTIONS,
      "GET /cases": [
        {
          case_id: "CASE-0123456789ab",
          dataset_id: "synthetic-7-test",
          title: "Split payments case",
          status: "in_review",
          created_by: "auditor.a",
          created_at: "2026-12-01T10:00:00+00:00",
          updated_at: "2026-12-01T10:00:00+00:00",
          finding_count: 1,
        },
      ],
    });

    expect(await screen.findByText("Payment PAY1 is below the approval limit.")).toBeTruthy();
    expect(await screen.findByText("referenced")).toBeTruthy();
    expect(screen.getAllByText("81318.13")).toHaveLength(2); // evidence and transaction
    expect(screen.getByText("Showing 1 of 3 records.")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Invoices (1)" }));
    expect(screen.getByText("linked")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Purchase orders (0)" }));
    expect(screen.getByText("No related records in this table")).toBeTruthy();
    const caseLink = await screen.findByRole("link", { name: "Split payments case" });
    expect(caseLink.getAttribute("href")).toBe(
      "#/cases/CASE-0123456789ab/findings/F-split_payments-0000000000000001",
    );
  });

  it("explains a finding missing from the current dataset", async () => {
    renderDetail("F-other", {});

    expect(await screen.findByText("Finding not found in this dataset")).toBeTruthy();
  });

  it("handles unconfigured case storage and failed transaction loads", async () => {
    renderDetail("F-split_payments-0000000000000001", {
      "GET /findings/F-split_payments-0000000000000001/transactions": () => respond(503, { detail: "down" }),
      "GET /cases": () => respond(409, { detail: "no application database is configured" }),
    });

    expect(await screen.findByText("Related transactions is temporarily unavailable")).toBeTruthy();
    expect(await screen.findByText("Case storage is not available on this server")).toBeTruthy();
  });

  it("shows when the finding is in no case", async () => {
    renderDetail("F-split_payments-0000000000000001", {
      "GET /findings/F-split_payments-0000000000000001/transactions": TRANSACTIONS,
      "GET /cases": [],
    });

    expect(await screen.findByText("Not in any case")).toBeTruthy();
  });
});
