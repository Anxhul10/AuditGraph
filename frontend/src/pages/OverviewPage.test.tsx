import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { DatasetProvider } from "../app/DatasetContext";
import { auditRun, fakeClient, finding, respond, storeDataset } from "../test/fakeApi";
import { OverviewPage } from "./OverviewPage";

vi.mock("../components/charts/EChart", () => ({
  EChart: ({ description }: { description: string }) => <div role="img" aria-label={description} />,
}));

const GRAPH = {
  dataset_id: "synthetic-7-test",
  nodes: [],
  edges: [],
  relationships: [
    {
      relationship_id: "shared_bank_account:bank_account#abc",
      basis: "shared_bank_account",
      vendor_ids: ["V000064", "V000065"],
      vendor_names: ["Alpha Traders", "Beta Supplies"],
      risk_level: "high",
      components: [
        { component: "shared_bank_account", score: 1, contributes: true, explanation: "x" },
        { component: "common_approver", score: 0.2, contributes: false, explanation: "y" },
      ],
    },
  ],
  relationships_total: 1,
  truncated: false,
  note: "n",
};
const SUMMARY = {
  finding_review_status_counts: {
    open: 1,
    under_review: 0,
    confirmed_concern: 2,
    false_positive: 1,
    closed: 0,
  },
  case_status_counts: { open: 0, in_review: 1, closed: 0 },
  reviewed_finding_count: 3,
  case_finding_count: 4,
};
const ACTIVITY = [
  {
    history_id: 2,
    case_id: "CASE-0123456789ab",
    action: "investigation_recorded",
    actor: "auditor.a",
    entity_type: "investigation",
    entity_id: "IR-1",
    details: {},
    occurred_at: "2026-12-01T10:00:00+00:00",
  },
];

beforeEach(() => window.localStorage.clear());
afterEach(cleanup);

function renderOverview(routes: Record<string, unknown>) {
  const { client } = fakeClient(routes);
  render(
    <DatasetProvider runner={client}>
      <OverviewPage client={client} />
    </DatasetProvider>,
  );
}

describe("OverviewPage", () => {
  it("shows real audit totals separately from human review outcomes", async () => {
    storeDataset();
    renderOverview({
      "POST /audit/runs": auditRun([finding(), finding({ finding_id: "F-2", severity: "low", rule_id: "benford" })]),
      "GET /graph/vendor-relationships": GRAPH,
      "GET /reviews/summary": SUMMARY,
      "GET /activity": ACTIVITY,
    });

    expect(await screen.findByText("Anomalies raised by rules (not review outcomes)")).toBeTruthy();
    expect(screen.getByText("Total findings").nextElementSibling?.textContent).toBe("2");
    expect(screen.getByText("High severity").nextElementSibling?.textContent).toBe("1");
    expect(screen.getByRole("img", { name: /Severity: high 1, medium 0, low 1/ })).toBeTruthy();
    expect(await screen.findByText("Alpha Traders", { exact: false })).toBeTruthy();
    expect(screen.getByText("Human review outcomes (decided by people in cases)")).toBeTruthy();
    const outcomes = screen.getByText("Review outcomes").closest("section") as HTMLElement;
    expect(await within(outcomes).findByText("Confirmed concern")).toBeTruthy();
    expect(within(outcomes).getByText("Confirmed concern").nextElementSibling?.textContent).toBe("2");
    expect(await screen.findByText("AI investigation")).toBeTruthy();
  });

  it("shows nothing invented before a dataset is chosen", async () => {
    renderOverview({ "GET /reviews/summary": SUMMARY, "GET /activity": [] });

    expect(screen.getByText("No dataset selected")).toBeTruthy();
    expect(screen.queryByText("Total findings")).toBeNull();
    expect(await screen.findByText("No activity yet")).toBeTruthy();
  });

  it("explains when case storage is not configured", async () => {
    const detail = { detail: "no application database is configured for this server" };
    renderOverview({
      "GET /reviews/summary": () => respond(409, detail),
      "GET /activity": () => respond(409, detail),
    });

    expect(await screen.findByText("Review summary is not available on this server")).toBeTruthy();
    expect(screen.getByText("Investigation activity is not available on this server")).toBeTruthy();
  });

  it("shows audit errors with a retry", async () => {
    storeDataset();
    renderOverview({
      "POST /audit/runs": () => respond(500, { detail: "an audit rule failed", rule_id: "benford" }),
      "GET /reviews/summary": SUMMARY,
      "GET /activity": [],
    });

    expect(await screen.findByText("The audit could not be run")).toBeTruthy();
    expect(screen.getByText("an audit rule failed (rule: benford)")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Try again" })).toBeTruthy();
  });

  it("shows an empty state for vendor relationships", async () => {
    storeDataset();
    renderOverview({
      "POST /audit/runs": auditRun([]),
      "GET /graph/vendor-relationships": { ...GRAPH, relationships: [], relationships_total: 0 },
      "GET /reviews/summary": SUMMARY,
      "GET /activity": [],
    });

    expect(await screen.findByText("No vendor relationships")).toBeTruthy();
    expect(screen.getByText("No findings")).toBeTruthy();
  });
});
