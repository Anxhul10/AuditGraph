import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { DatasetProvider } from "../app/DatasetContext";
import { auditRun, fakeClient, finding, respond, storeDataset } from "../test/fakeApi";
import { CasesPage } from "./CasesPage";
import { CaseWorkspacePage } from "./CaseWorkspacePage";

beforeEach(() => window.localStorage.clear());
afterEach(cleanup);

const CASE_ID = "CASE-0123456789ab";
const FINDING = finding({ dataset_id: "synthetic-7-test" });
const CASE = {
  case_id: CASE_ID,
  dataset_id: "synthetic-7-test",
  title: "Split payments case",
  status: "in_review",
  created_by: "auditor.a",
  created_at: "2026-12-01T10:00:00+00:00",
  updated_at: "2026-12-01T10:00:00+00:00",
  finding_count: 1,
};
const REVIEW = {
  review_id: 1,
  case_id: CASE_ID,
  finding_id: FINDING.finding_id,
  reviewer: "reviewer.r",
  previous_status: "open",
  decision: "under_review",
  comment: "Asked AP for both invoices.",
  reviewed_at: "2026-12-02T09:30:00+00:00",
};
const SUMMARY = {
  investigation_id: "IR-0123456789ab",
  case_id: CASE_ID,
  finding_id: FINDING.finding_id,
  requested_by: "auditor.a",
  status: "completed",
  provider: "groq",
  model: "m",
  prompt_version: "v",
  error: null,
  created_at: "2026-12-02T08:00:00+00:00",
  verified_claim_count: 0,
  rejected_claim_count: 0,
  not_verifiable_claim_count: 0,
};

function routes(overrides: Record<string, unknown> = {}) {
  return {
    "POST /audit/runs": auditRun([FINDING]),
    [`GET /cases/${CASE_ID}`]: CASE,
    [`GET /cases/${CASE_ID}/findings`]: [
      { finding: FINDING, added_by: "auditor.a", added_at: "2026-12-01T10:00:00+00:00", review_status: "under_review" },
    ],
    [`GET /cases/${CASE_ID}/reviews`]: [REVIEW],
    [`GET /cases/${CASE_ID}/investigations`]: [SUMMARY],
    [`GET /cases/${CASE_ID}/investigations/IR-0123456789ab`]: {
      ...SUMMARY,
      status: "provider_error",
      error: "the groq API failed (HTTP 500)",
      report: null,
      verification: null,
      reply_excerpt: null,
    },
    [`GET /cases/${CASE_ID}/history`]: [
      { history_id: 1, case_id: CASE_ID, action: "case_created", actor: "auditor.a", entity_type: "case", entity_id: CASE_ID, details: {}, occurred_at: "2026-12-01T10:00:00+00:00" },
      { history_id: 2, case_id: CASE_ID, action: "investigation_recorded", actor: "auditor.a", entity_type: "investigation", entity_id: "IR-0123456789ab", details: {}, occurred_at: "2026-12-02T08:00:00+00:00" },
    ],
    ...overrides,
  };
}

function renderWorkspace(table: Record<string, unknown>, findingId: string | null = FINDING.finding_id) {
  storeDataset();
  const api = fakeClient(table);
  render(
    <DatasetProvider runner={api.client}>
      <CaseWorkspacePage client={api.client} caseId={CASE_ID} findingId={findingId} />
    </DatasetProvider>,
  );
  return api;
}

describe("CaseWorkspacePage", () => {
  it("shows the case, evidence, review history with reviewer and time, and AI runs", async () => {
    renderWorkspace(routes());

    expect(await screen.findByRole("heading", { name: "Split payments case" })).toBeTruthy();
    expect(screen.getByText("Payment PAY1 is below the approval limit.")).toBeTruthy();
    const history = screen.getByRole("list", { name: "Review history" });
    expect(within(history).getByText("Human decision")).toBeTruthy();
    expect(within(history).getByText("Asked AP for both invoices.")).toBeTruthy();
    expect(within(history).getByText("reviewer.r", { exact: false })).toBeTruthy();
    expect(within(history).getByText((_, el) => el?.tagName === "TIME" && el.getAttribute("dateTime") === REVIEW.reviewed_at)).toBeTruthy();
    expect(await screen.findByText("The AI provider failed; no report was produced")).toBeTruthy();
    expect(screen.getAllByText("AI investigation").length).toBeGreaterThan(0);
  });

  it("records a decision with the status the reviewer saw, then reloads", async () => {
    const posted: unknown[] = [];
    const { fetchMock } = renderWorkspace(
      routes({
        [`POST /cases/${CASE_ID}/findings/${FINDING.finding_id}/reviews`]: (init: RequestInit | undefined) => {
          posted.push(JSON.parse(String(init?.body)));
          return respond(201, { ...REVIEW, review_id: 2, decision: "false_positive" });
        },
      }),
    );
    await screen.findByRole("heading", { name: "Split payments case" });

    fireEvent.change(screen.getByLabelText("Reviewer"), { target: { value: "reviewer.s" } });
    fireEvent.change(screen.getByLabelText(/Decision/), { target: { value: "false_positive" } });
    fireEvent.change(screen.getByLabelText("Comment"), { target: { value: "Instalments were agreed." } });
    const before = fetchMock.mock.calls.length;
    fireEvent.click(screen.getByRole("button", { name: "Record decision" }));

    await vi.waitFor(() => expect(posted).toHaveLength(1));
    expect(posted[0]).toEqual({
      reviewer: "reviewer.s",
      decision: "false_positive",
      expected_status: "under_review",
      comment: "Instalments were agreed.",
    });
    await vi.waitFor(() => expect(fetchMock.mock.calls.length).toBeGreaterThan(before + 1));
    expect(window.localStorage.getItem("auditgraph.reviewer")).toBe("reviewer.s");
  });

  it("shows a server refusal of a stale decision", async () => {
    renderWorkspace(
      routes({
        [`POST /cases/${CASE_ID}/findings/${FINDING.finding_id}/reviews`]: () =>
          respond(409, { detail: "finding is confirmed_concern, not under_review; reload it" }),
      }),
    );
    await screen.findByRole("heading", { name: "Split payments case" });
    fireEvent.change(screen.getByLabelText("Reviewer"), { target: { value: "r" } });
    fireEvent.change(screen.getByLabelText("Comment"), { target: { value: "c" } });

    fireEvent.click(screen.getByRole("button", { name: "Record decision" }));

    expect(await screen.findByText("finding is confirmed_concern, not under_review; reload it")).toBeTruthy();
  });

  it("handles a missing case and a finding outside the case", async () => {
    renderWorkspace(routes({ [`GET /cases/${CASE_ID}`]: () => respond(404, { detail: `case ${CASE_ID} does not exist` }) }));
    expect(await screen.findByText("Case was not found")).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Try again" })).toBeNull();
    cleanup();

    renderWorkspace(routes(), "F-elsewhere");
    expect(await screen.findByText("This finding is not part of the case")).toBeTruthy();
  });

  it("blocks decisions on a closed case and AI runs on another dataset", async () => {
    renderWorkspace(routes({ [`GET /cases/${CASE_ID}`]: { ...CASE, status: "closed", dataset_id: "synthetic-8-x" } }));

    expect(await screen.findByText("This case is closed; no further decisions can be recorded.")).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Run AI investigation" })).toBeNull();
  });

  it("requires the case's dataset before running an AI investigation", async () => {
    renderWorkspace(routes({ [`GET /cases/${CASE_ID}`]: { ...CASE, dataset_id: "synthetic-8-x" } }));

    const button = await screen.findByRole("button", { name: "Run AI investigation" });
    await screen.findByText(/Select the case's dataset/);
    expect((button as HTMLButtonElement).disabled).toBe(true);
  });
});

describe("CasesPage", () => {
  it("lists cases with links into the workspace", async () => {
    const { client } = fakeClient({ "GET /cases": [CASE] });
    render(<CasesPage client={client} />);

    const link = await screen.findByRole("link", { name: "Split payments case" });
    expect(link.getAttribute("href")).toBe(`#/cases/${CASE_ID}`);
  });

  it("shows empty and unconfigured states", async () => {
    const empty = fakeClient({ "GET /cases": [] });
    render(<CasesPage client={empty.client} />);
    expect(await screen.findByText("No cases yet")).toBeTruthy();
    cleanup();

    const unconfigured = fakeClient({ "GET /cases": () => respond(409, { detail: "no application database is configured" }) });
    render(<CasesPage client={unconfigured.client} />);
    expect(await screen.findByText("Case storage is not available on this server")).toBeTruthy();
  });
});
