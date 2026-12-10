import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { Investigation, InvestigationReport } from "../../api/types";
import { ReportView } from "./ReportView";
import { ReviewForm } from "./ReviewForm";

afterEach(cleanup);

const REPORT: InvestigationReport = {
  report_version: "1",
  report_id: "RPT-0000000000000001",
  finding: {
    finding_id: "F-1",
    dataset_id: "d",
    rule_id: "split_payments",
    severity: "high",
    risk_score: 0.85,
    title: "t",
    description: "d",
  },
  verified_facts: [
    {
      claim_id: "C1",
      claim_type: "record_fact",
      statement: "Payment PAY1 was INR 81318.13.",
      supporting_evidence: [
        { evidence_id: "E-1", source_table: "payments", source_record_id: "PAY1", explanation: "e" },
      ],
      supporting_transactions: [],
      values: [{ name: "payment_amount", value: "81318.13", unit: "INR", source: "PAY1.amount" }],
      checks_passed: ["evidence IDs exist"],
    },
  ],
  evidence_references: [],
  related_transactions: [],
  related_transactions_truncated: false,
  risk_indicators: [
    {
      relationship_id: "r",
      basis: "shared_bank_account",
      vendor_ids: ["V1", "V2"],
      risk_level: "high",
      contributing: ["shared_bank_account"],
      explanations: [],
    },
  ],
  ai_interpretation: [
    { source: "interpretation", claim_id: "C3", text: "Splitting may avoid the approval limit." },
    { source: "recommendation_rationale", claim_id: null, text: "Check instalment terms." },
  ],
  rejected_claims: [
    { claim_id: "C2", claim_type: "record_fact", statement: "Payment PAY1 was INR 1.00.", unsupported: false, reasons: ["value_mismatch: stored 81318.13"] },
    { claim_id: "C4", claim_type: "relationship", statement: "Same approver everywhere.", unsupported: true, reasons: ["no_citations: cites nothing"] },
  ],
  recommendation: {
    suggested_action: "review_approval_records",
    accepted_by_verifier: false,
    verifier_issues: ["action_not_applicable: needs a payment"],
    human_decision: "Pending: a human reviewer decides what happens next.",
  },
  provenance: {
    provider: "groq",
    model: "m",
    prompt_version: "v",
    generated_by: "ai_investigator",
    verified_by: "deterministic_verifier",
  },
  disclaimer: "This report is not a determination of fraud or wrongdoing.",
};

const INVESTIGATION: Investigation = {
  investigation_id: "IR-0123456789ab",
  case_id: "CASE-1",
  finding_id: "F-1",
  requested_by: "auditor.a",
  status: "completed",
  provider: "groq",
  model: "m",
  prompt_version: "v",
  error: null,
  created_at: "2026-12-01T10:00:00+00:00",
  verified_claim_count: 1,
  rejected_claim_count: 2,
  not_verifiable_claim_count: 1,
  report: REPORT,
  verification: null,
  reply_excerpt: null,
};

describe("ReportView", () => {
  it("keeps verified facts, rejected claims and AI text apart", () => {
    render(<ReportView investigation={INVESTIGATION} markdownUrl="/api/x.md" />);

    const facts = screen.getByText("Verified facts (1)").closest("section") as HTMLElement;
    expect(within(facts).getByText("Payment PAY1 was INR 81318.13.")).toBeTruthy();
    expect(within(facts).queryByText(/Splitting/)).toBeNull();

    const rejected = screen.getByText("Rejected or unsupported claims (2)").closest("section") as HTMLElement;
    expect(within(rejected).getByText("Rejected")).toBeTruthy();
    expect(within(rejected).getByText("Unsupported")).toBeTruthy();
    expect(within(rejected).getByText("value_mismatch: stored 81318.13")).toBeTruthy();

    const ai = screen.getByText("AI interpretation (unverified)").closest("section") as HTMLElement;
    expect(within(ai).getAllByText("AI-generated")).toHaveLength(2);
    expect(within(ai).getByText("Splitting may avoid the approval limit.")).toBeTruthy();
  });

  it("presents the recommendation as AI advice with the decision left to a person", () => {
    render(<ReportView investigation={INVESTIGATION} markdownUrl="/api/x.md" />);

    const recommendation = screen.getByText("AI-suggested review action (not a decision)").closest("section") as HTMLElement;
    expect(within(recommendation).getByText("AI suggestion")).toBeTruthy();
    expect(recommendation.textContent).toContain("not accepted by the verifier");
    expect(recommendation.textContent).toContain("Pending: a human reviewer decides");
    expect(screen.getByRole("link", { name: "Open the report as Markdown" }).getAttribute("href")).toBe("/api/x.md");
  });

  it("explains failed investigations and shows the unused reply", () => {
    render(
      <ReportView
        investigation={{ ...INVESTIGATION, status: "malformed_response", error: "the reply is not JSON", report: null, reply_excerpt: "oops" }}
        markdownUrl="/api/x.md"
      />,
    );

    expect(screen.getByText("The AI reply was malformed and was not used")).toBeTruthy();
    expect(screen.getByText("the reply is not JSON")).toBeTruthy();
    expect(screen.getByText("oops")).toBeTruthy();
    cleanup();
    render(<ReportView investigation={{ ...INVESTIGATION, status: "provider_error", error: null, report: null }} markdownUrl="" />);
    expect(screen.getByText("The AI provider failed; no report was produced")).toBeTruthy();
    expect(screen.getByText("No report is available.")).toBeTruthy();
  });

  it("handles a report with nothing verified or rejected", () => {
    const empty = { ...REPORT, verified_facts: [], rejected_claims: [], risk_indicators: [] };
    render(<ReportView investigation={{ ...INVESTIGATION, report: empty }} markdownUrl="" />);

    expect(screen.getByText("No claim could be verified against stored records.")).toBeTruthy();
    expect(screen.getByText("None.")).toBeTruthy();
  });
});

describe("ReviewForm", () => {
  it("offers only the moves allowed from the current status and sends what the reviewer saw", async () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    render(<ReviewForm currentStatus="under_review" defaultReviewer="reviewer.r" disabled={false} onSubmit={onSubmit} />);

    const options = within(screen.getByLabelText(/Decision/)).getAllByRole("option").map((o) => o.textContent);
    expect(options).toEqual(["Open", "Confirmed concern", "False positive"]);
    fireEvent.change(screen.getByLabelText(/Decision/), { target: { value: "confirmed_concern" } });
    fireEvent.change(screen.getByLabelText("Comment"), { target: { value: "  Amounts match.  " } });
    fireEvent.click(screen.getByRole("button", { name: "Record decision" }));

    await vi.waitFor(() => expect(onSubmit).toHaveBeenCalled());
    expect(onSubmit).toHaveBeenCalledWith({
      reviewer: "reviewer.r",
      decision: "confirmed_concern",
      expected_status: "under_review",
      comment: "Amounts match.",
    });
  });

  it("requires a reviewer and a comment", () => {
    const onSubmit = vi.fn();
    render(<ReviewForm currentStatus="open" defaultReviewer="" disabled={false} onSubmit={onSubmit} />);

    fireEvent.click(screen.getByRole("button", { name: "Record decision" }));

    expect(screen.getByRole("alert").textContent).toContain("Enter your name and a comment");
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it("shows server refusals", async () => {
    const onSubmit = vi.fn().mockRejectedValue(new Error("finding F-1 is confirmed_concern, not open"));
    render(<ReviewForm currentStatus="open" defaultReviewer="r" disabled={false} onSubmit={onSubmit} />);
    fireEvent.change(screen.getByLabelText("Comment"), { target: { value: "c" } });

    fireEvent.click(screen.getByRole("button", { name: "Record decision" }));

    expect((await screen.findByRole("alert")).textContent).toBe("finding F-1 is confirmed_concern, not open");
  });
});
