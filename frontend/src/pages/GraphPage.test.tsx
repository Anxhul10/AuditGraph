import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { VendorRelationshipView } from "../api/types";
import { DatasetProvider } from "../app/DatasetContext";
import type { ChartClick } from "../components/charts/EChart";
import { buildGraphOption } from "../components/graph/graphOption";
import { auditRun, fakeClient, respond, storeDataset } from "../test/fakeApi";
import { GraphPage, GraphView } from "./GraphPage";

let lastClick: ((event: ChartClick) => void) | undefined;
vi.mock("../components/charts/EChart", () => ({
  EChart: ({ description, onClick }: { description: string; onClick?: (event: ChartClick) => void }) => {
    lastClick = onClick;
    return <div role="img" aria-label={description} />;
  },
}));

beforeEach(() => window.localStorage.clear());
afterEach(cleanup);

const VIEW: VendorRelationshipView = {
  dataset_id: "synthetic-7-test",
  nodes: [
    { id: "vendor:V1", node_type: "vendor", entity_id: "V1", label: "Alpha Traders", department: null },
    { id: "vendor:V2", node_type: "vendor", entity_id: "V2", label: "Alpha Trader", department: null },
    { id: "bank_account#abc", node_type: "bank_account", entity_id: "bank_account#abc", label: "Bank account ending 1264", department: null },
    { id: "employee:E1", node_type: "employee", entity_id: "E1", label: "E1", department: "Finance" },
  ],
  edges: [
    {
      id: "vendor:V1->bank_account#abc:has_bank_account",
      source: "vendor:V1",
      target: "bank_account#abc",
      edge_type: "has_bank_account",
      match: "exact",
      confidence: 1,
      provenance: "vendors.bank_account",
      source_refs: ["vendors/V1"],
      source_ref_count: 1,
      status: null,
      similarity: null,
      corroborating_evidence: [],
      conflicting_evidence: [],
      payment_count: null,
      total_amount: null,
    },
    {
      id: "vendor:V1->vendor:V2:similar_name",
      source: "vendor:V1",
      target: "vendor:V2",
      edge_type: "similar_name",
      match: "fuzzy",
      confidence: 0.39,
      provenance: "graph.matching.find_vendor_matches",
      source_refs: ["vendors/V1", "vendors/V2"],
      source_ref_count: 2,
      status: "conflicting",
      similarity: 98.3,
      corroborating_evidence: [],
      conflicting_evidence: ["different tax_id (tax_id#1 vs tax_id#2)"],
      payment_count: null,
      total_amount: null,
    },
    {
      id: "employee:E1->vendor:V1:approved_payments_to",
      source: "employee:E1",
      target: "vendor:V1",
      edge_type: "approved_payments_to",
      match: "exact",
      confidence: 1,
      provenance: "payments.approver_id",
      source_refs: ["payments/PAY1"],
      source_ref_count: 25,
      status: null,
      similarity: null,
      corroborating_evidence: [],
      conflicting_evidence: [],
      payment_count: 25,
      total_amount: "100.00",
    },
  ],
  relationships: [
    {
      relationship_id: "shared_bank_account:bank_account#abc",
      basis: "shared_bank_account",
      vendor_ids: ["V1", "V2"],
      vendor_names: ["Alpha Traders", "Alpha Trader"],
      risk_level: "medium",
      components: [{ component: "shared_bank_account", score: 1, contributes: true, explanation: "Both are paid into one account." }],
    },
  ],
  relationships_total: 1,
  truncated: false,
  note: "Connections are prompts for human review.",
};

describe("vendor graph", () => {
  it("draws exactly the backend's nodes and edges, dashed for fuzzy matches", () => {
    const option = buildGraphOption(VIEW) as { series: { data: unknown[]; links: { value: string; lineStyle: { type: string } }[] }[] };
    const series = option.series[0];

    expect(series?.data).toHaveLength(VIEW.nodes.length);
    expect(series?.links.map((l) => l.value)).toEqual(VIEW.edges.map((e) => e.id));
    expect(series?.links.map((l) => l.lineStyle.type)).toEqual(["solid", "dashed", "solid"]);
  });

  it("shows provenance and evidence for a selected connection", () => {
    render(<GraphView view={VIEW} />);
    const panel = screen.getByText("Selection").closest("section") as HTMLElement;
    expect(within(panel).getByText(/Select a node or connection/)).toBeTruthy();

    const row = screen.getByText("Similar name (fuzzy match), confidence 0.39").closest("tr") as HTMLElement;
    fireEvent.click(within(row).getByRole("button", { name: "Details" }));

    const details = within(panel).getByLabelText("Selected connection");
    expect(within(details).getByText("Fuzzy match")).toBeTruthy();
    expect(within(details).getByText("graph.matching.find_vendor_matches")).toBeTruthy();
    expect(within(details).getByText("different tax_id (tax_id#1 vs tax_id#2)")).toBeTruthy();
    expect(within(details).getByText("Conflicting")).toBeTruthy();
    expect(within(details).getByText("vendors/V2")).toBeTruthy();
  });

  it("selects nodes and edges clicked on the chart", () => {
    render(<GraphView view={VIEW} />);

    act(() => lastClick?.({ dataType: "node", data: { id: "employee:E1" } }));
    expect(screen.getByLabelText("Selected node").textContent).toContain("Finance");
    act(() => lastClick?.({ dataType: "edge", data: { value: "employee:E1->vendor:V1:approved_payments_to" } }));
    const details = screen.getByLabelText("Selected connection");
    expect(details.textContent).toContain("25 totalling INR 100.00");
    expect(details.textContent).toContain("Showing 1 of 25 source records.");
    act(() => lastClick?.({ dataType: "node", data: { id: "vendor:V1" } }));
    expect(screen.getByLabelText("Selected node").textContent).toContain("Being connected is not in itself evidence");
  });

  it("never labels connected vendors as fraudulent", () => {
    const { container } = render(<GraphView view={VIEW} />);

    expect(container.textContent?.toLowerCase()).not.toContain("fraud");
  });

  it("loads the graph for the selected dataset and handles empty and failed loads", async () => {
    storeDataset();
    const routes = {
      "POST /audit/runs": auditRun([]),
      "GET /graph/vendor-relationships": { ...VIEW, nodes: [], edges: [], relationships: [] },
    };
    const { client } = fakeClient(routes);
    render(
      <DatasetProvider runner={client}>
        <GraphPage client={client} />
      </DatasetProvider>,
    );
    expect(await screen.findByText("No vendor relationships")).toBeTruthy();
    cleanup();

    const failing = fakeClient({ ...routes, "GET /graph/vendor-relationships": () => respond(409, { detail: "no analytical database" }) });
    render(
      <DatasetProvider runner={failing.client}>
        <GraphPage client={failing.client} />
      </DatasetProvider>,
    );
    expect(await screen.findByText("Vendor relationship graph is not available on this server")).toBeTruthy();
  });

  it("asks for a dataset first", () => {
    const { client } = fakeClient({});
    render(
      <DatasetProvider runner={client}>
        <GraphPage client={client} />
      </DatasetProvider>,
    );

    expect(screen.getByText("No dataset selected")).toBeTruthy();
  });
});
