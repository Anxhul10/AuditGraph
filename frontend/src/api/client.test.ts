import { describe, expect, it, vi } from "vitest";

import { ApiClient, ApiError } from "./client";

function jsonResponse(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

const RUN_BODY = {
  dataset_id: "synthetic-7-abc",
  source: "generated",
  rule_summaries: [],
  finding_count: 0,
  findings: [],
};

describe("ApiClient", () => {
  it("posts the audit request as JSON to the base URL", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse(200, RUN_BODY));
    const client = new ApiClient("/api", fetchMock);

    const result = await client.runAudit({ source: "generated", seed: 7, size: "small" });

    expect(result.dataset_id).toBe("synthetic-7-abc");
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe("/api/audit/runs");
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body as string)).toEqual({ source: "generated", seed: 7, size: "small" });
    expect((init.headers as Record<string, string>)["Content-Type"]).toBe("application/json");
  });

  it("reads the health endpoint", async () => {
    const health = { status: "ok", service: "auditgraph", version: "0.1.0" };
    const client = new ApiClient("http://localhost:8000", vi.fn().mockResolvedValue(jsonResponse(200, health)));

    await expect(client.health()).resolves.toEqual(health);
  });

  it("turns a FastAPI error detail into an ApiError with the status", async () => {
    const client = new ApiClient(
      "/api",
      vi.fn().mockResolvedValue(jsonResponse(409, { detail: "no analytical database is configured" })),
    );

    await expect(client.runAudit({ source: "database" })).rejects.toMatchObject({
      name: "ApiError",
      status: 409,
      message: "no analytical database is configured",
    });
  });

  it("keeps the failing rule ID from a server error", async () => {
    const client = new ApiClient(
      "/api",
      vi.fn().mockResolvedValue(jsonResponse(500, { detail: "an audit rule failed", rule_id: "benford" })),
    );

    await expect(client.runAudit({ source: "database" })).rejects.toMatchObject({
      status: 500,
      ruleId: "benford",
    });
  });

  it("joins validation error messages", async () => {
    const body = { detail: [{ msg: "seed is required" }, { msg: "size is invalid" }] };
    const client = new ApiClient("/api", vi.fn().mockResolvedValue(jsonResponse(422, body)));

    await expect(client.runAudit({ source: "database" })).rejects.toThrow(
      "seed is required; size is invalid",
    );
  });

  it("falls back to the HTTP status when the error body has no detail", async () => {
    const client = new ApiClient("/api", vi.fn().mockResolvedValue(jsonResponse(503, {})));

    await expect(client.runAudit({ source: "database" })).rejects.toThrow("Request failed with HTTP 503.");
  });

  it("reports an unreachable API with status 0", async () => {
    const client = new ApiClient("/api", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));

    const error = await client.runAudit({ source: "database" }).catch((e: unknown) => e);

    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).status).toBe(0);
    expect((error as ApiError).message).toMatch(/Could not reach the AuditGraph API/);
  });

  it("rejects a non-JSON response", async () => {
    const client = new ApiClient(
      "/api",
      vi.fn().mockResolvedValue(new Response("<html>gateway error</html>", { status: 502 })),
    );

    await expect(client.runAudit({ source: "database" })).rejects.toMatchObject({
      status: 502,
      message: "The API returned a non-JSON response (HTTP 502).",
    });
  });

  it("rejects a successful response with an unexpected shape", async () => {
    const client = new ApiClient("/api", vi.fn().mockResolvedValue(jsonResponse(200, { findings: "none" })));

    await expect(client.runAudit({ source: "database" })).rejects.toThrow(/unexpected audit response/);
  });
});

describe("ApiError.unreachable", () => {
  it.each([
    [0, true],
    [502, true],
    [504, true],
    [503, false],
    [500, false],
    [409, false],
  ])("status %i -> %s", (status, expected) => {
    expect(new ApiError("x", status).unreachable).toBe(expected);
  });
});

describe("ApiClient dashboard endpoints", () => {
  it("builds dataset queries for generated and configured data", async () => {
    const { datasetQuery } = await import("./client");
    expect(datasetQuery({ source: "generated", seed: 7 })).toBe("source=generated&seed=7&size=small");
    expect(datasetQuery({ source: "database" })).toBe("source=database");
  });

  it("requests related transactions with an encoded finding ID and a limit", async () => {
    const body = { finding_id: "F/1", dataset_id: "d", purchase_orders: {}, invoices: {}, payments: {} };
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse(200, body));
    const client = new ApiClient("/api", fetchMock);

    await client.findingTransactions({ source: "generated", seed: 7, size: "small" }, "F/1", 50);

    expect(fetchMock.mock.calls[0]?.[0]).toBe(
      "/api/findings/F%2F1/transactions?source=generated&seed=7&size=small&limit=50",
    );
  });

  it("filters cases by finding and records reviews as JSON", async () => {
    const review = { review_id: 1, decision: "under_review" };
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(jsonResponse(200, []))
      .mockResolvedValueOnce(jsonResponse(201, review));
    const client = new ApiClient("/api", fetchMock);

    await client.listCases("F-1");
    await client.recordReview("CASE-1", "F-1", {
      reviewer: "r",
      decision: "under_review",
      expected_status: "open",
      comment: "c",
    });

    expect(fetchMock.mock.calls[0]?.[0]).toBe("/api/cases?finding_id=F-1");
    const [url, init] = fetchMock.mock.calls[1] as [string, RequestInit];
    expect(url).toBe("/api/cases/CASE-1/findings/F-1/reviews");
    expect(JSON.parse(init.body as string)).toEqual({
      reviewer: "r",
      decision: "under_review",
      expected_status: "open",
      comment: "c",
    });
  });

  it("runs investigations with the dataset and requester", async () => {
    const created = { investigation_id: "IR-1", finding_id: "F-1", status: "completed", created_at: "x", report: null };
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse(201, created));
    const client = new ApiClient("/api", fetchMock);

    await client.runInvestigation("CASE-1", "F-1", { source: "database" }, "auditor.a");

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe("/api/cases/CASE-1/findings/F-1/investigations");
    expect(JSON.parse(init.body as string)).toEqual({
      dataset: { source: "database" },
      requested_by: "auditor.a",
    });
    expect(client.reportMarkdownUrl("CASE-1", "IR-1")).toBe("/api/cases/CASE-1/investigations/IR-1/report.md");
  });

  it.each([
    ["listCases", [{ case_id: "C" }]],
    ["listCases", { not: "a list" }],
    ["reviewSummary", { finding_review_status_counts: {} }],
  ] as const)("rejects unexpected %s responses", async (method, body) => {
    const client = new ApiClient("/api", vi.fn().mockResolvedValue(jsonResponse(200, body)));

    await expect((client[method] as () => Promise<unknown>)()).rejects.toThrow(/unexpected/);
  });
});
