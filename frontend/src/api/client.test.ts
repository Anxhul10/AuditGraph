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
