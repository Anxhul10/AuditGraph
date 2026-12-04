import type { AuditRunRequest, AuditRunResponse, HealthResponse } from "./types";

/** A failed API call. ``status`` is 0 when no HTTP response was received. */
export class ApiError extends Error {
  override name = "ApiError";

  constructor(
    message: string,
    readonly status: number,
    readonly ruleId: string | null = null,
  ) {
    super(message);
  }

  /**
   * True when the request never reached the AuditGraph API: no response at all, or a
   * gateway/proxy reporting that the backend is down (502, 504). A 503 is not included
   * because the API itself uses it for an unavailable analytical database.
   */
  get unreachable(): boolean {
    return this.status === 0 || this.status === 502 || this.status === 504;
  }
}

type Fetch = typeof fetch;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Extracts a readable message from FastAPI error bodies ({"detail": ...}). */
function errorDetail(body: unknown, fallback: string): { message: string; ruleId: string | null } {
  if (!isRecord(body)) {
    return { message: fallback, ruleId: null };
  }
  const ruleId = typeof body.rule_id === "string" ? body.rule_id : null;
  const { detail } = body;
  if (typeof detail === "string") {
    return { message: detail, ruleId };
  }
  if (Array.isArray(detail)) {
    const messages = detail
      .map((item) => (isRecord(item) && typeof item.msg === "string" ? item.msg : null))
      .filter((message): message is string => message !== null);
    if (messages.length > 0) {
      return { message: messages.join("; "), ruleId };
    }
  }
  return { message: fallback, ruleId };
}

function assertAuditRunResponse(body: unknown): asserts body is AuditRunResponse {
  if (
    !isRecord(body) ||
    typeof body.dataset_id !== "string" ||
    !Array.isArray(body.findings) ||
    !Array.isArray(body.rule_summaries) ||
    typeof body.finding_count !== "number"
  ) {
    throw new ApiError("The API returned an unexpected audit response.", 200);
  }
}

/** Typed client for the AuditGraph API. */
export class ApiClient {
  constructor(
    private readonly baseUrl: string,
    private readonly fetchImpl: Fetch = (...args) => fetch(...args),
  ) {}

  private async request(path: string, init: RequestInit = {}): Promise<unknown> {
    let response: Response;
    try {
      response = await this.fetchImpl(`${this.baseUrl}${path}`, {
        ...init,
        headers: { Accept: "application/json", ...init.headers },
      });
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error);
      throw new ApiError(`Could not reach the AuditGraph API (${reason}).`, 0);
    }

    const text = await response.text();
    let body: unknown = null;
    if (text) {
      try {
        body = JSON.parse(text);
      } catch {
        throw new ApiError(
          `The API returned a non-JSON response (HTTP ${response.status}).`,
          response.status,
        );
      }
    }
    if (!response.ok) {
      const { message, ruleId } = errorDetail(body, `Request failed with HTTP ${response.status}.`);
      throw new ApiError(message, response.status, ruleId);
    }
    return body;
  }

  async health(): Promise<HealthResponse> {
    return (await this.request("/health")) as HealthResponse;
  }

  async runAudit(request: AuditRunRequest): Promise<AuditRunResponse> {
    const body = await this.request("/audit/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(request),
    });
    assertAuditRunResponse(body);
    return body;
  }
}
