import type {
  AuditRunRequest,
  AuditRunResponse,
  Case,
  CaseFinding,
  HealthResponse,
  HistoryEntry,
  Investigation,
  InvestigationSummary,
  RecordReviewRequest,
  RelatedTransactions,
  Review,
  ReviewSummary,
  VendorRelationshipView,
} from "./types";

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

/** Checks the fields a response must have, so a wrong backend fails loudly. */
function expectObject<T>(body: unknown, keys: string[], what: string): T {
  if (!isRecord(body) || keys.some((key) => !(key in body))) {
    throw new ApiError(`The API returned an unexpected ${what}.`, 200);
  }
  return body as T;
}

function expectList<T>(body: unknown, keys: string[], what: string): T[] {
  if (!Array.isArray(body)) {
    throw new ApiError(`The API returned an unexpected ${what} list.`, 200);
  }
  return body.map((item) => expectObject<T>(item, keys, what));
}

/** Query string for a dataset reference (the backend validates it again). */
export function datasetQuery(dataset: AuditRunRequest): string {
  const params = new URLSearchParams({ source: dataset.source });
  if (dataset.source === "generated") {
    params.set("seed", String(dataset.seed));
    params.set("size", dataset.size ?? "small");
  }
  return params.toString();
}

const segment = encodeURIComponent;
const CASE_KEYS = ["case_id", "dataset_id", "title", "status", "finding_count"];
const INVESTIGATION_KEYS = ["investigation_id", "finding_id", "status", "created_at"];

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

  private async post(path: string, payload: unknown): Promise<unknown> {
    return this.request(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  }

  // --- Explorer -----------------------------------------------------------------------

  async findingTransactions(
    dataset: AuditRunRequest,
    findingId: string,
    limit = 20,
  ): Promise<RelatedTransactions> {
    const body = await this.request(
      `/findings/${segment(findingId)}/transactions?${datasetQuery(dataset)}&limit=${limit}`,
    );
    return expectObject(body, ["purchase_orders", "invoices", "payments"], "transaction response");
  }

  async vendorRelationships(dataset: AuditRunRequest): Promise<VendorRelationshipView> {
    const body = await this.request(`/graph/vendor-relationships?${datasetQuery(dataset)}`);
    return expectObject(body, ["nodes", "edges", "relationships"], "vendor graph");
  }

  async activity(limit = 20): Promise<HistoryEntry[]> {
    return expectList(await this.request(`/activity?limit=${limit}`), ["action", "actor"], "activity");
  }

  async reviewSummary(): Promise<ReviewSummary> {
    const body = await this.request("/reviews/summary");
    return expectObject(body, ["finding_review_status_counts", "case_status_counts"], "summary");
  }

  // --- Cases and reviews --------------------------------------------------------------

  async listCases(findingId?: string): Promise<Case[]> {
    const query = findingId ? `?finding_id=${segment(findingId)}` : "";
    return expectList(await this.request(`/cases${query}`), CASE_KEYS, "case");
  }

  async getCase(caseId: string): Promise<Case> {
    return expectObject(await this.request(`/cases/${segment(caseId)}`), CASE_KEYS, "case");
  }

  async caseFindings(caseId: string): Promise<CaseFinding[]> {
    const body = await this.request(`/cases/${segment(caseId)}/findings`);
    return expectList(body, ["finding", "review_status"], "case finding");
  }

  async caseReviews(caseId: string): Promise<Review[]> {
    const body = await this.request(`/cases/${segment(caseId)}/reviews`);
    return expectList(body, ["review_id", "reviewer", "decision", "reviewed_at"], "review");
  }

  async caseHistory(caseId: string): Promise<HistoryEntry[]> {
    const body = await this.request(`/cases/${segment(caseId)}/history`);
    return expectList(body, ["history_id", "action", "actor"], "history entry");
  }

  async recordReview(
    caseId: string,
    findingId: string,
    review: RecordReviewRequest,
  ): Promise<Review> {
    const body = await this.post(
      `/cases/${segment(caseId)}/findings/${segment(findingId)}/reviews`,
      review,
    );
    return expectObject(body, ["review_id", "decision"], "review");
  }

  // --- AI investigations ----------------------------------------------------------------

  async listInvestigations(caseId: string): Promise<InvestigationSummary[]> {
    const body = await this.request(`/cases/${segment(caseId)}/investigations`);
    return expectList(body, INVESTIGATION_KEYS, "investigation");
  }

  async getInvestigation(caseId: string, investigationId: string): Promise<Investigation> {
    const body = await this.request(
      `/cases/${segment(caseId)}/investigations/${segment(investigationId)}`,
    );
    return expectObject(body, [...INVESTIGATION_KEYS, "report"], "investigation");
  }

  async runInvestigation(
    caseId: string,
    findingId: string,
    dataset: AuditRunRequest,
    requestedBy: string,
  ): Promise<Investigation> {
    const body = await this.post(
      `/cases/${segment(caseId)}/findings/${segment(findingId)}/investigations`,
      { dataset, requested_by: requestedBy },
    );
    return expectObject(body, [...INVESTIGATION_KEYS, "report"], "investigation");
  }

  /** Link to the stored report rendered as Markdown. */
  reportMarkdownUrl(caseId: string, investigationId: string): string {
    return `${this.baseUrl}/cases/${segment(caseId)}/investigations/${segment(investigationId)}/report.md`;
  }
}
