import { useState } from "react";

import type { ApiClient } from "../api/client";
import type { Case, CaseFinding, InvestigationSummary, RecordReviewRequest, Review } from "../api/types";
import { useDataset } from "../app/DatasetContext";
import { routeHref } from "../app/routes";
import { FindingDetail } from "../components/FindingDetail";
import { Badge, Card } from "../components/layout/Card";
import { PageHeader } from "../components/layout/PageHeader";
import { ResourceView } from "../components/ResourceView";
import { ErrorState, EmptyState } from "../components/StatusMessage";
import { ReportView } from "../components/workspace/ReportView";
import { ReviewForm } from "../components/workspace/ReviewForm";
import { toApiError, useResource } from "../hooks/useResource";
import { formatDateTime, humanize, REVIEW_STATUS_LABELS } from "../format";

const REVIEWER_KEY = "auditgraph.reviewer";

interface Workspace {
  case: Case;
  findings: CaseFinding[];
  reviews: Review[];
  investigations: InvestigationSummary[];
}

export function CaseWorkspacePage({
  client,
  caseId,
  findingId,
}: {
  client: ApiClient;
  caseId: string;
  findingId: string | null;
}) {
  const [version, setVersion] = useState(0);
  const workspace = useResource(`${caseId}:${version}`, async (): Promise<Workspace> => {
    const [record, findings, reviews, investigations] = await Promise.all([
      client.getCase(caseId),
      client.caseFindings(caseId),
      client.caseReviews(caseId),
      client.listInvestigations(caseId),
    ]);
    return { case: record, findings, reviews, investigations };
  });
  const refresh = () => setVersion((value) => value + 1);

  return (
    <div className="page">
      <ResourceView resource={workspace} what="Case" loadingMessage="Loading the case…">
        {(data) => <WorkspaceView client={client} data={data} findingId={findingId} onChange={refresh} version={version} />}
      </ResourceView>
    </div>
  );
}

function WorkspaceView({
  client,
  data,
  findingId,
  onChange,
  version,
}: {
  client: ApiClient;
  data: Workspace;
  findingId: string | null;
  onChange: () => void;
  version: number;
}) {
  const selected = data.findings.find((f) => f.finding.finding_id === findingId) ?? null;
  return (
    <>
      <PageHeader
        breadcrumb={<a href={routeHref({ page: "cases" })}>Cases</a>}
        title={data.case.title}
        description={
          <>
            <Badge variant="human">{humanize(data.case.status)}</Badge> <span className="mono">{data.case.case_id}</span> ·
            dataset <span className="mono">{data.case.dataset_id}</span> · opened{" "}
            {formatDateTime(data.case.created_at)} by {data.case.created_by}
          </>
        }
      />
      <div className="split">
        <Card title="Findings in this case" subtitle="Review status is set only by people.">
          {data.findings.length === 0 ? (
            <EmptyState title="No findings in this case" />
          ) : (
            <ul className="plain-list">
              {data.findings.map((item) => {
                const id = item.finding.finding_id;
                return (
                  <li key={id} className={id === findingId ? "table__selected" : undefined}>
                    <a
                      href={routeHref({ page: "case", caseId: data.case.case_id, findingId: id })}
                      aria-current={id === findingId ? "true" : undefined}
                    >
                      {item.finding.title}
                    </a>
                    <div className="timeline__meta">
                      <Badge variant={item.finding.severity}>{item.finding.severity}</Badge>{" "}
                      <Badge variant="human">{REVIEW_STATUS_LABELS[item.review_status]}</Badge>
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
        </Card>
        <div className="stack">
          {selected ? (
            <FindingWorkspace
              client={client}
              data={data}
              item={selected}
              onChange={onChange}
              version={version}
            />
          ) : (
            <EmptyState title={findingId ? "This finding is not part of the case" : "Select a finding"}>
              Choose a finding to read its evidence, AI investigations and review history.
            </EmptyState>
          )}
          <CaseHistory client={client} caseId={data.case.case_id} version={version} />
        </div>
      </div>
    </>
  );
}

function FindingWorkspace({
  client,
  data,
  item,
  onChange,
  version,
}: {
  client: ApiClient;
  data: Workspace;
  item: CaseFinding;
  onChange: () => void;
  version: number;
}) {
  const findingId = item.finding.finding_id;
  const closed = data.case.status === "closed";
  const reviews = data.reviews.filter((r) => r.finding_id === findingId);
  const reviewer = window.localStorage.getItem(REVIEWER_KEY) ?? "";

  async function submitReview(review: RecordReviewRequest) {
    try {
      await client.recordReview(data.case.case_id, findingId, review);
    } catch (error) {
      throw new Error(toApiError(error).message);
    }
    window.localStorage.setItem(REVIEWER_KEY, review.reviewer);
    onChange();
  }

  return (
    <>
      <Card title={item.finding.title} subtitle={item.finding.description}>
        <p className="small muted">
          <span className="mono">{findingId}</span> · {humanize(item.finding.rule_id)} · added by {item.added_by} on{" "}
          {formatDateTime(item.added_at)} · <a href={routeHref({ page: "finding", findingId })}>Open in explorer</a>
        </p>
        <FindingDetail finding={item.finding} />
      </Card>

      <Card
        title="Human review"
        tone="human"
        subtitle={`Current status: ${REVIEW_STATUS_LABELS[item.review_status]}. Only a reviewer's decision changes it.`}
      >
        {closed ? (
          <p className="notice">This case is closed; no further decisions can be recorded.</p>
        ) : (
          <ReviewForm
            key={`${findingId}:${item.review_status}:${version}`}
            currentStatus={item.review_status}
            defaultReviewer={reviewer}
            disabled={false}
            onSubmit={submitReview}
          />
        )}
        <h3 className="section-label">Review history</h3>
        {reviews.length === 0 ? (
          <p className="muted small">No decisions recorded yet.</p>
        ) : (
          <ol className="plain-list" aria-label="Review history">
            {reviews.map((review) => (
              <li key={review.review_id}>
                <div>
                  <Badge variant="human">Human decision</Badge> {REVIEW_STATUS_LABELS[review.previous_status]} →{" "}
                  <strong>{REVIEW_STATUS_LABELS[review.decision]}</strong>
                </div>
                <p className="claim__statement small">{review.comment}</p>
                <div className="timeline__meta">
                  {review.reviewer} · <time dateTime={review.reviewed_at}>{formatDateTime(review.reviewed_at)}</time>
                </div>
              </li>
            ))}
          </ol>
        )}
      </Card>

      <Investigations
        client={client}
        caseRecord={data.case}
        findingId={findingId}
        summaries={data.investigations.filter((i) => i.finding_id === findingId)}
        defaultRequester={reviewer}
        onChange={onChange}
      />
    </>
  );
}

function Investigations({
  client,
  caseRecord,
  findingId,
  summaries,
  defaultRequester,
  onChange,
}: {
  client: ApiClient;
  caseRecord: Case;
  findingId: string;
  summaries: InvestigationSummary[];
  defaultRequester: string;
  onChange: () => void;
}) {
  const { dataset, audit } = useDataset();
  const [selectedId, setSelectedId] = useState<string | null>(summaries[0]?.investigation_id ?? null);
  const [requester, setRequester] = useState(defaultRequester);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const datasetMatches = audit.status === "success" && audit.result.dataset_id === caseRecord.dataset_id;

  async function run() {
    if (!dataset || !requester.trim()) {
      setError("Enter your name to request an investigation.");
      return;
    }
    setRunning(true);
    setError(null);
    try {
      const created = await client.runInvestigation(caseRecord.case_id, findingId, dataset, requester.trim());
      setSelectedId(created.investigation_id);
      onChange();
    } catch (failure) {
      setError(toApiError(failure).message);
    } finally {
      setRunning(false);
    }
  }

  const current = selectedId ?? summaries[0]?.investigation_id ?? null;
  return (
    <Card
      title="AI investigations"
      tone="ai"
      subtitle="AI-generated analysis, checked by the deterministic verifier. Advice only: it never changes the review status."
    >
      <div className="stack">
        {caseRecord.status !== "closed" ? (
          <div className="form-row">
            <label className="field">
              Requested by
              <input value={requester} onChange={(e) => setRequester(e.target.value)} maxLength={100} />
            </label>
            <button type="button" className="button button--secondary" disabled={running || !datasetMatches} onClick={() => void run()}>
              {running ? "Investigating…" : "Run AI investigation"}
            </button>
            {!datasetMatches ? (
              <p className="small muted">
                Select the case's dataset (<span className="mono">{caseRecord.dataset_id}</span>) in the header to run an
                investigation.
              </p>
            ) : null}
          </div>
        ) : null}
        {error ? <ErrorState title="The investigation could not be run" message={error} /> : null}
        {summaries.length === 0 ? (
          <p className="muted small">No AI investigation has been run for this finding.</p>
        ) : (
          <>
            <ul className="chips" aria-label="Investigations">
              {summaries.map((s) => (
                <li key={s.investigation_id} style={{ listStyle: "none" }}>
                  <button
                    type="button"
                    className="chip"
                    aria-pressed={s.investigation_id === current}
                    onClick={() => setSelectedId(s.investigation_id)}
                  >
                    {formatDateTime(s.created_at)} · {humanize(s.status)} · {s.verified_claim_count} verified /{" "}
                    {s.rejected_claim_count} rejected
                  </button>
                </li>
              ))}
            </ul>
            {current ? <InvestigationDetail client={client} caseId={caseRecord.case_id} investigationId={current} /> : null}
          </>
        )}
      </div>
    </Card>
  );
}

function InvestigationDetail({
  client,
  caseId,
  investigationId,
}: {
  client: ApiClient;
  caseId: string;
  investigationId: string;
}) {
  const investigation = useResource(investigationId, () => client.getInvestigation(caseId, investigationId));
  return (
    <ResourceView resource={investigation} what="Investigation report">
      {(data) => <ReportView investigation={data} markdownUrl={client.reportMarkdownUrl(caseId, investigationId)} />}
    </ResourceView>
  );
}

function CaseHistory({ client, caseId, version }: { client: ApiClient; caseId: string; version: number }) {
  const history = useResource(`${caseId}:history:${version}`, () => client.caseHistory(caseId));
  return (
    <Card title="Case audit history" subtitle="Append-only record of everything people and the AI investigator did.">
      <ResourceView resource={history} what="Case history">
        {(entries) => (
          <ol className="plain-list">
            {entries.map((entry) => (
              <li key={entry.history_id}>
                <div>
                  {entry.action === "investigation_recorded" ? (
                    <Badge variant="ai">AI investigation</Badge>
                  ) : (
                    <Badge variant="human">{humanize(entry.action)}</Badge>
                  )}{" "}
                  <span className="mono small">{entry.entity_id}</span>
                </div>
                <div className="timeline__meta">
                  {entry.actor} · <time dateTime={entry.occurred_at}>{formatDateTime(entry.occurred_at)}</time>
                </div>
              </li>
            ))}
          </ol>
        )}
      </ResourceView>
    </Card>
  );
}
