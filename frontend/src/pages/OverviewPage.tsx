import { useMemo } from "react";

import type { ApiClient } from "../api/client";
import type { AuditRunRequest, AuditRunResponse, Severity } from "../api/types";
import { datasetKey } from "../app/DatasetContext";
import { routeHref } from "../app/routes";
import { EChart } from "../components/charts/EChart";
import { Badge, Card, Grid, StatCard } from "../components/layout/Card";
import { PageHeader } from "../components/layout/PageHeader";
import { RequireAudit } from "../components/RequireAudit";
import { ResourceView } from "../components/ResourceView";
import { RuleSummaryChart } from "../components/RuleSummaryChart";
import { EmptyState } from "../components/StatusMessage";
import { useResource } from "../hooks/useResource";
import { formatDateTime, humanize, REVIEW_STATUS_LABELS } from "../format";

const SEVERITIES: Severity[] = ["high", "medium", "low"];
const SEVERITY_COLOURS: Record<Severity, string> = {
  high: "#b42318",
  medium: "#b54708",
  low: "#2f6b4f",
};

export function OverviewPage({ client }: { client: ApiClient }) {
  return (
    <div className="page">
      <PageHeader
        title="Risk overview"
        description="Anomalies raised by the deterministic audit rules, vendor relationship indicators and human review activity. An anomaly is a concern for review, not a fraud determination."
      />
      <RequireAudit>
        {(audit, dataset) => <AnomalySection audit={audit} dataset={dataset} client={client} />}
      </RequireAudit>
      <ReviewSection client={client} />
    </div>
  );
}

function AnomalySection({
  audit,
  dataset,
  client,
}: {
  audit: AuditRunResponse;
  dataset: AuditRunRequest;
  client: ApiClient;
}) {
  const bySeverity = useMemo(
    () =>
      Object.fromEntries(
        SEVERITIES.map((s) => [s, audit.findings.filter((f) => f.severity === s).length]),
      ) as Record<Severity, number>,
    [audit.findings],
  );
  const rulesWithFindings = audit.rule_summaries.filter((s) => s.finding_count > 0).length;
  const severityOption = useMemo(
    () => ({
      tooltip: { trigger: "item" },
      legend: { bottom: 0 },
      series: [
        {
          type: "pie",
          radius: ["45%", "70%"],
          data: SEVERITIES.map((s) => ({
            name: s,
            value: bySeverity[s],
            itemStyle: { color: SEVERITY_COLOURS[s] },
          })),
        },
      ],
    }),
    [bySeverity],
  );

  return (
    <>
      <h2 className="section-label">Anomalies raised by rules (not review outcomes)</h2>
      <Grid min={200}>
        <StatCard label="Total findings" value={audit.finding_count} hint={audit.dataset_id} />
        <StatCard label="High severity" value={bySeverity.high} />
        <StatCard
          label="Rules with findings"
          value={`${rulesWithFindings} of ${audit.rule_summaries.length}`}
        />
        <StatCard
          label="Rules enabled"
          value={audit.rule_summaries.filter((s) => s.enabled).length}
        />
      </Grid>
      {audit.finding_count === 0 ? (
        <EmptyState title="No findings">The enabled rules raised no concerns for this dataset.</EmptyState>
      ) : (
        <Grid min={360}>
          <Card title="Findings by rule">
            <RuleSummaryChart summaries={audit.rule_summaries} />
          </Card>
          <Card title="Severity distribution">
            <EChart
              option={severityOption}
              description={`Severity: ${SEVERITIES.map((s) => `${s} ${bySeverity[s]}`).join(", ")}`}
            />
          </Card>
        </Grid>
      )}
      <VendorRiskCard client={client} dataset={dataset} />
    </>
  );
}

function VendorRiskCard({ client, dataset }: { client: ApiClient; dataset: AuditRunRequest }) {
  const graph = useResource(datasetKey(dataset), () => client.vendorRelationships(dataset));
  return (
    <Card
      title="Vendor relationship indicators"
      subtitle="Shared bank accounts and corroborated similar names, with their risk components. Indicators are prompts for review."
      actions={
        <a className="button button--secondary" href={routeHref({ page: "graph" })}>
          Open graph
        </a>
      }
    >
      <ResourceView resource={graph} what="Vendor relationships">
        {(view) =>
          view.relationships.length === 0 ? (
            <EmptyState title="No vendor relationships">
              No shared bank accounts or corroborated similar names were found.
            </EmptyState>
          ) : (
            <div className="table-wrap">
              <table className="table">
                <thead>
                  <tr>
                    <th scope="col">Basis</th>
                    <th scope="col">Vendors</th>
                    <th scope="col">Indicator level</th>
                    <th scope="col">Contributing components</th>
                  </tr>
                </thead>
                <tbody>
                  {view.relationships.slice(0, 10).map((r) => (
                    <tr key={r.relationship_id}>
                      <td>{humanize(r.basis)}</td>
                      <td>
                        {r.vendor_ids.map((id, i) => (
                          <div key={id}>
                            <span className="mono">{id}</span> {r.vendor_names[i] ?? ""}
                          </div>
                        ))}
                      </td>
                      <td>
                        <Badge variant={r.risk_level}>{r.risk_level}</Badge>
                      </td>
                      <td>
                        {r.components
                          .filter((c) => c.contributes)
                          .map((c) => humanize(c.component))
                          .join(", ") || "none"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {view.relationships.length > 10 ? (
                <p className="small muted">
                  Showing 10 of {view.relationships_total}. The graph page lists all of them.
                </p>
              ) : null}
            </div>
          )
        }
      </ResourceView>
    </Card>
  );
}

function ReviewSection({ client }: { client: ApiClient }) {
  const summary = useResource("summary", () => client.reviewSummary());
  const activity = useResource("activity", () => client.activity(10));

  return (
    <>
      <h2 className="section-label">Human review outcomes (decided by people in cases)</h2>
      <Grid min={360}>
        <Card
          title="Review outcomes"
          tone="human"
          subtitle="Statuses recorded by reviewers for findings added to cases."
        >
          <ResourceView resource={summary} what="Review summary">
            {(data) =>
              data.case_finding_count === 0 ? (
                <EmptyState title="No findings are in cases yet">
                  Review outcomes appear once findings are added to investigation cases.
                </EmptyState>
              ) : (
                <dl className="definition-list">
                  {Object.entries(data.finding_review_status_counts).map(([status, count]) => (
                    <div key={status} style={{ display: "contents" }}>
                      <dt>{REVIEW_STATUS_LABELS[status as keyof typeof REVIEW_STATUS_LABELS]}</dt>
                      <dd>{count}</dd>
                    </div>
                  ))}
                  <dt>Findings in cases</dt>
                  <dd>{data.case_finding_count}</dd>
                  <dt>Cases open / in review / closed</dt>
                  <dd>
                    {data.case_status_counts.open} / {data.case_status_counts.in_review} /{" "}
                    {data.case_status_counts.closed}
                  </dd>
                </dl>
              )
            }
          </ResourceView>
        </Card>
        <Card title="Recent investigation activity" subtitle="Newest events across all cases.">
          <ResourceView resource={activity} what="Investigation activity">
            {(entries) =>
              entries.length === 0 ? (
                <EmptyState title="No activity yet" />
              ) : (
                <ul className="plain-list">
                  {entries.map((entry) => (
                    <li key={entry.history_id}>
                      <div>
                        {entry.action === "investigation_recorded" ? (
                          <Badge variant="ai">AI investigation</Badge>
                        ) : (
                          <Badge variant="human">{humanize(entry.action)}</Badge>
                        )}{" "}
                        {entry.case_id ? (
                          <a href={routeHref({ page: "case", caseId: entry.case_id, findingId: null })}>
                            {entry.case_id}
                          </a>
                        ) : null}
                      </div>
                      <div className="timeline__meta">
                        {entry.actor} · <time dateTime={entry.occurred_at}>{formatDateTime(entry.occurred_at)}</time>
                      </div>
                    </li>
                  ))}
                </ul>
              )
            }
          </ResourceView>
        </Card>
      </Grid>
    </>
  );
}
