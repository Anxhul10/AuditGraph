import { useState } from "react";

import type { ApiClient } from "../api/client";
import type { AuditRunRequest, Finding, TransactionPage } from "../api/types";
import { datasetKey } from "../app/DatasetContext";
import { routeHref } from "../app/routes";
import { FindingDetail } from "../components/FindingDetail";
import { Badge, Card, Grid } from "../components/layout/Card";
import { PageHeader } from "../components/layout/PageHeader";
import { RequireAudit } from "../components/RequireAudit";
import { ResourceView } from "../components/ResourceView";
import { EmptyState } from "../components/StatusMessage";
import { useResource } from "../hooks/useResource";
import { formatCell, formatDateTime, humanize, REVIEW_STATUS_LABELS } from "../format";

const TABLES = [
  ["payments", "Payments"],
  ["invoices", "Invoices"],
  ["purchase_orders", "Purchase orders"],
] as const;

export function FindingDetailPage({ client, findingId }: { client: ApiClient; findingId: string }) {
  return (
    <div className="page">
      <RequireAudit>
        {(audit, dataset) => {
          const finding = audit.findings.find((f) => f.finding_id === findingId);
          if (!finding) {
            return (
              <EmptyState title="Finding not found in this dataset">
                <span className="mono">{findingId}</span> is not produced by the audit of{" "}
                {audit.dataset_id}. <a href={routeHref({ page: "findings" })}>Back to findings</a>
              </EmptyState>
            );
          }
          return <Detail client={client} finding={finding} dataset={dataset} />;
        }}
      </RequireAudit>
    </div>
  );
}

function Detail({
  client,
  finding,
  dataset,
}: {
  client: ApiClient;
  finding: Finding;
  dataset: AuditRunRequest;
}) {
  return (
    <>
      <PageHeader
        breadcrumb={<a href={routeHref({ page: "findings" })}>Findings</a>}
        title={finding.title}
        description={finding.description}
      />
      <Grid min={320}>
        <Card title="Finding">
          <dl className="definition-list">
            <dt>Finding ID</dt>
            <dd className="mono">{finding.finding_id}</dd>
            <dt>Rule</dt>
            <dd>{humanize(finding.rule_id)}</dd>
            <dt>Severity</dt>
            <dd>
              <Badge variant={finding.severity}>{finding.severity}</Badge>
            </dd>
            <dt>Risk score</dt>
            <dd>{finding.risk_score.toFixed(2)}</dd>
            <dt>Dataset</dt>
            <dd className="mono">{finding.dataset_id}</dd>
          </dl>
          <p className="small muted">An anomaly raised by a rule for human review. It is not a fraud determination.</p>
        </Card>
        <LinkedCases client={client} findingId={finding.finding_id} />
      </Grid>
      <Card title="Evidence" subtitle={`${finding.evidence.length} stored records support this finding.`}>
        <FindingDetail finding={finding} />
      </Card>
      <RelatedTransactionsCard client={client} finding={finding} dataset={dataset} />
    </>
  );
}

function LinkedCases({ client, findingId }: { client: ApiClient; findingId: string }) {
  const cases = useResource(`cases:${findingId}`, () => client.listCases(findingId));
  return (
    <Card title="Investigation cases" tone="human" subtitle="Cases this finding has been added to.">
      <ResourceView resource={cases} what="Case storage">
        {(list) =>
          list.length === 0 ? (
            <EmptyState title="Not in any case">Add the finding to a case through the API to review it.</EmptyState>
          ) : (
            <ul className="plain-list">
              {list.map((c) => (
                <li key={c.case_id}>
                  <a href={routeHref({ page: "case", caseId: c.case_id, findingId })}>{c.title}</a>{" "}
                  <Badge variant="human">{humanize(c.status)}</Badge>
                  <div className="timeline__meta">
                    {c.case_id} · opened {formatDateTime(c.created_at)} by {c.created_by}
                  </div>
                </li>
              ))}
            </ul>
          )
        }
      </ResourceView>
      <p className="small muted">Review statuses: {Object.values(REVIEW_STATUS_LABELS).join(", ")}.</p>
    </Card>
  );
}

function RelatedTransactionsCard({
  client,
  finding,
  dataset,
}: {
  client: ApiClient;
  finding: Finding;
  dataset: AuditRunRequest;
}) {
  const [table, setTable] = useState<(typeof TABLES)[number][0]>("payments");
  const related = useResource(`${datasetKey(dataset)}:${finding.finding_id}`, () =>
    client.findingTransactions(dataset, finding.finding_id, 50),
  );
  return (
    <Card
      title="Related transactions"
      subtitle="Records the finding references, plus records one purchase order, invoice or payment link away."
    >
      <ResourceView resource={related} what="Related transactions">
        {(data) => (
          <div className="stack">
            <div className="chips" role="group" aria-label="Transaction table">
              {TABLES.map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  className="chip"
                  aria-pressed={table === key}
                  onClick={() => setTable(key)}
                >
                  {label} ({data[key].total})
                </button>
              ))}
            </div>
            <TransactionTable page={data[table]} />
          </div>
        )}
      </ResourceView>
    </Card>
  );
}

function TransactionTable({ page }: { page: TransactionPage }) {
  const first = page.items[0];
  if (!first) {
    return <EmptyState title="No related records in this table" />;
  }
  const columns = Object.keys(first).filter((c) => c !== "referenced_by_finding");
  const idColumn = columns[0] ?? "";
  return (
    <div className="table-wrap">
      <table className="table">
        <thead>
          <tr>
            {columns.map((column) => (
              <th key={column} scope="col">
                {humanize(column)}
              </th>
            ))}
            <th scope="col">Link to finding</th>
          </tr>
        </thead>
        <tbody>
          {page.items.map((row, index) => (
            <tr key={String(row[idColumn] ?? index)}>
              {columns.map((column) => (
                <td key={column} className={column.includes("amount") ? "table__numeric" : undefined}>
                  {formatCell(row[column])}
                </td>
              ))}
              <td>{row.referenced_by_finding ? <Badge>referenced</Badge> : <span className="muted">linked</span>}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {page.truncated ? (
        <p className="small muted">
          Showing {page.items.length} of {page.total} records.
        </p>
      ) : null}
    </div>
  );
}
