import { useMemo, useState } from "react";

import type { AuditRunResponse, Severity } from "../api/types";
import { FindingsTable, Pagination } from "../components/findings/FindingsTable";
import { Card } from "../components/layout/Card";
import { PageHeader } from "../components/layout/PageHeader";
import { RequireAudit } from "../components/RequireAudit";
import { EmptyState } from "../components/StatusMessage";
import { humanize } from "../format";

export const PAGE_SIZE = 20;
const SEVERITIES: Severity[] = ["high", "medium", "low"];

export function FindingsExplorerPage() {
  return (
    <div className="page">
      <PageHeader
        title="Findings"
        description="Every finding from the deterministic audit of the selected dataset. Filter by rule or severity and open a finding to see its evidence and related transactions."
      />
      <RequireAudit>{(audit) => <Explorer audit={audit} />}</RequireAudit>
    </div>
  );
}

function toggle<T>(values: T[], value: T): T[] {
  return values.includes(value) ? values.filter((v) => v !== value) : [...values, value];
}

function Explorer({ audit }: { audit: AuditRunResponse }) {
  const [rules, setRules] = useState<string[]>([]);
  const [severities, setSeverities] = useState<Severity[]>([]);
  const [page, setPage] = useState(0);

  const filtered = useMemo(
    () =>
      audit.findings.filter(
        (f) =>
          (rules.length === 0 || rules.includes(f.rule_id)) &&
          (severities.length === 0 || severities.includes(f.severity)),
      ),
    [audit.findings, rules, severities],
  );
  const lastPage = Math.max(0, Math.ceil(filtered.length / PAGE_SIZE) - 1);
  const current = Math.min(page, lastPage);
  const visible = filtered.slice(current * PAGE_SIZE, (current + 1) * PAGE_SIZE);

  if (audit.findings.length === 0) {
    return <EmptyState title="No findings">The enabled rules raised no concerns for this dataset.</EmptyState>;
  }

  return (
    <Card
      title={`${filtered.length} of ${audit.finding_count} findings`}
      subtitle={`Dataset ${audit.dataset_id}`}
    >
      <div className="stack">
        <fieldset className="plain-fieldset" style={{ border: 0, margin: 0, padding: 0 }}>
          <legend className="small muted">Rule</legend>
          <div className="chips">
            {audit.rule_summaries.map((summary) => (
              <button
                key={summary.rule_id}
                type="button"
                className="chip"
                aria-pressed={rules.includes(summary.rule_id)}
                onClick={() => {
                  setRules((values) => toggle(values, summary.rule_id));
                  setPage(0);
                }}
              >
                {humanize(summary.rule_id)} ({summary.finding_count})
              </button>
            ))}
          </div>
        </fieldset>
        <fieldset style={{ border: 0, margin: 0, padding: 0 }}>
          <legend className="small muted">Severity</legend>
          <div className="chips">
            {SEVERITIES.map((severity) => (
              <button
                key={severity}
                type="button"
                className="chip"
                aria-pressed={severities.includes(severity)}
                onClick={() => {
                  setSeverities((values) => toggle(values, severity));
                  setPage(0);
                }}
              >
                {humanize(severity)}
              </button>
            ))}
            {rules.length || severities.length ? (
              <button
                type="button"
                className="button button--link"
                onClick={() => {
                  setRules([]);
                  setSeverities([]);
                  setPage(0);
                }}
              >
                Clear filters
              </button>
            ) : null}
          </div>
        </fieldset>
        {filtered.length === 0 ? (
          <EmptyState title="No findings match these filters" />
        ) : (
          <>
            <FindingsTable findings={visible} />
            <Pagination page={current} pageSize={PAGE_SIZE} total={filtered.length} onPage={setPage} />
          </>
        )}
      </div>
    </Card>
  );
}
