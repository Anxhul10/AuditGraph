import type { Finding } from "../../api/types";
import { routeHref } from "../../app/routes";
import { humanize } from "../../format";
import { Badge } from "../layout/Card";

/** One page of findings; each row links to its detail page. */
export function FindingsTable({ findings }: { findings: Finding[] }) {
  return (
    <div className="table-wrap">
      <table className="table">
        <thead>
          <tr>
            <th scope="col">Severity</th>
            <th scope="col">Finding</th>
            <th scope="col">Rule</th>
            <th scope="col" className="table__numeric">
              Evidence
            </th>
            <th scope="col" className="table__numeric">
              Risk score
            </th>
          </tr>
        </thead>
        <tbody>
          {findings.map((finding) => (
            <tr key={finding.finding_id} data-finding-id={finding.finding_id}>
              <td>
                <Badge variant={finding.severity}>{finding.severity}</Badge>
              </td>
              <td>
                <a href={routeHref({ page: "finding", findingId: finding.finding_id })}>
                  {finding.title}
                </a>
                <div className="mono muted">{finding.finding_id}</div>
              </td>
              <td>{humanize(finding.rule_id)}</td>
              <td className="table__numeric">{finding.evidence.length}</td>
              <td className="table__numeric">{finding.risk_score.toFixed(2)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Page controls for a bounded list. */
export function Pagination({
  page,
  pageSize,
  total,
  onPage,
}: {
  page: number;
  pageSize: number;
  total: number;
  onPage: (page: number) => void;
}) {
  const pages = Math.max(1, Math.ceil(total / pageSize));
  const first = total === 0 ? 0 : page * pageSize + 1;
  const last = Math.min(total, (page + 1) * pageSize);
  return (
    <nav className="pagination" aria-label="Pagination">
      <span>
        Showing {first}–{last} of {total}
      </span>
      <span className="pagination__buttons">
        <button
          type="button"
          className="button button--secondary"
          disabled={page === 0}
          onClick={() => onPage(page - 1)}
        >
          Previous
        </button>
        <span aria-live="polite">
          Page {page + 1} of {pages}
        </span>
        <button
          type="button"
          className="button button--secondary"
          disabled={page >= pages - 1}
          onClick={() => onPage(page + 1)}
        >
          Next
        </button>
      </span>
    </nav>
  );
}
