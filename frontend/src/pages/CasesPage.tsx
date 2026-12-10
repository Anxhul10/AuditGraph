import type { ApiClient } from "../api/client";
import { routeHref } from "../app/routes";
import { Badge, Card } from "../components/layout/Card";
import { PageHeader } from "../components/layout/PageHeader";
import { ResourceView } from "../components/ResourceView";
import { EmptyState } from "../components/StatusMessage";
import { useResource } from "../hooks/useResource";
import { formatDateTime, humanize } from "../format";

export function CasesPage({ client }: { client: ApiClient }) {
  const cases = useResource("cases", () => client.listCases());
  return (
    <div className="page">
      <PageHeader
        title="Investigation cases"
        description="Cases group findings for human review. Reviewers record every decision; AI investigations only advise."
      />
      <Card>
        <ResourceView resource={cases} what="Case storage">
          {(list) =>
            list.length === 0 ? (
              <EmptyState title="No cases yet">
                Create a case and assign findings through the API (POST /cases).
              </EmptyState>
            ) : (
              <div className="table-wrap">
                <table className="table">
                  <thead>
                    <tr>
                      <th scope="col">Case</th>
                      <th scope="col">Status</th>
                      <th scope="col" className="table__numeric">
                        Findings
                      </th>
                      <th scope="col">Dataset</th>
                      <th scope="col">Opened</th>
                    </tr>
                  </thead>
                  <tbody>
                    {list.map((c) => (
                      <tr key={c.case_id}>
                        <td>
                          <a href={routeHref({ page: "case", caseId: c.case_id, findingId: null })}>
                            {c.title}
                          </a>
                          <div className="mono muted">{c.case_id}</div>
                        </td>
                        <td>
                          <Badge variant="human">{humanize(c.status)}</Badge>
                        </td>
                        <td className="table__numeric">{c.finding_count}</td>
                        <td className="mono">{c.dataset_id}</td>
                        <td>
                          {formatDateTime(c.created_at)}
                          <div className="small muted">{c.created_by}</div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )
          }
        </ResourceView>
      </Card>
    </div>
  );
}
