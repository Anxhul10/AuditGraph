import { useMemo, useState } from "react";

import type { ApiClient } from "../api/client";
import type { AuditRunRequest, VendorRelationshipView } from "../api/types";
import { datasetKey, useDataset } from "../app/DatasetContext";
import { EChart, type ChartClick } from "../components/charts/EChart";
import { buildGraphOption, edgeLabel, NODE_TYPES } from "../components/graph/graphOption";
import { SelectionPanel, type GraphSelection } from "../components/graph/SelectionPanel";
import { Badge, Card } from "../components/layout/Card";
import { PageHeader } from "../components/layout/PageHeader";
import { ResourceView } from "../components/ResourceView";
import { EmptyState } from "../components/StatusMessage";
import { useResource } from "../hooks/useResource";
import { humanize } from "../format";

export function GraphPage({ client }: { client: ApiClient }) {
  const { dataset } = useDataset();
  return (
    <div className="page">
      <PageHeader
        title="Vendor relationships"
        description="Relationships computed by the backend: vendors sharing a bank account, similar vendor names, and employees who approve payments to every vendor in a relationship. Connections are prompts for review, not evidence of wrongdoing."
      />
      {dataset ? (
        <GraphLoader client={client} dataset={dataset} />
      ) : (
        <EmptyState title="No dataset selected">Choose a dataset in the header.</EmptyState>
      )}
    </div>
  );
}

function GraphLoader({ client, dataset }: { client: ApiClient; dataset: AuditRunRequest }) {
  const view = useResource(datasetKey(dataset), () => client.vendorRelationships(dataset));
  return (
    <ResourceView resource={view} what="Vendor relationship graph" loadingMessage="Building the vendor graph…">
      {(data) =>
        data.nodes.length === 0 ? (
          <EmptyState title="No vendor relationships">
            No shared bank accounts or similar vendor names were found in {data.dataset_id}.
          </EmptyState>
        ) : (
          <GraphView view={data} />
        )
      }
    </ResourceView>
  );
}

export function GraphView({ view }: { view: VendorRelationshipView }) {
  const [selection, setSelection] = useState<GraphSelection>(null);
  const option = useMemo(() => buildGraphOption(view), [view]);

  function handleClick(event: ChartClick) {
    const data = event.data as { id?: string; value?: string } | undefined;
    if (event.dataType === "node" && data?.id) setSelection({ kind: "node", id: data.id });
    if (event.dataType === "edge" && data?.value) setSelection({ kind: "edge", id: data.value });
  }

  return (
    <>
      <div className="graph-layout">
        <Card
          title="Relationship graph"
          subtitle={`${view.nodes.length} nodes, ${view.edges.length} connections · ${view.dataset_id}`}
        >
          <ul className="legend" aria-label="Legend">
            <li>
              <span className="legend__swatch" /> Exact match (identifier or payment records)
            </li>
            <li>
              <span className="legend__swatch legend__swatch--dashed" /> Fuzzy match (similar names)
            </li>
            <li>Line width shows confidence</li>
            {NODE_TYPES.map((t) => (
              <li key={t.type}>
                <span style={{ color: t.colour }} aria-hidden="true">
                  ●
                </span>{" "}
                {t.label}
              </li>
            ))}
          </ul>
          <EChart
            option={option}
            height={520}
            onClick={handleClick}
            description={`Vendor relationship graph with ${view.nodes.length} nodes and ${view.edges.length} connections. The connections table lists every connection.`}
          />
        </Card>
        <Card title="Selection" subtitle="Evidence and provenance">
          <SelectionPanel view={view} selection={selection} />
        </Card>
      </div>
      <Card title="Connections" subtitle="Every connection drawn above, as supplied by the backend.">
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th scope="col">Connection</th>
                <th scope="col">Match</th>
                <th scope="col" className="table__numeric">
                  Confidence
                </th>
                <th scope="col">Provenance</th>
                <th scope="col">
                  <span className="visually-hidden">Select</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {view.edges.map((edge) => (
                <tr
                  key={edge.id}
                  className={selection?.kind === "edge" && selection.id === edge.id ? "table__selected" : undefined}
                >
                  <td>
                    {nodeLabel(view, edge.source)} → {nodeLabel(view, edge.target)}
                    <div className="muted small">{edgeLabel(edge)}</div>
                  </td>
                  <td>
                    <Badge variant={edge.match}>{edge.match}</Badge>
                    {edge.status ? <div className="small muted">{humanize(edge.status)}</div> : null}
                  </td>
                  <td className="table__numeric">{edge.confidence.toFixed(2)}</td>
                  <td className="mono">{edge.provenance}</td>
                  <td>
                    <button
                      type="button"
                      className="button button--link"
                      onClick={() => setSelection({ kind: "edge", id: edge.id })}
                    >
                      Details
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
      <Card title="Relationship indicators" subtitle={view.note}>
        <ul className="plain-list">
          {view.relationships.map((r) => (
            <li key={r.relationship_id}>
              <div>
                <strong>{humanize(r.basis)}</strong>: {r.vendor_ids.join(", ")}{" "}
                <Badge variant={r.risk_level}>{r.risk_level} indicator level</Badge>
              </div>
              <ul className="small">
                {r.components.map((c) => (
                  <li key={c.component}>
                    <strong>{humanize(c.component)}</strong>
                    {c.contributes ? " (contributes)" : " (does not contribute)"}: {c.explanation}
                  </li>
                ))}
              </ul>
            </li>
          ))}
        </ul>
        {view.truncated ? (
          <p className="small muted">
            Showing {view.relationships.length} of {view.relationships_total} relationships.
          </p>
        ) : null}
      </Card>
    </>
  );
}

function nodeLabel(view: VendorRelationshipView, id: string): string {
  const node = view.nodes.find((n) => n.id === id);
  if (!node) return id;
  return node.node_type === "vendor" ? `${node.entity_id} ${node.label}` : node.label;
}
