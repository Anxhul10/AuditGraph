import type { GraphEdge, GraphNode, VendorRelationshipView } from "../../api/types";
import { humanize } from "../../format";
import { Badge } from "../layout/Card";
import { EDGE_LABELS } from "./graphOption";

export type GraphSelection = { kind: "node"; id: string } | { kind: "edge"; id: string } | null;

/** Details, provenance and evidence for the selected node or edge. */
export function SelectionPanel({
  view,
  selection,
}: {
  view: VendorRelationshipView;
  selection: GraphSelection;
}) {
  if (!selection) {
    return (
      <p className="muted small">
        Select a node or connection in the graph, or a connection in the list, to see its
        evidence and provenance.
      </p>
    );
  }
  if (selection.kind === "node") {
    const node = view.nodes.find((n) => n.id === selection.id);
    return node ? <NodeDetails node={node} view={view} /> : null;
  }
  const edge = view.edges.find((e) => e.id === selection.id);
  return edge ? <EdgeDetails edge={edge} view={view} /> : null;
}

function nodeName(view: VendorRelationshipView, id: string): string {
  const node = view.nodes.find((n) => n.id === id);
  if (!node) return id;
  return node.node_type === "vendor" ? `${node.entity_id} ${node.label}` : node.label;
}

function NodeDetails({ node, view }: { node: GraphNode; view: VendorRelationshipView }) {
  const connections = view.edges.filter((e) => e.source === node.id || e.target === node.id);
  const relationships = view.relationships.filter((r) => r.vendor_ids.includes(node.entity_id));
  return (
    <div className="stack" aria-label="Selected node">
      <div>
        <Badge>{humanize(node.node_type)}</Badge> <strong>{node.label}</strong>
      </div>
      <dl className="definition-list">
        <dt>ID</dt>
        <dd className="mono">{node.entity_id}</dd>
        {node.department ? (
          <>
            <dt>Department</dt>
            <dd>{node.department}</dd>
          </>
        ) : null}
        <dt>Connections</dt>
        <dd>{connections.length}</dd>
      </dl>
      {relationships.length > 0 ? (
        <div>
          <h3 className="section-label">Risk indicators</h3>
          <ul className="plain-list small">
            {relationships.map((r) => (
              <li key={r.relationship_id}>
                {humanize(r.basis)} with {r.vendor_ids.filter((v) => v !== node.entity_id).join(", ")}:{" "}
                <Badge variant={r.risk_level}>{r.risk_level}</Badge>
              </li>
            ))}
          </ul>
        </div>
      ) : null}
      <p className="small muted">Being connected is not in itself evidence of wrongdoing.</p>
    </div>
  );
}

function EdgeDetails({ edge, view }: { edge: GraphEdge; view: VendorRelationshipView }) {
  return (
    <div className="stack" aria-label="Selected connection">
      <div>
        <Badge variant={edge.match}>{edge.match === "exact" ? "Exact match" : "Fuzzy match"}</Badge>{" "}
        <strong>{EDGE_LABELS[edge.edge_type]}</strong>
      </div>
      <dl className="definition-list">
        <dt>From</dt>
        <dd>{nodeName(view, edge.source)}</dd>
        <dt>To</dt>
        <dd>{nodeName(view, edge.target)}</dd>
        <dt>Confidence</dt>
        <dd>{edge.confidence.toFixed(2)}</dd>
        {edge.status ? (
          <>
            <dt>Match status</dt>
            <dd>{humanize(edge.status)}</dd>
          </>
        ) : null}
        {edge.similarity !== null ? (
          <>
            <dt>Name similarity</dt>
            <dd>{edge.similarity.toFixed(1)}</dd>
          </>
        ) : null}
        {edge.payment_count !== null ? (
          <>
            <dt>Payments</dt>
            <dd>
              {edge.payment_count} totalling INR {edge.total_amount}
            </dd>
          </>
        ) : null}
        <dt>Provenance</dt>
        <dd className="mono">{edge.provenance}</dd>
      </dl>
      {edge.corroborating_evidence.length > 0 ? (
        <div>
          <h3 className="section-label">Corroborating evidence</h3>
          <ul className="small">
            {edge.corroborating_evidence.map((text) => (
              <li key={text}>{text}</li>
            ))}
          </ul>
        </div>
      ) : null}
      {edge.conflicting_evidence.length > 0 ? (
        <div>
          <h3 className="section-label">Conflicting evidence</h3>
          <ul className="small">
            {edge.conflicting_evidence.map((text) => (
              <li key={text}>{text}</li>
            ))}
          </ul>
        </div>
      ) : null}
      <div>
        <h3 className="section-label">Source records</h3>
        <ul className="inline-list">
          {edge.source_refs.map((ref) => (
            <li key={ref}>
              <code>{ref}</code>
            </li>
          ))}
        </ul>
        {edge.source_ref_count > edge.source_refs.length ? (
          <p className="small muted">
            Showing {edge.source_refs.length} of {edge.source_ref_count} source records.
          </p>
        ) : null}
      </div>
    </div>
  );
}
