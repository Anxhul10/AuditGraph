import type {
  GraphEdge,
  GraphEdgeType,
  GraphNode,
  GraphNodeType,
  VendorRelationshipView,
} from "../../api/types";
import type { ChartOption } from "../charts/EChart";

export const NODE_TYPES: { type: GraphNodeType; label: string; colour: string }[] = [
  { type: "vendor", label: "Vendor", colour: "#1f4e8c" },
  { type: "bank_account", label: "Shared bank account", colour: "#b54708" },
  { type: "employee", label: "Common approver (employee)", colour: "#155e75" },
];

export const EDGE_LABELS: Record<GraphEdgeType, string> = {
  has_bank_account: "Paid into bank account (exact match)",
  similar_name: "Similar name (fuzzy match)",
  approved_payments_to: "Approved payments to (exact, from payments)",
};

const EDGE_COLOURS: Record<GraphEdgeType, string> = {
  has_bank_account: "#b54708",
  similar_name: "#6941c6",
  approved_payments_to: "#155e75",
};

/** Compact node label; the full name is in the tooltip and the selection panel. */
export function shortLabel(node: GraphNode): string {
  if (node.node_type === "bank_account") return `Account …${node.label.slice(-4)}`;
  return node.entity_id;
}

export function edgeLabel(edge: GraphEdge): string {
  return `${EDGE_LABELS[edge.edge_type]}, confidence ${edge.confidence.toFixed(2)}`;
}

/** ECharts option drawing exactly the nodes and edges the backend supplied. */
export function buildGraphOption(view: VendorRelationshipView): ChartOption {
  const categories = NODE_TYPES.map((t) => ({ name: t.label, itemStyle: { color: t.colour } }));
  return {
    tooltip: {
      formatter: (params: { dataType?: string; data?: { name?: string; tooltip?: string } }) =>
        params.data?.tooltip ?? params.data?.name ?? "",
    },
    legend: [{ data: categories.map((c) => c.name), bottom: 0 }],
    series: [
      {
        type: "graph",
        layout: "force",
        roam: true,
        draggable: true,
        categories,
        force: { repulsion: 260, edgeLength: [70, 160], gravity: 0.08 },
        label: { show: true, position: "right", fontSize: 11 },
        emphasis: { focus: "adjacency" },
        data: view.nodes.map((node) => ({
          id: node.id,
          name: shortLabel(node),
          category: NODE_TYPES.findIndex((t) => t.type === node.node_type),
          symbol: node.node_type === "vendor" ? "circle" : node.node_type === "employee" ? "rect" : "diamond",
          symbolSize: node.node_type === "vendor" ? 18 : 14,
          tooltip: `${NODE_TYPES.find((t) => t.type === node.node_type)?.label}: ${
            node.node_type === "vendor" ? `${node.entity_id} ${node.label}` : node.label
          }`,
        })),
        links: view.edges.map((edge) => ({
          source: edge.source,
          target: edge.target,
          value: edge.id,
          tooltip: edgeLabel(edge),
          lineStyle: {
            color: EDGE_COLOURS[edge.edge_type],
            type: edge.match === "fuzzy" ? "dashed" : "solid",
            width: 1 + 2 * edge.confidence,
            opacity: 0.85,
          },
        })),
      },
    ],
  };
}
