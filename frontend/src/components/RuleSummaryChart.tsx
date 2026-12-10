import { useMemo } from "react";

import type { RuleSummary } from "../api/types";
import { EChart } from "./charts/EChart";

/** Findings per rule for one audit run, as a horizontal bar chart. */
export function RuleSummaryChart({ summaries }: { summaries: RuleSummary[] }) {
  const option = useMemo(
    () => ({
      // Fixed left margin for the rule names (longest: "segregation_of_duties").
      grid: { left: 160, right: 24, top: 8, bottom: 24 },
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      xAxis: { type: "value", minInterval: 1 },
      yAxis: { type: "category", inverse: true, data: summaries.map((s) => s.rule_id) },
      series: [
        {
          type: "bar",
          name: "Findings",
          data: summaries.map((s) => s.finding_count),
          itemStyle: { color: "#1f4e8c" },
        },
      ],
    }),
    [summaries],
  );
  return (
    <EChart
      option={option}
      description={`Findings per rule: ${summaries
        .map((s) => `${s.rule_id} ${s.finding_count}`)
        .join(", ")}`}
    />
  );
}
