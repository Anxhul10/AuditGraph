import { BarChart } from "echarts/charts";
import { GridComponent, TooltipComponent } from "echarts/components";
import * as echarts from "echarts/core";
import { CanvasRenderer } from "echarts/renderers";
import { useEffect, useRef } from "react";

import type { RuleSummary } from "../api/types";

echarts.use([BarChart, GridComponent, TooltipComponent, CanvasRenderer]);

/** Findings per rule for one audit run, as a horizontal bar chart. */
export function RuleSummaryChart({ summaries }: { summaries: RuleSummary[] }) {
  const container = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!container.current) {
      return;
    }
    const chart = echarts.init(container.current);
    chart.setOption({
      // Fixed left margin for the rule names (longest: "segregation_of_duties").
      grid: { left: 160, right: 24, top: 8, bottom: 24 },
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      xAxis: { type: "value", minInterval: 1 },
      yAxis: {
        type: "category",
        inverse: true,
        data: summaries.map((summary) => summary.rule_id),
      },
      series: [
        {
          type: "bar",
          name: "Findings",
          data: summaries.map((summary) => summary.finding_count),
          itemStyle: { color: "#3b5b92" },
        },
      ],
    });
    const resize = () => chart.resize();
    window.addEventListener("resize", resize);
    return () => {
      window.removeEventListener("resize", resize);
      chart.dispose();
    };
  }, [summaries]);

  return (
    <figure className="chart">
      <figcaption className="chart__caption">Findings per rule</figcaption>
      <div
        ref={container}
        className="chart__canvas"
        role="img"
        aria-label={summaries
          .map((summary) => `${summary.rule_id}: ${summary.finding_count}`)
          .join(", ")}
      />
    </figure>
  );
}
