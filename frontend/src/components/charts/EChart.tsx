import { BarChart, GraphChart, PieChart } from "echarts/charts";
import { GridComponent, LegendComponent, TooltipComponent } from "echarts/components";
import * as echarts from "echarts/core";
import { CanvasRenderer } from "echarts/renderers";
import { useEffect, useRef } from "react";

echarts.use([
  BarChart,
  PieChart,
  GraphChart,
  GridComponent,
  LegendComponent,
  TooltipComponent,
  CanvasRenderer,
]);

export type ChartOption = echarts.EChartsCoreOption;
export interface ChartClick {
  dataType?: string;
  data?: unknown;
}

/**
 * One ECharts instance. ``description`` is the accessible text equivalent of the chart;
 * pages also show the underlying numbers as text or tables.
 */
export function EChart({
  option,
  description,
  height = 260,
  onClick,
}: {
  option: ChartOption;
  description: string;
  height?: number;
  onClick?: (event: ChartClick) => void;
}) {
  const container = useRef<HTMLDivElement>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);
  const clickRef = useRef(onClick);
  clickRef.current = onClick;

  useEffect(() => {
    if (!container.current) return;
    const chart = echarts.init(container.current);
    chartRef.current = chart;
    chart.on("click", (event) => clickRef.current?.(event as ChartClick));
    const observer = new ResizeObserver(() => chart.resize());
    observer.observe(container.current);
    return () => {
      observer.disconnect();
      chart.dispose();
      chartRef.current = null;
    };
  }, []);

  useEffect(() => {
    chartRef.current?.setOption(option, true);
  }, [option]);

  return (
    <div
      ref={container}
      className="echart"
      style={{ height }}
      role="img"
      aria-label={description}
    />
  );
}
