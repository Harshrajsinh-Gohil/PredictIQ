import { useEffect, useRef } from "react";
import Plotly from "plotly.js-dist-min";
import { useTheme } from "../context/ThemeContext";
import { DataTable } from "./DataTable";

export type ChartTable = { columns: string[]; rows: any[][] };

/** Plotly chart with a theme-aware layout and an optional data-table alternative. */
export function PlotlyChart({
  data,
  layout,
  height = 340,
  table,
  ariaLabel = "Chart",
}: {
  data: any[];
  layout?: any;
  height?: number;
  table?: ChartTable;
  ariaLabel?: string;
}) {
  const ref = useRef<HTMLDivElement | null>(null);
  const { resolved } = useTheme();
  const dark = resolved === "dark";
  const dataKey = JSON.stringify(data);
  const layoutKey = JSON.stringify(layout || {});

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const userLayout = layout || {};
    const grid = dark ? "#1e293b" : "#e2e8f0";
    const line = dark ? "#334155" : "#cbd5e1";
    const base: any = {
      autosize: true,
      height,
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: { color: dark ? "#e2e8f0" : "#334155", size: 12 },
      colorway: ["#3b66f6", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6", "#06b6d4", "#ec4899", "#84cc16"],
      margin: { l: 60, r: 24, t: 44, b: 52 },
      xaxis: { gridcolor: grid, zerolinecolor: line, automargin: true, linecolor: line },
      yaxis: { gridcolor: grid, zerolinecolor: line, automargin: true, linecolor: line },
      legend: { bgcolor: "rgba(0,0,0,0)", orientation: "h", y: -0.2 },
      hoverlabel: { bgcolor: dark ? "#0f172a" : "#ffffff", bordercolor: line, font: { color: dark ? "#e2e8f0" : "#0f172a" } },
    };
    const merged = {
      ...base,
      ...userLayout,
      font: { ...base.font, ...(userLayout.font || {}) },
      margin: { ...base.margin, ...(userLayout.margin || {}) },
      xaxis: { ...base.xaxis, ...(userLayout.xaxis || {}) },
      yaxis: { ...base.yaxis, ...(userLayout.yaxis || {}) },
      legend: { ...base.legend, ...(userLayout.legend || {}) },
    };
    try {
      Plotly.react(el, data, merged, { displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d"] }).catch(() => undefined);
    } catch {
      // Plotly can throw on unusual data; the table alternative still shows the values.
    }
  }, [dataKey, layoutKey, dark, height]);

  useEffect(() => {
    const el = ref.current;
    return () => {
      if (el) {
        try {
          Plotly.purge(el);
        } catch {
          // ignore
        }
      }
    };
  }, []);

  useEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => {
      try {
        Plotly.Plots.resize(el);
      } catch {
        // ignore
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  return (
    <div>
      <div ref={ref} role="img" aria-label={ariaLabel} style={{ width: "100%", minHeight: height }} />
      {table && table.rows.length > 0 && (
        <details className="mt-2 text-xs">
          <summary className="cursor-pointer select-none text-brand-600 hover:underline dark:text-brand-400">Show data table</summary>
          <div className="mt-2">
            <DataTable columns={table.columns} rows={table.rows} dense />
          </div>
        </details>
      )}
    </div>
  );
}
