import { PlotlyChart } from "./PlotlyChart";
import { DataTable } from "./DataTable";
import { Alert, Card } from "./ui";
import { fmtMetric } from "../utils/format";

function NoData({ text }: { text: string }) {
  return <p className="text-sm text-slate-500 dark:text-slate-400">{text}</p>;
}

export function ConfusionMatrixChart({ confusion }: { confusion: any }) {
  if (!confusion || !Array.isArray(confusion.matrix) || confusion.matrix.length === 0) {
    return <NoData text="No confusion matrix is available for this split." />;
  }
  const labels: string[] = confusion.labels || confusion.matrix.map((_: any, i: number) => String(i));
  const z: number[][] = confusion.matrix;
  return (
    <PlotlyChart
      ariaLabel="Confusion matrix"
      height={Math.max(300, 80 + 44 * labels.length)}
      data={[{
        type: "heatmap",
        z,
        x: labels.map((l) => `Predicted: ${l}`),
        y: labels.map((l) => `Actual: ${l}`),
        colorscale: [[0, "#eff6ff"], [1, "#1d4ed8"]],
        text: z.map((row) => row.map((v) => String(v))),
        texttemplate: "%{text}",
        hovertemplate: "Actual %{y}, Predicted %{x}: %{z}<extra></extra>",
        showscale: false,
        xgap: 2,
        ygap: 2,
      }]}
      layout={{ margin: { l: 110, r: 20, t: 10, b: 90 }, yaxis: { autorange: "reversed", title: { text: "Actual class" } }, xaxis: { title: { text: "Predicted class" } } }}
      table={{ columns: ["Actual \\ Predicted", ...labels], rows: labels.map((l, i) => [l, ...z[i]]) }}
    />
  );
}

export function RocChart({ roc }: { roc: any }) {
  if (!roc || !Array.isArray(roc.curves) || roc.curves.length === 0) return <NoData text="ROC curves are not available for this split." />;
  const data: any[] = roc.curves.map((c: any) => ({
    type: "scatter",
    mode: "lines",
    x: c.x,
    y: c.y,
    name: `${c.label}${c.auc != null ? ` (AUC ${fmtMetric(c.auc, 3)})` : ""}`,
    line: { width: 2 },
    hovertemplate: "FPR %{x:.3f}, TPR %{y:.3f}<extra>%{fullData.name}</extra>",
  }));
  data.push({ type: "scatter", mode: "lines", x: [0, 1], y: [0, 1], name: "Chance", line: { dash: "dash", color: "#94a3b8", width: 1 }, hoverinfo: "skip" });
  return (
    <PlotlyChart
      ariaLabel="ROC curves on the test set"
      data={data}
      layout={{ xaxis: { title: { text: roc.type === "binary" ? "False positive rate" : "False positive rate (one-vs-rest)" }, range: [0, 1] }, yaxis: { title: { text: "True positive rate" }, range: [0, 1] }, showlegend: true }}
      table={{ columns: ["Curve", "AUC", "Points"], rows: roc.curves.map((c: any) => [c.label, fmtMetric(c.auc, 4), c.x?.length ?? 0]) }}
    />
  );
}

export function PrChart({ pr }: { pr: any }) {
  if (!pr || !Array.isArray(pr.curves) || pr.curves.length === 0) return <NoData text="Precision-recall curves are not available for this split." />;
  const data = pr.curves.map((c: any) => ({
    type: "scatter",
    mode: "lines",
    x: c.x,
    y: c.y,
    name: `${c.label}${c.ap != null ? ` (AP ${fmtMetric(c.ap, 3)})` : ""}`,
    line: { width: 2 },
    hovertemplate: "Recall %{x:.3f}, Precision %{y:.3f}<extra>%{fullData.name}</extra>",
  }));
  return (
    <PlotlyChart
      ariaLabel="Precision-recall curves on the test set"
      data={data}
      layout={{ xaxis: { title: { text: "Recall" }, range: [0, 1] }, yaxis: { title: { text: "Precision" }, range: [0, 1.05] }, showlegend: true }}
      table={{ columns: ["Curve", "Average precision", "Points"], rows: pr.curves.map((c: any) => [c.label, fmtMetric(c.ap, 4), c.x?.length ?? 0]) }}
    />
  );
}

export function CalibrationChart({ calibration }: { calibration: any }) {
  const bins: any[] = calibration?.bins || [];
  if (bins.length === 0) return <NoData text="Calibration bins are not available for this split (the test set may be too small)." />;
  return (
    <PlotlyChart
      ariaLabel="Calibration curve"
      data={[
        {
          type: "scatter",
          mode: "lines+markers",
          x: bins.map((b) => b.mean_predicted),
          y: bins.map((b) => b.fraction_positive),
          text: bins.map((b) => `${b.count} rows`),
          name: "Observed frequency",
          line: { color: "#3b66f6", width: 2 },
          hovertemplate: "Mean predicted %{x:.2f}<br>Observed %{y:.2f}<br>%{text}<extra></extra>",
        },
        { type: "scatter", mode: "lines", x: [0, 1], y: [0, 1], name: "Perfect calibration", line: { dash: "dash", color: "#94a3b8", width: 1 }, hoverinfo: "skip" },
      ]}
      layout={{
        xaxis: { title: { text: calibration.type === "binary" ? "Mean predicted probability (positive class)" : "Mean predicted confidence" }, range: [0, 1] },
        yaxis: { title: { text: calibration.type === "binary" ? "Fraction actually positive" : "Observed accuracy" }, range: [0, 1] },
        showlegend: true,
      }}
      table={{ columns: ["Bin", "Rows", "Mean predicted", "Observed"], rows: bins.map((b) => [`${b.bin_low}–${b.bin_high}`, b.count, fmtMetric(b.mean_predicted, 3), fmtMetric(b.fraction_positive, 3)]) }}
    />
  );
}

export function ActualVsPredictedChart({ data }: { data: any }) {
  if (!data || !Array.isArray(data.actual) || data.actual.length === 0) return <NoData text="Actual vs predicted points are not available." />;
  const all = [...data.actual, ...data.predicted];
  const lo = Math.min(...all);
  const hi = Math.max(...all);
  return (
    <PlotlyChart
      ariaLabel="Actual versus predicted values"
      data={[
        { type: "scatter", mode: "markers", x: data.actual, y: data.predicted, name: "Test rows", marker: { size: 6, color: "#3b66f6", opacity: 0.65 }, hovertemplate: "Actual %{x:.4g}<br>Predicted %{y:.4g}<extra></extra>" },
        { type: "scatter", mode: "lines", x: [lo, hi], y: [lo, hi], name: "Perfect prediction", line: { dash: "dash", color: "#94a3b8", width: 1 }, hoverinfo: "skip" },
      ]}
      layout={{ xaxis: { title: { text: "Actual" } }, yaxis: { title: { text: "Predicted" } }, showlegend: true }}
      table={{ columns: ["Actual", "Predicted"], rows: data.actual.slice(0, 60).map((a: number, i: number) => [fmtMetric(a, 4), fmtMetric(data.predicted[i], 4)]) }}
    />
  );
}

export function ResidualsChart({ residuals }: { residuals: any }) {
  if (!residuals || !Array.isArray(residuals.residual) || residuals.residual.length === 0) return <NoData text="Residuals are not available." />;
  return (
    <PlotlyChart
      ariaLabel="Residuals versus predicted values"
      data={[{
        type: "scatter",
        mode: "markers",
        x: residuals.predicted,
        y: residuals.residual,
        name: "Residual (actual − predicted)",
        marker: { size: 6, color: "#8b5cf6", opacity: 0.65 },
        hovertemplate: "Predicted %{x:.4g}<br>Residual %{y:.4g}<extra></extra>",
      }]}
      layout={{
        xaxis: { title: { text: "Predicted" } },
        yaxis: { title: { text: "Residual (actual − predicted)" } },
        shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 0, y1: 0, line: { color: "#94a3b8", dash: "dash", width: 1 } }],
        showlegend: false,
      }}
      table={{ columns: ["Predicted", "Residual"], rows: residuals.predicted.slice(0, 60).map((p: number, i: number) => [fmtMetric(p, 4), fmtMetric(residuals.residual[i], 4)]) }}
    />
  );
}

export function FeatureImportanceChart({ explanation }: { explanation: any }) {
  const features: any[] = (explanation?.features || []).slice(0, 15);
  if (features.length === 0) return <NoData text={explanation?.reason || "A global explanation is not available for this model."} />;
  return (
    <PlotlyChart
      ariaLabel="Global feature importance"
      height={Math.max(300, 70 + 32 * features.length)}
      data={[{
        type: "bar",
        orientation: "h",
        x: features.map((f) => f.importance),
        y: features.map((f) => f.display_name || f.feature),
        marker: { color: "#3b66f6" },
        text: features.map((f) => `${fmtMetric(f.share_pct, 1)}%`),
        textposition: "auto",
        hovertemplate: "%{y}: %{x:.4f} (%{text})<extra></extra>",
      }]}
      layout={{ margin: { l: 150, r: 30, t: 10, b: 40 }, yaxis: { autorange: "reversed", type: "category", automargin: true }, xaxis: { title: { text: explanation.method_label || "Mean absolute contribution" } } }}
      table={{ columns: ["Feature", "Importance", "Share"], rows: features.map((f) => [f.display_name || f.feature, fmtMetric(f.importance, 5), `${fmtMetric(f.share_pct, 2)}%`]) }}
    />
  );
}

export function LocalExplanationChart({ local }: { local: any }) {
  if (!local || local.method === "unavailable" || !Array.isArray(local.contributions) || local.contributions.length === 0) {
    return <NoData text={local?.reason || "A local explanation is not available for this model and input."} />;
  }
  const rows = local.contributions.slice(0, 15).map((c: any) => ({
    ...c,
    label: `${c.display_name || c.feature} = ${c.value === null || c.value === undefined ? "missing" : String(c.value).slice(0, 24)}`,
  }));
  return (
    <div>
      <PlotlyChart
        ariaLabel="Feature contributions for this prediction"
        height={Math.max(280, 70 + 34 * rows.length)}
        data={[{
          type: "bar",
          orientation: "h",
          x: rows.map((r: any) => r.contribution),
          y: rows.map((r: any) => r.label),
          marker: { color: rows.map((r: any) => (r.contribution >= 0 ? "#ef4444" : "#3b66f6")) },
          hovertemplate: "%{y}<br>Contribution %{x:.4f}<extra></extra>",
        }]}
        layout={{ margin: { l: 200, r: 30, t: 10, b: 44 }, yaxis: { autorange: "reversed", type: "category", automargin: true }, xaxis: { title: { text: "Contribution (pushes prediction up or down)" }, zeroline: true } }}
        table={{ columns: ["Feature", "Value", "Contribution", "Direction"], rows: rows.map((r: any) => [r.display_name || r.feature, r.value === null || r.value === undefined ? "—" : String(r.value), fmtMetric(r.contribution, 5), r.direction]) }}
      />
      <p className="mt-2 text-xs text-slate-500 dark:text-slate-400">
        {local.method_label ? `Method: ${local.method_label}. ` : ""}Red bars push the model output up, blue bars push it down.{" "}
        {local.base_value != null ? `Base value${local.space === "log_odds" ? " (log-odds)" : ""}: ${fmtMetric(local.base_value)}. ` : ""}
        {local.space === "log_odds" ? "Classification contributions are log-odds margins for the predicted class. " : ""}
        {local.caution || "Explanations describe the model, not real-world causes."}
      </p>
    </div>
  );
}

export function FairnessTable({ fairness }: { fairness: any }) {
  const columns: any[] = fairness?.columns || [];
  if (columns.length === 0) {
    return <NoData text="No fairness groups were configured for this model. Choose fairness columns in Training Setup to see per-group metrics." />;
  }
  return (
    <div className="space-y-4">
      <Alert tone="warning">{fairness.note || "Per-group metrics are descriptive only and need human review."}</Alert>
      {fairness.high_stakes_caution && <Alert tone="warning">The target or a group column looks high-stakes (e.g. hiring, credit, health, education). Use these numbers with qualified human review and applicable law.</Alert>}
      {columns.map((col: any) => {
        const groupKeys = new Set<string>();
        col.groups.forEach((g: any) => Object.keys(g).forEach((k) => { if (!["group", "count", "small_group"].includes(k)) groupKeys.add(k); }));
        const keys = Array.from(groupKeys);
        return (
          <Card key={col.column} title={`Group column: ${col.column}`} subtitle={col.small_groups?.length ? `Small groups (<10 rows): ${col.small_groups.join(", ")} — treat with caution.` : "Groups on the held-out test set"} bodyClassName="p-0">
            <DataTable
              dense
              columns={["Group", "Rows", ...keys.map((k) => k.replace(/_/g, " "))]}
              rows={col.groups.map((g: any) => [
                <span key="g">{g.group}{g.small_group ? <span className="ml-1 text-amber-600" title="Fewer than 10 rows">⚠</span> : null}</span>,
                g.count,
                ...keys.map((k) => (g[k] === null || g[k] === undefined ? "—" : typeof g[k] === "number" ? fmtMetric(g[k], 3) : String(g[k]))),
              ])}
            />
            {Object.keys(col.disparity || {}).length > 0 && (
              <div className="border-t border-slate-200 px-4 py-3 text-xs text-slate-600 dark:border-slate-800 dark:text-slate-300">
                Disparity: {Object.entries(col.disparity).map(([metric, d]: any) => `${metric}: min ${fmtMetric(d.min, 3)}, max ${fmtMetric(d.max, 3)}${d.ratio != null ? `, ratio ${fmtMetric(d.ratio, 3)}` : ""}${d.difference != null ? `, difference ${fmtMetric(d.difference, 3)}` : ""}`).join(" · ")}
              </div>
            )}
          </Card>
        );
      })}
    </div>
  );
}
