import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { Alert, Badge, Button, Card, LoadingBlock, PageHeader } from "../components/ui";
import { DataTable } from "../components/DataTable";
import { PlotlyChart } from "../components/PlotlyChart";
import { api, errorMessage } from "../services/api";
import { fmtMetric, fmtNum, statusTone, titleCase } from "../utils/format";

const ACTIVE = ["queued", "validating", "preprocessing", "training", "tuning", "evaluating", "finalizing"];

export default function ModelComparisonPage() {
  const { jobId } = useParams();
  const [job, setJob] = useState<any | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const res = await api<any>(`/training/jobs/${jobId}`);
        if (active) setJob(res.job);
      } catch (err) {
        if (active) setError(errorMessage(err));
      } finally {
        if (active) setLoading(false);
      }
    })();
    return () => {
      active = false;
    };
  }, [jobId]);

  if (loading) return <LoadingBlock label="Loading comparison…" />;
  if (error && !job) return <Alert tone="danger">{error}</Alert>;
  if (!job) return null;

  if (ACTIVE.includes(job.status)) {
    return (
      <div>
        <PageHeader title="Model comparison" description="The job is still running. The comparison appears when it finishes." />
        <Link to={`/training/${job.id}`} className="rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-white hover:bg-brand-700">Open progress page</Link>
      </div>
    );
  }

  const result = job.result || {};
  const candidates: any[] = job.candidates || [];
  const primary = job.primary_metric || result.primary_metric || "score";
  const comparison: any[] = result.comparison || [];
  const bc = result.baseline_comparison || result.reliability || null;
  const succeededReal = candidates.filter((c) => c.status === "succeeded" && c.validation_primary != null && !c.is_baseline);
  const succeededBaselines = candidates.filter((c) => c.status === "succeeded" && c.validation_primary != null && c.is_baseline);
  const chartRows = [...succeededReal, ...succeededBaselines].sort((a, b) => b.validation_primary - a.validation_primary);

  return (
    <div>
      <PageHeader
        title="Model comparison"
        description={`${job.dataset_name || "Dataset"} · ${titleCase(job.task_type)} · target ${job.target_column} · preset ${job.preset} · seed ${job.seed}`}
        actions={
          <>
            <Link to={`/training/${job.id}`} className="rounded-lg border border-slate-300 px-3 py-2 text-sm font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800">Job progress</Link>
            {job.model_id && <Link to={`/models/${job.model_id}`} className="rounded-lg bg-brand-600 px-3 py-2 text-sm font-medium text-white hover:bg-brand-700">Open model</Link>}
          </>
        }
      />

      <Alert tone="info" title={`Primary metric: ${primary}`}>
        {job.primary_reason || result.primary_reason || "This metric was chosen from the target and class balance."} Candidate selection uses validation data only; the test set is evaluated once after selection.
      </Alert>

      {job.outcome === "no_reliable_model" && (
        <Alert tone="warning" className="mt-4" title={result.reason_title || "No reliable improvement over the baseline"}>
          <ul className="list-disc space-y-1 pl-5 text-sm">{(result.reasons || []).map((r: string, i: number) => <li key={i}>{r}</li>)}</ul>
          <p className="mt-2 text-xs">No model was created for this job. You can review the comparison below and try a different target, more data or a different feature set.</p>
        </Alert>
      )}

      <div className="mt-5 grid gap-5 lg:grid-cols-2">
        <Card title="Baseline vs best candidate" subtitle="Reliability gate (validation + cross-validation)">
          {bc ? (
            <div className="space-y-3 text-sm">
              <div className="flex flex-wrap items-center gap-2">
                <Badge tone={bc.reliable ? "green" : "amber"}>{bc.reliable ? "Reliable improvement" : "Not a reliable improvement"}</Badge>
                <span className="text-xs text-slate-500 dark:text-slate-400">
                  {bc.model_display_name ? `${bc.model_display_name} vs ${bc.baseline_display_name}` : bc.baseline_display_name ? `Baseline: ${bc.baseline_display_name}` : ""}
                </span>
              </div>
              <div className="overflow-hidden rounded-lg border border-slate-200 dark:border-slate-800">
                <table className="table-base">
                  <tbody>
                    <tr><td>Baseline: {bc.baseline_display_name}</td><td className="text-right font-mono">{fmtMetric(bc.baseline_validation)}</td></tr>
                    <tr><td>Best candidate: {bc.model_display_name}</td><td className="text-right font-mono">{fmtMetric(bc.model_validation)}</td></tr>
                    <tr><td>Improvement (delta)</td><td className="text-right font-mono">{fmtMetric(bc.delta)}{bc.delta != null && bc.margin != null && bc.delta > bc.margin ? " ✓" : ""}</td></tr>
                    <tr><td>Required margin</td><td className="text-right font-mono">{bc.margin}</td></tr>
                    <tr><td>95% paired bootstrap CI of improvement</td><td className="text-right font-mono">[{bc.ci_low == null ? "—" : fmtMetric(bc.ci_low)}, {bc.ci_high == null ? "—" : fmtMetric(bc.ci_high)}]</td></tr>
                    <tr><td>Cross-validation mean (best candidate)</td><td className="text-right font-mono">{fmtMetric(bc.cv_mean)}</td></tr>
                    <tr><td>Cross-validation mean (baseline)</td><td className="text-right font-mono">{fmtMetric(bc.baseline_cv_mean)}</td></tr>
                    <tr><td>CV confirms improvement</td><td className="text-right">{bc.cv_confirms ? "Yes" : "No"}</td></tr>
                    {bc.bootstrap_rows != null && <tr><td>Bootstrap resamples</td><td className="text-right font-mono">{bc.bootstrap_rows}</td></tr>}
                  </tbody>
                </table>
              </div>
              {bc.rule && <p className="text-xs text-slate-500 dark:text-slate-400">{bc.rule}</p>}
              {Array.isArray(bc.reasons) && bc.reasons.length > 0 && (
                <ul className="list-disc space-y-1 pl-5 text-xs text-amber-700 dark:text-amber-300">{bc.reasons.map((r: string, i: number) => <li key={i}>{r}</li>)}</ul>
              )}
            </div>
          ) : (
            <p className="text-sm text-slate-500 dark:text-slate-400">{result.reason_title || "No baseline comparison is available for this job."}</p>
          )}
        </Card>

        <Card title="Validation score by candidate" subtitle={`${primary} on the validation split (baselines in amber)`}>
          {chartRows.length === 0 ? (
            <p className="text-sm text-slate-500 dark:text-slate-400">No candidate finished successfully.</p>
          ) : (
            <PlotlyChart
              ariaLabel="Validation score by candidate model"
              height={Math.max(260, 60 + 38 * chartRows.length)}
              data={[{
                type: "bar",
                orientation: "h",
                x: chartRows.map((c) => c.validation_primary),
                y: chartRows.map((c) => c.display_name),
                marker: { color: chartRows.map((c) => (c.is_baseline ? "#f59e0b" : c.is_selected ? "#10b981" : "#3b66f6")) },
                text: chartRows.map((c) => fmtMetric(c.validation_primary)),
                textposition: "auto",
                hovertemplate: "%{y}: %{x:.4f}<extra></extra>",
              }]}
              layout={{ margin: { l: 150, r: 20, t: 10, b: 40 }, yaxis: { autorange: "reversed" }, xaxis: { title: { text: primary } } }}
              table={{ columns: ["Model", "Role", "CV mean", "Validation", "Delta vs baseline"], rows: chartRows.map((c) => [c.display_name, c.is_baseline ? "Baseline" : c.is_selected ? "Selected" : "Candidate", fmtMetric(c.cv_primary_mean), fmtMetric(c.validation_primary), fmtMetric(c.delta_vs_baseline)]) }}
            />
          )}
        </Card>
      </div>

      {job.outcome === "model_created" && result.test && (
        <Card className="mt-5" title="Held-out test metrics (selected model)" subtitle={`${result.test.rows} rows · ${result.test.split} — not used for selection or tuning`}>
          <div className="flex flex-wrap items-end gap-4">
            <div>
              <div className="text-xs font-medium uppercase tracking-wide text-slate-500 dark:text-slate-400">Test {result.test.primary}</div>
              <div className="mt-1 text-3xl font-semibold text-slate-900 dark:text-slate-100">{fmtMetric(result.test.primary_value)}</div>
              {result.test.primary_ci && (
                <div className="mt-1 text-xs text-slate-500 dark:text-slate-400">95% CI {fmtMetric(result.test.primary_ci[0])} to {fmtMetric(result.test.primary_ci[1])}</div>
              )}
            </div>
            {(result.validation?.metrics || null) && (
              <div>
                <div className="text-xs font-medium uppercase tracking-wide text-slate-500 dark:text-slate-400">Validation {result.test.primary}</div>
                <div className="mt-1 text-xl font-semibold text-slate-600 dark:text-slate-300">{fmtMetric(result.validation.metrics[result.test.primary])}</div>
                <div className="mt-1 text-xs text-slate-500 dark:text-slate-400">used for selection</div>
              </div>
            )}
          </div>
          <div className="mt-4">
            <DataTable
              dense
              columns={["Test metric", "Value"]}
              rows={Object.entries(result.test.metrics || {}).map(([k, v]) => [k, <span key="v" className="font-mono">{fmtMetric(v)}</span>])}
            />
          </div>
          {result.calibration?.status === "calibrated" && <p className="mt-3 text-xs text-slate-500 dark:text-slate-400">Calibration: {result.calibration.method} fitted on validation data (before: {result.calibration.before?.brier ?? "—"}, after: {result.calibration.after?.brier ?? "—"}).</p>}
          {result.interval_method?.method && <p className="mt-3 text-xs text-slate-500 dark:text-slate-400">Prediction interval: split conformal, nominal coverage {fmtMetric(result.interval_method.nominal_coverage, 2)}, measured test coverage {fmtMetric(result.interval_method.test_empirical_coverage, 3)}, half-width q = {fmtMetric(result.interval_method.q)}.</p>}
        </Card>
      )}

      <Card className="mt-5" title="All candidates" subtitle="CV and validation metrics come from the training and validation splits. Test metrics are shown only for the selected model." bodyClassName="p-0">
        <DataTable
          columns={["Model", "Role", "Status", "CV mean ± std", "Validation", "Δ vs baseline", "Validation metrics", "Trials", "Train seconds", "Notes"]}
          rows={candidates.map((c) => {
            const row = comparison.find((x: any) => x.candidate_id === c.id) || c;
            const valMetrics = row.validation_metrics || c.validation_metrics || {};
            return [
              <div key="n"><div className="font-medium">{row.display_name || c.display_name}</div><div className="font-mono text-xs text-slate-500">{row.algorithm || c.algorithm}</div></div>,
              row.is_selected ? <Badge key="r" tone="green">Selected</Badge> : row.is_baseline ? <Badge key="r" tone="slate">Baseline{row.is_best_baseline ? " (best)" : ""}</Badge> : <Badge key="r" tone="blue">Candidate</Badge>,
              <Badge key="s" tone={statusTone(row.status)}>{row.status}</Badge>,
              row.cv_primary_mean != null ? `${fmtMetric(row.cv_primary_mean)}${row.cv_primary_std != null ? ` ± ${fmtMetric(row.cv_primary_std)}` : ""}` : "—",
              row.validation_primary != null ? fmtMetric(row.validation_primary) : "—",
              row.delta_vs_baseline != null ? fmtMetric(row.delta_vs_baseline) : "—",
              <span key="m" className="font-mono text-xs">{Object.entries(valMetrics).filter(([k]) => ["accuracy", "f1_macro", "f1_weighted", "roc_auc", "log_loss", "r2", "mae", "rmse"].includes(k)).map(([k, v]) => `${k} ${fmtMetric(v, 3)}`).join(" · ") || "—"}</span>,
              row.tuning_trials ?? "—",
              row.train_seconds != null ? fmtNum(row.train_seconds, 2) : "—",
              row.failure_reason ? <span key="f" className="text-xs text-rose-600 dark:text-rose-300">{row.failure_reason}</span> : row.is_selected ? <span key="f" className="text-xs text-emerald-700 dark:text-emerald-300">Chosen for final evaluation</span> : "",
            ];
          })}
        />
      </Card>

      {result.split && (
        <Card className="mt-5" title="Split and reproducibility">
          <div className="grid gap-2 text-sm sm:grid-cols-2 lg:grid-cols-4">
            <div><span className="text-xs uppercase text-slate-500">Train rows</span><div className="font-medium">{result.split.train_rows}</div></div>
            <div><span className="text-xs uppercase text-slate-500">Validation rows</span><div className="font-medium">{result.split.validation_rows}</div></div>
            <div><span className="text-xs uppercase text-slate-500">Test rows</span><div className="font-medium">{result.split.test_rows}</div></div>
            <div><span className="text-xs uppercase text-slate-500">Split method</span><div className="font-medium">{titleCase(result.split.method)}</div></div>
          </div>
          {result.reproducibility && (
            <details className="mt-4 text-xs">
              <summary className="cursor-pointer font-medium text-brand-600 dark:text-brand-400">Show reproducibility record</summary>
              <pre className="mt-2 overflow-auto rounded-lg bg-slate-50 p-3 font-mono text-xs dark:bg-slate-950">{JSON.stringify(result.reproducibility, null, 2)}</pre>
            </details>
          )}
          <div className="mt-3 flex flex-wrap gap-2">
            <Link to={`/training/${job.id}`} className="rounded-lg border border-slate-300 px-3 py-1.5 text-sm font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800">Back to job</Link>
            {job.model_id && <Link to={`/models/${job.model_id}/analytics`} className="rounded-lg border border-slate-300 px-3 py-1.5 text-sm font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800">Open analytics charts</Link>}
          </div>
        </Card>
      )}
    </div>
  );
}
