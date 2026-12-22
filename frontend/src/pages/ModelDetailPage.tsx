import { useCallback, useEffect, useMemo, useState, type FormEvent } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import {
  ActualVsPredictedChart,
  CalibrationChart,
  ConfusionMatrixChart,
  FairnessTable,
  FeatureImportanceChart,
  LocalExplanationChart,
  PrChart,
  ResidualsChart,
  RocChart,
} from "../components/EvaluationCharts";
import { DataTable } from "../components/DataTable";
import { Alert, Badge, Button, Card, KeyValue, LoadingBlock, Modal, PageHeader, Tabs } from "../components/ui";
import { api, errorMessage } from "../services/api";
import { fmtDate, fmtMetric, fmtNum, titleCase } from "../utils/format";

function MetricTable({ metrics }: { metrics: Record<string, any> }) {
  const entries = Object.entries(metrics || {});
  if (entries.length === 0) return <p className="text-sm text-slate-500 dark:text-slate-400">No metrics stored.</p>;
  return (
    <DataTable dense columns={["Metric", "Value"]} rows={entries.map(([k, v]) => [k, <span key="v" className="font-mono">{fmtMetric(v)}</span>])} />
  );
}

function LocalExplainCard({ model }: { model: any }) {
  const schema = model.input_schema || {};
  const features: any[] = schema.features || [];
  const [inputs, setInputs] = useState<Record<string, string>>({});
  const [result, setResult] = useState<any | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const initial: Record<string, string> = {};
    for (const f of features) {
      if (f.input_type === "number" || f.input_type === "integer") {
        const v = f.mean ?? (f.min != null && f.max != null ? (f.min + f.max) / 2 : 0);
        initial[f.name] = String(f.input_type === "integer" ? Math.round(Number(v)) : Number(Number(v).toFixed(4)));
      } else if (f.input_type === "boolean") {
        initial[f.name] = "true";
      } else if (f.input_type === "category") {
        initial[f.name] = (f.categories || [""])[0] || "";
      } else if (f.input_type === "datetime") {
        initial[f.name] = f.min || "";
      } else {
        initial[f.name] = "";
      }
    }
    setInputs(initial);
    setResult(null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [model.id]);

  const isOod = (f: any, raw: string) => {
    if (f.input_type !== "number" && f.input_type !== "integer") return false;
    const n = Number(raw);
    if (!Number.isFinite(n)) return false;
    return (f.min != null && n < f.min) || (f.max != null && n > f.max);
  };

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setResult(null);
    setBusy(true);
    try {
      const payload: Record<string, any> = {};
      for (const f of features) {
        const raw = inputs[f.name];
        if (raw === undefined || raw === "") continue;
        if (f.input_type === "number" || f.input_type === "integer") payload[f.name] = Number(raw);
        else if (f.input_type === "boolean") payload[f.name] = raw === "true";
        else payload[f.name] = raw;
      }
      const res = await api<any>(`/models/${model.id}/explain/local`, { method: "POST", body: { input: payload } });
      setResult(res);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Card title="Local explanation (one prediction)" subtitle="Enter feature values to see which features push this prediction up or down.">
      <form onSubmit={submit} className="grid gap-4 lg:grid-cols-5">
        <div className="grid gap-3 sm:grid-cols-2 lg:col-span-2">
          {features.map((f) => {
            const ood = isOod(f, inputs[f.name] || "");
            return (
              <div key={f.name}>
                <label htmlFor={`le-${f.name}`} className="label">
                  {f.display_name}{f.required ? <span className="text-rose-500"> *</span> : <span className="text-xs font-normal text-slate-400"> (optional)</span>}
                </label>
                {f.input_type === "category" && (
                  <select id={`le-${f.name}`} className="input" value={inputs[f.name] ?? ""} onChange={(e) => setInputs((p) => ({ ...p, [f.name]: e.target.value }))}>
                    {(f.categories || []).map((c: string) => <option key={c} value={c}>{c}</option>)}
                  </select>
                )}
                {f.input_type === "boolean" && (
                  <select id={`le-${f.name}`} className="input" value={inputs[f.name] ?? "true"} onChange={(e) => setInputs((p) => ({ ...p, [f.name]: e.target.value }))}>
                    <option value="true">true</option>
                    <option value="false">false</option>
                  </select>
                )}
                {f.input_type !== "category" && f.input_type !== "boolean" && (
                  <input
                    id={`le-${f.name}`}
                    className="input"
                    type={f.input_type === "number" || f.input_type === "integer" ? "number" : "text"}
                    step={f.input_type === "number" || f.input_type === "integer" ? "any" : undefined}
                    value={inputs[f.name] ?? ""}
                    onChange={(e) => setInputs((p) => ({ ...p, [f.name]: e.target.value }))}
                  />
                )}
                {ood && <p className="mt-1 text-xs text-amber-600 dark:text-amber-400">Outside training range [{fmtNum(f.min)}, {fmtNum(f.max)}]</p>}
                {!ood && (f.input_type === "number" || f.input_type === "integer") && f.min != null && (
                  <p className="mt-1 text-[11px] text-slate-400">Training range {fmtNum(f.min)} to {fmtNum(f.max)}</p>
                )}
              </div>
            );
          })}
          {features.length === 0 && <p className="text-sm text-slate-500">No input schema is stored for this model.</p>}
          {error && <Alert tone="danger" className="sm:col-span-2">{error}</Alert>}
          <div className="sm:col-span-2">
            <Button type="submit" loading={busy}>Explain this input</Button>
          </div>
        </div>

        <div className="lg:col-span-3">
          {!result && <p className="text-sm text-slate-500 dark:text-slate-400">The prediction and its feature contributions appear here. Nothing is saved to your prediction history from this form; use the Prediction Center for saved predictions.</p>}
          {result && (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center gap-3 rounded-lg border border-slate-200 p-3 dark:border-slate-800">
                <div>
                  <div className="text-xs uppercase text-slate-500">Prediction</div>
                  <div className="text-lg font-semibold">{String(result.prediction)}</div>
                </div>
                {result.model_estimated_probability != null && (
                  <div>
                    <div className="text-xs uppercase text-slate-500">Model-estimated probability</div>
                    <div className="text-lg font-semibold">{fmtMetric(result.model_estimated_probability, 3)}</div>
                  </div>
                )}
                {result.probabilities && (
                  <div className="flex flex-wrap gap-1.5 text-xs">
                    {Object.entries(result.probabilities).map(([k, v]) => <Badge key={k} tone="slate">{k}: {fmtMetric(v, 3)}</Badge>)}
                  </div>
                )}
              </div>
              <LocalExplanationChart local={result.local_explanation} />
            </div>
          )}
        </div>
      </form>
    </Card>
  );
}

export default function ModelDetailPage() {
  const { modelId } = useParams();
  const navigate = useNavigate();
  const [model, setModel] = useState<any | null>(null);
  const [evaluation, setEvaluation] = useState<any | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState("performance");

  const [editOpen, setEditOpen] = useState(false);
  const [editName, setEditName] = useState("");
  const [editNotes, setEditNotes] = useState("");
  const [editBusy, setEditBusy] = useState(false);
  const [editError, setEditError] = useState<string | null>(null);

  const [deleteOpen, setDeleteOpen] = useState(false);
  const [deleteBusy, setDeleteBusy] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const [reportBusy, setReportBusy] = useState(false);
  const [reportError, setReportError] = useState<string | null>(null);

  const load = useCallback(async () => {
    if (!modelId) return;
    setError(null);
    try {
      const [m, ev] = await Promise.all([api<any>(`/models/${modelId}`), api<any>(`/models/${modelId}/evaluation`)]);
      setModel(m.model);
      setEvaluation(ev);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoading(false);
    }
  }, [modelId]);

  useEffect(() => {
    load();
  }, [load]);

  const openEdit = () => {
    setEditName(model?.name || "");
    setEditNotes(model?.notes || "");
    setEditError(null);
    setEditOpen(true);
  };

  const saveEdit = async (e: FormEvent) => {
    e.preventDefault();
    setEditBusy(true);
    setEditError(null);
    try {
      await api(`/models/${modelId}`, { method: "PATCH", body: { name: editName.trim(), notes: editNotes } });
      setEditOpen(false);
      await load();
    } catch (err) {
      setEditError(errorMessage(err));
    } finally {
      setEditBusy(false);
    }
  };

  const doDelete = async () => {
    setDeleteBusy(true);
    setDeleteError(null);
    try {
      await api(`/models/${modelId}`, { method: "DELETE" });
      navigate("/models");
    } catch (err) {
      setDeleteError(errorMessage(err));
    } finally {
      setDeleteBusy(false);
    }
  };

  const createReport = async (format: "pdf" | "xlsx" | "csv") => {
    setReportBusy(true);
    setReportError(null);
    try {
      await api("/reports", { method: "POST", body: { model_id: modelId, format, include_predictions: true } });
      navigate("/reports");
    } catch (err) {
      setReportError(errorMessage(err));
    } finally {
      setReportBusy(false);
    }
  };

  const schemaFeatures: any[] = useMemo(() => model?.input_schema?.features || [], [model]);

  if (loading) return <LoadingBlock label="Loading model…" />;
  if (error && !model) return <Alert tone="danger">{error}</Alert>;
  if (!model || !evaluation) return null;

  const bc = evaluation.baseline_comparison || model.baseline_comparison || {};
  const test = evaluation.test_details || {};
  const isClassification = model.task_type === "classification";
  const cal = evaluation.calibration || model.calibration || {};
  const interval = evaluation.interval_method || model.interval_method || {};
  const reproducibility = evaluation.reproducibility || {};
  const testMetrics: Record<string, any> = evaluation.metrics?.test ? Object.fromEntries(evaluation.metrics.test.map((m: any) => [m.metric, m.value])) : model.test_metrics || {};
  const testPrimary = testMetrics[evaluation.primary_metric];
  const primaryRow = (evaluation.metrics?.test || []).find((m: any) => m.metric === evaluation.primary_metric);
  const validationMetrics: Record<string, any> = evaluation.metrics?.validation ? Object.fromEntries(evaluation.metrics.validation.map((m: any) => [m.metric, m.value])) : model.validation_metrics || {};
  const warnings: any[] = evaluation.warnings || [];
  const globalExplanation = model.explanation_global;

  return (
    <div>
      <PageHeader
        title={model.name}
        description={
          <span className="flex flex-wrap items-center gap-1.5">
            <Badge tone="violet">{titleCase(model.task_type)}</Badge>
            <Badge tone="blue">{model.display_algorithm || model.algorithm}</Badge>
            <span>target: {model.target_column}</span>
            <span>· {model.dataset_name || "dataset"}</span>
            <span>· v{model.version_no} · created {fmtDate(model.created_at, false)}</span>
          </span>
        }
        actions={
          <>
            <Button variant="secondary" onClick={openEdit}>Rename / notes</Button>
            <Link to={`/models/${model.id}/predict`} className="rounded-lg bg-brand-600 px-3 py-2 text-sm font-medium text-white hover:bg-brand-700">Prediction Center</Link>
            <Link to={`/models/${model.id}/analytics`} className="rounded-lg border border-slate-300 px-3 py-2 text-sm font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800">Analytics</Link>
            <Button variant="danger" onClick={() => { setDeleteError(null); setDeleteOpen(true); }}>Delete</Button>
          </>
        }
      />

      {error && <Alert tone="danger" className="mb-4">{error}</Alert>}
      {reportError && <Alert tone="danger" className="mb-4">{reportError}</Alert>}

      <div className="mb-5 grid gap-4 lg:grid-cols-4">
        <div className="card p-4 lg:col-span-2">
          <div className="text-xs font-medium uppercase tracking-wide text-slate-500 dark:text-slate-400">Held-out test {evaluation.primary_metric}</div>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="text-3xl font-semibold">{fmtMetric(testPrimary ?? model.test_primary_value)}</span>
            {primaryRow && primaryRow.ci_low != null && <span className="text-xs text-slate-500">95% CI [{fmtMetric(primaryRow.ci_low, 3)}, {fmtMetric(primaryRow.ci_high, 3)}]</span>}
          </div>
          <div className="mt-1 text-xs text-slate-500 dark:text-slate-400">Evaluated once on {evaluation.test_rows} held-out rows after selection.</div>
          {/* Test labels are fixed strings from the backend */}
          {primaryRow && primaryRow.extra?.test !== false && null}
        </div>
        <div className="card p-4">
          <div className="text-xs font-medium uppercase tracking-wide text-slate-500 dark:text-slate-400">Reliable improvement</div>
          <div className="mt-1"><Badge tone={bc.reliable ? "green" : "amber"}>{bc.reliable ? "Yes — beat baseline" : "Not confirmed"}</Badge></div>
          <div className="mt-1 text-xs text-slate-500 dark:text-slate-400">Δ validation {fmtMetric(bc.delta, 4)} (margin {bc.margin}) · CI [{bc.ci_low == null ? "—" : fmtMetric(bc.ci_low, 3)}, {bc.ci_high == null ? "—" : fmtMetric(bc.ci_high, 3)}]</div>
        </div>
        <div className="card p-4">
          <div className="text-xs font-medium uppercase tracking-wide text-slate-500 dark:text-slate-400">{isClassification ? "Calibration" : "Prediction interval"}</div>
          {isClassification ? (
            <>
              <div className="mt-1 text-sm font-semibold">{cal.status === "calibrated" ? `Calibrated (${cal.method || "sigmoid"})` : "Not calibrated"}</div>
              <div className="mt-1 text-xs text-slate-500 dark:text-slate-400">{cal.note || cal.reason || "Probabilities are model estimates."}</div>
            </>
          ) : (
            <>
              <div className="mt-1 text-sm font-semibold">Split conformal · {interval.nominal_coverage != null ? `${Math.round(interval.nominal_coverage * 100)}% nominal` : "not available"}</div>
              <div className="mt-1 text-xs text-slate-500 dark:text-slate-400">{interval.method ? `q = ${fmtMetric(interval.q)} · measured test coverage ${fmtMetric(interval.test_empirical_coverage, 3)}` : "No interval stored."}</div>
            </>
          )}
        </div>
      </div>

      {warnings.length > 0 && (
        <Alert tone="warning" className="mb-5" title="Warnings attached to this model">
          <ul className="list-disc space-y-1 pl-5 text-xs">
            {warnings.map((w: any, i: number) => <li key={i}>{typeof w === "string" ? w : w.message || JSON.stringify(w)}</li>)}
          </ul>
        </Alert>
      )}
      {model.notes && (
        <Alert tone="info" className="mb-5" title="Notes">
          <span className="whitespace-pre-wrap">{model.notes}</span>
        </Alert>
      )}

      <Tabs
        tabs={[
          { id: "performance", label: "Performance & charts" },
          { id: "explanation", label: "Explanations" },
          { id: "local", label: "Local explanation" },
          { id: "fairness", label: "Fairness" },
          { id: "details", label: "Comparison, split & reproducibility" },
        ]}
        active={tab}
        onChange={setTab}
      />

      <div className="mt-5 space-y-5">
        {tab === "performance" && (
          <>
            <div className="grid gap-5 lg:grid-cols-3">
              <Card title="Test metrics (held out)" subtitle={`${evaluation.test_rows} rows · evaluated once`}>
                <MetricTable metrics={testMetrics} />
              </Card>
              <Card title="Validation metrics" subtitle="Used for selection and tuning">
                <MetricTable metrics={validationMetrics} />
              </Card>
              <div className="space-y-5">
                <Card title="Baseline comparison">
                  <dl className="space-y-2 text-sm">
                    <div className="flex justify-between gap-3"><dt className="text-slate-500 dark:text-slate-400">Baseline</dt><dd className="font-medium">{bc.baseline_display_name || "—"}</dd></div>
                    <div className="flex justify-between gap-3"><dt className="text-slate-500 dark:text-slate-400">Baseline validation</dt><dd className="font-mono">{fmtMetric(bc.baseline_validation)}</dd></div>
                    <div className="flex justify-between gap-3"><dt className="text-slate-500 dark:text-slate-400">Model validation</dt><dd className="font-mono">{fmtMetric(bc.model_validation)}</dd></div>
                    <div className="flex justify-between gap-3"><dt className="text-slate-500 dark:text-slate-400">Improvement (Δ)</dt><dd className="font-mono">{fmtMetric(bc.delta)}</dd></div>
                    <div className="flex justify-between gap-3"><dt className="text-slate-500 dark:text-slate-400">Required margin</dt><dd className="font-mono">{bc.margin ?? "—"}</dd></div>
                    <div className="flex justify-between gap-3"><dt className="text-slate-500 dark:text-slate-400">95% CI of Δ</dt><dd className="font-mono">[{bc.ci_low == null ? "—" : fmtMetric(bc.ci_low)}, {bc.ci_high == null ? "—" : fmtMetric(bc.ci_high)}]</dd></div>
                    <div className="flex justify-between gap-3"><dt className="text-slate-500 dark:text-slate-400">CV mean (model)</dt><dd className="font-mono">{fmtMetric(bc.cv_mean)}</dd></div>
                    <div className="flex justify-between gap-3"><dt className="text-slate-500 dark:text-slate-400">CV mean (baseline)</dt><dd className="font-mono">{fmtMetric(bc.baseline_cv_mean)}</dd></div>
                    <div className="flex justify-between gap-3"><dt className="text-slate-500 dark:text-slate-400">CV confirms</dt><dd>{bc.cv_confirms ? "Yes" : "No"}</dd></div>
                  </dl>
                  {bc.rule && <p className="mt-3 text-xs text-slate-500 dark:text-slate-400">{bc.rule}</p>}
                </Card>
                <Card title="Reports">
                  <div className="flex flex-wrap gap-2">
                    <Button size="sm" loading={reportBusy} onClick={() => createReport("pdf")}>PDF report</Button>
                    <Button size="sm" variant="secondary" loading={reportBusy} onClick={() => createReport("xlsx")}>Excel report</Button>
                    <Button size="sm" variant="secondary" loading={reportBusy} onClick={() => createReport("csv")}>CSV export</Button>
                  </div>
                  <p className="mt-2 text-xs text-slate-500 dark:text-slate-400">Reports use deterministic summaries by default and stored numbers only. You can choose AI-assisted text in Report Center.</p>
                </Card>
              </div>
            </div>

            {isClassification ? (
              <>
                <div className="grid gap-5 lg:grid-cols-2">
                  <Card title="Confusion matrix (test set)" subtitle="Rows are actual classes, columns are predicted classes.">
                    <ConfusionMatrixChart confusion={test.confusion_matrix} />
                  </Card>
                  <Card title="Calibration curve (test set)" subtitle="If the curve is far from the diagonal, probabilities are over- or under-confident.">
                    <CalibrationChart calibration={test.calibration} />
                  </Card>
                  <Card title="ROC curves (test set)">
                    <RocChart roc={test.roc} />
                  </Card>
                  <Card title="Precision-recall curves (test set)">
                    <PrChart pr={test.pr} />
                  </Card>
                </div>
                {Array.isArray(test.per_class) && test.per_class.length > 0 && (
                  <Card title="Per-class test metrics" bodyClassName="p-0">
                    <DataTable
                      columns={["Class", "Precision", "Recall", "F1", "Support"]}
                      rows={test.per_class.map((r: any) => [r.class ?? r.label ?? r.name, fmtMetric(r.precision, 3), fmtMetric(r.recall, 3), fmtMetric(r["f1-score"] ?? r.f1, 3), r.support ?? "—"])}
                    />
                  </Card>
                )}
              </>
            ) : (
              <>
                <div className="grid gap-5 lg:grid-cols-2">
                  <Card title="Actual vs predicted (test set)" subtitle={`Scatter of ${test.actual_vs_predicted?.sampled ?? 0} of ${test.actual_vs_predicted?.total ?? 0} test rows`}>
                    <ActualVsPredictedChart data={test.actual_vs_predicted} />
                  </Card>
                  <Card title="Residuals (actual − predicted)" subtitle={test.residuals ? `Mean residual ${fmtMetric(test.residuals.mean, 4)}, std ${fmtMetric(test.residuals.std, 4)}` : undefined}>
                    <ResidualsChart residuals={test.residuals} />
                  </Card>
                </div>
                {Array.isArray(test.error_by_range) && test.error_by_range.length > 0 && (
                  <Card title="Error by target range" bodyClassName="p-0">
                    <DataTable columns={["Target range", "Rows", "MAE", "RMSE"]} rows={test.error_by_range.map((r: any) => [r.range, r.count, fmtMetric(r.mae, 3), fmtMetric(r.rmse, 3)])} />
                  </Card>
                )}
                <Alert tone="info">
                  Prediction intervals come from split conformal residuals calibrated on validation data. Nominal coverage {fmtMetric(interval.nominal_coverage, 2)} · half-width q = {fmtMetric(interval.q)} · measured test coverage {fmtMetric(interval.test_empirical_coverage, 3)}. Intervals apply to individual predictions, not to averages.
                </Alert>
              </>
            )}

            {Array.isArray(schemaFeatures) && schemaFeatures.length > 0 && (
              <Card title="Model inputs" subtitle="Inputs expected by the Prediction Center. Ranges are taken from the training data." bodyClassName="p-0">
                <DataTable
                  dense
                  columns={["Feature", "Input type", "Required", "Training range / categories"]}
                  rows={schemaFeatures.map((f) => [
                    <div key="n"><div className="font-medium">{f.display_name}</div><div className="font-mono text-xs text-slate-500">{f.name}</div></div>,
                    f.input_type,
                    f.required ? "Yes" : "Optional",
                    f.categories ? (f.categories.slice(0, 8).join(", ") + (f.categories.length > 8 ? ` … (${f.categories.length} total)` : "")) : f.min != null ? `${fmtNum(f.min)} to ${fmtNum(f.max)}` : "Free text",
                  ])}
                />
              </Card>
            )}
          </>
        )}

        {tab === "explanation" && (
          <Card
            title="Global feature importance"
            subtitle={globalExplanation ? `${globalExplanation.method_label || globalExplanation.method} · sample size ${globalExplanation.sample_size ?? "—"} · computed on training background data` : "Not available"}
          >
            <FeatureImportanceChart explanation={globalExplanation} />
            {globalExplanation?.caution && <p className="mt-3 text-xs text-slate-500 dark:text-slate-400">{globalExplanation.caution}</p>}
          </Card>
        )}

        {tab === "local" && <LocalExplainCard model={model} />}

        {tab === "fairness" && <FairnessTable fairness={evaluation.fairness} />}

        {tab === "details" && (
          <>
            <Card title="Candidate comparison recorded with this model" bodyClassName="p-0">
              <DataTable
                columns={["Model", "Role", "CV mean", "Validation", "Δ vs baseline", "Status", "Trials"]}
                rows={(evaluation.comparison || []).map((c: any) => [
                  c.display_name || c.algorithm,
                  c.is_selected ? <Badge key="r" tone="green">Selected</Badge> : c.is_baseline ? <Badge key="r" tone="slate">Baseline</Badge> : <Badge key="r" tone="blue">Candidate</Badge>,
                  fmtMetric(c.cv_primary_mean),
                  fmtMetric(c.validation_primary),
                  fmtMetric(c.delta_vs_baseline),
                  c.status,
                  c.tuning_trials ?? "—",
                ])}
              />
            </Card>
            <div className="grid gap-5 lg:grid-cols-2">
              <Card title="Data split">
                <KeyValue
                  items={[
                    ["Split method", titleCase(evaluation.split?.method || "—")],
                    ["Train rows", evaluation.split?.train_rows ?? "—"],
                    ["Validation rows", evaluation.split?.validation_rows ?? "—"],
                    ["Test rows", evaluation.split?.test_rows ?? "—"],
                    ["Group column", evaluation.split?.group_column || "None (random split)"],
                    ["Seed", reproducibility.seed ?? "—"],
                    ["Preset", reproducibility.preset ?? "—"],
                    ["Dataset version", reproducibility.dataset_version_id ?? "—"],
                  ]}
                />
              </Card>
              <Card title="Artifact and reproducibility">
                <KeyValue
                  items={[
                    ["Algorithm", model.algorithm],
                    ["Artifact SHA-256", <span key="sha" className="break-all font-mono text-xs">{model.artifact_sha256}</span>],
                    ["Python", model.python_version || "—"],
                    ["Libraries", <span key="libs" className="font-mono text-xs">{Object.entries(model.library_versions || {}).map(([k, v]) => `${k} ${v}`).join(" · ")}</span>],
                    ["App version", reproducibility.app_version || "—"],
                    ["Dataset SHA-256", <span key="dsha" className="break-all font-mono text-xs">{reproducibility.dataset_sha256 || "—"}</span>],
                    ["Transform steps", (reproducibility.transform_log || []).length],
                    ["Primary metric", `${evaluation.primary_metric} — ${evaluation.primary_reason || ""}`],
                  ]}
                />
                <details className="mt-4 text-xs">
                  <summary className="cursor-pointer font-medium text-brand-600 dark:text-brand-400">Show stored configuration</summary>
                  <pre className="mt-2 max-h-72 overflow-auto rounded-lg bg-slate-50 p-3 font-mono text-xs dark:bg-slate-950">{JSON.stringify(reproducibility.config || {}, null, 2)}</pre>
                </details>
              </Card>
            </div>
          </>
        )}
      </div>

      <Modal
        open={editOpen}
        title="Rename model and edit notes"
        onClose={() => setEditOpen(false)}
        footer={
          <>
            <Button variant="secondary" onClick={() => setEditOpen(false)}>Cancel</Button>
            <Button loading={editBusy} onClick={(e) => saveEdit(e as any)}>Save</Button>
          </>
        }
      >
        <form onSubmit={saveEdit} className="space-y-4">
          {editError && <Alert tone="danger">{editError}</Alert>}
          <div>
            <label htmlFor="md-name" className="label">Model name</label>
            <input id="md-name" className="input" required maxLength={200} value={editName} onChange={(e) => setEditName(e.target.value)} />
          </div>
          <div>
            <label htmlFor="md-notes" className="label">Notes (for you and your team)</label>
            <textarea id="md-notes" className="input min-h-[100px]" maxLength={4000} value={editNotes} onChange={(e) => setEditNotes(e.target.value)} placeholder="e.g. Trained for Q4 churn review. Approved by analytics lead." />
          </div>
        </form>
      </Modal>

      <Modal
        open={deleteOpen}
        title={`Delete model “${model.name}”?`}
        onClose={() => { if (!deleteBusy) setDeleteOpen(false); }}
        footer={
          <>
            <Button variant="secondary" disabled={deleteBusy} onClick={() => setDeleteOpen(false)}>Cancel</Button>
            <Button variant="danger" loading={deleteBusy} onClick={doDelete}>Delete model</Button>
          </>
        }
      >
        {deleteError && <Alert tone="danger" className="mb-3">{deleteError}</Alert>}
        <p className="text-sm text-slate-600 dark:text-slate-300">This deletes the model artifact, its predictions, explanations and reports. The training job record and dataset stay. This cannot be undone.</p>
      </Modal>
    </div>
  );
}
