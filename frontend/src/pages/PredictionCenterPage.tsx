import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { Link, useParams } from "react-router-dom";
import { PlotlyChart } from "../components/PlotlyChart";
import { LocalExplanationChart } from "../components/EvaluationCharts";
import { DataTable } from "../components/DataTable";
import { Alert, Badge, Button, Card, LoadingBlock, PageHeader, Tabs } from "../components/ui";
import { ApiError, api, downloadFile, errorMessage } from "../services/api";
import { fmtMetric, fmtNum, fmtVal, statusTone, titleCase } from "../utils/format";

function WarningList({ warnings }: { warnings: any[] }) {
  if (!warnings || warnings.length === 0) return null;
  return (
    <Alert tone="warning" title={`${warnings.length} warning${warnings.length === 1 ? "" : "s"}`}>
      <ul className="list-disc space-y-1 pl-5 text-xs">
        {warnings.map((w: any, i: number) => (
          <li key={i}>{w.message || String(w)}</li>
        ))}
      </ul>
    </Alert>
  );
}

export default function PredictionCenterPage() {
  const { modelId } = useParams();
  const [model, setModel] = useState<any | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState("single");

  const features: any[] = useMemo(() => model?.input_schema?.features || [], [model]);
  const taskType = model?.task_type;

  // ----- single prediction state -----
  const [inputs, setInputs] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false);
  const [predError, setPredError] = useState<string | null>(null);
  const [predIssues, setPredIssues] = useState<string[]>([]);
  const [result, setResult] = useState<any | null>(null);
  const [lastPayload, setLastPayload] = useState<Record<string, any> | null>(null);
  const [localBusy, setLocalBusy] = useState(false);
  const [localResult, setLocalResult] = useState<any | null>(null);
  const [localError, setLocalError] = useState<string | null>(null);

  // ----- batch state -----
  const [batchFile, setBatchFile] = useState<File | null>(null);
  const [batchBusy, setBatchBusy] = useState(false);
  const [batchError, setBatchError] = useState<string | null>(null);
  const [batchMissing, setBatchMissing] = useState<string[]>([]);
  const [batch, setBatch] = useState<any | null>(null);
  const pollRef = useRef<number | null>(null);

  useEffect(() => {
    if (!modelId) return;
    let active = true;
    (async () => {
      try {
        const res = await api<any>(`/models/${modelId}`);
        if (!active) return;
        setModel(res.model);
      } catch (err) {
        if (active) setError(errorMessage(err));
      } finally {
        if (active) setLoading(false);
      }
    })();
    return () => {
      active = false;
      if (pollRef.current) window.clearInterval(pollRef.current);
    };
  }, [modelId]);

  useEffect(() => {
    const initial: Record<string, string> = {};
    for (const f of features) {
      if (f.input_type === "number" || f.input_type === "integer") {
        const v = f.mean ?? (f.min != null && f.max != null ? (f.min + f.max) / 2 : 0);
        initial[f.name] = String(f.input_type === "integer" ? Math.round(Number(v)) : Number(Number(v).toFixed(4)));
      } else if (f.input_type === "boolean") initial[f.name] = "true";
      else if (f.input_type === "category") initial[f.name] = (f.categories || [""])[0] || "";
      else if (f.input_type === "datetime") initial[f.name] = f.min || "";
      else initial[f.name] = "";
    }
    setInputs(initial);
    setResult(null);
    setLocalResult(null);
  }, [features]);

  const buildPayload = () => {
    const payload: Record<string, any> = {};
    for (const f of features) {
      const raw = inputs[f.name];
      if (raw === undefined || raw === "") continue;
      if (f.input_type === "number" || f.input_type === "integer") payload[f.name] = Number(raw);
      else if (f.input_type === "boolean") payload[f.name] = raw === "true";
      else payload[f.name] = raw;
    }
    return payload;
  };

  const isOod = (f: any, raw: string) => {
    if (f.input_type !== "number" && f.input_type !== "integer") return false;
    const n = Number(raw);
    if (!Number.isFinite(n)) return false;
    return (f.min != null && n < f.min) || (f.max != null && n > f.max);
  };

  const liveOod = features.filter((f) => isOod(f, inputs[f.name] || ""));

  const submitSingle = async (e: FormEvent) => {
    e.preventDefault();
    setPredError(null);
    setPredIssues([]);
    setResult(null);
    setLocalResult(null);
    setLocalError(null);
    setLastPayload(buildPayload());
    setBusy(true);
    try {
      const res = await api<any>("/predictions/single", { method: "POST", body: { model_id: modelId, input: buildPayload() } });
      setResult(res);
    } catch (err) {
      setPredError(errorMessage(err));
      if (err instanceof ApiError && err.details?.errors) setPredIssues(err.details.errors.map(String));
      if (err instanceof ApiError && err.details?.warnings) setPredIssues(err.details.warnings.map((w: any) => w.message || String(w)));
    } finally {
      setBusy(false);
    }
  };

  // Rebuild the exact input used for the last saved prediction.
  const explainSaved = async () => {
    if (!result) return;
    setLocalBusy(true);
    setLocalError(null);
    try {
      const res = await api<any>(`/models/${modelId}/explain/local`, { method: "POST", body: { input: result.output?.input ?? lastPayload ?? buildPayload() } });
      setLocalResult(res);
    } catch (err) {
      setLocalError(errorMessage(err));
    } finally {
      setLocalBusy(false);
    }
  };

  const loadBatch = useCallback(async (id: string) => {
    try {
      const res = await api<any>(`/predictions/batch/${id}`);
      setBatch(res.batch);
      if (res.batch.status === "succeeded" || res.batch.status === "failed") {
        if (pollRef.current) {
          window.clearInterval(pollRef.current);
          pollRef.current = null;
        }
        setBatchBusy(false);
        if (res.batch.status === "failed") setBatchError(res.batch.error_message || "Batch prediction failed.");
      }
    } catch (err) {
      setBatchError(errorMessage(err));
      setBatchBusy(false);
      if (pollRef.current) {
        window.clearInterval(pollRef.current);
        pollRef.current = null;
      }
    }
  }, []);

  const submitBatch = async (e: FormEvent) => {
    e.preventDefault();
    setBatchError(null);
    setBatchMissing([]);
    setBatch(null);
    if (!batchFile) {
      setBatchError("Choose a CSV, TSV or Excel file first.");
      return;
    }
    if (pollRef.current) {
      window.clearInterval(pollRef.current);
      pollRef.current = null;
    }
    setBatchBusy(true);
    try {
      const form = new FormData();
      form.append("model_id", modelId || "");
      form.append("file", batchFile);
      const res = await api<any>("/predictions/batch", { method: "POST", formData: form });
      setBatch(res.batch);
      if (res.batch.status === "queued" || res.batch.status === "running") {
        pollRef.current = window.setInterval(() => loadBatch(res.batch.id), 2000);
      } else {
        setBatchBusy(false);
        if (res.batch.status === "failed") setBatchError(res.batch.error_message || "Batch prediction failed.");
      }
    } catch (err) {
      setBatchBusy(false);
      setBatchError(errorMessage(err));
      if (err instanceof ApiError && Array.isArray(err.details?.missing_columns)) setBatchMissing(err.details.missing_columns.map(String));
    }
  };

  const downloadTemplate = () => {
    const header = features.map((f) => f.name).join(",");
    const row = features
      .map((f) => {
        if (f.input_type === "number" || f.input_type === "integer") return String(f.mean ?? ((f.min ?? 0) + (f.max ?? 0)) / 2);
        if (f.input_type === "boolean") return "true";
        if (f.input_type === "category") return (f.categories || [""])[0] || "";
        if (f.input_type === "datetime") return f.min || "";
        return "sample text";
      })
      .join(",");
    const blob = new Blob([`${header}\n${row}\n`], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "predictiq_batch_template.csv";
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  };

  if (loading) return <LoadingBlock label="Loading model…" />;
  if (error && !model) return <Alert tone="danger">{error}</Alert>;
  if (!model) return null;

  const out = result?.output;
  const batchSummary = batch?.summary || {};
  const drift = batch?.drift || {};

  return (
    <div>
      <PageHeader
        title="Prediction Center"
        description={`${model.name} · ${titleCase(model.task_type)} · target ${model.target_column}. Saved predictions appear in your prediction history.`}
        actions={
          <>
            <Link to={`/models/${modelId}`} className="rounded-lg border border-slate-300 px-3 py-2 text-sm font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800">Model details</Link>
            <Link to="/history" className="rounded-lg border border-slate-300 px-3 py-2 text-sm font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800">Prediction history</Link>
          </>
        }
      />

      <Tabs
        tabs={[
          { id: "single", label: "Single prediction" },
          { id: "batch", label: "Batch prediction" },
        ]}
        active={tab}
        onChange={setTab}
      />

      <div className="mt-5">
        {tab === "single" && (
          <div className="grid gap-5 lg:grid-cols-2">
            <Card title="Input values" subtitle="Ranges come from the training data. Values outside the range trigger an out-of-distribution warning.">
              <form onSubmit={submitSingle} className="space-y-4">
                <div className="grid gap-3 sm:grid-cols-2">
                  {features.map((f) => {
                    const ood = isOod(f, inputs[f.name] || "");
                    const id = `pred-${f.name}`;
                    return (
                      <div key={f.name}>
                        <label htmlFor={id} className="label">
                          {f.display_name}
                          {f.required ? <span className="text-rose-500"> *</span> : <span className="text-xs font-normal text-slate-400"> (optional)</span>}
                        </label>
                        {f.input_type === "category" ? (
                          <select id={id} className="input" value={inputs[f.name] ?? ""} onChange={(e) => setInputs((p) => ({ ...p, [f.name]: e.target.value }))}>
                            {(f.categories || []).map((c: string) => <option key={c} value={c}>{c || "(empty)"}</option>)}
                          </select>
                        ) : f.input_type === "boolean" ? (
                          <select id={id} className="input" value={inputs[f.name] ?? "true"} onChange={(e) => setInputs((p) => ({ ...p, [f.name]: e.target.value }))}>
                            <option value="true">true</option>
                            <option value="false">false</option>
                          </select>
                        ) : (
                          <input
                            id={id}
                            className="input"
                            type={f.input_type === "number" || f.input_type === "integer" ? "number" : "text"}
                            step={f.input_type === "number" || f.input_type === "integer" ? "any" : undefined}
                            required={Boolean(f.required)}
                            value={inputs[f.name] ?? ""}
                            onChange={(e) => setInputs((p) => ({ ...p, [f.name]: e.target.value }))}
                          />
                        )}
                        {f.input_type === "category" && f.categories?.length > 30 && <p className="mt-1 text-[11px] text-slate-400">{f.categories.length} categories; unseen values trigger a warning in batch mode.</p>}
                        {ood ? (
                          <p className="mt-1 text-xs text-amber-600 dark:text-amber-400">Outside training range [{fmtNum(f.min)}, {fmtNum(f.max)}]</p>
                        ) : (f.input_type === "number" || f.input_type === "integer") && f.min != null ? (
                          <p className="mt-1 text-[11px] text-slate-400">Training range {fmtNum(f.min)} to {fmtNum(f.max)}{f.mean != null ? ` · mean ${fmtNum(f.mean)}` : ""}</p>
                        ) : f.input_type === "datetime" && f.min ? (
                          <p className="mt-1 text-[11px] text-slate-400">Range {f.min} to {f.max}</p>
                        ) : null}
                      </div>
                    );
                  })}
                </div>
                {features.length === 0 && <Alert tone="warning">This model has no stored input schema.</Alert>}
                {liveOod.length > 0 && (
                  <Alert tone="warning">
                    {liveOod.map((f) => f.display_name).join(", ")} {liveOod.length === 1 ? "is" : "are"} outside the training range. The prediction is an extrapolation. If your OOD policy is “block”, the server rejects it.
                  </Alert>
                )}
                {predError && (
                  <Alert tone="danger">
                    {predError}
                    {predIssues.length > 0 && <ul className="mt-1 list-disc pl-5 text-xs">{predIssues.map((it, i) => <li key={i}>{it}</li>)}</ul>}
                  </Alert>
                )}
                <div className="flex flex-wrap gap-2">
                  <Button type="submit" loading={busy}>Predict</Button>
                  <Button
                    type="button"
                    variant="ghost"
                    onClick={() => setInputs((prev) => {
                      const next = { ...prev };
                      for (const f of features) {
                        if (f.input_type === "number" || f.input_type === "integer") {
                          const v = f.mean ?? ((f.min ?? 0) + (f.max ?? 0)) / 2;
                          next[f.name] = String(f.input_type === "integer" ? Math.round(Number(v)) : Number(Number(v).toFixed(4)));
                        }
                      }
                      return next;
                    })}
                  >
                    Reset to training means
                  </Button>
                </div>
                <p className="text-xs text-slate-500 dark:text-slate-400">Values are validated on the server against the model input schema. Extra fields are ignored; missing required fields are rejected.</p>
              </form>
            </Card>

            <div className="space-y-5">
              {!result && (
                <Card title="Result">
                  <p className="text-sm text-slate-500 dark:text-slate-400">Fill in the values and choose “Predict”. The saved prediction, model-estimated probability or interval, and warnings appear here.</p>
                </Card>
              )}
              {result && out && (
                <Card
                  title="Prediction result"
                  subtitle={`Saved as prediction ${result.prediction_id.slice(0, 8)}… · model v${out.model_version}`}
                  actions={<Link to="/history" className="text-xs font-medium text-brand-600 hover:underline dark:text-brand-400">History</Link>}
                >
                  <div className="space-y-4">
                    {out.type === "classification" ? (
                      <>
                        <div className="flex flex-wrap items-end gap-4">
                          <div>
                            <div className="text-xs uppercase tracking-wide text-slate-500 dark:text-slate-400">Predicted class</div>
                            <div className="text-2xl font-semibold">{String(out.prediction)}</div>
                          </div>
                          <div>
                            <div className="text-xs uppercase tracking-wide text-slate-500 dark:text-slate-400">Model-estimated probability</div>
                            <div className="text-2xl font-semibold">{fmtMetric(out.model_estimated_probability, 3)}</div>
                          </div>
                        </div>
                        <div>
                          <div className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">All class probabilities</div>
                          <PlotlyChart
                            ariaLabel="Class probabilities"
                            height={Math.max(200, 60 + 34 * Object.keys(out.probabilities || {}).length)}
                            data={[{
                              type: "bar",
                              orientation: "h",
                              x: Object.values(out.probabilities || {}).map(Number),
                              y: Object.keys(out.probabilities || {}).map(String),
                              marker: { color: Object.keys(out.probabilities || {}).map((k) => (k === out.prediction ? "#10b981" : "#94a3b8")) },
                              text: Object.values(out.probabilities || {}).map((v: any) => fmtMetric(v, 3)),
                              textposition: "auto",
                              hovertemplate: "%{y}: %{x:.4f}<extra></extra>",
                            }]}
                            layout={{ margin: { l: 110, r: 20, t: 10, b: 40 }, xaxis: { range: [0, 1], title: { text: "Probability" } }, yaxis: { autorange: "reversed", type: "category", automargin: true } }}
                            table={{ columns: ["Class", "Probability"], rows: Object.entries(out.probabilities || {}).map(([k, v]) => [k, fmtMetric(v, 4)]) }}
                          />
                        </div>
                      </>
                    ) : (
                      <div className="flex flex-wrap items-end gap-6">
                        <div>
                          <div className="text-xs uppercase tracking-wide text-slate-500 dark:text-slate-400">Predicted value</div>
                          <div className="text-2xl font-semibold">{fmtNum(out.prediction, 4)}</div>
                        </div>
                        {Array.isArray(out.prediction_interval) && (
                          <div>
                            <div className="text-xs uppercase tracking-wide text-slate-500 dark:text-slate-400">Prediction interval ({Math.round((out.interval_nominal_coverage || 0.9) * 100)}% nominal)</div>
                            <div className="text-2xl font-semibold">[{fmtNum(out.prediction_interval[0], 4)}, {fmtNum(out.prediction_interval[1], 4)}]</div>
                          </div>
                        )}
                      </div>
                    )}
                    <WarningList warnings={out.warnings || []} />
                    <p className="text-xs text-slate-500 dark:text-slate-400">{out.note}</p>
                    <div className="flex flex-wrap gap-2">
                      <Button variant="secondary" loading={localBusy} onClick={explainSaved}>Explain this prediction</Button>
                    </div>
                    {localError && <Alert tone="danger">{localError}</Alert>}
                    {localResult && (
                      <div className="rounded-lg border border-slate-200 p-3 dark:border-slate-800">
                        <div className="mb-2 text-sm font-medium">Feature contributions for this input</div>
                        <LocalExplanationChart local={localResult.local_explanation} />
                      </div>
                    )}
                  </div>
                </Card>
              )}
            </div>
          </div>
        )}

        {tab === "batch" && (
          <div className="space-y-5">
            <Card title="Score a batch file" subtitle="Upload a CSV, TSV or Excel file whose header row uses the model's feature names (the canonical names, not display labels).">
              <div className="mb-4 rounded-lg border border-slate-200 p-3 text-xs dark:border-slate-800">
                <div className="mb-1 font-semibold text-slate-700 dark:text-slate-200">Expected columns ({features.length})</div>
                <div className="flex flex-wrap gap-1.5">
                  {features.map((f) => (
                    <span key={f.name} className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-slate-600 dark:bg-slate-800 dark:text-slate-300" title={`${f.display_name} (${f.input_type})`}>
                      {f.name}{f.required ? "*" : ""}
                    </span>
                  ))}
                </div>
                <div className="mt-2 flex flex-wrap gap-2">
                  <button type="button" onClick={downloadTemplate} className="rounded-md border border-slate-300 px-2 py-1 font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800">Download CSV template</button>
                  <span className="text-slate-500 dark:text-slate-400">* required. Extra columns are kept in the output file.</span>
                </div>
              </div>
              <form onSubmit={submitBatch} className="flex flex-wrap items-end gap-3">
                <div className="min-w-[240px] flex-1">
                  <label htmlFor="batch-file" className="label">Batch file</label>
                  <input
                    id="batch-file"
                    type="file"
                    accept=".csv,.tsv,.txt,.xlsx,text/csv,application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    onChange={(e) => setBatchFile(e.target.files?.[0] || null)}
                    className="block w-full cursor-pointer rounded-lg border border-slate-300 bg-white text-sm text-slate-600 file:mr-3 file:border-0 file:bg-slate-100 file:px-3 file:py-2 file:text-sm file:font-medium file:text-slate-700 hover:file:bg-slate-200 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300 dark:file:bg-slate-800 dark:file:text-slate-200"
                  />
                </div>
                <Button type="submit" loading={batchBusy}>Run batch prediction</Button>
              </form>
              {batchError && (
                <Alert tone="danger" className="mt-3">
                  {batchError}
                  {batchMissing.length > 0 && <div className="mt-1 text-xs">Missing required columns: <span className="font-mono">{batchMissing.join(", ")}</span></div>}
                </Alert>
              )}
            </Card>

            {batch && (
              <Card
                title={`Batch ${batch.original_filename || ""}`}
                subtitle={`Started ${new Date(batch.created_at).toLocaleString()} · ${batch.row_count} input rows${batch.status === "running" || batch.status === "queued" ? " · processing…" : ""}`}
                actions={
                  <>
                    <Badge tone={statusTone(batch.status)}>{batch.status}</Badge>
                    {batch.download_available && (
                      <Button size="sm" onClick={() => downloadFile(`/predictions/batch/${batch.id}/download`, `predictiq_batch_${batch.id.slice(0, 8)}.csv`)}>Download results CSV</Button>
                    )}
                    <Link to="/history" className="text-xs font-medium text-brand-600 hover:underline dark:text-brand-400">History</Link>
                  </>
                }
              >
                {(batch.status === "queued" || batch.status === "running") && <p className="text-sm text-slate-500 dark:text-slate-400">This page refreshes every 2 seconds until the batch finishes.</p>}
                {batch.status === "failed" && <Alert tone="danger">{batch.error_message || "The batch failed."}</Alert>}
                {batch.status === "succeeded" && (
                  <div className="space-y-5">
                    <div className="grid gap-3 sm:grid-cols-4">
                      <div className="rounded-lg border border-slate-200 p-3 dark:border-slate-800"><div className="text-xs uppercase text-slate-500">Rows</div><div className="text-xl font-semibold">{batchSummary.rows}</div></div>
                      <div className="rounded-lg border border-slate-200 p-3 dark:border-slate-800"><div className="text-xs uppercase text-slate-500">Predicted</div><div className="text-xl font-semibold">{batchSummary.rows_predicted}</div></div>
                      <div className="rounded-lg border border-slate-200 p-3 dark:border-slate-800"><div className="text-xs uppercase text-slate-500">Rows with errors</div><div className="text-xl font-semibold">{batchSummary.rows_with_errors ?? 0}</div></div>
                      <div className="rounded-lg border border-slate-200 p-3 dark:border-slate-800"><div className="text-xs uppercase text-slate-500">Rows with warnings</div><div className="text-xl font-semibold">{batchSummary.rows_with_warnings ?? 0}</div></div>
                    </div>
                    {batchSummary.class_counts && (
                      <div>
                        <div className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">Predicted class counts</div>
                        <PlotlyChart
                          ariaLabel="Predicted class counts"
                          height={240}
                          data={[{ type: "bar", x: Object.keys(batchSummary.class_counts), y: Object.values(batchSummary.class_counts), marker: { color: "#3b66f6" }, hovertemplate: "%{x}: %{y} rows<extra></extra>" }]}
                          layout={{ margin: { l: 50, r: 20, t: 10, b: 50 }, xaxis: { title: { text: "Predicted class" } }, yaxis: { title: { text: "Rows" } } }}
                          table={{ columns: ["Class", "Rows"], rows: Object.entries(batchSummary.class_counts).map(([k, v]) => [k, v]) }}
                        />
                        {batchSummary.mean_probability != null && <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">Mean model-estimated probability of the predicted class: {fmtMetric(batchSummary.mean_probability, 3)}. Probabilities are estimates, not certainty.</p>}
                      </div>
                    )}
                    {batchSummary.prediction_stats && (
                      <div className="rounded-lg border border-slate-200 p-3 text-sm dark:border-slate-800">
                        <div className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">Prediction summary</div>
                        mean {fmtNum(batchSummary.prediction_stats.mean, 3)} · min {fmtNum(batchSummary.prediction_stats.min, 3)} · max {fmtNum(batchSummary.prediction_stats.max, 3)}
                        {batchSummary.interval_nominal_coverage != null && <span> · prediction intervals with {Math.round(batchSummary.interval_nominal_coverage * 100)}% nominal coverage are in the results file</span>}
                      </div>
                    )}
                    {Array.isArray(batchSummary.extra_columns_ignored) && batchSummary.extra_columns_ignored.length > 0 && (
                      <p className="text-xs text-slate-500 dark:text-slate-400">Extra columns kept in output: <span className="font-mono">{batchSummary.extra_columns_ignored.join(", ")}</span></p>
                    )}
                    <div>
                      <div className="mb-2 flex flex-wrap items-center gap-2">
                        <span className="text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">Drift check (PSI vs training distribution)</span>
                        {drift.overall_flag ? <Badge tone="amber">Shift detected</Badge> : drift.features_checked ? <Badge tone="green">No significant shift</Badge> : null}
                      </div>
                      {Array.isArray(drift.features) && drift.features.length > 0 ? (
                        <>
                          <DataTable
                            dense
                            columns={["Feature", "Type", "PSI", "Level", "Flagged", "KS p-value"]}
                            rows={drift.features.map((f: any) => [f.feature, f.type, fmtMetric(f.psi, 4), f.level, f.flag ? <Badge key="f" tone="amber">Shift</Badge> : "No", f.ks_p_value != null ? fmtMetric(f.ks_p_value, 4) : "—"])}
                          />
                          {drift.note && <p className="mt-2 text-xs text-slate-500 dark:text-slate-400">{drift.note}</p>}
                        </>
                      ) : (
                        <p className="text-sm text-slate-500 dark:text-slate-400">Drift information is not available for this batch.</p>
                      )}
                    </div>
                  </div>
                )}
              </Card>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
