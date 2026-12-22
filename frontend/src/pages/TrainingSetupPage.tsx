import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";
import { Alert, Badge, Button, Card, LoadingBlock, PageHeader } from "../components/ui";
import { useAuth } from "../context/AuthContext";
import { ApiError, api, errorMessage, validationErrors } from "../services/api";
import { titleCase } from "../utils/format";

const PRESETS = [
  { id: "quick", name: "Quick", time: "≤ 2 minutes", desc: "Small search budget and fewer models. Good for a first look." },
  { id: "balanced", name: "Balanced", time: "≤ 10 minutes", desc: "Default. Tunes the stronger candidates and compares several model families." },
  { id: "thorough", name: "Thorough", time: "≤ 30 minutes", desc: "Larger tuning budget for the best candidates. Use for final models." },
];

export default function TrainingSetupPage() {
  const { datasetId } = useParams();
  const [searchParams] = useSearchParams();
  const navigate = useNavigate();
  const { user } = useAuth();

  const [dataset, setDataset] = useState<any | null>(null);
  const [analysis, setAnalysis] = useState<any | null>(null);
  const [suggestions, setSuggestions] = useState<any | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);

  const versionId = searchParams.get("version_id") || "";
  const [taskType, setTaskType] = useState<"classification" | "regression">("classification");
  const [target, setTarget] = useState("");
  const [preset, setPreset] = useState<"quick" | "balanced" | "thorough">(user?.settings?.default_preset || "balanced");
  const [seed, setSeed] = useState("42");
  const [includeSensitive, setIncludeSensitive] = useState(false);
  const [includeHighCard, setIncludeHighCard] = useState(false);
  const [excludedFeatures, setExcludedFeatures] = useState<string[]>([]);
  const [sensitiveColumns, setSensitiveColumns] = useState<string[]>([]);
  const [groupColumn, setGroupColumn] = useState("");
  const [ackWarnings, setAckWarnings] = useState(false);
  const [ackImbalance, setAckImbalance] = useState(false);

  // advanced options
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [numericImputer, setNumericImputer] = useState("");
  const [categoricalImputer, setCategoricalImputer] = useState("");
  const [scaling, setScaling] = useState("");
  const [winsorize, setWinsorize] = useState("");
  const [rareMin, setRareMin] = useState("");

  const [check, setCheck] = useState<any | null>(null);
  const [checkLoading, setCheckLoading] = useState(false);
  const [checkError, setCheckError] = useState<string | null>(null);
  const [startError, setStartError] = useState<string | null>(null);
  const [startIssues, setStartIssues] = useState<string[]>([]);
  const [starting, setStarting] = useState(false);

  useEffect(() => {
    if (!datasetId) return;
    let active = true;
    (async () => {
      try {
        const q = versionId ? `?version_id=${encodeURIComponent(versionId)}` : "";
        const [det, ana, sug] = await Promise.all([
          api<any>(`/datasets/${datasetId}`),
          api<any>(`/datasets/${datasetId}/analysis${q}`),
          api<any>(`/datasets/${datasetId}/task-suggestions${q}`),
        ]);
        if (!active) return;
        setDataset(det.dataset);
        setAnalysis(ana);
        setSuggestions(sug);
      } catch (err) {
        if (active) setLoadError(errorMessage(err));
      } finally {
        if (active) setLoading(false);
      }
    })();
    return () => {
      active = false;
    };
  }, [datasetId, versionId]);

  const columns: any[] = analysis?.schema?.columns || [];
  const numericLike = columns.filter((c) => ["categorical", "boolean", "integer", "number"].includes(c.dtype));

  useEffect(() => {
    setExcludedFeatures([]);
    setAckWarnings(false);
    setAckImbalance(false);
    setStartError(null);
    if (!datasetId || !target) {
      setCheck(null);
      return;
    }
    let active = true;
    setCheckLoading(true);
    setCheckError(null);
    (async () => {
      try {
        const params = new URLSearchParams({
          target,
          task_type: taskType,
          include_sensitive: String(includeSensitive),
          include_high_cardinality: String(includeHighCard),
        });
        if (versionId) params.set("version_id", versionId);
        if (groupColumn) params.set("group_column", groupColumn);
        const res = await api<any>(`/datasets/${datasetId}/leakage-check?${params.toString()}`);
        if (active) setCheck(res);
      } catch (err) {
        if (active) {
          setCheck(null);
          setCheckError(errorMessage(err));
        }
      } finally {
        if (active) setCheckLoading(false);
      }
    })();
    return () => {
      active = false;
    };
  }, [datasetId, versionId, target, taskType, includeSensitive, includeHighCard, groupColumn]);

  const features: any[] = check?.features || [];
  const excluded: any[] = check?.excluded || [];
  const leakWarnings: any[] = check?.leakage?.warnings || [];
  const targetWarnings: any[] = check?.target_warnings || [];
  const needsAck = [...leakWarnings, ...targetWarnings].some((w: any) => w.requires_acknowledgement);
  const refusals: any[] = check?.sufficiency?.refusals || [];
  const suffWarnings: any[] = check?.sufficiency?.warnings || [];
  const blocking = refusals.filter((r) => !(ackImbalance && r.code === "SEVERE_IMBALANCE"));
  const hasSevereImbalance = refusals.some((r) => r.code === "SEVERE_IMBALANCE");
  const canStart = Boolean(target) && Boolean(check) && !checkLoading && blocking.length === 0 && (!needsAck || ackWarnings);

  const chosenFeatures = useMemo(() => features.filter((f) => !excludedFeatures.includes(f.name)).map((f) => f.name), [features, excludedFeatures]);

  const applySuggestion = (s: any) => {
    if (!s.supported) return;
    setTaskType(s.task_type);
    setTarget(s.target_column);
  };

  const submit = async () => {
    if (!datasetId || !canStart) return;
    setStartError(null);
    setStartIssues([]);
    setStarting(true);
    try {
      const payload: any = {
        dataset_id: datasetId,
        task_type: taskType,
        target_column: target,
        preset,
        seed: Number(seed) || 42,
        features: chosenFeatures,
        include_sensitive: includeSensitive,
        include_high_cardinality: includeHighCard,
        acknowledge_imbalance: ackImbalance,
        acknowledge_warnings: ackWarnings,
        sensitive_columns: sensitiveColumns,
      };
      if (versionId) payload.dataset_version_id = versionId;
      if (groupColumn) payload.group_column = groupColumn;
      if (numericImputer) payload.numeric_imputer = numericImputer;
      if (categoricalImputer) payload.categorical_imputer = categoricalImputer;
      if (scaling) payload.scaling = scaling;
      if (winsorize !== "") payload.winsorize_outliers = winsorize === "true";
      if (rareMin !== "") payload.rare_category_min_frequency = Number(rareMin);
      const res = await api<any>("/training/jobs", { method: "POST", body: payload });
      navigate(`/training/${res.id}`);
    } catch (err) {
      if (err instanceof ApiError && err.code === "ACKNOWLEDGEMENT_REQUIRED") {
        setAckWarnings(false);
        setStartError("Review and acknowledge the warnings below before training.");
      } else {
        setStartError(errorMessage(err));
        setStartIssues(validationErrors(err));
        if (err instanceof ApiError && err.details?.refusals) {
          setStartIssues(err.details.refusals.map((r: any) => r.message));
        }
      }
    } finally {
      setStarting(false);
    }
  };

  if (loading) return <LoadingBlock label="Loading dataset…" />;
  if (loadError && !dataset) return <Alert tone="danger">{loadError}</Alert>;
  if (!dataset || !analysis) return null;

  return (
    <div>
      <PageHeader
        title="Training Setup"
        description={`Choose the task and target for “${dataset.name}”. PredictIQ suggests options with reasons, but you confirm the final choice.`}
        actions={
          <>
            <Link to={`/datasets/${datasetId}`} className="rounded-lg border border-slate-300 px-3 py-2 text-sm font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800">Back to dataset</Link>
          </>
        }
      />

      <div className="mb-5 rounded-lg border border-slate-200 bg-white px-4 py-3 text-sm dark:border-slate-800 dark:bg-slate-900">
        Version <strong>v{analysis.version.version_no}</strong> · {analysis.version.rows.toLocaleString()} rows × {analysis.version.columns} columns
        {versionId && versionId !== dataset.current_version_id && <Badge tone="amber" className="ml-2">Older version selected</Badge>}
      </div>

      <div className="grid gap-5 lg:grid-cols-3">
        <div className="space-y-5 lg:col-span-2">
          <Card title="1. Task and target" subtitle="Pick a suggestion or set the fields manually.">
            {(suggestions?.suggestions || []).length > 0 && (
              <div className="mb-4 space-y-2">
                <div className="text-xs font-medium uppercase tracking-wide text-slate-500 dark:text-slate-400">Suggestions</div>
                <div className="flex flex-wrap gap-2">
                  {suggestions.suggestions.slice(0, 8).map((s: any) => (
                    <button
                      key={`${s.task_type}-${s.target_column}`}
                      type="button"
                      onClick={() => applySuggestion(s)}
                      className={`rounded-lg border px-3 py-1.5 text-left text-xs transition-colors ${taskType === s.task_type && target === s.target_column ? "border-brand-500 bg-brand-50 dark:bg-brand-500/10" : "border-slate-200 hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800"}`}
                      title={(s.reasons || []).join(" ")}
                    >
                      <span className="font-semibold">{s.display_name}</span> → {titleCase(s.task_type)}
                      <span className="ml-1 text-slate-400">({Math.round((s.score || 0) * 100)}%)</span>
                    </button>
                  ))}
                </div>
                {suggestions.forecast_hint && (
                  <p className="text-xs text-slate-500 dark:text-slate-400">
                    {suggestions.forecast_hint.reasons?.[0]} <strong>{suggestions.forecast_hint.reasons?.[1]}</strong>
                  </p>
                )}
              </div>
            )}
            <div className="grid gap-4 sm:grid-cols-2">
              <div>
                <label htmlFor="tr-task" className="label">Task type</label>
                <select id="tr-task" className="input" value={taskType} onChange={(e) => setTaskType(e.target.value as any)}>
                  <option value="classification">Classification (predict a category)</option>
                  <option value="regression">Regression (predict a number)</option>
                </select>
              </div>
              <div>
                <label htmlFor="tr-target" className="label">Target column (what you want to predict)</label>
                <select id="tr-target" className="input" value={target} onChange={(e) => setTarget(e.target.value)}>
                  <option value="">Select the target column…</option>
                  {columns.map((c) => (
                    <option key={c.name} value={c.name}>{c.display_name} · {c.dtype}</option>
                  ))}
                </select>
              </div>
            </div>
            {target && (() => {
              const col = columns.find((c) => c.name === target);
              const bal = analysis.profile?.class_balance?.[target];
              return (
                <div className="mt-3 flex flex-wrap items-center gap-2 text-xs text-slate-500 dark:text-slate-400">
                  {col && <Badge tone="slate">type: {col.dtype}</Badge>}
                  {col && <Badge tone="slate">{col.distinct_count} distinct values</Badge>}
                  {col && <Badge tone="slate">{col.missing_count} missing</Badge>}
                  {bal && <Badge tone={bal.imbalanced ? "amber" : "green"}>{bal.n_classes} classes · minority {bal.minority_pct}%</Badge>}
                </div>
              );
            })()}
            {target && taskType === "classification" && target && columns.find((c) => c.name === target && ["number", "integer"].includes(c.dtype)) && (
              <p className="mt-2 text-xs text-amber-700 dark:text-amber-300">The target is numeric but the task is classification. Confirm that the values are class labels and not a continuous quantity.</p>
            )}
          </Card>

          <Card title="2. Features and leakage check" subtitle="Features are rebuilt on the server from your dataset schema. Identifier, constant and sensitive columns are excluded by default.">
            {!target && <p className="text-sm text-slate-500 dark:text-slate-400">Select a target column to run the leakage and sufficiency checks.</p>}
            {target && checkError && <Alert tone="danger">{checkError}</Alert>}
            {target && checkLoading && <p className="text-sm text-slate-500 dark:text-slate-400">Checking features, leakage and data sufficiency…</p>}

            {target && check && (
              <div className="space-y-4">
                <div className="grid gap-3 sm:grid-cols-2">
                  <label className="flex items-start gap-2 rounded-lg border border-slate-200 p-3 text-sm dark:border-slate-800">
                    <input type="checkbox" className="mt-1" checked={includeSensitive} onChange={(e) => setIncludeSensitive(e.target.checked)} />
                    <span><strong>Include sensitive columns as features</strong><span className="block text-xs text-slate-500 dark:text-slate-400">Off by default. Turn on only if you have a lawful basis and a documented reason.</span></span>
                  </label>
                  <label className="flex items-start gap-2 rounded-lg border border-slate-200 p-3 text-sm dark:border-slate-800">
                    <input type="checkbox" className="mt-1" checked={includeHighCard} onChange={(e) => setIncludeHighCard(e.target.checked)} />
                    <span><strong>Include high-cardinality text</strong><span className="block text-xs text-slate-500 dark:text-slate-400">Uses hashed text features. May add noise.</span></span>
                  </label>
                </div>

                <div>
                  <div className="mb-1.5 flex items-center justify-between">
                    <span className="text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">Included features ({chosenFeatures.length} of {features.length})</span>
                    {excludedFeatures.length > 0 && <button type="button" className="text-xs font-medium text-brand-600 hover:underline dark:text-brand-400" onClick={() => setExcludedFeatures([])}>Re-enable all</button>}
                  </div>
                  {features.length === 0 ? (
                    <Alert tone="warning">No usable feature columns remain after automatic exclusion. Enable a sensitive/high-cardinality column or clean the dataset.</Alert>
                  ) : (
                    <div className="grid gap-1.5 rounded-lg border border-slate-200 p-3 text-sm dark:border-slate-800 sm:grid-cols-2">
                      {features.map((f) => (
                        <label key={f.name} className="flex items-center gap-2">
                          <input
                            type="checkbox"
                            checked={!excludedFeatures.includes(f.name)}
                            onChange={(e) => setExcludedFeatures((prev) => (e.target.checked ? prev.filter((x) => x !== f.name) : [...prev, f.name]))}
                          />
                          <span className="truncate" title={f.name}>{f.display_name}</span>
                          <span className="text-xs text-slate-400">{f.kind}</span>
                        </label>
                      ))}
                    </div>
                  )}
                </div>

                {excluded.length > 0 && (
                  <details className="rounded-lg border border-slate-200 p-3 dark:border-slate-800">
                    <summary className="cursor-pointer text-sm font-medium">Excluded columns ({excluded.length})</summary>
                    <ul className="mt-2 space-y-1 text-xs text-slate-600 dark:text-slate-300">
                      {excluded.map((e: any) => (
                        <li key={e.name}><strong>{e.display_name || e.name}</strong>: {e.reason}</li>
                      ))}
                    </ul>
                  </details>
                )}

                <div className="grid gap-4 sm:grid-cols-2">
                  <div>
                    <span className="label">Fairness check groups (optional)</span>
                    <div className="max-h-32 space-y-1 overflow-y-auto rounded-lg border border-slate-200 p-2.5 text-sm dark:border-slate-800">
                      {columns.filter((c) => c.name !== target && ["categorical", "boolean", "integer"].includes(c.dtype)).map((c) => (
                        <label key={c.name} className="flex items-center gap-2">
                          <input type="checkbox" checked={sensitiveColumns.includes(c.name)} onChange={(e) => setSensitiveColumns((prev) => (e.target.checked ? [...prev, c.name] : prev.filter((x) => x !== c.name)))} />
                          <span className="truncate">{c.display_name}</span>
                        </label>
                      ))}
                      {columns.filter((c) => c.name !== target && ["categorical", "boolean", "integer"].includes(c.dtype)).length === 0 && (
                        <span className="text-xs text-slate-500">No suitable grouping column.</span>
                      )}
                    </div>
                    <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">Per-group metrics on the test set. descriptive only.</p>
                  </div>
                  <div>
                    <label htmlFor="tr-group" className="label">Grouped split column (optional)</label>
                    <select id="tr-group" className="input" value={groupColumn} onChange={(e) => setGroupColumn(e.target.value)}>
                      <option value="">No grouping — random split</option>
                      {columns.filter((c) => c.name !== target && ["categorical", "identifier", "integer"].includes(c.dtype)).map((c) => (
                        <option key={c.name} value={c.name}>{c.display_name}</option>
                      ))}
                    </select>
                    <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">Keeps all rows with the same group value in one split (e.g. one patient or one customer).</p>
                  </div>
                </div>

                <details className="rounded-lg border border-slate-200 p-3 dark:border-slate-800" open={showAdvanced} onToggle={(e) => setShowAdvanced((e.target as HTMLDetailsElement).open)}>
                  <summary className="cursor-pointer text-sm font-medium">Advanced preprocessing options</summary>
                  <div className="mt-3 grid gap-3 sm:grid-cols-2">
                    <div>
                      <label htmlFor="tr-numimp" className="label">Numeric imputation</label>
                      <select id="tr-numimp" className="input" value={numericImputer} onChange={(e) => setNumericImputer(e.target.value)}>
                        <option value="">Auto (median)</option>
                        <option value="median">Median</option>
                        <option value="mean">Mean</option>
                        <option value="constant">Constant (0)</option>
                        <option value="knn">K-nearest neighbours</option>
                      </select>
                    </div>
                    <div>
                      <label htmlFor="tr-catimp" className="label">Categorical imputation</label>
                      <select id="tr-catimp" className="input" value={categoricalImputer} onChange={(e) => setCategoricalImputer(e.target.value)}>
                        <option value="">Auto (most frequent)</option>
                        <option value="most_frequent">Most frequent</option>
                        <option value="constant">Constant (“missing”)</option>
                      </select>
                    </div>
                    <div>
                      <label htmlFor="tr-scale" className="label">Numeric scaling</label>
                      <select id="tr-scale" className="input" value={scaling} onChange={(e) => setScaling(e.target.value)}>
                        <option value="">Auto (model-dependent)</option>
                        <option value="standard">Standard</option>
                        <option value="minmax">Min-max</option>
                        <option value="robust">Robust</option>
                        <option value="none">None</option>
                      </select>
                    </div>
                    <div>
                      <label htmlFor="tr-wins" className="label">Outlier capping (winsorize)</label>
                      <select id="tr-wins" className="input" value={winsorize} onChange={(e) => setWinsorize(e.target.value)}>
                        <option value="">Auto</option>
                        <option value="true">On</option>
                        <option value="false">Off</option>
                      </select>
                    </div>
                    <div>
                      <label htmlFor="tr-rare" className="label">Rare category threshold</label>
                      <input id="tr-rare" className="input" type="number" step="0.001" min="0" max="0.5" value={rareMin} onChange={(e) => setRareMin(e.target.value)} placeholder="Auto (0.01)" />
                    </div>
                  </div>
                </details>
              </div>
            )}
          </Card>
        </div>

        <div className="space-y-5">
          <Card title="3. Training preset">
            <div className="space-y-2">
              {PRESETS.map((p) => (
                <label key={p.id} className={`flex cursor-pointer items-start gap-3 rounded-lg border p-3 text-sm ${preset === p.id ? "border-brand-500 bg-brand-50 dark:bg-brand-500/10" : "border-slate-200 dark:border-slate-800"}`}>
                  <input type="radio" name="preset" className="mt-1" checked={preset === p.id} onChange={() => setPreset(p.id as any)} />
                  <span>
                    <span className="font-semibold">{p.name}</span> <span className="text-xs text-slate-500 dark:text-slate-400">· {p.time}</span>
                    <span className="mt-0.5 block text-xs text-slate-500 dark:text-slate-400">{p.desc}</span>
                  </span>
                </label>
              ))}
            </div>
            <div className="mt-4">
              <label htmlFor="tr-seed" className="label">Random seed</label>
              <input id="tr-seed" type="number" min="0" className="input" value={seed} onChange={(e) => setSeed(e.target.value)} />
              <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">Same data, seed and settings give the same split and tuning results.</p>
            </div>
          </Card>

          <Card title="Checks before training">
            {!target && <p className="text-sm text-slate-500 dark:text-slate-400">Choose a target to see warnings and checks.</p>}
            {target && !check && checkLoading && <p className="text-sm text-slate-500 dark:text-slate-400">Running checks…</p>}
            {target && check && (
              <div className="space-y-3">
                {blocking.length > 0 && (
                  <Alert tone="danger" title="Training is blocked">
                    <ul className="list-disc pl-5 text-xs">{blocking.map((r: any, i: number) => <li key={i}>{r.message}</li>)}</ul>
                  </Alert>
                )}
                {hasSevereImbalance && (
                  <label className="flex items-start gap-2 rounded-lg border border-amber-300 bg-amber-50 p-3 text-xs text-amber-900 dark:border-amber-500/30 dark:bg-amber-500/10 dark:text-amber-100">
                    <input type="checkbox" className="mt-0.5" checked={ackImbalance} onChange={(e) => setAckImbalance(e.target.checked)} />
                    <span>I understand the severe class imbalance and want to continue with class weights and F1-macro.</span>
                  </label>
                )}
                {leakWarnings.length > 0 && (
                  <Alert tone="warning" title="Leakage and data-sanity warnings">
                    <ul className="list-disc space-y-1 pl-5 text-xs">
                      {leakWarnings.map((w: any, i: number) => (
                        <li key={i}><Badge tone={w.severity === "high" ? "red" : "amber"}>{w.severity || "warning"}</Badge> {w.message}</li>
                      ))}
                    </ul>
                  </Alert>
                )}
                {targetWarnings.length > 0 && (
                  <Alert tone="warning" title="Target warnings">
                    <ul className="list-disc space-y-1 pl-5 text-xs">{targetWarnings.map((w: any, i: number) => <li key={i}>{w.message}</li>)}</ul>
                  </Alert>
                )}
                {suffWarnings.length > 0 && (
                  <Alert tone="info" title="Data notes">
                    <ul className="list-disc space-y-1 pl-5 text-xs">{suffWarnings.map((w: any, i: number) => <li key={i}>{w.message}</li>)}</ul>
                  </Alert>
                )}
                {needsAck && (
                  <label className="flex items-start gap-2 rounded-lg border border-amber-300 bg-amber-50 p-3 text-xs text-amber-900 dark:border-amber-500/30 dark:bg-amber-500/10 dark:text-amber-100">
                    <input type="checkbox" className="mt-0.5" checked={ackWarnings} onChange={(e) => setAckWarnings(e.target.checked)} />
                    <span>I reviewed the warnings above and want to train anyway. The warnings stay attached to the job and model.</span>
                  </label>
                )}
                {blocking.length === 0 && !needsAck && leakWarnings.length === 0 && targetWarnings.length === 0 && (
                  <Alert tone="success">No blocking issues. The job will compare candidates against dummy baselines on validation data and evaluate the test set once.</Alert>
                )}
                {startError && (
                  <Alert tone="danger">
                    {startError}
                    {startIssues.length > 0 && <ul className="mt-1 list-disc pl-5 text-xs">{startIssues.map((it, i) => <li key={i}>{it}</li>)}</ul>}
                  </Alert>
                )}
                <Button className="w-full" loading={starting} disabled={!canStart} onClick={submit}>
                  {starting ? "Starting job…" : "Start training job"}
                </Button>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  The job runs in the background. You can follow progress and cancel it from the job page. The test set is only used after model selection.
                </p>
              </div>
            )}
          </Card>
        </div>
      </div>
    </div>
  );
}
