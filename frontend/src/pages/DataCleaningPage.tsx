import { useEffect, useMemo, useState, type FormEvent } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { Alert, Badge, Button, Card, LoadingBlock, PageHeader } from "../components/ui";
import { DataTable } from "../components/DataTable";
import { api, errorMessage } from "../services/api";
import { fmtDate } from "../utils/format";

const ACTIONS = [
  { value: "trim_whitespace", label: "Trim whitespace", hint: "Remove leading and trailing spaces in every text cell." },
  { value: "drop_duplicates", label: "Drop duplicate rows", hint: "Keep the first occurrence of each identical row." },
  { value: "drop_columns", label: "Drop columns", hint: "Remove one or more columns." },
  { value: "rename_column", label: "Rename column", hint: "Give a column a new display name." },
  { value: "change_type", label: "Change type", hint: "Convert a column to number, integer, text or categorical." },
  { value: "parse_date", label: "Parse dates", hint: "Parse a text column as dates (ISO YYYY-MM-DD stored)." },
  { value: "standardize_categories", label: "Standardize categories", hint: "Change case and/or map values to consistent labels." },
  { value: "impute_missing", label: "Impute missing values", hint: "Fill empty cells with mean, median, mode or a constant." },
  { value: "cap_outliers", label: "Cap outliers", hint: "Clip numeric values to quantile bounds." },
] as const;

type ActionName = (typeof ACTIONS)[number]["value"];

export default function DataCleaningPage() {
  const { datasetId } = useParams();
  const navigate = useNavigate();
  const [dataset, setDataset] = useState<any | null>(null);
  const [analysis, setAnalysis] = useState<any | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const [action, setAction] = useState<ActionName>("trim_whitespace");
  const [columnsSel, setColumnsSel] = useState<string[]>([]);
  const [column, setColumn] = useState("");
  const [newName, setNewName] = useState("");
  const [toType, setToType] = useState("number");
  const [dayfirst, setDayfirst] = useState(false);
  const [caseMode, setCaseMode] = useState("lower");
  const [mappingText, setMappingText] = useState("");
  const [strategy, setStrategy] = useState("median");
  const [constValue, setConstValue] = useState("");
  const [lowerQ, setLowerQ] = useState("0.01");
  const [upperQ, setUpperQ] = useState("0.99");
  const [formError, setFormError] = useState<string | null>(null);

  const [queue, setQueue] = useState<any[]>([]);
  const [applying, setApplying] = useState(false);

  useEffect(() => {
    if (!datasetId) return;
    let active = true;
    (async () => {
      try {
        const [det, ana] = await Promise.all([api<any>(`/datasets/${datasetId}`), api<any>(`/datasets/${datasetId}/analysis`)]);
        if (!active) return;
        setDataset(det.dataset);
        setAnalysis(ana);
        const firstCol = ana.schema?.columns?.[0]?.name || "";
        setColumn(firstCol);
      } catch (err) {
        if (active) setError(errorMessage(err));
      } finally {
        if (active) setLoading(false);
      }
    })();
    return () => {
      active = false;
    };
  }, [datasetId]);

  const cols: any[] = analysis?.schema?.columns || [];
  const numericCols = useMemo(() => cols.filter((c) => c.dtype === "integer" || c.dtype === "number"), [cols]);

  const buildAction = (): any | null => {
    setFormError(null);
    const needsColumn = ["rename_column", "change_type", "parse_date", "standardize_categories", "impute_missing", "cap_outliers"].includes(action);
    if (needsColumn && !column) {
      setFormError("Choose a column for this action.");
      return null;
    }
    switch (action) {
      case "trim_whitespace":
        return { action };
      case "drop_duplicates":
        return { action };
      case "drop_columns":
        if (columnsSel.length === 0) {
          setFormError("Select at least one column to drop.");
          return null;
        }
        return { action, columns: columnsSel };
      case "rename_column":
        if (!newName.trim()) {
          setFormError("Enter a new column name.");
          return null;
        }
        return { action, column, new_name: newName.trim() };
      case "change_type":
        return { action, column, to: toType };
      case "parse_date":
        return { action, column, dayfirst };
      case "standardize_categories": {
        let mapping: Record<string, string> = {};
        if (mappingText.trim()) {
          try {
            mapping = JSON.parse(mappingText);
            if (!mapping || typeof mapping !== "object" || Array.isArray(mapping)) throw new Error("not an object");
          } catch {
            setFormError('Mapping must be a JSON object such as {"Paris": "Paris", "paris": "Paris"}.');
            return null;
          }
        }
        const out: any = { action, column };
        if (caseMode !== "none") out.case = caseMode;
        if (Object.keys(mapping).length > 0) out.mapping = mapping;
        return out;
      }
      case "impute_missing":
        if (strategy === "constant" && !constValue.trim()) {
          setFormError("Enter the constant value to fill in.");
          return null;
        }
        return { action, column, strategy, ...(strategy === "constant" ? { value: constValue } : {}) };
      case "cap_outliers": {
        const lo = Number(lowerQ);
        const hi = Number(upperQ);
        if (!(lo >= 0 && lo < hi && hi <= 1)) {
          setFormError("Quantiles must satisfy 0 ≤ lower < upper ≤ 1.");
          return null;
        }
        return { action, column, lower_quantile: lo, upper_quantile: hi };
      }
      default:
        return null;
    }
  };

  const describe = (a: any): string => {
    switch (a.action) {
      case "trim_whitespace": return "Trim whitespace in all columns";
      case "drop_duplicates": return "Drop duplicate rows";
      case "drop_columns": return `Drop columns: ${(a.columns || []).join(", ")}`;
      case "rename_column": return `Rename ${a.column} → ${a.new_name}`;
      case "change_type": return `Change ${a.column} to ${a.to}`;
      case "parse_date": return `Parse ${a.column} as dates${a.dayfirst ? " (day first)" : ""}`;
      case "standardize_categories": return `Standardize ${a.column}${a.case ? ` (${a.case} case)` : ""}${a.mapping ? ` with ${Object.keys(a.mapping).length} mapping(s)` : ""}`;
      case "impute_missing": return `Impute ${a.column} with ${a.strategy}${a.value !== undefined ? ` = "${a.value}"` : ""}`;
      case "cap_outliers": return `Cap outliers in ${a.column} to [${a.lower_quantile}, ${a.upper_quantile}] quantiles`;
      default: return a.action;
    }
  };

  const addToQueue = () => {
    const a = buildAction();
    if (!a) return;
    setQueue((q) => [...q, a]);
    setFormError(null);
  };

  const apply = async () => {
    if (!datasetId || queue.length === 0) return;
    setApplying(true);
    setError(null);
    try {
      const res = await api<any>(`/datasets/${datasetId}/transform`, { method: "POST", body: { actions: queue } });
      navigate(`/datasets/${datasetId}`, { state: { notice: `Created version ${res.version.version_no}. The original version is unchanged.` } });
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setApplying(false);
    }
  };

  if (loading) return <LoadingBlock label="Loading dataset…" />;
  if (error && !dataset) return <Alert tone="danger">{error}</Alert>;
  if (!dataset || !analysis) return null;

  const currentVersion = analysis.version;
  const log = currentVersion.transform_log || [];

  return (
    <div>
      <PageHeader
        title={`Data Cleaning · ${dataset.name}`}
        description="Cleaning never overwrites data. Each run creates a new version with a full transform log, and old versions stay available."
        actions={
          <>
            <Link to={`/datasets/${datasetId}`} className="rounded-lg border border-slate-300 px-3 py-2 text-sm font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800">Back to dataset</Link>
            <Link to={`/datasets/${datasetId}/train`} className="rounded-lg bg-brand-600 px-3 py-2 text-sm font-medium text-white hover:bg-brand-700">Create training job</Link>
          </>
        }
      />

      {notice && <Alert tone="success" className="mb-4">{notice}</Alert>}
      {error && <Alert tone="danger" className="mb-4">{error}</Alert>}

      <div className="mb-5 grid gap-4 sm:grid-cols-4">
        <div className="card p-4"><div className="text-xs uppercase text-slate-500">Current version</div><div className="mt-1 text-lg font-semibold">v{currentVersion.version_no}</div></div>
        <div className="card p-4"><div className="text-xs uppercase text-slate-500">Rows</div><div className="mt-1 text-lg font-semibold">{currentVersion.rows.toLocaleString()}</div></div>
        <div className="card p-4"><div className="text-xs uppercase text-slate-500">Columns</div><div className="mt-1 text-lg font-semibold">{currentVersion.columns}</div></div>
        <div className="card p-4"><div className="text-xs uppercase text-slate-500">Quality score</div><div className="mt-1 text-lg font-semibold">{analysis.quality.score} <span className="text-sm font-normal text-slate-500">({analysis.quality.grade})</span></div></div>
      </div>

      <div className="grid gap-5 lg:grid-cols-5">
        <div className="space-y-5 lg:col-span-3">
          <Card title="Build a cleaning step" subtitle="Add steps in order, then apply them together as one new version.">
            <div className="grid gap-4">
              <div>
                <label htmlFor="cl-action" className="label">Action</label>
                <select id="cl-action" className="input" value={action} onChange={(e) => { setAction(e.target.value as ActionName); setFormError(null); }}>
                  {ACTIONS.map((a) => <option key={a.value} value={a.value}>{a.label}</option>)}
                </select>
                <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">{ACTIONS.find((a) => a.value === action)?.hint}</p>
              </div>

              {action === "drop_columns" && (
                <div>
                  <span className="label">Columns to drop</span>
                  <div className="grid max-h-48 grid-cols-2 gap-1.5 overflow-y-auto rounded-lg border border-slate-200 p-3 text-sm dark:border-slate-800 sm:grid-cols-3">
                    {cols.map((c) => (
                      <label key={c.name} className="flex items-center gap-1.5">
                        <input
                          type="checkbox"
                          checked={columnsSel.includes(c.name)}
                          onChange={(e) => setColumnsSel((prev) => (e.target.checked ? [...prev, c.name] : prev.filter((x) => x !== c.name)))}
                        />
                        <span className="truncate" title={`${c.name} (${c.dtype})`}>{c.display_name}</span>
                      </label>
                    ))}
                  </div>
                </div>
              )}

              {["rename_column", "change_type", "parse_date", "standardize_categories", "impute_missing", "cap_outliers"].includes(action) && (
                <div>
                  <label htmlFor="cl-column" className="label">Column</label>
                  <select id="cl-column" className="input" value={column} onChange={(e) => setColumn(e.target.value)}>
                    <option value="">Select a column…</option>
                    {(action === "cap_outliers" || (action === "impute_missing" && ["mean", "median"].includes(strategy)) ? numericCols : cols).map((c) => (
                      <option key={c.name} value={c.name}>{c.display_name} · {c.dtype}</option>
                    ))}
                  </select>
                </div>
              )}

              {action === "rename_column" && (
                <div>
                  <label htmlFor="cl-newname" className="label">New column name</label>
                  <input id="cl-newname" className="input" value={newName} onChange={(e) => setNewName(e.target.value)} placeholder="e.g. Customer Age" />
                  <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">The internal column key is derived from this name (letters, digits, underscores).</p>
                </div>
              )}

              {action === "change_type" && (
                <div>
                  <label htmlFor="cl-totype" className="label">Convert to</label>
                  <select id="cl-totype" className="input" value={toType} onChange={(e) => setToType(e.target.value)}>
                    <option value="number">Number (decimal)</option>
                    <option value="integer">Integer</option>
                    <option value="text">Text</option>
                    <option value="categorical">Categorical</option>
                  </select>
                  <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">Values that cannot be converted are cleared and reported in the transform log.</p>
                </div>
              )}

              {action === "parse_date" && (
                <label className="flex items-center gap-2 text-sm">
                  <input type="checkbox" checked={dayfirst} onChange={(e) => setDayfirst(e.target.checked)} />
                  Dates are day-first (e.g. 31/12/2025)
                </label>
              )}

              {action === "standardize_categories" && (
                <div className="grid gap-3 sm:grid-cols-2">
                  <div>
                    <label htmlFor="cl-case" className="label">Letter case</label>
                    <select id="cl-case" className="input" value={caseMode} onChange={(e) => setCaseMode(e.target.value)}>
                      <option value="none">No change</option>
                      <option value="lower">lowercase</option>
                      <option value="upper">UPPERCASE</option>
                      <option value="title">Title Case</option>
                    </select>
                  </div>
                  <div>
                    <label htmlFor="cl-map" className="label">Value mapping (optional JSON)</label>
                    <input id="cl-map" className="input font-mono text-xs" value={mappingText} onChange={(e) => setMappingText(e.target.value)} placeholder={'{"Paris":"Paris","paris":"Paris"}'} />
                  </div>
                </div>
              )}

              {action === "impute_missing" && (
                <div className="grid gap-3 sm:grid-cols-2">
                  <div>
                    <label htmlFor="cl-strategy" className="label">Strategy</label>
                    <select id="cl-strategy" className="input" value={strategy} onChange={(e) => setStrategy(e.target.value)}>
                      <option value="median">Median (numeric)</option>
                      <option value="mean">Mean (numeric)</option>
                      <option value="mode">Most frequent value</option>
                      <option value="constant">Constant value</option>
                    </select>
                  </div>
                  {strategy === "constant" && (
                    <div>
                      <label htmlFor="cl-const" className="label">Constant value</label>
                      <input id="cl-const" className="input" value={constValue} onChange={(e) => setConstValue(e.target.value)} placeholder="e.g. Unknown" />
                    </div>
                  )}
                </div>
              )}

              {action === "cap_outliers" && (
                <div className="grid gap-3 sm:grid-cols-2">
                  <div>
                    <label htmlFor="cl-lower" className="label">Lower quantile</label>
                    <input id="cl-lower" className="input" value={lowerQ} onChange={(e) => setLowerQ(e.target.value)} />
                  </div>
                  <div>
                    <label htmlFor="cl-upper" className="label">Upper quantile</label>
                    <input id="cl-upper" className="input" value={upperQ} onChange={(e) => setUpperQ(e.target.value)} />
                  </div>
                </div>
              )}

              {formError && <Alert tone="danger">{formError}</Alert>}
              <div>
                <Button variant="secondary" onClick={addToQueue}>Add step to queue</Button>
              </div>
            </div>
          </Card>

          <Card
            title={`Steps to apply (${queue.length})`}
            subtitle={`These steps run in order on the current version (v${currentVersion.version_no}).`}
            actions={queue.length > 0 ? <Button variant="ghost" size="sm" onClick={() => setQueue([])}>Clear queue</Button> : undefined}
          >
            {queue.length === 0 ? (
              <p className="text-sm text-slate-500 dark:text-slate-400">No steps queued yet. Add at least one step above.</p>
            ) : (
              <>
                <ol className="space-y-2">
                  {queue.map((a, i) => (
                    <li key={i} className="flex items-center justify-between gap-3 rounded-lg border border-slate-200 px-3 py-2 text-sm dark:border-slate-800">
                      <span><span className="mr-2 text-slate-400">{i + 1}.</span>{describe(a)}</span>
                      <button type="button" className="text-xs font-medium text-rose-600 hover:underline dark:text-rose-400" onClick={() => setQueue((q) => q.filter((_, j) => j !== i))}>Remove</button>
                    </li>
                  ))}
                </ol>
                <div className="mt-4 flex flex-wrap items-center gap-3">
                  <Button loading={applying} disabled={queue.length === 0} onClick={apply}>Apply steps and create new version</Button>
                  <span className="text-xs text-slate-500 dark:text-slate-400">The current version is kept unchanged.</span>
                </div>
              </>
            )}
          </Card>
        </div>

        <div className="space-y-5 lg:col-span-2">
          <Card title="Transform log" subtitle={`Version ${currentVersion.version_no}`}>
            {log.length === 0 ? (
              <p className="text-sm text-slate-500 dark:text-slate-400">No cleaning actions have been applied to this version yet.</p>
            ) : (
              <DataTable
                dense
                columns={["#", "Action", "Result", "When"]}
                rows={log.map((entry: any, i: number) => [i + 1, <span key="a" className="font-mono">{entry.action}</span>, entry.note || "", fmtDate(entry.at)])}
              />
            )}
          </Card>
          <Card title="Cleaning advice">
            <ul className="list-disc space-y-2 pl-5 text-sm text-slate-600 dark:text-slate-300">
              <li>Remove duplicate rows before training so identical rows do not land in both training and test sets.</li>
              <li>Fix inconsistent category labels (e.g. “Paris”, “paris”, “ Paris ”) with trim and standardize steps.</li>
              <li>Do not impute the target column here; rows with a missing target are dropped during training.</li>
              <li>Prefer imputation inside the model pipeline: the training setup offers median/mean/most-frequent imputation learned from the training split only, which avoids leakage.</li>
              <li>Check the quality score and column flags after applying steps on the dataset page.</li>
            </ul>
          </Card>
        </div>
      </div>
    </div>
  );
}
