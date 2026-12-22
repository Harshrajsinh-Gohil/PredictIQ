import { useCallback, useEffect, useMemo, useState, type FormEvent } from "react";
import { Link, useLocation, useNavigate, useParams, useSearchParams } from "react-router-dom";
import { PlotlyChart } from "../components/PlotlyChart";
import { DataTable } from "../components/DataTable";
import { Alert, Badge, Button, Card, EmptyState, KeyValue, LoadingBlock, Modal, PageHeader, Tabs } from "../components/ui";
import { ApiError, api, errorMessage } from "../services/api";
import { fmtBytes, fmtDate, fmtMetric, fmtNum, fmtPctRaw, fmtVal, titleCase } from "../utils/format";

const dtypeTone = (dtype: string) => {
  switch (dtype) {
    case "integer":
    case "number":
      return "blue" as const;
    case "categorical":
    case "boolean":
      return "violet" as const;
    case "datetime":
      return "green" as const;
    case "sensitive":
      return "red" as const;
    default:
      return "slate" as const;
  }
};

function statsSummary(col: any): string {
  const s = col.stats;
  if (!s) return "—";
  return `mean ${fmtNum(s.mean)} · median ${fmtNum(s.median)} · min ${fmtNum(s.min)} · max ${fmtNum(s.max)} · std ${fmtNum(s.std)}`;
}

export default function DatasetExplorerPage() {
  const { datasetId } = useParams();
  const [searchParams, setSearchParams] = useSearchParams();
  const navigate = useNavigate();
  const location = useLocation();

  const [dataset, setDataset] = useState<any | null>(null);
  const [versions, setVersions] = useState<any[]>([]);
  const [versionId, setVersionId] = useState<string>(searchParams.get("version_id") || "");
  const [analysis, setAnalysis] = useState<any | null>(null);
  const [loading, setLoading] = useState(true);
  const [analysisLoading, setAnalysisLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice] = useState<string | null>((location.state as any)?.notice || null);
  const [tab, setTab] = useState("overview");

  const [preview, setPreview] = useState<any | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [offset, setOffset] = useState(0);
  const pageSize = 50;

  const [balCol, setBalCol] = useState("");
  const [topCol, setTopCol] = useState("");

  const [renameOpen, setRenameOpen] = useState(false);
  const [editName, setEditName] = useState("");
  const [editLicense, setEditLicense] = useState("");
  const [renameBusy, setRenameBusy] = useState(false);
  const [renameError, setRenameError] = useState<string | null>(null);

  const [deleteOpen, setDeleteOpen] = useState(false);
  const [deleteDeps, setDeleteDeps] = useState<any | null>(null);
  const [deleteBusy, setDeleteBusy] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);

  const loadDetail = useCallback(async () => {
    if (!datasetId) return;
    setError(null);
    try {
      const res = await api<any>(`/datasets/${datasetId}`);
      setDataset(res.dataset);
      setVersions(res.dataset.versions || []);
      setEditName(res.dataset.name);
      setEditLicense(res.dataset.license_note || "");
      setVersionId((prev) => {
        const fromQuery = searchParams.get("version_id");
        if (fromQuery && (res.dataset.versions || []).some((v: any) => v.id === fromQuery)) return fromQuery;
        if (prev && (res.dataset.versions || []).some((v: any) => v.id === prev)) return prev;
        return res.dataset.current_version_id;
      });
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoading(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [datasetId]);

  useEffect(() => {
    loadDetail();
  }, [loadDetail]);

  useEffect(() => {
    // Show the one-time notice from navigation state (for example after cleaning),
    // then clear it from history so a reload does not show it again.
    if ((location.state as any)?.notice) {
      navigate(location.pathname + location.search, { replace: true, state: null });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!datasetId || !versionId) return;
    let active = true;
    setAnalysisLoading(true);
    setOffset(0);
    (async () => {
      try {
        const res = await api<any>(`/datasets/${datasetId}/analysis?version_id=${encodeURIComponent(versionId)}`);
        if (active) {
          setAnalysis(res);
          const keys = Object.keys(res.profile?.class_balance || {});
          setBalCol((prev) => (prev && keys.includes(prev) ? prev : keys[0] || ""));
          const cat = (res.profile?.columns || []).find((c: any) => Array.isArray(c.top_values) && c.top_values.length > 1);
          setTopCol((prev) => (prev && (res.profile?.columns || []).some((c: any) => c.name === prev) ? prev : cat?.name || ""));
          if (!searchParams.get("version_id")) {
            // keep url clean unless a non-current version is selected
          }
        }
      } catch (err) {
        if (active) setError(errorMessage(err));
      } finally {
        if (active) setAnalysisLoading(false);
      }
    })();
    return () => {
      active = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [datasetId, versionId]);

  useEffect(() => {
    if (!datasetId || !versionId || tab !== "preview") return;
    let active = true;
    setPreviewLoading(true);
    (async () => {
      try {
        const res = await api<any>(`/datasets/${datasetId}/preview?version_id=${encodeURIComponent(versionId)}&limit=${pageSize}&offset=${offset}`);
        if (active) setPreview(res);
      } catch (err) {
        if (active) setError(errorMessage(err));
      } finally {
        if (active) setPreviewLoading(false);
      }
    })();
    return () => {
      active = false;
    };
  }, [datasetId, versionId, offset, tab]);

  const onVersionChange = (id: string) => {
    setVersionId(id);
    setOffset(0);
    setPreview(null);
    const current = dataset?.current_version_id;
    if (id === current) setSearchParams({});
    else setSearchParams({ version_id: id });
  };

  const saveRename = async (e: FormEvent) => {
    e.preventDefault();
    setRenameError(null);
    setRenameBusy(true);
    try {
      await api(`/datasets/${datasetId}`, { method: "PATCH", body: { name: editName.trim(), license_note: editLicense.trim() } });
      setRenameOpen(false);
      await loadDetail();
    } catch (err) {
      setRenameError(errorMessage(err));
    } finally {
      setRenameBusy(false);
    }
  };

  const doDelete = async (mode?: string) => {
    setDeleteError(null);
    setDeleteBusy(true);
    try {
      await api(`/datasets/${datasetId}${mode ? `?mode=${mode}` : ""}`, { method: "DELETE" });
      navigate("/datasets");
    } catch (err) {
      if (err instanceof ApiError && err.status === 409 && err.details?.options) {
        setDeleteDeps(err.details);
      } else {
        setDeleteError(errorMessage(err));
      }
    } finally {
      setDeleteBusy(false);
    }
  };

  const profile = analysis?.profile;
  const quality = analysis?.quality;
  const columns: any[] = profile?.columns || [];
  const selectedVersion = versions.find((v) => v.id === versionId);
  const isCurrent = dataset?.current_version_id === versionId;

  const missingCols = useMemo(() => columns.filter((c) => (c.missing_count || 0) > 0).sort((a, b) => b.missing_count - a.missing_count), [columns]);
  const corr = profile?.correlations;
  const topValuesCol = columns.find((c) => c.name === topCol);

  if (loading) return <LoadingBlock label="Loading dataset…" />;
  if (error && !dataset) return <Alert tone="danger">{error}</Alert>;
  if (!dataset) return <EmptyState title="Dataset not found" />;

  const previewTotal = preview?.total ?? 0;
  const previewCols: any[] = preview?.columns || [];

  return (
    <div>
      <PageHeader
        title={dataset.name}
        description={
          <span className="flex flex-wrap items-center gap-1.5">
            <span>{dataset.original_filename}</span>
            <span>·</span>
            <Badge tone="slate">{selectedVersion ? `v${selectedVersion.version_no}` : "version"}</Badge>
            {isCurrent ? <Badge tone="green">Current</Badge> : <Badge tone="amber">Older version</Badge>}
            {dataset.license_note && <span>· {dataset.license_note}</span>}
          </span>
        }
        actions={
          <>
            <Link to="/datasets" className="rounded-lg border border-slate-300 px-3 py-2 text-sm font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800">All datasets</Link>
            <Button variant="secondary" onClick={() => setRenameOpen(true)}>Rename / note</Button>
            <Link to={`/datasets/${dataset.id}/clean`} className="rounded-lg border border-slate-300 px-3 py-2 text-sm font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800">Clean data</Link>
            <Link to={`/datasets/${dataset.id}/train?version_id=${versionId}`} className="rounded-lg bg-brand-600 px-3 py-2 text-sm font-medium text-white hover:bg-brand-700">Create training job</Link>
            <Button variant="danger" onClick={() => { setDeleteError(null); setDeleteDeps(null); setDeleteOpen(true); }}>Delete</Button>
          </>
        }
      />

      {notice && <Alert tone="success" className="mb-4">{notice}</Alert>}
      {error && <Alert tone="danger" className="mb-4">{error}</Alert>}

      <div className="mb-4 flex flex-wrap items-center gap-3">
        <label htmlFor="version-select" className="text-sm font-medium text-slate-700 dark:text-slate-300">Version</label>
        <select id="version-select" className="input max-w-xs" value={versionId} onChange={(e) => onVersionChange(e.target.value)}>
          {versions.map((v) => (
            <option key={v.id} value={v.id}>
              v{v.version_no} · {v.rows} rows × {v.columns} cols{v.id === dataset.current_version_id ? " (current)" : ""}
            </option>
          ))}
        </select>
        {analysisLoading && <span className="text-xs text-slate-500">Loading analysis…</span>}
      </div>

      <Tabs
        tabs={[
          { id: "overview", label: "Overview" },
          { id: "columns", label: `Columns (${columns.length})` },
          { id: "preview", label: "Data preview" },
          { id: "charts", label: "Charts" },
          { id: "versions", label: `Versions (${versions.length})` },
        ]}
        active={tab}
        onChange={setTab}
      />

      <div className="mt-5 space-y-5">
        {analysisLoading && !analysis && <LoadingBlock />}

        {tab === "overview" && analysis && (
          <>
            {profile?.ingestion?.warnings?.length > 0 && (
              <Alert tone="warning" title="Ingestion notes">
                <ul className="list-disc pl-5 text-xs">{profile.ingestion.warnings.map((w: string, i: number) => <li key={i}>{w}</li>)}</ul>
              </Alert>
            )}
            {profile?.sensitive_columns?.length > 0 && (
              <Alert tone="warning" title="Potentially sensitive columns detected">
                {profile.sensitive_columns.map((c: any) => `${c.display_name} (${(c.reasons || []).join("; ")})`).join(" · ")}. These columns are excluded from training by default.
              </Alert>
            )}
            <div className="grid gap-5 lg:grid-cols-3">
              <Card title="Quality score" subtitle="Heuristic from the checks below">
                <div className="flex items-center gap-4">
                  <div className={`flex h-16 w-16 items-center justify-center rounded-full text-xl font-bold ${quality.score >= 85 ? "bg-emerald-100 text-emerald-700 dark:bg-emerald-500/15 dark:text-emerald-300" : quality.score >= 70 ? "bg-amber-100 text-amber-800 dark:bg-amber-500/15 dark:text-amber-300" : "bg-rose-100 text-rose-700 dark:bg-rose-500/15 dark:text-rose-300"}`}>
                    {quality.score}
                  </div>
                  <div>
                    <div className="text-sm font-medium">Grade {quality.grade}</div>
                    <div className="text-xs text-slate-500 dark:text-slate-400">out of 100</div>
                  </div>
                </div>
                <ul className="mt-4 space-y-2">
                  {(quality.items || []).map((item: any, i: number) => (
                    <li key={i} className="flex items-start gap-2 text-sm">
                      <Badge tone={item.status === "good" ? "green" : item.status === "warn" ? "amber" : item.status === "bad" ? "red" : "blue"}>{item.status === "good" ? "✓" : item.status === "warn" ? "!" : item.status === "bad" ? "✕" : "i"}</Badge>
                      <div>
                        <div className="font-medium text-slate-800 dark:text-slate-200">{item.check}{item.deduction > 0 ? ` (−${fmtMetric(item.deduction, 1)} points)` : ""}</div>
                        <div className="text-xs text-slate-500 dark:text-slate-400">{item.detail}</div>
                      </div>
                    </li>
                  ))}
                </ul>
              </Card>
              <Card title="Dataset overview" className="lg:col-span-2">
                <KeyValue
                  items={[
                    ["Rows", (profile.overview.rows ?? 0).toLocaleString()],
                    ["Columns", profile.overview.columns],
                    ["Missing cells", `${(profile.overview.missing_cells ?? 0).toLocaleString()} (${fmtPctRaw(profile.overview.missing_pct)}%)`],
                    ["Duplicate rows", profile.overview.duplicate_rows],
                    ["Duplicate columns", (profile.overview.duplicate_columns || []).join(", ") || "None"],
                    ["Formula-like cells", `${profile.overview.formula_cells ?? 0}${profile.overview.formula_columns?.length ? ` (${profile.overview.formula_columns.join(", ")})` : ""}`],
                    ["Numeric columns", profile.overview.numeric_columns],
                    ["Categorical columns", profile.overview.categorical_columns],
                    ["Datetime columns", profile.overview.datetime_columns],
                    ["File size", fmtBytes(profile.overview.size_bytes)],
                    ["Encoding", profile.overview.encoding || "—"],
                    ["Delimiter", profile.overview.delimiter ? JSON.stringify(profile.overview.delimiter) : "—"],
                    ["Sheet", profile.overview.sheet_name ? `${profile.overview.sheet_name}${profile.overview.sheet_names?.length ? ` (of ${profile.overview.sheet_names.length} sheets)` : ""}` : "—"],
                    ["Content SHA-256", <span key="sha" className="break-all font-mono text-xs">{profile.overview.content_sha256 || "—"}</span>],
                    ["Created", fmtDate(analysis.version.created_at)],
                  ]}
                />
              </Card>
            </div>
          </>
        )}

        {tab === "columns" && analysis && (
          <Card title="Column profiles" subtitle="Types are inferred; statistics are computed for this version only." bodyClassName="p-0">
            <DataTable
              columns={["Column", "Type", "Missing", "Distinct", "Statistics / top values", "Flags"]}
              rows={columns.map((c) => [
                <div key="n">
                  <div className="font-medium text-slate-800 dark:text-slate-100">{c.display_name}</div>
                  <div className="font-mono text-xs text-slate-500 dark:text-slate-400">{c.name}</div>
                </div>,
                <Badge key="t" tone={dtypeTone(c.dtype)}>{c.dtype}</Badge>,
                <span key="m">{c.missing_count ?? 0} ({fmtPctRaw(c.missing_pct)}%)</span>,
                c.distinct_count ?? "—",
                <div key="s" className="space-y-1 text-xs">
                  {c.stats && <div>{statsSummary(c)}</div>}
                  {Array.isArray(c.top_values) && c.top_values.length > 0 && (
                    <div className="flex flex-wrap gap-1">
                      {c.top_values.slice(0, 6).map((tv: any, i: number) => (
                        <span key={i} className="rounded bg-slate-100 px-1.5 py-0.5 text-slate-600 dark:bg-slate-800 dark:text-slate-300">{tv.value || "(empty)"} × {tv.count}</span>
                      ))}
                    </div>
                  )}
                  {c.min && c.max && c.dtype === "datetime" && <div>range {c.min} → {c.max} ({c.invalid_dates || 0} invalid)</div>}
                </div>,
                <div key="f" className="flex flex-wrap gap-1">
                  {c.sensitive && <Badge tone="red" className="cursor-help">Sensitive</Badge>}
                  {c.nullable === false && <Badge tone="slate">No missing</Badge>}
                  {c.datetime_ambiguous && <Badge tone="amber">Date order assumed</Badge>}
                  {(c.warnings || []).map((w: string, i: number) => <Badge key={i} tone="amber">{w}</Badge>)}
                </div>,
              ])}
            />
          </Card>
        )}

        {tab === "preview" && (
          <Card
            title="Data preview"
            subtitle={preview ? `Rows ${offset + 1}–${Math.min(offset + pageSize, previewTotal)} of ${previewTotal.toLocaleString()}` : undefined}
            actions={
              <>
                <Button variant="secondary" size="sm" disabled={offset === 0 || previewLoading} onClick={() => setOffset(Math.max(0, offset - pageSize))}>Previous</Button>
                <Button variant="secondary" size="sm" disabled={offset + pageSize >= previewTotal || previewLoading} onClick={() => setOffset(offset + pageSize)}>Next</Button>
              </>
            }
            bodyClassName="p-0"
          >
            {previewLoading && !preview ? (
              <LoadingBlock />
            ) : (
              <>
                <div className="border-b border-slate-200 px-5 py-3 dark:border-slate-800">
                  <label htmlFor="preview-version" className="mb-1 block text-xs font-medium text-slate-500 dark:text-slate-400">Preview version</label>
                  <select id="preview-version" className="input max-w-xs" value={versionId} onChange={(e) => onVersionChange(e.target.value)}>
                    {versions.map((v) => <option key={v.id} value={v.id}>v{v.version_no}{v.id === dataset.current_version_id ? " (current)" : ""}</option>)}
                  </select>
                </div>
                <div className="max-h-[65vh] overflow-auto">
                  <table className="table-base">
                    <thead className="sticky top-0 z-10 bg-slate-50 dark:bg-slate-900">
                      <tr>
                        <th>#</th>
                        {previewCols.map((c) => (
                          <th key={c.name} title={`${c.name} · ${c.dtype}`}>
                            <div>{c.display_name || c.name}</div>
                            <div className="font-mono text-[10px] font-normal normal-case tracking-normal text-slate-400">{c.dtype}</div>
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {(preview?.rows || []).length === 0 ? (
                        <tr><td colSpan={previewCols.length + 1} className="py-6 text-center text-slate-500">No rows.</td></tr>
                      ) : (
                        (preview?.rows || []).map((row: any[], i: number) => (
                          <tr key={i}>
                            <td className="text-xs text-slate-400">{offset + i + 1}</td>
                            {row.map((cell, j) => (
                              <td key={j} className="max-w-[320px] truncate whitespace-nowrap" title={cell === null ? "" : String(cell)}>
                                {cell === null || cell === undefined || cell === "" ? <span className="text-slate-400">—</span> : String(cell)}
                              </td>
                            ))}
                          </tr>
                        ))
                      )}
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </Card>
        )}

        {tab === "charts" && analysis && (
          <div className="grid gap-5 lg:grid-cols-2">
            <Card title="Missing values by column" subtitle="Count of empty cells per column">
              {missingCols.length === 0 ? (
                <p className="text-sm text-slate-500 dark:text-slate-400">No missing values were found in this version.</p>
              ) : (
                <PlotlyChart
                  ariaLabel="Missing values by column"
                  data={[{
                    type: "bar",
                    orientation: "h",
                    x: missingCols.map((c) => c.missing_count),
                    y: missingCols.map((c) => c.display_name),
                    marker: { color: "#f59e0b" },
                    hovertemplate: "%{y}: %{x} missing<extra></extra>",
                  }]}
                  layout={{ margin: { l: 120, r: 20, t: 10, b: 40 }, yaxis: { autorange: "reversed", type: "category", automargin: true }, xaxis: { title: { text: "Missing cells" } } }}
                  table={{ columns: ["Column", "Missing"], rows: missingCols.map((c) => [c.display_name, c.missing_count]) }}
                />
              )}
            </Card>

            <Card title="Class balance" subtitle="Counts of the most common values for one column">
              {Object.keys(profile.class_balance || {}).length === 0 ? (
                <p className="text-sm text-slate-500 dark:text-slate-400">No categorical column with 2–50 classes was found.</p>
              ) : (
                <>
                  <label htmlFor="bal-col" className="label">Column</label>
                  <select id="bal-col" className="input mb-3 max-w-xs" value={balCol} onChange={(e) => setBalCol(e.target.value)}>
                    {Object.keys(profile.class_balance).map((k) => <option key={k} value={k}>{k}</option>)}
                  </select>
                  {balCol && profile.class_balance[balCol] && (
                    <>
                      <div className="mb-2 text-xs text-slate-500 dark:text-slate-400">
                        {profile.class_balance[balCol].n_classes} classes · minority {profile.class_balance[balCol].minority_count} rows ({fmtPctRaw(profile.class_balance[balCol].minority_pct)}%){profile.class_balance[balCol].imbalanced ? " · imbalanced" : ""}
                      </div>
                      <PlotlyChart
                        ariaLabel={`Class balance for ${balCol}`}
                        data={[{
                          type: "bar",
                          x: profile.class_balance[balCol].counts.map((c: any) => c.value),
                          y: profile.class_balance[balCol].counts.map((c: any) => c.count),
                          marker: { color: "#3b66f6" },
                          hovertemplate: "%{x}: %{y} rows<extra></extra>",
                        }]}
                        layout={{ xaxis: { title: { text: balCol }, type: "category" }, yaxis: { title: { text: "Rows" } } }}
                        table={{ columns: ["Value", "Count", "Share"], rows: profile.class_balance[balCol].counts.map((c: any) => [c.value, c.count, `${c.pct}%`]) }}
                      />
                    </>
                  )}
                </>
              )}
            </Card>

            <Card title="Top values" subtitle="Most frequent values of one column">
              {!topValuesCol ? (
                <p className="text-sm text-slate-500 dark:text-slate-400">No column with repeated values was found.</p>
              ) : (
                <>
                  <label htmlFor="top-col" className="label">Column</label>
                  <select id="top-col" className="input mb-3 max-w-xs" value={topCol} onChange={(e) => setTopCol(e.target.value)}>
                    {columns.filter((c) => Array.isArray(c.top_values) && c.top_values.length > 0).map((c) => <option key={c.name} value={c.name}>{c.display_name}</option>)}
                  </select>
                  <PlotlyChart
                    ariaLabel={`Top values for ${topValuesCol.display_name}`}
                    data={[{
                      type: "bar",
                      orientation: "h",
                      x: topValuesCol.top_values.slice(0, 10).map((t: any) => t.count),
                      y: topValuesCol.top_values.slice(0, 10).map((t: any) => t.value || "(empty)"),
                      marker: { color: "#8b5cf6" },
                      hovertemplate: "%{y}: %{x} rows<extra></extra>",
                    }]}
                    layout={{ margin: { l: 120, r: 20, t: 10, b: 40 }, yaxis: { autorange: "reversed", type: "category", automargin: true }, xaxis: { title: { text: "Rows" } } }}
                    table={{ columns: ["Value", "Count", "Share"], rows: topValuesCol.top_values.slice(0, 10).map((t: any) => [t.value || "(empty)", t.count, `${t.pct}%`]) }}
                  />
                </>
              )}
            </Card>

            <Card title="Correlation heatmap" subtitle="Pearson correlation between numeric columns">
              {!corr || (corr.columns || []).length < 2 ? (
                <p className="text-sm text-slate-500 dark:text-slate-400">At least two numeric columns are needed for a correlation heatmap.</p>
              ) : (
                <PlotlyChart
                  ariaLabel="Correlation heatmap"
                  height={Math.max(320, 70 + 38 * corr.columns.length)}
                  data={[{
                    type: "heatmap",
                    z: corr.matrix,
                    x: corr.columns,
                    y: corr.columns,
                    zmin: -1,
                    zmax: 1,
                    colorscale: [[0, "#2563eb"], [0.5, "#f8fafc"], [1, "#dc2626"]],
                    hovertemplate: "%{y} vs %{x}: %{z}<extra></extra>",
                    colorbar: { thickness: 12 },
                  }]}
                  layout={{ margin: { l: 110, r: 20, t: 10, b: 90 } }}
                  table={{
                    columns: ["Column", ...corr.columns],
                    rows: corr.columns.map((c: string, i: number) => [c, ...corr.matrix[i].map((v: any) => (v === null ? "—" : fmtMetric(v, 3)))]),
                  }}
                />
              )}
            </Card>
          </div>
        )}

        {tab === "versions" && (
          <div className="space-y-4">
            {versions.slice().reverse().map((v) => (
              <Card
                key={v.id}
                title={`Version ${v.version_no}`}
                subtitle={`${v.rows.toLocaleString()} rows × ${v.columns} columns · created ${fmtDate(v.created_at)}${v.parent_version_id ? ` · derived from ${versions.find((x) => x.id === v.parent_version_id)?.version_no ? `v${versions.find((x) => x.id === v.parent_version_id)?.version_no}` : "an earlier version"}` : " · original upload"}`}
                actions={
                  <>
                    {v.id === dataset.current_version_id && <Badge tone="green">Current</Badge>}
                    {v.id !== versionId && <Button size="sm" variant="secondary" onClick={() => { onVersionChange(v.id); setTab("overview"); }}>View this version</Button>}
                  </>
                }
              >
                {(v.transform_log || []).length === 0 ? (
                  <p className="text-sm text-slate-500 dark:text-slate-400">No cleaning actions were applied to this version.</p>
                ) : (
                  <DataTable
                    dense
                    columns={["#", "Action", "Result", "When"]}
                    rows={v.transform_log.map((entry: any, i: number) => [
                      i + 1,
                      <span key="a" className="font-mono">{entry.action}</span>,
                      entry.note || JSON.stringify(entry.params || {}),
                      fmtDate(entry.at),
                    ])}
                  />
                )}
                <p className="mt-3 text-xs text-slate-500 dark:text-slate-400">
                  {v.rows.toLocaleString()} rows · {fmtBytes(v.size_bytes)} · encoding {v.encoding || "—"} · SHA-256 <span className="break-all font-mono">{v.content_sha256}</span>
                </p>
              </Card>
            ))}
          </div>
        )}
      </div>

      <Modal
        open={renameOpen}
        title="Rename dataset"
        onClose={() => setRenameOpen(false)}
        footer={
          <>
            <Button variant="secondary" onClick={() => setRenameOpen(false)}>Cancel</Button>
            <Button loading={renameBusy} onClick={(e) => saveRename(e as any)}>Save</Button>
          </>
        }
      >
        <form onSubmit={saveRename} className="space-y-4">
          {renameError && <Alert tone="danger">{renameError}</Alert>}
          <div>
            <label htmlFor="rn-name" className="label">Display name</label>
            <input id="rn-name" className="input" required maxLength={200} value={editName} onChange={(e) => setEditName(e.target.value)} />
          </div>
          <div>
            <label htmlFor="rn-license" className="label">License / source note</label>
            <input id="rn-license" className="input" maxLength={500} value={editLicense} onChange={(e) => setEditLicense(e.target.value)} />
          </div>
        </form>
      </Modal>

      <Modal
        open={deleteOpen}
        title={deleteDeps ? "This dataset has dependent items" : `Delete “${dataset.name}”?`}
        onClose={() => { if (!deleteBusy) { setDeleteOpen(false); setDeleteDeps(null); } }}
        footer={
          deleteDeps ? (
            <>
              <Button variant="secondary" disabled={deleteBusy} onClick={() => { setDeleteOpen(false); setDeleteDeps(null); }}>Cancel</Button>
              <Button variant="secondary" loading={deleteBusy} onClick={() => doDelete("keep_models")}>Delete dataset, keep models</Button>
              <Button variant="danger" loading={deleteBusy} onClick={() => doDelete("delete_all")}>Delete everything</Button>
            </>
          ) : (
            <>
              <Button variant="secondary" disabled={deleteBusy} onClick={() => setDeleteOpen(false)}>Cancel</Button>
              <Button variant="danger" loading={deleteBusy} onClick={() => doDelete()}>Delete dataset</Button>
            </>
          )
        }
      >
        {deleteError && <Alert tone="danger" className="mb-3">{deleteError}</Alert>}
        {deleteDeps ? (
          <div className="space-y-3 text-sm">
            <p>Deleting this dataset affects other resources:</p>
            <ul className="list-disc pl-5">
              <li>{deleteDeps.dependencies.training_jobs} training job(s)</li>
              <li>{deleteDeps.dependencies.models} model(s)</li>
              <li>{deleteDeps.dependencies.predictions} prediction(s)</li>
              <li>{deleteDeps.dependencies.reports} report(s)</li>
            </ul>
            <div className="rounded-lg border border-slate-200 p-3 text-xs dark:border-slate-800">
              <p><strong>Delete everything:</strong> removes the dataset and all dependent jobs, models, predictions and reports.</p>
              <p className="mt-1"><strong>Delete dataset, keep models:</strong> models keep working, but the source dataset is marked as deleted. Stored files still count toward your quota.</p>
            </div>
          </div>
        ) : (
          <p className="text-sm text-slate-600 dark:text-slate-300">This removes all versions, profiles and files of this dataset. If dependent models exist, you will be asked how to handle them.</p>
        )}
      </Modal>
    </div>
  );
}
