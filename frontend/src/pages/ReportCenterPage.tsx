import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { Alert, Badge, Button, Card, EmptyState, LoadingBlock, PageHeader } from "../components/ui";
import { DataTable } from "../components/DataTable";
import { useAuth } from "../context/AuthContext";
import { api, downloadFile, errorMessage } from "../services/api";
import { fmtBytes, fmtDate, statusTone } from "../utils/format";

const FORMAT_LABEL: Record<string, string> = { pdf: "PDF", xlsx: "Excel", csv: "CSV" };

export default function ReportCenterPage() {
  const { user } = useAuth();
  const [models, setModels] = useState<any[]>([]);
  const [reports, setReports] = useState<any[]>([]);
  const [cursor, setCursor] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [modelId, setModelId] = useState("");
  const [format, setFormat] = useState<"pdf" | "xlsx" | "csv">("pdf");
  const [narrativeMode, setNarrativeMode] = useState<"template" | "llm">("template");
  const [includePredictions, setIncludePredictions] = useState(true);
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [deleteBusyId, setDeleteBusyId] = useState<string | null>(null);
  const pollRef = useRef<number | null>(null);
  const lastCreatedRef = useRef<string | null>(null);

  const loadReports = useCallback(async (nextCursor?: string | null) => {
    if (nextCursor) setLoadingMore(true);
    else setLoading(true);
    try {
      const res = await api<any>(`/reports?limit=20${nextCursor ? `&cursor=${encodeURIComponent(nextCursor)}` : ""}`);
      const items = res.items || [];
      setReports((prev) => (nextCursor ? [...prev, ...items] : items));
      setCursor(res.next_cursor || null);
      setError(null);
      return items as any[];
    } catch (err) {
      setError(errorMessage(err));
      return [] as any[];
    } finally {
      setLoading(false);
      setLoadingMore(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const res = await api<any>("/models?limit=100");
        if (!active) return;
        setModels(res.items || []);
        if ((res.items || []).length > 0) setModelId(res.items[0].id);
      } catch (err) {
        if (active) setCreateError(errorMessage(err));
      }
    })();
    loadReports();
    return () => {
      active = false;
      if (pollRef.current) window.clearTimeout(pollRef.current);
    };
  }, [loadReports]);

  // Poll while any report is still being generated.
  useEffect(() => {
    const pending = reports.some((r) => r.status === "queued" || r.status === "running");
    if (pollRef.current) {
      window.clearTimeout(pollRef.current);
      pollRef.current = null;
    }
    if (pending) {
      pollRef.current = window.setTimeout(() => loadReports(), 850);
    }
    return () => {
      if (pollRef.current) window.clearTimeout(pollRef.current);
    };
  }, [reports, loadReports]);

  // Replace the "requested" notice once the new report finishes.
  useEffect(() => {
    const id = lastCreatedRef.current;
    if (!id) return;
    const created = reports.find((r) => r.id === id);
    if (!created) return;
    if (created.status === "succeeded") {
      setNotice(`Report is ready (${FORMAT_LABEL[created.format] || created.format}). Download it below.`);
      lastCreatedRef.current = null;
    } else if (created.status === "failed") {
      setNotice(null);
      lastCreatedRef.current = null;
    }
  }, [reports]);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setCreateError(null);
    setNotice(null);
    if (!modelId) {
      setCreateError("Choose a model first.");
      return;
    }
    setCreating(true);
    try {
      const res = await api<any>("/reports", { method: "POST", body: { model_id: modelId, format, narrative_mode: narrativeMode, include_predictions: includePredictions } });
      lastCreatedRef.current = res.report?.id || null;
      const items = await loadReports();
      const fresh = items.find((r: any) => r.id === res.report?.id);
      if ((fresh?.status || res.report?.status) === "succeeded") {
        setNotice(`Report is ready (${FORMAT_LABEL[format]}). Download it below.`);
        lastCreatedRef.current = null;
      } else {
        setNotice(`Report requested (${FORMAT_LABEL[format]}). It is generated in the background and appears below when ready.`);
      }
    } catch (err) {
      setCreateError(errorMessage(err));
    } finally {
      setCreating(false);
    }
  };

  const download = async (r: any) => {
    setActionError(null);
    try {
      await downloadFile(`/reports/${r.id}/download`, r.filename || `predictiq_report.${r.format}`);
    } catch (err) {
      setActionError(errorMessage(err));
    }
  };

  const remove = async (r: any) => {
    setActionError(null);
    setDeleteBusyId(r.id);
    try {
      await api(`/reports/${r.id}`, { method: "DELETE" });
      await loadReports();
    } catch (err) {
      setActionError(errorMessage(err));
    } finally {
      setDeleteBusyId(null);
    }
  };

  const modelName = (id: string) => models.find((m) => m.id === id)?.name || `Model ${id.slice(0, 8)}…`;
  const llmOptIn = Boolean(user?.settings?.llm_assisted);

  return (
    <div>
      <PageHeader
        title="Report Center"
        description="Generate PDF, Excel and CSV reports from stored model results. Reports only include stored numbers and never invent metrics."
        actions={<Link to="/models" className="rounded-lg border border-slate-300 px-3 py-2 text-sm font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800">Models</Link>}
      />

      <Card title="Create a report">
        {models.length === 0 && !createError ? (
          <EmptyState title="No models available" description="Reports are built for a trained model. Train a model first." action={<Link to="/datasets" className="rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-white hover:bg-brand-700">Go to datasets</Link>} />
        ) : (
          <form onSubmit={submit} className="grid gap-4 md:grid-cols-4">
            <div className="md:col-span-2">
              <label htmlFor="rp-model" className="label">Model</label>
              <select id="rp-model" className="input" value={modelId} onChange={(e) => setModelId(e.target.value)}>
                {models.map((m) => (
                  <option key={m.id} value={m.id}>{m.name} · {m.target_column} · test {m.primary_metric} {m.test_primary_value != null ? Number(m.test_primary_value).toFixed(3) : "—"}</option>
                ))}
              </select>
            </div>
            <div>
              <label htmlFor="rp-format" className="label">Format</label>
              <select id="rp-format" className="input" value={format} onChange={(e) => setFormat(e.target.value as any)}>
                <option value="pdf">PDF (summary, charts, tables)</option>
                <option value="xlsx">Excel (metrics, comparison, predictions, schema, log)</option>
                <option value="csv">CSV (prediction history export)</option>
              </select>
            </div>
            <div>
              <span className="label">Summary mode</span>
              <div className="space-y-1.5 rounded-lg border border-slate-200 p-2.5 text-sm dark:border-slate-800">
                <label className="flex items-center gap-2">
                  <input type="radio" name="rp-narr" checked={narrativeMode === "template"} onChange={() => setNarrativeMode("template")} />
                  <span>Deterministic template <span className="text-xs text-slate-500">(default)</span></span>
                </label>
                <label className="flex items-center gap-2">
                  <input type="radio" name="rp-narr" checked={narrativeMode === "llm"} onChange={() => setNarrativeMode("llm")} />
                  <span>AI-assisted draft</span>
                </label>
              </div>
            </div>
            <div className="md:col-span-4">
              {narrativeMode === "llm" && (
                <Alert tone="info" className="mb-3">
                  {llmOptIn
                    ? "AI-assisted text uses only structured facts from the stored results. Every number is checked against the facts; if the check fails or no provider is configured, the deterministic template is used and the report notes it."
                    : "AI-assisted summaries are disabled in your Settings, so the deterministic template will be used. You can opt in under Settings → Preferences."}
                </Alert>
              )}
              <label className="mb-3 flex items-center gap-2 text-sm">
                <input type="checkbox" checked={includePredictions} onChange={(e) => setIncludePredictions(e.target.checked)} />
                Include recent prediction history in the report
              </label>
              {createError && <Alert tone="danger" className="mb-3">{createError}</Alert>}
              {notice && <Alert tone="success" className="mb-3">{notice}</Alert>}
              <Button type="submit" loading={creating}>Generate report</Button>
            </div>
          </form>
        )}
      </Card>

      <div className="mt-6">
        <Card title="Your reports" bodyClassName="p-0">
          {actionError && <div className="p-4"><Alert tone="danger">{actionError}</Alert></div>}
          {loading && reports.length === 0 ? (
            <LoadingBlock />
          ) : error ? (
            <div className="p-4"><Alert tone="danger">{error}</Alert></div>
          ) : reports.length === 0 ? (
            <div className="p-5"><EmptyState title="No reports yet" description="Choose a model and format above to create the first report." /></div>
          ) : (
            <>
              <DataTable
                columns={["Report", "Model", "Format", "Status", "Summary mode", "Size", "Created", "Actions"]}
                rows={reports.map((r) => [
                  <div key="n">
                    <div className="font-medium">{r.filename || `${FORMAT_LABEL[r.format] || r.format} report`}</div>
                    <div className="text-xs text-slate-500">template {r.template_version || "—"} · {r.include_predictions ? "with predictions" : "no predictions"}</div>
                  </div>,
                  modelName(r.model_id),
                  <Badge key="f" tone={r.format === "pdf" ? "red" : r.format === "xlsx" ? "green" : "blue"}>{FORMAT_LABEL[r.format] || r.format}</Badge>,
                  <div key="s">
                    <Badge tone={statusTone(r.status)}>{r.status}</Badge>
                    {r.status === "failed" && r.error_message && <div className="mt-1 max-w-[220px] text-xs text-rose-600 dark:text-rose-300">{r.error_message}</div>}
                  </div>,
                  r.narrative_mode === "llm" ? "AI-assisted requested" : "Template",
                  r.size_bytes ? fmtBytes(r.size_bytes) : "—",
                  fmtDate(r.created_at),
                  <div key="a" className="flex flex-wrap gap-1.5">
                    <Button size="sm" disabled={!r.download_available} onClick={() => download(r)}>Download</Button>
                    <Button size="sm" variant="danger" loading={deleteBusyId === r.id} onClick={() => remove(r)}>Delete</Button>
                  </div>,
                ])}
              />
              {cursor && (
                <div className="flex justify-center border-t border-slate-200 p-4 dark:border-slate-800">
                  <Button variant="secondary" loading={loadingMore} onClick={() => loadReports(cursor)}>Load more</Button>
                </div>
              )}
            </>
          )}
        </Card>
      </div>
    </div>
  );
}
