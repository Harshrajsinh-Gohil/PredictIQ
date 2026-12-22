import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { LocalExplanationChart } from "../components/EvaluationCharts";
import { DataTable } from "../components/DataTable";
import { Alert, Badge, Button, Card, EmptyState, LoadingBlock, Modal, PageHeader, Tabs } from "../components/ui";
import { api, downloadFile, errorMessage } from "../services/api";
import { fmtDate, fmtMetric, fmtNum, fmtVal, statusTone } from "../utils/format";

export default function PredictionHistoryPage() {
  const [kind, setKind] = useState<"all" | "single" | "batch">("all");
  const [items, setItems] = useState<any[]>([]);
  const [cursor, setCursor] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [detail, setDetail] = useState<any | null>(null);
  const [local, setLocal] = useState<any | null>(null);
  const [localBusy, setLocalBusy] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);
  const [deleteBusy, setDeleteBusy] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);

  const load = useCallback(async (nextCursor?: string | null) => {
    if (nextCursor) setLoadingMore(true);
    else setLoading(true);
    setError(null);
    try {
      const params = new URLSearchParams({ limit: "20" });
      if (nextCursor) params.set("cursor", nextCursor);
      if (kind !== "all") params.set("kind", kind);
      const res = await api<any>(`/predictions/history?${params.toString()}`);
      setItems((prev) => (nextCursor ? [...prev, ...(res.items || [])] : res.items || []));
      setCursor(res.next_cursor || null);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoading(false);
      setLoadingMore(false);
    }
  }, [kind]);

  useEffect(() => {
    setItems([]);
    setCursor(null);
    load();
  }, [load]);

  const openSingle = async (item: any) => {
    setActionError(null);
    setLocal(null);
    setLocalError(null);
    setDetail({ ...item, _kind: "single" });
  };

  const explainSaved = async (item: any) => {
    setLocalBusy(true);
    setLocalError(null);
    try {
      const res = await api<any>(`/models/${item.model_id}/explain/local`, { method: "POST", body: { input: item.input || {} } });
      setLocal(res);
    } catch (err) {
      setLocalError(errorMessage(err));
    } finally {
      setLocalBusy(false);
    }
  };

  const deleteItem = async (id: string) => {
    setDeleteBusy(true);
    setActionError(null);
    try {
      await api(`/predictions/${id}`, { method: "DELETE" });
      setDetail(null);
      await load();
    } catch (err) {
      setActionError(errorMessage(err));
    } finally {
      setDeleteBusy(false);
    }
  };

  const summaryCell = (it: any) => {
    if (it.kind === "single") {
      const out = it.output || {};
      if (out.type === "regression") {
        return (
          <span>
            {fmtNum(out.prediction, 4)}
            {Array.isArray(out.prediction_interval) && <span className="text-xs text-slate-500"> · interval [{fmtNum(out.prediction_interval[0], 3)}, {fmtNum(out.prediction_interval[1], 3)}]</span>}
          </span>
        );
      }
      return <span>{String(out.prediction)} <span className="text-xs text-slate-500">· p {fmtMetric(out.model_estimated_probability, 3)}</span></span>;
    }
    const s = it.summary || {};
    return <span>{s.rows_predicted ?? it.processed_rows ?? 0} / {s.rows ?? it.row_count ?? 0} rows predicted</span>;
  };

  return (
    <div>
      <PageHeader
        title="Prediction History"
        description="Every single prediction and batch scoring run is saved here. Delete any entry you no longer need."
        actions={
          <>
            <Link to="/models" className="rounded-lg border border-slate-300 px-3 py-2 text-sm font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800">Models</Link>
            <Link to="/assistant" className="rounded-lg bg-brand-600 px-3 py-2 text-sm font-medium text-white hover:bg-brand-700">Ask the assistant</Link>
          </>
        }
      />

      <Tabs tabs={[{ id: "all", label: "All" }, { id: "single", label: "Single" }, { id: "batch", label: "Batch" }]} active={kind} onChange={(k) => setKind(k as any)} />

      <div className="mt-5">
        {loading ? (
          <LoadingBlock />
        ) : error ? (
          <Alert tone="danger">{error}</Alert>
        ) : items.length === 0 ? (
          <Card>
            <EmptyState
              title="No predictions yet"
              description="Open a model and use the Prediction Center to score one row or a batch file."
              action={<Link to="/models" className="rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-white hover:bg-brand-700">Go to models</Link>}
            />
          </Card>
        ) : (
          <Card bodyClassName="p-0">
            <DataTable
              columns={["When", "Type", "Model", "Result / summary", "Warnings", "Actions"]}
              rows={items.map((it) => [
                fmtDate(it.created_at),
                it.kind === "single" ? <Badge key="k" tone="blue">Single</Badge> : <Badge key="k" tone="violet">Batch</Badge>,
                it.model_name || "—",
                summaryCell(it),
                it.kind === "single" ? (it.warnings?.length ? <Badge key="w" tone="amber">{it.warnings.length}</Badge> : "0") : ((it.summary?.rows_with_warnings ?? 0) > 0 ? <Badge key="w" tone="amber">{it.summary.rows_with_warnings}</Badge> : "0"),
                <div key="a" className="flex flex-wrap gap-1.5">
                  <button type="button" onClick={() => (it.kind === "single" ? openSingle(it) : setDetail({ ...it, _kind: "batch" }))} className="rounded-md border border-slate-300 px-2 py-1 text-xs font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800">View</button>
                  <button type="button" onClick={() => deleteItem(it.id)} className="rounded-md border border-rose-200 px-2 py-1 text-xs font-medium text-rose-700 hover:bg-rose-50 dark:border-rose-500/30 dark:text-rose-300 dark:hover:bg-rose-500/10">Delete</button>
                </div>,
              ])}
            />
            {cursor && (
              <div className="flex justify-center border-t border-slate-200 p-4 dark:border-slate-800">
                <Button variant="secondary" loading={loadingMore} onClick={() => load(cursor)}>Load more</Button>
              </div>
            )}
          </Card>
        )}
      </div>

      <Modal
        open={Boolean(detail)}
        title={detail?._kind === "single" ? "Saved prediction" : "Batch prediction"}
        onClose={() => { if (!deleteBusy) { setDetail(null); setLocal(null); } }}
        wide
        footer={
          detail && (
            <>
              <Button variant="secondary" disabled={deleteBusy} onClick={() => { setDetail(null); setLocal(null); }}>Close</Button>
              {detail._kind === "batch" && detail.download_available && (
                <Button variant="secondary" onClick={() => downloadFile(`/predictions/batch/${detail.id}/download`, `predictiq_batch_${detail.id.slice(0, 8)}.csv`)}>Download CSV</Button>
              )}
              <Button variant="danger" loading={deleteBusy} onClick={() => deleteItem(detail.id)}>Delete</Button>
            </>
          )
        }
      >
        {actionError && <Alert tone="danger" className="mb-3">{actionError}</Alert>}
        {detail?._kind === "single" && (
          <div className="space-y-4">
            <div className="grid gap-4 sm:grid-cols-2">
              <div>
                <div className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-500">Input</div>
                <pre className="overflow-auto rounded-lg bg-slate-50 p-3 font-mono text-xs dark:bg-slate-950">{JSON.stringify(detail.input, null, 2)}</pre>
              </div>
              <div>
                <div className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-500">Output</div>
                <div className="rounded-lg border border-slate-200 p-3 text-sm dark:border-slate-800">
                  <div>Prediction: <strong>{String(detail.output?.prediction)}</strong></div>
                  {detail.output?.type === "regression" && Array.isArray(detail.output?.prediction_interval) && (
                    <div>Interval: [{fmtNum(detail.output.prediction_interval[0], 4)}, {fmtNum(detail.output.prediction_interval[1], 4)}] ({Math.round((detail.output.interval_nominal_coverage || 0.9) * 100)}% nominal)</div>
                  )}
                  {detail.output?.type === "classification" && <div>Model-estimated probability: {fmtMetric(detail.output.model_estimated_probability, 3)}</div>}
                  {detail.output?.probabilities && (
                    <div className="mt-1 flex flex-wrap gap-1.5 text-xs">{Object.entries(detail.output.probabilities).map(([k, v]) => <Badge key={k} tone="slate">{k}: {fmtMetric(v, 3)}</Badge>)}</div>
                  )}
                  {detail.output?.note && <p className="mt-2 text-xs text-slate-500 dark:text-slate-400">{detail.output.note}</p>}
                </div>
              </div>
            </div>
            {detail.warnings?.length > 0 && (
              <Alert tone="warning" title="Warnings">
                <ul className="list-disc pl-5 text-xs">{detail.warnings.map((w: string, i: number) => <li key={i}>{w}</li>)}</ul>
              </Alert>
            )}
            <div>
              <Button variant="secondary" loading={localBusy} onClick={() => explainSaved(detail)}>Explain this saved prediction</Button>
              {localError && <Alert tone="danger" className="mt-2">{localError}</Alert>}
              {local && (
                <div className="mt-3 rounded-lg border border-slate-200 p-3 dark:border-slate-800">
                  <LocalExplanationChart local={local.local_explanation} />
                </div>
              )}
            </div>
          </div>
        )}
        {detail?._kind === "batch" && (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center gap-2 text-sm">
              <Badge tone={statusTone(detail.status)}>{detail.status}</Badge>
              <span>{detail.original_filename}</span>
              <span className="text-slate-500">· {fmtDate(detail.created_at)}</span>
            </div>
            {detail.status === "failed" && <Alert tone="danger">{detail.error_message || "The batch failed."}</Alert>}
            {detail.summary && Object.keys(detail.summary).length > 0 && (
              <div>
                <div className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-500">Summary</div>
                <DataTable
                  dense
                  columns={["Field", "Value"]}
                  rows={Object.entries(detail.summary).filter(([k]) => !["file_parse_warnings"].includes(k)).map(([k, v]) => [k, typeof v === "object" ? JSON.stringify(v) : String(v)])}
                />
              </div>
            )}
            {detail.drift?.features?.length > 0 && (
              <div>
                <div className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-500">Drift (PSI)</div>
                <DataTable dense columns={["Feature", "PSI", "Level", "Flagged"]} rows={detail.drift.features.map((f: any) => [f.feature, fmtMetric(f.psi, 4), f.level, f.flag ? "Yes" : "No"])} />
              </div>
            )}
          </div>
        )}
      </Modal>
    </div>
  );
}
