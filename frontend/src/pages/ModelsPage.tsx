import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Alert, Badge, Button, Card, EmptyState, LoadingBlock, Modal, PageHeader } from "../components/ui";
import { DataTable } from "../components/DataTable";
import { api, errorMessage } from "../services/api";
import { fmtDate, fmtMetric, titleCase } from "../utils/format";

export default function ModelsPage() {
  const [items, setItems] = useState<any[]>([]);
  const [cursor, setCursor] = useState<string | null>(null);
  const [taskFilter, setTaskFilter] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<any | null>(null);
  const [deleteBusy, setDeleteBusy] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);

  const load = useCallback(async (nextCursor?: string | null) => {
    setLoading(!nextCursor);
    setError(null);
    try {
      const params = new URLSearchParams({ limit: "20" });
      if (nextCursor) params.set("cursor", nextCursor);
      if (taskFilter) params.set("task_type", taskFilter);
      const res = await api<any>(`/models?${params.toString()}`);
      setItems((prev) => (nextCursor ? [...prev, ...(res.items || [])] : res.items || []));
      setCursor(res.next_cursor || null);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoading(false);
    }
  }, [taskFilter]);

  useEffect(() => {
    load();
  }, [load]);

  const doDelete = async () => {
    if (!deleteTarget) return;
    setDeleteBusy(true);
    setDeleteError(null);
    try {
      await api(`/models/${deleteTarget.id}`, { method: "DELETE" });
      setDeleteTarget(null);
      await load();
    } catch (err) {
      setDeleteError(errorMessage(err));
    } finally {
      setDeleteBusy(false);
    }
  };

  return (
    <div>
      <PageHeader
        title="Models"
        description="Models are created only when a candidate beats the dummy baseline reliably on validation data. Test metrics come from one held-out evaluation."
        actions={<Link to="/datasets" className="rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-white hover:bg-brand-700">Train on a dataset</Link>}
      />

      <div className="mb-4 flex items-center gap-3">
        <label htmlFor="model-filter" className="text-sm font-medium text-slate-700 dark:text-slate-300">Task</label>
        <select id="model-filter" className="input max-w-[200px]" value={taskFilter} onChange={(e) => setTaskFilter(e.target.value)}>
          <option value="">All tasks</option>
          <option value="classification">Classification</option>
          <option value="regression">Regression</option>
        </select>
      </div>

      {loading && items.length === 0 ? (
        <LoadingBlock />
      ) : error ? (
        <Alert tone="danger">{error}</Alert>
      ) : items.length === 0 ? (
        <Card>
          <EmptyState
            title="No models yet"
            description="Open a dataset, choose a task and target, then start a training job. If no candidate beats the baseline reliably, no model is created — and PredictIQ explains why."
            action={<Link to="/datasets" className="rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-white hover:bg-brand-700">Go to datasets</Link>}
          />
        </Card>
      ) : (
        <Card bodyClassName="p-0">
          <DataTable
            columns={["Model", "Task", "Target", "Algorithm", "Test primary metric", "Baseline delta", "Created", "Actions"]}
            rows={items.map((m) => (
              [
                <div key="n">
                  <Link to={`/models/${m.id}`} className="font-medium text-brand-700 hover:underline dark:text-brand-300">{m.name}</Link>
                  <div className="text-xs text-slate-500 dark:text-slate-400">{m.dataset_name || "—"} · v{m.version_no}</div>
                </div>,
                <Badge key="t" tone="violet">{titleCase(m.task_type)}</Badge>,
                m.target_column,
                m.display_algorithm || m.algorithm,
                <div key="met">
                  <span className="font-mono font-medium">{fmtMetric(m.test_primary_value)}</span>
                  <span className="ml-1 text-xs text-slate-500">{m.primary_metric}</span>
                  {m.test_primary_ci && <div className="text-[11px] text-slate-500">CI {fmtMetric(m.test_primary_ci[0], 3)}–{fmtMetric(m.test_primary_ci[1], 3)}</div>}
                </div>,
                m.baseline_comparison?.delta != null ? <Badge key="d" tone={m.baseline_comparison.reliable ? "green" : "amber"}>+{fmtMetric(m.baseline_comparison.delta, 3)}</Badge> : "—",
                fmtDate(m.created_at, false),
                <div key="a" className="flex flex-wrap gap-1.5">
                  <Link to={`/models/${m.id}`} className="rounded-md border border-slate-300 px-2 py-1 text-xs font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800">Details</Link>
                  <Link to={`/models/${m.id}/predict`} className="rounded-md bg-brand-600 px-2 py-1 text-xs font-medium text-white hover:bg-brand-700">Predict</Link>
                  <Link to={`/models/${m.id}/analytics`} className="rounded-md border border-slate-300 px-2 py-1 text-xs font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800">Charts</Link>
                  <button type="button" onClick={() => { setDeleteError(null); setDeleteTarget(m); }} className="rounded-md border border-rose-200 px-2 py-1 text-xs font-medium text-rose-700 hover:bg-rose-50 dark:border-rose-500/30 dark:text-rose-300 dark:hover:bg-rose-500/10">Delete</button>
                </div>,
              ]
            ))}
          />
          {cursor && (
            <div className="flex justify-center border-t border-slate-200 p-4 dark:border-slate-800">
              <Button variant="secondary" loading={loading} onClick={() => load(cursor)}>Load more</Button>
            </div>
          )}
        </Card>
      )}

      <Modal
        open={Boolean(deleteTarget)}
        title={`Delete model “${deleteTarget?.name}”?`}
        onClose={() => { if (!deleteBusy) setDeleteTarget(null); }}
        footer={
          <>
            <Button variant="secondary" disabled={deleteBusy} onClick={() => setDeleteTarget(null)}>Cancel</Button>
            <Button variant="danger" loading={deleteBusy} onClick={doDelete}>Delete model</Button>
          </>
        }
      >
        {deleteError && <Alert tone="danger" className="mb-3">{deleteError}</Alert>}
        <p className="text-sm text-slate-600 dark:text-slate-300">
          This deletes the model artifact, its predictions, explanations and reports. The training job record and dataset stay. This cannot be undone.
        </p>
      </Modal>
    </div>
  );
}
