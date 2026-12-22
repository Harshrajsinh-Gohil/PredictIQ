import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { Alert, Badge, Button, Card, EmptyState, LoadingBlock, Modal, PageHeader } from "../components/ui";
import { DataTable } from "../components/DataTable";
import { ApiError, api, errorMessage, validationErrors } from "../services/api";
import { fmtBytes, fmtDate, fmtPctRaw } from "../utils/format";

export default function DatasetsPage() {
  const [items, setItems] = useState<any[]>([]);
  const [cursor, setCursor] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [licenseNote, setLicenseNote] = useState("");
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadIssues, setUploadIssues] = useState<string[]>([]);
  const [uploaded, setUploaded] = useState<any | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [deleteTarget, setDeleteTarget] = useState<any | null>(null);
  const [deleteDeps, setDeleteDeps] = useState<any | null>(null);
  const [deleteBusy, setDeleteBusy] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);

  const load = useCallback(async (nextCursor?: string | null) => {
    if (nextCursor) setLoadingMore(true);
    else setLoading(true);
    setError(null);
    try {
      const res = await api<any>(`/datasets?limit=20${nextCursor ? `&cursor=${encodeURIComponent(nextCursor)}` : ""}`);
      setItems((prev) => (nextCursor ? [...prev, ...(res.items || [])] : res.items || []));
      setCursor(res.next_cursor || null);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoading(false);
      setLoadingMore(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const submitUpload = async (e: FormEvent) => {
    e.preventDefault();
    setUploadError(null);
    setUploadIssues([]);
    setUploaded(null);
    if (!file) {
      setUploadError("Choose a file to upload.");
      return;
    }
    setUploading(true);
    try {
      const form = new FormData();
      form.append("file", file);
      if (name.trim()) form.append("name", name.trim());
      if (licenseNote.trim()) form.append("license_note", licenseNote.trim());
      const res = await api<any>("/datasets/upload", { method: "POST", formData: form });
      setUploaded(res);
      setFile(null);
      setName("");
      setLicenseNote("");
      if (fileInputRef.current) fileInputRef.current.value = "";
      await load();
    } catch (err) {
      setUploadError(errorMessage(err));
      setUploadIssues(validationErrors(err));
    } finally {
      setUploading(false);
    }
  };

  const attemptDelete = async (dataset: any, mode?: string) => {
    setDeleteError(null);
    setDeleteBusy(true);
    try {
      await api(`/datasets/${dataset.id}${mode ? `?mode=${mode}` : ""}`, { method: "DELETE" });
      setDeleteTarget(null);
      setDeleteDeps(null);
      await load();
    } catch (err) {
      if (err instanceof ApiError && err.status === 409 && err.details?.options) {
        setDeleteDeps(err.details);
        setDeleteTarget(dataset);
      } else {
        setDeleteError(errorMessage(err));
      }
    } finally {
      setDeleteBusy(false);
    }
  };

  return (
    <div>
      <PageHeader
        title="Dataset Manager"
        description="Upload tabular data, review its quality and keep cleaned versions. Original versions are never modified."
      />

      <Card title="Upload a dataset" subtitle="Accepted formats: CSV, TSV, TXT and XLSX. Maximum size 50 MB; maximum 1,000,000 rows and 500 columns."
        actions={uploaded ? <Link to={`/datasets/${uploaded.dataset.id}`} className="rounded-lg bg-brand-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-brand-700">Open dataset</Link> : undefined}
      >
        <form onSubmit={submitUpload} className="grid gap-4 md:grid-cols-4">
          <div className="md:col-span-2">
            <label htmlFor="ds-file" className="label">File</label>
            <input
              id="ds-file"
              ref={fileInputRef}
              type="file"
              accept=".csv,.tsv,.txt,.xlsx,text/csv,application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
              onChange={(e) => setFile(e.target.files?.[0] || null)}
              className="block w-full cursor-pointer rounded-lg border border-slate-300 bg-white text-sm text-slate-600 file:mr-3 file:border-0 file:bg-slate-100 file:px-3 file:py-2 file:text-sm file:font-medium file:text-slate-700 hover:file:bg-slate-200 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300 dark:file:bg-slate-800 dark:file:text-slate-200"
            />
            {file && <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">{file.name} · {fmtBytes(file.size)}</p>}
          </div>
          <div>
            <label htmlFor="ds-name" className="label">Display name (optional)</label>
            <input id="ds-name" className="input" value={name} maxLength={200} onChange={(e) => setName(e.target.value)} placeholder="e.g. Customer churn Q4" />
          </div>
          <div>
            <label htmlFor="ds-license" className="label">License / source note (optional)</label>
            <input id="ds-license" className="input" value={licenseNote} maxLength={500} onChange={(e) => setLicenseNote(e.target.value)} placeholder="e.g. Internal data, approved use" />
          </div>
          <div className="md:col-span-4">
            {uploadError && (
              <Alert tone="danger" className="mb-3">
                {uploadError}
                {uploadIssues.length > 0 && <ul className="mt-1 list-disc pl-5 text-xs">{uploadIssues.map((it, i) => <li key={i}>{it}</li>)}</ul>}
              </Alert>
            )}
            {uploaded && (
              <Alert tone="success" className="mb-3" title="Dataset uploaded">
                {uploaded.dataset.name}: {uploaded.dataset.current_version.rows.toLocaleString()} rows, {uploaded.dataset.current_version.columns} columns, quality score {uploaded.analysis.quality.score} ({uploaded.analysis.quality.grade}).
              </Alert>
            )}
            <div className="flex items-center gap-3">
              <Button type="submit" loading={uploading}>{uploading ? "Uploading and profiling…" : "Upload and analyse"}</Button>
              <span className="text-xs text-slate-500 dark:text-slate-400">Formula-like cells are treated as text and neutralized on export.</span>
            </div>
          </div>
        </form>
      </Card>

      <div className="mt-6">
        <Card title={`Your datasets${items.length ? ` (${items.length}${cursor ? "+" : ""})` : ""}`} bodyClassName="p-0">
          {loading ? (
            <LoadingBlock />
          ) : error ? (
            <div className="p-5"><Alert tone="danger">{error}</Alert></div>
          ) : items.length === 0 ? (
            <div className="p-5"><EmptyState title="No datasets" description="Upload your first CSV, TSV or Excel file above." /></div>
          ) : (
            <DataTable
              columns={["Name", "Rows", "Columns", "Quality", "Versions", "Created", "Actions"]}
              rows={items.map((d) => {
                const v = d.current_version || {};
                return [
                  <div key="name">
                    <Link to={`/datasets/${d.id}`} className="font-medium text-brand-700 hover:underline dark:text-brand-300">{d.name}</Link>
                    <div className="text-xs text-slate-500 dark:text-slate-400">{d.original_filename}</div>
                    {d.license_note && <div className="text-xs text-slate-400">Note: {d.license_note}</div>}
                  </div>,
                  v.rows ?? "—",
                  v.columns ?? "—",
                  d.quality_score != null ? <Badge key="q" tone={d.quality_score >= 85 ? "green" : d.quality_score >= 70 ? "amber" : "red"}>{d.quality_score} · {d.quality_grade}</Badge> : "—",
                  d.version_count ?? 1,
                  fmtDate(d.created_at, false),
                  <div key="actions" className="flex flex-wrap gap-1.5">
                    <Link to={`/datasets/${d.id}`} className="rounded-md border border-slate-300 px-2 py-1 text-xs font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800">Explore</Link>
                    <Link to={`/datasets/${d.id}/clean`} className="rounded-md border border-slate-300 px-2 py-1 text-xs font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800">Clean</Link>
                    <Link to={`/datasets/${d.id}/train`} className="rounded-md bg-brand-600 px-2 py-1 text-xs font-medium text-white hover:bg-brand-700">Train</Link>
                    <button type="button" onClick={() => { setDeleteError(null); setDeleteDeps(null); setDeleteTarget(d); }} className="rounded-md border border-rose-200 px-2 py-1 text-xs font-medium text-rose-700 hover:bg-rose-50 dark:border-rose-500/30 dark:text-rose-300 dark:hover:bg-rose-500/10">Delete</button>
                  </div>,
                ];
              })}
            />
          )}
          {cursor && (
            <div className="flex justify-center border-t border-slate-200 p-4 dark:border-slate-800">
              <Button variant="secondary" loading={loadingMore} onClick={() => load(cursor)}>Load more</Button>
            </div>
          )}
        </Card>
      </div>

      <Modal
        open={Boolean(deleteTarget)}
        title={deleteDeps ? "This dataset has dependent items" : `Delete “${deleteTarget?.name}”?`}
        onClose={() => { if (!deleteBusy) { setDeleteTarget(null); setDeleteDeps(null); } }}
        footer={
          deleteDeps ? (
            <>
              <Button variant="secondary" disabled={deleteBusy} onClick={() => { setDeleteTarget(null); setDeleteDeps(null); }}>Cancel</Button>
              <Button variant="secondary" loading={deleteBusy} onClick={() => deleteTarget && attemptDelete(deleteTarget, "keep_models")}>Delete dataset, keep models</Button>
              <Button variant="danger" loading={deleteBusy} onClick={() => deleteTarget && attemptDelete(deleteTarget, "delete_all")}>Delete everything</Button>
            </>
          ) : (
            <>
              <Button variant="secondary" disabled={deleteBusy} onClick={() => setDeleteTarget(null)}>Cancel</Button>
              <Button variant="danger" loading={deleteBusy} onClick={() => deleteTarget && attemptDelete(deleteTarget)}>Delete dataset</Button>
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
