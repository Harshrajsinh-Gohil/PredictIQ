import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Badge, Card, EmptyState, LoadingBlock, PageHeader, ProgressBar, StatCard } from "../components/ui";
import { DataTable } from "../components/DataTable";
import { useAuth } from "../context/AuthContext";
import { api, errorMessage } from "../services/api";
import { fmtBytes, fmtDate, fmtMetric, statusTone, titleCase } from "../utils/format";

export default function DashboardPage() {
  const { user } = useAuth();
  const [data, setData] = useState<{ quota: any; datasets: any[]; jobs: any[]; models: any[] } | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const [quota, datasets, jobs, models] = await Promise.all([
          api<any>("/users/me/quota"),
          api<any>("/datasets?limit=5"),
          api<any>("/training/jobs?limit=5"),
          api<any>("/models?limit=5"),
        ]);
        if (active) setData({ quota, datasets: datasets.items || [], jobs: jobs.items || [], models: models.items || [] });
      } catch (err) {
        if (active) setError(errorMessage(err));
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  if (error) return <div className="rounded-lg border border-rose-200 bg-rose-50 p-4 text-sm text-rose-700 dark:border-rose-500/30 dark:bg-rose-500/10 dark:text-rose-200">{error}</div>;
  if (!data) return <LoadingBlock label="Loading your workspace…" />;

  const { quota, datasets, jobs, models } = data;
  const usage = quota.usage || {};
  const limits = quota.limits || {};
  const storagePct = limits.storage_bytes ? (usage.storage_bytes / limits.storage_bytes) * 100 : 0;
  const datasetsPct = limits.max_datasets ? (usage.datasets / limits.max_datasets) * 100 : 0;
  const jobsPct = limits.training_jobs_per_day ? (usage.training_jobs_today / limits.training_jobs_per_day) * 100 : 0;
  const firstName = (user?.name || "there").split(" ")[0];
  const isEmpty = datasets.length === 0 && jobs.length === 0 && models.length === 0;

  return (
    <div>
      <PageHeader
        title={`Welcome back, ${firstName}`}
        description="Your datasets, training jobs and models at a glance. All numbers shown here come from your stored results."
        actions={
          <>
            <Link to="/datasets" className="rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-white hover:bg-brand-700">Upload dataset</Link>
            <Link to="/assistant" className="rounded-lg border border-slate-300 px-4 py-2 text-sm font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800">Ask the assistant</Link>
          </>
        }
      />

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard label="Datasets" value={usage.datasets ?? 0} hint={`Limit ${limits.max_datasets ?? "—"} · ${datasets.length} shown recently`} />
        <StatCard label="Training jobs today" value={usage.training_jobs_today ?? 0} hint={`Daily limit ${limits.training_jobs_per_day ?? "—"}`} />
        <StatCard label="Active training jobs" value={usage.active_training_jobs ?? 0} hint={`Concurrent limit ${limits.concurrent_jobs_per_user ?? "—"}`} />
        <StatCard label="Storage used" value={fmtBytes(usage.storage_bytes)} hint={`Limit ${fmtBytes(limits.storage_bytes)}`} />
      </div>

      {isEmpty && (
        <Card className="mt-6" title="Get started in five steps">
          <ol className="grid gap-3 text-sm sm:grid-cols-2 lg:grid-cols-5">
            {[
              ["Upload a dataset", "/datasets"],
              ["Review quality and leakage warnings", "/datasets"],
              ["Clean and version the data", "/datasets"],
              ["Train against a baseline", "/datasets"],
              ["Predict, explain and report", "/models"],
            ].map(([label, href], i) => (
              <li key={label} className="rounded-lg border border-slate-200 p-3 dark:border-slate-800">
                <div className="mb-1 flex h-6 w-6 items-center justify-center rounded-full bg-brand-600 text-xs font-bold text-white">{i + 1}</div>
                <Link to={href} className="font-medium text-brand-700 hover:underline dark:text-brand-300">{label}</Link>
              </li>
            ))}
          </ol>
          <p className="mt-4 text-xs text-slate-500 dark:text-slate-400">New here? Start with a small CSV that has a clear target column, such as a churn label or a price.</p>
        </Card>
      )}

      <div className="mt-6 grid gap-6 lg:grid-cols-3">
        <div className="space-y-6 lg:col-span-2">
          <Card
            title="Recent datasets"
            actions={<Link to="/datasets" className="text-xs font-medium text-brand-600 hover:underline dark:text-brand-400">View all</Link>}
            bodyClassName="p-0"
          >
            {datasets.length === 0 ? (
              <div className="p-5">
                <EmptyState title="No datasets yet" description="Upload a CSV, TSV or Excel file to start." action={<Link to="/datasets" className="rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-white hover:bg-brand-700">Upload dataset</Link>} />
              </div>
            ) : (
              <DataTable
                columns={["Name", "Rows", "Columns", "Quality", "Updated", ""]}
                rows={datasets.map((d) => [
                  <Link key="n" to={`/datasets/${d.id}`} className="font-medium text-brand-700 hover:underline dark:text-brand-300">{d.name}</Link>,
                  d.current_version?.rows ?? "—",
                  d.current_version?.columns ?? "—",
                  d.quality_score != null ? <Badge key="q" tone={d.quality_score >= 85 ? "green" : d.quality_score >= 70 ? "amber" : "red"}>{d.quality_score} {d.quality_grade}</Badge> : "—",
                  fmtDate(d.updated_at, false),
                  <Link key="t" to={`/datasets/${d.id}/train`} className="text-xs font-medium text-brand-700 hover:underline dark:text-brand-300">Train</Link>,
                ])}
              />
            )}
          </Card>

          <Card
            title="Recent training jobs"
            actions={<Link to="/models" className="text-xs font-medium text-brand-600 hover:underline dark:text-brand-400">Models</Link>}
            bodyClassName="p-0"
          >
            {jobs.length === 0 ? (
              <div className="p-5"><EmptyState title="No training jobs yet" description="Open a dataset and choose “Create training job”." /></div>
            ) : (
              <DataTable
                columns={["Target", "Task", "Preset", "Status", "Outcome", "Started", ""]}
                rows={jobs.map((j) => [
                  <div key="t"><div className="font-medium">{j.target_column}</div><div className="text-xs text-slate-500">{j.dataset_name || "—"}</div></div>,
                  titleCase(j.task_type),
                  j.preset,
                  <Badge key="s" tone={statusTone(j.status)}>{j.status}</Badge>,
                  j.outcome ? <Badge key="o" tone={statusTone(j.outcome)}>{titleCase(j.outcome)}</Badge> : "—",
                  fmtDate(j.queued_at, false),
                  <Link key="l" to={`/training/${j.id}`} className="text-xs font-medium text-brand-700 hover:underline dark:text-brand-300">Open</Link>,
                ])}
              />
            )}
          </Card>
        </div>

        <div className="space-y-6">
          <Card title="Quota usage" subtitle={`Period ${quota.period || "today"}`}>
            <div className="space-y-4">
              <ProgressBar value={storagePct} label={`Storage: ${fmtBytes(usage.storage_bytes)} of ${fmtBytes(limits.storage_bytes)}`} />
              <ProgressBar value={datasetsPct} label={`Datasets: ${usage.datasets} of ${limits.max_datasets}`} />
              <ProgressBar value={jobsPct} label={`Jobs today: ${usage.training_jobs_today} of ${limits.training_jobs_per_day}`} />
              <dl className="grid grid-cols-2 gap-2 text-xs text-slate-600 dark:text-slate-300">
                <dt>Max upload size</dt><dd className="text-right font-medium">{limits.max_upload_mb} MB</dd>
                <dt>Max rows per dataset</dt><dd className="text-right font-medium">{Number(limits.max_rows ?? 0).toLocaleString()}</dd>
                <dt>Max columns</dt><dd className="text-right font-medium">{limits.max_cols}</dd>
                <dt>Batch max rows</dt><dd className="text-right font-medium">{Number(limits.batch_max_rows ?? 0).toLocaleString()}</dd>
              </dl>
            </div>
          </Card>

          <Card
            title="Recent models"
            actions={<Link to="/models" className="text-xs font-medium text-brand-600 hover:underline dark:text-brand-400">View all</Link>}
            bodyClassName="p-4"
          >
            {models.length === 0 ? (
              <p className="text-sm text-slate-500 dark:text-slate-400">Models appear here after a successful training job that beats the baseline.</p>
            ) : (
              <ul className="space-y-3">
                {models.map((m) => (
                  <li key={m.id} className="rounded-lg border border-slate-200 p-3 dark:border-slate-800">
                    <Link to={`/models/${m.id}`} className="text-sm font-medium text-brand-700 hover:underline dark:text-brand-300">{m.name}</Link>
                    <div className="mt-1 flex flex-wrap items-center gap-1.5 text-xs text-slate-500 dark:text-slate-400">
                      <Badge tone="violet">{titleCase(m.task_type)}</Badge>
                      <span>target: {m.target_column}</span>
                    </div>
                    <div className="mt-1 text-xs text-slate-600 dark:text-slate-300">
                      {m.primary_metric}: <span className="font-mono font-medium">{fmtMetric(m.test_primary_value)}</span> on test
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </Card>
        </div>
      </div>
    </div>
  );
}
