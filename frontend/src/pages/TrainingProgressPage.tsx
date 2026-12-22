import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { Alert, Badge, Button, Card, KeyValue, LoadingBlock, PageHeader, ProgressBar } from "../components/ui";
import { DataTable } from "../components/DataTable";
import { api, errorMessage } from "../services/api";
import { fmtDate, fmtMetric, fmtNum, statusTone, titleCase } from "../utils/format";

const ACTIVE = ["queued", "validating", "preprocessing", "training", "tuning", "evaluating", "finalizing"];
const STAGES = ["queued", "validating", "preprocessing", "training", "tuning", "evaluating", "finalizing", "complete"];

export default function TrainingProgressPage() {
  const { jobId } = useParams();
  const navigate = useNavigate();
  const [job, setJob] = useState<any | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const timer = useRef<number | null>(null);

  const load = useCallback(async () => {
    if (!jobId) return null;
    try {
      const res = await api<any>(`/training/jobs/${jobId}`);
      setJob(res.job);
      setError(null);
      return res.job;
    } catch (err) {
      setError(errorMessage(err));
      return null;
    } finally {
      setLoading(false);
    }
  }, [jobId]);

  useEffect(() => {
    let stopped = false;
    const tick = async () => {
      const j = await load();
      if (stopped) return;
      if (j && ACTIVE.includes(j.status)) {
        timer.current = window.setTimeout(tick, 1500);
      }
    };
    tick();
    return () => {
      stopped = true;
      if (timer.current) window.clearTimeout(timer.current);
    };
  }, [load]);

  const cancel = async () => {
    if (!jobId) return;
    setBusy(true);
    try {
      await api(`/training/jobs/${jobId}/cancel`, { method: "POST" });
      await load();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  const retry = async () => {
    if (!jobId) return;
    setBusy(true);
    try {
      await api(`/training/jobs/${jobId}/retry`, { method: "POST" });
      setJob(null);
      setLoading(true);
      const j = await load();
      if (j && ACTIVE.includes(j.status)) {
        timer.current = window.setTimeout(async function poll() {
          const nxt = await load();
          if (nxt && ACTIVE.includes(nxt.status)) timer.current = window.setTimeout(poll, 1500);
        }, 800);
      }
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  const result = job?.result || {};
  const candidates: any[] = job?.candidates || [];
  const isActive = job ? ACTIVE.includes(job.status) : false;
  const stageIndex = useMemo(() => {
    if (!job) return 0;
    if (job.status === "succeeded") return STAGES.length - 1;
    return Math.max(0, STAGES.indexOf(job.stage));
  }, [job]);

  if (loading && !job) return <LoadingBlock label="Loading training job…" />;
  if (error && !job) return <Alert tone="danger">{error}</Alert>;
  if (!job) return null;

  return (
    <div>
      <PageHeader
        title={`Training job · ${job.target_column}`}
        description={`${job.dataset_name || "Dataset"} · ${titleCase(job.task_type)} · preset ${job.preset} · seed ${job.seed}`}
        actions={
          <>
            <Link to="/models" className="rounded-lg border border-slate-300 px-3 py-2 text-sm font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800">All models</Link>
            {!isActive && (
              <Link to={`/training/${job.id}/compare`} className="rounded-lg bg-brand-600 px-3 py-2 text-sm font-medium text-white hover:bg-brand-700">Open comparison</Link>
            )}
          </>
        }
      />

      {error && <Alert tone="danger" className="mb-4">{error}</Alert>}

      <Card
        title="Progress"
        actions={
          <>
            <Badge tone={statusTone(job.status)}>{job.status}</Badge>
            {job.outcome && <Badge tone={statusTone(job.outcome)}>{titleCase(job.outcome)}</Badge>}
            {isActive && <Button variant="danger" size="sm" loading={busy} onClick={cancel}>Cancel job</Button>}
          </>
        }
      >
        <ProgressBar value={job.progress} label={`Stage: ${titleCase(job.stage)}`} />
        <ol className="mt-4 grid grid-cols-2 gap-2 text-xs sm:grid-cols-4 lg:grid-cols-8">
          {STAGES.map((s, i) => {
            const done = job.status === "succeeded" ? true : i < stageIndex;
            const current = i === stageIndex && job.status !== "succeeded";
            return (
              <li key={s} className={`rounded-lg border px-2.5 py-2 ${current ? "border-brand-500 bg-brand-50 font-semibold text-brand-700 dark:bg-brand-500/10 dark:text-brand-300" : done ? "border-emerald-200 bg-emerald-50 text-emerald-700 dark:border-emerald-500/30 dark:bg-emerald-500/10 dark:text-emerald-300" : "border-slate-200 text-slate-500 dark:border-slate-800 dark:text-slate-400"}`}>
                {done && job.status !== "failed" && job.status !== "cancelled" ? "✓ " : ""}{titleCase(s)}
              </li>
            );
          })}
        </ol>
        <div className="mt-4 grid gap-2 text-xs text-slate-500 dark:text-slate-400 sm:grid-cols-3">
          <span>Queued: {fmtDate(job.queued_at)}</span>
          <span>Started: {fmtDate(job.started_at)}</span>
          <span>Completed: {fmtDate(job.completed_at)}</span>
        </div>
        {job.cancel_requested && isActive && <Alert tone="warning" className="mt-3">Cancellation requested. The job will stop at the next safe checkpoint.</Alert>}
        {isActive && <p className="mt-3 text-xs text-slate-500 dark:text-slate-400">This page refreshes automatically. You can close it; the job runs on the server.</p>}
      </Card>

      {job.status === "failed" && (
        <Alert tone="danger" className="mt-5" title={`Training failed${job.error_code ? ` (${job.error_code})` : ""}`}>
          <p>{job.error_message || "The job failed before finishing."}</p>
          <div className="mt-3">
            <Button variant="secondary" loading={busy} onClick={retry}>Retry job</Button>
          </div>
        </Alert>
      )}

      {job.status === "cancelled" && (
        <Alert tone="warning" className="mt-5" title="Training cancelled">
          <p>{job.error_message || "The job was cancelled."}</p>
          <div className="mt-3">
            <Button variant="secondary" loading={busy} onClick={retry}>Start again</Button>
          </div>
        </Alert>
      )}

      {job.status === "succeeded" && job.outcome === "no_reliable_model" && (
        <Alert tone="warning" className="mt-5" title={result.reason_title || "No reliable improvement over the baseline"}>
          <p>No model was created, because the evidence does not support recommending one over the simple baseline.</p>
          <ul className="mt-2 list-disc space-y-1 pl-5 text-sm">
            {(result.reasons || []).map((r: string, i: number) => <li key={i}>{r}</li>)}
          </ul>
          {result.reliability && (
            <div className="mt-3 rounded-lg border border-amber-300/60 bg-white/60 p-3 text-xs dark:bg-slate-900/40">
              <div>Best baseline: <strong>{result.reliability.baseline_display_name}</strong> — validation {result.primary_metric} {fmtMetric(result.reliability.baseline_validation)}</div>
              <div>Best candidate: <strong>{result.reliability.model_display_name}</strong> — validation {result.primary_metric} {fmtMetric(result.reliability.model_validation)}</div>
              <div>Improvement (delta): {fmtMetric(result.reliability.delta)} · required margin {result.reliability.margin} · 95% CI [{result.reliability.ci_low == null ? "—" : fmtMetric(result.reliability.ci_low)}, {result.reliability.ci_high == null ? "—" : fmtMetric(result.reliability.ci_high)}]</div>
              <div>Cross-validation: model {fmtMetric(result.reliability.cv_mean)} vs baseline {fmtMetric(result.reliability.baseline_cv_mean)} {result.reliability.cv_confirms ? "· confirms" : "· does not confirm"}</div>
            </div>
          )}
          {result.reason_title === "No reliable improvement over the baseline" && (
            <div className="mt-3">
              <div className="text-xs font-semibold uppercase tracking-wide">What you can try</div>
              <ul className="mt-1 list-disc space-y-0.5 pl-5 text-xs">{(result.advice || []).map((a: string, i: number) => <li key={i}>{a}</li>)}</ul>
            </div>
          )}
        </Alert>
      )}

      {job.status === "succeeded" && job.outcome === "model_created" && (
        <Alert tone="success" className="mt-5" title="Model created — reliable improvement over the baseline">
          <p>
            <strong>{result.selected_display_name}</strong> improved validation {result.primary_metric} by {fmtMetric(result.baseline_comparison?.delta)} over {result.baseline_comparison?.baseline_display_name} (95% CI [{fmtMetric(result.baseline_comparison?.ci_low)}, {fmtMetric(result.baseline_comparison?.ci_high)}], margin {result.baseline_comparison?.margin}). Cross-validation confirmed it.
          </p>
          <p className="mt-1 text-sm">
            Held-out test {result.primary_metric}: <strong>{fmtMetric(result.test?.primary_value)}</strong>
            {result.test?.primary_ci ? ` (95% CI ${fmtMetric(result.test.primary_ci[0])} to ${fmtMetric(result.test.primary_ci[1])})` : ""} on {result.test?.rows} rows, evaluated once.
          </p>
          <div className="mt-3 flex flex-wrap gap-2">
            <Link to={`/models/${job.model_id}`} className="rounded-lg bg-brand-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-brand-700">Open model</Link>
            <Link to={`/training/${job.id}/compare`} className="rounded-lg border border-emerald-300 px-3 py-1.5 text-sm font-medium hover:bg-emerald-50 dark:border-emerald-500/40 dark:hover:bg-emerald-500/10">Compare candidates</Link>
            <Link to={`/models/${job.model_id}/predict`} className="rounded-lg border border-emerald-300 px-3 py-1.5 text-sm font-medium hover:bg-emerald-50 dark:border-emerald-500/40 dark:hover:bg-emerald-500/10">Make a prediction</Link>
          </div>
        </Alert>
      )}

      {(job.warnings?.length > 0 || result.leakage_warnings?.length > 0) && (
        <Alert tone="warning" className="mt-5" title="Warnings attached to this job">
          <ul className="list-disc space-y-1 pl-5 text-xs">
            {(result.leakage_warnings || []).map((w: any, i: number) => <li key={`l${i}`}>{w.message}</li>)}
            {(job.warnings || []).filter((w: any) => typeof w === "string").map((w: string, i: number) => <li key={`w${i}`}>{w}</li>)}
          </ul>
        </Alert>
      )}

      {candidates.length > 0 && (
        <Card className="mt-5" title="Candidate models" subtitle="Selection uses validation data only. Baselines are marked." bodyClassName="p-0">
          <DataTable
            columns={["Model", "Role", "Status", "CV " + (job.primary_metric || "score"), `Validation ${job.primary_metric || ""}`, "Δ vs baseline", "Trials", "Train time", "Notes"]}
            rows={candidates.map((c) => [
              <div key="n">
                <div className="font-medium">{c.display_name}</div>
                <div className="font-mono text-xs text-slate-500">{c.algorithm}</div>
              </div>,
              c.is_selected ? <Badge key="r" tone="green">Selected</Badge> : c.is_baseline ? <Badge key="r" tone="slate">Baseline{c.is_best_baseline ? " (best)" : ""}</Badge> : <Badge key="r" tone="blue">Candidate</Badge>,
              <Badge key="s" tone={statusTone(c.status)}>{c.status}</Badge>,
              c.cv_primary_mean != null ? `${fmtMetric(c.cv_primary_mean)}${c.cv_primary_std != null ? ` ± ${fmtMetric(c.cv_primary_std)}` : ""}` : "—",
              c.validation_primary != null ? fmtMetric(c.validation_primary) : "—",
              c.delta_vs_baseline != null ? fmtMetric(c.delta_vs_baseline) : "—",
              c.tuning_trials ?? "—",
              c.train_seconds != null ? `${fmtNum(c.train_seconds, 2)} s` : "—",
              c.failure_reason ? <span key="f" className="text-xs text-rose-600 dark:text-rose-300">{c.failure_reason}</span> : c.is_selected ? <span key="f" className="text-xs text-emerald-700 dark:text-emerald-300">Best validation score</span> : "",
            ])}
          />
        </Card>
      )}

      {result.split && (
        <Card className="mt-5" title="Data split and evaluation policy">
          <KeyValue
            items={[
              ["Split method", titleCase(result.split.method || "—")],
              ["Training rows", result.split.train_rows],
              ["Validation rows (selection & tuning)", result.split.validation_rows],
              ["Test rows (evaluated once)", result.split.test_rows],
              ["Primary metric", `${job.primary_metric} — ${result.primary_reason || ""}`],
              ["Group column", result.split.group_column || "None (random split)"],
            ]}
          />
        </Card>
      )}
    </div>
  );
}
