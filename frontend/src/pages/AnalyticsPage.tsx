import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { ActualVsPredictedChart, CalibrationChart, ConfusionMatrixChart, FairnessTable, FeatureImportanceChart, PrChart, ResidualsChart, RocChart } from "../components/EvaluationCharts";
import { DataTable } from "../components/DataTable";
import { Alert, Badge, Card, EmptyState, LoadingBlock, PageHeader } from "../components/ui";
import { api, errorMessage } from "../services/api";
import { fmtMetric, fmtNum, titleCase } from "../utils/format";

function AnalyticsBody({ entityId }: { entityId: string }) {
  const [data, setData] = useState<any | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    setLoading(true);
    (async () => {
      try {
        const res = await api<any>(`/analytics/${entityId}`);
        if (active) setData(res);
      } catch (err) {
        if (active) setError(errorMessage(err));
      } finally {
        if (active) setLoading(false);
      }
    })();
    return () => {
      active = false;
    };
  }, [entityId]);

  if (loading) return <LoadingBlock label="Loading analytics…" />;
  if (error) return <Alert tone="danger">{error}</Alert>;
  if (!data) return null;
  if (data.kind !== "model") return <Alert tone="info">This ID belongs to a training job, not a model. Analytics charts are available for trained models.</Alert>;

  const model = data.model || {};
  const testDetails = data.test?.details || {};
  const testMetrics = data.test?.metrics || {};
  const isClassification = model.task_type === "classification";
  const bc = data.baseline_comparison || {};

  return (
    <div className="space-y-5">
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="card p-4">
          <div className="text-xs uppercase tracking-wide text-slate-500">Model</div>
          <div className="mt-1"><Link to={`/models/${model.id}`} className="font-semibold text-brand-700 hover:underline dark:text-brand-300">{model.name}</Link></div>
          <div className="mt-1 text-xs text-slate-500 dark:text-slate-400">{titleCase(model.task_type)} · target {model.target_column}</div>
        </div>
        <div className="card p-4">
          <div className="text-xs uppercase tracking-wide text-slate-500">Test {data.primary_metric}</div>
          <div className="mt-1 text-2xl font-semibold">{fmtMetric(testMetrics[data.primary_metric])}</div>
          <div className="mt-1 text-xs text-slate-500 dark:text-slate-400">{data.test?.rows} held-out rows, evaluated once</div>
        </div>
        <div className="card p-4">
          <div className="text-xs uppercase tracking-wide text-slate-500">Baseline comparison</div>
          <div className="mt-1"><Badge tone={bc.reliable ? "green" : "amber"}>{bc.reliable ? "Reliable improvement" : "Not confirmed"}</Badge></div>
          <div className="mt-1 text-xs text-slate-500 dark:text-slate-400">Δ {fmtMetric(bc.delta, 4)} · CI [{bc.ci_low == null ? "—" : fmtMetric(bc.ci_low, 3)}, {bc.ci_high == null ? "—" : fmtMetric(bc.ci_high, 3)}]</div>
        </div>
        <div className="card p-4">
          <div className="text-xs uppercase tracking-wide text-slate-500">Feature importance method</div>
          <div className="mt-1 text-sm font-semibold">{data.feature_importance?.method_label || data.feature_importance?.method || "Unavailable"}</div>
          <div className="mt-1 text-xs text-slate-500 dark:text-slate-400">{data.feature_importance?.sample_size ? `Sample size ${data.feature_importance.sample_size}` : ""}</div>
        </div>
      </div>

      {Array.isArray(data.warnings) && data.warnings.length > 0 && (
        <Alert tone="warning" title="Warnings attached to this model">
          <ul className="list-disc space-y-1 pl-5 text-xs">{data.warnings.map((w: any, i: number) => <li key={i}>{typeof w === "string" ? w : w.message}</li>)}</ul>
        </Alert>
      )}

      <Card title="Global feature importance" subtitle={data.feature_importance?.method_label ? `${data.feature_importance.method_label} — describes the model, not real-world causes.` : undefined}>
        <FeatureImportanceChart explanation={data.feature_importance} />
      </Card>

      <div className="grid gap-5 lg:grid-cols-2">
        {isClassification ? (
          <>
            <Card title="Confusion matrix (test set)">
              <ConfusionMatrixChart confusion={testDetails.confusion_matrix} />
            </Card>
            <Card title="Calibration curve (test set)">
              <CalibrationChart calibration={testDetails.calibration} />
            </Card>
            <Card title="ROC curves (test set)">
              <RocChart roc={testDetails.roc} />
            </Card>
            <Card title="Precision-recall curves (test set)">
              <PrChart pr={testDetails.pr} />
            </Card>
          </>
        ) : (
          <>
            <Card title="Actual vs predicted (test set)">
              <ActualVsPredictedChart data={testDetails.actual_vs_predicted} />
            </Card>
            <Card title="Residuals (actual − predicted)">
              <ResidualsChart residuals={testDetails.residuals} />
            </Card>
            {Array.isArray(testDetails.error_by_range) && (
              <Card title="Error by target range" className="lg:col-span-2" bodyClassName="p-0">
                <DataTable columns={["Target range", "Rows", "MAE", "RMSE"]} rows={testDetails.error_by_range.map((r: any) => [r.range, r.count, fmtMetric(r.mae, 3), fmtMetric(r.rmse, 3)])} />
              </Card>
            )}
            {data.interval_method?.method && (
              <Card title="Prediction interval" className="lg:col-span-2">
                <p className="text-sm text-slate-600 dark:text-slate-300">
                  Split conformal intervals with nominal coverage {fmtMetric(data.interval_method.nominal_coverage, 2)} and half-width q = {fmtNum(data.interval_method.q, 4)}. Measured coverage on the test set: {fmtMetric(data.interval_method.test_empirical_coverage, 3)} (validation calibration rows: {data.interval_method.calibration_rows ?? "—"}). Intervals are for individual predictions.
                </p>
              </Card>
            )}
          </>
        )}
      </div>

      {isClassification && Array.isArray(testDetails.per_class) && testDetails.per_class.length > 0 && (
        <Card title="Per-class test metrics" bodyClassName="p-0">
          <DataTable
            columns={["Class", "Precision", "Recall", "F1", "Support"]}
            rows={testDetails.per_class.map((r: any) => [r.class ?? r.label ?? r.name, fmtMetric(r.precision, 3), fmtMetric(r.recall, 3), fmtMetric(r["f1-score"] ?? r.f1, 3), r.support ?? "—"])}
          />
        </Card>
      )}

      <div>
        <h2 className="mb-3 text-base font-semibold">Fairness &amp; bias checks</h2>
        <FairnessTable fairness={data.fairness} />
      </div>
    </div>
  );
}

export default function AnalyticsPage() {
  const { modelId } = useParams();
  const [models, setModels] = useState<any[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (modelId) return;
    let active = true;
    (async () => {
      try {
        const res = await api<any>("/models?limit=100");
        if (active) setModels(res.items || []);
      } catch (err) {
        if (active) setError(errorMessage(err));
      }
    })();
    return () => {
      active = false;
    };
  }, [modelId]);

  if (!modelId) {
    return (
      <div>
        <PageHeader title="Analytics" description="Choose a model to see its test-set charts. Charts show stored results only." />
        {error && <Alert tone="danger">{error}</Alert>}
        {!models && !error && <LoadingBlock />}
        {models && models.length === 0 && (
          <Card><EmptyState title="No models yet" description="Train a model first, then its charts appear here." action={<Link to="/datasets" className="rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-white hover:bg-brand-700">Go to datasets</Link>} /></Card>
        )}
        {models && models.length > 0 && (
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {models.map((m) => (
              <div key={m.id} className="card p-4">
                <Link to={`/models/${m.id}/analytics`} className="font-semibold text-brand-700 hover:underline dark:text-brand-300">{m.name}</Link>
                <div className="mt-1 text-xs text-slate-500 dark:text-slate-400">{titleCase(m.task_type)} · target {m.target_column} · {m.display_algorithm || m.algorithm}</div>
                <div className="mt-2 text-sm">Test {m.primary_metric}: <span className="font-mono font-medium">{fmtMetric(m.test_primary_value)}</span></div>
              </div>
            ))}
          </div>
        )}
      </div>
    );
  }

  return (
    <div>
      <PageHeader
        title="Model Analytics"
        description="Charts for explanations, test-set performance, calibration and fairness. Every chart has a data-table alternative."
        actions={<Link to={`/models/${modelId}`} className="rounded-lg border border-slate-300 px-3 py-2 text-sm font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800">Model details</Link>}
      />
      <AnalyticsBody entityId={modelId} />
    </div>
  );
}
