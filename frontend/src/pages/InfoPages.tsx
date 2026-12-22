import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Alert, Badge, Card, LoadingBlock, PageHeader } from "../components/ui";
import { api, errorMessage } from "../services/api";

export function LegalPage({ kind }: { kind: "terms" | "privacy" }) {
  const [doc, setDoc] = useState<any | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const res = await api<any>(`/legal/${kind}`, { auth: false });
        if (active) setDoc(res);
      } catch (err) {
        if (active) setError(errorMessage(err));
      }
    })();
    return () => {
      active = false;
    };
  }, [kind]);
  return (
    <div className="mx-auto max-w-3xl px-4 py-10">
      {error && <Alert tone="danger">{error}</Alert>}
      {!doc && !error && <LoadingBlock />}
      {doc && (
        <>
          <h1 className="text-2xl font-semibold tracking-tight">{kind === "terms" ? "Terms of Use" : "Privacy Policy"}</h1>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Version {doc.version} · Effective {doc.effective_date}
          </p>
          <Alert tone="warning" className="mt-4">
            This document is a working draft for a prototype. It is not legal advice. Have a qualified professional review it before a public launch.
          </Alert>
          <div className="card mt-4 p-6">
            <div className="prose-legal">{doc.content}</div>
          </div>
        </>
      )}
    </div>
  );
}

const glossary: { term: string; text: string }[] = [
  { term: "Target column", text: "The column you want to predict. For classification it holds categories; for regression it holds numbers." },
  { term: "Features", text: "The input columns the model uses to make a prediction. Identifier, constant, sensitive and high-cardinality text columns are excluded by default." },
  { term: "Train / validation / test split", text: "The data is split into three parts. Training fits models. Validation selects and tunes the best model. The test set is used once, after selection, to report final metrics." },
  { term: "Baseline (dummy) model", text: "A simple rule such as always predicting the most frequent class or the mean target. A real model is only recommended when it beats the baseline reliably." },
  { term: "Primary metric", text: "The single number used for model selection. Classification uses accuracy when classes are balanced, otherwise F1-macro (multiclass or imbalanced). Regression uses R² with MAE and RMSE reported too." },
  { term: "Cross-validation (CV)", text: "Training data is split into folds; each model is fitted and scored several times. The mean and spread show stability, and CV must confirm any improvement over the baseline." },
  { term: "Reliable improvement", text: "A model is selected only if it beats the baseline on validation by more than the margin (0.01 classification, 0.02 regression), the 95% bootstrap confidence interval of the improvement stays above zero, and CV confirms the improvement." },
  { term: "Calibration", text: "How well predicted probabilities match observed outcomes. When calibration is needed, a Platt (sigmoid) calibration is fitted on validation data." },
  { term: "Prediction interval", text: "For regression, a range for an individual prediction built from split conformal residuals. Nominal coverage is 90%. Measured coverage on the test set is reported next to it." },
  { term: "SHAP explanation", text: "Shapley-value based attribution that shows how much each feature pushed a prediction up or down (local) or which features matter most overall (global). It describes the model, not real-world causes." },
  { term: "Data leakage", text: "When a feature contains information that would not be available at prediction time, or duplicates the target. PredictIQ warns and requires acknowledgement before training." },
  { term: "Out-of-distribution (OOD) input", text: "A value outside the range or categories seen in training. Predictions with OOD inputs are flagged, and you can set the policy to block them in Settings." },
  { term: "Data drift (PSI)", text: "A measure of how much a batch differs from the training distribution. PSI below 0.1 is little shift, 0.1–0.2 moderate, above 0.2 significant. Drift does not prove predictions are wrong." },
  { term: "Fairness check", text: "Per-group metrics (accuracy, selection rate, recall, MAE) on the held-out test set for sensitive columns you select. Small groups give unreliable numbers." },
  { term: "Reproducibility record", text: "The dataset fingerprint, cleaning log, seed, preset, configuration, split, library versions and app version stored with every model." },
];

const faqs = [
  { q: "Why was no model created for my dataset?", a: "The best candidate did not beat the dummy baseline by the required margin, or the bootstrap confidence interval included zero, or cross-validation did not confirm the improvement. The job page lists the exact reasons. More rows, better features or a different target may help." },
  { q: "Which files can I upload?", a: "CSV, TSV, TXT and XLSX files up to 50 MB. Files are parsed as untrusted input, checked for size limits and formula cells, and stored privately for your account only." },
  { q: "Are my raw rows sent to an AI provider?", a: "No. The assistant uses deterministic templates by default. If you opt in to AI-assisted text and the server has a provider configured, only structured stored facts (metrics, settings, feature names) are sent, and every number is checked against those facts." },
  { q: "Can I delete my data?", a: "Yes. Delete datasets, models, predictions and reports individually, or export and delete your whole account in Settings. Deleting a dataset that has models asks whether to delete everything or keep the models." },
];

export function HelpPage() {
  return (
    <div className="mx-auto max-w-4xl px-4 py-10 sm:px-6">
      {location.pathname.startsWith("/app") ? null : null}
      <PageHeader
        title="Help & Glossary"
        description="Plain-language explanations of what PredictIQ does, what its numbers mean and what its limits are."
        actions={<Link to="/register" className="rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-white hover:bg-brand-700">Create account</Link>}
      />
      <div className="space-y-6">
        <Card title="What PredictIQ does (v1.0)" >
          <ul className="list-disc space-y-1.5 pl-5 text-sm text-slate-700 dark:text-slate-300">
            <li>Classification (categories) and regression (numbers) on tabular data.</li>
            <li>Automatic model comparison against dummy baselines, with an honest “no reliable improvement” outcome when nothing beats the baseline.</li>
            <li>Metrics on validation and on a test set that is evaluated once after selection.</li>
            <li>Global and local SHAP explanations, calibration status, prediction intervals for regression.</li>
            <li>Single and batch predictions with OOD warnings and drift checks, and PDF / Excel / CSV reports.</li>
            <li>Not in v1.0: time-series forecasting, clustering, anomaly detection, neural networks, domain engines, MFA, team accounts.</li>
          </ul>
        </Card>

        <Card title="Glossary" subtitle="Click a term to expand.">
          <div className="divide-y divide-slate-200 dark:divide-slate-800">
            {glossary.map((g) => (
              <details key={g.term} className="group py-3">
                <summary className="cursor-pointer list-none text-sm font-medium text-slate-800 dark:text-slate-100">
                  <span className="mr-1 inline-block text-brand-600 transition-transform group-open:rotate-90 dark:text-brand-400">▸</span>
                  {g.term}
                </summary>
                <p className="mt-2 pl-5 text-sm leading-relaxed text-slate-600 dark:text-slate-300">{g.text}</p>
              </details>
            ))}
          </div>
        </Card>

        <Card title="Frequently asked questions">
          <div className="space-y-3">
            {faqs.map((f) => (
              <details key={f.q} className="rounded-lg border border-slate-200 p-4 dark:border-slate-800">
                <summary className="cursor-pointer text-sm font-medium text-slate-800 dark:text-slate-100">{f.q}</summary>
                <p className="mt-2 text-sm leading-relaxed text-slate-600 dark:text-slate-300">{f.a}</p>
              </details>
            ))}
          </div>
        </Card>

        <Card title="Important limits">
          <div className="flex flex-wrap gap-2">
            <Badge tone="amber">Predictions are estimates</Badge>
            <Badge tone="amber">Metrics apply to your data split</Badge>
            <Badge tone="amber">Not professional advice</Badge>
            <Badge tone="amber">High-stakes decisions need human review</Badge>
          </div>
          <p className="mt-3 text-sm leading-relaxed text-slate-600 dark:text-slate-300">
            No model can guarantee 100% accuracy. A good score on your test split does not prove the model will work on future data or other groups of people. Do not use PredictIQ for medical, legal, financial or other professional advice, or for automated decisions about people's rights without qualified review.
          </p>
        </Card>
      </div>
    </div>
  );
}

export function NotFoundPage() {
  return (
    <div className="mx-auto flex max-w-lg flex-col items-center px-4 py-24 text-center">
      <div className="text-6xl font-bold text-brand-600 dark:text-brand-400">404</div>
      <h1 className="mt-3 text-xl font-semibold">This page does not exist</h1>
      <p className="mt-2 text-sm text-slate-500 dark:text-slate-400">The link may be broken, or the page may have moved.</p>
      <div className="mt-6 flex gap-3">
        <Link to="/" className="rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-white hover:bg-brand-700">Go home</Link>
        <Link to="/dashboard" className="rounded-lg border border-slate-300 px-4 py-2 text-sm font-medium dark:border-slate-700">Open dashboard</Link>
      </div>
    </div>
  );
}
