import { Link } from "react-router-dom";
import { useAuth } from "../context/AuthContext";

const features = [
  {
    title: "AutoML with a mandatory baseline",
    body: "Every job compares candidate models against simple dummy baselines on validation data. If nothing beats the baseline reliably, PredictIQ says so and does not create a model.",
  },
  {
    title: "Honest evaluation",
    body: "Train, validation and test sets are separated. The test set is touched once, after model selection, and every metric is reported with its split.",
  },
  {
    title: "Explainable results",
    body: "SHAP-based global and local explanations show which features push a prediction up or down. Explanations describe the model, not real-world causes.",
  },
  {
    title: "Uncertainty, not false confidence",
    body: "Classification shows model-estimated probabilities. Regression shows conformal prediction intervals with measured coverage.",
  },
  {
    title: "Predictions you can audit",
    body: "Single predictions, batch CSV/Excel scoring with out-of-distribution warnings and drift checks, and a full prediction history you can delete.",
  },
  {
    title: "Reports and privacy controls",
    body: "Export PDF, Excel and CSV reports. Deterministic summaries are the default; AI-assisted text is opt-in and never receives raw rows. Export or delete your data anytime.",
  },
];

const steps = [
  { n: "1", title: "Upload a dataset", body: "CSV, TSV or Excel up to 50 MB. PredictIQ profiles it, flags sensitive columns, duplicates and leakage risks." },
  { n: "2", title: "Confirm task and target", body: "You pick classification or regression and the target column. PredictIQ only suggests, with reasons." },
  { n: "3", title: "Train and compare", body: "Candidate models are tuned and compared against dummy baselines on validation data. You see the whole comparison table." },
  { n: "4", title: "Predict, explain and report", body: "Score one row or a batch, review SHAP explanations and warnings, then download a report with the stored numbers." },
];

export default function LandingPage() {
  const { user } = useAuth();
  return (
    <div>
      <section className="relative overflow-hidden border-b border-slate-200 bg-gradient-to-b from-brand-50 via-white to-white dark:border-slate-800 dark:from-brand-950/40 dark:via-slate-950 dark:to-slate-950">
        <div className="mx-auto grid max-w-6xl gap-10 px-4 py-16 lg:grid-cols-2 lg:items-center lg:py-24">
          <div>
            <span className="inline-flex items-center rounded-full border border-brand-200 bg-white px-3 py-1 text-xs font-medium text-brand-700 dark:border-brand-500/30 dark:bg-slate-900 dark:text-brand-300">
              v1.0 · Classification &amp; Regression on tabular data
            </span>
            <h1 className="mt-4 text-4xl font-bold tracking-tight text-slate-900 dark:text-slate-50 sm:text-5xl">
              Machine learning you can <span className="text-brand-600 dark:text-brand-400">understand and defend</span>.
            </h1>
            <p className="mt-4 max-w-xl text-lg text-slate-600 dark:text-slate-300">
              Upload tabular data. Train models against a real baseline. See honest metrics on a held-out test set, explain predictions, and download reports — without writing code.
            </p>
            <div className="mt-7 flex flex-wrap gap-3">
              {user ? (
                <Link to="/dashboard" className="rounded-lg bg-brand-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm hover:bg-brand-700">Open dashboard</Link>
              ) : (
                <>
                  <Link to="/register" className="rounded-lg bg-brand-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm hover:bg-brand-700">Create free account</Link>
                  <Link to="/login" className="rounded-lg border border-slate-300 bg-white px-5 py-2.5 text-sm font-semibold text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100 dark:hover:bg-slate-800">Sign in</Link>
                </>
              )}
              <Link to="/help" className="rounded-lg px-5 py-2.5 text-sm font-semibold text-brand-700 hover:bg-brand-50 dark:text-brand-300 dark:hover:bg-slate-800">How it works</Link>
            </div>
            <p className="mt-4 text-xs text-slate-500 dark:text-slate-400">
              No fabricated metrics. If a model cannot beat the baseline, PredictIQ tells you instead of inventing a result.
            </p>
          </div>
          <div className="card overflow-hidden p-0 shadow-lg">
            <div className="flex items-center gap-1.5 border-b border-slate-200 bg-slate-50 px-4 py-2.5 dark:border-slate-800 dark:bg-slate-800/60">
              <span className="h-2.5 w-2.5 rounded-full bg-rose-400" />
              <span className="h-2.5 w-2.5 rounded-full bg-amber-400" />
              <span className="h-2.5 w-2.5 rounded-full bg-emerald-400" />
              <span className="ml-2 text-xs text-slate-500 dark:text-slate-400">Model comparison · validation split</span>
            </div>
            <div className="space-y-3 p-5 text-sm">
              {[
                { name: "Gradient Boosting", score: "0.912", w: "92%", tone: "bg-emerald-500", tag: "Selected" },
                { name: "Random Forest", score: "0.905", w: "91%", tone: "bg-brand-500", tag: "" },
                { name: "Logistic Regression", score: "0.889", w: "89%", tone: "bg-brand-400", tag: "" },
                { name: "Dummy (most frequent)", score: "0.500", w: "50%", tone: "bg-slate-400", tag: "Baseline" },
              ].map((row) => (
                <div key={row.name}>
                  <div className="mb-1 flex items-center justify-between gap-2">
                    <span className="font-medium text-slate-700 dark:text-slate-200">
                      {row.name} {row.tag && <span className="ml-1 rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-semibold uppercase text-slate-600 dark:bg-slate-800 dark:text-slate-300">{row.tag}</span>}
                    </span>
                    <span className="font-mono text-xs text-slate-600 dark:text-slate-300">{row.score}</span>
                  </div>
                  <div className="h-2 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                    <div className={`h-full rounded-full ${row.tone}`} style={{ width: row.w }} />
                  </div>
                </div>
              ))}
              <p className="pt-1 text-xs text-slate-500 dark:text-slate-400">Illustration of the comparison view. Your own numbers come from your data.</p>
            </div>
          </div>
        </div>
      </section>

      <section className="mx-auto max-w-6xl px-4 py-14">
        <h2 className="text-2xl font-semibold tracking-tight">Built to avoid the usual traps</h2>
        <p className="mt-2 max-w-2xl text-sm text-slate-600 dark:text-slate-300">Common AutoML tools hide weak results behind a single score. PredictIQ keeps the evidence visible.</p>
        <div className="mt-8 grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
          {features.map((f) => (
            <div key={f.title} className="card p-5">
              <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">{f.title}</h3>
              <p className="mt-2 text-sm leading-relaxed text-slate-600 dark:text-slate-300">{f.body}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="border-y border-slate-200 bg-white py-14 dark:border-slate-800 dark:bg-slate-900/40">
        <div className="mx-auto max-w-6xl px-4">
          <h2 className="text-2xl font-semibold tracking-tight">How it works</h2>
          <div className="mt-8 grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
            {steps.map((s) => (
              <div key={s.n} className="rounded-xl border border-slate-200 p-5 dark:border-slate-800">
                <div className="flex h-8 w-8 items-center justify-center rounded-full bg-brand-600 text-sm font-bold text-white">{s.n}</div>
                <h3 className="mt-3 text-sm font-semibold">{s.title}</h3>
                <p className="mt-1.5 text-sm text-slate-600 dark:text-slate-300">{s.body}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="mx-auto max-w-6xl px-4 py-14">
        <div className="card flex flex-col items-start justify-between gap-6 p-8 lg:flex-row lg:items-center">
          <div>
            <h2 className="text-xl font-semibold">Scope of v1.0</h2>
            <p className="mt-2 max-w-2xl text-sm text-slate-600 dark:text-slate-300">
              Classification and regression only. Time-series forecasting, clustering, anomaly detection, neural networks and domain-specific engines are planned for later versions and are not available yet.
            </p>
          </div>
          <Link to="/register" className="shrink-0 rounded-lg bg-brand-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-brand-700">Start with your data</Link>
        </div>
      </section>
    </div>
  );
}
