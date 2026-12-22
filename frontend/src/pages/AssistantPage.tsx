import { useEffect, useRef, useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { Alert, Badge, Button, Card, PageHeader } from "../components/ui";
import { api, errorMessage } from "../services/api";

const SUGGESTED = [
  "Summarize my model",
  "Which model performed better?",
  "What are the most important features?",
  "What are the limitations?",
  "Explain the uncertainty",
  "Why did my model predict this result?",
];

type Message = { role: "user" | "assistant"; text: string; meta?: any; error?: boolean };

export default function AssistantPage() {
  const [status, setStatus] = useState<any | null>(null);
  const [models, setModels] = useState<any[]>([]);
  const [datasets, setDatasets] = useState<any[]>([]);
  const [contextMode, setContextMode] = useState<"auto" | "model" | "dataset">("auto");
  const [modelId, setModelId] = useState("");
  const [datasetId, setDatasetId] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const [st, mo, ds] = await Promise.all([api<any>("/assistant/status"), api<any>("/models?limit=100"), api<any>("/datasets?limit=100")]);
        if (!active) return;
        setStatus(st);
        setModels(mo.items || []);
        setDatasets(ds.items || []);
        if ((mo.items || []).length > 0) setModelId(mo.items[0].id);
        if ((ds.items || []).length > 0) setDatasetId(ds.items[0].id);
      } catch (err) {
        if (active) setError(errorMessage(err));
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, busy]);

  const send = async (text?: string) => {
    const message = (text ?? input).trim();
    if (!message || busy) return;
    setError(null);
    setMessages((m) => [...m, { role: "user", text: message }]);
    setInput("");
    setBusy(true);
    try {
      const body: any = { message };
      if (contextMode === "model" && modelId) body.model_id = modelId;
      if (contextMode === "dataset" && datasetId) body.dataset_id = datasetId;
      const res = await api<any>("/assistant/chat", { method: "POST", body });
      setMessages((m) => [...m, { role: "assistant", text: res.answer, meta: res }]);
    } catch (err) {
      const msg = errorMessage(err);
      setError(msg);
      setMessages((m) => [...m, { role: "assistant", text: `The request failed: ${msg}`, error: true }]);
    } finally {
      setBusy(false);
    }
  };

  const submit = (e: FormEvent) => {
    e.preventDefault();
    send();
  };

  return (
    <div>
      <PageHeader
        title="AI Assistant"
        description="Ask questions about your stored model and dataset results. Answers come from deterministic templates by default and use stored facts only — never raw dataset rows."
      />

      <div className="grid gap-5 lg:grid-cols-3">
        <div className="lg:col-span-2">
          <Card title="Conversation" subtitle="Answers are explanations of stored results. They are not new analyses." bodyClassName="p-0">
            <div className="flex h-[52vh] min-h-[320px] flex-col overflow-y-auto bg-slate-50/60 p-4 dark:bg-slate-950/40">
              {messages.length === 0 && (
                <div className="m-auto max-w-md text-center">
                  <p className="text-sm text-slate-500 dark:text-slate-400">Ask a question below, or choose one of the suggestions. Answers use only structured facts: metrics, split details, feature names, warnings and limitations.</p>
                </div>
              )}
              <div className="space-y-4">
                {messages.map((m, i) => (
                  <div key={i} className={`flex ${m.role === "user" ? "justify-end" : "justify-start"}`}>
                    <div className={`max-w-[90%] rounded-xl px-4 py-3 text-sm ${m.role === "user" ? "bg-brand-600 text-white" : m.error ? "border border-rose-200 bg-rose-50 text-rose-800 dark:border-rose-500/30 dark:bg-rose-500/10 dark:text-rose-200" : "border border-slate-200 bg-white text-slate-800 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"}`}>
                      <div className="whitespace-pre-wrap leading-relaxed">{m.text}</div>
                      {m.meta && (
                        <div className="mt-2 space-y-1 border-t border-slate-200 pt-2 text-xs text-slate-500 dark:border-slate-700 dark:text-slate-400">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <Badge tone={m.meta.ai_assisted ? "violet" : "green"}>{m.meta.ai_assisted ? "AI-assisted draft" : "Deterministic template"}</Badge>
                            {m.meta.intent && <Badge tone="slate">{String(m.meta.intent).replace(/_/g, " ")}</Badge>}
                            {m.meta.llm_fallback_reason && <Badge tone="amber">Template fallback</Badge>}
                          </div>
                          {m.meta.llm_fallback_reason && <div>AI draft rejected: {m.meta.llm_fallback_reason}</div>}
                          {m.meta.disclaimer && <div>{m.meta.disclaimer}</div>}
                        </div>
                      )}
                    </div>
                  </div>
                ))}
                {busy && <div className="text-xs text-slate-500 dark:text-slate-400">Building an answer from stored facts…</div>}
                <div ref={bottomRef} />
              </div>
            </div>
            <form onSubmit={submit} className="border-t border-slate-200 p-4 dark:border-slate-800">
              {error && <Alert tone="danger" className="mb-3">{error}</Alert>}
              <div className="flex flex-wrap gap-2">
                <label htmlFor="asst-input" className="sr-only">Your question</label>
                <textarea
                  id="asst-input"
                  className="input min-h-[46px] flex-1 resize-y"
                  rows={1}
                  maxLength={2000}
                  placeholder="Ask about your model, e.g. “What are the limitations?”"
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.shiftKey) {
                      e.preventDefault();
                      send();
                    }
                  }}
                />
                <Button type="submit" loading={busy} disabled={!input.trim()}>Send</Button>
              </div>
              <p className="mt-2 text-xs text-slate-500 dark:text-slate-400">Press Enter to send, Shift+Enter for a new line. Chat messages are not stored beyond the audit record (intent and method only).</p>
            </form>
          </Card>
        </div>

        <div className="space-y-5">
          <Card title="Assistant mode">
            {status ? (
              <div className="space-y-3 text-sm">
                <div className="flex flex-wrap items-center gap-2">
                  <Badge tone="green">Default: deterministic templates</Badge>
                </div>
                <div>
                  <div className="text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">LLM provider on server</div>
                  <div className="mt-0.5">{status.llm_configured ? `Configured (${status.llm_model || "model"})` : "Not configured — templates only"}</div>
                </div>
                <div>
                  <div className="text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">LLM enabled for your account</div>
                  <div className="mt-0.5">{status.llm_enabled_for_user ? "Opted in" : "Off (opt-in only)"}</div>
                </div>
                <p className="text-xs text-slate-500 dark:text-slate-400">{status.note}</p>
                {status.llm_enabled_for_user && !status.llm_configured && (
                  <Alert tone="warning">You opted in, but the server has no LLM provider configured. Templates are used.</Alert>
                )}
                <Link to="/settings" className="text-xs font-medium text-brand-600 hover:underline dark:text-brand-400">Change AI-assisted preference in Settings</Link>
              </div>
            ) : (
              <p className="text-sm text-slate-500">Checking assistant status…</p>
            )}
          </Card>

          <Card title="Context for answers">
            <div className="space-y-3">
              <div>
                <label htmlFor="ctx-mode" className="label">Use context</label>
                <select id="ctx-mode" className="input" value={contextMode} onChange={(e) => setContextMode(e.target.value as any)}>
                  <option value="auto">Automatic (latest model, else latest dataset)</option>
                  <option value="model">Specific model</option>
                  <option value="dataset">Specific dataset</option>
                </select>
              </div>
              {contextMode === "model" && (
                <div>
                  <label htmlFor="ctx-model" className="label">Model</label>
                  <select id="ctx-model" className="input" value={modelId} onChange={(e) => setModelId(e.target.value)}>
                    {models.length === 0 && <option value="">No models</option>}
                    {models.map((m) => <option key={m.id} value={m.id}>{m.name} ({m.target_column})</option>)}
                  </select>
                </div>
              )}
              {contextMode === "dataset" && (
                <div>
                  <label htmlFor="ctx-dataset" className="label">Dataset</label>
                  <select id="ctx-dataset" className="input" value={datasetId} onChange={(e) => setDatasetId(e.target.value)}>
                    {datasets.length === 0 && <option value="">No datasets</option>}
                    {datasets.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
                  </select>
                </div>
              )}
            </div>
          </Card>

          <Card title="Suggested questions">
            <div className="flex flex-wrap gap-2">
              {SUGGESTED.map((q) => (
                <button
                  key={q}
                  type="button"
                  disabled={busy}
                  onClick={() => send(q)}
                  className="rounded-full border border-slate-300 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
                >
                  {q}
                </button>
              ))}
            </div>
            <p className="mt-3 text-xs text-slate-500 dark:text-slate-400">“Why did my model predict this result?” uses your most recent saved prediction for the chosen model.</p>
          </Card>
        </div>
      </div>
    </div>
  );
}
