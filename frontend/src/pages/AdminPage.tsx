import { useCallback, useEffect, useState } from "react";
import { Alert, Badge, Button, Card, EmptyState, LoadingBlock, Modal, PageHeader, StatCard, Tabs } from "../components/ui";
import { DataTable } from "../components/DataTable";
import { api, errorMessage } from "../services/api";
import { fmtBytes, fmtDate, fmtNum, statusTone } from "../utils/format";

const QUOTA_FIELDS: { key: string; label: string }[] = [
  { key: "max_datasets", label: "Max datasets" },
  { key: "training_jobs_per_day", label: "Training jobs per day" },
  { key: "concurrent_jobs_per_user", label: "Concurrent jobs per user" },
  { key: "batch_max_rows", label: "Batch max rows" },
  { key: "max_upload_mb", label: "Max upload size (MB)" },
  { key: "storage_bytes", label: "Storage limit (bytes)" },
];

export default function AdminPage() {
  const [tab, setTab] = useState("overview");
  const [error, setError] = useState<string | null>(null);

  // overview
  const [metrics, setMetrics] = useState<any | null>(null);

  // users
  const [users, setUsers] = useState<any[]>([]);
  const [usersCursor, setUsersCursor] = useState<string | null>(null);
  const [usersLoading, setUsersLoading] = useState(false);
  const [q, setQ] = useState("");
  const [quotaTarget, setQuotaTarget] = useState<any | null>(null);
  const [quotaFields, setQuotaFields] = useState<Record<string, string>>({});
  const [quotaBusy, setQuotaBusy] = useState(false);
  const [quotaError, setQuotaError] = useState<string | null>(null);
  const [statusTarget, setStatusTarget] = useState<any | null>(null);
  const [statusNext, setStatusNext] = useState<"active" | "disabled">("disabled");
  const [statusReason, setStatusReason] = useState("");
  const [statusBusy, setStatusBusy] = useState(false);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [usersNotice, setUsersNotice] = useState<string | null>(null);

  // audit
  const [logs, setLogs] = useState<any[]>([]);
  const [logsCursor, setLogsCursor] = useState<string | null>(null);
  const [logsLoading, setLogsLoading] = useState(false);
  const [actionFilter, setActionFilter] = useState("");
  const [actorFilter, setActorFilter] = useState("");

  // flags
  const [flags, setFlags] = useState<any[]>([]);
  const [flagsLoading, setFlagsLoading] = useState(false);
  const [flagBusy, setFlagBusy] = useState<string | null>(null);
  const [flagError, setFlagError] = useState<string | null>(null);

  const loadMetrics = useCallback(async () => {
    try {
      setMetrics(await api<any>("/admin/metrics"));
      setError(null);
    } catch (err) {
      setError(errorMessage(err));
    }
  }, []);

  const loadUsers = useCallback(async (cursor?: string | null) => {
    setUsersLoading(true);
    setError(null);
    try {
      const params = new URLSearchParams({ limit: "20" });
      if (cursor) params.set("cursor", cursor);
      if (q.trim()) params.set("q", q.trim());
      const res = await api<any>(`/admin/users?${params.toString()}`);
      setUsers((prev) => (cursor ? [...prev, ...(res.items || [])] : res.items || []));
      setUsersCursor(res.next_cursor || null);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setUsersLoading(false);
    }
  }, [q]);

  const loadLogs = useCallback(async (cursor?: string | null) => {
    setLogsLoading(true);
    setError(null);
    try {
      const params = new URLSearchParams({ limit: "50" });
      if (cursor) params.set("cursor", cursor);
      if (actionFilter.trim()) params.set("action", actionFilter.trim());
      if (actorFilter.trim()) params.set("actor_user_id", actorFilter.trim());
      const res = await api<any>(`/admin/audit-logs?${params.toString()}`);
      setLogs((prev) => (cursor ? [...prev, ...(res.items || [])] : res.items || []));
      setLogsCursor(res.next_cursor || null);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLogsLoading(false);
    }
  }, [actionFilter, actorFilter]);

  const loadFlags = useCallback(async () => {
    setFlagsLoading(true);
    setError(null);
    try {
      const res = await api<any>("/admin/feature-flags");
      setFlags(res.flags || []);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setFlagsLoading(false);
    }
  }, []);

  useEffect(() => {
    if (tab === "overview") loadMetrics();
    if (tab === "users") loadUsers();
    if (tab === "audit") loadLogs();
    if (tab === "flags") loadFlags();
  }, [tab, loadMetrics, loadUsers, loadLogs, loadFlags]);

  const openQuota = (u: any) => {
    setQuotaTarget(u);
    setQuotaError(null);
    const fields: Record<string, string> = {};
    for (const f of QUOTA_FIELDS) {
      const v = u.quota_override?.[f.key];
      fields[f.key] = v === undefined || v === null ? "" : String(v);
    }
    setQuotaFields(fields);
  };

  const saveQuota = async () => {
    if (!quotaTarget) return;
    setQuotaBusy(true);
    setQuotaError(null);
    try {
      const override: Record<string, number> = {};
      for (const f of QUOTA_FIELDS) {
        const raw = (quotaFields[f.key] || "").trim();
        if (raw === "") continue;
        const n = Number(raw);
        if (!Number.isFinite(n) || n < 0) {
          setQuotaError(`${f.label} must be a non-negative whole number.`);
          setQuotaBusy(false);
          return;
        }
        override[f.key] = Math.round(n);
      }
      await api(`/admin/users/${quotaTarget.id}/quota`, { method: "PATCH", body: { quota_override: override } });
      const name = quotaTarget.name;
      setQuotaTarget(null);
      setUsersNotice(`Quota updated for ${name}.`);
      await loadUsers();
    } catch (err) {
      setQuotaError(errorMessage(err));
    } finally {
      setQuotaBusy(false);
    }
  };

  const openStatus = (u: any, next: "active" | "disabled") => {
    setStatusTarget(u);
    setStatusNext(next);
    setStatusReason("");
    setStatusError(null);
  };

  const saveStatus = async () => {
    if (!statusTarget) return;
    setStatusBusy(true);
    setStatusError(null);
    try {
      const res = await api<any>(`/admin/users/${statusTarget.id}/status`, { method: "PATCH", body: { status: statusNext, reason: statusReason.trim() || null } });
      setUsersNotice(
        statusNext === "disabled"
          ? `${statusTarget.name} was disabled. ${res.sessions_revoked ?? 0} active session(s) were revoked.`
          : `${statusTarget.name} was re-enabled.`
      );
      setStatusTarget(null);
      await loadUsers();
    } catch (err) {
      setStatusError(errorMessage(err));
    } finally {
      setStatusBusy(false);
    }
  };

  const toggleFlag = async (flag: any) => {
    setFlagBusy(flag.key);
    setFlagError(null);
    try {
      const res = await api<any>(`/admin/feature-flags/${flag.key}`, { method: "PATCH", body: { enabled: !flag.enabled } });
      setFlags(res.flags || []);
    } catch (err) {
      setFlagError(errorMessage(err));
    } finally {
      setFlagBusy(null);
    }
  };

  return (
    <div>
      <PageHeader title="Admin Console" description="Platform metrics, user management, audit logs and feature flags. Every admin action is written to the audit log." />

      <Tabs
        tabs={[
          { id: "overview", label: "Overview" },
          { id: "users", label: "Users & quotas" },
          { id: "audit", label: "Audit logs" },
          { id: "flags", label: "Feature flags" },
        ]}
        active={tab}
        onChange={(t) => { setError(null); setTab(t); }}
      />

      {error && <Alert tone="danger" className="mt-4">{error}</Alert>}

      <div className="mt-5 space-y-5">
        {tab === "overview" && (
          <>
            {!metrics ? (
              <LoadingBlock />
            ) : (
              <>
                <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                  <StatCard label="Users" value={metrics.users.total} hint={`${metrics.users.active} active · ${metrics.users.admins} admin · ${metrics.users.verified} verified`} />
                  <StatCard label="Datasets" value={metrics.datasets} />
                  <StatCard label="Models" value={metrics.models} />
                  <StatCard label="Audit log entries" value={Number(metrics.audit_logs).toLocaleString()} />
                  <StatCard label="Predictions (single)" value={metrics.predictions} />
                  <StatCard label="Prediction batches" value={metrics.prediction_batches} />
                  <StatCard label="Reports" value={metrics.reports} />
                  <StatCard label="Environment" value={metrics.environment} hint={`Uptime ${fmtNum(metrics.uptime_seconds, 0)} s`} />
                </div>
                <Card title="Training jobs by status">
                  {Object.keys(metrics.training_jobs || {}).length === 0 ? (
                    <p className="text-sm text-slate-500 dark:text-slate-400">No training jobs have been created yet.</p>
                  ) : (
                    <DataTable
                      dense
                      columns={["Status", "Jobs"]}
                      rows={Object.entries(metrics.training_jobs).map(([k, v]) => [<Badge key="s" tone={statusTone(k)}>{k}</Badge>, v as number])}
                    />
                  )}
                  <p className="mt-2 text-xs text-slate-500 dark:text-slate-400">Active jobs right now: {metrics.active_training_jobs}</p>
                </Card>
              </>
            )}
          </>
        )}

        {tab === "users" && (
          <>
            {usersNotice && <Alert tone="success">{usersNotice}</Alert>}
            <Card
              title="Users"
              subtitle="Search by name or email. Quota overrides apply to all limits immediately; empty fields use platform defaults."
              actions={
                <form onSubmit={(e) => { e.preventDefault(); loadUsers(); }} className="flex gap-2">
                  <label htmlFor="adm-q" className="sr-only">Search users</label>
                  <input id="adm-q" className="input w-56" placeholder="Search name or email…" value={q} onChange={(e) => setQ(e.target.value)} />
                  <Button type="submit" variant="secondary" size="sm">Search</Button>
                </form>
              }
              bodyClassName="p-0"
            >
              {usersLoading && users.length === 0 ? (
                <LoadingBlock />
              ) : (
                <>
                  <DataTable
                    columns={["User", "Role", "Status", "Verified", "Datasets", "Models", "Jobs", "Created", "Actions"]}
                    rows={users.map((u) => [
                      <div key="u">
                        <div className="font-medium">{u.name}</div>
                        <div className="text-xs text-slate-500">{u.email}</div>
                        <div className="font-mono text-[10px] text-slate-400">{u.id}</div>
                      </div>,
                      <Badge key="r" tone={u.role === "admin" ? "violet" : "slate"}>{u.role}</Badge>,
                      <Badge key="s" tone={statusTone(u.status)}>{u.status}</Badge>,
                      u.email_verified ? "Yes" : "No",
                      u.datasets,
                      u.models,
                      u.jobs,
                      fmtDate(u.created_at, false),
                      <div key="a" className="flex flex-wrap gap-1.5">
                        <button type="button" onClick={() => { setUsersNotice(null); openQuota(u); }} className="rounded-md border border-slate-300 px-2 py-1 text-xs font-medium hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800">Quota</button>
                        {u.status === "active" ? (
                          <button type="button" onClick={() => { setUsersNotice(null); openStatus(u, "disabled"); }} className="rounded-md border border-rose-200 px-2 py-1 text-xs font-medium text-rose-700 hover:bg-rose-50 dark:border-rose-500/30 dark:text-rose-300 dark:hover:bg-rose-500/10">Disable</button>
                        ) : (
                          <button type="button" onClick={() => { setUsersNotice(null); openStatus(u, "active"); }} className="rounded-md border border-emerald-200 px-2 py-1 text-xs font-medium text-emerald-700 hover:bg-emerald-50 dark:border-emerald-500/30 dark:text-emerald-300 dark:hover:bg-emerald-500/10">Enable</button>
                        )}
                      </div>,
                    ])}
                    empty="No users match this search."
                  />
                  {usersCursor && (
                    <div className="flex justify-center border-t border-slate-200 p-4 dark:border-slate-800">
                      <Button variant="secondary" loading={usersLoading} onClick={() => loadUsers(usersCursor)}>Load more</Button>
                    </div>
                  )}
                </>
              )}
            </Card>
          </>
        )}

        {tab === "audit" && (
          <Card
            title="Audit logs"
            subtitle="Most recent first. IP addresses are stored as hashes only."
            actions={
              <form onSubmit={(e) => { e.preventDefault(); loadLogs(); }} className="flex flex-wrap gap-2">
                <label htmlFor="adm-action" className="sr-only">Filter by action</label>
                <input id="adm-action" className="input w-48" placeholder="Action, e.g. auth.login" value={actionFilter} onChange={(e) => setActionFilter(e.target.value)} />
                <label htmlFor="adm-actor" className="sr-only">Filter by actor user id</label>
                <input id="adm-actor" className="input w-56" placeholder="Actor user id" value={actorFilter} onChange={(e) => setActorFilter(e.target.value)} />
                <Button type="submit" variant="secondary" size="sm">Filter</Button>
              </form>
            }
            bodyClassName="p-0"
          >
            {logsLoading && logs.length === 0 ? (
              <LoadingBlock />
            ) : logs.length === 0 ? (
              <div className="p-5"><EmptyState title="No audit log entries" description="Try a different filter." /></div>
            ) : (
              <>
                <DataTable
                  columns={["When", "Action", "Actor", "Resource", "Outcome", "Metadata", "Request"]}
                  rows={logs.map((l) => [
                    <span key="w" className="whitespace-nowrap text-xs">{fmtDate(l.created_at)}</span>,
                    <span key="a" className="font-mono text-xs">{l.action}</span>,
                    <span key="ac" className="font-mono text-[10px]">{l.actor_user_id || "—"}</span>,
                    <span key="r" className="text-xs">{l.resource_type || "—"}{l.resource_id ? <span className="block font-mono text-[10px] text-slate-400">{l.resource_id}</span> : null}</span>,
                    <Badge key="o" tone={l.outcome === "failure" ? "red" : "slate"}>{l.outcome || "success"}</Badge>,
                    <span key="m" className="block max-w-[260px] truncate font-mono text-[11px]" title={JSON.stringify(l.metadata)}>{JSON.stringify(l.metadata || {})}</span>,
                    <span key="req" className="font-mono text-[10px] text-slate-400">{l.request_id || "—"}</span>,
                  ])}
                />
                {logsCursor && (
                  <div className="flex justify-center border-t border-slate-200 p-4 dark:border-slate-800">
                    <Button variant="secondary" loading={logsLoading} onClick={() => loadLogs(logsCursor)}>Load more</Button>
                  </div>
                )}
              </>
            )}
          </Card>
        )}

        {tab === "flags" && (
          <Card title="Feature flags" subtitle="v1.1 features can be switched. v2/v3 domain engines are blocked by design until their gates and legal reviews are complete.">
            {flagError && <Alert tone="danger" className="mb-3">{flagError}</Alert>}
            {flagsLoading && flags.length === 0 ? (
              <LoadingBlock />
            ) : (
              <DataTable
                columns={["Flag", "Enabled", "Updated", "Action", "Note"]}
                rows={flags.map((f) => [
                  <span key="k" className="font-mono text-xs">{f.key}</span>,
                  <Badge key="e" tone={f.enabled ? "green" : "slate"}>{f.enabled ? "On" : "Off"}</Badge>,
                  f.updated_at ? fmtDate(f.updated_at, false) : "—",
                  <Button
                    key="b"
                    size="sm"
                    variant={f.enabled ? "secondary" : "primary"}
                    loading={flagBusy === f.key}
                    disabled={f.key.startsWith("domain_")}
                    title={f.key.startsWith("domain_") ? "Domain engines cannot be enabled in v1.0." : undefined}
                    onClick={() => toggleFlag(f)}
                  >{f.enabled ? "Turn off" : "Turn on"}</Button>,
                  <span key="n" className="text-xs text-slate-500 dark:text-slate-400">{f.key.startsWith("domain_") ? "v2 domain engine — cannot be enabled in v1.0" : f.key === "what_if_analysis" ? "v1.1 feature" : f.key === "mfa_totp" ? "v1.1 security feature" : f.key === "onnx_serving" ? "v1.1 serving option" : "Platform feature"}</span>,
                ])}
              />
            )}
          </Card>
        )}
      </div>

      <Modal
        open={Boolean(quotaTarget)}
        title={`Quota override · ${quotaTarget?.name || ""}`}
        onClose={() => { if (!quotaBusy) setQuotaTarget(null); }}
        footer={
          <>
            <Button variant="secondary" disabled={quotaBusy} onClick={() => setQuotaTarget(null)}>Cancel</Button>
            <Button loading={quotaBusy} onClick={saveQuota}>Save quota</Button>
          </>
        }
      >
        <div className="space-y-3">
          {quotaError && <Alert tone="danger">{quotaError}</Alert>}
          <p className="text-xs text-slate-500 dark:text-slate-400">Leave a field empty to use the platform default. Values apply immediately to new requests.</p>
          <div className="grid gap-3 sm:grid-cols-2">
            {QUOTA_FIELDS.map((f) => (
              <div key={f.key}>
                <label htmlFor={`q-${f.key}`} className="label">{f.label}</label>
                <input
                  id={`q-${f.key}`}
                  className="input"
                  type="number"
                  min="0"
                  step="1"
                  placeholder="Default"
                  value={quotaFields[f.key] ?? ""}
                  onChange={(e) => setQuotaFields((p) => ({ ...p, [f.key]: e.target.value }))}
                />
                {f.key === "storage_bytes" && quotaFields[f.key] ? <p className="mt-1 text-[11px] text-slate-400">{fmtBytes(quotaFields[f.key])}</p> : null}
              </div>
            ))}
          </div>
        </div>
      </Modal>

      <Modal
        open={Boolean(statusTarget)}
        title={statusNext === "disabled" ? `Disable ${statusTarget?.name}?` : `Enable ${statusTarget?.name}?`}
        onClose={() => { if (!statusBusy) setStatusTarget(null); }}
        footer={
          <>
            <Button variant="secondary" disabled={statusBusy} onClick={() => setStatusTarget(null)}>Cancel</Button>
            <Button variant={statusNext === "disabled" ? "danger" : "success"} loading={statusBusy} onClick={saveStatus}>{statusNext === "disabled" ? "Disable user" : "Enable user"}</Button>
          </>
        }
      >
        <div className="space-y-3">
          {statusError && <Alert tone="danger">{statusError}</Alert>}
          <p className="text-sm text-slate-600 dark:text-slate-300">
            {statusNext === "disabled"
              ? "Disabling the account signs the user out immediately and blocks sign-in and API access. Their data stays intact."
              : "Enabling the account lets the user sign in again. Existing sessions were revoked when the account was disabled."}
          </p>
          <div>
            <label htmlFor="st-reason" className="label">Reason (stored in the audit log)</label>
            <input id="st-reason" className="input" maxLength={300} value={statusReason} onChange={(e) => setStatusReason(e.target.value)} placeholder="e.g. Abuse report #123" />
          </div>
        </div>
      </Modal>
    </div>
  );
}
