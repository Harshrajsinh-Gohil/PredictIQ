import { useCallback, useEffect, useState, type FormEvent } from "react";
import { useNavigate } from "react-router-dom";
import { Alert, Badge, Button, Card, KeyValue, LoadingBlock, Modal, PageHeader } from "../components/ui";
import { DataTable } from "../components/DataTable";
import { useAuth } from "../context/AuthContext";
import { useTheme } from "../context/ThemeContext";
import { ApiError, api, errorMessage, setAccessToken, validationErrors } from "../services/api";
import { fmtBytes, fmtDate } from "../utils/format";

export default function SettingsPage() {
  const { user, setUser, logout, logoutAll } = useAuth();
  const { theme, setTheme } = useTheme();
  const navigate = useNavigate();

  const [name, setName] = useState(user?.name || "");
  const [profileBusy, setProfileBusy] = useState(false);
  const [profileMsg, setProfileMsg] = useState<string | null>(null);
  const [profileError, setProfileError] = useState<string | null>(null);

  const [oodPolicy, setOodPolicy] = useState(user?.settings?.ood_policy || "warn");
  const [defaultPreset, setDefaultPreset] = useState(user?.settings?.default_preset || "balanced");
  const [llmAssisted, setLlmAssisted] = useState(Boolean(user?.settings?.llm_assisted));
  const [disableAi, setDisableAi] = useState(Boolean(user?.settings?.disable_ai_summaries));
  const [prefBusy, setPrefBusy] = useState(false);
  const [prefMsg, setPrefMsg] = useState<string | null>(null);
  const [prefError, setPrefError] = useState<string | null>(null);
  const [llmConfigured, setLlmConfigured] = useState<boolean | null>(null);

  const [curPw, setCurPw] = useState("");
  const [newPw, setNewPw] = useState("");
  const [confirmPw, setConfirmPw] = useState("");
  const [pwBusy, setPwBusy] = useState(false);
  const [pwMsg, setPwMsg] = useState<string | null>(null);
  const [pwError, setPwError] = useState<string | null>(null);
  const [pwIssues, setPwIssues] = useState<string[]>([]);

  const [sessions, setSessions] = useState<any[]>([]);
  const [sessionsBusy, setSessionsBusy] = useState(false);
  const [sessionsError, setSessionsError] = useState<string | null>(null);
  const [quota, setQuota] = useState<any | null>(null);

  const [exportBusy, setExportBusy] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);

  const [deleteOpen, setDeleteOpen] = useState(false);
  const [deletePw, setDeletePw] = useState("");
  const [deleteAck, setDeleteAck] = useState(false);
  const [deleteBusy, setDeleteBusy] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);

  const loadAux = useCallback(async () => {
    try {
      const [s, q] = await Promise.all([api<any>("/users/me/sessions"), api<any>("/users/me/quota")]);
      setSessions(s.sessions || []);
      setQuota(q);
    } catch (err) {
      setSessionsError(errorMessage(err));
    }
  }, []);

  useEffect(() => {
    loadAux();
    api<any>("/assistant/status").then((s) => setLlmConfigured(Boolean(s.llm_configured))).catch(() => setLlmConfigured(false));
  }, [loadAux]);

  useEffect(() => {
    if (!user) return;
    setName(user.name);
    setOodPolicy(user.settings?.ood_policy || "warn");
    setDefaultPreset(user.settings?.default_preset || "balanced");
    setLlmAssisted(Boolean(user.settings?.llm_assisted));
    setDisableAi(Boolean(user.settings?.disable_ai_summaries));
  }, [user]);

  const saveProfile = async (e: FormEvent) => {
    e.preventDefault();
    setProfileMsg(null);
    setProfileError(null);
    setProfileBusy(true);
    try {
      const res = await api<any>("/users/me", { method: "PATCH", body: { name: name.trim() } });
      setUser(res.user);
      setProfileMsg("Profile updated.");
    } catch (err) {
      setProfileError(errorMessage(err));
    } finally {
      setProfileBusy(false);
    }
  };

  const savePreferences = async (e: FormEvent) => {
    e.preventDefault();
    setPrefMsg(null);
    setPrefError(null);
    setPrefBusy(true);
    try {
      const res = await api<any>("/users/me", {
        method: "PATCH",
        body: { settings: { theme, ood_policy: oodPolicy, default_preset: defaultPreset, llm_assisted: llmAssisted, disable_ai_summaries: disableAi } },
      });
      setUser(res.user);
      setPrefMsg("Preferences saved.");
    } catch (err) {
      setPrefError(errorMessage(err));
    } finally {
      setPrefBusy(false);
    }
  };

  const changePassword = async (e: FormEvent) => {
    e.preventDefault();
    setPwMsg(null);
    setPwError(null);
    setPwIssues([]);
    if (newPw !== confirmPw) {
      setPwError("New passwords do not match.");
      return;
    }
    setPwBusy(true);
    try {
      const res = await api<any>("/auth/change-password", { method: "POST", body: { current_password: curPw, new_password: newPw } });
      setPwMsg(res.message || "Password changed. Other sessions were signed out.");
      setCurPw("");
      setNewPw("");
      setConfirmPw("");
      await loadAux();
    } catch (err) {
      setPwError(errorMessage(err));
      setPwIssues(validationErrors(err));
    } finally {
      setPwBusy(false);
    }
  };

  const revokeSession = async (id: string) => {
    setSessionsError(null);
    try {
      await api(`/users/me/sessions/${id}`, { method: "DELETE" });
      await loadAux();
    } catch (err) {
      setSessionsError(errorMessage(err));
    }
  };

  const revokeAll = async () => {
    if (!window.confirm("Sign out all other devices? You will need to sign in again on those devices.")) return;
    setSessionsBusy(true);
    setSessionsError(null);
    try {
      await api("/auth/logout-all", { method: "POST", headers: { "X-Requested-With": "PredictIQ" } });
      setSessions([]);
      await loadAux();
    } catch (err) {
      setSessionsError(errorMessage(err));
    } finally {
      setSessionsBusy(false);
    }
  };

  const exportData = async () => {
    setExportError(null);
    setExportBusy(true);
    try {
      const data = await api<any>("/users/me/export");
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `predictiq_export_${new Date().toISOString().slice(0, 10)}.json`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 2000);
    } catch (err) {
      setExportError(errorMessage(err));
    } finally {
      setExportBusy(false);
    }
  };

  const deleteAccount = async (e: FormEvent) => {
    e.preventDefault();
    setDeleteError(null);
    if (!deleteAck) {
      setDeleteError("Confirm that you understand this action is permanent.");
      return;
    }
    setDeleteBusy(true);
    try {
      await api("/users/me", { method: "DELETE", body: { password: deletePw } });
      setAccessToken(null);
      setUser(null);
      navigate("/");
    } catch (err) {
      if (err instanceof ApiError && err.code === "UNAUTHENTICATED") setDeleteError("Password confirmation failed.");
      else setDeleteError(errorMessage(err));
    } finally {
      setDeleteBusy(false);
    }
  };

  if (!user) return null;

  return (
    <div>
      <PageHeader title="Settings" description="Manage your profile, preferences, security, sessions and account data." />

      <div className="grid gap-5 lg:grid-cols-2">
        <Card title="Profile">
          <form onSubmit={saveProfile} className="space-y-4">
            {profileMsg && <Alert tone="success">{profileMsg}</Alert>}
            {profileError && <Alert tone="danger">{profileError}</Alert>}
            <div>
              <label htmlFor="st-name" className="label">Name</label>
              <input id="st-name" className="input" required maxLength={120} value={name} onChange={(e) => setName(e.target.value)} />
            </div>
            <div>
              <span className="label">Email</span>
              <div className="flex flex-wrap items-center gap-2 text-sm">
                <span>{user.email}</span>
                {user.email_verified ? <Badge tone="green">Verified</Badge> : <Badge tone="amber">Not verified</Badge>}
              </div>
              <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">Email changes are not available in v1.0. Large uploads and training need a verified email.</p>
            </div>
            <div className="text-xs text-slate-500 dark:text-slate-400">Role: {user.role} · Account created {fmtDate(user.created_at, false)}</div>
            <Button type="submit" loading={profileBusy}>Save profile</Button>
          </form>
        </Card>

        <Card title="Preferences">
          <form onSubmit={savePreferences} className="space-y-4">
            {prefMsg && <Alert tone="success">{prefMsg}</Alert>}
            {prefError && <Alert tone="danger">{prefError}</Alert>}
            <div>
              <span className="label">Theme</span>
              <div className="flex flex-wrap gap-2">
                {(["light", "dark", "system"] as const).map((t) => (
                  <button
                    key={t}
                    type="button"
                    onClick={() => setTheme(t)}
                    className={`rounded-lg border px-3 py-1.5 text-sm capitalize ${theme === t ? "border-brand-500 bg-brand-50 text-brand-700 dark:bg-brand-500/10 dark:text-brand-300" : "border-slate-300 dark:border-slate-700"}`}
                    aria-pressed={theme === t}
                  >
                    {t}
                  </button>
                ))}
              </div>
            </div>
            <div className="grid gap-3 sm:grid-cols-2">
              <div>
                <label htmlFor="st-ood" className="label">Out-of-distribution policy</label>
                <select id="st-ood" className="input" value={oodPolicy} onChange={(e) => setOodPolicy(e.target.value as any)}>
                  <option value="warn">Warn and predict</option>
                  <option value="block">Block the prediction</option>
                </select>
                <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">Applied to single predictions with values outside the training range or unseen categories.</p>
              </div>
              <div>
                <label htmlFor="st-preset" className="label">Default training preset</label>
                <select id="st-preset" className="input" value={defaultPreset} onChange={(e) => setDefaultPreset(e.target.value as any)}>
                  <option value="quick">Quick (≤ 2 min)</option>
                  <option value="balanced">Balanced (≤ 10 min)</option>
                  <option value="thorough">Thorough (≤ 30 min)</option>
                </select>
              </div>
            </div>
            <label className="flex items-start gap-2 rounded-lg border border-slate-200 p-3 text-sm dark:border-slate-800">
              <input type="checkbox" className="mt-1" checked={llmAssisted} onChange={(e) => setLlmAssisted(e.target.checked)} disabled={llmConfigured === false} />
              <span>
                <strong>Allow AI-assisted narrative drafts</strong>
                <span className="block text-xs text-slate-500 dark:text-slate-400">
                  {llmConfigured === false
                    ? "This server has no LLM provider configured, so this option is unavailable. Deterministic templates are always used."
                    : "Opt-in only. When enabled, structured stored facts (metrics, settings, feature names) may be sent to the configured provider. Raw dataset rows are never sent. Every number is checked against the facts before use."}
                </span>
              </span>
            </label>
            <label className="flex items-start gap-2 rounded-lg border border-slate-200 p-3 text-sm dark:border-slate-800">
              <input type="checkbox" className="mt-1" checked={disableAi} onChange={(e) => setDisableAi(e.target.checked)} />
              <span>
                <strong>Prefer deterministic summaries</strong>
                <span className="block text-xs text-slate-500 dark:text-slate-400">Reports default to deterministic templates. This flag is stored with your preferences and shown in the UI.</span>
              </span>
            </label>
            <Button type="submit" loading={prefBusy}>Save preferences</Button>
          </form>
        </Card>

        <Card title="Change password">
          <form onSubmit={changePassword} className="space-y-4">
            {pwMsg && <Alert tone="success">{pwMsg}</Alert>}
            {pwError && (
              <Alert tone="danger">
                {pwError}
                {pwIssues.length > 0 && <ul className="mt-1 list-disc pl-5 text-xs">{pwIssues.map((it, i) => <li key={i}>{it}</li>)}</ul>}
              </Alert>
            )}
            <div>
              <label htmlFor="pw-cur" className="label">Current password</label>
              <input id="pw-cur" type="password" required autoComplete="current-password" className="input" value={curPw} onChange={(e) => setCurPw(e.target.value)} />
            </div>
            <div className="grid gap-3 sm:grid-cols-2">
              <div>
                <label htmlFor="pw-new" className="label">New password</label>
                <input id="pw-new" type="password" required autoComplete="new-password" className="input" value={newPw} onChange={(e) => setNewPw(e.target.value)} />
              </div>
              <div>
                <label htmlFor="pw-conf" className="label">Confirm new password</label>
                <input id="pw-conf" type="password" required autoComplete="new-password" className="input" value={confirmPw} onChange={(e) => setConfirmPw(e.target.value)} />
              </div>
            </div>
            <p className="text-xs text-slate-500 dark:text-slate-400">At least 12 characters, upper and lower case, a number and a symbol. Changing your password signs out your other sessions.</p>
            <Button type="submit" loading={pwBusy}>Change password</Button>
          </form>
        </Card>

        <Card
          title="Active sessions"
          subtitle="Refresh-token sessions on your account. Revoke any session you do not recognise."
          actions={<Button size="sm" variant="secondary" loading={sessionsBusy} onClick={revokeAll}>Sign out all sessions</Button>}
        >
          {sessionsError && <Alert tone="danger" className="mb-3">{sessionsError}</Alert>}
          <DataTable
            dense
            columns={["Device", "Issued", "Expires", "Current", ""]}
            rows={sessions.map((s) => [
              <span key="ua" className="text-xs">{s.user_agent || "Unknown device"}</span>,
              fmtDate(s.issued_at, false),
              fmtDate(s.expires_at, false),
              s.current ? <Badge key="c" tone="green">This session</Badge> : "—",
              <button key="r" type="button" onClick={() => revokeSession(s.id)} className="text-xs font-medium text-rose-600 hover:underline dark:text-rose-400">Revoke</button>,
            ])}
            empty="No active sessions found."
          />
        </Card>

        <Card title="Usage and quota" className="lg:col-span-2">
          {quota ? (
            <KeyValue
              items={[
                ["Datasets", `${quota.usage.datasets} of ${quota.limits.max_datasets}`],
                ["Storage used", `${fmtBytes(quota.usage.storage_bytes)} of ${fmtBytes(quota.limits.storage_bytes)}`],
                ["Training jobs today", `${quota.usage.training_jobs_today} of ${quota.limits.training_jobs_per_day}`],
                ["Active training jobs", `${quota.usage.active_training_jobs} of ${quota.limits.concurrent_jobs_per_user}`],
                ["Max upload size", `${quota.limits.max_upload_mb} MB`],
                ["Batch rows per request", Number(quota.limits.batch_max_rows).toLocaleString()],
                ["Dataset limits", `${Number(quota.limits.max_rows).toLocaleString()} rows × ${quota.limits.max_cols} columns`],
                ["Period", quota.period],
              ]}
            />
          ) : (
            <LoadingBlock label="Loading quota…" />
          )}
        </Card>

        <Card title="Export your data" subtitle="Download account details, dataset metadata, models, predictions, batches, reports and consent records as JSON.">
          {exportError && <Alert tone="danger" className="mb-3">{exportError}</Alert>}
          <Button variant="secondary" loading={exportBusy} onClick={exportData}>Export my data (JSON)</Button>
        </Card>

        <Card title="Delete account" className="border-rose-200 dark:border-rose-500/30">
          <p className="text-sm text-slate-600 dark:text-slate-300">
            This permanently deletes your account, datasets, trained models, predictions, reports and stored files. Audit log entries are kept for security purposes without your personal profile. This cannot be undone.
          </p>
          <Button variant="danger" className="mt-4" onClick={() => { setDeletePw(""); setDeleteAck(false); setDeleteError(null); setDeleteOpen(true); }}>Delete my account…</Button>
        </Card>
      </div>

      <Modal
        open={deleteOpen}
        title="Delete account permanently"
        onClose={() => { if (!deleteBusy) setDeleteOpen(false); }}
        footer={
          <>
            <Button variant="secondary" disabled={deleteBusy} onClick={() => setDeleteOpen(false)}>Cancel</Button>
            <Button variant="danger" loading={deleteBusy} onClick={(e) => deleteAccount(e as any)}>Delete everything</Button>
          </>
        }
      >
        <form onSubmit={deleteAccount} className="space-y-4">
          {deleteError && <Alert tone="danger">{deleteError}</Alert>}
          <p className="text-sm text-slate-600 dark:text-slate-300">Enter your password to confirm. All datasets, models, predictions and reports will be deleted immediately.</p>
          <div>
            <label htmlFor="del-pw" className="label">Password</label>
            <input id="del-pw" type="password" required autoComplete="current-password" className="input" value={deletePw} onChange={(e) => setDeletePw(e.target.value)} />
          </div>
          <label className="flex items-start gap-2 text-sm">
            <input type="checkbox" className="mt-1" checked={deleteAck} onChange={(e) => setDeleteAck(e.target.checked)} />
            <span>I understand this action is permanent and cannot be undone.</span>
          </label>
        </form>
      </Modal>
    </div>
  );
}
