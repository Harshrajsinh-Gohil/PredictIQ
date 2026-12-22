import { useEffect, useRef, useState, type FormEvent } from "react";
import { Link, Navigate, useLocation, useNavigate, useSearchParams } from "react-router-dom";
import { Alert, Button, Card, LoadingBlock } from "../components/ui";
import { useAuth } from "../context/AuthContext";
import { api, errorMessage, validationErrors } from "../services/api";

function AuthShell({ title, subtitle, children, footer }: { title: string; subtitle?: string; children: React.ReactNode; footer?: React.ReactNode }) {
  return (
    <div className="mx-auto flex max-w-md flex-col px-4 py-12">
      <Card>
        <h1 className="text-xl font-semibold tracking-tight">{title}</h1>
        {subtitle && <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">{subtitle}</p>}
        <div className="mt-5">{children}</div>
      </Card>
      {footer && <div className="mt-4 text-center text-sm text-slate-600 dark:text-slate-400">{footer}</div>}
    </div>
  );
}

export function LoginPage() {
  const { user, login } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  if (user) return <Navigate to="/dashboard" replace />;

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setBusy(true);
    try {
      await login(email.trim(), password);
      const from = (location.state as any)?.from;
      navigate(typeof from === "string" ? from : "/dashboard", { replace: true });
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <AuthShell
      title="Sign in"
      subtitle="Use the email address and password of your PredictIQ account."
      footer={
        <>
          New here?{" "}
          <Link to="/register" className="font-medium text-brand-600 hover:underline dark:text-brand-400">Create an account</Link>
        </>
      }
    >
      <form onSubmit={submit} className="space-y-4">
        {error && <Alert tone="danger">{error}</Alert>}
        <div>
          <label htmlFor="login-email" className="label">Email</label>
          <input id="login-email" type="email" required autoComplete="email" className="input" value={email} onChange={(e) => setEmail(e.target.value)} />
        </div>
        <div>
          <div className="flex items-center justify-between">
            <label htmlFor="login-password" className="label">Password</label>
            <Link to="/forgot-password" className="mb-1 text-xs font-medium text-brand-600 hover:underline dark:text-brand-400">Forgot password?</Link>
          </div>
          <input id="login-password" type="password" required autoComplete="current-password" className="input" value={password} onChange={(e) => setPassword(e.target.value)} />
        </div>
        <Button type="submit" loading={busy} className="w-full">Sign in</Button>
      </form>
    </AuthShell>
  );
}

export function RegisterPage() {
  const { user, register } = useAuth();
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [acceptTerms, setAcceptTerms] = useState(false);
  const [acceptPrivacy, setAcceptPrivacy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [issues, setIssues] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [done, setDone] = useState<{ message: string; devToken?: string | null } | null>(null);

  if (user) return <Navigate to="/dashboard" replace />;

  const checks = [
    { label: "At least 12 characters", ok: password.length >= 12 },
    { label: "Upper and lower case letters", ok: /[a-z]/.test(password) && /[A-Z]/.test(password) },
    { label: "At least one number", ok: /\d/.test(password) },
    { label: "At least one symbol", ok: /[^A-Za-z0-9]/.test(password) },
  ];

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setIssues([]);
    if (password !== confirm) {
      setError("Passwords do not match.");
      return;
    }
    if (!acceptTerms || !acceptPrivacy) {
      setError("You must accept the Terms of Use and the Privacy Policy.");
      return;
    }
    setBusy(true);
    try {
      const res = await register({ name: name.trim(), email: email.trim(), password, accept_terms: acceptTerms, accept_privacy: acceptPrivacy });
      setDone({ message: res.message || "Account created.", devToken: res.dev_verification_token || null });
    } catch (err) {
      setError(errorMessage(err));
      setIssues(validationErrors(err));
    } finally {
      setBusy(false);
    }
  };

  if (done) {
    return (
      <AuthShell title="Verify your email" subtitle="One more step before you can train models.">
        <div className="space-y-4">
          <Alert tone="success">{done.message}</Alert>
          {done.devToken ? (
            <Alert tone="info" title="Local development mode">
              No email provider is configured on this server, so the verification link is shown here. In production you would receive it by email.
              <div className="mt-3">
                <Link to={`/verify-email?token=${encodeURIComponent(done.devToken)}`} className="inline-flex rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-white hover:bg-brand-700">
                  Verify email now
                </Link>
              </div>
            </Alert>
          ) : (
            <p className="text-sm text-slate-600 dark:text-slate-300">Open the link in the email we sent to finish creating your account.</p>
          )}
          <p className="text-sm text-slate-600 dark:text-slate-400">
            Already verified? <Link to="/login" className="font-medium text-brand-600 hover:underline dark:text-brand-400">Sign in</Link>
          </p>
        </div>
      </AuthShell>
    );
  }

  return (
    <AuthShell
      title="Create your account"
      subtitle="Free for local use. You keep ownership of your data."
      footer={
        <>
          Already have an account?{" "}
          <Link to="/login" className="font-medium text-brand-600 hover:underline dark:text-brand-400">Sign in</Link>
        </>
      }
    >
      <form onSubmit={submit} className="space-y-4">
        {error && (
          <Alert tone="danger">
            {error}
            {issues.length > 0 && (
              <ul className="mt-1 list-disc pl-5 text-xs">
                {issues.map((it, i) => <li key={i}>{it}</li>)}
              </ul>
            )}
          </Alert>
        )}
        <div>
          <label htmlFor="reg-name" className="label">Name</label>
          <input id="reg-name" required maxLength={120} autoComplete="name" className="input" value={name} onChange={(e) => setName(e.target.value)} />
        </div>
        <div>
          <label htmlFor="reg-email" className="label">Email</label>
          <input id="reg-email" type="email" required autoComplete="email" className="input" value={email} onChange={(e) => setEmail(e.target.value)} />
        </div>
        <div>
          <label htmlFor="reg-password" className="label">Password</label>
          <input id="reg-password" type="password" required autoComplete="new-password" className="input" value={password} onChange={(e) => setPassword(e.target.value)} />
          <ul className="mt-2 grid grid-cols-1 gap-1 text-xs sm:grid-cols-2">
            {checks.map((c) => (
              <li key={c.label} className={c.ok ? "text-emerald-600 dark:text-emerald-400" : "text-slate-500 dark:text-slate-400"}>
                {c.ok ? "✓" : "○"} {c.label}
              </li>
            ))}
          </ul>
        </div>
        <div>
          <label htmlFor="reg-confirm" className="label">Confirm password</label>
          <input id="reg-confirm" type="password" required autoComplete="new-password" className="input" value={confirm} onChange={(e) => setConfirm(e.target.value)} />
        </div>
        <div className="space-y-2 text-sm">
          <label className="flex items-start gap-2">
            <input type="checkbox" className="mt-1" checked={acceptTerms} onChange={(e) => setAcceptTerms(e.target.checked)} />
            <span>
              I have read and accept the <Link to="/terms" target="_blank" className="font-medium text-brand-600 hover:underline dark:text-brand-400">Terms of Use</Link>.
            </span>
          </label>
          <label className="flex items-start gap-2">
            <input type="checkbox" className="mt-1" checked={acceptPrivacy} onChange={(e) => setAcceptPrivacy(e.target.checked)} />
            <span>
              I have read the <Link to="/privacy" target="_blank" className="font-medium text-brand-600 hover:underline dark:text-brand-400">Privacy Policy</Link> and I am authorized to upload the data I use.
            </span>
          </label>
        </div>
        <Button type="submit" loading={busy} className="w-full">Create account</Button>
      </form>
    </AuthShell>
  );
}

export function VerifyEmailPage() {
  const [params] = useSearchParams();
  const token = params.get("token") || "";
  const [state, setState] = useState<"idle" | "busy" | "done" | "error">(token ? "busy" : "idle");
  const [message, setMessage] = useState<string>("");
  const started = useRef(false);

  const verify = async (value: string) => {
    setState("busy");
    setMessage("");
    try {
      const res = await api<any>("/auth/verify-email", { method: "POST", body: { token: value }, auth: false });
      setMessage(res.message || "Email address verified.");
      setState("done");
    } catch (err) {
      setMessage(errorMessage(err));
      setState("error");
    }
  };

  useEffect(() => {
    if (token && !started.current) {
      started.current = true;
      verify(token);
    }
  }, [token]);

  return (
    <AuthShell title="Verify your email">
      <div className="space-y-4">
        {state === "busy" && <LoadingBlock label="Verifying your link…" />}
        {state === "done" && (
          <>
            <Alert tone="success">{message}</Alert>
            <Link to="/login" className="inline-flex rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-white hover:bg-brand-700">Continue to sign in</Link>
          </>
        )}
        {state === "error" && (
          <Alert tone="danger">
            {message} Verification links expire after 24 hours. Sign in and check your status, or register again if your account was never verified.
          </Alert>
        )}
        {state === "idle" && (
          <form
            onSubmit={(e) => {
              e.preventDefault();
              if (token) verify(token);
            }}
          >
            <Alert tone="warning">The verification link is incomplete. Open the full link from your email.</Alert>
          </form>
        )}
      </div>
    </AuthShell>
  );
}

export function ForgotPasswordPage() {
  const [email, setEmail] = useState("");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<{ message: string; devToken?: string | null } | null>(null);
  const [error, setError] = useState<string | null>(null);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setBusy(true);
    try {
      const res = await api<any>("/auth/forgot-password", { method: "POST", body: { email: email.trim() }, auth: false });
      setResult({ message: res.message || "If an account exists for that email, a reset link has been sent.", devToken: res.dev_reset_token || null });
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <AuthShell
      title="Reset your password"
      subtitle="Enter your email address and we will send a reset link."
      footer={<Link to="/login" className="font-medium text-brand-600 hover:underline dark:text-brand-400">Back to sign in</Link>}
    >
      {result ? (
        <div className="space-y-4">
          <Alert tone="success">{result.message}</Alert>
          {result.devToken && (
            <Alert tone="info" title="Local development mode">
              No email provider is configured, so the reset link is shown here.
              <div className="mt-3">
                <Link to={`/reset-password?token=${encodeURIComponent(result.devToken)}`} className="inline-flex rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-white hover:bg-brand-700">
                  Open reset page
                </Link>
              </div>
            </Alert>
          )}
        </div>
      ) : (
        <form onSubmit={submit} className="space-y-4">
          {error && <Alert tone="danger">{error}</Alert>}
          <div>
            <label htmlFor="fp-email" className="label">Email</label>
            <input id="fp-email" type="email" required autoComplete="email" className="input" value={email} onChange={(e) => setEmail(e.target.value)} />
          </div>
          <Button type="submit" loading={busy} className="w-full">Send reset link</Button>
        </form>
      )}
    </AuthShell>
  );
}

export function ResetPasswordPage() {
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const [token, setToken] = useState(params.get("token") || "");
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [issues, setIssues] = useState<string[]>([]);
  const [done, setDone] = useState(false);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setIssues([]);
    if (password !== confirm) {
      setError("Passwords do not match.");
      return;
    }
    setBusy(true);
    try {
      await api("/auth/reset-password", { method: "POST", body: { token: token.trim(), new_password: password }, auth: false });
      setDone(true);
    } catch (err) {
      setError(errorMessage(err));
      setIssues(validationErrors(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <AuthShell title="Choose a new password">
      {done ? (
        <div className="space-y-4">
          <Alert tone="success">Your password has been changed. All other sessions were signed out.</Alert>
          <Button className="w-full" onClick={() => navigate("/login")}>Go to sign in</Button>
        </div>
      ) : (
        <form onSubmit={submit} className="space-y-4">
          {error && (
            <Alert tone="danger">
              {error}
              {issues.length > 0 && (
                <ul className="mt-1 list-disc pl-5 text-xs">
                  {issues.map((it, i) => <li key={i}>{it}</li>)}
                </ul>
              )}
            </Alert>
          )}
          <div>
            <label htmlFor="rp-token" className="label">Reset token</label>
            <input id="rp-token" required className="input font-mono text-xs" value={token} onChange={(e) => setToken(e.target.value)} placeholder="Paste the token from the reset link" />
          </div>
          <div>
            <label htmlFor="rp-password" className="label">New password</label>
            <input id="rp-password" type="password" required autoComplete="new-password" className="input" value={password} onChange={(e) => setPassword(e.target.value)} />
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">Use at least 12 characters with upper and lower case letters, a number and a symbol.</p>
          </div>
          <div>
            <label htmlFor="rp-confirm" className="label">Confirm new password</label>
            <input id="rp-confirm" type="password" required autoComplete="new-password" className="input" value={confirm} onChange={(e) => setConfirm(e.target.value)} />
          </div>
          <Button type="submit" loading={busy} className="w-full">Change password</Button>
        </form>
      )}
    </AuthShell>
  );
}
