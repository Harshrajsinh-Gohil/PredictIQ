// Central API client. Keeps the short-lived access token in memory only and
// rotates the refresh token (httpOnly cookie) on a 401 with a single-flight call.
const API_BASE: string = (import.meta.env.VITE_API_BASE as string | undefined) || "/api/v1";

let accessToken: string | null = null;

export function setAccessToken(token: string | null): void {
  accessToken = token;
}

export function getAccessToken(): string | null {
  return accessToken;
}

export class ApiError extends Error {
  status: number;
  code: string;
  details: any;
  requestId?: string;

  constructor(status: number, code: string, message: string, details?: any, requestId?: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.details = details;
    this.requestId = requestId;
  }
}

type ApiOptions = {
  method?: string;
  body?: any;
  formData?: FormData;
  headers?: Record<string, string>;
  auth?: boolean;
  retry?: boolean;
};

let refreshPromise: Promise<string | null> | null = null;

export async function refreshSession(): Promise<string | null> {
  if (!refreshPromise) {
    refreshPromise = (async () => {
      try {
        const res = await fetch(`${API_BASE}/auth/refresh`, {
          method: "POST",
          credentials: "include",
          headers: { "X-Requested-With": "PredictIQ" },
        });
        if (!res.ok) {
          accessToken = null;
          return null;
        }
        const data = await res.json();
        accessToken = data.access_token || null;
        return accessToken;
      } catch {
        accessToken = null;
        return null;
      }
    })().finally(() => {
      refreshPromise = null;
    });
  }
  return refreshPromise;
}

function buildHeaders(opts: ApiOptions, isForm: boolean): Record<string, string> {
  const headers: Record<string, string> = { ...(opts.headers || {}) };
  if (opts.auth !== false && accessToken) headers.Authorization = `Bearer ${accessToken}`;
  if (!isForm && opts.body !== undefined && !headers["Content-Type"]) headers["Content-Type"] = "application/json";
  return headers;
}

async function parseError(res: Response): Promise<ApiError> {
  let code = "HTTP_" + res.status;
  let message = res.statusText || "Request failed.";
  let details: any;
  let requestId: string | undefined;
  try {
    const data = await res.json();
    if (data && data.error) {
      code = data.error.code || code;
      message = data.error.message || message;
      details = data.error.details;
      requestId = data.error.request_id;
    } else if (data && data.detail) {
      if (typeof data.detail === "string") message = data.detail;
      else if (Array.isArray(data.detail)) {
        message = data.detail.map((d: any) => d.msg || JSON.stringify(d)).join("; ");
        code = "VALIDATION_ERROR";
      }
    }
  } catch {
    try {
      const text = await res.text();
      if (text) message = text.slice(0, 300);
    } catch {
      // ignore
    }
  }
  return new ApiError(res.status, code, message, details, requestId);
}

export async function api<T = any>(path: string, opts: ApiOptions = {}): Promise<T> {
  const method = opts.method || "GET";
  const isForm = Boolean(opts.formData);
  const doFetch = () =>
    fetch(`${API_BASE}${path}`, {
      method,
      headers: buildHeaders(opts, isForm),
      body: isForm ? (opts.formData as FormData) : opts.body !== undefined ? JSON.stringify(opts.body) : undefined,
      credentials: "include",
    });

  let res: Response;
  try {
    res = await doFetch();
  } catch {
    throw new ApiError(0, "NETWORK_ERROR", "Cannot reach the server. Check that the backend is running and try again.");
  }
  if (res.status === 401 && opts.auth !== false && opts.retry !== false && !path.startsWith("/auth/")) {
    const token = await refreshSession();
    if (token) {
      try {
        res = await doFetch();
      } catch {
        throw new ApiError(0, "NETWORK_ERROR", "Cannot reach the server. Check that the backend is running and try again.");
      }
    }
  }
  if (res.status === 204) return undefined as T;
  if (!res.ok) throw await parseError(res);
  const contentType = res.headers.get("content-type") || "";
  if (contentType.includes("application/json")) return (await res.json()) as T;
  return (await res.text()) as unknown as T;
}

function filenameFromDisposition(header: string | null, fallback: string): string {
  if (!header) return fallback;
  const utf8 = /filename\*=UTF-8''([^;]+)/i.exec(header);
  if (utf8) {
    try {
      return decodeURIComponent(utf8[1]);
    } catch {
      return fallback;
    }
  }
  const plain = /filename="?([^";]+)"?/i.exec(header);
  return plain ? plain[1] : fallback;
}

/** Download a protected file with the Bearer token (with one refresh retry). */
export async function downloadFile(path: string, fallbackName: string): Promise<void> {
  const doFetch = () =>
    fetch(`${API_BASE}${path}`, {
      headers: accessToken ? { Authorization: `Bearer ${accessToken}` } : {},
      credentials: "include",
    });
  let res: Response;
  try {
    res = await doFetch();
  } catch {
    throw new ApiError(0, "NETWORK_ERROR", "Cannot reach the server.");
  }
  if (res.status === 401) {
    const token = await refreshSession();
    if (token) res = await doFetch();
  }
  if (!res.ok) throw await parseError(res);
  const blob = await res.blob();
  const name = filenameFromDisposition(res.headers.get("content-disposition"), fallbackName);
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

export function errorMessage(err: unknown): string {
  if (err instanceof ApiError) return err.message;
  if (err instanceof Error) return err.message;
  return "Something went wrong.";
}

export function validationErrors(err: unknown): string[] {
  if (err instanceof ApiError && err.details) {
    if (Array.isArray(err.details.errors)) return err.details.errors.map((e: any) => String(e));
    if (Array.isArray(err.details.password_issues)) return err.details.password_issues.map((e: any) => String(e));
  }
  return [];
}
