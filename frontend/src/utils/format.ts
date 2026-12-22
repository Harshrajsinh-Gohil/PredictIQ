export function fmtNum(value: any, digits = 4): string {
  if (value === null || value === undefined || value === "") return "—";
  const n = Number(value);
  if (!Number.isFinite(n)) return "—";
  if (Number.isInteger(n) && Math.abs(n) < 1e12) return n.toLocaleString();
  if (Math.abs(n) !== 0 && (Math.abs(n) < 1e-4 || Math.abs(n) >= 1e7)) return n.toExponential(Math.min(3, digits));
  return n.toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: 0 });
}

export function fmtMetric(value: any, digits = 4): string {
  if (value === null || value === undefined || value === "") return "—";
  const n = Number(value);
  if (!Number.isFinite(n)) return "—";
  return n.toFixed(digits);
}

export function fmtPct(value: any, digits = 1): string {
  if (value === null || value === undefined) return "—";
  const n = Number(value);
  if (!Number.isFinite(n)) return "—";
  return `${(n * 100).toFixed(digits)}%`;
}

export function fmtPctRaw(value: any, digits = 1): string {
  if (value === null || value === undefined) return "—";
  const n = Number(value);
  if (!Number.isFinite(n)) return "—";
  return n.toFixed(digits);
}

export function fmtBytes(bytes: any): string {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n < 0) return "—";
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  if (n < 1024 * 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(2)} MB`;
  return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export function fmtDate(value: any, withTime = true): string {
  if (!value) return "—";
  const d = new Date(value);
  if (Number.isNaN(d.getTime())) return String(value);
  return withTime ? d.toLocaleString() : d.toLocaleDateString();
}

export function titleCase(value: any): string {
  return String(value ?? "")
    .replace(/[_-]+/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

export function fmtVal(value: any): string {
  if (value === null || value === undefined) return "—";
  if (typeof value === "number") return fmtNum(value, 6);
  if (typeof value === "boolean") return value ? "true" : "false";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

export function cn(...parts: Array<string | false | null | undefined>): string {
  return parts.filter(Boolean).join(" ");
}

export function prettyJson(value: any): string {
  try {
    return JSON.stringify(value, null, 2);
  } catch {
    return String(value);
  }
}

export function statusTone(status: string | null | undefined): "green" | "red" | "amber" | "blue" | "slate" | "violet" {
  switch ((status || "").toLowerCase()) {
    case "succeeded":
    case "active":
    case "ready":
    case "model_created":
      return "green";
    case "failed":
    case "disabled":
    case "deleted":
    case "error":
      return "red";
    case "cancelled":
    case "no_reliable_model":
      return "amber";
    case "queued":
    case "running":
    case "validating":
    case "preprocessing":
    case "training":
    case "tuning":
    case "evaluating":
    case "finalizing":
      return "blue";
    default:
      return "slate";
  }
}
