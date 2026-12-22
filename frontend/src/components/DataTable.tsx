import type { ReactNode } from "react";
import { cn } from "../utils/format";

export function DataTable({
  columns,
  rows,
  empty = "No data.",
  maxHeight,
  dense = false,
  className,
}: {
  columns: ReactNode[];
  rows: ReactNode[][];
  empty?: string;
  maxHeight?: number | string;
  dense?: boolean;
  className?: string;
}) {
  return (
    <div className={cn("overflow-auto rounded-lg border border-slate-200 dark:border-slate-800", className)} style={maxHeight ? { maxHeight } : undefined}>
      <table className="table-base">
        <thead className="sticky top-0 z-10 bg-slate-50 dark:bg-slate-900">
          <tr>
            {columns.map((c, i) => (
              <th key={i}>{c}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.length === 0 ? (
            <tr>
              <td colSpan={columns.length} className="py-6 text-center text-slate-500 dark:text-slate-400">
                {empty}
              </td>
            </tr>
          ) : (
            rows.map((r, i) => (
              <tr key={i} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/40">
                {r.map((cell, j) => (
                  <td key={j} className={dense ? "!px-2 !py-1 text-xs" : undefined}>
                    {cell}
                  </td>
                ))}
              </tr>
            ))
          )}
        </tbody>
      </table>
    </div>
  );
}
