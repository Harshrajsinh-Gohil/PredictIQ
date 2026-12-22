import { useState } from "react";
import { NavLink, Outlet, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import { ThemeToggle, Logo } from "./PublicLayout";
import { cn } from "../utils/format";

const navItems = [
  { to: "/dashboard", label: "Dashboard", icon: "▦" },
  { to: "/datasets", label: "Datasets", icon: "▤" },
  { to: "/models", label: "Models", icon: "◈" },
  { to: "/history", label: "Predictions", icon: "◎" },
  { to: "/reports", label: "Reports", icon: "▣" },
  { to: "/assistant", label: "AI Assistant", icon: "✦" },
  { to: "/settings", label: "Settings", icon: "⚙" },
];

function SidebarContent({ onNavigate }: { onNavigate?: () => void }) {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const linkClass = ({ isActive }: { isActive: boolean }) =>
    cn(
      "flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium transition-colors",
      isActive
        ? "bg-brand-50 text-brand-700 dark:bg-brand-500/10 dark:text-brand-300"
        : "text-slate-600 hover:bg-slate-100 hover:text-slate-900 dark:text-slate-300 dark:hover:bg-slate-800 dark:hover:text-slate-100"
    );
  return (
    <div className="flex h-full flex-col">
      <div className="flex h-14 items-center border-b border-slate-200 px-4 dark:border-slate-800">
        <Logo />
      </div>
      <nav className="flex-1 space-y-0.5 overflow-y-auto p-3" aria-label="Main navigation">
        <div className="mb-1 px-3 text-[11px] font-semibold uppercase tracking-wider text-slate-400">Workspace</div>
        {navItems.map((item) => (
          <NavLink key={item.to} to={item.to} className={linkClass} onClick={onNavigate}>
            <span aria-hidden="true" className="w-4 text-center">{item.icon}</span>
            {item.label}
          </NavLink>
        ))}
        <div className="mb-1 mt-4 px-3 text-[11px] font-semibold uppercase tracking-wider text-slate-400">More</div>
        {user?.role === "admin" && (
          <NavLink to="/admin" className={linkClass} onClick={onNavigate}>
            <span aria-hidden="true" className="w-4 text-center">⛨</span>
            Admin Console
          </NavLink>
        )}
        <NavLink to="/help" className={linkClass} onClick={onNavigate}>
          <span aria-hidden="true" className="w-4 text-center">?</span>
          Help &amp; Glossary
        </NavLink>
      </nav>
      <div className="border-t border-slate-200 p-3 dark:border-slate-800">
        <div className="mb-2 flex items-center gap-2.5 rounded-lg bg-slate-50 px-2.5 py-2 dark:bg-slate-800/60">
          <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-brand-600 text-xs font-semibold text-white">
            {(user?.name || "?").slice(0, 1).toUpperCase()}
          </span>
          <div className="min-w-0">
            <div className="truncate text-sm font-medium text-slate-800 dark:text-slate-100">{user?.name}</div>
            <div className="truncate text-xs text-slate-500 dark:text-slate-400">{user?.email}</div>
          </div>
        </div>
        <button
          type="button"
          onClick={async () => {
            await logout();
            navigate("/login");
          }}
          className="w-full rounded-lg border border-slate-200 px-3 py-1.5 text-sm font-medium text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
        >
          Sign out
        </button>
      </div>
    </div>
  );
}

export function AppLayout() {
  const [open, setOpen] = useState(false);
  return (
    <div className="min-h-screen bg-slate-50 dark:bg-slate-950">
      <aside className="fixed inset-y-0 left-0 z-40 hidden w-60 border-r border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900 lg:block">
        <SidebarContent />
      </aside>
      {open && (
        <div className="fixed inset-0 z-50 lg:hidden" role="dialog" aria-modal="true">
          <div className="absolute inset-0 bg-slate-900/50" onClick={() => setOpen(false)} />
          <aside className="absolute inset-y-0 left-0 w-64 bg-white shadow-xl dark:bg-slate-900">
            <SidebarContent onNavigate={() => setOpen(false)} />
          </aside>
        </div>
      )}
      <div className="lg:pl-60">
        <header className="sticky top-0 z-30 flex h-14 items-center justify-between border-b border-slate-200 bg-white/85 px-4 backdrop-blur dark:border-slate-800 dark:bg-slate-950/85 lg:hidden">
          <button
            type="button"
            onClick={() => setOpen(true)}
            className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-sm dark:border-slate-700"
            aria-label="Open navigation menu"
          >
            ☰
          </button>
          <Logo />
          <ThemeToggle />
        </header>
        <div className="hidden justify-end px-6 pt-4 lg:flex">
          <ThemeToggle />
        </div>
        <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-8">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
