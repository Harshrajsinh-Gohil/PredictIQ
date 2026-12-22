import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { api, refreshSession, setAccessToken } from "../services/api";

export type AppUser = {
  id: string;
  name: string;
  email: string;
  role: string;
  status: string;
  email_verified: boolean;
  settings: {
    theme: "light" | "dark" | "system";
    llm_assisted: boolean;
    disable_ai_summaries: boolean;
    ood_policy: "warn" | "block";
    default_preset: "quick" | "balanced" | "thorough";
  };
  created_at?: string;
  last_login_at?: string;
  quota_override?: Record<string, number>;
};

type AuthContextValue = {
  user: AppUser | null;
  loading: boolean;
  login: (email: string, password: string) => Promise<AppUser>;
  register: (payload: { name: string; email: string; password: string; accept_terms: boolean; accept_privacy: boolean }) => Promise<any>;
  logout: () => Promise<void>;
  logoutAll: () => Promise<void>;
  setUser: (user: AppUser | null) => void;
  refreshUser: () => Promise<AppUser | null>;
};

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<AppUser | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const token = await refreshSession();
        if (token) {
          const data = await api<{ user: AppUser }>("/users/me");
          if (active) setUser(data.user);
        }
      } catch {
        if (active) setUser(null);
      } finally {
        if (active) setLoading(false);
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  const login = useCallback(async (email: string, password: string) => {
    const data = await api<any>("/auth/login", { method: "POST", body: { email, password }, auth: false });
    setAccessToken(data.access_token);
    setUser(data.user);
    return data.user as AppUser;
  }, []);

  const register = useCallback(async (payload: { name: string; email: string; password: string; accept_terms: boolean; accept_privacy: boolean }) => {
    return api<any>("/auth/register", { method: "POST", body: payload, auth: false });
  }, []);

  const logout = useCallback(async () => {
    try {
      await api("/auth/logout", { method: "POST", headers: { "X-Requested-With": "PredictIQ" } });
    } catch {
      // Clear local state even if the server call fails.
    }
    setAccessToken(null);
    setUser(null);
  }, []);

  const logoutAll = useCallback(async () => {
    try {
      await api("/auth/logout-all", { method: "POST", headers: { "X-Requested-With": "PredictIQ" } });
    } catch {
      // ignore
    }
    setAccessToken(null);
    setUser(null);
  }, []);

  const refreshUser = useCallback(async () => {
    try {
      const data = await api<{ user: AppUser }>("/users/me");
      setUser(data.user);
      return data.user;
    } catch {
      return null;
    }
  }, []);

  const value = useMemo(
    () => ({ user, loading, login, register, logout, logoutAll, setUser, refreshUser }),
    [user, loading, login, register, logout, logoutAll, refreshUser]
  );
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}
