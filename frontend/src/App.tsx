import { useEffect, type ReactNode } from "react";
import { Navigate, Route, Routes, useLocation } from "react-router-dom";
import { Spinner } from "./components/ui";
import { useAuth } from "./context/AuthContext";
import { AppLayout } from "./layouts/AppLayout";
import { PublicLayout } from "./layouts/PublicLayout";
import AdminPage from "./pages/AdminPage";
import AnalyticsPage from "./pages/AnalyticsPage";
import AssistantPage from "./pages/AssistantPage";
import { ForgotPasswordPage, LoginPage, RegisterPage, ResetPasswordPage, VerifyEmailPage } from "./pages/AuthPages";
import DashboardPage from "./pages/DashboardPage";
import DataCleaningPage from "./pages/DataCleaningPage";
import DatasetExplorerPage from "./pages/DatasetExplorerPage";
import DatasetsPage from "./pages/DatasetsPage";
import { HelpPage, LegalPage, NotFoundPage } from "./pages/InfoPages";
import LandingPage from "./pages/LandingPage";
import ModelComparisonPage from "./pages/ModelComparisonPage";
import ModelDetailPage from "./pages/ModelDetailPage";
import ModelsPage from "./pages/ModelsPage";
import PredictionCenterPage from "./pages/PredictionCenterPage";
import PredictionHistoryPage from "./pages/PredictionHistoryPage";
import ReportCenterPage from "./pages/ReportCenterPage";
import SettingsPage from "./pages/SettingsPage";
import TrainingProgressPage from "./pages/TrainingProgressPage";
import TrainingSetupPage from "./pages/TrainingSetupPage";

function RequireAuth({ children }: { children: ReactNode }) {
  const { user, loading } = useAuth();
  const location = useLocation();
  if (loading) {
    return (
      <div className="flex min-h-screen items-center justify-center">
        <Spinner label="Restoring your session…" />
      </div>
    );
  }
  if (!user) {
    return <Navigate to="/login" replace state={{ from: location.pathname + location.search }} />;
  }
  return <>{children}</>;
}

function RequireAdmin({ children }: { children: ReactNode }) {
  const { user } = useAuth();
  if (user?.role !== "admin") {
    return (
      <div className="card p-8 text-center">
        <h1 className="text-lg font-semibold">Administrator access required</h1>
        <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">Your account does not have permission to open the Admin Console.</p>
      </div>
    );
  }
  return <>{children}</>;
}

function ScrollToTop() {
  const location = useLocation();
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [location.pathname]);
  return null;
}

export default function App() {
  return (
    <>
      <ScrollToTop />
      <Routes>
        <Route element={<PublicLayout />}>
          <Route path="/" element={<LandingPage />} />
          <Route path="/login" element={<LoginPage />} />
          <Route path="/register" element={<RegisterPage />} />
          <Route path="/verify-email" element={<VerifyEmailPage />} />
          <Route path="/forgot-password" element={<ForgotPasswordPage />} />
          <Route path="/reset-password" element={<ResetPasswordPage />} />
          <Route path="/terms" element={<LegalPage kind="terms" />} />
          <Route path="/privacy" element={<LegalPage kind="privacy" />} />
          <Route path="/help" element={<div className="px-4"><HelpPage /></div>} />
          <Route path="*" element={<NotFoundPage />} />
        </Route>

        <Route
          element={
            <RequireAuth>
              <AppLayout />
            </RequireAuth>
          }
        >
          <Route path="/dashboard" element={<DashboardPage />} />
          <Route path="/datasets" element={<DatasetsPage />} />
          <Route path="/datasets/:datasetId" element={<DatasetExplorerPage />} />
          <Route path="/datasets/:datasetId/clean" element={<DataCleaningPage />} />
          <Route path="/datasets/:datasetId/train" element={<TrainingSetupPage />} />
          <Route path="/training/:jobId" element={<TrainingProgressPage />} />
          <Route path="/training/:jobId/compare" element={<ModelComparisonPage />} />
          <Route path="/models" element={<ModelsPage />} />
          <Route path="/models/:modelId" element={<ModelDetailPage />} />
          <Route path="/models/:modelId/predict" element={<PredictionCenterPage />} />
          <Route path="/models/:modelId/analytics" element={<AnalyticsPage />} />
          <Route path="/analytics" element={<AnalyticsPage />} />
          <Route path="/history" element={<PredictionHistoryPage />} />
          <Route path="/reports" element={<ReportCenterPage />} />
          <Route path="/assistant" element={<AssistantPage />} />
          <Route path="/settings" element={<SettingsPage />} />
          <Route
            path="/admin"
            element={
              <RequireAdmin>
                <AdminPage />
              </RequireAdmin>
            }
          />
        </Route>
      </Routes>
    </>
  );
}
