import React, { useCallback, useEffect, useState } from "react";
import Dashboard from "./pages/Dashboard.jsx";
import Live from "./pages/Live.jsx";

export default function App() {
  const [activeTab, setActiveTab] = useState("live");
  const [toast, setToast] = useState(null);

  const notify = useCallback((message, type = "info") => {
    setToast({ id: Date.now(), message, type });
  }, []);

  useEffect(() => {
    if (!toast) return undefined;
    const timer = setTimeout(() => setToast(null), 4000);
    return () => clearTimeout(timer);
  }, [toast]);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-icon" aria-hidden="true">
              ST
            </div>
            <div>
              <h1 className="brand-title">Speech to Text</h1>
              <p className="brand-subtitle">
                Real-time Multilingual &amp; Hinglish Transcription (faster-whisper)
              </p>
            </div>
          </div>

          <nav className="nav-tabs" aria-label="Primary navigation">
            <button
              className={`nav-tab ${activeTab === "live" ? "active" : ""}`}
              onClick={() => setActiveTab("live")}
            >
              Live Transcribe
            </button>
            <button
              className={`nav-tab ${activeTab === "dashboard" ? "active" : ""}`}
              onClick={() => setActiveTab("dashboard")}
            >
              Dashboard
            </button>
          </nav>
        </div>
      </header>

      <main className="main-container">
        {activeTab === "live" ? (
          <Live
            notify={notify}
            onOpenDashboard={() => setActiveTab("dashboard")}
          />
        ) : (
          <Dashboard
            notify={notify}
            onNavigateLive={() => setActiveTab("live")}
          />
        )}
      </main>

      {toast && (
        <div
          key={toast.id}
          className={`toast ${
            toast.type === "success"
              ? "toast-success"
              : toast.type === "error"
                ? "toast-error"
                : ""
          }`}
          role="status"
          aria-live="polite"
        >
          {toast.message}
        </div>
      )}
    </div>
  );
}
