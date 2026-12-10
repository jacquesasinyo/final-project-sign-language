import { useState } from "react";
import { api, useStudioState } from "./api";
import { CameraStage } from "./components/CameraStage";
import { EvaluateView } from "./components/EvaluateView";
import { HeaderBar } from "./components/HeaderBar";
import { LearnSignsView } from "./components/LearnSignsView";
import { PredictionPanel } from "./components/PredictionPanel";
import { TimelineDock } from "./components/TimelineDock";
import type { ViewTab } from "./types";

export function App() {
  const { state, transport, error, refresh, setError } = useStudioState();
  const [activeTab, setActiveTab] = useState<ViewTab>("recognize");

  const handleUpdateSettings = async (patch: Record<string, unknown>) => {
    try {
      setError(null);
      await api.updateSettings(patch);
      await refresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to update settings");
    }
  };

  if (!state) {
    return (
      <div className="app-shell" style={{ display: "grid", placeItems: "center" }}>
        <div className="panel" style={{ padding: 24, maxWidth: 440 }}>
          <div style={{ fontWeight: 700, fontSize: 15, marginBottom: 6 }}>
            Connecting to TİD Studio Localhost Server…
          </div>
          <div style={{ color: "var(--ink-secondary)", fontSize: 13 }}>
            {error ?? "Waiting for /api/state on 127.0.0.1:8420"}
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="app-shell">
      <HeaderBar
        state={state}
        activeTab={activeTab}
        onTabChange={setActiveTab}
        transport={transport}
        onUpdateSettings={(patch) => void handleUpdateSettings(patch)}
      />

      {state.mode === "sandbox" && (
        <div className="notice-strip">
          <span>
            <strong>SANDBOX DIAGNOSTICS MODE:</strong> No trained <code>.keras</code> checkpoint or
            Python 3.12 MediaPipe <code>.venv</code> loaded yet. Recordings synthesize articulated
            2-hand landmarks through the real <code>tsl.features</code> &amp;{" "}
            <code>tsl.diagnostics</code> pipeline (never saved as official O1–O5 metrics).
          </span>
          <span className="chip warning mono">UNTRAINED</span>
        </div>
      )}

      {error && (
        <div className="notice-strip error">
          <span>{error}</span>
          <button type="button" className="ctrl-btn" onClick={() => setError(null)}>
            Dismiss
          </button>
        </div>
      )}

      <main className="workspace">
        {activeTab === "recognize" && (
          <>
            <div className="recognize-grid">
              <CameraStage state={state} onRefresh={refresh} onError={setError} />
              <PredictionPanel
                result={state.last_result}
                classes={state.vocabulary.classes}
                recordingActive={state.recording.active}
              />
            </div>

            <TimelineDock result={state.last_result} />
          </>
        )}

        {activeTab === "learn" && (
          <LearnSignsView
            vocabName={state.vocabulary.name}
            onJumpToRecognize={() => setActiveTab("recognize")}
          />
        )}

        {activeTab === "evaluate" && (
          <EvaluateView
            state={state}
            onRefresh={refresh}
            onJumpToRecognize={() => setActiveTab("recognize")}
            onError={setError}
          />
        )}
      </main>
    </div>
  );
}
