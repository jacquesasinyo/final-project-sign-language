import type { StudioState, ViewTab } from "../types";

interface HeaderBarProps {
  state: StudioState;
  activeTab: ViewTab;
  onTabChange: (tab: ViewTab) => void;
  transport: "ws" | "http" | "offline";
  onUpdateSettings: (patch: Record<string, unknown>) => void;
}

function formatParams(n: number | null | undefined): string {
  if (!n) return "—";
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  return `${(n / 1_000).toFixed(1)}k`;
}

export function HeaderBar({
  state,
  activeTab,
  onTabChange,
  transport,
  onUpdateSettings,
}: HeaderBarProps) {
  const run = state.active_run;

  return (
    <header className="headerbar">
      {/* Left Cluster: Brand + Model Picker + Vocabulary Picker */}
      <div className="header-cluster">
        <div className="brand-mark" title="Turkish Sign Language Isolated Recognition Studio">
          <span className="brand-glyph">T</span>
          <span>TİD Studio</span>
        </div>

        <select
          className="ctrl-select"
          value={run?.id ?? ""}
          disabled={state.recording.active}
          onChange={(e) => onUpdateSettings({ run_id: e.target.value })}
          aria-label="Active Model Run"
          style={{ maxWidth: 250 }}
        >
          {state.available_runs.map((r) => (
            <option key={r.id} value={r.id}>
              {r.name}
            </option>
          ))}
        </select>

        {run && (
          <span className={`chip mono ${run.is_trained ? "mocha" : "warning"}`}>
            {run.model_type.toUpperCase()} · {formatParams(run.params)}
            {!run.is_trained ? " · SANDBOX" : ""}
          </span>
        )}

        <select
          className="ctrl-select"
          value={state.vocabulary.name}
          disabled={state.recording.active}
          onChange={(e) => onUpdateSettings({ vocab: e.target.value })}
          aria-label="Vocabulary Set"
        >
          <option value="demo">Demo Vocab (21)</option>
          <option value="benchmark">Benchmark (20)</option>
        </select>
      </div>

      {/* Center Cluster: Sharp Libadwaita Segmented View Switcher */}
      <nav className="segmented" aria-label="Workspace View">
        <button
          type="button"
          className={`seg-btn ${activeTab === "recognize" ? "active" : ""}`}
          onClick={() => onTabChange("recognize")}
        >
          Recognize
        </button>
        <button
          type="button"
          className={`seg-btn ${activeTab === "learn" ? "active" : ""}`}
          onClick={() => onTabChange("learn")}
        >
          Learn Signs
        </button>
        <button
          type="button"
          className={`seg-btn ${activeTab === "evaluate" ? "active" : ""}`}
          onClick={() => onTabChange("evaluate")}
        >
          Evaluate
          {state.eval_session && !state.eval_session.completed
            ? ` (${state.eval_session.trial_index}/${state.eval_session.total_trials})`
            : ""}
        </button>
      </nav>

      {/* Right Cluster: D-08 Input Flip + Camera Source + Live Transport Pill */}
      <div className="header-cluster right">
        <button
          type="button"
          className={`ctrl-btn ${state.camera.flip_input ? "toggle-on" : ""}`}
          disabled={state.recording.active}
          onClick={() => onUpdateSettings({ flip_input: !state.camera.flip_input })}
          title="D-08: Flip webcam frames horizontally before MediaPipe so right-handed signing matches AUTSL"
        >
          Flip Input: {state.camera.flip_input ? "ON" : "OFF"}
        </button>

        <select
          className="ctrl-select"
          value={state.camera.source}
          disabled={state.recording.active}
          onChange={(e) => onUpdateSettings({ camera_source: e.target.value })}
          aria-label="Camera Source"
        >
          <option value="browser">Browser Cam</option>
          {state.capabilities.opencv && (
            <option value="opencv">OpenCV #{state.camera.index}</option>
          )}
        </select>

        <span
          className={`chip mono ${
            transport === "offline" ? "magenta" : transport === "ws" ? "aqua" : ""
          }`}
          title="Localhost Backend Connection"
        >
          <span className="dot" />
          {transport.toUpperCase()}
        </span>
      </div>
    </header>
  );
}
