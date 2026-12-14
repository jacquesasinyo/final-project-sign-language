import { useCallback, useEffect, useMemo, useState } from "react";
import { api } from "../api";
import type { LiveEvalSummary, SavedEvalSession, StudioState } from "../types";

interface EvaluateViewProps {
  state: StudioState;
  onRefresh: () => Promise<unknown>;
  onJumpToRecognize: () => void;
  onError: (msg: string | null) => void;
}

/** Final O4 blocks (docs/decisions.md D-16): 21 signs once + 9 rotated extras = 30 trials, seed = block. */
const FINAL_BLOCKS = [
  { block: 1, signer: "jacques", condition: "bright" },
  { block: 2, signer: "jacques", condition: "dim" },
  { block: 3, signer: "guney", condition: "bright" },
  { block: 4, signer: "guney", condition: "dim" },
];
const FINAL_EXTRAS = 9;

export function EvaluateView({
  state,
  onRefresh,
  onJumpToRecognize,
  onError,
}: EvaluateViewProps) {
  const [signer, setSigner] = useState<string>("guney");
  const [condition, setCondition] = useState<string>("bright");
  const [reps, setReps] = useState<number>(2);
  const [seed, setSeed] = useState<number>(0);
  // 0 = custom / practice; 1..4 = full final block (30 trials); 11..14 = only the 9 extras of block 1..4 (D-16)
  const [block, setBlock] = useState<number>(0);
  const extrasOnly = block > 10;
  const finalBlock = FINAL_BLOCKS.find((b) => b.block === block % 10) ?? null;
  const [sessions, setSessions] = useState<SavedEvalSession[]>([]);
  const [selectedSessionId, setSelectedSessionId] = useState<string>("active");

  const loadSessions = useCallback(async () => {
    try {
      const res = await api.listEvalSessions();
      setSessions(res.sessions);
    } catch {
      // ignore initial listing errors
    }
  }, []);

  useEffect(() => {
    void loadSessions();
  }, [loadSessions, state.eval_session?.trial_index, state.eval_session?.id]);

  const handleStartSession = async () => {
    try {
      onError(null);
      await api.startEval(
        finalBlock
          ? {
              signer: finalBlock.signer,
              condition: finalBlock.condition,
              reps: extrasOnly ? 0 : 1,
              seed: finalBlock.block,
              extras: FINAL_EXTRAS,
              block: finalBlock.block,
            }
          : { signer, condition, reps, seed }
      );
      setSelectedSessionId("active");
      await onRefresh();
      await loadSessions();
    } catch (e) {
      onError(e instanceof Error ? e.message : "Failed to start evaluation session");
    }
  };

  const handleStopSession = async () => {
    try {
      onError(null);
      const finishedId = state.eval_session?.id;
      await api.stopEval();
      await onRefresh();
      await loadSessions();
      if (finishedId) setSelectedSessionId(finishedId);
    } catch (e) {
      onError(e instanceof Error ? e.message : "Failed to finalize evaluation session");
    }
  };

  const activeSession = state.eval_session;
  const inspectedSaved = useMemo(
    () =>
      selectedSessionId === "active"
        ? null
        : sessions.find((s) => s.id === selectedSessionId) ?? sessions[0] ?? null,
    [selectedSessionId, sessions]
  );

  const summary: LiveEvalSummary | null =
    selectedSessionId === "active" && activeSession
      ? activeSession.summary
      : inspectedSaved?.summary ?? activeSession?.summary ?? null;

  const classLabels = useMemo(
    () => (summary ? Object.keys(summary.per_class) : []),
    [summary]
  );

  const perClassSorted = useMemo(() => {
    if (!summary) return [];
    return Object.entries(summary.per_class)
      .map(([name, m]) => ({ name, ...m }))
      .sort((a, b) => a.recall - b.recall || a.name.localeCompare(b.name, "tr"));
  }, [summary]);

  const plannedCount = finalBlock
    ? (extrasOnly ? 0 : state.vocabulary.classes.length) + FINAL_EXTRAS
    : state.vocabulary.classes.length * reps;

  return (
    <div className="eval-layout">
      {/* Top Card: O4 Session Launcher OR Active Session Banner */}
      <section className="panel">
        <div className="panel-header" style={{ flexWrap: "wrap" }}>
          <div className="panel-title">
            <span>Controlled Webcam Evaluation Logger (O4 / LIVE-01..05)</span>
            {state.mode === "sandbox" && <span className="chip warning">SANDBOX PRACTICE</span>}
          </div>
          <span className="chip mono">Official Target ≥ 75% · Internal ≥ 85%</span>
        </div>

        <div className="panel-body">
          {!activeSession ? (
            <div className="eval-config-row">
              <label className="eval-field">
                <span>Session</span>
                <select
                  className="ctrl-select"
                  value={block}
                  onChange={(e) => setBlock(Number(e.target.value))}
                >
                  <option value={0}>Custom / practice</option>
                  {FINAL_BLOCKS.map((b) => (
                    <option key={b.block} value={b.block}>
                      Final block {b.block}: {b.signer} / {b.condition}
                    </option>
                  ))}
                  {FINAL_BLOCKS.map((b) => (
                    <option key={`x${b.block}`} value={10 + b.block}>
                      Missing extras for block {b.block}: {b.signer} / {b.condition} ({FINAL_EXTRAS} trials)
                    </option>
                  ))}
                </select>
              </label>

              <label className="eval-field">
                <span>Signer</span>
                <input
                  type="text"
                  className="ctrl-input"
                  disabled={!!finalBlock}
                  value={finalBlock ? finalBlock.signer : signer}
                  onChange={(e) => setSigner(e.target.value)}
                  placeholder="e.g. guney or jacques"
                />
              </label>

              <label className="eval-field">
                <span>Condition</span>
                <select
                  className="ctrl-select"
                  disabled={!!finalBlock}
                  value={finalBlock ? finalBlock.condition : condition}
                  onChange={(e) => setCondition(e.target.value)}
                >
                  <option value="bright">bright (Condition A)</option>
                  <option value="dim">dim / cluttered (Condition B)</option>
                  <option value="dev">dev (Practice)</option>
                </select>
              </label>

              <label className="eval-field">
                <span>Reps / Sign</span>
                <input
                  type="number"
                  min={1}
                  max={10}
                  className="ctrl-input mono"
                  disabled={!!finalBlock}
                  value={finalBlock ? (extrasOnly ? 0 : 1) : reps}
                  onChange={(e) => setReps(Math.max(1, Number(e.target.value) || 1))}
                  style={{ width: 78 }}
                />
              </label>

              <label className="eval-field">
                <span>Shuffle Seed</span>
                <input
                  type="number"
                  className="ctrl-input mono"
                  disabled={!!finalBlock}
                  value={finalBlock ? finalBlock.block : seed}
                  onChange={(e) => setSeed(Number(e.target.value) || 0)}
                  style={{ width: 84 }}
                />
              </label>

              <div style={{ display: "flex", alignItems: "flex-end", gap: 10 }}>
                <button
                  type="button"
                  className="ctrl-btn primary"
                  style={{ height: 32, padding: "0 14px" }}
                  onClick={() => void handleStartSession()}
                >
                  Start Logged Session ({plannedCount} trials)
                </button>
              </div>
            </div>
          ) : (
            <div className="active-eval-bar">
              <div>
                <div style={{ fontSize: 11.5, color: "var(--ink-secondary)", fontWeight: 700 }}>
                  ACTIVE SESSION: <span className="mono">{activeSession.session_dir}</span>
                </div>
                <div style={{ fontSize: 18, fontWeight: 800, marginTop: 2 }}>
                  {activeSession.completed ? (
                    <span style={{ color: "var(--aqua-deep)" }}>
                      All {activeSession.total_trials} trials recorded!
                    </span>
                  ) : (
                    <>
                      Trial {activeSession.trial_index + 1} / {activeSession.total_trials} — Next Sign:{" "}
                      <span style={{ color: "var(--mocha-deep)" }}>
                        {activeSession.current_target}
                      </span>
                    </>
                  )}
                </div>
              </div>

              <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                {!activeSession.completed && (
                  <button type="button" className="ctrl-btn primary" onClick={onJumpToRecognize}>
                    Go to Camera Stage (Space) →
                  </button>
                )}
                <button
                  type="button"
                  className="ctrl-btn"
                  onClick={() => void handleStopSession()}
                >
                  Finalize &amp; Save Report
                </button>
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Session Report Picker */}
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10, flexWrap: "wrap" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <span style={{ fontSize: 12, fontWeight: 700, color: "var(--ink-secondary)" }}>
            Inspecting Report:
          </span>
          <select
            className="ctrl-select mono"
            value={selectedSessionId}
            onChange={(e) => setSelectedSessionId(e.target.value)}
          >
            {activeSession && (
              <option value="active">
                [LIVE] {activeSession.id} ({activeSession.trial_index}/{activeSession.total_trials})
              </option>
            )}
            {sessions.map((s) => (
              <option key={s.id} value={s.id}>
                {s.id} — {s.completed_trials}/{s.planned_trials} trials
                {!s.is_trained ? " [SANDBOX]" : ""}
              </option>
            ))}
          </select>
        </div>

        {inspectedSaved && !inspectedSaved.is_trained && (
          <span className="chip warning mono">
            SANDBOX SESSION — NOT AN OFFICIAL O4 RESULT
          </span>
        )}
      </div>

      {/* LIVE-04 Metrics Dashboard */}
      {!summary ? (
        <section className="panel">
          <div className="panel-body" style={{ color: "var(--ink-secondary)", padding: 20 }}>
            No completed trials in the selected session yet. Start a logged session above and record
            at least one sign on the Recognize camera stage to compute Clopper-Pearson 95% confidence
            intervals, macro-F1, latency percentiles, and the confusion matrix.
          </div>
        </section>
      ) : (
        <>
          {/* 4-KPI Summary Row */}
          <div className="eval-kpi-grid">
            <div className="panel">
              <div className="panel-body">
                <div className="stat-tile-label">Top-1 Accuracy &amp; 95% CI (LIVE-04)</div>
                <div style={{ fontSize: 26, fontWeight: 800 }} className="mono">
                  {(summary.accuracy * 100).toFixed(1)}%{" "}
                  <span style={{ fontSize: 13, fontWeight: 600, color: "var(--ink-secondary)" }}>
                    ({summary.n_correct}/{summary.n_trials})
                  </span>
                </div>
                <div className="mono" style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}>
                  95% CI: [{(summary.accuracy_ci95[0] * 100).toFixed(1)}% –{" "}
                  {(summary.accuracy_ci95[1] * 100).toFixed(1)}%]
                </div>
              </div>
            </div>

            <div className="panel">
              <div className="panel-body">
                <div className="stat-tile-label">Macro-F1 Score</div>
                <div style={{ fontSize: 26, fontWeight: 800 }} className="mono">
                  {summary.macro_f1.toFixed(3)}
                </div>
                <div style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}>
                  Across {classLabels.length} vocabulary classes
                </div>
              </div>
            </div>

            <div className="panel">
              <div className="panel-body">
                <div className="stat-tile-label">Stop → Prediction Latency (O3)</div>
                <div style={{ fontSize: 22, fontWeight: 800 }} className="mono">
                  {summary.latency_s ? `${(summary.latency_s.median * 1000).toFixed(0)} ms` : "—"}
                </div>
                <div className="mono" style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}>
                  p95:{" "}
                  {summary.latency_s ? `${(summary.latency_s.p95 * 1000).toFixed(0)} ms` : "—"} (≤
                  500 / 1000 ms)
                </div>
              </div>
            </div>

            <div className="panel">
              <div className="panel-body">
                <div className="stat-tile-label">No-Hand / Failed Trials</div>
                <div
                  style={{
                    fontSize: 26,
                    fontWeight: 800,
                    color: summary.no_prediction > 0 ? "var(--viva-magenta)" : "var(--ink-primary)",
                  }}
                  className="mono"
                >
                  {summary.no_prediction}
                </div>
                <div style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}>
                  Counted wrong &amp; reported separately
                </div>
              </div>
            </div>
          </div>

          {/* Confusion Matrix + Per-Class Breakdown */}
          <div className="eval-details-grid">
            <section className="panel">
              <div className="panel-header">
                <div className="panel-title">
                  <span>Confusion Matrix ({classLabels.length}×{classLabels.length})</span>
                </div>
                <span className="chip mono">Rows: True · Cols: Predicted</span>
              </div>
              <div className="panel-body" style={{ overflowX: "auto" }}>
                <div
                  className="cm-grid mono"
                  style={{
                    gridTemplateColumns: `86px repeat(${classLabels.length}, minmax(22px, 1fr))`,
                  }}
                >
                  <div />
                  {classLabels.map((lbl) => (
                    <div key={`ch-${lbl}`} className="cm-col-label" title={lbl}>
                      {lbl.slice(0, 3)}
                    </div>
                  ))}
                  {summary.confusion_matrix.map((row, rIdx) => {
                    const rowMax = Math.max(...row, 1);
                    return (
                      <div key={`r-${rIdx}`} style={{ display: "contents" }}>
                        <div className="cm-row-label" title={classLabels[rIdx]}>
                          {classLabels[rIdx]}
                        </div>
                        {row.map((val, cIdx) => {
                          const isDiag = rIdx === cIdx;
                          let bg = "#F4F3EE";
                          let fg = "#9A9C9F";
                          if (val > 0) {
                            if (isDiag) {
                              bg = val / rowMax >= 0.5 ? "#87CED2" : "#C4E5E7";
                              fg = "#102426";
                            } else {
                              bg = "#BB2649";
                              fg = "#FFFFFF";
                            }
                          }
                          return (
                            <div
                              key={`${rIdx}-${cIdx}`}
                              className="cm-cell"
                              style={{ backgroundColor: bg, color: fg }}
                              title={`True: ${classLabels[rIdx]} → Predicted: ${classLabels[cIdx]} (${val})`}
                            >
                              {val > 0 ? val : "·"}
                            </div>
                          );
                        })}
                      </div>
                    );
                  })}
                </div>

                {summary.most_confused.length > 0 && (
                  <div style={{ marginTop: 8, fontSize: 12 }}>
                    <strong>Most Confused Pairs (EVAL-09): </strong>
                    {summary.most_confused.map(([cnt, tr, pr], idx) => (
                      <span key={idx} className="chip magenta mono" style={{ marginRight: 6 }}>
                        {tr} → {pr} ({cnt})
                      </span>
                    ))}
                  </div>
                )}
              </div>
            </section>

            {/* Weakest-First Per-Class Recall & Precision Table */}
            <section className="panel">
              <div className="panel-header">
                <div className="panel-title">Per-Sign Recall &amp; Precision</div>
                <span className="chip">Sorted Weakest First</span>
              </div>
              <div className="panel-body" style={{ maxHeight: 460, overflowY: "auto" }}>
                <div className="per-class-list">
                  {perClassSorted.map((item) => (
                    <div key={item.name} className="per-class-row">
                      <span style={{ fontWeight: 600 }}>{item.name}</span>
                      <div className="top3-bar-track">
                        <div
                          className="top3-bar-fill rank-0"
                          style={{
                            width: `${Math.max(item.support > 0 ? 2 : 0, item.recall * 100)}%`,
                            backgroundColor:
                              item.support === 0
                                ? "transparent"
                                : item.recall < 0.75
                                ? "var(--viva-magenta)"
                                : "var(--aqua-splash)",
                          }}
                        />
                      </div>
                      <span className="mono" style={{ fontSize: 11.5, textAlign: "right" }}>
                        R {(item.recall * 100).toFixed(0)}% · P {(item.precision * 100).toFixed(0)}% (n=
                        {item.support})
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </section>
          </div>
        </>
      )}
    </div>
  );
}
