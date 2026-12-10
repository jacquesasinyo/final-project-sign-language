import type { PredictionBundle, VocabClass } from "../types";

interface PredictionPanelProps {
  result: PredictionBundle | null;
  classes: VocabClass[];
  recordingActive: boolean;
}

export function PredictionPanel({ result, classes, recordingActive }: PredictionPanelProps) {
  const glossMap = new Map(classes.map((c) => [c.tr, c.en]));
  const predictedWord = result?.predicted;
  const englishGloss = predictedWord ? glossMap.get(predictedWord) : undefined;
  const latency = result?.latency;

  const targetMs = latency?.o3_target_ms ?? 500;
  const normPct = latency ? Math.min(100, (latency.normalise_ms / targetMs) * 100) : 0;
  const fwdPct = latency ? Math.min(100 - normPct, (latency.model_forward_ms / targetMs) * 100) : 0;

  return (
    <div className="right-stack">
      {/* Hero Prediction & Top-3 Candidates Card */}
      <section className="panel">
        <div className="panel-header">
          <div className="panel-title">
            <span>Recognition Output</span>
            {result?.mode === "sandbox" && <span className="chip warning">SANDBOX</span>}
          </div>
          {result && (
            <span className="chip mono">
              {result.n_frames} frames · {result.duration_s.toFixed(2)}s
            </span>
          )}
        </div>

        <div className="panel-body">
          {recordingActive ? (
            <div style={{ padding: "18px 4px", color: "var(--viva-magenta)", fontWeight: 700 }}>
              ● Streaming landmarks live… release / press Space to classify.
            </div>
          ) : !result ? (
            <div style={{ padding: "18px 4px", color: "var(--ink-secondary)" }}>
              Press <strong className="mono">Space</strong> or click <strong>Start Recording</strong> to capture a{" "}
              <span className="mono">1.5–3.0s</span> isolated TİD sign.
            </div>
          ) : result.status === "too_short" ? (
            <div
              style={{
                background: "var(--illuminating-soft)",
                border: "1px solid var(--illuminating-border)",
                color: "var(--illuminating-ink)",
                borderRadius: "var(--radius-sm)",
                padding: "10px 12px",
                fontWeight: 600,
              }}
            >
              {result.message}
            </div>
          ) : result.status === "no_hand" || result.status === "failed" ? (
            <div
              style={{
                background: "var(--magenta-soft)",
                border: "1px solid var(--magenta-border)",
                color: "var(--viva-magenta)",
                borderRadius: "var(--radius-sm)",
                padding: "10px 12px",
                fontWeight: 600,
              }}
            >
              {result.message}
            </div>
          ) : (
            <>
              <div className="hero-prediction">
                <div>
                  <div className="hero-word">{result.predicted}</div>
                  <div className="hero-gloss-en">
                    {englishGloss ? `“${englishGloss}”` : "TİD isolated gloss"}
                    {result.status === "uncertain" ? " · below threshold" : ""}
                  </div>
                </div>
                <div className="hero-conf mono">
                  {((result.confidence ?? 0) * 100).toFixed(1)}%
                </div>
              </div>

              {result.eval_trial && (
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    padding: "6px 10px",
                    borderRadius: "var(--radius-sm)",
                    background: result.eval_trial.correct
                      ? "var(--aqua-soft)"
                      : "var(--magenta-soft)",
                    border: `1px solid ${
                      result.eval_trial.correct ? "var(--aqua-border)" : "var(--magenta-border)"
                    }`,
                    fontSize: 12,
                    fontWeight: 700,
                  }}
                >
                  <span>
                    Trial #{result.eval_trial.trial} target: {result.eval_trial.target}
                  </span>
                  <span>{result.eval_trial.correct ? "CORRECT" : "MISMATCH"}</span>
                </div>
              )}

              {result.top3 && (
                <div className="top3-list">
                  {result.top3.map((item, idx) => (
                    <div key={item.index} className="top3-row">
                      <span className="top3-rank mono">0{idx + 1}</span>
                      <span className="top3-label" title={item.label}>
                        {item.label}
                      </span>
                      <div className="top3-bar-track">
                        <div
                          className={`top3-bar-fill rank-${idx}`}
                          style={{ width: `${Math.max(1.5, item.prob * 100)}%` }}
                        />
                      </div>
                      <span className="mono" style={{ textAlign: "right", fontWeight: 600 }}>
                        {(item.prob * 100).toFixed(1)}%
                      </span>
                    </div>
                  ))}
                </div>
              )}

              {result.rt04_cache_comparison && (
                <div className="chip aqua mono" style={{ alignSelf: "flex-start" }}>
                  RT-04 max |Δfeature| ={" "}
                  {result.rt04_cache_comparison.max_abs_feature_diff.toExponential(2)}
                </div>
              )}
            </>
          )}
        </div>
      </section>

      {/* O3 / EVAL-07 Streaming Post-Stop Latency Card */}
      <section className="panel">
        <div className="panel-header">
          <div className="panel-title">
            <span>O3 Post-Stop Latency (EVAL-07)</span>
          </div>
          {latency && (
            <span
              className={`chip mono ${
                latency.post_stop_ms <= latency.o3_target_ms ? "aqua" : "magenta"
              }`}
            >
              {latency.post_stop_ms.toFixed(1)} ms / {latency.o3_target_ms} ms budget
            </span>
          )}
        </div>

        <div className="panel-body">
          <div className="latency-bar-wrap">
            <div className="latency-track" title="Proportion of 500 ms O3 median target">
              <div className="lat-seg-norm" style={{ width: `${normPct}%` }} />
              <div className="lat-seg-fwd" style={{ width: `${fwdPct}%` }} />
            </div>
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                fontSize: 11,
                color: "var(--ink-secondary)",
              }}
              className="mono"
            >
              <span>0 ms</span>
              <span>Aqua: Normalise · Mocha: Forward</span>
              <span>500 ms (O3)</span>
            </div>
          </div>

          <div className="latency-grid">
            <div className="stat-tile">
              <div className="stat-tile-label">Post-Stop</div>
              <div className="stat-tile-val mono">
                {latency ? `${latency.post_stop_ms.toFixed(1)} ms` : "—"}
              </div>
            </div>
            <div className="stat-tile">
              <div className="stat-tile-label">Model Fwd</div>
              <div className="stat-tile-val mono">
                {latency ? `${latency.model_forward_ms.toFixed(1)} ms` : "—"}
              </div>
            </div>
            <div className="stat-tile">
              <div className="stat-tile-label">MP / Frame</div>
              <div className="stat-tile-val mono">
                {latency?.mediapipe ? `${latency.mediapipe.median_ms.toFixed(1)} ms` : "—"}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Quick Kinematics & Tracking Summary Tile */}
      {result?.kinematics && (
        <section className="panel">
          <div className="panel-header">
            <div className="panel-title">Clip Tracking & Activity (O5 / D-07)</div>
            <span className="chip mono">
              {result.kinematics.fps_effective.toFixed(0)} FPS
            </span>
          </div>
          <div className="panel-body">
            <div className="latency-grid">
              <div className="stat-tile">
                <div className="stat-tile-label">L / R Hand Rate</div>
                <div className="stat-tile-val mono">
                  {(result.kinematics.tracking.left_rate * 100).toFixed(0)}% /{" "}
                  {(result.kinematics.tracking.right_rate * 100).toFixed(0)}%
                </div>
              </div>
              <div className="stat-tile">
                <div className="stat-tile-label">Active Span</div>
                <div className="stat-tile-val mono">
                  {(result.kinematics.activity.active_fraction * 100).toFixed(0)}%
                </div>
              </div>
              <div className="stat-tile">
                <div className="stat-tile-label">Peak Speed</div>
                <div className="stat-tile-val mono">
                  {result.kinematics.velocity.peak_speed.toFixed(2)} sw/s
                </div>
              </div>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
