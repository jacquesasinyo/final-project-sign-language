import { useEffect, useMemo, useRef, useState } from "react";
import type { PredictionBundle } from "../types";
import { SkeletonViewport } from "./SkeletonViewport";

interface TimelineDockProps {
  result: PredictionBundle | null;
}

const SERIES_STYLES = [
  { stroke: "#246B70", fill: "rgba(135, 206, 210, 0.22)", dash: undefined }, // #1 Deep Aqua + Aqua Splash fill
  { stroke: "#A47864", fill: "none", dash: undefined },                      // #2 Mocha Mousse
  { stroke: "#BB2649", fill: "none", dash: undefined },                      // #3 Viva Magenta
  { stroke: "#2D3033", fill: "none", dash: "4 2.5" },                        // #4 Charcoal dashed
  { stroke: "#8C8E91", fill: "none", dash: "2 2" },                          // #5 Ultimate Gray dotted
];

function heatCellColor(p: number): { bg: string; fg: string } {
  if (p < 0.03) return { bg: "#F3F2EC", fg: "#8B8D90" };
  if (p < 0.12) return { bg: "#E3E6E2", fg: "#4B4E52" };
  if (p < 0.28) return { bg: "#C2E3E5", fg: "#13292B" };
  if (p < 0.52) return { bg: "#87CED2", fg: "#102426" };
  if (p < 0.76) return { bg: "#4C9CA1", fg: "#FFFFFF" };
  return { bg: "#22656A", fg: "#FFFFFF" };
}

export function TimelineDock({ result }: TimelineDockProps) {
  const [probMode, setProbMode] = useState<"lines" | "matrix">("lines");
  const [matrixSort, setMatrixSort] = useState<"ranked" | "alpha">("ranked");
  const [cursorRatio, setCursorRatio] = useState<number>(1.0);
  const [pinned, setPinned] = useState<boolean>(false);
  const [playing, setPlaying] = useState<boolean>(false);
  const [slowMo, setSlowMo] = useState<boolean>(false);

  const playRef = useRef<number | null>(null);

  // Reset scrubber to 1.0 (final clip prediction) when a new clip arrives
  useEffect(() => {
    setPlaying(false);
    setPinned(false);
    setCursorRatio(1.0);
  }, [result?.timestamp]);

  const durationS = result?.kinematics?.duration_s ?? result?.duration_s ?? 2.0;

  // Smooth requestAnimationFrame replay loop syncing all 4 tracks + 2D skeleton
  useEffect(() => {
    if (!playing || !result?.timeline) return;
    let lastTs = performance.now();
    let ratio = cursorRatio >= 0.99 ? 0 : cursorRatio;

    const step = (now: number) => {
      const dt = (now - lastTs) / 1000;
      lastTs = now;
      const speed = slowMo ? 0.35 : 1.0;
      ratio += (dt * speed) / Math.max(durationS, 0.5);
      if (ratio >= 1.0) {
        setCursorRatio(1.0);
        setPlaying(false);
        return;
      }
      setCursorRatio(ratio);
      playRef.current = window.requestAnimationFrame(step);
    };
    playRef.current = window.requestAnimationFrame(step);
    return () => {
      if (playRef.current !== null) window.cancelAnimationFrame(playRef.current);
    };
  }, [playing, slowMo, durationS, result?.timeline]);

  const timeline = result?.timeline;
  const attention = result?.attention;
  const kinematics = result?.kinematics;

  // Map cursorRatio -> nearest slice index (0..K-1), raw frame index (0..F-1), and T=48 index
  const sliceIdx = useMemo(() => {
    if (!timeline || timeline.times_s.length === 0) return 0;
    const tTarget = cursorRatio * durationS;
    let best = 0;
    let bestDist = Infinity;
    timeline.times_s.forEach((t, idx) => {
      const d = Math.abs(t - tTarget);
      if (d < bestDist) {
        bestDist = d;
        best = idx;
      }
    });
    return best;
  }, [timeline, cursorRatio, durationS]);

  const rawFrameIdx = useMemo(() => {
    if (!kinematics) return 0;
    return Math.min(
      kinematics.n_raw_frames - 1,
      Math.max(0, Math.round(cursorRatio * (kinematics.n_raw_frames - 1)))
    );
  }, [kinematics, cursorRatio]);

  const seqStepIdx = useMemo(() => {
    const T = kinematics?.skeleton.seq_len ?? 48;
    return Math.min(T - 1, Math.max(0, Math.round(cursorRatio * (T - 1))));
  }, [kinematics, cursorRatio]);

  // Matrix row ordering (Ranked by final+peak score vs Alphabetical)
  const matrixRows = useMemo(() => {
    if (!timeline) return [];
    const items = timeline.labels.map((label, cIdx) => {
      const series = timeline.matrix.map((row) => row[cIdx]);
      const finalP = series[series.length - 1] ?? 0;
      const peakP = Math.max(...series, 0);
      return { cIdx, label, series, finalP, peakP, score: finalP + 0.35 * peakP };
    });
    if (matrixSort === "ranked") {
      items.sort((a, b) => b.score - a.score);
    } else {
      items.sort((a, b) => a.label.localeCompare(b.label, "tr"));
    }
    return items;
  }, [timeline, matrixSort]);

  if (!result || !timeline || !kinematics) {
    return (
      <section className="panel">
        <div className="panel-header">
          <div className="panel-title">
            <span>Synchronized Multi-Track Diagnostics</span>
            <span className="chip">Awaiting Clip</span>
          </div>
        </div>
        <div className="panel-body" style={{ color: "var(--ink-secondary)", padding: "18px 14px" }}>
          Record a <span className="mono">1.5–3.0s</span> sign above to inspect time-resolved class
          probabilities (Top-5 curves &amp; all-classes matrix), M1 temporal attention weights,
          normalized Left/Right hand velocity, O5 tracking dropouts, and 2D skeleton replay.
        </div>
      </section>
    );
  }

  const W = 760;
  const cursorX = cursorRatio * W;
  const cursorTimeS = cursorRatio * durationS;

  const handlePointerScrub = (e: React.MouseEvent<HTMLElement | SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const r = Math.min(1, Math.max(0, (e.clientX - rect.left) / Math.max(rect.width, 1)));
    setPlaying(false);
    setCursorRatio(r);
  };

  // Idle zone shading coordinates (D-07)
  const F = kinematics.n_raw_frames;
  const leadIdleW = (kinematics.activity.lead_idle_frames / Math.max(F, 1)) * W;
  const trailIdleW = (kinematics.activity.trail_idle_frames / Math.max(F, 1)) * W;

  // Track 1 (Top-5 Contenders SVG geometry)
  const H_PROB = 162;
  const xForSlice = (kIdx: number) =>
    timeline.times_s.length <= 1
      ? W
      : (timeline.times_s[kIdx] / Math.max(durationS, 0.01)) * W;
  const yForProb = (p: number) => H_PROB - 12 - p * (H_PROB - 24);

  // Track 2 (M1 Attention SVG geometry)
  const H_ATT = 72;
  const attWeights = attention?.weights ?? null;
  const maxAtt = attWeights ? Math.max(...attWeights, 1 / attWeights.length, 0.01) : 1;
  const uniformAttY = attWeights
    ? H_ATT - 8 - (1 / attWeights.length / maxAtt) * (H_ATT - 18)
    : H_ATT / 2;

  // Track 3 (Hand Velocity SVG geometry)
  const H_VEL = 74;
  const maxVel = Math.max(kinematics.velocity.peak_speed, 0.5);
  const xForFrame = (fIdx: number) => (fIdx / Math.max(F - 1, 1)) * W;
  const yForVel = (v: number) => H_VEL - 8 - (v / maxVel) * (H_VEL - 18);

  return (
    <section className="panel">
      {/* Unified Timeline Toolbar */}
      <div className="panel-header" style={{ flexWrap: "wrap" }}>
        <div className="panel-title">
          <span>Synchronized Temporal Diagnostics</span>
          <span className="chip mono">
            t = {cursorTimeS.toFixed(2)}s / {durationS.toFixed(2)}s
          </span>
          {pinned && (
            <span className="chip warning mono" title="Click any chart to unpin cursor">
              PINNED
            </span>
          )}
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <div className="segmented">
            <button
              type="button"
              className={`seg-btn ${probMode === "lines" ? "active" : ""}`}
              style={{ padding: "3px 10px", fontSize: 12 }}
              onClick={() => setProbMode("lines")}
            >
              Top-5 Curves
            </button>
            <button
              type="button"
              className={`seg-btn ${probMode === "matrix" ? "active" : ""}`}
              style={{ padding: "3px 10px", fontSize: 12 }}
              onClick={() => setProbMode("matrix")}
            >
              All-{timeline.labels.length} Matrix
            </button>
          </div>

          {probMode === "matrix" && (
            <button
              type="button"
              className="ctrl-btn"
              style={{ height: 27, fontSize: 11.5 }}
              onClick={() => setMatrixSort((s) => (s === "ranked" ? "alpha" : "ranked"))}
            >
              Sort: {matrixSort === "ranked" ? "By Probability" : "A–Z"}
            </button>
          )}

          <span className="chip mono" title="Batched prefix-slice compute time">
            {timeline.times_s.length} slices · {timeline.compute_ms.toFixed(1)} ms
          </span>
        </div>
      </div>

      <div className="timeline-dock-grid">
        {/* Left: Stacked Synchronized Tracks */}
        <div className="tracks-column">
          {/* TRACK 1: AI Probability Evolution (Top-5 Line Chart OR All-Classes Matrix) */}
          <div className="track-box">
            <div className="track-head">
              <span className="track-label">
                01 · Class Probability Evolution{" "}
                <span style={{ fontWeight: 400, color: "var(--ink-muted)" }}>
                  (hover to scrub · click to {pinned ? "unpin" : "pin"})
                </span>
              </span>
              <div className="track-readout mono">
                {timeline.top_classes.slice(0, 4).map((tc, idx) => (
                  <span key={tc.index} className="legend-item">
                    <i
                      className="swatch"
                      style={{ background: SERIES_STYLES[idx]?.stroke ?? "#939597" }}
                    />
                    <strong>{tc.label}</strong>{" "}
                    {((tc.series[sliceIdx] ?? 0) * 100).toFixed(1)}%
                  </span>
                ))}
              </div>
            </div>

            {probMode === "lines" ? (
              <svg
                viewBox={`0 0 ${W} ${H_PROB}`}
                className="track-svg"
                onMouseMove={(e) => !pinned && handlePointerScrub(e)}
                onClick={(e) => {
                  handlePointerScrub(e);
                  setPinned((p) => !p);
                }}
                onMouseLeave={() => {
                  if (!pinned && !playing) setCursorRatio(1.0);
                }}
              >
                {/* D-07 Leading & Trailing Idle Rest Shading */}
                {leadIdleW > 1 && (
                  <rect x={0} y={0} width={leadIdleW} height={H_PROB} fill="rgba(147,149,151,0.11)" />
                )}
                {trailIdleW > 1 && (
                  <rect
                    x={W - trailIdleW}
                    y={0}
                    width={trailIdleW}
                    height={H_PROB}
                    fill="rgba(147,149,151,0.11)"
                  />
                )}

                {/* Horizontal 0% / 50% / 100% Grid Hairlines */}
                {[0, 0.25, 0.5, 0.75, 1.0].map((g) => {
                  const y = yForProb(g);
                  return (
                    <g key={g}>
                      <line
                        x1={0}
                        y1={y}
                        x2={W}
                        y2={y}
                        stroke={g === 0 || g === 1 ? "#D6D4CC" : "#E8E6DF"}
                        strokeWidth="1"
                      />
                      {(g === 0 || g === 0.5 || g === 1) && (
                        <text x={4} y={y - 3} fontSize="9.5" fill="#7A7D80" fontFamily="var(--font-mono)">
                          {Math.round(g * 100)}%
                        </text>
                      )}
                    </g>
                  );
                })}

                {/* Top-5 Class Curves (render #5 -> #1 so winner sits sharpest on top) */}
                {[...timeline.top_classes]
                  .slice(0, 5)
                  .reverse()
                  .map((tc, revIdx, arr) => {
                    const rank = arr.length - 1 - revIdx;
                    const style = SERIES_STYLES[rank] ?? SERIES_STYLES[4];
                    const pts = tc.series.map((p, kIdx) => [xForSlice(kIdx), yForProb(p)] as const);
                    const lineD = pts
                      .map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`)
                      .join(" ");
                    const areaD =
                      rank === 0 && pts.length > 1
                        ? `${lineD} L${pts[pts.length - 1][0].toFixed(1)},${yForProb(0).toFixed(
                            1
                          )} L${pts[0][0].toFixed(1)},${yForProb(0).toFixed(1)} Z`
                        : null;
                    const activePt = pts[sliceIdx];

                    return (
                      <g key={tc.index}>
                        {areaD && <path d={areaD} fill={style.fill} />}
                        <path
                          d={lineD}
                          fill="none"
                          stroke={style.stroke}
                          strokeWidth={rank === 0 ? 2.4 : 1.65}
                          strokeDasharray={style.dash}
                          strokeLinejoin="round"
                          strokeLinecap="round"
                        />
                        {activePt && (
                          <circle
                            cx={activePt[0]}
                            cy={activePt[1]}
                            r={rank === 0 ? 3.8 : 2.8}
                            fill="#FAF9F6"
                            stroke={style.stroke}
                            strokeWidth="2"
                          />
                        )}
                      </g>
                    );
                  })}

                {/* Synchronized Vertical Hairline Cursor */}
                <line
                  x1={cursorX}
                  y1={0}
                  x2={cursorX}
                  y2={H_PROB}
                  stroke="#BB2649"
                  strokeWidth="1.25"
                />
              </svg>
            ) : (
              /* MODE B: All-Classes Temporal Probability Matrix (Every Sign Option Over Time Together) */
              <div className="prob-matrix-wrap">
                <div
                  className="prob-matrix-header mono"
                  style={{
                    gridTemplateColumns: `104px repeat(${timeline.times_s.length}, 1fr) 56px`,
                  }}
                >
                  <span>SIGN</span>
                  {timeline.times_s.map((t, kIdx) => (
                    <span
                      key={kIdx}
                      className={`matrix-col-head ${kIdx === sliceIdx ? "active" : ""}`}
                      onMouseEnter={() => !pinned && setCursorRatio(t / Math.max(durationS, 0.01))}
                      onClick={() => {
                        setCursorRatio(t / Math.max(durationS, 0.01));
                        setPinned((p) => !p);
                      }}
                    >
                      {t.toFixed(1)}s
                    </span>
                  ))}
                  <span style={{ textAlign: "right" }}>@CURSOR</span>
                </div>

                <div className="prob-matrix-rows">
                  {matrixRows.map((row) => {
                    const curP = row.series[sliceIdx] ?? 0;
                    return (
                      <div
                        key={row.cIdx}
                        className="prob-matrix-row"
                        style={{
                          gridTemplateColumns: `104px repeat(${timeline.times_s.length}, 1fr) 56px`,
                        }}
                      >
                        <span className="matrix-row-label" title={row.label}>
                          {row.label}
                        </span>
                        {row.series.map((p, kIdx) => {
                          const { bg, fg } = heatCellColor(p);
                          return (
                            <div
                              key={kIdx}
                              className={`matrix-cell mono ${kIdx === sliceIdx ? "cursor-col" : ""}`}
                              style={{ backgroundColor: bg, color: fg }}
                              title={`${row.label} @ ${timeline.times_s[kIdx].toFixed(2)}s: ${(
                                p * 100
                              ).toFixed(1)}%`}
                              onMouseEnter={() =>
                                !pinned &&
                                setCursorRatio(
                                  timeline.times_s[kIdx] / Math.max(durationS, 0.01)
                                )
                              }
                              onClick={() => {
                                setCursorRatio(
                                  timeline.times_s[kIdx] / Math.max(durationS, 0.01)
                                );
                                setPinned((prev) => !prev);
                              }}
                            >
                              {p >= 0.16 ? `${Math.round(p * 100)}` : ""}
                            </div>
                          );
                        })}
                        <span className="mono matrix-row-cur">
                          {(curP * 100).toFixed(1)}%
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>

          {/* TRACK 2: M1 Temporal Attention Profile (MOD-02 / D-07) */}
          <div className="track-box">
            <div className="track-head">
              <span className="track-label">02 · M1 Temporal Attention Weights (T=48)</span>
              <span className="track-readout mono">
                {attWeights
                  ? `Step ${seqStepIdx + 1}/48 · weight ${(attWeights[seqStepIdx] * 100).toFixed(
                      2
                    )}% (${(attWeights[seqStepIdx] * attWeights.length).toFixed(2)}× uniform)`
                  : "M0 active — no AttentionPool layer"}
              </span>
            </div>

            {attWeights ? (
              <svg
                viewBox={`0 0 ${W} ${H_ATT}`}
                className="track-svg compact"
                onMouseMove={(e) => !pinned && handlePointerScrub(e)}
                onClick={(e) => {
                  handlePointerScrub(e);
                  setPinned((p) => !p);
                }}
              >
                {leadIdleW > 1 && (
                  <rect x={0} y={0} width={leadIdleW} height={H_ATT} fill="rgba(147,149,151,0.11)" />
                )}
                {trailIdleW > 1 && (
                  <rect
                    x={W - trailIdleW}
                    y={0}
                    width={trailIdleW}
                    height={H_ATT}
                    fill="rgba(147,149,151,0.11)"
                  />
                )}
                {/* Uniform 1/48 baseline */}
                <line
                  x1={0}
                  y1={uniformAttY}
                  x2={W}
                  y2={uniformAttY}
                  stroke="#B6B4AC"
                  strokeDasharray="3 3"
                  strokeWidth="1"
                />
                {(() => {
                  const pts = attWeights.map((w, i) => [
                    (i / Math.max(attWeights.length - 1, 1)) * W,
                    H_ATT - 8 - (w / maxAtt) * (H_ATT - 18),
                  ] as const);
                  const lineD = pts
                    .map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`)
                    .join(" ");
                  const areaD = `${lineD} L${W},${H_ATT - 8} L0,${H_ATT - 8} Z`;
                  return (
                    <>
                      <path d={areaD} fill="rgba(164, 120, 100, 0.24)" />
                      <path d={lineD} fill="none" stroke="#A47864" strokeWidth="2" />
                    </>
                  );
                })()}
                <line x1={cursorX} y1={0} x2={cursorX} y2={H_ATT} stroke="#BB2649" strokeWidth="1.25" />
              </svg>
            ) : (
              <div style={{ padding: "8px 10px", fontSize: 12, color: "var(--ink-secondary)" }}>
                M0 (CNN-BiLSTM) classifies from its final recurrent state. Switch to an M1
                (BiGRU + AttentionPool) run in the headerbar to inspect frame-level attention.
              </div>
            )}
          </div>

          {/* TRACK 3: Normalized Hand Velocity & D-07 Active Gesture Span */}
          <div className="track-box">
            <div className="track-head">
              <span className="track-label">
                03 · Hand Kinematics &amp; D-07 Idle Zones{" "}
                <span style={{ fontWeight: 400, color: "var(--ink-muted)" }}>(shoulder-widths / s)</span>
              </span>
              <div className="track-readout mono">
                <span className="legend-item">
                  <i className="swatch" style={{ background: "#2B757A" }} />L{" "}
                  {(kinematics.velocity.left_speed[rawFrameIdx] ?? 0).toFixed(2)}
                </span>
                <span className="legend-item">
                  <i className="swatch" style={{ background: "#A47864" }} />R{" "}
                  {(kinematics.velocity.right_speed[rawFrameIdx] ?? 0).toFixed(2)}
                </span>
                <span>
                  {kinematics.activity.active_mask[rawFrameIdx] ? "ACTIVE" : "IDLE REST"}
                </span>
              </div>
            </div>

            <svg
              viewBox={`0 0 ${W} ${H_VEL}`}
              className="track-svg compact"
              onMouseMove={(e) => !pinned && handlePointerScrub(e)}
              onClick={(e) => {
                handlePointerScrub(e);
                setPinned((p) => !p);
              }}
            >
              {leadIdleW > 1 && (
                <rect x={0} y={0} width={leadIdleW} height={H_VEL} fill="rgba(147,149,151,0.12)" />
              )}
              {trailIdleW > 1 && (
                <rect
                  x={W - trailIdleW}
                  y={0}
                  width={trailIdleW}
                  height={H_VEL}
                  fill="rgba(147,149,151,0.12)"
                />
              )}
              <line x1={0} y1={H_VEL - 8} x2={W} y2={H_VEL - 8} stroke="#D6D4CC" strokeWidth="1" />
              {(() => {
                const lD = kinematics.velocity.left_speed
                  .map((v, i) => `${i === 0 ? "M" : "L"}${xForFrame(i).toFixed(1)},${yForVel(v).toFixed(1)}`)
                  .join(" ");
                const rD = kinematics.velocity.right_speed
                  .map((v, i) => `${i === 0 ? "M" : "L"}${xForFrame(i).toFixed(1)},${yForVel(v).toFixed(1)}`)
                  .join(" ");
                return (
                  <>
                    <path d={rD} fill="none" stroke="#A47864" strokeWidth="1.65" />
                    <path d={lD} fill="none" stroke="#2B757A" strokeWidth="1.9" />
                  </>
                );
              })()}
              <line x1={cursorX} y1={0} x2={cursorX} y2={H_VEL} stroke="#BB2649" strokeWidth="1.25" />
            </svg>
          </div>

          {/* TRACK 4: O5 Landmark Tracking & Dropout Strip */}
          <div className="track-box">
            <div className="track-head">
              <span className="track-label">
                04 · O5 Landmark Presence &amp; Dropouts ({F} raw frames)
              </span>
              <div className="track-readout mono">
                <span>
                  Drops — L: <strong>{kinematics.tracking.left_drop_frames}</strong> · R:{" "}
                  <strong>{kinematics.tracking.right_drop_frames}</strong>
                </span>
                <span className="legend-item">
                  <i className="swatch" style={{ background: "#87CED2" }} /> Tracked
                </span>
                <span className="legend-item">
                  <i className="swatch" style={{ background: "#BB2649" }} /> Dropped (NaN)
                </span>
              </div>
            </div>

            <svg
              viewBox={`0 0 ${W} 44`}
              className="track-svg strip"
              onMouseMove={(e) => !pinned && handlePointerScrub(e)}
              onClick={(e) => {
                handlePointerScrub(e);
                setPinned((p) => !p);
              }}
            >
              {(
                [
                  ["L", kinematics.tracking.left_present, 4],
                  ["R", kinematics.tracking.right_present, 18],
                  ["S", kinematics.tracking.shoulders_present, 32],
                ] as const
              ).map(([tag, arr, yTop]) => {
                const cellW = W / Math.max(arr.length, 1);
                return (
                  <g key={tag}>
                    {arr.map((ok, fIdx) => (
                      <rect
                        key={fIdx}
                        x={fIdx * cellW}
                        y={yTop}
                        width={Math.max(cellW - 0.5, 0.8)}
                        height={9}
                        fill={ok ? "#87CED2" : "#BB2649"}
                        opacity={ok ? 0.85 : 0.95}
                      />
                    ))}
                    <text
                      x={4}
                      y={yTop + 7.8}
                      fontSize="8.5"
                      fontWeight="700"
                      fill="#112628"
                      fontFamily="var(--font-mono)"
                    >
                      {tag}
                    </text>
                  </g>
                );
              })}
              <line x1={cursorX} y1={0} x2={cursorX} y2={44} stroke="#1B1D1F" strokeWidth="1.4" />
            </svg>
          </div>
        </div>

        {/* Right: Synchronized 2D Normalized Skeleton & Wrist Trajectory Canvas */}
        <SkeletonViewport
          kinematics={kinematics}
          cursorRatio={cursorRatio}
          playing={playing}
          slowMo={slowMo}
          onTogglePlay={() => setPlaying((p) => !p)}
          onToggleSlowMo={() => setSlowMo((s) => !s)}
        />
      </div>
    </section>
  );
}
