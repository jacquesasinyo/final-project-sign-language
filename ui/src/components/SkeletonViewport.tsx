import type { KinematicsData } from "../types";

interface SkeletonViewportProps {
  kinematics: KinematicsData;
  cursorRatio: number;
  playing: boolean;
  slowMo: boolean;
  onTogglePlay: () => void;
  onToggleSlowMo: () => void;
}

// MediaPipe 21-landmark hand bone topology
const HAND_BONES: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4],         // thumb
  [0, 5], [5, 6], [6, 7], [7, 8],         // index
  [0, 9], [9, 10], [10, 11], [11, 12],    // middle
  [0, 13], [13, 14], [14, 15], [15, 16],  // ring
  [0, 17], [17, 18], [18, 19], [19, 20],  // pinky
  [5, 9], [9, 13], [13, 17],              // palm knuckle arch
];

// Pose indices in POSE_IDX = [0 nose, 11 l_sh, 12 r_sh, 13 l_el, 14 r_el, 15 l_wr, 16 r_wr]
const POSE_BONES: [number, number][] = [
  [1, 2], // shoulders
  [1, 3], [3, 5], // left arm
  [2, 4], [4, 6], // right arm
];

// Map normalised shoulder-centred coordinates (-1.6..+1.6 sw) into a 260x260 SVG viewport
function toSvg(pt: [number, number]): [number, number] {
  const cx = 130;
  const cy = 128;
  const scale = 74; // 1.0 shoulder-width = 74 px
  return [cx + pt[0] * scale, cy + pt[1] * scale];
}

function buildTrailSegments(
  trail: ([number, number] | null)[],
  maxIdx: number
): string[] {
  const segments: string[] = [];
  let cur: string[] = [];
  for (let i = 0; i <= maxIdx && i < trail.length; i++) {
    const pt = trail[i];
    if (!pt) {
      if (cur.length > 1) segments.push(cur.join(" "));
      cur = [];
    } else {
      const [x, y] = toSvg(pt);
      cur.push(`${cur.length === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`);
    }
  }
  if (cur.length > 1) segments.push(cur.join(" "));
  return segments;
}

export function SkeletonViewport({
  kinematics,
  cursorRatio,
  playing,
  slowMo,
  onTogglePlay,
  onToggleSlowMo,
}: SkeletonViewportProps) {
  const { frames, left_wrist_trail, right_wrist_trail, seq_len } = kinematics.skeleton;
  const stepIdx = Math.min(
    seq_len - 1,
    Math.max(0, Math.round(cursorRatio * (seq_len - 1)))
  );
  const frame = frames[stepIdx];

  const fullLeftPaths = buildTrailSegments(left_wrist_trail, seq_len - 1);
  const fullRightPaths = buildTrailSegments(right_wrist_trail, seq_len - 1);
  const activeLeftPaths = buildTrailSegments(left_wrist_trail, stepIdx);
  const activeRightPaths = buildTrailSegments(right_wrist_trail, stepIdx);

  return (
    <div className="skeleton-card">
      <div className="skeleton-card-head">
        <div>
          <div className="panel-title">Normalized Input (PRE-02)</div>
          <div className="mono" style={{ fontSize: 11, color: "var(--ink-secondary)" }}>
            Step {stepIdx + 1}/{seq_len} · t={frame.t.toFixed(2)}s
          </div>
        </div>
        <div style={{ display: "flex", gap: 5 }}>
          <button
            type="button"
            className={`ctrl-btn ${slowMo ? "toggle-on" : ""}`}
            style={{ height: 26, padding: "0 8px", fontSize: 11.5 }}
            onClick={onToggleSlowMo}
            title="0.35x Slow-Motion Replay"
          >
            0.35×
          </button>
          <button
            type="button"
            className={`ctrl-btn ${playing ? "primary" : ""}`}
            style={{ height: 26, padding: "0 9px", fontSize: 11.5 }}
            onClick={onTogglePlay}
          >
            {playing ? "⏸ Pause" : "▶ Replay"}
          </button>
        </div>
      </div>

      <div className="skeleton-svg-wrap">
        <svg viewBox="0 0 260 260" className="skeleton-svg" role="img" aria-label="2D Normalized Skeleton">
          {/* Shoulder-width calibration grid rings & origin crosshairs */}
          <circle cx="130" cy="128" r="37" fill="none" stroke="#E2E0D8" strokeDasharray="2 2" />
          <circle cx="130" cy="128" r="74" fill="none" stroke="#E2E0D8" />
          <line x1="16" y1="128" x2="244" y2="128" stroke="#E5E3DC" strokeWidth="1" />
          <line x1="130" y1="16" x2="130" y2="244" stroke="#E5E3DC" strokeWidth="1" />

          {/* Ghost full-clip wrist trails */}
          {fullLeftPaths.map((d, i) => (
            <path key={`gl-${i}`} d={d} fill="none" stroke="rgba(43,117,122,0.18)" strokeWidth="1.75" />
          ))}
          {fullRightPaths.map((d, i) => (
            <path key={`gr-${i}`} d={d} fill="none" stroke="rgba(164,120,100,0.2)" strokeWidth="1.75" />
          ))}

          {/* Active wrist trajectory trails up to current cursor step */}
          {activeLeftPaths.map((d, i) => (
            <path
              key={`al-${i}`}
              d={d}
              fill="none"
              stroke="#2B757A"
              strokeWidth="2.4"
              strokeLinecap="round"
            />
          ))}
          {activeRightPaths.map((d, i) => (
            <path
              key={`ar-${i}`}
              d={d}
              fill="none"
              stroke="#A47864"
              strokeWidth="2.4"
              strokeLinecap="round"
            />
          ))}

          {/* Upper-body pose bones */}
          {POSE_BONES.map(([a, b], idx) => {
            const pa = frame.pose[a];
            const pb = frame.pose[b];
            if (!pa || !pb) return null;
            const [x1, y1] = toSvg(pa);
            const [x2, y2] = toSvg(pb);
            return (
              <line
                key={`pb-${idx}`}
                x1={x1}
                y1={y1}
                x2={x2}
                y2={y2}
                stroke="#939597"
                strokeWidth="2"
                strokeLinecap="round"
              />
            );
          })}

          {/* Nose & Shoulder anchor joints */}
          {frame.pose[0] && (
            <circle
              cx={toSvg(frame.pose[0])[0]}
              cy={toSvg(frame.pose[0])[1]}
              r="4.2"
              fill="#FAF9F6"
              stroke="#55585C"
              strokeWidth="1.8"
            />
          )}
          {[1, 2].map((idx) => {
            const p = frame.pose[idx];
            if (!p) return null;
            const [x, y] = toSvg(p);
            return <circle key={`sh-${idx}`} cx={x} cy={y} r="3.4" fill="#55585C" />;
          })}

          {/* Articulated Left Hand (21 landmarks — Aqua Splash / Deep Aqua) */}
          {frame.left_hand && (
            <g>
              {HAND_BONES.map(([a, b], idx) => {
                const [x1, y1] = toSvg(frame.left_hand![a]);
                const [x2, y2] = toSvg(frame.left_hand![b]);
                return (
                  <line
                    key={`lh-b-${idx}`}
                    x1={x1}
                    y1={y1}
                    x2={x2}
                    y2={y2}
                    stroke="#2B757A"
                    strokeWidth="1.7"
                    strokeLinecap="round"
                  />
                );
              })}
              {frame.left_hand.map((pt, idx) => {
                const [x, y] = toSvg(pt);
                return (
                  <circle
                    key={`lh-p-${idx}`}
                    cx={x}
                    cy={y}
                    r={idx === 0 ? 3.8 : 2.1}
                    fill={idx === 0 ? "#2B757A" : "#87CED2"}
                    stroke="#112628"
                    strokeWidth="0.8"
                  />
                );
              })}
            </g>
          )}

          {/* Articulated Right Hand (21 landmarks — Mocha Mousse) */}
          {frame.right_hand && (
            <g>
              {HAND_BONES.map(([a, b], idx) => {
                const [x1, y1] = toSvg(frame.right_hand![a]);
                const [x2, y2] = toSvg(frame.right_hand![b]);
                return (
                  <line
                    key={`rh-b-${idx}`}
                    x1={x1}
                    y1={y1}
                    x2={x2}
                    y2={y2}
                    stroke="#A47864"
                    strokeWidth="1.7"
                    strokeLinecap="round"
                  />
                );
              })}
              {frame.right_hand.map((pt, idx) => {
                const [x, y] = toSvg(pt);
                return (
                  <circle
                    key={`rh-p-${idx}`}
                    cx={x}
                    cy={y}
                    r={idx === 0 ? 3.8 : 2.1}
                    fill="#A47864"
                    stroke="#4A3227"
                    strokeWidth="0.8"
                  />
                );
              })}
            </g>
          )}
        </svg>
      </div>

      <div className="skeleton-legend mono">
        <span>
          <i className="swatch" style={{ background: "#2B757A" }} /> MP Left{" "}
          {frame.left_hand ? "" : "(absent)"}
        </span>
        <span>
          <i className="swatch" style={{ background: "#A47864" }} /> MP Right{" "}
          {frame.right_hand ? "" : "(absent)"}
        </span>
        <span>r=1.0 sw</span>
      </div>
    </div>
  );
}
