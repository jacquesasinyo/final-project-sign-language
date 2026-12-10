import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { StudioState } from "../types";

interface CameraStageProps {
  state: StudioState;
  onRefresh: () => Promise<unknown>;
  onError: (msg: string | null) => void;
}

export function CameraStage({ state, onRefresh, onError }: CameraStageProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const [browserCamState, setBrowserCamState] = useState<"idle" | "active" | "denied">("idle");
  const [sandboxHint, setSandboxHint] = useState<string>("yardim");
  const [localElapsed, setLocalElapsed] = useState<number>(0);
  const [clipPath, setClipPath] = useState<string>("");
  const [checkingClip, setCheckingClip] = useState<boolean>(false);
  const recStartLocalRef = useRef<number | null>(null);
  const stoppingRef = useRef<boolean>(false);

  const isRecording = state.recording.active;
  const minS = state.camera.min_seconds;
  const maxS = state.camera.max_seconds;

  // Start / stop browser getUserMedia preview when camera.source === "browser"
  const enableBrowserCamera = useCallback(async () => {
    if (!navigator.mediaDevices?.getUserMedia) {
      setBrowserCamState("denied");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }
      setBrowserCamState("active");
    } catch {
      setBrowserCamState("denied");
    }
  }, []);

  useEffect(() => {
    if (state.camera.source === "browser") {
      void enableBrowserCamera();
    } else if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
      setBrowserCamState("idle");
    }
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      }
    };
  }, [state.camera.source, enableBrowserCamera]);

  useEffect(() => {
    if (browserCamState === "active" && videoRef.current && streamRef.current) {
      videoRef.current.srcObject = streamRef.current;
    }
  }, [browserCamState]);

  const handleStart = useCallback(async () => {
    if (stoppingRef.current) return;
    try {
      onError(null);
      recStartLocalRef.current = performance.now();
      setLocalElapsed(0);
      const hint =
        state.eval_session?.current_target ??
        (state.mode === "sandbox" ? sandboxHint : undefined);
      await api.startRecording(hint);
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : "Failed to start recording");
    }
  }, [state.eval_session, state.mode, sandboxHint, onRefresh, onError]);

  const handleStop = useCallback(async () => {
    if (stoppingRef.current) return;
    stoppingRef.current = true;
    try {
      onError(null);
      await api.stopRecording();
      recStartLocalRef.current = null;
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : "Failed to stop recording");
    } finally {
      stoppingRef.current = false;
    }
  }, [onRefresh, onError]);

  // Smooth 60fps progress bar + RT-02 auto-stop at max_seconds
  useEffect(() => {
    if (!isRecording) {
      recStartLocalRef.current = null;
      setLocalElapsed(0);
      return;
    }
    if (recStartLocalRef.current === null) {
      recStartLocalRef.current = performance.now() - state.recording.elapsed_s * 1000;
    }
    let raf = 0;
    const tick = () => {
      if (recStartLocalRef.current === null) return;
      const el = (performance.now() - recStartLocalRef.current) / 1000;
      setLocalElapsed(el);
      if (el >= maxS && state.camera.source === "browser") {
        void handleStop();
        return;
      }
      raf = window.requestAnimationFrame(tick);
    };
    raf = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(raf);
  }, [isRecording, maxS, state.camera.source, state.recording.elapsed_s, handleStop]);

  // Stream browser <video> frames to Python FrameExtractor when browser cam + live MediaPipe are active
  useEffect(() => {
    if (
      !isRecording ||
      state.camera.source !== "browser" ||
      state.mode === "sandbox" ||
      !state.capabilities.mediapipe ||
      browserCamState !== "active"
    ) {
      return;
    }
    const canvas = document.createElement("canvas");
    canvas.width = 640;
    canvas.height = 480;
    const ctx = canvas.getContext("2d");
    const timer = window.setInterval(() => {
      const vid = videoRef.current;
      if (!vid || !ctx || vid.readyState < 2) return;
      ctx.drawImage(vid, 0, 0, canvas.width, canvas.height);
      const dataUrl = canvas.toDataURL("image/jpeg", 0.82);
      void api.pushBrowserFrames([dataUrl]);
    }, 65);
    return () => window.clearInterval(timer);
  }, [isRecording, state.camera.source, state.mode, state.capabilities.mediapipe, browserCamState]);

  // Global Space push-to-record shortcut (matching tsl.realtime)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code !== "Space" || e.repeat) return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      e.preventDefault();
      if (isRecording) {
        void handleStop();
      } else {
        void handleStart();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [isRecording, handleStart, handleStop]);

  const handleRunClip = async () => {
    if (!clipPath.trim()) return;
    setCheckingClip(true);
    try {
      onError(null);
      await api.checkVideo(clipPath.trim());
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : "RT-04 clip check failed");
    } finally {
      setCheckingClip(false);
    }
  };

  const displayElapsed = isRecording
    ? Math.min(localElapsed, maxS)
    : state.last_result?.duration_s ?? 0;
  const pct = Math.min(100, (displayElapsed / maxS) * 100);
  const minNotchPct = (minS / maxS) * 100;

  return (
    <section className={`panel ${isRecording ? "rec-active" : ""}`}>
      <div className="panel-header">
        <div className="panel-title">
          <span>Live Capture Stage</span>
          <span className="chip mono">
            T={state.vocabulary.seq_len} · {minS.toFixed(1)}–{maxS.toFixed(1)}s
          </span>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          {state.mode === "sandbox" && (
            <label style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 12 }}>
              <span style={{ color: "var(--ink-secondary)", fontWeight: 600 }}>Simulate sign:</span>
              <select
                className="ctrl-select"
                value={sandboxHint}
                disabled={isRecording}
                onChange={(e) => setSandboxHint(e.target.value)}
              >
                {state.vocabulary.classes.map((c) => (
                  <option key={c.id} value={c.tr}>
                    {c.tr} ({c.en})
                  </option>
                ))}
              </select>
            </label>
          )}
          {state.recording.last_mediapipe_ms > 0 && (
            <span className="chip mono" title="Latest MediaPipe Holistic frame time">
              MP {state.recording.last_mediapipe_ms.toFixed(1)} ms
            </span>
          )}
        </div>
      </div>

      <div className="panel-body">
        <div className={`viewport-frame ${isRecording ? "recording" : ""}`}>
          {state.camera.source === "opencv" && state.capabilities.opencv ? (
            <img
              src="/api/camera/stream.mjpeg"
              alt="Live OpenCV Selfie Stream"
              className="viewport-media"
            />
          ) : browserCamState === "active" ? (
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className="viewport-media mirrored"
            />
          ) : (
            <div className="viewport-placeholder">
              <h3>
                {browserCamState === "denied"
                  ? "Camera Preview Unavailable"
                  : "Initializing Camera Viewport"}
              </h3>
              <p>
                {state.mode === "sandbox"
                  ? "Sandbox diagnostics mode is active — you can still press Space or Record below to synthesize a full 2-hand gesture clip and inspect every timeline track."
                  : "Grant browser camera access or switch to OpenCV camera in the headerbar."}
              </p>
              <button type="button" className="ctrl-btn" onClick={() => void enableBrowserCamera()}>
                Retry Browser Camera
              </button>
            </div>
          )}

          {/* Top HUD: Hand & Pose Detection Pills + Viva Magenta REC Tally */}
          <div className="hud-top">
            <div className="hud-pills">
              <span className={`hud-pill mono ${state.recording.left_present ? "detected" : ""}`}>
                L HAND {state.recording.left_present ? "●" : "○"}
              </span>
              <span className={`hud-pill mono ${state.recording.right_present ? "detected" : ""}`}>
                R HAND {state.recording.right_present ? "●" : "○"}
              </span>
              <span className={`hud-pill mono ${state.recording.shoulders_present ? "detected" : ""}`}>
                SHOULDERS {state.recording.shoulders_present ? "●" : "○"}
              </span>
            </div>

            {isRecording && (
              <div className="hud-rec mono">
                <span className="rec-dot" />
                REC {displayElapsed.toFixed(2)}s
              </div>
            )}
          </div>

          {/* Active O4 Logged Evaluation Prompt Overlay */}
          {state.eval_session && !state.eval_session.completed && (
            <div className="hud-eval-banner">
              <div>
                <span style={{ fontSize: 11, color: "var(--aqua-splash)", fontWeight: 700 }}>
                  EVAL TRIAL {state.eval_session.trial_index + 1} / {state.eval_session.total_trials}
                </span>
                <div style={{ fontSize: 18, fontWeight: 800 }}>
                  Perform sign: <span style={{ color: "var(--aqua-splash)" }}>{state.eval_session.current_target}</span>
                </div>
              </div>
              <span className="chip mono">
                {state.eval_session.signer} · {state.eval_session.condition}
              </span>
            </div>
          )}
        </div>

        {/* RT-02 Recording Window Meter (0.0s -> 3.0s with 1.5s minimum notch) */}
        <div className="duration-meter-wrap">
          <div className="duration-labels mono">
            <span>
              {isRecording
                ? displayElapsed < minS
                  ? `Keep signing… (${minS.toFixed(1)}s min)`
                  : "Valid window — press Space to finish"
                : "Push-to-record duration window (RT-02)"}
            </span>
            <span>
              {displayElapsed.toFixed(2)}s / {maxS.toFixed(2)}s
            </span>
          </div>
          <div className="duration-track">
            <div
              className={`duration-fill ${
                isRecording ? (displayElapsed < minS ? "rec-short" : "rec-valid") : ""
              }`}
              style={{ width: `${pct}%` }}
            />
            <div
              className="duration-min-notch"
              style={{ left: `${minNotchPct}%` }}
              title={`Minimum valid duration: ${minS}s`}
            />
          </div>
        </div>

        {/* Bottom Action Row: Record Trigger + RT-04 File Check */}
        <div className="record-controls">
          <button
            type="button"
            className={`rec-trigger-btn ${isRecording ? "recording" : ""}`}
            onClick={() => void (isRecording ? handleStop() : handleStart())}
          >
            <span>{isRecording ? "■ Stop & Predict" : "● Start Recording"}</span>
            <span className="kbd-hint">SPACE</span>
          </button>

          <div style={{ display: "flex", alignItems: "center", gap: 6, flex: 1, minWidth: 230, justifyContent: "flex-end" }}>
            <input
              type="text"
              className="ctrl-input mono"
              placeholder="RT-04 clip path (e.g. data/raw/AUTSL/val/...mp4)"
              value={clipPath}
              disabled={isRecording || checkingClip}
              onChange={(e) => setClipPath(e.target.value)}
              style={{ width: "100%", maxWidth: 290 }}
            />
            <button
              type="button"
              className="ctrl-btn"
              disabled={!clipPath.trim() || isRecording || checkingClip}
              onClick={() => void handleRunClip()}
            >
              {checkingClip ? "Running…" : "RT-04 Check"}
            </button>
          </div>
        </div>
      </div>
    </section>
  );
}
