import { useCallback, useEffect, useRef, useState } from "react";
import type { SavedEvalSession, SignsResponse, StudioState } from "./types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = body.detail;
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getState: () => requestJson<StudioState>("/api/state"),
  updateSettings: (payload: Record<string, unknown>) =>
    requestJson<StudioState>("/api/settings", { method: "POST", body: JSON.stringify(payload) }),
  startRecording: (targetHint?: string | null) =>
    requestJson<StudioState>("/api/record/start", {
      method: "POST",
      body: JSON.stringify(targetHint ? { target_hint: targetHint } : {}),
    }),
  pushBrowserFrames: (frames: string[]) =>
    requestJson<{ processed: number }>("/api/record/frames", {
      method: "POST",
      body: JSON.stringify({ frames }),
    }),
  stopRecording: () =>
    requestJson<unknown>("/api/record/stop", { method: "POST", body: JSON.stringify({}) }),
  cancelRecording: () =>
    requestJson<StudioState>("/api/record/cancel", { method: "POST", body: JSON.stringify({}) }),
  getSigns: () => requestJson<SignsResponse>("/api/signs"),
  checkVideo: (videoPath: string) =>
    requestJson<unknown>("/api/check-video", {
      method: "POST",
      body: JSON.stringify({ video_path: videoPath }),
    }),
  startEval: (payload: {
    signer: string;
    condition: string;
    reps: number;
    seed: number;
    extras?: number;
    block?: number | null;
  }) =>
    requestJson<unknown>("/api/eval/start", { method: "POST", body: JSON.stringify(payload) }),
  stopEval: () => requestJson<unknown>("/api/eval/stop", { method: "POST", body: JSON.stringify({}) }),
  listEvalSessions: () => requestJson<{ sessions: SavedEvalSession[] }>("/api/eval/sessions"),
};

export function useStudioState() {
  const [state, setState] = useState<StudioState | null>(null);
  const [transport, setTransport] = useState<"ws" | "http" | "offline">("http");
  const [error, setError] = useState<string | null>(null);
  const wsRef = useRef<WebSocket | null>(null);

  const refresh = useCallback(async () => {
    try {
      const snap = await api.getState();
      setState(snap);
      setError(null);
      return snap;
    } catch (e) {
      setTransport("offline");
      setError(e instanceof Error ? e.message : "Backend unreachable");
      return null;
    }
  }, []);

  useEffect(() => {
    let active = true;
    let pollTimer: number | null = null;

    const startPolling = () => {
      if (pollTimer !== null) return;
      const tick = async () => {
        if (!active) return;
        const snap = await refresh();
        if (!active) return;
        if (snap) setTransport((prev) => (prev === "ws" ? "ws" : "http"));
        const interval = snap?.recording.active ? 120 : 650;
        pollTimer = window.setTimeout(tick, interval);
      };
      void tick();
    };

    void refresh();

    try {
      const proto = window.location.protocol === "https:" ? "wss" : "ws";
      const ws = new WebSocket(`${proto}://${window.location.host}/ws`);
      wsRef.current = ws;

      ws.onopen = () => {
        if (!active) return;
        setTransport("ws");
        setError(null);
      };
      ws.onmessage = (ev) => {
        if (!active) return;
        try {
          const msg = JSON.parse(ev.data);
          if (msg?.type === "state" && msg.data) {
            setState(msg.data as StudioState);
          }
        } catch {
          // ignore malformed ws frame
        }
      };
      ws.onerror = () => {
        if (active) startPolling();
      };
      ws.onclose = () => {
        wsRef.current = null;
        if (active) {
          setTransport("http");
          startPolling();
        }
      };
    } catch {
      startPolling();
    }

    return () => {
      active = false;
      if (pollTimer !== null) window.clearTimeout(pollTimer);
      if (wsRef.current) wsRef.current.close();
    };
  }, [refresh]);

  return { state, transport, error, refresh, setError };
}
