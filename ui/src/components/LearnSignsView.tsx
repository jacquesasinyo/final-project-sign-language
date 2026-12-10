import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import type { SignItem, SignsResponse } from "../types";

interface LearnSignsViewProps {
  vocabName: "demo" | "benchmark";
  onJumpToRecognize: () => void;
}

export function LearnSignsView({ vocabName, onJumpToRecognize }: LearnSignsViewProps) {
  const [data, setData] = useState<SignsResponse | null>(null);
  const [query, setQuery] = useState<string>("");
  const [phraseOnly, setPhraseOnly] = useState<boolean>(false);
  const [selectedWord, setSelectedWord] = useState<string | null>(null);
  const [clipIdx, setClipIdx] = useState<number>(0);
  const [mirror, setMirror] = useState<boolean>(true);
  const [slowMo, setSlowMo] = useState<boolean>(false);
  const videoRef = useRef<HTMLVideoElement | null>(null);

  useEffect(() => {
    let mounted = true;
    void api.getSigns().then((res) => {
      if (!mounted) return;
      setData(res);
      setSelectedWord((prev) =>
        prev && res.signs.some((s) => s.tr === prev) ? prev : res.signs[0]?.tr ?? null
      );
      setClipIdx(0);
    });
    return () => {
      mounted = false;
    };
  }, [vocabName]);

  useEffect(() => {
    if (videoRef.current) {
      videoRef.current.playbackRate = slowMo ? 0.35 : 1.0;
    }
  }, [slowMo, selectedWord, clipIdx]);

  const filtered = useMemo<SignItem[]>(() => {
    if (!data) return [];
    const q = query.trim().toLowerCase();
    return data.signs.filter((s) => {
      if (phraseOnly && !s.in_demo_phrase) return false;
      if (!q) return true;
      return (
        s.tr.toLowerCase().includes(q) ||
        s.en.toLowerCase().includes(q) ||
        String(s.id).includes(q)
      );
    });
  }, [data, query, phraseOnly]);

  const activeSign = useMemo(
    () => data?.signs.find((s) => s.tr === selectedWord) ?? filtered[0] ?? null,
    [data, selectedWord, filtered]
  );

  const activeClip = activeSign?.clips[clipIdx] ?? activeSign?.clips[0] ?? null;

  return (
    <div className="learn-layout">
      {/* Top Demo Sentence & Filter Strip */}
      <section className="panel">
        <div className="panel-header" style={{ flexWrap: "wrap" }}>
          <div className="panel-title">
            <span>Reference Vocabulary ({data?.signs.length ?? 0} signs)</span>
            <span className="chip mocha">{vocabName === "demo" ? "D-12 Demo Set" : "DS-02 Benchmark"}</span>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <input
              type="search"
              className="ctrl-input"
              placeholder="Filter Turkish / English / ID…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              style={{ width: 220 }}
            />
            {data?.demo_phrase && (
              <button
                type="button"
                className={`ctrl-btn ${phraseOnly ? "toggle-on" : ""}`}
                onClick={() => setPhraseOnly((p) => !p)}
              >
                Demo Phrase Only (7)
              </button>
            )}
          </div>
        </div>

        {data?.demo_phrase && (
          <div
            style={{
              padding: "9px 13px",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 10,
              flexWrap: "wrap",
              background: "var(--cloud-dancer)",
            }}
          >
            <div style={{ fontSize: 12.5 }}>
              <strong style={{ color: "var(--mocha-deep)" }}>Demo Conversation (D-12):</strong>{" "}
              <span>“{data.demo_phrase}”</span>
            </div>
            <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
              {data.signs
                .filter((s) => s.in_demo_phrase)
                .map((s) => (
                  <button
                    key={s.id}
                    type="button"
                    className={`ctrl-btn ${activeSign?.tr === s.tr ? "primary" : ""}`}
                    style={{ height: 25, padding: "0 8px", fontSize: 11.5 }}
                    onClick={() => {
                      setSelectedWord(s.tr);
                      setClipIdx(0);
                    }}
                  >
                    {s.tr}
                  </button>
                ))}
            </div>
          </div>
        )}
      </section>

      {/* Main Split: Vocabulary Grid + Reference Video Player */}
      <div className="learn-split">
        <section className="panel">
          <div className="panel-header">
            <div className="panel-title">Vocabulary Glosses ({filtered.length})</div>
            <span className="chip mono">AUTSL IDs</span>
          </div>
          <div className="sign-grid">
            {filtered.map((s) => {
              const selected = activeSign?.id === s.id;
              return (
                <button
                  key={s.id}
                  type="button"
                  className={`sign-card ${selected ? "selected" : ""}`}
                  onClick={() => {
                    setSelectedWord(s.tr);
                    setClipIdx(0);
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", width: "100%" }}>
                    <span className="mono" style={{ fontSize: 10.5, color: "var(--ink-muted)" }}>
                      #{s.id}
                    </span>
                    {s.in_demo_phrase && (
                      <span
                        className="chip mocha"
                        style={{ height: 17, fontSize: 9.5, padding: "0 5px" }}
                      >
                        PHRASE
                      </span>
                    )}
                  </div>
                  <div className="sign-card-tr">{s.tr}</div>
                  <div className="sign-card-en">{s.en}</div>
                </button>
              );
            })}
          </div>
        </section>

        {/* Right: Sign Reference Clip Stage */}
        <section className="panel">
          <div className="panel-header">
            <div className="panel-title">
              <span>Reference Signer Player</span>
              {activeSign && <span className="chip mono">Class #{activeSign.id}</span>}
            </div>
            <div style={{ display: "flex", gap: 6 }}>
              <button
                type="button"
                className={`ctrl-btn ${mirror ? "toggle-on" : ""}`}
                style={{ height: 27, fontSize: 11.5 }}
                onClick={() => setMirror((m) => !m)}
                title="Mirror video horizontally so you can copy the signer like a mirror"
              >
                Mirror: {mirror ? "ON" : "OFF"}
              </button>
              <button
                type="button"
                className={`ctrl-btn ${slowMo ? "toggle-on" : ""}`}
                style={{ height: 27, fontSize: 11.5 }}
                onClick={() => setSlowMo((s) => !s)}
              >
                0.35× Slow
              </button>
            </div>
          </div>

          <div className="panel-body">
            {activeSign ? (
              <>
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "baseline",
                    borderBottom: "1px solid var(--border-hairline)",
                    paddingBottom: 8,
                  }}
                >
                  <div>
                    <div style={{ fontSize: 24, fontWeight: 800 }}>{activeSign.tr}</div>
                    <div style={{ fontSize: 13, color: "var(--ink-secondary)" }}>
                      English gloss: <strong>“{activeSign.en}”</strong>
                    </div>
                  </div>
                  <button type="button" className="ctrl-btn primary" onClick={onJumpToRecognize}>
                    Practice Live →
                  </button>
                </div>

                {activeClip ? (
                  <>
                    <div className="viewport-frame" style={{ aspectRatio: "1 / 1", maxHeight: 360 }}>
                      <video
                        key={activeClip.url}
                        ref={videoRef}
                        src={activeClip.url}
                        autoPlay
                        loop
                        muted
                        playsInline
                        onLoadedMetadata={() => {
                          if (videoRef.current) {
                            videoRef.current.playbackRate = slowMo ? 0.35 : 1.0;
                          }
                        }}
                        className={`viewport-media ${mirror ? "mirrored" : ""}`}
                      />
                    </div>
                    <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                      <span style={{ fontSize: 11.5, color: "var(--ink-secondary)", fontWeight: 600 }}>
                        Training Signers:
                      </span>
                      {activeSign.clips.map((cl, idx) => (
                        <button
                          key={cl.sample_id}
                          type="button"
                          className={`ctrl-btn mono ${idx === clipIdx ? "primary" : ""}`}
                          style={{ height: 26, fontSize: 11.5 }}
                          onClick={() => setClipIdx(idx)}
                        >
                          Signer #{cl.signer_id}
                        </button>
                      ))}
                    </div>
                  </>
                ) : (
                  <div
                    style={{
                      background: "var(--cloud-dancer)",
                      border: "1px solid var(--border-hairline)",
                      borderRadius: "var(--radius-sm)",
                      padding: "20px 16px",
                      color: "var(--ink-secondary)",
                    }}
                  >
                    <div style={{ fontWeight: 700, color: "var(--ink-primary)", marginBottom: 6 }}>
                      Local AUTSL Reference Clips Not Present on Disk
                    </div>
                    <p style={{ margin: "0 0 10px", fontSize: 12.5 }}>
                      <code>data/raw/AUTSL/</code> is gitignored (~13 GB). Once downloaded and{" "}
                      <code>outputs/manifest_demo.csv</code> is generated, up to 4 distinct training
                      signers per word automatically stream right here with mirror &amp; slow-motion
                      controls (replacing <code>scripts/show_sign.py</code>).
                    </p>
                    <div className="mono" style={{ fontSize: 11.5, color: "var(--mocha-deep)" }}>
                      bash scripts/download_autsl.sh data &amp;&amp; python scripts/prepare_dataset.py --config configs/demo.yaml
                    </div>
                  </div>
                )}
              </>
            ) : (
              <div>Select a sign from the grid to inspect.</div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
