import json
import shutil
from pathlib import Path

from tsl.server import REPO_ROOT, StudioEngine, make_stdlib_handler


def _temp_repo(tmp_path: Path):
    for sub in ("configs",):
        shutil.copytree(REPO_ROOT / sub, tmp_path / sub)
    return tmp_path


def test_studio_engine_recording_and_diagnostics(tmp_path):
    repo = _temp_repo(tmp_path)
    eng = StudioEngine(repo_root=repo, config_path="configs/demo.yaml")
    st = eng.get_state()
    assert st["vocabulary"]["name"] == "demo"
    assert len(st["vocabulary"]["classes"]) == 21
    assert st["camera"]["flip_input"] is True

    # 1. RT-02 too-short guard
    eng.start_recording(target_hint="selam")
    short = eng.stop_recording(simulated_duration_s=0.8)
    assert short["status"] == "too_short"

    # 2. Full gesture recording -> prediction + timeline + attention + kinematics
    eng.start_recording(target_hint="yardim")
    res = eng.stop_recording(simulated_duration_s=2.1)
    assert res["status"] == "ok"
    assert res["predicted"] in [c["tr"] for c in st["vocabulary"]["classes"]]
    assert len(res["top3"]) == 3
    assert len(res["timeline"]["matrix"]) >= 12
    assert len(res["timeline"]["matrix"][0]) == 21
    assert res["attention"]["available"] is True
    assert len(res["attention"]["weights"]) == 48
    assert res["kinematics"]["n_raw_frames"] == 63
    assert "post_stop_ms" in res["latency"]


def test_studio_engine_vocab_switch_and_signs(tmp_path):
    repo = _temp_repo(tmp_path)
    eng = StudioEngine(repo_root=repo, config_path="configs/demo.yaml")
    signs = eng.list_signs()
    assert signs["vocab"] == "demo" and len(signs["signs"]) == 21
    phrase_words = {s["tr"] for s in signs["signs"] if s["in_demo_phrase"]}
    assert {"selam", "yardim", "hastane", "nerede", "tamam", "tesekkur", "hoscakal"} <= phrase_words

    st_bench = eng.update_settings({"vocab": "benchmark", "flip_input": False})
    assert st_bench["vocabulary"]["name"] == "benchmark"
    assert len(st_bench["vocabulary"]["classes"]) == 20
    assert st_bench["camera"]["flip_input"] is False


def test_studio_engine_eval_session_logging(tmp_path):
    repo = _temp_repo(tmp_path)
    eng = StudioEngine(repo_root=repo, config_path="configs/demo.yaml")
    ev = eng.start_eval_session(signer="guney", condition="bright", reps=1, seed=42)
    assert ev["total_trials"] == 21 and ev["trial_index"] == 0
    first_target = ev["current_target"]

    # Too-short attempt logs row but keeps prompting same target sign (LIVE-01)
    eng.start_recording(target_hint=first_target)
    eng.stop_recording(simulated_duration_s=0.6)
    assert eng.get_state()["eval_session"]["trial_index"] == 0
    assert eng.get_state()["eval_session"]["current_target"] == first_target

    # Valid trial logs .npz landmarks, advances trial_index, and updates live_summary
    eng.start_recording(target_hint=first_target)
    eng.stop_recording(simulated_duration_s=2.0)
    ev2 = eng.get_state()["eval_session"]
    assert ev2["trial_index"] == 1
    assert ev2["summary"]["n_trials"] == 1

    stopped = eng.stop_eval_session()
    assert stopped["trial_index"] == 1
    sessions = eng.list_eval_sessions()
    assert len(sessions) == 1 and sessions[0]["signer"] == "guney"
    session_dir = repo / sessions[0]["path"]
    assert (session_dir / "meta.json").exists()
    assert (session_dir / "trials.csv").exists()
    assert (session_dir / "report.json").exists()
    assert any((session_dir / "landmarks").glob("*.npz"))
    meta = json.loads((session_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["is_trained"] is False  # sandbox run explicitly flagged so never confused with O4 final run


def test_http_handler_routes(tmp_path):
    import io
    from types import SimpleNamespace

    repo = _temp_repo(tmp_path)
    eng = StudioEngine(repo_root=repo, config_path="configs/demo.yaml")
    handler_cls = make_stdlib_handler(eng)

    def call(method, path, payload=None):
        raw_req = json.dumps(payload).encode("utf-8") if payload is not None else b""
        h = handler_cls.__new__(handler_cls)
        h.path = path
        h.headers = {"Content-Length": str(len(raw_req))}
        h.rfile = io.BytesIO(raw_req)
        h.wfile = io.BytesIO()
        status_holder = {}
        h.send_response = lambda code, message=None: status_holder.setdefault("code", int(code))
        h.send_header = lambda k, v: None
        h.end_headers = lambda: None
        if method == "GET":
            h.do_GET()
        else:
            h.do_POST()
        return status_holder["code"], h.wfile.getvalue().decode("utf-8")

    code, txt = call("GET", "/api/health")
    assert code == 200 and json.loads(txt)["ok"] is True

    code, html = call("GET", "/")
    assert code == 200 and "TİD Recognizer" in html

    code, _ = call("POST", "/api/record/start", {"target_hint": "selam"})
    assert code == 200
    code, res_txt = call("POST", "/api/record/stop", {"simulated_duration_s": 1.9})
    assert code == 200 and json.loads(res_txt)["status"] == "ok"


def test_reference_clip_is_reencoded_for_browsers(tmp_path):
    import cv2
    import numpy as np
    from tsl.server import browser_playable

    src = tmp_path / "clip_color.mp4"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 64))  # MPEG-4 Part 2, like AUTSL
    for i in range(10):
        w.write(np.full((64, 64, 3), i * 20, np.uint8))
    w.release()
    out = browser_playable(src, tmp_path / "cache")
    assert out.exists() and out.parent.name == "cache"
    cap = cv2.VideoCapture(str(out))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    assert "".join(chr((fourcc >> 8 * k) & 255) for k in range(4)).lower() in ("avc1", "h264")
    assert browser_playable(src, tmp_path / "cache") == out          # cached, not re-encoded


def test_final_block_refused_outside_frozen_live_pipeline(tmp_path):  # D-16 / D-18
    import pytest

    repo = _temp_repo(tmp_path)
    eng = StudioEngine(repo_root=repo, config_path="configs/demo.yaml")   # no runs here -> sandbox mode
    with pytest.raises(ValueError, match="Cannot start a final block.*sandbox"):
        eng.start_eval_session(signer="jacques", condition="bright", reps=1, seed=1, extras=9, block=1)
    ev = eng.start_eval_session(signer="dev", condition="dev", reps=1, seed=0)   # practice is still allowed
    assert ev["total_trials"] == 21
