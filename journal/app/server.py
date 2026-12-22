"""ARIA live demo, journal configuration: one spoken command from the microphone through L1 -> L4, layer by layer.

    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" app/server.py   then open http://127.0.0.1:8766   (run_demo.bat)

  Whisper large-v3 + Tier A with the out-of-domain check + router R3 + fine-tuned 7B (Ollama aria-ft-7b),
  tau chosen on the calibration split (aria/pipeline_journal.py; default = escalation cap 75%).
Standard-library HTTP server on 127.0.0.1 only. Input on the page: the browser microphone; the audio is processed in
memory and never written to disk. One command at a time.
API only (no button on the page; used by scripts/demo_check.py for the deployment check): GET /api/clips lists 24
SLURP test clips with gold answers, POST /api/run_clip {"id", "tau"} runs one of them.
"""
import io
import json
import random
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
STATIC = Path(__file__).resolve().parent / "static"
TRACES = Path("D:/voice rag/aria_p3/results/traces.json")        # Paper 3's worked examples (read only)
PORT = 8766
OLLAMA = "http://127.0.0.1:11434/api/generate"
OTHER_LLM = "qwen2.5:7b-instruct"      # Paper 3's prompt-only 7B: unloaded at start so only one 7B model is in RAM
DEFAULT_TAU = "cap75"

STATE = {"pipeline": None, "loading": "not loaded", "llm": "not loaded", "error": None}
LOCK = threading.Lock()          # one command (or the model load) at a time
CLIPS, CLIP_INDEX = [], {}


def build_clip_list():
    """For the API only: Paper 3's 6 traces, the 'Turn off the alarm' clip, 17 seeded random Tier B test-sample clips."""
    traces = json.loads(TRACES.read_text(encoding="utf-8"))["traces"]
    picks = [(t["id"], "paper trace: " + t["category"].replace("_", " ")) for t in traces]
    picks.append(("audio--1504194734", "far-field: low-confidence trigger word"))
    sample = json.loads((ROOT / "data" / "manifests" / "tierb_sample_slurp.json").read_text())["ids"]
    rest = sorted(set(sample) - {i for i, _ in picks})
    picks += [(i, "") for i in random.Random(42).sample(rest, 17)]
    want = {i for i, _ in picks}
    man = {}
    for line in open(ROOT / "data" / "manifests" / "slurp.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["id"] in want:
            man[r["id"]] = r
    for i, note in picks:
        r = man[i]
        c = {"id": i, "note": note, "device": r["device"], "scenario": r["scenario"], "gold_text": r["gold_text"],
             "gold_intent": r["gold_intent"], "gold_entities": r["gold_entities"], "audio_path": r["audio_path"]}
        CLIPS.append(c)
        CLIP_INDEX[i] = c


def load():
    """Build the journal pipeline and warm its LLM."""
    import requests
    with LOCK:
        try:
            requests.post(OLLAMA, json={"model": OTHER_LLM, "keep_alive": 0}, timeout=60)
        except Exception:
            pass
        try:
            STATE["loading"] = "loading Whisper, Tier A and router"
            from aria.pipeline_journal import JournalPipeline
            STATE["pipeline"] = JournalPipeline()
            STATE["loading"] = "ready"
        except Exception as exc:
            STATE["loading"], STATE["error"] = "failed", f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
            return
        STATE["llm"] = f"loading {STATE['pipeline'].llm} (first time ~1-2 min)"
        try:
            r = STATE["pipeline"].ask_tier_b("set an alarm for seven am")
            STATE["llm"] = "ready" if r["plan"].get("type") in ("PLAN", "REFUSE", "CLARIFY") else \
                f"not ready: {r.get('reason')}"
        except Exception as exc:
            STATE["llm"] = f"not ready: {exc}"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stderr.write("%s %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
        if u.path == "/api/status":
            p = STATE["pipeline"]
            return self._send(200, {"loading": STATE["loading"], "llm": STATE["llm"], "error": STATE["error"],
                                    "config": p.config if p else None})
        if u.path == "/api/clips":
            return self._send(200, [{k: v for k, v in c.items() if k != "audio_path"} for c in CLIPS])
        return self._send(404, {"error": "not found"})

    def do_HEAD(self):
        self.send_response(200 if urlparse(self.path).path in ("/", "/index.html") else 404)
        self.end_headers()

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else b""
        p = STATE["pipeline"]
        if p is None or STATE["loading"] != "ready":
            return self._send(503, {"error": f"not ready yet: {STATE['loading']}"})
        try:
            if u.path == "/api/run_audio":            # microphone: WAV bytes, kept in memory only
                import numpy as np
                import soundfile as sf
                audio, sr = sf.read(io.BytesIO(body), dtype="float32")
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                if sr != 16000:
                    import librosa
                    audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
                audio = np.ascontiguousarray(audio, dtype=np.float32)
                with LOCK:
                    out = p.run(audio, None, parse_qs(u.query).get("tau", [DEFAULT_TAU])[0])
                out["source"] = {"kind": "mic", "seconds": round(len(audio) / 16000, 2)}
                return self._send(200, out)
            if u.path == "/api/run_clip":              # API only (scripts/demo_check.py)
                req = json.loads(body or b"{}")
                c = CLIP_INDEX.get(req.get("id", ""))
                if not c:
                    return self._send(404, {"error": "unknown clip"})
                gold = {"intent": c["gold_intent"], "entities": c["gold_entities"], "text": c["gold_text"]}
                with LOCK:
                    out = p.run(c["audio_path"], gold, req.get("tau") or DEFAULT_TAU)
                out["source"] = {"kind": "clip", "id": c["id"], "device": c["device"]}
                return self._send(200, out)
            if u.path == "/api/tierb":                 # "ask Tier B anyway", for comparison
                text = json.loads(body or b"{}").get("text", "")
                with LOCK:
                    return self._send(200, p.ask_tier_b(text))
        except Exception as exc:
            traceback.print_exc()
            return self._send(500, {"error": f"{type(exc).__name__}: {exc}"})
        return self._send(404, {"error": "not found"})


def main():
    build_clip_list()
    threading.Thread(target=load, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"ARIA journal demo on http://127.0.0.1:{PORT}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
