"""ARIA live demo server (quick version): one spoken command through L1 -> L4, shown layer by layer.

    .venv\\Scripts\\python.exe app\\server.py          then open http://127.0.0.1:8765

Standard library HTTP server, bound to 127.0.0.1 only. Inputs: real SLURP test clips (gold answer shown)
or the browser microphone. Microphone audio is processed in memory and never written to disk.
Needs Ollama running (qwen2.5:7b-instruct); the model is warmed up in the background at start.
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
PORT = 8765

STATE = {"pipeline": None, "loading": "starting", "llm": "waiting", "error": None}
LOCK = threading.Lock()          # one command at a time: Whisper and the LLM never run together
CLIPS, CLIP_INDEX = [], {}


def build_clip_list():
    """The paper's 6 traces, the 'Turn off the alarm' clip, and 17 seeded random clips from the Tier B sample."""
    traces = json.loads((ROOT / "results" / "traces.json").read_text(encoding="utf-8"))["traces"]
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


def load_pipeline():
    try:
        STATE["loading"] = "loading Whisper, Tier A, router and Tier B prompt"
        from aria.pipeline_p3 import Pipeline
        STATE["pipeline"] = Pipeline()
        STATE["loading"] = "ready"
    except Exception as exc:  # shown in the page
        STATE["loading"], STATE["error"] = "failed", f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
        return
    STATE["llm"] = "loading the 7B model (first time ~2 min)"
    try:
        with LOCK:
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
        if u.path == "/api/audio":
            c = CLIP_INDEX.get(parse_qs(u.query).get("id", [""])[0])
            if not c:
                return self._send(404, {"error": "unknown clip"})
            return self._send(200, Path(c["audio_path"]).read_bytes(), "audio/flac")
        return self._send(404, {"error": "not found"})

    def do_HEAD(self):
        self.send_response(200 if urlparse(self.path).path in ("/", "/index.html") else 404)
        self.end_headers()

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else b""
        p = STATE["pipeline"]
        if p is None:
            return self._send(503, {"error": f"not ready yet: {STATE['loading']}"})
        try:
            if u.path == "/api/run_clip":
                req = json.loads(body or b"{}")
                c = CLIP_INDEX.get(req.get("id", ""))
                if not c:
                    return self._send(404, {"error": "unknown clip"})
                gold = {"intent": c["gold_intent"], "entities": c["gold_entities"], "text": c["gold_text"]}
                with LOCK:
                    out = p.run(c["audio_path"], gold, req.get("tau", "system"))
                out["source"] = {"kind": "clip", "id": c["id"], "device": c["device"]}
                return self._send(200, out)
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
                    out = p.run(audio, None, parse_qs(u.query).get("tau", ["system"])[0])
                out["source"] = {"kind": "mic", "seconds": round(len(audio) / 16000, 2)}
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
    threading.Thread(target=load_pipeline, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"ARIA demo on http://127.0.0.1:{PORT}  ({len(CLIPS)} clips)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
