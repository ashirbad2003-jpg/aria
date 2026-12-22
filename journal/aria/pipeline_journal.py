"""Journal pipeline for one spoken command, L1 -> L4, with every layer's output and time (live demo / deployment).

    L1  Whisper large-v3 (faster-whisper, int8, CPU, 4 threads, beam 5, word timestamps, no VAD) -> speech gate
    L2  Tier A (induced SLURP lexicon) WITH the J5 out-of-domain check + the 11 routing features + word sequence X
    L3  router R3 (runs/lv3_full, seed-42 bundle: 1D-CNN over the word sequence + 11 features, isotonic) and tau;
        Tier A if parsed and s >= tau, else Tier B
    L4  Tier A plan, or Tier B = the fine-tuned Qwen2.5-7B (QLoRA, merged, Q4_K_M GGUF) in Ollama as `aria-ft-7b`,
        raw Qwen chat prompt (system prompt of data/ft/ft_meta.json), temperature 0, 96 new tokens; the answer is
        checked with Paper 3's validator against the D1 plan schema (PLAN / CLARIFY / REFUSE, else INVALID)

Thresholds come from results/EA_j5/taus.json (scripts/ea_full_system.py --j5: chosen on the whole SLURP calibration
split with the J5 check on, as deployed, and the fine-tuned Tier B's calibration answers; nothing from test), for
the seed-42 R3 bundle (the same values as results/EA/taus.json, chosen with the check off):
  cap75   escalation cap 0.75 (default: the operating point recommended for the laptop)
  cap50   escalation cap 0.50 (faster, fewer LLM calls)
  system  the system cost rule (c_sf = 5, c_fe = 1), one global tau
These are exactly the settings whose accuracy and time per command the journal reports (RUN_LOG, results/EA_j5).
Execution (L5/L6) is not run here: the plan is shown, not executed.
"""
import json
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LV3 = ROOT / "runs" / "lv3_full"
WHISPER = Path("D:/voice rag/models/faster-whisper-large-v3")
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
OLLAMA_TAG = "aria-ft-7b"
BUNDLE = "router_R3_s42.json"
TAU_MODES = {"cap75": ("cap_0.75", "escalation cap 75% (calibration split), one global tau"),
             "cap50": ("cap_0.50", "escalation cap 50% (calibration split), one global tau"),
             "system": ("system_5.0", "system cost rule c_sf = 5 (calibration split), one global tau")}

from .asr_whisper import WhisperASR, speech_gate  # noqa: E402
from .features import clip_features  # noqa: E402
from .pipeline_p3 import Pipeline as _P3, plan_correct  # noqa: E402
from .router_p3 import RouterBundle  # noqa: E402
from .tier_a import TierA, outcome  # noqa: E402


def chat_prompt(system: str, text: str) -> str:
    """Qwen2.5 chat template with a system message and the generation prompt (as in scripts/j_latency.py)."""
    return (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n"
            f"<|im_start|>assistant\n")


class JournalPipeline:
    def __init__(self, asr_threads: int = 4):
        import torch
        from .tier_b_local import build_plan_schema
        taus = json.loads((ROOT / "results" / "EA_j5" / "taus.json").read_text())
        k = taus["bundles"]["R3"].index(BUNDLE)
        t42 = taus["taus"]["R3"][k]
        self.tau_modes = {m: {"policy": "global", "taus": {"global": float(t42[key]["global"])}, "label": lbl}
                          for m, (key, lbl) in TAU_MODES.items()}
        self.asr = WhisperASR(str(WHISPER), device="cpu", compute_type="int8", cpu_threads=asr_threads)
        self.tier_a = TierA.load(LV3 / "domains" / "slurp", ood_check=True)
        self.bundle = RouterBundle(LV3 / "domains" / "slurp" / BUNDLE)
        self._torch = torch
        self.risk = json.loads((LV3 / "domains" / "slurp" / "risk.json").read_text())["classes"]
        self.system = json.loads((ROOT / "data" / "ft" / "ft_meta.json").read_text(encoding="utf-8"))["system_prompt"]
        self.ps = build_plan_schema(ROOT / "domains" / "slurp", allow_clarify=True, per_intent=True)
        self.router_name, self.llm = "R3", f"{OLLAMA_TAG} (fine-tuned Qwen2.5-7B, Q4_K_M)"
        self.config = {"name": "journal", "asr": "faster-whisper large-v3, int8, beam 5, CPU",
                       "asr_short": "Whisper large-v3", "router": "R3", "llm": self.llm,
                       "tier_a": "induced lexicon + out-of-domain check (J5)",
                       "tau_modes": {k_: {"label": v["label"], "policy": v["policy"], "taus": v["taus"]}
                                     for k_, v in self.tau_modes.items()},
                       "default_tau": "cap75", "tierb_prompt": "fine-tuned (data/ft/ft_meta.json system prompt)"}
        self.tier_a.parse("set an alarm for seven am")
        self.asr.transcribe(np.random.default_rng(0).normal(0, 0.01, 16000).astype(np.float32))

    # ---------------------------------------------------------------- router with an exact logit decomposition
    def _route(self, f: Dict, X: np.ndarray):
        b = self.bundle.b
        torch = self._torch
        F = np.array([[f[k] for k in b["feature_order"]]], float)
        fz = (F - np.array(b["f_mu"])) / np.array(b["f_sd"])
        ch = self.bundle.channels
        x = X[:, ch] if len(X) else X
        x = ((x - np.array(b["x_mu"], np.float32)) / np.array(b["x_sd"], np.float32)).astype(np.float32) if len(x) \
            else np.zeros((1, len(ch)), np.float32)
        m = self.bundle._model
        with torch.no_grad():
            h = m.encode(torch.from_numpy(x[None]), torch.from_numpy(np.ones((1, len(x)), np.float32)))[0].numpy()
            w = m.out.weight[0].numpy().astype(np.float64)
            bias = float(m.out.bias[0])
        z = float(w[:32] @ h + w[32:] @ fz[0] + bias)
        raw = float(1 / (1 + np.exp(-z)))
        check = float(self.bundle.raw(F, [X])[0])           # the bundle's own scoring path: must agree
        assert abs(raw - check) < 1e-5, (raw, check)
        contrib = {"word-sequence encoder": round(float(w[:32] @ h), 4)}
        contrib.update({k: round(float(v), 4) for k, v in zip(b["feature_order"], w[32:] * fz[0])})
        return raw, contrib, bias

    def tau_for(self, intent: Optional[str], mode: str = "cap75") -> float:
        return float(self.tau_modes[mode]["taus"]["global"])

    def run(self, audio, gold: Optional[Dict] = None, tau_mode: str = "cap75") -> Dict:
        if tau_mode not in self.tau_modes:
            tau_mode = "cap75"
        out: Dict = {"config": self.config, "tau_mode": tau_mode, "tau_label": self.tau_modes[tau_mode]["label"]}
        t_all = time.perf_counter()
        t0 = time.perf_counter()
        tr = self.asr.transcribe(audio, beam_size=5)
        rec = tr.as_record()
        out["L1"] = {**rec, "secs": round(time.perf_counter() - t0, 3)}
        if not speech_gate(tr):
            out["gate"] = {"pass": False, "reason": "empty transcript" if not tr.text.strip() else
                           f"no-speech probability {rec['p_ns']:.2f} >= 0.80"}
            out["reply"] = "Sorry, I didn't catch that. Could you say it again?"
            out["total_secs"] = round(time.perf_counter() - t_all, 3)
            return self._score(out, gold, None)
        out["gate"] = {"pass": True}
        t0 = time.perf_counter()
        p = self.tier_a.parse(tr.text)
        f, X, info = clip_features(rec, p)
        out["L2"] = {"tokens": p.tokens, "roles": p.roles, "intent": p.intent, "slots": p.slots,
                     "missing": p.missing, "no_parse": bool(p.no_parse),
                     "features": {k: round(float(f[k]), 4) for k in self.bundle.features},
                     "align": info, "secs": round(time.perf_counter() - t0, 4)}
        t0 = time.perf_counter()
        if p.no_parse:
            out["L2"]["contributions"] = {}
            out["L3"] = {"router": self.router_name, "raw": None, "s": None, "tau": None, "tier": "B",
                         "reason": "Tier A found no intent (NO_PARSE, incl. the out-of-domain check): straight to Tier B"}
        else:
            raw, contrib, bias = self._route(f, X)
            s = float(self.bundle.calibrated(np.array([raw]))[0])
            tau = self.tau_for(p.intent, tau_mode)
            tier = "A" if s >= tau else "B"
            out["L2"]["contributions"], out["L2"]["bias"] = contrib, bias
            out["L3"] = {"router": self.router_name, "raw": round(raw, 4), "s": round(s, 4), "tau": tau,
                         "risk_class": self.risk.get(p.intent, "write"), "tier": tier,
                         "reason": (f"s = {s:.2f} >= tau = {tau:.2f}: Tier A's plan is trusted" if tier == "A" else
                                    f"s = {s:.2f} < tau = {tau:.2f}: escalate to Tier B")}
        out["L3"]["secs"] = round(time.perf_counter() - t0, 5)
        tier_a_plan = {"type": "PLAN", "intent": p.intent, "slots": p.slots} if not p.no_parse else None
        if out["L3"]["tier"] == "A":
            out["L4"] = {"tier": "A", "plan": tier_a_plan, "secs": 0.0}
        else:
            out["L4"] = {"tier": "B", **self.ask_tier_b(tr.text)}
        out["tier_a_plan"] = tier_a_plan
        out["reply"] = self.reply(out["L4"]["plan"])
        out["total_secs"] = round(time.perf_counter() - t_all, 3)
        return self._score(out, gold, p)

    def ask_tier_b(self, text: str, keep_alive: str = "30m") -> Dict:
        import requests
        from .tier_b_local import _extract_json, _validate_plan
        t0 = time.perf_counter()
        try:
            r = requests.post(OLLAMA_URL, json={"model": OLLAMA_TAG, "prompt": chat_prompt(self.system, text),
                                                "raw": True, "stream": False, "keep_alive": keep_alive,
                                                "options": {"temperature": 0, "num_predict": 96, "seed": 42}},
                              timeout=600).json()
            raw = (r.get("response") or "").strip()
            obj = _extract_json(raw)
            ans, why = _validate_plan(obj, self.ps) if obj is not None else (None, "no JSON in response")
        except Exception as exc:                          # Ollama not running, model missing, ...
            raw, ans, why = "", None, f"{type(exc).__name__}: {exc}"
        plan = {k: ans.get(k) for k in ("type", "intent", "slots", "question") if ans.get(k) is not None} \
            if ans is not None else {"type": "INVALID"}
        return {"plan": plan, "llm": self.llm, "reason": why, "raw": raw, "secs": round(time.perf_counter() - t0, 3)}

    reply = staticmethod(_P3.reply)

    @staticmethod
    def _score(out: Dict, gold: Optional[Dict], parse) -> Dict:
        if not gold:
            out["outcome"] = None
            return out
        o = {"gold_text": gold.get("text"), "gold_intent": gold["intent"], "gold_slots": gold["entities"]}
        plan = (out.get("L4") or {}).get("plan")
        o["system"] = plan_correct(plan, gold["intent"], gold["entities"]) if plan else {"y_intent": 0, "y_exec": 0}
        if parse is not None and not parse.no_parse:
            a = outcome(parse, gold["intent"], gold["entities"])
            o["tier_a"] = {"y_intent": a["y_intent"], "y_exec": a["y_exec"]}
        out["outcome"] = o
        return out
