"""Paper 3 pipeline for one spoken command, L1 -> L4, with every layer's output and time (live demo).

    L1  Whisper small.en (int8, beam 5, word timestamps)  ->  speech gate ("ask again")
    L2  Tier A parse (induced lexicon, token roles) + the 11 routing features
    L3  router R2 (logistic + isotonic) and tau; Tier A if parsed and s >= tau, else Tier B
    L4  Tier A plan, or Tier B (Ollama, frozen prompt v3, schema-constrained: PLAN / REFUSE / CLARIFY)

Configuration = the best one from E4b: R2 + qwen2.5:7b-instruct with the system tau chosen on
calibration (domains/slurp/system_tau.json; one global tau, c_sf = 5). Everything is loaded from the
frozen D1/D2 files; the Tier B prompt and schema are checked against their frozen SHA-256 at start-up.
Execution (L5/L6) is not part of this quick version: the plan is shown, not run.
"""
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from .asr_whisper import WhisperASR, speech_gate  # noqa: E402
from .features import clip_features  # noqa: E402
from .router_p3 import RouterBundle  # noqa: E402
from .tier_a import TierA, outcome, slot_multiset  # noqa: E402


def plan_correct(plan: Dict, gold_intent: str, gold_entities) -> Dict[str, int]:
    """Same rule as the experiments: intent and slot multiset equal gold after normalisation."""
    if plan.get("type") != "PLAN":
        return {"y_intent": 0, "y_exec": 0}
    y_int = int(plan.get("intent") == gold_intent)
    pred = list((plan.get("slots") or {}).items()) if isinstance(plan.get("slots"), dict) else plan.get("slots") or []
    return {"y_intent": y_int, "y_exec": int(y_int and slot_multiset(pred) == slot_multiset(gold_entities))}


class Pipeline:
    def __init__(self, corpus: str = "slurp", router: str = "R2", llm: str = "qwen2.5:7b-instruct",
                 c_sf: float = 5.0, policy: str = "global", asr_threads: int = 4):
        dom = ROOT / "domains" / corpus
        self.corpus, self.router_name, self.llm, self.c_sf, self.policy = corpus, router, llm, c_sf, policy
        self.asr = WhisperASR("small.en", device="cpu", compute_type="int8", cpu_threads=asr_threads)
        self.tier_a = TierA.load(dom)
        self.bundle = RouterBundle(dom / f"router_{router}.json")
        st = json.loads((dom / "system_tau.json").read_text())
        # Two threshold rules, switchable in the demo: the E4b system tau (chosen on calibration with Tier B's
        # answers; one global tau) and the brief's tau (Phase 6, Tier A outcomes only; one tau per risk class).
        self.tau_modes = {
            "system": {"policy": "global", "taus": st["taus"][router][f"router_{router}.json"][llm][str(c_sf)],
                       "label": f"system tau (E4b: calibration + Tier B answers), global, c_sf = {c_sf:g}"},
            "brief": {"policy": "risk", "taus": self.bundle.tau(c_sf),
                      "label": f"brief tau (E4: calibration, Tier A outcomes only), per risk class, c_sf = {c_sf:g}"}}
        self.taus = self.tau_modes["system"]["taus"]
        self.risk = json.loads((dom / "risk.json").read_text())["classes"]
        # Tier B exactly as in the experiments, checked against the frozen record
        sys.path.insert(0, str(ROOT / "scripts"))
        from tierb import make_tierb
        self.tierb, ps = make_tierb(corpus, llm, "main")
        frozen = json.loads((dom / "tierb_prompt.json").read_text(encoding="utf-8"))["conditions"]["main"]
        ok_prompt = hashlib.sha256(self.tierb.system.encode("utf-8")).hexdigest() == frozen["prompt_sha256"]
        ok_schema = hashlib.sha256(json.dumps(ps["json_schema"], sort_keys=True).encode()).hexdigest() == \
            frozen["schema_sha256"]
        if not (ok_prompt and ok_schema):
            raise RuntimeError("Tier B prompt/schema differ from the frozen v3 record")
        self.config = {"asr": "faster-whisper small.en, int8, beam 5, CPU", "router": router, "llm": llm,
                       "tau_modes": {k: {"label": v["label"], "policy": v["policy"], "taus": v["taus"]}
                                     for k, v in self.tau_modes.items()},
                       "taus": self.taus, "tierb_prompt": "v3 (frozen, hash checked)"}
        # warm-up, so the first command is not slowed by lazy model loading (spaCy, CTranslate2)
        self.tier_a.parse("set an alarm for seven am")
        self.asr.transcribe(np.random.default_rng(0).normal(0, 0.01, 16000).astype(np.float32))

    def tau_for(self, intent: Optional[str], mode: str = "system") -> float:
        m = self.tau_modes[mode]
        if m["policy"] == "global":
            return float(m["taus"]["global"])
        return float(m["taus"][self.risk.get(intent or "", "write")])

    def run(self, audio, gold: Optional[Dict] = None, tau_mode: str = "system") -> Dict:
        """audio: a file path or a 16 kHz mono float32 array. gold: {"intent", "entities", "text"} for dataset clips.
        tau_mode: "system" (E4b) or "brief" (E4)."""
        if tau_mode not in self.tau_modes:
            raise ValueError(f"unknown tau mode {tau_mode}")
        out: Dict = {"config": self.config, "tau_mode": tau_mode, "tau_label": self.tau_modes[tau_mode]["label"]}
        t_all = time.perf_counter()

        t0 = time.perf_counter()
        tr = self.asr.transcribe(audio)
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
        bb = self.bundle.b
        x = np.array([f[k] for k in bb["feature_order"]], float)
        contrib = (x - np.array(bb["scaler_mean"])) / np.array(bb["scaler_scale"]) * np.array(bb["weights"])
        out["L2"] = {"tokens": p.tokens, "roles": p.roles, "intent": p.intent, "slots": p.slots,
                     "missing": p.missing, "no_parse": bool(p.no_parse),
                     "features": {k: round(float(f[k]), 4) for k in bb["feature_order"]},
                     "contributions": {k: round(float(v), 4) for k, v in zip(bb["feature_order"], contrib)},
                     "bias": bb["bias"], "align": info, "secs": round(time.perf_counter() - t0, 4)}

        t0 = time.perf_counter()
        if p.no_parse:
            out["L3"] = {"router": self.router_name, "raw": None, "s": None, "tau": None, "tier": "B",
                         "reason": "Tier A found no intent (NO_PARSE): straight to Tier B"}
        else:
            raw = float(self.bundle.raw(x[None])[0])
            s = float(self.bundle.calibrated(np.array([raw]))[0])
            tau = self.tau_for(p.intent, tau_mode)
            tier = "A" if s >= tau else "B"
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

    def ask_tier_b(self, text: str) -> Dict:
        t0 = time.perf_counter()
        ans = self.tierb.plan(text)
        plan = {k: ans.get(k) for k in ("type", "intent", "slots", "question") if ans.get(k) is not None}
        return {"plan": plan, "llm": self.llm, "reason": ans.get("reason"), "raw": ans.get("raw"),
                "secs": round(time.perf_counter() - t0, 3)}

    @staticmethod
    def reply(plan: Optional[Dict]) -> str:
        if not plan:
            return "Sorry, I didn't catch that. Could you say it again?"
        t = plan.get("type")
        if t == "CLARIFY":
            return plan.get("question") or "Could you say a bit more?"
        if t == "REFUSE":
            return "Sorry, I can't do that."
        if t != "PLAN":
            return "Sorry, something went wrong with that request."
        slots = plan.get("slots") or {}
        items = slots.items() if isinstance(slots, dict) else [tuple(x) for x in slots]
        detail = ", ".join(f"{k} = {v}" for k, v in items)
        return f"OK: {plan.get('intent')}" + (f" ({detail})" if detail else "")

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


def print_result(o: Dict) -> None:
    """Plain-text view of one command, layer by layer (terminal use)."""
    L1 = o["L1"]
    print(f"\nL1 recogniser   {L1['secs']:.2f} s   \"{L1['text']}\"")
    print("   words        " + "  ".join(f"{w['w']}({w['p']:.2f})" for w in L1["words"]))
    print(f"   avg log-p {L1['avg_lp']:.2f} | least confident word log-p {L1['min_lp']:.2f} | no-speech p {L1['p_ns']:.3f}")
    if not o["gate"]["pass"]:
        print(f"   speech gate  ASK AGAIN ({o['gate']['reason']})")
    else:
        L2, L3, L4 = o["L2"], o["L3"], o["L4"]
        print(f"L2 Tier A       {1000 * L2['secs']:.1f} ms  intent {L2['intent'] or 'NO_PARSE'}  slots {L2['slots']}")
        print("   roles        " + "  ".join(f"{t}/{r}" for t, r in zip(L2["tokens"], L2["roles"])))
        if L3["s"] is not None:
            print(f"L3 router       s = {L3['s']:.2f}  tau = {L3['tau']:.2f}  ({o['tau_label']})")
        print(f"   decision     Tier {L3['tier']}: {L3['reason']}")
        print(f"L4 plan         Tier {L4['tier']}, {L4['secs']:.2f} s: {L4['plan']}")
    print(f"reply           {o['reply']}")
    print(f"total           {o['total_secs']:.2f} s")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Run one or more spoken commands (audio files) through L1-L4.")
    ap.add_argument("audio", nargs="+", help="audio file(s): wav, flac, mp3, m4a ... (any rate; converted to 16 kHz)")
    ap.add_argument("--tau", default="system", choices=["system", "brief"],
                    help="threshold rule: system tau (E4b, default) or the brief's tau (E4)")
    ap.add_argument("--json", action="store_true", help="print the full JSON record instead of the text view")
    a = ap.parse_args()
    print("loading Whisper, Tier A, router and the frozen Tier B prompt ...", flush=True)
    pipe = Pipeline()
    for path in a.audio:
        print(f"\n=== {path}")
        res = pipe.run(path, None, a.tau)
        print(json.dumps(res, indent=1, ensure_ascii=False, default=str) if a.json else "", end="")
        if not a.json:
            print_result(res)
