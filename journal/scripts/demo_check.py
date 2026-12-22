"""Deployment check: the running journal demo (app/server.py, journal configuration) on its clip list, next to the
offline results for the same clips.

    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" scripts/demo_check.py [--tau cap75]

Live  : POST http://127.0.0.1:8766/api/run_clip (Whisper large-v3 int8 on this CPU, Tier A + J5 ood check, R3 seed 42,
        aria-ft-7b Q4_K_M in Ollama).
Offline: Kaggle large-v3 fp16 transcript (cache/asr_large-v3/slurp.jsonl), R3 seed-42 score from
        runs/lv3_full/cache/router_preds/slurp_brief.parquet, fine-tuned Tier B answer on T4 from
        cache_kaggle/tierb/slurp_{test,calib}_all_qwen2.5-7b-ft@large-v3.jsonl.
The two sides differ by design in precision (int8 vs fp16 Whisper, Q4 vs fp16 LLM), so this reports agreement, not
identity. Writes results/deploy/demo_check.csv and demo_check.json (summary).
"""
import argparse
import json
import statistics
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8766"
OUT = ROOT / "results" / "deploy"


def jsonl(path):
    out = {}
    if path.exists():
        for line in open(path, encoding="utf-8"):
            try:
                d = json.loads(line)
                out[d["id"]] = d
            except (json.JSONDecodeError, KeyError):
                pass
    return out


def norm_plan(p):
    if not p or p.get("type") != "PLAN":
        return (p or {}).get("type") or "NONE"
    return json.dumps({"intent": p.get("intent"), "slots": p.get("slots") or {}}, sort_keys=True)


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", default="cap75")
    a = ap.parse_args()
    st = requests.get(f"{URL}/api/status", timeout=10).json()
    if st["active"] != "journal" or st["loading"] != "ready" or st["llm"] != "ready":
        raise SystemExit(f"demo not ready on the journal configuration: {st['active']} {st['loading']} {st['llm']}")
    clips = requests.get(f"{URL}/api/clips", timeout=10).json()
    asr = jsonl(ROOT / "cache" / "asr_large-v3" / "slurp.jsonl")
    tb = {**jsonl(ROOT / "cache_kaggle" / "tierb" / "slurp_calib_all_qwen2.5-7b-ft@large-v3.jsonl"),
          **jsonl(ROOT / "cache_kaggle" / "tierb" / "slurp_test_all_qwen2.5-7b-ft@large-v3.jsonl")}
    rp = pd.read_parquet(ROOT / "runs" / "lv3_full" / "cache" / "router_preds" / "slurp_brief.parquet")
    rp = rp[(rp.model == "R3") & (rp.seed.astype(str) == "42")].set_index("id")
    rows = []
    for c in clips:
        r = requests.post(f"{URL}/api/run_clip", json={"id": c["id"], "tau": a.tau}, timeout=900).json()
        if "error" in r:
            rows.append({"id": c["id"], "error": r["error"]})
            print(c["id"], "ERROR", r["error"])
            continue
        L1, L3, L4 = r.get("L1", {}), r.get("L3") or {}, r.get("L4") or {}
        off_text = (asr.get(c["id"]) or {}).get("text")
        off_s = float(rp.loc[c["id"], "s"]) if c["id"] in rp.index else None
        off_tb = tb.get(c["id"])
        live_plan = L4.get("plan")
        out = r.get("outcome") or {}
        row = {"id": c["id"], "device": c.get("device"), "gold_intent": c.get("gold_intent"),
               "live_text": L1.get("text"), "offline_text": off_text,
               "same_text": (L1.get("text") or "").strip() == (off_text or "").strip() if off_text else None,
               "gate_pass": (r.get("gate") or {}).get("pass"),
               "live_s": L3.get("s"), "offline_s": off_s,
               "abs_s_diff": round(abs(L3["s"] - off_s), 4) if L3.get("s") is not None and off_s is not None else None,
               "tau": L3.get("tau"), "tier": L3.get("tier"),
               "live_plan": norm_plan(live_plan),
               "offline_tierb_plan": norm_plan({k: off_tb.get(k) for k in ("type", "intent", "slots")}) if off_tb else None,
               "tierb_same_plan": (norm_plan(live_plan) == norm_plan({k: off_tb.get(k) for k in ("type", "intent", "slots")}))
               if (off_tb and L3.get("tier") == "B") else None,
               "y_plan_system": (out.get("system") or {}).get("y_exec"),
               "y_plan_tier_a": (out.get("tier_a") or {}).get("y_exec"),
               "asr_s": L1.get("secs"), "parse_feat_s": (r.get("L2") or {}).get("secs"), "route_s": L3.get("secs"),
               "tierb_s": L4.get("secs") if L4.get("tier") == "B" else None, "total_s": r.get("total_secs")}
        rows.append(row)
        print(f"{c['id']:28s} tier {row['tier']} s {row['live_s']} (offline {row['offline_s']}) "
              f"same_text {row['same_text']} y_plan {row['y_plan_system']} total {row['total_s']} s")
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "demo_check.csv", index=False)
    ok = df[df.get("error").isna()] if "error" in df else df
    summ = {"tau_mode": a.tau, "clips": len(df), "errors": int(df["error"].notna().sum()) if "error" in df else 0,
            "gate_pass": int(ok.gate_pass.sum()), "tier_A": int((ok.tier == "A").sum()),
            "tier_B": int((ok.tier == "B").sum()),
            "same_text_as_kaggle": f"{int(ok.same_text.fillna(False).sum())}/{int(ok.same_text.notna().sum())}",
            "abs_s_diff_same_text_mean": round(float(ok[ok.same_text == True].abs_s_diff.mean()), 4)  # noqa: E712
            if (ok.same_text == True).any() else None,  # noqa: E712
            "tierb_same_plan_as_T4": f"{int(ok.tierb_same_plan.fillna(False).sum())}/{int(ok.tierb_same_plan.notna().sum())}",
            "y_plan_system": f"{int(ok.y_plan_system.fillna(0).sum())}/{len(ok)}",
            "y_plan_tier_a": f"{int(ok.y_plan_tier_a.fillna(0).sum())}/{int(ok.y_plan_tier_a.notna().sum())}"}
    for col in ("asr_s", "parse_feat_s", "route_s", "tierb_s", "total_s"):
        v = [float(x) for x in ok[col].dropna()]
        summ[col] = {"n": len(v), "mean": round(statistics.mean(v), 4) if v else None,
                     "p50": round(pct(v, 0.5), 4) if v else None, "p95": round(pct(v, 0.95), 4) if v else None}
    (OUT / "demo_check.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
