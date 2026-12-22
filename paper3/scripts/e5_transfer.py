"""E5c: transfer. Routers trained on SLURP, applied unchanged to STOP.

    python scripts/e5_transfer.py

STOP features come from STOP's own Tier A (its own induced lexicon), so the
lexical features are recomputed with STOP's lexicon; acoustic features come from
the same recogniser. Evaluation set = the STOP router split's held-out 20%
("test", 999 clips), the same clips the STOP-trained routers are scored on.
SLURP bundles keep their own scaler, weights, isotonic map and global tau
(c_sf = 5); risk tau is not transferable (different intent sets) and is not used.
Compared with the STOP-trained bundles of the same model.
Writes results/E5/transfer.csv.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.metrics import brier_score_loss, roc_auc_score  # noqa: E402

from aria.router_p3 import RouterBundle, ece, routing_rates, silent_at_escalation  # noqa: E402


def main():
    df = pd.read_parquet(ROOT / "cache" / "features" / "stop.parquet")
    te = df[(df.split == "test") & (df.no_parse == 0) & (df.gate_pass == 1)].reset_index(drop=True)
    z = np.load(ROOT / "cache" / "seq" / "stop.npz")
    X, off, ids = z["X"], z["offsets"], z["ids"]
    pos = {c: i for i, c in enumerate(ids)}
    seqs = [X[off[pos[c]]:off[pos[c] + 1]] for c in te.id]
    y = te.y_exec.to_numpy()
    out = []
    for model in ("R1", "R2", "R3"):
        for trained_on in ("slurp", "stop"):
            b = RouterBundle(ROOT / "domains" / trained_on / f"router_{model}.json")
            raw = b.raw(te[b.features].to_numpy(), seqs if model == "R3" else None)
            s = b.calibrated(raw)
            rr = routing_rates(s, y, b.tau()["global"])
            out.append({"model": model, "trained_on": trained_on, "evaluated_on": "stop (held-out 20%)",
                        "n": len(y), "pos_rate": round(float(y.mean()), 4),
                        "auc": round(roc_auc_score(y, raw), 4), "brier": round(brier_score_loss(y, s), 4),
                        "ece": round(ece(s, y), 4), "mean_calibrated_score": round(float(s.mean()), 4),
                        "silent_at_esc10": round(silent_at_escalation(raw, y, 0.1), 4),
                        "silent_at_esc20": round(silent_at_escalation(raw, y, 0.2), 4),
                        "silent_at_esc30": round(silent_at_escalation(raw, y, 0.3), 4),
                        "global_tau_c5": b.tau()["global"],
                        **{f"global_{k}": round(v, 4) for k, v in rr.items()},
                        "seed": b.b.get("seed")})
    dest = ROOT / "results" / "E5" / "transfer.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(pd.DataFrame(out)[["model", "trained_on", "auc", "brier", "ece", "mean_calibrated_score",
                             "silent_at_esc20", "global_tau_c5", "global_escalation_rate",
                             "global_silent_failure_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()
