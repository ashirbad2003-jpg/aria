"""Save R3 bundles for all 5 seeds (B3: R3 is always reported as a 5-seed mean).

    python scripts/save_r3_seeds.py slurp [--model R3|R3nolp]

train_router.py kept the weights of seed 42 only. Training is deterministic (a full
re-run reproduced every metric exactly), so seeds 42-46 are refit here with exactly the
same data and protocol (fit on train, isotonic + tau on calib, lambda 1, y_exec) and
saved as domains/<corpus>/router_<model>_s<seed>.json/.pt. The seed-42 refit is checked
against the saved router_<model>.json/.pt: identical test scores are required.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import train_router as T  # noqa: E402
from aria.router_p3 import FEATURE_SETS, SEQ_CHANNELS, RouterBundle  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("--model", default="R3")
    a = ap.parse_args()
    import torch
    df, xs_all = T.load(a.corpus)
    lex_version = df["lexicon_version"].iloc[0]
    pop = df[(df.no_parse == 0) & (df.gate_pass == 1)].reset_index(drop=True)
    tr, ca, te = (pop[pop.split == s].reset_index(drop=True) for s in ("train", "calib", "test"))
    xs_tr, xs_ca, xs_te = T.seqs(tr, xs_all), T.seqs(ca, xs_all), T.seqs(te, xs_all)
    dom = ROOT / "domains" / a.corpus
    for seed in range(42, 47):
        m = T.fit_r3(tr, xs_tr, "y_exec", 1.0, seed, FEATURE_SETS[a.model], SEQ_CHANNELS[a.model])
        raw_ca, raw_te = T.score_r3(m, ca, xs_ca), T.score_r3(m, te, xs_te)
        iso, _, _, taus = T.calibrate_and_route(raw_ca, ca, raw_te, te, "y_exec")
        name = f"router_{a.model}_s{seed}"
        torch.save(m["model"].state_dict(), dom / f"{name}.pt")
        bundle = {"corpus": a.corpus, "model": a.model, "variant": "brief", "label_trained_on": "y_exec",
                  "lambda": 1.0, "seed": seed, "lexicon_version": lex_version,
                  "feature_order": FEATURE_SETS[a.model], "isotonic_x": iso.X_thresholds_.tolist(),
                  "isotonic_y": iso.y_thresholds_.tolist(), "tau": {str(c): t for c, t in taus.items()},
                  "default_c_sf": T.DEFAULT_CSF, "c_fe": T.C_FE, "population": "gate pass and parsed",
                  "n_params": sum(p.numel() for p in m["model"].parameters()), "seq_channels": m["channels"],
                  "f_mu": m["f_mu"].tolist(), "f_sd": m["f_sd"].tolist(), "x_mu": m["x_mu"].tolist(),
                  "x_sd": m["x_sd"].tolist(), "weights_file": f"{name}.pt"}
        (dom / f"{name}.json").write_text(json.dumps(bundle, indent=1))
        if seed == 42:
            ref = RouterBundle(dom / f"router_{a.model}.json")
            got = RouterBundle(dom / f"{name}.json")
            F = te[ref.features].to_numpy()
            d = float(np.max(np.abs(ref.raw(F, xs_te) - got.raw(F, xs_te))))
            print(f"seed 42 refit vs saved bundle: max |score diff| = {d:.2e}", flush=True)
            if d > 1e-5:
                raise SystemExit("refit does not reproduce the saved seed-42 model; stopping")
        print(f"saved {name} (epochs {m['epochs']})", flush=True)


if __name__ == "__main__":
    main()
