"""Phase 6 (+ E1, E2 outputs): routers R0-R3 for one corpus.

    python scripts/train_router.py slurp [--seeds 5] [--boot 1000]

Population: clips that pass the speech gate AND that Tier A parsed (NO_PARSE
goes to Tier B regardless of any score, so the router never sees it).
Fit on `train`, isotonic + tau on `calib`, report on `test`. Nothing is fitted
on test.

Models: R0/R1/R2 = standardised logistic regression; R3 = 1D-CNN + linear
(1,132 params), 5 seeds, mean +- std. Cost-weighted loss (lambda in 1,2,4)
on R2 and R3. Label ablation: R1 and R2 trained on y_intent vs y_exec, both
scored against y_exec (the intent-trained system is also calibrated and
thresholded on y_intent: it believes intent-correct means success).
Taus: global and per risk class, argmin c_sf*silent + c_fe*false_esc on
calib, c_sf in {2, 5, 10}, c_fe = 1. tau(plan) = tau of its intent's class.

Bootstrap: 1,000 resamples of test clusters (SLURP: all recordings of one
sentence form a cluster; otherwise one clip), 95% percentile CIs for AUC and
the silent-failure rate, paired two-sided p-values between models.

Outputs: results/E1/{metrics,roc,reliability,taus,pvalues}.csv,
results/E2/{metrics,gap}.csv (rows for this corpus replaced),
domains/<corpus>/router_<model>.json (+ router_R3.pt).
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aria.router_p3 import (FEATURE_SETS, SEQ_CHANNELS, choose_tau, ece, make_r3,  # noqa: E402
                            reliability, routing_rates, silent_at_escalation)

C_SF = [2.0, 5.0, 10.0]
C_FE = 1.0
DEFAULT_CSF = 5.0
FIXED_ESC = [0.10, 0.20, 0.30]


# ----------------------------------------------------------------------
def _read(corpus, stem):
    df = pd.read_parquet(ROOT / "cache" / "features" / f"{stem}.parquet")
    z = np.load(ROOT / "cache" / "seq" / f"{stem}.npz")
    X, off, ids = z["X"], z["offsets"], z["ids"]   # read each array once (npz loads lazily)
    xs = {cid: X[off[i]:off[i + 1]] for i, cid in enumerate(ids)}
    return df, xs


def load(corpus, crossfit=False):
    """crossfit=True: train rows come from scripts/crossfit_train.py (out-of-fold
    Tier A), calib/test/dev rows stay as built with the full-train Tier A."""
    df, xs = _read(corpus, corpus)
    if crossfit:
        oof, xs_oof = _read(corpus, f"{corpus}_trainoof")
        df = pd.concat([df[df["split"] != "train"], oof], ignore_index=True)
        xs.update(xs_oof)
    man = {}
    for l in open(ROOT / "data" / "manifests" / f"{corpus}.jsonl", encoding="utf-8"):
        r = json.loads(l)
        man[r["id"]] = r.get("slurp_id", r.get("utt_key", r["id"]))
    df["cluster"] = df["id"].map(man).astype(str)
    risk = json.loads((ROOT / "domains" / corpus / "risk.json").read_text())["classes"]
    df["risk"] = df["pred_intent"].map(risk).fillna("write")
    return df, xs


def seqs(df, xs):
    return [xs[cid] for cid in df["id"]]


# ----------------------------------------------------------------------
def fit_lr(tr, feats, label, lam, seed):
    sc = StandardScaler().fit(tr[feats].to_numpy(float))
    y = tr[label].to_numpy(int)
    w = np.where(y == 0, lam, 1.0)
    lr = LogisticRegression(max_iter=5000, random_state=seed)
    lr.fit(sc.transform(tr[feats].to_numpy(float)), y, sample_weight=w)
    return {"kind": "lr", "features": feats, "scaler_mean": sc.mean_.tolist(),
            "scaler_scale": sc.scale_.tolist(), "weights": lr.coef_[0].tolist(),
            "bias": float(lr.intercept_[0])}


def score_lr(m, df):
    Z = (df[m["features"]].to_numpy(float) - np.array(m["scaler_mean"])) / np.array(m["scaler_scale"])
    return 1 / (1 + np.exp(-(Z @ np.array(m["weights"]) + m["bias"])))


def _batch(xs, idx):
    import torch
    L = max(1, max(len(xs[i]) for i in idx))
    C = xs[idx[0]].shape[1] if xs[idx[0]].ndim == 2 else 6
    xb = np.zeros((len(idx), L, C), np.float32)
    mb = np.zeros((len(idx), L), np.float32)
    for r, i in enumerate(idx):
        n = len(xs[i])
        if n:
            xb[r, :n] = xs[i]
            mb[r, :n] = 1
        else:
            mb[r, 0] = 1
    return torch.from_numpy(xb), torch.from_numpy(mb)


def fit_r3(tr, xs_tr, label, lam, seed, feats, channels=(0, 1, 2, 3, 4, 5)):
    """channels: which columns of X the encoder sees (R3: all 6; R3nolp: no log p)."""
    import torch
    channels = list(channels)
    xs_tr = [x[:, channels] for x in xs_tr]
    cont = [j for j, c in enumerate(channels) if c < 3]   # log p, duration, gap
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(2)   # the ASR pass owns most of the CPU
    y_all = tr[label].to_numpy(np.float32)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=seed)
    fit_i, val_i = next(gss.split(tr, groups=tr["cluster"]))
    F = tr[feats].to_numpy(np.float32)
    f_mu, f_sd = F[fit_i].mean(0), F[fit_i].std(0) + 1e-6
    words = np.concatenate([xs_tr[i] for i in fit_i if len(xs_tr[i])])
    x_mu = np.zeros(len(channels), np.float32)
    x_sd = np.ones(len(channels), np.float32)
    x_mu[cont], x_sd[cont] = words[:, cont].mean(0), words[:, cont].std(0) + 1e-6
    xs = [(x - x_mu) / x_sd if len(x) else x for x in xs_tr]
    Fz = torch.from_numpy((F - f_mu) / f_sd)
    yt = torch.from_numpy(y_all)
    model = make_r3(len(channels))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    def loss_on(idx):
        xb, mb = _batch(xs, idx)
        z = model(xb, mb, Fz[idx])
        yb = yt[idx]
        ls = torch.nn.functional.logsigmoid
        return -(yb * ls(z) + lam * (1 - yb) * ls(-z)).mean()

    best, best_state, bad, epochs = float("inf"), None, 0, 0
    rng = np.random.default_rng(seed)
    for ep in range(50):
        model.train()
        order = rng.permutation(fit_i)
        for b in range(0, len(order), 64):
            opt.zero_grad()
            loss_on(order[b:b + 64]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = sum(loss_on(val_i[b:b + 256]).item() * len(val_i[b:b + 256])
                    for b in range(0, len(val_i), 256)) / len(val_i)
        epochs = ep + 1
        if v < best - 1e-6:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 5:
                break
    model.load_state_dict(best_state)
    return {"kind": "r3", "model": model, "features": feats, "f_mu": f_mu, "f_sd": f_sd,
            "x_mu": x_mu, "x_sd": x_sd, "epochs": epochs, "best_val_loss": best, "channels": channels}


def score_r3(m, df, xs):
    import torch
    F = torch.from_numpy((df[m["features"]].to_numpy(np.float32) - m["f_mu"]) / m["f_sd"])
    xs = [x[:, m["channels"]] for x in xs]
    xs = [(x - m["x_mu"]) / m["x_sd"] if len(x) else x for x in xs]
    out = []
    m["model"].eval()
    with torch.no_grad():
        for b in range(0, len(xs), 512):
            idx = list(range(b, min(b + 512, len(xs))))
            xb, mb = _batch(xs, idx)
            out.append(torch.sigmoid(m["model"](xb, mb, F[idx])).numpy())
    return np.concatenate(out) if out else np.zeros(0)


# ----------------------------------------------------------------------
def calibrate_and_route(raw_ca, ca, raw_te, te, label_cal):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    y_ca = ca[label_cal].to_numpy(int)
    iso.fit(raw_ca, y_ca)
    s_ca, s_te = iso.predict(raw_ca), iso.predict(raw_te)
    taus = {}
    for c in C_SF:
        g = choose_tau(s_ca, y_ca, c, C_FE)
        per = {}
        for cls in ("read", "write"):
            m = (ca["risk"] == cls).to_numpy()
            per[cls] = choose_tau(s_ca[m], y_ca[m], c, C_FE) if m.any() else g
        taus[c] = {"global": g, **per}
    return iso, s_ca, s_te, taus


def evaluate(raw, s, te, taus):
    y = te["y_exec"].to_numpy(int)
    out = {"n_test": len(y), "pos_rate_test": float(y.mean()),
           "auc": float(roc_auc_score(y, raw)), "auc_cal": float(roc_auc_score(y, s)),
           "brier": float(brier_score_loss(y, s)), "ece": ece(s, y)}
    for r in FIXED_ESC:
        out[f"silent_at_esc{int(r * 100)}"] = silent_at_escalation(raw, y, r)
    for c, t in taus.items():
        tag = f"c{int(c)}"
        g = routing_rates(s, y, t["global"])
        tau_clip = te["risk"].map({"read": t["read"], "write": t["write"]}).to_numpy(float)
        rk = routing_rates(s, y, tau_clip)
        out.update({f"{tag}_tau_global": t["global"], f"{tag}_tau_read": t["read"],
                    f"{tag}_tau_write": t["write"]})
        out.update({f"{tag}_global_{k}": v for k, v in g.items()})
        out.update({f"{tag}_risk_{k}": v for k, v in rk.items()})
    return out


def cluster_boot(te, n_boot, seed=42):
    clusters = te["cluster"].to_numpy()
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    return [np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))])
            for _ in range(n_boot)]


def boot_stats(idx_list, y, raw, s, tau_clip):
    aucs, sils = [], []
    for ix in idx_list:
        yy = y[ix]
        if yy.min() == yy.max():
            continue
        aucs.append(roc_auc_score(yy, raw[ix]))
        a = s[ix] >= tau_clip[ix]
        sils.append(np.sum(a & (yy == 0)) / len(yy))
    return np.array(aucs), np.array(sils)


def p_two_sided(delta):
    delta = np.asarray(delta)
    return float(min(1.0, 2 * min(np.mean(delta <= 0), np.mean(delta >= 0))))


# ----------------------------------------------------------------------
def merge_csv(path, rows, corpus, variant="brief"):
    """Replace this corpus x variant's rows, keep everything else."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for r in rows:
        r["variant"] = variant
    old = []
    if path.exists():
        with open(path, newline="") as fh:
            old = [r for r in csv.DictReader(fh)
                   if not (r.get("corpus") == corpus and r.get("variant", "brief") == variant)]
    fields = list(dict.fromkeys([k for r in old + rows for k in r]))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(old + rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--crossfit", action="store_true",
                    help="train the router on out-of-fold Tier A outcomes (see crossfit_train.py)")
    a = ap.parse_args()
    corpus = a.corpus
    variant = "crossfit" if a.crossfit else "brief"
    suffix = "_crossfit" if a.crossfit else ""
    t_start = time.time()
    df, xs_all = load(corpus, a.crossfit)
    lex_version = df["lexicon_version"].iloc[0]
    pop = df[(df["no_parse"] == 0) & (df["gate_pass"] == 1)].reset_index(drop=True)
    tr = pop[pop["split"] == "train"].reset_index(drop=True)
    ca = pop[pop["split"] == "calib"].reset_index(drop=True)
    te = pop[pop["split"] == "test"].reset_index(drop=True)
    xs_tr, xs_ca, xs_te = seqs(tr, xs_all), seqs(ca, xs_all), seqs(te, xs_all)
    print(f"{corpus} [{variant}]: population train {len(tr)} calib {len(ca)} test {len(te)}; "
          f"y_exec rate train {tr.y_exec.mean():.3f} calib {ca.y_exec.mean():.3f} "
          f"test {te.y_exec.mean():.3f}", flush=True)
    boots = cluster_boot(te, a.boot)
    y_te = te["y_exec"].to_numpy(int)

    variants = []   # (model, label, lambda)
    for m in ("R0", "R1", "R2"):
        variants.append((m, "y_exec", 1.0))
    for lam in (2.0, 4.0):
        variants.append(("R2", "y_exec", lam))
    for m in ("R1", "R2"):
        variants.append((m, "y_intent", 1.0))
    for lam in (1.0, 2.0, 4.0):
        variants.append(("R3", "y_exec", lam))
    variants.append(("R3nolp", "y_exec", 1.0))   # B2: encoder without the log-p channel

    metric_rows, roc_rows, rel_rows, tau_rows, e2_rows, pred_rows = [], [], [], [], [], []
    keep_for_p = {}
    for model, label, lam in variants:
        seeds = list(range(42, 42 + a.seeds)) if model.startswith("R3") else [42]
        per_seed = []
        for seed in seeds:
            t0 = time.time()
            if model.startswith("R3"):
                m = fit_r3(tr, xs_tr, label, lam, seed, FEATURE_SETS[model], SEQ_CHANNELS[model])
                raw_ca, raw_te = score_r3(m, ca, xs_ca), score_r3(m, te, xs_te)
            else:
                m = fit_lr(tr, FEATURE_SETS[model], label, lam, seed)
                raw_ca, raw_te = score_lr(m, ca), score_lr(m, te)
            iso, s_ca, s_te, taus = calibrate_and_route(raw_ca, ca, raw_te, te, label)
            ev = evaluate(raw_te, s_te, te, taus)
            t = taus[DEFAULT_CSF]
            tau_clip = te["risk"].map({"read": t["read"], "write": t["write"]}).to_numpy(float)
            aucs, sils = boot_stats(boots, y_te, raw_te, s_te, tau_clip)
            name = f"{model}" + ("" if lam == 1.0 else f"_lam{int(lam)}") + ("" if label == "y_exec" else "_intentlabel")
            pred_rows.append(pd.DataFrame({
                "corpus": corpus, "variant": variant, "model": name, "seed": seed, "id": te["id"],
                "cluster": te["cluster"], "y_exec": y_te, "y_intent": te["y_intent"].to_numpy(int),
                "risk": te["risk"], "raw": raw_te, "s": s_te, "tau_risk_c5": tau_clip,
                "tau_global_c5": t["global"]}))
            ev.update({"auc_ci_lo": float(np.percentile(aucs, 2.5)), "auc_ci_hi": float(np.percentile(aucs, 97.5)),
                       f"c{int(DEFAULT_CSF)}_risk_silent_ci_lo": float(np.percentile(sils, 2.5)),
                       f"c{int(DEFAULT_CSF)}_risk_silent_ci_hi": float(np.percentile(sils, 97.5))})
            name = f"{model}" + ("" if lam == 1.0 else f"_lam{int(lam)}") + ("" if label == "y_exec" else "_intentlabel")
            row = {"corpus": corpus, "model": model, "label_trained_on": label, "lambda": lam,
                   "seed": seed, "n_train": len(tr), "n_calib": len(ca), **ev,
                   "fit_s": round(time.time() - t0, 1)}
            if model.startswith("R3"):
                row.update({"epochs": m["epochs"], "best_val_loss": m["best_val_loss"]})
            per_seed.append(row)
            if seed == 42:
                keep_for_p[name] = (raw_te, s_te, tau_clip)
                fpr, tpr, _ = roc_curve(y_te, raw_te)
                roc_rows += [{"corpus": corpus, "model": name, "fpr": f, "tpr": p} for f, p in zip(fpr, tpr)]
                rel_rows += [{"corpus": corpus, "model": name, **r} for r in reliability(s_te, y_te)]
                for c, tt in taus.items():
                    tau_rows.append({"corpus": corpus, "model": name, "c_sf": c, "c_fe": C_FE, **tt})
                bundle = {"corpus": corpus, "model": name, "variant": variant, "label_trained_on": label, "lambda": lam,
                          "seed": seed, "lexicon_version": lex_version,
                          "feature_order": FEATURE_SETS[model],
                          "isotonic_x": iso.X_thresholds_.tolist(), "isotonic_y": iso.y_thresholds_.tolist(),
                          "tau": {str(c): tt for c, tt in taus.items()}, "default_c_sf": DEFAULT_CSF,
                          "c_fe": C_FE, "population": "gate pass and parsed"}
                if model.startswith("R3"):
                    import torch
                    torch.save(m["model"].state_dict(), ROOT / "domains" / corpus / f"router_{name}{suffix}.pt")
                    bundle.update({"n_params": sum(p.numel() for p in m["model"].parameters()),
                                   "seq_channels": m["channels"], "f_mu": m["f_mu"].tolist(), "f_sd": m["f_sd"].tolist(),
                                   "x_mu": m["x_mu"].tolist(), "x_sd": m["x_sd"].tolist(),
                                   "weights_file": f"router_{name}{suffix}.pt"})
                else:
                    bundle.update({k: m[k] for k in ("scaler_mean", "scaler_scale", "weights", "bias")})
                (ROOT / "domains" / corpus / f"router_{name}{suffix}.json").write_text(json.dumps(bundle, indent=1))
            print(f"  {name:22s} seed {seed}: AUC {ev['auc']:.4f} Brier {ev['brier']:.4f} "
                  f"ECE {ev['ece']:.4f} silent@20% {ev['silent_at_esc20']:.4f} ({time.time() - t0:.0f}s)",
                  flush=True)
        metric_rows += per_seed
        if len(per_seed) > 1:
            num = [k for k, v in per_seed[0].items() if isinstance(v, (int, float)) and k not in ("seed", "lambda")]
            for agg, fn in (("mean", np.mean), ("std", np.std)):
                metric_rows.append({"corpus": corpus, "model": model, "label_trained_on": label, "lambda": lam,
                                    "seed": agg, **{k: float(fn([r[k] for r in per_seed])) for k in num}})
        if model in ("R1", "R2") and lam == 1.0:
            e2_rows.append({k: v for k, v in per_seed[0].items()})

    # paired bootstrap p-values on the same test resamples
    pv = []
    for a_name, b_name in [("R0", "R1"), ("R1", "R2"), ("R2", "R3"),
                           ("R1_intentlabel", "R1"), ("R2_intentlabel", "R2")]:
        if a_name not in keep_for_p or b_name not in keep_for_p:
            continue
        ra, sa, ta = keep_for_p[a_name]
        rb, sb, tb = keep_for_p[b_name]
        d_auc, d_sil = [], []
        for ix in boots:
            yy = y_te[ix]
            if yy.min() == yy.max():
                continue
            d_auc.append(roc_auc_score(yy, rb[ix]) - roc_auc_score(yy, ra[ix]))
            d_sil.append(silent_at_escalation(rb[ix], yy, 0.2) - silent_at_escalation(ra[ix], yy, 0.2))
        pv.append({"corpus": corpus, "a": a_name, "b": b_name, "n_boot": len(d_auc),
                   "delta_auc_b_minus_a": float(np.mean(d_auc)), "p_auc": p_two_sided(d_auc),
                   "delta_silent_at_esc20_b_minus_a": float(np.mean(d_sil)), "p_silent_at_esc20": p_two_sided(d_sil),
                   "note": "R3 = seed 42" if "R3" in (a_name, b_name) else ""})

    # E2 gap: Tier A intent accuracy vs y_exec on all test clips (Paper 2 style)
    tall = df[df["split"] == "test"]
    gap = [{"corpus": corpus, "population": "all test clips", "n": len(tall),
            "intent_acc": float(tall["y_intent"].mean()), "y_exec_rate": float(tall["y_exec"].mean()),
            "no_parse_rate": float(tall["no_parse"].mean())},
           {"corpus": corpus, "population": "router population (gate pass, parsed)", "n": len(te),
            "intent_acc": float(te["y_intent"].mean()), "y_exec_rate": float(te["y_exec"].mean()),
            "no_parse_rate": 0.0}]
    for row in gap:
        row["silent_share"] = row["intent_acc"] - row["y_exec_rate"]

    pdir = ROOT / "cache" / "router_preds"
    pdir.mkdir(parents=True, exist_ok=True)
    pd.concat(pred_rows, ignore_index=True).to_parquet(pdir / f"{corpus}_{variant}.parquet", index=False)
    merge_csv(ROOT / "results" / "E1" / "metrics.csv", metric_rows, corpus, variant)
    merge_csv(ROOT / "results" / "E1" / "roc.csv", roc_rows, corpus, variant)
    merge_csv(ROOT / "results" / "E1" / "reliability.csv", rel_rows, corpus, variant)
    merge_csv(ROOT / "results" / "E1" / "taus.csv", tau_rows, corpus, variant)
    merge_csv(ROOT / "results" / "E1" / "pvalues.csv", pv, corpus, variant)
    merge_csv(ROOT / "results" / "E2" / "metrics.csv", e2_rows, corpus, variant)
    merge_csv(ROOT / "results" / "E2" / "gap.csv", gap, corpus, variant)
    print(f"done in {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
