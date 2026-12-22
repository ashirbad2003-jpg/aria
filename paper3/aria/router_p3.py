"""
Paper 3 router (layer L3): scorer + isotonic calibration + risk-tiered tau.

  R0  lexical (5)                      logistic regression, standardised inputs
  R1  + global acoustic (8)            "
  R2  + aligned acoustic (11)          "
  R3  R2 + 1D-CNN over the word sequence X (n x 6) -> h (32), then
      Linear(32 + 11 -> 1). 1,132 parameters in total (asserted).

Score s = g(sigmoid(z)), g = isotonic regression fitted on the calibration
split. Route: Tier A if the clip parsed and s >= tau(plan), where
tau(plan) = max over the plan's intents of tau[risk class of the intent].
"""
import json
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

LEXICAL = ["cov", "n_conj", "anaph", "len", "u"]
GLOBAL = ["avg_lp", "min_lp", "p_ns"]
ALIGNED = ["a_TRIG", "a_ARG", "a_FUNC"]
FEATURE_SETS = {"R0": LEXICAL, "R1": LEXICAL + GLOBAL, "R2": LEXICAL + GLOBAL + ALIGNED,
                "R3": LEXICAL + GLOBAL + ALIGNED, "R3nolp": LEXICAL + GLOBAL + ALIGNED}
N_PARAMS_R3 = 1132
# Ablation (Ashirbad, B2): the same encoder without the per-word log-p channel,
# X = [word duration, gap before word, is_TRIG, is_ARG, is_FUNC] -> 5 input channels.
N_PARAMS = {6: 1132, 5: 1084}
SEQ_CHANNELS = {"R3": [0, 1, 2, 3, 4, 5], "R3nolp": [1, 2, 3, 4, 5]}


# ----------------------------------------------------------------------
# R3 encoder
# ----------------------------------------------------------------------
def make_r3(in_ch: int = 6):
    import torch
    from torch import nn

    class SeqRouter(nn.Module):
        def __init__(self, n_feat: int = 11):
            super().__init__()
            self.c1 = nn.Conv1d(in_ch, 16, kernel_size=3, padding=1)
            self.c2 = nn.Conv1d(16, 16, kernel_size=3, padding=1)
            self.out = nn.Linear(32 + n_feat, 1)

        def encode(self, x, mask):
            # x: (B, T, 6), mask: (B, T) with 1 for real words
            m = mask.unsqueeze(1)                       # (B, 1, T)
            # Zero every layer's output at padding positions, so the next conv
            # sees exactly the zero padding a lone sequence would. (Without this,
            # a clip's score depended on the other clips in its batch: found
            # 2026-09-26, see RUN_LOG.)
            h = torch.relu(self.c1(x.transpose(1, 2))) * m
            h = torch.relu(self.c2(h)) * m              # (B, 16, T)
            hmax = h.masked_fill(m == 0, float("-inf")).max(dim=2).values
            hmean = (h * m).sum(dim=2) / m.sum(dim=2).clamp(min=1)
            return torch.cat([hmax, hmean], dim=1)      # (B, 32)

        def forward(self, x, mask, f):
            return self.out(torch.cat([self.encode(x, mask), f], dim=1)).squeeze(1)

    model = SeqRouter()
    n = sum(p.numel() for p in model.parameters())
    assert n == N_PARAMS[in_ch], f"encoder has {n} parameters, expected {N_PARAMS[in_ch]}"
    if in_ch == 6:
        assert n == N_PARAMS_R3 == 1132
    return model


# ----------------------------------------------------------------------
# Scoring with a saved router bundle (D2), for replay experiments (E4, E5, traces)
# ----------------------------------------------------------------------
class RouterBundle:
    """Load domains/<corpus>/router_<name>.json (+ .pt for R3) and score clips
    exactly as in training: raw = sigmoid(z), s = isotonic(raw)."""

    def __init__(self, path):
        from pathlib import Path
        self.path = Path(path)
        self.b = json.loads(self.path.read_text())
        self.features = self.b["feature_order"]
        self._model = None
        if self.b.get("weights_file"):
            import torch
            self.channels = self.b.get("seq_channels", [0, 1, 2, 3, 4, 5])
            self._model = make_r3(len(self.channels))
            self._model.load_state_dict(torch.load(self.path.parent / self.b["weights_file"]))
            self._model.eval()

    def raw(self, F: np.ndarray, seqs: Optional[List[np.ndarray]] = None) -> np.ndarray:
        """F: (n, len(features)) in feature_order; seqs: per-clip X (n_words x 6) for R3."""
        F = np.asarray(F, dtype=np.float64)
        if self._model is None:
            Z = (F - np.array(self.b["scaler_mean"])) / np.array(self.b["scaler_scale"])
            return 1 / (1 + np.exp(-(Z @ np.array(self.b["weights"]) + self.b["bias"])))
        import torch
        f = torch.from_numpy(((F - np.array(self.b["f_mu"])) / np.array(self.b["f_sd"])).astype(np.float32))
        x_mu, x_sd = np.array(self.b["x_mu"], np.float32), np.array(self.b["x_sd"], np.float32)
        out = []
        with torch.no_grad():
            for i, x in enumerate(seqs):
                x = x[:, self.channels] if len(x) else x
                x = ((x - x_mu) / x_sd).astype(np.float32) if len(x) else np.zeros((1, len(self.channels)), np.float32)
                m = np.ones((1, len(x)), np.float32)
                z = self._model(torch.from_numpy(x[None]), torch.from_numpy(m), f[i:i + 1])
                out.append(float(torch.sigmoid(z)))
        return np.array(out)

    def calibrated(self, raw: np.ndarray) -> np.ndarray:
        return np.interp(raw, self.b["isotonic_x"], self.b["isotonic_y"])

    def tau(self, c_sf=None) -> Dict[str, float]:
        c = str(float(c_sf if c_sf is not None else self.b["default_c_sf"]))
        return self.b["tau"][c]


# ----------------------------------------------------------------------
# Thresholds
# ----------------------------------------------------------------------
TAU_GRID = np.round(np.linspace(0.0, 1.0, 101), 2)


def choose_tau(s, y, c_sf=5.0, c_fe=1.0, grid=TAU_GRID):
    """tau* = argmin c_sf * n_silent_fail + c_fe * n_false_escalation (ties -> lowest tau).
    silent failure = routed to A (s >= tau) with y_exec = 0;
    false escalation = routed to B (s < tau) with y_exec = 1."""
    s, y = np.asarray(s), np.asarray(y)
    best, best_cost = 0.0, None
    for t in grid:
        a = s >= t
        cost = c_sf * np.sum(a & (y == 0)) + c_fe * np.sum(~a & (y == 1))
        if best_cost is None or cost < best_cost:
            best, best_cost = float(t), float(cost)
    return best


def plan_tau(intents: List[str], risk: Dict[str, str], tau_by_class: Dict[str, float],
             default: float) -> float:
    """tau(plan) = max over the plan's intents of tau_risk."""
    taus = [tau_by_class.get(risk.get(i, ""), default) for i in intents if i]
    return max(taus) if taus else default


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def ece(s, y, bins=10):
    s, y = np.asarray(s, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(s, edges[1:-1], right=False), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(s[m].mean() - y[m].mean())
    return float(e)


def reliability(s, y, bins=10):
    s, y = np.asarray(s, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(s, edges[1:-1], right=False), 0, bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        rows.append({"bin": b, "lo": edges[b], "hi": edges[b + 1], "n": int(m.sum()),
                     "mean_pred": float(s[m].mean()) if m.any() else None,
                     "frac_pos": float(y[m].mean()) if m.any() else None})
    return rows


def routing_rates(s, y, tau):
    """tau: scalar or per-clip array. Rates are over the routed population."""
    s, y = np.asarray(s), np.asarray(y)
    a = s >= np.asarray(tau)
    n = len(y)
    return {"escalation_rate": float(np.mean(~a)),
            "silent_failure_rate": float(np.sum(a & (y == 0)) / n),
            "false_escalation_rate": float(np.sum(~a & (y == 1)) / n)}


def silent_at_escalation(raw, y, rate):
    """Escalate the lowest-scoring `rate` share; silent failures among the rest.
    Uses the raw score so isotonic ties do not blur the ranking."""
    raw, y = np.asarray(raw), np.asarray(y)
    n_esc = int(round(rate * len(y)))
    order = np.argsort(raw, kind="stable")
    keep = np.ones(len(y), bool)
    keep[order[:n_esc]] = False
    return float(np.sum(keep & (y == 0)) / len(y))
