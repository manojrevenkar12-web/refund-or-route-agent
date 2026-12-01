"""The act-or-hand-off gate.

For every side-effect the policy allows, a model estimates the probability that acting is the right outcome (the
parcel is really lost, the claim is honest, the seller has really not shipped). The threshold is not a guess: it is
chosen with Learn then Test (Angelopoulos, Bates, Candès, Jordan and Lei, 2021) so that, with probability at least
1 - delta, the share of eligible contacts where the bot acts and is wrong stays at or below alpha.

Risk R(lambda) = P(score >= lambda and acting is wrong) is non-increasing in lambda, so thresholds are tested in fixed
sequence from strict to loose; each null "R(lambda) > alpha" is rejected with an exact binomial tail p-value, and the
loosest threshold rejected before the first failure is used. No multiple-testing correction is needed."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from math import log1p
from typing import Any

import numpy as np
from scipy.stats import binom
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from ror.core.schemas import Action, CarrierStats, Decision, GateDecision, Member, Order, SellerStats

FEATURES = (
    "intent_conf", "log_value", "log_account_age", "claims_90d", "upheld_rate", "seller_dispute_rate",
    "evidence", "evidence_quality", "locker", "door", "silent_days", "carrier_lost_rate", "silent_x_lost_rate",
    "carrier_misdelivery", "carrier_stale_z", "business_days_since_purchase", "has_scan", "label_printed",
)


def features(decision: Decision, order: Order, member: Member, carrier: CarrierStats, seller: SellerStats,
             intent_conf: float, evidence_quality: float | None, now: float, business_days: int) -> np.ndarray:
    last, delivered = order.last_scan, order.delivered_scan
    in_transit = bool(last and not delivered)
    silent = (now - last.day) if in_transit and last else 0.0
    z = (carrier.stale_share_today - carrier.stale_share_baseline) / max(carrier.stale_share_sd, 1e-3) if in_transit else 0.0
    return np.array([
        intent_conf, log1p(order.item_value_eur), log1p(member.account_age_days), member.claims_90d,
        (member.claims_upheld_90d + 1) / (member.claims_90d + 2), seller.dispute_rate,
        float(evidence_quality is not None), evidence_quality or 0.0,
        float(bool(delivered and delivered.code == "delivered_locker")), float(bool(delivered and delivered.code == "delivered_door")),
        silent, carrier.lost_given_silent, silent * carrier.lost_given_silent, carrier.misdelivery_rate, z,
        float(business_days), float(last is not None), float(order.label_printed),
    ])


def ltt_threshold(p: np.ndarray, correct: np.ndarray, alpha: float, delta: float, grid: int) -> float:
    """Loosest threshold whose risk is certified <= alpha at level delta. Returns > 1 (never act) if none is."""
    n, lam = len(p), 1.01
    if n == 0:
        return lam
    for t in np.linspace(1.0, 0.0, grid + 1):
        k = int(((p >= t) & ~correct).sum())
        if binom.cdf(k, n, alpha) <= delta:
            lam = float(t)
        else:
            break
    return lam


def plugin_threshold(p: np.ndarray, correct: np.ndarray, alpha: float, grid: int) -> float:
    """Loosest threshold whose empirical risk is <= alpha. What most teams do; no guarantee."""
    lam = 1.01
    for t in np.linspace(1.0, 0.0, grid + 1):
        if ((p >= t) & ~correct).mean() <= alpha:
            lam = float(t)
        else:
            break
    return lam


@dataclass
class OutcomeModel:
    outcome: str
    action: Action
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    iso_x: np.ndarray
    iso_y: np.ndarray
    thresholds: dict[str, float] = field(default_factory=dict)
    stats: dict[str, float] = field(default_factory=dict)
    cal_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))

    def raw(self, x: np.ndarray) -> np.ndarray:
        z = ((np.atleast_2d(x) - self.mean) / self.scale) @ self.coef + self.intercept
        return np.asarray(1.0 / (1.0 + np.exp(-z)), dtype=float)

    def prob(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(np.interp(self.raw(x), self.iso_x, self.iso_y), dtype=float)


class Gate:
    """mode: "ltt" (certified), "plugin" (empirical threshold), "naive" (raw score >= 0.5), "off" (always act)."""

    def __init__(self, cfg: dict[str, Any], mode: str = "ltt") -> None:
        self.cfg, self.mode = cfg, mode
        self.models: dict[str, OutcomeModel] = {}

    def fit(self, outcomes: Sequence[str], actions: Sequence[Action], x: np.ndarray, correct: np.ndarray, seed: int = 0,
            audited: np.ndarray | None = None) -> Gate:
        """`correct` are labels from day-to-day handling (noisy). `audited` are QA-reviewed labels for the same rows;
        when given, calibration and the threshold use them, because a risk guarantee is only as good as its labels."""
        rng = np.random.default_rng(seed)
        clean = correct if audited is None else audited
        outcomes_arr = np.asarray(outcomes)
        for oc in sorted(set(outcomes)):
            idx = np.flatnonzero(outcomes_arr == oc)
            rng.shuffle(idx)
            n_cal = int(len(idx) * self.cfg["calibration_share"])
            cal, tr = idx[:n_cal], idx[n_cal:]
            xt, yt = x[tr], correct[tr]
            mean, scale = xt.mean(0), xt.std(0) + 1e-6
            if len(set(yt)) < 2:
                coef, icpt = np.zeros(x.shape[1]), (8.0 if yt.all() else -8.0)
            else:
                lr = LogisticRegression(C=1.0, max_iter=2000).fit((xt - mean) / scale, yt)
                coef, icpt = lr.coef_.ravel(), float(lr.intercept_[0])
            action = actions[idx[0]]
            m = OutcomeModel(oc, action, mean, scale, coef, icpt, np.array([0.0, 1.0]), np.array([0.0, 1.0]))
            m.cal_idx = cal
            raw_cal = m.raw(x[cal])
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw_cal, clean[cal])
            m.iso_x, m.iso_y = iso.X_thresholds_, iso.y_thresholds_
            p_cal, y_cal = m.prob(x[cal]), clean[cal].astype(bool)
            alpha = self.cfg["alpha"][str(action)]
            m.thresholds = {
                "ltt": ltt_threshold(p_cal, y_cal, alpha, self.cfg["delta"], self.cfg["grid"]),
                "plugin": plugin_threshold(p_cal, y_cal, alpha, self.cfg["grid"]),
            }
            m.stats = {
                "n_train": float(len(tr)), "n_cal": float(len(cal)), "base_correct": float(y_cal.mean()) if len(cal) else 0.0,
                "auc": float(roc_auc_score(y_cal, p_cal)) if 0 < y_cal.sum() < len(y_cal) else float("nan"),
                "auto_share_cal": float((p_cal >= m.thresholds["ltt"]).mean()) if len(cal) else 0.0,
            }
            self.models[oc] = m
        return self

    def with_mode(self, mode: str) -> Gate:
        g = Gate(self.cfg, mode)
        g.models = self.models
        return g

    def decide(self, decision: Decision, x: np.ndarray, paused: bool = False) -> GateDecision:
        m = self.models.get(decision.outcome)
        if m is None:
            return GateDecision(action=decision.action, p_correct=0.0, threshold=1.01, act=False, reason="no_model")
        p = float(m.prob(x)[0])
        if self.mode == "off":
            return GateDecision(action=decision.action, p_correct=p, threshold=0.0, act=True, reason="gate_off")
        if paused:
            return GateDecision(action=decision.action, p_correct=p, threshold=1.01, act=False, reason="carrier_drift")
        if self.mode == "naive":
            raw = float(m.raw(x)[0])
            return GateDecision(action=decision.action, p_correct=raw, threshold=0.5, act=raw >= 0.5, reason="naive")
        t = m.thresholds[self.mode]
        return GateDecision(action=decision.action, p_correct=p, threshold=t, act=p >= t, reason="certified" if p >= t else "below_threshold")
