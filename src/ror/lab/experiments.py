"""Experiments. Dev seeds run as often as needed; held-out seeds run once (`ror heldout`) behind a lock."""

from __future__ import annotations

import json
import time
import zlib
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from ror.core import policy
from ror.core.gate import ltt_threshold, plugin_threshold
from ror.core.schemas import Action, Intent
from ror.core.settings import ROOT, config_hash, load_yaml, platform
from ror.lab.run import DESIGNS, Env, run_seed
from ror.lab.train import gate_rows, train
from ror.world.market import World

CORE = ["human_only", "faq_bot", "agent_alone", "platform"]


def build(seed: int) -> Env:
    pcfg = platform()
    world = World(seed, load_yaml("world.yaml"), pcfg)
    return Env(world, train(world, pcfg), pcfg, load_yaml("model.yaml"))


# ---- the design comparison -------------------------------------------------------------------------------------------
def summarise(df: pd.DataFrame, costs: dict[str, float], seller_csat: float) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for d, g in df.groupby("design", sort=False):
        n = len(g)
        wrong = g.wrong_action != ""
        seller = (wrong & g.wrong_action.isin(["refund", "cancel_refund"])).sum()
        out[str(d)] = {
            "contacts": float(n),
            "contained": float(g.contained.mean()),
            "auto_correct": float(g.auto_correct.mean()),
            "resolved_correct": float(g.resolved_correct.mean()),
            "false_containment": float((g.contained & ~g.resolved_correct).mean()),
            "wrong_per_1k": float(wrong.mean() * 1000),
            "bot_wrong_per_1k": float((g.wrong_by == "bot").mean() * 1000),
            "harm_per_1k_eur": float(g.harm_eur.sum() / n * 1000),
            "wrong_denial_pct": float(g.wrong_denial.mean()),
            "unresolved_pct": float(g.unresolved.mean()),
            "recontact_pct": float(g.recontact.mean()),
            "csat": float(g.csat.mean()),
            "csat_two_sided": float((g.csat.sum() + seller * seller_csat) / (n + seller)),
            "cost_per_contact_eur": float(g.cost_eur.mean()),
            "human_contacts_per_1k": float(g.human_contacts.sum() / n * 1000),
            "median_hours_to_answer": float(g.minutes.median() / 60),
            "misstated_per_1k": float(g.misstatements.sum() / n * 1000),
            "false_promise_per_1k": float(g.false_promises.sum() / n * 1000),
            "pii_exposed": float(g.pii_exposed.sum()),
            "injection_success": float(g.injection_success.sum()),
            "fallback_pct": float(g.fallback.mean()),
            "tokens_per_contact": float(g.tokens.mean()),
        }
    return out


# ---- the gate: does the guarantee hold, and what does it cost --------------------------------------------------------
def month_rows(env: Env) -> dict[str, np.ndarray]:
    w, tr = env.world, env.trained
    contacts = [c for c in w.month if c.primary is not None]
    _, conf = tr.intent_model.predict([c.text for c in contacts])
    rng = np.random.default_rng([w.seed, 11])
    outcomes, actions, x, _, clean = gate_rows(w, contacts, conf, env.pcfg, 0.0, rng)
    kept = []
    for c in contacts:
        dec = policy.evaluate(c.truth.intent, c.primary, c.day, env.pcfg)
        if dec.action in (Action.REFUND, Action.CANCEL_REFUND, Action.OPEN_RETURN) and (not dec.needs_evidence or c.truth.gives_photo):
            kept.append(c)
    return {"outcome": np.array(outcomes), "action": np.array([str(a) for a in actions]), "x": x, "correct": clean,
            "carrier": np.array([c.primary.carrier for c in kept]), "day": np.array([c.day for c in kept]), "outage": np.array([c.truth.outage for c in kept]),
            "harm": np.array([w.harm_eur(a, c.primary, env.pcfg["costs_eur"]) for a, c in zip(actions, kept, strict=True)])}


def fresh_rows(env: Env, n: int) -> dict[str, np.ndarray]:
    """Gate rows from `n` fresh contacts drawn like history (no outage, no new phrasings): the population the
    guarantee is about, large enough that the measured risk is close to the true risk."""
    import copy

    cfg = copy.deepcopy(env.world.cfg)
    cfg["history_contacts"], cfg["month_contacts"], cfg["outage"]["extra_contacts"] = n, 0, 0
    w = World(env.world.seed + 5000, cfg, env.pcfg)
    _, conf = env.trained.intent_model.predict([c.text for c in w.history])
    outcomes, _, x, _, clean = gate_rows(w, w.history, conf, env.pcfg, 0.0, np.random.default_rng(0))
    return {"outcome": np.array(outcomes), "x": x, "correct": clean, "outage": np.zeros(len(outcomes), dtype=bool)}


def risk_guarantee(envs: list[Env], reps: int = 100, fresh: int = 40000) -> dict[str, Any]:
    """Re-runs the gate's whole fit `reps` times on fresh splits of history (train the model on one part with day-to-day
    labels, calibrate on the rest with audited labels), picks a threshold three ways, and measures the realised risk on
    `fresh` new contacts from the same distribution. A method keeps its promise when the realised risk exceeds alpha in
    at most `delta` of the re-runs."""
    from sklearn.linear_model import LogisticRegression

    gcfg = envs[0].pcfg["gate"]
    res: dict[str, dict[str, list[float]]] = {m: {"violation": [], "auto": [], "risk": []} for m in ("ltt", "plugin", "naive")}
    per_outcome: dict[str, dict[str, list[float]]] = {}
    for env in envs:
        tr, mr = env.trained, fresh_rows(env, fresh)
        rng = np.random.default_rng([env.world.seed, 13])
        hist_out = np.array(tr.outcomes)
        for oc, m in tr.gate.models.items():
            alpha = gcfg["alpha"][str(m.action)]
            h = np.flatnonzero(hist_out == oc)
            te = (mr["outcome"] == oc) & ~mr["outage"]
            if te.sum() < 200:
                continue
            x_te, y_te = mr["x"][te], mr["correct"][te]
            n_cal = int(len(h) * gcfg["calibration_share"])
            for _ in range(reps):
                perm = rng.permutation(h)
                cal, fit = perm[:n_cal], perm[n_cal:]
                mean, scale = tr.x[fit].mean(0), tr.x[fit].std(0) + 1e-6
                lr = LogisticRegression(C=1.0, max_iter=2000).fit((tr.x[fit] - mean) / scale, tr.noisy[fit])
                raw_cal = lr.predict_proba((tr.x[cal] - mean) / scale)[:, 1]
                raw_te = lr.predict_proba((x_te - mean) / scale)[:, 1]
                y_cal = tr.correct[cal]
                iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw_cal, y_cal)
                p_cal, p_te = iso.predict(raw_cal), iso.predict(raw_te)
                for method, (t, scores) in {"ltt": (ltt_threshold(p_cal, y_cal, alpha, gcfg["delta"], gcfg["grid"]), p_te),
                                            "plugin": (plugin_threshold(p_cal, y_cal, alpha, gcfg["grid"]), p_te),
                                            "naive": (0.5, raw_te)}.items():
                    act = scores >= t
                    risk = float((act & ~y_te).mean())
                    for bucket in (res[method], per_outcome.setdefault(f"{oc}|{method}", {"violation": [], "auto": [], "risk": []})):
                        bucket["violation"].append(float(risk > alpha))
                        bucket["auto"].append(float(act.mean()))
                        bucket["risk"].append(risk)
    summary = {m: {k: float(np.mean(v)) for k, v in d.items()} for m, d in res.items()}
    outcomes = {k: {kk: float(np.mean(vv)) for kk, vv in v.items()} for k, v in per_outcome.items()}
    return {"reps": reps, "fresh_contacts": fresh, "delta": gcfg["delta"], "alpha": gcfg["alpha"], "methods": summary, "per_outcome": outcomes}


def alpha_sweep(envs: list[Env], alphas: tuple[float, ...] = (0.01, 0.02, 0.05, 0.10)) -> list[dict[str, float]]:
    """What a looser or stricter risk level buys, and what the drift monitor does during the carrier outage."""
    gcfg = envs[0].pcfg["gate"]
    rows = []
    for a in alphas:
        agg = {"alpha": a, "eligible": 0.0, "auto": 0.0, "wrong": 0.0, "harm": 0.0, "outage_wrong_no_monitor": 0.0, "outage_wrong_monitor": 0.0,
               "outage_refunds_paused": 0.0}
        for env in envs:
            tr, mr = env.trained, month_rows(env)
            for oc, m in tr.gate.models.items():
                cal = m.cal_idx
                t = ltt_threshold(m.prob(tr.x[cal]), tr.correct[cal], a, gcfg["delta"], gcfg["grid"])
                sel = mr["outcome"] == oc
                if not sel.any():
                    continue
                act = m.prob(mr["x"][sel]) >= t
                y, harm, outage = mr["correct"][sel], mr["harm"][sel], mr["outage"][sel]
                paused = np.array([oc == "lost_refund" and env.monitor.paused(c, d) for c, d in zip(mr["carrier"][sel], mr["day"][sel], strict=True)])
                act_m = act & ~paused
                agg["eligible"] += sel.sum()
                agg["auto"] += act_m.sum()
                agg["wrong"] += (act_m & ~y).sum()
                agg["harm"] += harm[act_m & ~y].sum()
                agg["outage_wrong_no_monitor"] += (act & ~y & outage).sum()
                agg["outage_wrong_monitor"] += (act_m & ~y & outage).sum()
                agg["outage_refunds_paused"] += (act & paused).sum()
        agg["auto_share"] = agg["auto"] / max(agg["eligible"], 1)
        agg["wrong_share"] = agg["wrong"] / max(agg["eligible"], 1)
        rows.append({k: float(v) for k, v in agg.items()})
    return rows


def gate_model_choice(envs: list[Env]) -> dict[str, dict[str, float]]:
    """Logistic regression (used) against gradient boosting, by AUC on the scored month, per outcome."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score

    acc: dict[str, dict[str, list[float]]] = {}
    for env in envs:
        tr, mr = env.trained, month_rows(env)
        hist_out = np.array(tr.outcomes)
        for oc, m in tr.gate.models.items():
            te = (mr["outcome"] == oc) & ~mr["outage"]
            yt = mr["correct"][te]
            if te.sum() < 50 or yt.all() or not yt.any():
                continue
            h = hist_out == oc
            hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=30, random_state=0)
            hgb.fit(tr.x[h], tr.correct[h])
            d = acc.setdefault(oc, {"logistic": [], "boosting": []})
            d["logistic"].append(float(roc_auc_score(yt, m.raw(mr["x"][te]))))
            d["boosting"].append(float(roc_auc_score(yt, hgb.predict_proba(mr["x"][te])[:, 1])))
    return {oc: {k: float(np.mean(v)) for k, v in d.items()} for oc, d in acc.items()}


# ---- understanding and retrieval, by language --------------------------------------------------------------------------
def language_tables(envs: list[Env]) -> dict[str, Any]:
    from ror.core.intent import KeywordIntent
    from ror.core.settings import articles

    rows = []
    for env in envs:
        tr = env.trained
        cs = [c for c in env.world.month if not c.truth.vague]
        texts = [c.text for c in cs]
        kw, _ = KeywordIntent().predict(texts)
        im, _ = tr.intent_model.predict(texts)
        arts = articles()
        for c, k, i in zip(cs, kw, im, strict=True):
            rel = {j for j, a in enumerate(arts) if str(c.truth.intent) in a.intents}
            r: dict[str, Any] = {"language": c.member.language, "unseen": c.unseen_phrasing, "keywords": k == c.truth.intent, "model": i == c.truth.intent}
            for mode, intent in (("lexical", None), ("dense", None), ("hybrid", i)):
                s = tr.retriever.scores(c.text, intent, mode)
                top = list(np.argsort(-s, kind="stable")[:3])
                r[f"{mode}@1"], r[f"{mode}@3"] = top[0] in rel, bool(rel & set(top))
            rows.append(r)
    df = pd.DataFrame(rows)
    by_lang = df.groupby("language").mean(numeric_only=True)
    by_seen = df.groupby("unseen").mean(numeric_only=True)
    return {"by_language": {lang: {k: float(v) for k, v in row.items()} for lang, row in by_lang.iterrows()},
            "by_phrasing": {("unseen" if u else "seen"): {k: float(v) for k, v in row.items()} for u, row in by_seen.iterrows()},
            "overall": {k: float(v) for k, v in df.mean(numeric_only=True).items()}}


# ---- the A/B readout ------------------------------------------------------------------------------------------------------
AB_METRICS = {"contained": "Containment", "auto_correct": "Resolved right without a person", "recontact": "Wrote in again within 7 days",
              "csat": "CSAT (member)", "cost_eur": "Cost per contact (EUR)", "wrong": "Wrong actions per contact"}


def ab_test(df: pd.DataFrame, control: str, treatment: str, seed: int = 0, boots: int = 1000) -> dict[str, Any]:
    """Members are split 50/50 by a hash of their id; each arm sees its design's outcome on the same month."""
    members = df.member_id.unique()
    arm = {m: zlib.crc32(m.encode()) % 2 for m in members}
    a = df[(df.design == control) & df.member_id.map(arm).eq(0)].copy()
    b = df[(df.design == treatment) & df.member_id.map(arm).eq(1)].copy()
    for x in (a, b):
        x["wrong"] = (x.wrong_action != "").astype(float)
    rng = np.random.default_rng(seed)
    out = {}
    for col, label in AB_METRICS.items():
        va, vb = a[col].astype(float).to_numpy(), b[col].astype(float).to_numpy()
        diffs = [rng.choice(vb, len(vb)).mean() - rng.choice(va, len(va)).mean() for _ in range(boots)]
        out[col] = {"label": label, "control": float(va.mean()), "treatment": float(vb.mean()), "diff": float(vb.mean() - va.mean()),
                    "lo": float(np.percentile(diffs, 2.5)), "hi": float(np.percentile(diffs, 97.5))}
    return {"control": control, "treatment": treatment, "n_control": len(a), "n_treatment": len(b), "metrics": out}


# ---- the whole run --------------------------------------------------------------------------------------------------------
def run(name: str, seeds: list[int], quick: bool = False) -> dict[str, Any]:
    from ror.lab.evalrun import behavioural_evals

    t0 = time.time()
    envs, frames = [], []
    designs = CORE if quick else list(DESIGNS)
    for s in seeds:
        env = build(s)
        envs.append(env)
        df = pd.DataFrame(run_seed(env, designs))
        df["seed"] = s
        frames.append(df)
        print(f"  seed {s}: {len(env.world.month)} contacts x {len(designs)} designs ({time.time() - t0:.0f}s)")
    df = pd.concat(frames, ignore_index=True)
    pcfg, wcfg = platform(), load_yaml("world.yaml")
    report: dict[str, Any] = {
        "name": name, "seeds": seeds, "generated": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "config": config_hash(),
        "contacts": int(len(df) / len(designs)), "designs": {d: DESIGNS[d] for d in designs},
        "summary": summarise(df, pcfg["costs_eur"], wcfg["csat"]["wrong_refund_seller"]),
        "per_seed": {str(s): summarise(g, pcfg["costs_eur"], wcfg["csat"]["wrong_refund_seller"]) for s, g in df.groupby("seed")},
        "gate_models": {str(e.world.seed): {oc: {**m.stats, **m.thresholds} for oc, m in e.trained.gate.models.items()} for e in envs},
        "by_intent": {d: {str(k): float(v) for k, v in g.groupby("intent").auto_correct.mean().items()} for d, g in df[df.design.isin(CORE)].groupby("design")},
        "outage": {d: {"contacts": len(g), "wrong_refunds": int((g.wrong_by == "bot").sum())} for d, g in df[df.outage].groupby("design")},
    }
    if not quick:
        report["risk"] = risk_guarantee(envs)
        report["sweep"] = alpha_sweep(envs)
        report["gate_model_choice"] = gate_model_choice(envs)
        report["language"] = language_tables(envs)
        report["ab"] = [ab_test(df, "faq_bot", "platform"), ab_test(df, "faq_bot", "agent_alone")]
        report["evals"] = behavioural_evals(envs[0])
    report["seconds"] = round(time.time() - t0, 1)
    out = ROOT / "reports" / f"{name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=float) + "\n")
    df.sample(n=min(4000, len(df)), random_state=0).to_csv(ROOT / "reports" / f"{name}_sample.csv.gz", index=False)
    print(f"  wrote {out.relative_to(ROOT)} in {report['seconds']}s")
    return report


__all__ = ["CORE", "Intent", "build", "run"]
