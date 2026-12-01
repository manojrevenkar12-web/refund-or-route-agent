"""Trains what the assistant learns from the history month handled by people: the intent model, the retriever's dense
space and the gate. History labels come from people and carry their error rate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedKFold

from ror.core import policy
from ror.core.gate import Gate, features
from ror.core.intent import IntentModel
from ror.core.retrieval import Retriever
from ror.core.schemas import SIDE_EFFECTS, Action
from ror.core.settings import articles
from ror.world.market import Contact, World


@dataclass
class Trained:
    intent_model: IntentModel
    retriever: Retriever
    gate: Gate
    outcomes: list[str]
    actions: list[Action]
    x: np.ndarray
    correct: np.ndarray          # QA-audited labels
    noisy: np.ndarray            # day-to-day labels from people


def oof_confidence(texts: list[str], labels: list[Any], seed: int) -> np.ndarray:
    conf = np.zeros(len(texts))
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    for tr, te in folds.split(texts, [str(lab) for lab in labels]):
        m = IntentModel().fit([texts[i] for i in tr], [labels[i] for i in tr])
        _, c = m.predict([texts[i] for i in te])
        conf[te] = c
    return conf


def gate_rows(world: World, contacts: list[Contact], conf: np.ndarray, pcfg: dict[str, Any], label_noise: float,
              rng: np.random.Generator) -> tuple[list[str], list[Action], np.ndarray, np.ndarray, np.ndarray]:
    outcomes, actions, xs, ys, clean = [], [], [], [], []
    for c, ic in zip(contacts, conf, strict=True):
        if c.primary is None:
            continue
        dec = policy.evaluate(c.truth.intent, c.primary, c.day, pcfg)
        if dec.action not in SIDE_EFFECTS:
            continue
        quality = None
        if dec.needs_evidence:
            if not c.truth.gives_photo:
                continue
            quality = c.truth.photo_quality
        x = features(dec, c.primary, c.member, world.carrier_stats(c.primary.carrier, int(c.day)), world.sellers[c.primary.seller_id], float(ic),
                     quality, c.day, policy.business_days_between(c.primary.created_day, c.day))
        y = c.truth.correct == dec.action
        clean.append(y)
        if rng.random() < label_noise:
            y = not y
        outcomes.append(dec.outcome)
        actions.append(dec.action)
        xs.append(x)
        ys.append(y)
    return outcomes, actions, np.array(xs), np.array(ys, dtype=bool), np.array(clean, dtype=bool)


def train(world: World, pcfg: dict[str, Any]) -> Trained:
    hist = world.history
    texts, labels = [c.text for c in hist], [c.truth.intent for c in hist]
    conf = oof_confidence(texts, labels, world.seed)
    im = IntentModel().fit(texts, labels)
    retriever = Retriever(articles(), pcfg["retrieval"]).fit(texts, labels)
    rng = np.random.default_rng([world.seed, 7])
    outcomes, actions, x, y, audited = gate_rows(world, hist, conf, pcfg, world.cfg["human"]["label_noise"], rng)
    gate = Gate(pcfg["gate"], "ltt").fit(outcomes, actions, x, y, seed=world.seed, audited=audited)
    return Trained(im, retriever, gate, outcomes, actions, x, audited, y)
