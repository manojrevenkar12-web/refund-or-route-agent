"""Intent understanding for noisy messages in seven languages.

`IntentModel` is character n-gram TF-IDF with a multinomial logistic regression. Character n-grams survive typos,
missing accents and mixed-language messages, and the model is cheap enough to run on every turn. `KeywordIntent` is
the hand-kept English keyword list many support teams start from; the lab measures both per language."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from ror.core.schemas import Intent
from ror.core.text import normalise


class IntentModel:
    def __init__(self, c: float = 6.0) -> None:
        self.features = FeatureUnion([
            ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=60000)),
            ("words", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ])
        self.clf = LogisticRegression(C=c, max_iter=2000)
        self.labels: list[Intent] = []

    def fit(self, texts: Sequence[str], labels: Sequence[Intent]) -> IntentModel:
        x = self.features.fit_transform([normalise(t) for t in texts])
        self.clf.fit(x, [str(lab) for lab in labels])
        self.labels = [Intent(c) for c in self.clf.classes_]
        return self

    def predict(self, texts: Sequence[str]) -> tuple[list[Intent], np.ndarray]:
        proba = self.clf.predict_proba(self.features.transform([normalise(t) for t in texts]))
        best = proba.argmax(axis=1)
        return [self.labels[i] for i in best], proba.max(axis=1)


_KEYWORDS: list[tuple[Intent, tuple[str, ...]]] = [
    (Intent.HUMAN, ("human", "agent", "real person", "speak to")),
    (Intent.CANCEL_ORDER, ("cancel",)),
    (Intent.DAMAGED, ("damaged", "broken", "torn", "ripped")),
    (Intent.NOT_AS_DESCRIBED, ("not as described", "different", "fake", "wrong item", "stain")),
    (Intent.SELLER_NOT_SHIPPED, ("not shipped", "hasn't shipped", "hasnt shipped", "didn't send", "not sent")),
    (Intent.REFUND_STATUS, ("refund",)),
    (Intent.PENDING_BALANCE, ("pending", "balance", "payout", "my money")),
    (Intent.NOT_RECEIVED, ("not received", "never arrived", "didn't receive", "didnt receive", "says delivered", "lost")),
    (Intent.WHERE_IS_ORDER, ("where", "tracking", "track", "parcel", "package")),
]


class KeywordIntent:
    """The status quo: an English keyword list, first match wins, confidence 1 when anything matches."""

    def predict(self, texts: Sequence[str]) -> tuple[list[Intent], np.ndarray]:
        out, conf = [], []
        for t in texts:
            n = normalise(t)
            hit = next((i for i, words in _KEYWORDS if any(w in n for w in words)), None)
            out.append(hit or Intent.OTHER)
            conf.append(1.0 if hit else 0.0)
        return out, np.array(conf)
