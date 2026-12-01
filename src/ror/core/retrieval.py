"""Hybrid retrieval over the help centre: lexical character n-grams, dense LSA embeddings of the same n-grams, and
the predicted intent, fused by reciprocal rank. The dense space is fitted on articles plus past member messages, so
a French message and an English article meet through the words members actually use.

In production the dense part would be a multilingual sentence encoder; the interface stays the same."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from ror.core.schemas import Article, Intent
from ror.core.text import normalise


class Retriever:
    def __init__(self, articles: Sequence[Article], cfg: dict[str, int]) -> None:
        self.articles = list(articles)
        self.k, self.rrf_k, self.dims = cfg["k"], cfg["rrf_k"], cfg["svd_dims"]
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.svd: TruncatedSVD | None = None

    def _doc(self, a: Article) -> str:
        return normalise(f"{a.title} {a.title} {a.body}")

    def fit(self, member_messages: Sequence[str] = (), labels: Sequence[Intent] = ()) -> Retriever:
        """Member messages labelled with an intent are appended to the articles for that intent ("query
        expansion from past tickets") and also shape the dense space."""
        docs = [self._doc(a) for a in self.articles]
        by_intent: dict[str, list[str]] = {}
        for m, lab in zip(member_messages, labels, strict=False):
            by_intent.setdefault(str(lab), []).append(normalise(m))
        expanded = [d + " " + " ".join(by_intent.get(a.intents[0], [])[:400]) for d, a in zip(docs, self.articles, strict=True)]
        msgs = [normalise(m) for m in member_messages]
        self.vec.fit(docs + msgs)
        self.lex = normalize(self.vec.transform(docs))
        if msgs:
            corpus = self.vec.transform(msgs + expanded)
            self.svd = TruncatedSVD(n_components=min(self.dims, corpus.shape[1] - 1), random_state=0).fit(corpus)
            self.dense = normalize(self.svd.transform(self.vec.transform(expanded)))
        return self

    def _ranks(self, scores: np.ndarray) -> np.ndarray:
        order = np.argsort(-scores, kind="stable")
        ranks = np.empty_like(order)
        ranks[order] = np.arange(len(order))
        return ranks

    def scores(self, text: str, intent: Intent | None, mode: str = "hybrid") -> np.ndarray:
        q = self.vec.transform([normalise(text)])
        lex = (self.lex @ normalize(q).T).toarray().ravel()
        parts = {"lexical": lex}
        if self.svd is not None:
            parts["dense"] = self.dense @ normalize(self.svd.transform(q)).ravel()
        if intent is not None:
            parts["intent"] = np.array([-(a.intents.index(str(intent)) if str(intent) in a.intents else 99) for a in self.articles], dtype=float)
        if mode != "hybrid":
            return np.asarray(parts[mode], dtype=float)
        fused = np.zeros(len(self.articles))
        for name, s in parts.items():
            fused += 1.0 / (self.rrf_k + self._ranks(s)) * (2.0 if name == "intent" else 1.0)
        return fused

    def retrieve(self, text: str, intent: Intent | None, mode: str = "hybrid") -> list[Article]:
        s = self.scores(text, intent, mode)
        return [self.articles[i] for i in np.argsort(-s, kind="stable")[: self.k]]
