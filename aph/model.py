"""Detectors and metrics.

Detectors:
  * `gbm:<family>`: LightGBM on a feature family (lex, graph, main = lex + graph);
  * `ngram`: character 3-5-grams of the domain, hashed to 2^21 dimensions, logistic loss SGD;
  * `ens`: mean of the logits of gbm:main and ngram.

Thresholds are set on held-out *training-period* benign domains, at a target false positive
rate, and then frozen: a deployed detector cannot tune its threshold on future traffic.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score

from . import lexical
from .config import CPUS

LEX = [c for c in lexical.COLUMNS if c != "tld"] + ["lex_min_edit_top", "lex_lookalike", "tld"]
GRAPH = ["graph_in", "graph_hc_pct", "graph_pr_pct", "graph_log_hosts"]
# TLD-invariant: nothing that depends on the suffix (the TLD itself, total length, label count).
LEX_NOTLD = [c for c in LEX if c not in ("tld", "lex_len", "lex_suffix_labels")]
FAMILIES = {"lex": LEX, "graph": GRAPH, "main": LEX + GRAPH, "main_notld": LEX_NOTLD + GRAPH}
# Ensembles: their component detectors (scores are averaged in logit units).
ENSEMBLES = {"ens": ["gbm:main", "ngram"], "robust": ["gbm:main_notld", "ngram_sld"]}
GBM_PARAMS = dict(n_estimators=400, learning_rate=0.08, num_leaves=63, min_child_samples=50,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  n_jobs=CPUS, verbose=-1)
_HASH = HashingVectorizer(analyzer="char", ngram_range=(3, 5), n_features=2 ** 21,
                          alternate_sign=False, norm="l2", lowercase=False)


def _sld(domains) -> list[str]:
    return [d.partition(".")[0] for d in domains]


def ngram_matrix(domains) -> sparse.csr_matrix:
    domains = ["^" + d + "$" for d in domains]
    if len(domains) < 50_000:
        return _HASH.transform(domains)
    n = CPUS
    size = -(-len(domains) // n)
    parts = Parallel(n_jobs=n)(delayed(_HASH.transform)(domains[i:i + size])
                               for i in range(0, len(domains), size))
    return sparse.vstack(parts).tocsr()


def _logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


@dataclass
class Detector:
    kind: str
    seed: int = 0
    models: dict = field(default_factory=dict)
    tld_cats: list = field(default_factory=list)

    def _X(self, df: pd.DataFrame, family: str) -> pd.DataFrame:
        X = df[FAMILIES[family]].copy()
        if "tld" in X:
            X["tld"] = lexical.encode_tld(X["tld"], self.tld_cats)
        return X

    def _parts(self) -> list[str]:
        return ENSEMBLES.get(self.kind, [self.kind])

    def fit(self, df: pd.DataFrame, y: np.ndarray, Xng=None) -> "Detector":
        """`Xng`: optional precomputed ngram_matrix(df["domain"])."""
        self.tld_cats = lexical.tld_categories(df["tld"])
        for part in self._parts():
            if part in ("ngram", "ngram_sld"):
                clf = SGDClassifier(loss="log_loss", alpha=2e-7, max_iter=8, tol=None,
                                    random_state=self.seed)
                if part == "ngram_sld":
                    X = ngram_matrix(_sld(df["domain"]))
                else:
                    X = ngram_matrix(df["domain"]) if Xng is None else Xng
                clf.fit(X, y)
                self.models[part] = clf
            else:
                fam = part.split(":")[1]
                m = lgb.LGBMClassifier(**GBM_PARAMS, random_state=self.seed)
                m.fit(self._X(df, fam), y)
                self.models[part] = m
        return self

    def score(self, df: pd.DataFrame, Xng=None) -> np.ndarray:
        """Malicious score in logit units (comparable across detector kinds only after
        thresholding)."""
        outs = []
        for part in self._parts():
            m = self.models[part]
            if part == "ngram":
                outs.append(m.decision_function(ngram_matrix(df["domain"]) if Xng is None else Xng))
            elif part == "ngram_sld":
                outs.append(m.decision_function(ngram_matrix(_sld(df["domain"]))))
            else:
                outs.append(_logit(m.predict_proba(self._X(df, part.split(":")[1]))[:, 1]))
        return np.mean(outs, axis=0)

    def part_scores(self, df: pd.DataFrame, Xng=None) -> dict[str, np.ndarray]:
        """Score of each component separately (for ensembles: also their mean)."""
        out = {}
        for part in self._parts():
            out[part] = Detector(part, self.seed, {part: self.models[part]}, self.tld_cats).score(df, Xng)
        if len(out) > 1:
            out[self.kind] = np.mean(list(out.values()), axis=0)
        return out

    def importance(self) -> pd.Series | None:
        m = next((v for k, v in self.models.items() if k.startswith("gbm:")), None)
        if m is None:
            return None
        return pd.Series(m.booster_.feature_importance("gain"), index=m.booster_.feature_name()
                         ).sort_values(ascending=False)


def threshold_at_fpr(benign_scores: np.ndarray, fpr: float) -> float:
    return float(np.quantile(benign_scores, 1 - fpr))


def recall_at_fpr(y: np.ndarray, s: np.ndarray, fpr: float) -> float:
    """Oracle: recall at the threshold that gives `fpr` on *these* benign scores."""
    return float((s[y == 1] > threshold_at_fpr(s[y == 0], fpr)).mean())


def evaluate(y: np.ndarray, s: np.ndarray, thresholds: dict[str, float]) -> dict:
    out = {"n_pos": int(y.sum()), "n_neg": int((y == 0).sum())}
    if out["n_pos"] and out["n_neg"]:
        out["auc"] = float(roc_auc_score(y, s))
        out["oracle_recall@1%"] = recall_at_fpr(y, s, 0.01)
        out["oracle_recall@0.1%"] = recall_at_fpr(y, s, 0.001)
    for name, t in thresholds.items():
        if out["n_pos"]:
            out[f"recall@{name}"] = float((s[y == 1] > t).mean())
        if out["n_neg"]:
            out[f"fpr@{name}"] = float((s[y == 0] > t).mean())
    return out


def bootstrap_ci(y: np.ndarray, flagged: np.ndarray, n: int = 200, seed: int = 0) -> tuple[float, float]:
    """95% CI of recall (fraction of positives flagged)."""
    pos = flagged[y == 1].astype(float)
    if len(pos) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = [pos[rng.integers(0, len(pos), len(pos))].mean() for _ in range(n)]
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


@dataclass
class CanonDetector:
    """Scores the worst case over a name's canonical variants (lexical.canonical_variants)
    with a base detector trained on ordinary names. Variants keep the original's graph
    features: they are views of the same domain, not other domains."""
    base_kind: str = "robust"
    seed: int = 0
    tops: list = field(default_factory=list)
    base: Detector | None = None

    @property
    def kind(self) -> str:
        return f"canon:{self.base_kind}"

    def fit(self, df: pd.DataFrame, y: np.ndarray, Xng=None) -> "CanonDetector":
        self.base = Detector(self.base_kind, self.seed).fit(df, y)
        return self

    def score(self, df: pd.DataFrame, Xng=None) -> np.ndarray:
        vocab = lexical.vocabulary()
        owner, names = [], []
        for i, d in enumerate(df["domain"].to_numpy()):
            vs = lexical.canonical_variants(d, vocab)
            owner += [i] * len(vs)
            names += vs
        owner = np.asarray(owner)
        X = lexical.features(pd.Series(names), self.tops)
        X["domain"] = names
        for c in GRAPH:
            X[c] = df[c].to_numpy()[owner]
        s = self.base.score(X)
        out = np.full(len(df), -np.inf)
        np.maximum.at(out, owner, s)
        return out


def make(kind: str, seed: int = 0, tops: list | None = None):
    if kind.startswith("canon:"):
        return CanonDetector(kind.split(":", 1)[1], seed, tops or [])
    return Detector(kind, seed)
