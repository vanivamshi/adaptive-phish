"""Real attacker adaptation: how detectors decay over 2022-2026, and what retraining buys.

Malicious = CERT Polska (exact block dates). Benign = Tranco + long tail, with reference
months drawn from the same distribution, so each month has its own benign test set.

Regimes (each trains a fresh set of detectors on its window):
  * frozen      : trained once on 2020-03..2021-12, never updated;
  * yearly      : retrained every January on all earlier months (expanding window);
  * monthly_12m : retrained every month on the previous 12 months (sliding window).
Each training set is capped (random sample) at MAX_POS malicious and MAX_NEG benign rows.

Thresholds: 10% of the training window's benign domains are held out; each detector's
alert threshold is set there at 1% and 0.1% FPR and frozen for the test month. Reported per
test month: recall and realised FPR at those thresholds, plus AUC and the oracle recall
(threshold re-tuned on the test month's own benign, which no deployment can do).

Also: cross-source transfer (CERT Polska <-> Phishing.Database) and feature drift by year.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import model
from .config import RESULTS, SEED
from .features import load

COMPONENTS = ["gbm:lex", "gbm:graph", "gbm:main", "ngram", "gbm:main_notld", "ngram_sld"]
DETECTORS = COMPONENTS + ["ens", "robust"]
MAX_POS, MAX_NEG = 200_000, 400_000
FPRS = {"1%": 0.01, "0.1%": 0.001}
FIRST_EVAL = "2022-01"


def train_set(df: pd.DataFrame, months, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(training rows, held-out benign for thresholds) from the given months."""
    win = df[df["month"].isin(set(months))]
    pos = win[win["label"] == 1]
    neg = win[win["label"] == 0]
    val_mask = rng.random(len(neg)) < 0.1
    val, neg = neg[val_mask], neg[~val_mask]
    if len(pos) > MAX_POS:
        pos = pos.sample(MAX_POS, random_state=int(rng.integers(1 << 31)))
    if len(neg) > MAX_NEG:
        neg = neg.sample(MAX_NEG, random_state=int(rng.integers(1 << 31)))
    return pd.concat([pos, neg]), val


def fit_all(train: pd.DataFrame, Xng_all, seed: int = SEED) -> dict[str, model.Detector]:
    y = train["label"].to_numpy()
    Xtr = Xng_all[train["row"].to_numpy()]
    return {c: model.Detector(c, seed).fit(train, y, Xtr if c == "ngram" else None) for c in COMPONENTS}


def score_all(dets: dict[str, model.Detector], df: pd.DataFrame, Xng_all) -> dict[str, np.ndarray]:
    X = Xng_all[df["row"].to_numpy()]
    s = {c: d.score(df, X if c == "ngram" else None) for c, d in dets.items()}
    for name, parts in model.ENSEMBLES.items():
        s[name] = np.mean([s[p] for p in parts], axis=0)
    return s


def thresholds(val_scores: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    return {d: {k: model.threshold_at_fpr(v, f) for k, f in FPRS.items()} for d, v in val_scores.items()}


def schedule(months: list[str], regime: str) -> list[tuple[list[str], list[str]]]:
    """[(training months, test months)] for a regime."""
    hist = [m for m in months if m < FIRST_EVAL]
    evalm = [m for m in months if m >= FIRST_EVAL]
    if regime == "frozen":
        return [(hist, evalm)]
    if regime == "yearly":
        years = sorted({m[:4] for m in evalm})
        return [([m for m in months if m < f"{y}-01"], [m for m in evalm if m.startswith(y)]) for y in years]
    if regime == "monthly_12m":
        out = []
        for m in evalm:
            p = pd.Period(m, "M")
            win = [str(p - k) for k in range(12, 0, -1)]
            out.append(([w for w in win if w in months], [m]))
        return out
    raise ValueError(regime)


def run_regime(df: pd.DataFrame, Xng_all, regime: str, seed: int = SEED) -> list[dict]:
    rng = np.random.default_rng(seed)
    months = sorted(df.loc[df["label"] == 1, "month"].unique())
    rows = []
    for train_months, test_months in schedule(months, regime):
        t0 = time.time()
        train, val = train_set(df, train_months, rng)
        dets = fit_all(train, Xng_all, seed)
        thr = thresholds(score_all(dets, val, Xng_all))
        test = df[df["month"].isin(set(test_months))]
        scores = score_all(dets, test, Xng_all)
        y = test["label"].to_numpy()
        src = test["source"].to_numpy()
        tlds_seen = set(train.loc[train["label"] == 1, "tld"].value_counts().loc[lambda s: s >= 20].index)
        for m in test_months:
            mm = (test["month"] == m).to_numpy()
            novel = float((~test.loc[mm & (y == 1), "tld"].isin(tlds_seen)).mean()) if (mm & (y == 1)).any() else np.nan
            for d, s in scores.items():
                r = {"regime": regime, "detector": d, "month": m, "train_end": max(train_months),
                     "model_age": (pd.Period(m, "M") - pd.Period(max(train_months), "M")).n,
                     "n_train": len(train), "novel_tld_share": novel,
                     **model.evaluate(y[mm], s[mm], thr[d])}
                for b in ("tranco", "longtail"):
                    bm = mm & (src == b)
                    for k, t in thr[d].items():
                        r[f"fpr_{b}@{k}"] = float((s[bm] > t).mean())
                rows.append(r)
        print(f"  {regime}: train {train_months[0]}..{train_months[-1]} ({len(train):,}) "
              f"-> {test_months[0]}..{test_months[-1]} in {time.time() - t0:.0f}s", flush=True)
    return rows


def cross_source(df: pd.DataFrame, Xng_all, seed: int = SEED) -> list[dict]:
    """Train on one malicious feed, test on held-out domains of both feeds (same benign)."""
    rng = np.random.default_rng(seed)
    win = [str(pd.Period("2025-07", "M") + k) for k in range(12)]  # 2025-07..2026-06
    test_m = [str(pd.Period("2026-07", "M") + k) for k in range(6)]  # 2026-07..2026-12
    pdb = df[df["source"] == "pdb"]
    pdb_test_mask = rng.random(len(pdb)) < 0.3
    pdb_test, pdb_train = pdb[pdb_test_mask], pdb[~pdb_test_mask]
    certpl = df[df["source"] == "certpl"]
    ben = df[df["label"] == 0]
    ben_train = ben[ben["month"].isin(win)]
    ben_test = ben[ben["month"].isin(test_m)]
    tests = {"certpl": certpl[certpl["month"].isin(test_m)], "pdb": pdb_test}
    trains = {"certpl": certpl[certpl["month"].isin(win)], "pdb": pdb_train,
              "both": pd.concat([certpl[certpl["month"].isin(win)], pdb_train])}
    rows = []
    for tname, pos in trains.items():
        if len(pos) > MAX_POS:
            pos = pos.sample(MAX_POS, random_state=seed)
        neg = ben_train
        val_mask = rng.random(len(neg)) < 0.1
        val, neg = neg[val_mask], neg[~val_mask]
        if len(neg) > MAX_NEG:
            neg = neg.sample(MAX_NEG, random_state=seed)
        dets = fit_all(pd.concat([pos, neg]), Xng_all, seed)
        thr = thresholds(score_all(dets, val, Xng_all))
        for ename, epos in tests.items():
            ev = pd.concat([epos, ben_test])
            s = score_all(dets, ev, Xng_all)
            y = ev["label"].to_numpy()
            for d in DETECTORS:
                rows.append({"train": tname, "test": ename, "detector": d, **model.evaluate(y, s[d], thr[d])})
        print(f"  cross-source: trained on {tname}", flush=True)
    return rows


def psi(a: np.ndarray, b: np.ndarray, bins: int = 10) -> float:
    """Population stability index of b relative to a (quantile bins of a)."""
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        edges = np.unique(np.concatenate([edges, [edges[0] - 1, edges[-1] + 1]]))
    pa = np.histogram(a, edges)[0] / len(a) + 1e-4
    pb = np.histogram(np.clip(b, edges[0], edges[-1]), edges)[0] / len(b) + 1e-4
    return float(np.sum((pb - pa) * np.log(pb / pa)))


def feature_drift(df: pd.DataFrame) -> dict:
    mal = df[df["source"] == "certpl"].copy()
    mal["year"] = mal["month"].str[:4]
    base = mal[mal["year"].isin(["2020", "2021"])]
    num = [c for c in model.LEX + model.GRAPH if c != "tld"]
    out = {"psi_vs_2020_21": {}, "means": {}, "top_tlds": {}}
    for y, g in mal.groupby("year"):
        out["psi_vs_2020_21"][y] = {c: psi(base[c].to_numpy(float), g[c].to_numpy(float)) for c in num}
        out["means"][y] = {c: float(g[c].mean()) for c in num}
        out["top_tlds"][y] = g["tld"].value_counts(normalize=True).head(8).round(4).to_dict()
        out["means"][y]["n"] = len(g)
    return out


def run(regimes=("frozen", "yearly", "monthly_12m")) -> None:
    df = load()
    df["row"] = np.arange(len(df))
    t = time.time()
    Xng_all = model.ngram_matrix(df["domain"])
    print(f"ngram matrix {Xng_all.shape} in {time.time() - t:.0f}s", flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "feature_drift.json").write_text(json.dumps(feature_drift(df), indent=1))
    temporal = df[df["source"].isin(["certpl", "tranco", "longtail"])]
    rows = []
    for regime in regimes:
        rows += run_regime(temporal, Xng_all, regime)
        pd.DataFrame(rows).to_csv(RESULTS / "drift.csv", index=False)
    cs = cross_source(df, Xng_all)
    pd.DataFrame(cs).to_csv(RESULTS / "cross_source.csv", index=False)
