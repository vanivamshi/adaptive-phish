"""Simulated adaptive attacker vs. a retraining defender.

Setting. The defender trains on CERT Polska domains from 2025-07..2026-06 plus benign
domains from the same months and sets its alert threshold at 1% FPR on held-out benign.
Targets are CERT Polska domains first blocked in 2026-07..2026-12 that the defender flags.

Attacker. Every move edits the real domain name (or buys real infrastructure), and every
candidate is re-scored by the detector's own feature pipeline: no abstract feature
perturbation. Moves come in cumulative tiers; a domain counts as evaded at the lowest tier
that produces a candidate scoring below the threshold:
  T1 cosmetic   free, keeps the lure: strip digits/hyphens, add a word, misspell the brand,
                move to another cheap TLD;
  T2 paid TLD   move to com/net/org/pl/eu/de (registration cost);
  T3 drop lure  remove brand and lure keywords from the name;
  T4 rename     replace the name with 1-2 dictionary words;
  T5 infra      buy backlinks so the domain enters the web graph, or buy an aged domain
                (an existing name with real link history).
Search is a beam search (width BEAM, depth DEPTH) ranked by the detector's score ("score"
attacker, an upper bound on attacker knowledge) or by a random order ("label" attacker, who
only learns whether a name got blocked).

Defender. Rounds r = 0..ROUNDS-1. Targets are split into two disjoint halves: evasions found
for half A are reported and added to training as malicious before the next round (reactive
retraining); all metrics are measured on half B, whose domains the defender never trains on.
The `proactive` defence additionally trains from round 0 on random move sequences applied to
its own training malicious domains, with no model queries.
Each round also reports the cost to legitimate traffic: FPR on the benign test months at the
recalibrated threshold, overall and on benign names made of dictionary words, plus recall on
the untouched test stream.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from . import lexical, model
from .config import RESULTS, SEED
from .features import load, top_slds

TRAIN_MONTHS = [str(pd.Period("2025-07", "M") + k) for k in range(12)]
TEST_MONTHS = [str(pd.Period("2026-07", "M") + k) for k in range(6)]
N_TARGETS = 1500  # per half
BEAM, DEPTH, ROUNDS = 4, 3, 4
FPR = 0.01
DETECTOR = "ens"

TIER_NAMES = ["T1 cosmetic", "T2 paid TLD", "T3 drop lure", "T4 rename", "T5 infra"]
CHEAP_TLDS = ["online", "site", "store", "shop", "xyz", "top", "info", "click"]
PAID_TLDS = ["com", "net", "org", "pl", "eu", "de"]
PRICE = {"com": 11, "net": 13, "org": 10, "pl": 8, "eu": 6, "de": 7, "info": 3, "online": 2,
         "site": 2, "store": 3, "shop": 2, "xyz": 1, "top": 1, "click": 2}
DEFAULT_PRICE = 3
LINKS_USD, AGED_USD = 200, 500
HOMOGLYPH = {"o": "0", "l": "1", "i": "1", "e": "3", "a": "4", "s": "5"}


@dataclass(frozen=True)
class Cand:
    target: int          # index of the original domain in the target table
    sld: str
    suffix: str
    graph: str           # fresh | links | aged
    usd: float           # extra spend over the original registration
    lure: int            # lure units given up
    moves: tuple
    graph_row: int = -1  # aged: row in the aged pool

    @property
    def domain(self) -> str:
        return f"{self.sld}.{self.suffix}"


def _words(rng, k: int, vocab: list[str]) -> list[str]:
    return [vocab[i] for i in rng.integers(0, len(vocab), k)]


def _brand_in(sld: str) -> str | None:
    for b in lexical.BRANDS:
        if len(b) >= 3 and b in sld and sld != b:
            return b
    return None


def _typo(b: str, rng) -> str:
    i = int(rng.integers(0, len(b)))
    kind = int(rng.integers(0, 4))
    if kind == 0 and len(b) > 3:
        return b[:i] + b[i + 1:]
    if kind == 1:
        return b[:i] + b[i] + b[i:]
    if kind == 2 and i < len(b) - 1:
        return b[:i] + b[i + 1] + b[i] + b[i + 2:]
    subs = [j for j, c in enumerate(b) if c in HOMOGLYPH]
    if subs:
        j = subs[int(rng.integers(0, len(subs)))]
        return b[:j] + HOMOGLYPH[b[j]] + b[j + 1:]
    return b + b[-1]


def _clean(sld: str) -> str:
    sld = re.sub(r"-{2,}", "-", sld).strip("-")
    return sld[:63]


def _with_tld(c: Cand, tld: str, orig_price: float, tag: str) -> Cand:
    extra = max(0.0, PRICE.get(tld, DEFAULT_PRICE) - orig_price)
    return replace(c, suffix=tld, usd=c.usd + extra if tld in PAID_TLDS else c.usd, moves=c.moves + (tag,))


def expand(c: Cand, tier: int, rng, vocab: list[str], orig_price: float, n_aged: int) -> list[Cand]:
    """All successors of `c` using moves of tier <= `tier` (1-based)."""
    out = []
    used = set(m.split(":")[0] for m in c.moves)
    if c.graph == "aged":
        return out  # an aged domain's name is fixed
    s = c.sld
    if tier >= 1:
        if any(ch.isdigit() for ch in s) and "digits" not in used:
            ns = _clean(re.sub(r"\d", "", s))
            if len(ns) >= 3:
                out.append(replace(c, sld=ns, moves=c.moves + ("digits",)))
        if "-" in s and "hyphens" not in used:
            out.append(replace(c, sld=s.replace("-", ""), moves=c.moves + ("hyphens",)))
        if sum(m == "word" for m in c.moves) < DEPTH:  # words may be stacked
            for w in _words(rng, 3, vocab):
                ns = _clean(f"{s}{w}" if rng.random() < 0.5 else f"{w}{s}")
                out.append(replace(c, sld=ns, moves=c.moves + ("word",)))
        b = _brand_in(s)
        if b and "typo" not in used:
            out.append(replace(c, sld=s.replace(b, _typo(b, rng), 1), moves=c.moves + ("typo",)))
        if "tld" not in used:
            for t in rng.choice(CHEAP_TLDS, 3, replace=False):
                if t != c.suffix:
                    out.append(_with_tld(c, str(t), orig_price, "tld"))
    if tier >= 2 and "tld" not in used:
        for t in PAID_TLDS:
            if t != c.suffix:
                out.append(_with_tld(c, t, orig_price, "tld"))
    if tier >= 3 and "droplure" not in used:
        ns = s
        lost = 0
        b = _brand_in(ns)
        if b:
            ns, lost = ns.replace(b, ""), lost + 2
        for k in lexical.KEYWORDS:
            if k in ns and len(ns) - len(k) >= 3:
                ns, lost = ns.replace(k, ""), max(lost, 1)
        ns = _clean(ns)
        if lost and len(ns) < 4:
            ns = _clean(ns + _words(rng, 1, vocab)[0])  # a name needs something left in it
        if lost:
            out.append(replace(c, sld=ns, lure=c.lure + lost, moves=c.moves + ("droplure",)))
    if tier >= 4 and "rename" not in used:
        for _ in range(4):
            k = 1 + int(rng.random() < 0.7)
            ws = _words(rng, k, vocab)
            ns = "".join(ws) if rng.random() < 0.7 else "-".join(ws)
            out.append(replace(c, sld=_clean(ns), lure=max(c.lure, 3), moves=c.moves + ("rename",)))
    if tier >= 5:
        if c.graph == "fresh":
            out.append(replace(c, graph="links", usd=c.usd + LINKS_USD, moves=c.moves + ("links",)))
        for _ in range(2):
            r = int(rng.integers(0, n_aged))
            out.append(Cand(c.target, "", "", "aged", c.usd + AGED_USD, 3, c.moves + ("aged",), r))
    return out


class Scorer:
    """Scores candidates with the detector's own pipeline; counts queries."""

    def __init__(self, det: model.Detector, tops: list[str], aged_pool: pd.DataFrame, links_pool: pd.DataFrame,
                 seed: int = SEED):
        self.det, self.tops, self.aged, self.links = det, tops, aged_pool, links_pool
        self.rng = np.random.default_rng(seed)
        self.queries = 0

    def frame(self, cands: list[Cand]) -> pd.DataFrame:
        doms = [c.domain if c.graph != "aged" else self.aged["domain"].iat[c.graph_row] for c in cands]
        df = lexical.features(pd.Series(doms), self.tops)
        df["domain"] = doms
        g = {k: np.full(len(cands), np.nan, dtype=np.float32) for k in model.GRAPH}
        g["graph_in"][:] = 0
        kind = np.array([c.graph for c in cands])
        li = np.flatnonzero(kind == "links")
        if len(li):
            pick = self.links.iloc[self.rng.integers(0, len(self.links), len(li))]
            g["graph_in"][li] = 1
            g["graph_hc_pct"][li] = pick["graph_hc_pct"].to_numpy()
            g["graph_pr_pct"][li] = pick["graph_pr_pct"].to_numpy()
            g["graph_log_hosts"][li] = np.log1p(1)
        ai = np.flatnonzero(kind == "aged")
        if len(ai):
            rows = self.aged.iloc[[cands[i].graph_row for i in ai]]
            for k in model.GRAPH:
                g[k][ai] = rows[k].to_numpy()
        for k, v in g.items():
            df[k] = v
        return df

    def __call__(self, cands: list[Cand]) -> np.ndarray:
        self.queries += len(cands)
        return self.det.score(self.frame(cands))


def attack(targets: pd.DataFrame, scorer: Scorer, thr: float, vocab: list[str], mode: str = "score",
           seed: int = SEED) -> pd.DataFrame:
    """Lowest tier (and that tier's cheapest candidate) at which each target evades."""
    rng = np.random.default_rng(seed)
    best: dict[int, tuple] = {}
    prices = {i: PRICE.get(lexical.split(d)[1], DEFAULT_PRICE) for i, d in enumerate(targets["domain"])}
    queries = np.zeros(len(targets), dtype=int)
    for tier in range(1, len(TIER_NAMES) + 1):
        beams = {i: [Cand(i, *lexical.split(d), "fresh", 0.0, 0, ())]
                 for i, d in enumerate(targets["domain"]) if i not in best}
        for depth in range(DEPTH):
            cands = []
            for i, bs in beams.items():
                seen = set()
                for b in bs:
                    for c in expand(b, tier, rng, vocab, prices[i], len(scorer.aged)):
                        key = (c.domain, c.graph, c.graph_row)
                        if key not in seen:
                            seen.add(key)
                            cands.append(c)
            if not cands:
                break
            s = scorer(cands)
            np.add.at(queries, [c.target for c in cands], 1)
            by_t: dict[int, list] = {}
            for c, v in zip(cands, s):
                by_t.setdefault(c.target, []).append((v, c))
            beams = {}
            for i, lst in by_t.items():
                ev = [(c.lure, c.usd, v, c) for v, c in lst if v <= thr]
                if ev:
                    lure, usd, v, c = min(ev, key=lambda x: (x[0], x[1], x[2]))
                    name = c.domain if c.graph != "aged" else scorer.aged["domain"].iat[c.graph_row]
                    best[i] = (tier, depth + 1, usd, lure, "+".join(c.moves), name, v, c)
                    continue
                if mode == "score":
                    lst.sort(key=lambda x: x[0])
                else:
                    rng.shuffle(lst)
                beams[i] = [c for _, c in lst[:BEAM]]
            if not beams:
                break
    rows = []
    for i, d in enumerate(targets["domain"]):
        if i in best:
            tier, depth, usd, lure, moves, name, v, c = best[i]
            rows.append({"domain": d, "evaded": True, "tier": tier, "depth": depth, "usd": usd, "lure": lure,
                         "moves": moves, "variant": name, "graph": c.graph, "graph_row": c.graph_row,
                         "queries": int(queries[i])})
        else:
            rows.append({"domain": d, "evaded": False, "tier": np.nan, "depth": np.nan, "usd": np.nan,
                         "lure": np.nan, "moves": "", "variant": None, "graph": None, "graph_row": -1,
                         "queries": int(queries[i])})
    return pd.DataFrame(rows)


def summarize(res: pd.DataFrame) -> dict:
    out = {"n": len(res), "evaded_any": float(res["evaded"].mean()),
           "mean_queries": float(res["queries"].mean())}
    for k, name in enumerate(TIER_NAMES, 1):
        out[f"evaded<= {name}"] = float((res["tier"] <= k).mean())
    ev = res[res["evaded"]]
    out["mean_usd_if_evaded"] = float(ev["usd"].mean()) if len(ev) else np.nan
    out["keeps_lure_if_evaded"] = float((ev["lure"] == 0).mean()) if len(ev) else np.nan
    return out


def random_variants(domains: pd.Series, rng, vocab: list[str], n_moves=(1, 3)) -> list[str]:
    """Proactive augmentation: random move sequences (tiers 1-4) without model queries."""
    out = []
    for d in domains:
        c = Cand(0, *lexical.split(d), "fresh", 0.0, 0, ())
        for _ in range(int(rng.integers(n_moves[0], n_moves[1] + 1))):
            succ = expand(c, 4, rng, vocab, DEFAULT_PRICE, 1)
            if not succ:
                break
            c = succ[int(rng.integers(0, len(succ)))]
        out.append(c.domain)
    return out


def variant_rows(domains: list[str], tops: list[str]) -> pd.DataFrame:
    df = lexical.features(pd.Series(domains), tops)
    df["domain"] = domains
    df["graph_in"] = 0
    for k in model.GRAPH[1:]:
        df[k] = np.nan
    df["label"] = 1
    return df


def run(seed: int = SEED) -> None:
    rng = np.random.default_rng(seed)
    RESULTS.mkdir(parents=True, exist_ok=True)
    df = load()
    tops = top_slds()
    vocab = sorted(w for w in lexical.vocabulary() if 4 <= len(w) <= 9)
    ben = df[df["label"] == 0]
    train_mal = df[(df["source"] == "certpl") & df["month"].isin(TRAIN_MONTHS)]
    train_ben = ben[ben["month"].isin(TRAIN_MONTHS)]
    val_mask = rng.random(len(train_ben)) < 0.1
    val_ben, train_ben = train_ben[val_mask], train_ben[~val_mask]
    train_ben = train_ben.sample(min(len(train_ben), 400_000), random_state=seed)
    train_mal = train_mal.sample(min(len(train_mal), 200_000), random_state=seed)
    test_ben = ben[ben["month"].isin(TEST_MONTHS)]
    test_ben = test_ben.sample(min(len(test_ben), 200_000), random_state=seed)
    test_mal = df[(df["source"] == "certpl") & df["month"].isin(TEST_MONTHS)]
    # Benign names an adversarially trained model is most likely to hurt: dictionary words.
    wordy = test_ben[(test_ben["lex_word_cov"] >= 0.99) & (test_ben["lex_digits"] == 0)]
    # Infrastructure pools come from benign domains outside the train and test months.
    other = ben[~ben["month"].isin(TRAIN_MONTHS + TEST_MONTHS) & (ben["source"] == "longtail")]
    aged_pool = other[other["graph_in"] == 1].sample(20_000, random_state=seed).reset_index(drop=True)
    links_pool = aged_pool[aged_pool["graph_hc_pct"] > aged_pool["graph_hc_pct"].median()]

    base_train = pd.concat([train_mal, train_ben])
    results = {"setup": {"train_malicious": len(train_mal), "train_benign": len(train_ben),
                         "test_malicious": len(test_mal), "test_benign": len(test_ben),
                         "benign_wordy": len(wordy), "fpr_target": FPR, "detector": DETECTOR,
                         "beam": BEAM, "depth": DEPTH, "rounds": ROUNDS}}

    def fit(train: pd.DataFrame, kind: str = DETECTOR):
        det = model.make(kind, seed, tops).fit(train, train["label"].to_numpy())
        thr = model.threshold_at_fpr(det.score(val_ben), FPR)
        return det, thr

    # Targets: test-period malicious domains the round-0 detector flags.
    det0, thr0 = fit(base_train)
    s_test = det0.score(test_mal)
    flagged = test_mal[s_test > thr0]
    results["setup"]["round0_clean_recall"] = float((s_test > thr0).mean())
    tg = flagged.sample(min(len(flagged), 2 * N_TARGETS), random_state=seed).reset_index(drop=True)
    half_a, half_b = tg.iloc[: len(tg) // 2].reset_index(drop=True), tg.iloc[len(tg) // 2:].reset_index(drop=True)

    # 1) Round 0, several detectors and both attacker models (on half B).
    comp = []
    for kind in ["gbm:lex", "gbm:main", "ngram", "ens", "robust", "canon:robust"]:
        det, thr = (det0, thr0) if kind == DETECTOR else fit(base_train, kind)
        sb = det.score(half_b)
        tb = half_b[sb > thr].reset_index(drop=True)  # those this detector flags
        for mode in ["score", "label"]:
            t = time.time()
            res = attack(tb, Scorer(det, tops, aged_pool, links_pool, seed), thr, vocab, mode, seed)
            comp.append({"detector": kind, "attacker": mode, "flagged_of_targets": float((sb > thr).mean()),
                         **summarize(res)})
            print(f"  round0 {kind}/{mode}: evaded {comp[-1]['evaded_any']:.3f} in {time.time() - t:.0f}s", flush=True)
            if kind == DETECTOR and mode == "score":
                res.to_csv(RESULTS / "attack_round0_examples.csv", index=False)
    results["round0"] = comp

    # 2) Rounds of attack and reactive retraining, with and without proactive augmentation.
    games = {}
    for defence in ["reactive", "proactive+reactive", "robust+proactive+reactive",
                    "canon+proactive+reactive"]:
        kind = {"robust": "robust", "canon": "canon:robust"}.get(defence.split("+")[0], DETECTOR)
        train = base_train
        if "proactive" in defence:
            aug_src = train_mal["domain"].sample(min(len(train_mal), 100_000), random_state=seed)
            aug = variant_rows(random_variants(aug_src, rng, vocab), tops)
            train = pd.concat([base_train, aug], ignore_index=True)
        reported = []
        rounds = []
        for r in range(ROUNDS):
            t = time.time()
            if r == 0 and defence == "reactive":
                det, thr = det0, thr0
            else:
                det, thr = fit(pd.concat([train] + reported, ignore_index=True) if reported else train, kind)
            scorer = Scorer(det, tops, aged_pool, links_pool, seed + r)
            sb, sa = det.score(half_b), det.score(half_a)
            res_b = attack(half_b[sb > thr].reset_index(drop=True), scorer, thr, vocab, "score", seed + r)
            res_a = attack(half_a[sa > thr].reset_index(drop=True), scorer, thr, vocab, "score", seed + 100 + r)
            sb_ben = det.score(test_ben)
            st = det.score(test_mal)
            row = {"round": r, "threshold": thr,
                   "flagged_B_before_attack": float((sb > thr).mean()),
                   **{f"B_{k}": v for k, v in summarize(res_b).items()},
                   # Evasion over all of half B: unflagged at the start counts as evaded at no cost.
                   "B_evaded_overall": float(((sb <= thr).sum() + res_b["evaded"].sum()) / len(half_b)),
                   "clean_test_recall": float((st > thr).mean()),
                   "fpr_benign_test": float((sb_ben > thr).mean()),
                   "fpr_tranco": float((sb_ben[test_ben["source"].to_numpy() == "tranco"] > thr).mean()),
                   "fpr_longtail": float((sb_ben[test_ben["source"].to_numpy() == "longtail"] > thr).mean()),
                   "fpr_wordy_benign": float((det.score(wordy) > thr).mean()),
                   "moves_B": res_b.loc[res_b["evaded"], "moves"].str.split("+").explode().value_counts().head(8).to_dict()}
            rounds.append(row)
            print(f"  {defence} round {r}: B evaded {row['B_evaded_overall']:.3f}, clean recall "
                  f"{row['clean_test_recall']:.3f}, fpr {row['fpr_benign_test']:.4f} wordy {row['fpr_wordy_benign']:.4f} "
                  f"({time.time() - t:.0f}s)", flush=True)
            ev = res_a[res_a["evaded"]]
            if len(ev):
                # Reported evasions keep the graph state the attacker bought (links / aged).
                cands = [Cand(0, *lexical.split(v), g, 0.0, 0, (), int(gr)) if g != "aged"
                         else Cand(0, "", "", g, 0.0, 0, (), int(gr))
                         for v, g, gr in zip(ev["variant"], ev["graph"], ev["graph_row"])]
                reported.append(scorer.frame(cands).assign(label=1))
        games[defence] = rounds
    results["games"] = games
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "attack.json").write_text(json.dumps(results, indent=1, default=float))
