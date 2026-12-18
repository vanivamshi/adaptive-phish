"""Web-scale scoring: every domain in a Common Crawl graph release, then a precision check.

1. Train the ensemble on CERT Polska + benign from the 12 months before the release becomes
   usable (2025-09..2026-08 for cc-main-2026-jul-aug-sep, usable from 2026-11).
2. Stream the release's ranks file (~100M domains) and score every domain with the same
   features as in training (lexical + n-grams + its graph ranks in this release), measuring
   throughput per stage.
3. Without labels for 100M domains, measure what the alert volume would be, and check the
   top-ranked domains against both blocklists:
     * `known`: on CERT Polska or Phishing.Database at any time (excluding training domains);
     * `future`: first blocked by CERT Polska *after* the training window ended, i.e. found
       by the detector before the blocklist listed it.
"""
from __future__ import annotations

import json
import resource
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import graph, lexical, model
from .config import CPUS, DATA, RESULTS, SEED
from .features import load, top_slds

RELEASE = "cc-main-2026-jul-aug-sep"
TRAIN_MONTHS = [str(pd.Period("2025-09", "M") + k) for k in range(12)]
CHUNK = 2_000_000
TOP_K = 200_000


def _lex(args):
    doms, tops = args
    return lexical.features(doms, tops, processes=1)


def run(seed: int = SEED, limit: int | None = None) -> None:
    rng = np.random.default_rng(seed)
    df = load()
    tops = top_slds()
    win = df[df["month"].isin(TRAIN_MONTHS) & df["source"].isin(["certpl", "tranco", "longtail"])]
    pos, neg = win[win["label"] == 1], win[win["label"] == 0]
    val_mask = rng.random(len(neg)) < 0.1
    val, neg = neg[val_mask], neg[~val_mask]
    train = pd.concat([pos.sample(min(len(pos), 200_000), random_state=seed),
                       neg.sample(min(len(neg), 400_000), random_state=seed)])
    t = time.time()
    det = model.Detector("ens", seed).fit(train, train["label"].to_numpy())
    train_s = time.time() - t
    vs = det.score(val)
    thr = {f: model.threshold_at_fpr(vs, x) for f, x in {"1%": 1e-2, "0.1%": 1e-3, "0.01%": 1e-4}.items()}
    exclude = set(train["domain"]) | set(val["domain"])
    # Same normalisation as training: rank position / number of domains in the release.
    nv = float(pd.read_parquet(DATA / "graph" / f"{RELEASE}.parquet", columns=["n_rows"])["n_rows"].iloc[0])

    timing = {"read": 0.0, "lexical": 0.0, "score": 0.0}
    n = 0
    top_s, top_d = np.empty(0, np.float32), np.empty(0, object)
    counts = {k: 0 for k in thr}
    sample_scores = []
    t_all = time.time()
    url = graph.ranks_url(RELEASE)
    with graph.stream_gz(url) as f, Pool(CPUS) as pool:
        t = time.time()
        for ch in pd.read_csv(f, sep="\t", header=None, names=graph.COLS, skiprows=1, quoting=3,
                              na_filter=False, dtype={"rev": str}, chunksize=CHUNK):
            doms = ch["rev"].map(graph.rev)
            ok = doms.str.contains(".", regex=False) & ~doms.str.contains(r"^[\d.]+$")
            ch, doms = ch[ok.to_numpy()], doms[ok].reset_index(drop=True)
            timing["read"] += time.time() - t
            t = time.time()
            parts = [doms.iloc[i:i + 50_000] for i in range(0, len(doms), 50_000)]
            lex = pd.concat(pool.map(_lex, [(p, tops) for p in parts]), ignore_index=True)
            timing["lexical"] += time.time() - t
            t = time.time()
            lex["domain"] = doms.to_numpy()
            lex["graph_in"] = 1
            lex["graph_hc_pct"] = ch["hc_pos"].to_numpy() / nv
            lex["graph_pr_pct"] = ch["pr_pos"].to_numpy() / nv
            lex["graph_log_hosts"] = np.log1p(ch["n_hosts"].to_numpy(dtype=float))
            s = det.score(lex).astype(np.float32)
            timing["score"] += time.time() - t
            n += len(s)
            for k, v in thr.items():
                counts[k] += int((s > v).sum())
            sample_scores.append(rng.choice(s, size=min(len(s), 20_000), replace=False))
            keep = ~lex["domain"].isin(exclude).to_numpy()
            cs, cd = np.r_[top_s, s[keep]], np.r_[top_d, lex["domain"].to_numpy()[keep]]
            if len(cs) > TOP_K:
                idx = np.argpartition(-cs, TOP_K)[:TOP_K]
                cs, cd = cs[idx], cd[idx]
            top_s, top_d = cs, cd
            print(f"  scored {n:,} domains ({n / (time.time() - t_all):,.0f}/s)", flush=True)
            t = time.time()
            if limit and n >= limit:
                break
    wall = time.time() - t_all
    true_n = n
    top = pd.DataFrame({"domain": top_d, "score": top_s}).sort_values("score", ascending=False)

    certpl = df[df["source"] == "certpl"].set_index("domain")["ref_time"]
    pdb = set(df.loc[df["source"] == "pdb", "domain"])
    train_end = pd.Timestamp(pd.Period(TRAIN_MONTHS[-1], "M").end_time, tz="UTC")
    top["certpl"] = top["domain"].isin(certpl.index)
    top["pdb"] = top["domain"].isin(pdb)
    top["future"] = top["domain"].map(certpl).gt(train_end).fillna(False)
    prec = {}
    for k in (100, 1_000, 10_000, 100_000):
        h = top.head(k)
        prec[k] = {"known_bad": float((h["certpl"] | h["pdb"]).mean()), "certpl": float(h["certpl"].mean()),
                   "pdb": float(h["pdb"].mean()), "future_certpl": int(h["future"].sum())}
    lead = top[top["future"]].copy()
    out = {
        "release": RELEASE, "domains_scored": int(true_n), "wall_seconds": wall,
        "throughput_per_s": true_n / wall, "stage_seconds": timing, "train_seconds": train_s,
        "train_rows": len(train), "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
        "alerts_at_threshold": counts,
        "alerts_share": {k: v / true_n for k, v in counts.items()},
        "top_k_precision_proxy": prec,
        "future_hits_in_top_100k": int(top["future"].sum()),
        "future_hit_examples": lead.head(30)["domain"].tolist(),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "scale.json").write_text(json.dumps(out, indent=1, default=float))
    top.head(10_000).to_csv(DATA / "web_top10k.csv", index=False)
    print(json.dumps(out, indent=1, default=float))
