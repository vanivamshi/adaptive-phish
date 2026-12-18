"""Feature table: labels + lexical (pure string) + point-in-time graph features."""
from __future__ import annotations

import time

import pandas as pd

from . import lexical
from .config import DATA
from .labels import load_tranco


def top_slds(n: int = 1000) -> list[str]:
    tr = load_tranco(DATA / "raw" / "tranco.csv.zip").sort_values("rank").head(n)
    return [lexical.split(d)[0] for d in tr["domain"]]


def lexical_table(labels: pd.DataFrame) -> pd.DataFrame:
    p = DATA / "lexical.parquet"
    if p.exists():
        lex = pd.read_parquet(p)
        if len(lex) == len(labels) and (lex["domain"].to_numpy() == labels["domain"].to_numpy()).all():
            return lex.drop(columns="domain")
    t = time.time()
    lex = lexical.features(labels["domain"], top_slds())
    print(f"lexical: {len(lex):,} domains in {time.time() - t:.0f}s", flush=True)
    lex.assign(domain=labels["domain"].to_numpy()).to_parquet(p)
    return lex


def build() -> pd.DataFrame:
    labels = pd.read_parquet(DATA / "labels.parquet")
    lex = lexical_table(labels)
    graph = pd.read_parquet(DATA / "graph_features.parquet")
    df = pd.concat([labels, lex, graph], axis=1)
    df.to_parquet(DATA / "features.parquet")
    print(df.groupby(["source"])[["graph_in", "lex_word_cov", "lex_brand"]].mean().round(3))
    return df


def load() -> pd.DataFrame:
    return pd.read_parquet(DATA / "features.parquet")
