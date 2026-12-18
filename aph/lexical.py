"""Domain-string features: a pure function of the registered domain, so an attacker's
candidate names can be re-scored exactly the way the detector scores real ones.

Inputs are registered domains (eTLD+1), so the second-level label is everything before the
first dot and the suffix is the rest: no suffix-list lookup is needed per call.
"""
from __future__ import annotations

import math
import os
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from multiprocessing import Pool

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist

from .config import CPUS

# Brands and lures seen in global phishing and in CERT Polska's (Polish) feed.
BRANDS = ["paypal", "apple", "icloud", "microsoft", "office", "outlook", "amazon", "netflix",
          "facebook", "instagram", "whatsapp", "google", "gmail", "chase", "wellsfargo",
          "bankofamerica", "hsbc", "santander", "coinbase", "binance", "metamask", "ledger", "steam",
          "roblox", "adobe", "dropbox", "docusign", "linkedin", "verizon", "xfinity", "ebay",
          "walmart", "yahoo", "spotify", "disney", "booking", "dhl", "fedex", "usps", "ups",
          "allegro", "olx", "inpost", "vinted", "poczta", "pocztex", "pkobp", "ipko", "mbank",
          "pekao", "millennium", "aliorbank", "credit", "agricole", "orlen", "tauron", "pge",
          "mobywatel", "epuap", "gov", "zus", "dpd", "gls", "blik", "revolut", "binance", "otomoto"]
KEYWORDS = ["login", "signin", "secure", "verify", "account", "update", "support", "wallet",
            "bank", "confirm", "service", "billing", "auth", "recovery", "unlock", "help", "client",
            "online", "pay", "claim", "refund", "track", "delivery", "parcel", "reward", "bonus",
            "gift", "invest", "trade", "crypto", "profit", "shop", "sale", "promo", "outlet",
            "platnosc", "oplata", "doplata", "paczka", "przesylka", "dostawa", "konto",
            "logowanie", "weryfikacja", "zamowienie", "odbior", "zwrot", "sklep", "wyprzedaz"]
VOWELS = set("aeiouy")
CONSONANTS = set("bcdfghjklmnpqrstvwxz")
CATEGORICAL = ["tld"]
TOP_TLDS = 400


def _ascii(word: str) -> str:
    word = word.replace("ł", "l").replace("Ł", "L")
    return unicodedata.normalize("NFKD", word).encode("ascii", "ignore").decode().lower()


@lru_cache(maxsize=1)
def vocabulary() -> frozenset:
    """English and Polish words (wordfreq top 30k each, ASCII-folded, length >= 3)."""
    from wordfreq import top_n_list
    words = set()
    for lang in ("en", "pl"):
        for w in top_n_list(lang, 30000):
            a = _ascii(w)
            if len(a) >= 3 and a.isalpha():
                words.add(a)
    return frozenset(words)


def split(domain: str) -> tuple[str, str]:
    sld, _, suffix = domain.partition(".")
    return sld, suffix


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def _longest_run(s: str, chars) -> int:
    best = cur = 0
    for ch in s:
        cur = cur + 1 if ch in chars else 0
        best = max(best, cur)
    return best


def word_coverage(s: str, vocab: frozenset, max_len: int = 14) -> tuple[float, int]:
    """Largest fraction of letters in `s` covered by non-overlapping vocabulary words, and
    the number of words used (dynamic programming over positions)."""
    n = len(s)
    if n == 0:
        return 0.0, 0
    best = [(0, 0)] * (n + 1)  # (covered chars, -words) up to position i
    for i in range(1, n + 1):
        cand = (best[i - 1][0], best[i - 1][1])
        for L in range(3, min(max_len, i) + 1):
            if s[i - L:i] in vocab:
                prev = best[i - L]
                c = (prev[0] + L, prev[1] - 1)
                if c > cand:
                    cand = c
        best[i] = cand
    letters = sum(ch.isalpha() for ch in s)
    return best[n][0] / max(1, letters), -best[n][1]


def segment(s: str, vocab: frozenset, max_len: int = 14) -> list[str]:
    """Split `s` into vocabulary words and the non-word runs between them, maximising the
    letters covered by words (same objective as word_coverage)."""
    n = len(s)
    best = [(0, 0, -1)] * (n + 1)  # (covered, -words, previous cut), word ends at i if prev >= 0
    for i in range(1, n + 1):
        cand = (best[i - 1][0], best[i - 1][1], -1)
        for L in range(3, min(max_len, i) + 1):
            if s[i - L:i] in vocab:
                prev = best[i - L]
                c = (prev[0] + L, prev[1] - 1, i - L)
                if c[:2] > cand[:2]:
                    cand = c
        best[i] = cand
    tokens, i, run = [], n, []
    while i > 0:
        cut = best[i][2]
        if cut >= 0:
            if run:
                tokens.append("".join(reversed(run)))
                run = []
            tokens.append(s[cut:i])
            i = cut
        else:
            run.append(s[i - 1])
            i -= 1
    if run:
        tokens.append("".join(reversed(run)))
    return tokens[::-1]


UNGLYPH = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s"})


def canonical_variants(domain: str, vocab: frozenset, max_variants: int = 24) -> list[str]:
    """The name itself plus normalised sub-names an attacker could hide a malicious core in:
    digits/hyphens stripped, homoglyphs undone, and every contiguous run of its word segments
    (so words padded on either side cannot dilute the core). Same suffix throughout."""
    sld, suffix = split(domain)
    out = [sld]
    base = re.sub(r"[\d-]", "", sld)
    for v in (sld.replace("-", ""), base, sld.translate(UNGLYPH).replace("-", "")):
        if len(v) >= 3:
            out.append(v)
    toks = segment(base, vocab)
    if len(toks) > 1:
        spans = [("".join(toks[i:j]), j - i) for i in range(len(toks)) for j in range(i + 1, len(toks) + 1)
                 if (i, j) != (0, len(toks))]
        spans = [p for p, k in sorted(spans, key=lambda x: -len(x[0])) if len(p) >= 4]
        out += spans
    seen, res = set(), []
    for v in out:
        if v not in seen:
            seen.add(v)
            res.append(f"{v}.{suffix}")
    return res[:max_variants]


def _brand_hit(tokens: list[str], sld: str) -> int:
    for b in BRANDS:
        if sld == b:
            return 0
        for t in tokens:
            if t == b or (len(b) >= 5 and b in t):
                return 1
    return 0


def _row(domain: str, vocab: frozenset) -> tuple:
    sld, suffix = split(domain)
    tokens = [t for t in re.split(r"[-\d]+", sld) if t]
    letters = [c for c in sld if c.isalpha()]
    cov, nwords = word_coverage(sld.replace("-", ""), vocab)
    digits = sum(c.isdigit() for c in sld)
    return (len(domain), len(sld), suffix.count(".") + 1, digits, digits / max(1, len(sld)),
            sld.count("-"), _entropy(sld), sum(c in VOWELS for c in letters) / max(1, len(letters)),
            _longest_run(sld, CONSONANTS), _longest_run(sld, set("0123456789")), int("xn--" in domain),
            _brand_hit(tokens, sld), sum(k in sld for k in KEYWORDS), cov, nwords, suffix)


COLUMNS = ["lex_len", "lex_sld_len", "lex_suffix_labels", "lex_digits", "lex_digit_ratio",
           "lex_hyphens", "lex_entropy", "lex_vowel_ratio", "lex_consonant_run", "lex_digit_run",
           "lex_punycode", "lex_brand", "lex_keywords", "lex_word_cov", "lex_n_words", "tld"]


def _chunk(domains: list[str]) -> list[tuple]:
    vocab = vocabulary()
    return [_row(d, vocab) for d in domains]


def features(domains, top_slds: list[str], processes: int | None = None) -> pd.DataFrame:
    """Lexical features for a sequence of registered domains (index preserved if a Series)."""
    idx = domains.index if isinstance(domains, pd.Series) else None
    domains = list(domains)
    processes = processes or CPUS
    if len(domains) < 20_000 or processes == 1:
        rows = _chunk(domains)
    else:
        size = -(-len(domains) // (processes * 4))
        with Pool(processes) as pool:
            rows = [r for part in pool.map(_chunk, [domains[i:i + size] for i in range(0, len(domains), size)])
                    for r in part]
    out = pd.DataFrame(rows, columns=COLUMNS, index=idx)
    slds = [split(d)[0] for d in domains]
    top = list(dict.fromkeys(top_slds))
    dist = cdist(slds, top, scorer=Levenshtein.distance, workers=CPUS, dtype=np.int32).astype(np.float32)
    dist[dist == 0] = np.inf  # the brand's own name is not a lookalike
    nearest = dist.min(axis=1)
    out["lex_min_edit_top"] = np.where(np.isinf(nearest), np.nan, nearest)
    out["lex_lookalike"] = ((nearest <= 2) & (np.array([len(s) for s in slds]) >= 5)).astype(np.int8)
    return out


def tld_categories(train_tlds: pd.Series, k: int = TOP_TLDS) -> list[str]:
    return list(train_tlds.value_counts().index[:k]) + ["other"]


def encode_tld(tld: pd.Series, cats: list[str]) -> pd.Categorical:
    return pd.Categorical(tld.where(tld.isin(cats), "other"), categories=cats)
