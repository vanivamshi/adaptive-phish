# adaptive-phish

Malicious-domain detection **at scale** (2.9M labelled domains, 22 web-graph releases), measured
**over five years of real attacker drift** and against a **simulated adaptive attacker** that edits
real domain names, with a defender that retrains.

> Status: data pipeline, drift and cross-source experiments are complete (results below, and the
> charts under `results/` are checked in). The adaptive-attacker game (`python -m aph attack`) and
> the web-scale scan (`python -m aph scale`) are implemented and pass the test suite end-to-end, but
> have not been run at full size yet.
>
> **New here?** Jump to [Reproduce](#reproduce): `pip install -e . pytest && python -m pytest -q`
> exercises every stage on self-contained synthetic data in seconds, with no downloads. The full
> pipeline needs ~50 GB of streamed Common Crawl data and is described step by step below.

## Data

| Set | Domains | Source |
|---|---|---|
| Malicious, dated | 547,582 | CERT Polska warning list: yearly action logs give every block/unblock since March 2020 with a timestamp. Unit: registered domain (eTLD+1); date = first block; any unblock → dropped |
| Malicious, second feed | 408,699 | Phishing.Database (global). Its git history mixes daily additions with bulk re-imports, so it is used for the cross-source test, not for dates. Overlap with CERT Polska: only 7,967 domains |
| Benign, popular | 995,017 | Tranco top 1M |
| Benign, long tail | 952,153 | Uniform sample of registered domains in the Common Crawl web graph, outside the Tranco 1M, never on either feed |

Malicious domains inside the Tranco top 100k (platforms, compromised sites) are dropped. Benign domains get reference
months drawn from the malicious date distribution, so every month has its own benign test set.

## Features

* **Lexical** (pure function of the name, so attacker candidates are re-scored exactly): length, digits, hyphens,
  entropy, vowel ratio, character runs, brand/lure keywords (global + Polish), English/Polish dictionary-word
  coverage (wordfreq), edit distance to top-1000 names, TLD.
* **Character 3–5-grams**, hashed to 2^21 features, logistic SGD.
* **Point-in-time web graph**: presence, harmonic-centrality and PageRank percentile, host count, from the latest
  Common Crawl domain-graph release whose crawl ended ≥2 months before the domain's date. 22 ranks files
  (2020–2026, ~100–185M domains each) are streamed through `curl | pigz | mawk` and never stored.

Detectors: LightGBM per family, the n-gram model, `ens` (lexical+graph GBM averaged with n-grams), and `robust`
(the same without anything that depends on the TLD).

## Results so far

### 1. Real drift, 2022–2026 (CERT Polska, monthly test sets)

Thresholds are set at 1% FPR on held-out benign domains **from the training window** and then frozen, as a deployed
detector would be. Mean monthly recall at that threshold:

| Regime / detector | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|
| frozen (trained on 2020–21), ens | 43.3% | 29.8% | 18.1% | 14.0% | 17.2% |
| retrained yearly, ens | 43.3% | 43.7% | 30.4% | 26.4% | 51.2% |
| retrained monthly (12-month window), ens | 60.9% | 49.5% | 39.1% | 51.2% | 63.1% |
| retrained monthly, lexical+graph GBM | 55.9% | 44.9% | 35.3% | 44.8% | 54.1% |
| retrained monthly, n-grams | 47.1% | 40.4% | 29.4% | 39.0% | 50.5% |
| retrained monthly, TLD-invariant (`robust`) | 41.5% | 34.4% | 24.9% | 36.4% | 44.8% |

![drift](results/drift_regimes.png)

* A frozen detector loses about two thirds of its recall within three years (AUC 0.93 → 0.85).
* Monthly retraining roughly doubles to quadruples recall compared with a frozen model, but even it drops to 22%
  in single bad months (early 2025): campaigns move faster than a 12-month window.
* The realised FPR stays near the 1% target (0.7–1.1%), so the decay is lost recall, not threshold drift.
* Attackers visibly shift infrastructure: top TLDs move from com/pl/eu (2020) to xyz (2021–22), com (2023–24),
  pro (2025, 15%) and shop/sbs (2026).
* Making the detector TLD-invariant costs 10–20 points of recall: a large part of what name-based detectors learn is
  the TLD, which is the cheapest thing for an attacker to change.

![detectors](results/drift_detectors.png)

### 2. Cross-source transfer (train 2025-07..2026-06, test 2026-07..12, recall at 1% FPR, ens)

| trained on ↓ / tested on → | CERT Polska | Phishing.Database |
|---|---|---|
| CERT Polska | 68.8% | 15.9% |
| Phishing.Database | 29.5% | 46.4% |
| both | 60.9% | 41.1% |

A detector trained on one feed finds 16–30% of the other feed's domains: "malicious domain" is not one
distribution, and evaluating on the feed you trained on overstates coverage.

### 3. Adaptive attacker (implemented; full run pending)

`aph/attack.py`: the attacker edits real names in cumulative cost tiers (T1 free cosmetic edits and cheap TLD swaps,
T2 paid TLDs, T3 dropping brand/lure words, T4 dictionary renames, T5 buying backlinks or an aged domain) and every
candidate is re-scored by the detector's own pipeline. The defender retrains over rounds on evasions from one half of
the targets and is measured on the other half. Defences compared: reactive retraining, proactive augmentation,
TLD-invariance, and canonicalisation (scoring the worst case over a name's normalised sub-names).

A small preliminary run (150 flagged domains) indicates: free cosmetic edits evade 89% of the ensemble's detections
(mostly by moving the same name to another cheap TLD); TLD-invariance closes that but padding with dictionary words
still evades 96%; canonicalisation cuts free evasion to 41% and forces about half of the remaining evasions to give
up the name; a full dictionary rename beats every name-based detector. These numbers will be replaced by the full run.

## Reproduce

### Requirements

* **Python ≥ 3.10.** Dependencies are pinned in `requirements.txt` and declared in `pyproject.toml`.
* **Command-line tools on `PATH`:** `curl`, `mawk`, `git`, and `bash` (the graph/scale stream is a
  `curl | pigz | mawk` pipeline using `set -o pipefail`). `pigz` is used if present and falls back to
  `gzip`. On Debian/Ubuntu: `sudo apt-get install curl pigz mawk git`.
* **Network egress** to `hole.cert.pl` (CERT Polska logs), `github.com` (Phishing.Database),
  `tranco-list.eu` (Tranco), and `data.commoncrawl.org` (web-graph releases).
* **Resources for the full run:** ~50 GB is *downloaded* across the 22 graph releases but **streamed,
  not stored** — local disk stays in the low single-digit GB (feeds + per-domain feature parquets).
  `drift` is the main CPU cost (~45 min on 10 cores); `scale` scores ~100–133M domains for one release.

### 0. Install and smoke-test (no downloads)

```bash
python -m venv .venv && .venv/bin/pip install -e . pytest
.venv/bin/python -m pytest -q          # 9 tests; every stage runs on synthetic in-memory data
```

Start here to confirm the environment works. The tests build tiny labels, graph, feature, and attack
inputs on the fly, so they need no network and finish in seconds.

### 1. Full pipeline

Run the steps in order (each reads the previous step's output from `data/`, writes to `data/` or
`results/`, and is safe to re-run — cached releases and feeds are reused):

```bash
.venv/bin/python -m aph labels     # feeds  -> data/labels.parquet, data/labels_stats.json
.venv/bin/python -m aph graph      # 22 Common Crawl ranks files, streamed -> data/graph_features.parquet
.venv/bin/python -m aph features   # labels + lexical + graph -> data/features.parquet
.venv/bin/python -m aph drift      # ~45 min / 10 cores -> results/{drift.csv, cross_source.csv, feature_drift.json}
.venv/bin/python -m aph attack     # tiered attacker vs. retraining defender -> results/attack.json
.venv/bin/python -m aph scale      # scores every domain of one release (~100–133M) -> results/scale.json
.venv/bin/python -m aph report     # -> results/SUMMARY.md and all charts (needs labels_stats + the results above)
```

| Step | Downloads / streams | Produces | Notes |
|---|---|---|---|
| `labels` | CERT Polska logs, a partial `git clone` of Phishing.Database, Tranco top-1M, one CC release for the long-tail sample | `data/labels.parquet`, `data/labels_stats.json` | raw feeds cached under `data/raw/` |
| `graph` | 22 CC ranks files (~50 GB total, streamed) | `data/graph_features.parquet` | per-release hits cached under `data/graph/`; re-runs skip cached releases |
| `features` | — | `data/features.parquet`, `data/lexical.parquet` | pure-CPU feature build |
| `drift` | — | `results/drift.csv`, `results/cross_source.csv`, `results/feature_drift.json` | ~45 min on 10 cores |
| `attack` | — | `results/attack.json`, `results/attack_round0_examples.csv` | beam search + retraining rounds |
| `scale` | one CC release (~100–133M domains, streamed) | `results/scale.json` | reports throughput and peak RSS |
| `report` | — | `results/SUMMARY.md`, `*.png` charts | reads `data/labels_stats.json` + the `results/*` above |

### Configuration

Overridable via environment variables (see `aph/config.py`):

* `APH_DATA` — data directory (default `./data`, git-ignored).
* `APH_RESULTS` — results directory (default `./results`).
* `APH_CPUS` — worker count. Otherwise taken from the container's cgroup CPU quota, because many
  containers report every host core in `os.cpu_count()` while being throttled to far fewer.

### What is checked in

`results/drift.csv`, `results/cross_source.csv`, `results/feature_drift.json` and the `drift_*.png`
charts are committed, so the drift and cross-source findings above can be inspected without rerunning
anything. `data/` is git-ignored and regenerated by the pipeline; `attack`/`scale`/`report` outputs
are produced by their steps.

## Layout

```
aph/labels.py    CERT Polska + Phishing.Database + Tranco + long tail
aph/graph.py     point-in-time Common Crawl ranks features, long-tail sampling
aph/lexical.py   string features, word segmentation, canonical variants
aph/model.py     detectors, ensembles, canonicalised detector, thresholds, metrics
aph/drift.py     frozen / yearly / monthly regimes, cross-source, feature drift (PSI)
aph/attack.py    tiered attacker, beam search, retraining game
aph/scale.py     web-scale scan with blocklist precision check
aph/report.py    SUMMARY.md and charts
```
