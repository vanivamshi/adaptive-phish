"""Dated labels at scale.

Malicious, two independent sources:
  * `certpl` (primary, dated): the CERT Polska warning list. Its yearly action logs record
    every block and unblock since March 2020 with a timestamp. A registered domain's
    reference time is the first block of any of its hosts. Domains with any unblock are
    dropped (likely false positives or re-registrations).
  * `pdb` (secondary, global): the Phishing.Database ACTIVE list. Dates come from the first
    weekly git snapshot containing the domain, but the history mixes daily additions with
    bulk re-imports, so these dates are only used to pick the graph release; `pdb` serves
    the cross-source test (does a model trained on one feed find the other feed's domains?).

Benign, two populations:
  * `tranco`: the Tranco top 1M;
  * `longtail`: a uniform sample of registered domains from a Common Crawl web-graph release,
    outside the Tranco 1M. Presumed benign: never on either malicious source.
Benign reference times are drawn from the certpl date distribution, so time-dependent
features (which graph release) are assigned identically for both classes.

The unit is the registered domain (eTLD+1, ICANN suffixes). Malicious domains in the Tranco
top `pop_exclude` are dropped: they are hosting platforms or compromised legitimate sites,
not attacker-registered domains.
"""
from __future__ import annotations

import gzip
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CERTPL_LOG, CERTPL_YEARS, DATA, PDB_FILE, PDB_REPO, SEED, TRANCO_URL
from .util import download, registered_domain


# --- CERT Polska -------------------------------------------------------------------------

def fetch_certpl(raw: Path, refresh: bool = False) -> list[Path]:
    paths = []
    for y in CERTPL_YEARS:
        p = raw / "certpl" / f"actions_{y}.log"
        # Past years are final; the current year is re-downloaded on refresh.
        if refresh or not p.exists():
            download(CERTPL_LOG.format(year=y), p)
        paths.append(p)
    return paths


def parse_certpl(paths: list[Path]) -> pd.DataFrame:
    rows = []
    for p in paths:
        with open(p) as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    rows.append((r["DomainAddress"].lower(), r["ActionTime"], r["ActionType"]))
    df = pd.DataFrame(rows, columns=["host", "time", "action"])
    df["time"] = pd.to_datetime(df["time"], utc=True, format="ISO8601")
    return df


def certpl_domains(actions: pd.DataFrame) -> pd.DataFrame:
    hosts = actions["host"].drop_duplicates()
    reg = pd.Series({h: registered_domain(h) for h in hosts})
    actions = actions.assign(domain=actions["host"].map(reg)).dropna(subset=["domain"])
    unblocked = set(actions.loc[actions["action"] == "unblock", "domain"])
    blocks = actions[actions["action"] == "block"]
    out = blocks.groupby("domain").agg(ref_time=("time", "min"), n_hosts=("host", "nunique")).reset_index()
    out["unblocked"] = out["domain"].isin(unblocked)
    return out


# --- Phishing.Database --------------------------------------------------------------------

def clone(repo_dir: Path) -> Path:
    if not repo_dir.exists():
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--bare", "--filter=blob:none", PDB_REPO, str(repo_dir)], check=True)
    return repo_dir


def weekly_commits(repo_dir: Path, path: str = PDB_FILE) -> pd.DataFrame:
    """Latest commit touching `path` in each ISO week, oldest first."""
    out = subprocess.run(["git", "-C", str(repo_dir), "log", "--format=%H %cI", "--", path],
                         check=True, capture_output=True, text=True).stdout.split("\n")
    df = pd.DataFrame([l.split() for l in out if l.strip()], columns=["sha", "time"])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df["week"] = df["time"].dt.strftime("%G-%V")
    return df.sort_values("time").groupby("week").tail(1).reset_index(drop=True)


def snapshot(repo_dir: Path, sha: str, cache_dir: Path, path: str = PDB_FILE) -> Path:
    """The file at `sha`, gzipped on disk (blobs are fetched lazily from the partial clone)."""
    out = cache_dir / f"{sha}.txt.gz"
    if not out.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        blob = subprocess.run(["git", "-C", str(repo_dir), "show", f"{sha}:{path}"],
                              check=True, capture_output=True).stdout
        tmp = out.with_suffix(".part")
        with gzip.open(tmp, "wb") as f:
            f.write(blob)
        tmp.replace(out)
    return out


def pdb_domains(repo_dir: Path, cache_dir: Path, workers: int = 8) -> tuple[pd.DataFrame, pd.DataFrame]:
    commits = weekly_commits(repo_dir)
    with ThreadPoolExecutor(workers) as ex:
        paths = list(ex.map(lambda s: snapshot(repo_dir, s, cache_dir), commits["sha"]))
    reg: dict[str, str | None] = {}
    first: dict[str, pd.Timestamp] = {}
    seen: set[str] = set()
    sizes = []
    for p, t in zip(paths, commits["time"]):
        with gzip.open(p, "rt", errors="replace") as f:
            hosts = {l.strip().lower() for l in f if l.strip() and not l.startswith("#")}
        new = hosts - seen
        seen |= new
        for h in new:
            d = reg.setdefault(h, registered_domain(h))
            if d is not None and d not in first:
                first[d] = t
        sizes.append({"time": t, "hosts": len(hosts), "new_hosts": len(new)})
    df = pd.DataFrame({"domain": list(first), "ref_time": list(first.values())})
    return df, pd.DataFrame(sizes)


# --- Assembly ----------------------------------------------------------------------------

def load_tranco(path) -> pd.DataFrame:
    tr = pd.read_csv(path, names=["rank", "entry"], compression="zip")
    tr["domain"] = tr["entry"].map(registered_domain)
    return tr.dropna(subset=["domain"]).drop_duplicates("domain")[["rank", "domain"]]


def build(certpl: pd.DataFrame, pdb: pd.DataFrame, tranco: pd.DataFrame, longtail: pd.Series,
          pop_exclude: int = 100_000, seed: int = SEED) -> tuple[pd.DataFrame, dict]:
    popular = set(tranco.loc[tranco["rank"] <= pop_exclude, "domain"])
    all_bad = set(certpl["domain"]) | set(pdb["domain"])
    stats = {
        "certpl_domains": len(certpl),
        "certpl_unblocked_dropped": int(certpl["unblocked"].sum()),
        "certpl_popular_dropped": int(certpl["domain"].isin(popular).sum()),
        "pdb_domains": len(pdb),
        "pdb_popular_dropped": int(pdb["domain"].isin(popular).sum()),
    }
    cp = certpl[~certpl["unblocked"] & ~certpl["domain"].isin(popular)]
    pd_ = pdb[~pdb["domain"].isin(popular) & ~pdb["domain"].isin(set(cp["domain"]))]
    stats["overlap_certpl_pdb"] = int(pdb["domain"].isin(set(cp["domain"])).sum())

    rng = np.random.default_rng(seed)
    dates = cp["ref_time"].to_numpy()
    tset = set(tranco["domain"])
    ben = [("tranco", tranco.loc[~tranco["domain"].isin(all_bad), "domain"]),
           ("longtail", longtail[~longtail.isin(all_bad) & ~longtail.isin(tset)])]
    parts = [cp.assign(label=1, source="certpl")[["domain", "label", "ref_time", "source"]],
             pd_.assign(label=1, source="pdb")[["domain", "label", "ref_time", "source"]]]
    for name, doms in ben:
        doms = doms.drop_duplicates().to_numpy()
        parts.append(pd.DataFrame({"domain": doms, "label": 0, "source": name,
                                   "ref_time": pd.to_datetime(rng.choice(dates, size=len(doms)), utc=True)}))
    labels = pd.concat(parts, ignore_index=True).drop_duplicates("domain", keep="first")
    labels["month"] = labels["ref_time"].dt.strftime("%Y-%m")
    labels = labels.sort_values(["ref_time", "domain"]).reset_index(drop=True)
    stats["counts"] = labels.groupby(["source", "label"]).size().rename("n").reset_index().to_dict("records")
    return labels, stats


def run(refresh: bool = False) -> pd.DataFrame:
    from . import graph
    raw = DATA / "raw"
    tr_path = raw / "tranco.csv.zip"
    if refresh or not tr_path.exists():
        download(TRANCO_URL, tr_path)
    tranco = load_tranco(tr_path)
    print("certpl ...", flush=True)
    certpl = certpl_domains(parse_certpl(fetch_certpl(raw, refresh)))
    print("phishing.database ...", flush=True)
    pdb, sizes = pdb_domains(clone(raw / "pdb.git"), raw / "snapshots")
    sizes.to_csv(DATA / "pdb_snapshot_sizes.csv", index=False)
    longtail = graph.longtail_pool()
    labels, stats = build(certpl, pdb, tranco, longtail)
    labels.to_parquet(DATA / "labels.parquet")
    (DATA / "labels_stats.json").write_text(json.dumps(stats, indent=1, default=str))
    print(json.dumps(stats, indent=1, default=str))
    return labels
