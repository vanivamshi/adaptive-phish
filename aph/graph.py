"""Point-in-time link-graph features from Common Crawl domain-graph *ranks* files.

The ranks file lists every domain in a release (about 120M) with harmonic centrality,
PageRank and host count; it is streamed, never stored. Edges are not used: the earlier
webspam-graph project showed that fresh phishing domains are almost never in the graph,
so edge-based propagation adds little for them at large cost.

Time correctness: a domain with reference time t gets features from the latest release
whose last crawl month is at least GRAPH_LAG_MONTHS before t's month. A domain absent
from that release gets graph_in=0 and NaN ranks.

The earliest release also supplies the `longtail` benign pool: a uniform sample of graph
domains, drawn here so that it is independent of any label.
"""
from __future__ import annotations

import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np
import pandas as pd

from .config import CC_GRAPH_BASE, DATA, GRAPH_LAG_MONTHS, GRAPH_RELEASES, LONGTAIL_RELEASE, SEED, UA
from .util import registered_domain

COLS = ["hc_pos", "hc_val", "pr_pos", "pr_val", "rev", "n_hosts"]


def ranks_url(release: str, base: str = CC_GRAPH_BASE) -> str:
    return f"{base}/{release}/domain/{release}-domain-ranks.txt.gz"


def rev(domain: str) -> str:
    return ".".join(reversed(domain.split(".")))


@contextmanager
def stream_gz(url: str):
    curl = subprocess.Popen(["curl", "-sSfL", "--retry", "5", "--retry-delay", "10", "-A", UA, url],
                            stdout=subprocess.PIPE)
    dec = subprocess.Popen([shutil.which("pigz") or "gzip", "-dc"], stdin=curl.stdout,
                           stdout=subprocess.PIPE, bufsize=1 << 20)
    curl.stdout.close()
    try:
        yield dec.stdout
    except BaseException:
        dec.kill()
        curl.kill()
        raise
    dec.stdout.close()
    rc_dec, rc_curl = dec.wait(), curl.wait()
    if rc_dec or rc_curl:
        raise RuntimeError(f"stream failed (curl={rc_curl}, gunzip={rc_dec}): {url}")


def scan(url: str, wanted_rev: set[str] | None = None, sample_p: float = 0.0, seed: int = SEED,
         chunk: int = 5_000_000) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Rows for `wanted_rev`, plus a Bernoulli(sample_p) sample of all rows."""
    rng = np.random.default_rng(seed)
    hits, sample, n = [], [], 0
    with stream_gz(url) as f:
        for ch in pd.read_csv(f, sep="\t", header=None, names=COLS, skiprows=1, quoting=3,
                              na_filter=False, dtype={"rev": str}, chunksize=chunk):
            n += len(ch)
            if wanted_rev:
                hits.append(ch[ch["rev"].isin(wanted_rev)])
            if sample_p:
                sample.append(ch[rng.random(len(ch)) < sample_p])
    cat = lambda xs: pd.concat(xs, ignore_index=True) if xs else pd.DataFrame(columns=COLS)
    return cat(hits), cat(sample), n


def release_for(ref_month: pd.Series) -> pd.Series:
    """Latest usable release for each 'YYYY-MM' month (earliest release for 'prehistory')."""
    rel = sorted(GRAPH_RELEASES.items(), key=lambda kv: kv[1])
    usable = [(pd.Period(m, "M") + GRAPH_LAG_MONTHS, r) for r, m in rel]

    def pick(m: str) -> str:
        if m == "prehistory":
            return rel[0][0]
        p = pd.Period(m, "M")
        ok = [r for u, r in usable if u <= p]
        return ok[-1] if ok else rel[0][0]

    uniq = {m: pick(m) for m in ref_month.unique()}
    return ref_month.map(uniq)


def longtail_pool(target: int = 1_200_000) -> pd.Series:
    out = DATA / "longtail_pool.parquet"
    if out.exists():
        return pd.read_parquet(out)["domain"]
    release = LONGTAIL_RELEASE
    _, sample, n = scan(ranks_url(release), sample_p=target / 1.2e8)
    doms = sample["rev"].map(lambda r: registered_domain(rev(r))).dropna().drop_duplicates()
    pd.DataFrame({"domain": doms}).to_parquet(out)
    print(f"longtail pool: {len(doms):,} of {n:,} graph domains in {release}", flush=True)
    return doms


def scan_filtered(url: str, wanted_file, out_tsv) -> int:
    """Stream a ranks file and keep rows whose reversed domain is in `wanted_file`, using
    curl | pigz | mawk: a process per release and a C hash lookup, no Python per row."""
    prog = ('NR==FNR{w[$1];next} FNR>1 && ($5 in w){print} '
            'END{print FNR > "/dev/stderr"}')
    cmd = (f"set -o pipefail; curl -sSfL --retry 5 --retry-delay 10 -A '{UA}' '{url}' | "
           f"{shutil.which('pigz') or 'gzip'} -dc | mawk -F'\\t' '{prog}' '{wanted_file}' - > '{out_tsv}'")
    r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"stream failed ({r.returncode}): {url}: {r.stderr[-500:]}")
    return int(r.stderr.strip().split()[-1]) - 1


def build(labels: pd.DataFrame, workers: int = 8) -> pd.DataFrame:
    """graph_* features for every labelled domain, each from its own point-in-time release."""
    out_dir = DATA / "graph"
    out_dir.mkdir(parents=True, exist_ok=True)
    rel = release_for(labels["month"])
    wanted_file = out_dir / "wanted.txt"
    wanted_file.write_text("\n".join(sorted(set(labels["domain"].map(rev)))) + "\n")

    def one(r: str) -> pd.DataFrame:
        p = out_dir / f"{r}.parquet"
        if not p.exists():
            tsv = out_dir / f"{r}.tsv"
            n = scan_filtered(ranks_url(r), wanted_file, tsv)
            hits = pd.read_csv(tsv, sep="\t", header=None, names=COLS, quoting=3, dtype={"rev": str})
            hits.assign(n_rows=n).to_parquet(p)
            tsv.unlink()
            print(f"  {r}: {len(hits):,} labelled domains of {n:,}", flush=True)
        return pd.read_parquet(p).assign(release=r)

    with ThreadPoolExecutor(workers) as ex:
        tables = list(ex.map(one, sorted(set(rel))))
    allr = pd.concat(tables, ignore_index=True)
    allr["domain"] = allr["rev"].map(rev)
    key = pd.DataFrame({"domain": labels["domain"].to_numpy(), "release": rel.to_numpy()})
    m = key.merge(allr[["domain", "release", "hc_pos", "pr_pos", "n_hosts", "n_rows"]],
                  on=["domain", "release"], how="left")
    sizes = allr.groupby("release")["n_rows"].first()
    nv = rel.map(sizes).to_numpy(dtype=float)
    feats = pd.DataFrame(index=labels.index)
    feats["graph_in"] = m["hc_pos"].notna().astype(np.int8).to_numpy()
    # Rank positions normalised by graph size so releases of different size are comparable.
    feats["graph_hc_pct"] = (m["hc_pos"].to_numpy() / nv).astype(np.float32)
    feats["graph_pr_pct"] = (m["pr_pos"].to_numpy() / nv).astype(np.float32)
    feats["graph_log_hosts"] = np.log1p(m["n_hosts"].astype(float)).to_numpy(dtype=np.float32)
    feats["graph_release"] = rel.to_numpy()
    return feats
