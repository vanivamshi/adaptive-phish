import gzip
import json

import numpy as np
import pandas as pd

from aph import attack, drift, graph, labels, lexical, model


def test_certpl_unblock_and_registered_domain(tmp_path):
    p = tmp_path / "a.log"
    recs = [("x.evil.pl", "2024-01-02T00:00:00+00:00", "block"),
            ("evil.pl", "2024-01-01T00:00:00+00:00", "block"),
            ("ok.com", "2024-01-01T00:00:00+00:00", "block"),
            ("ok.com", "2024-02-01T00:00:00+00:00", "unblock")]
    p.write_text("\n".join(json.dumps({"RegisterPositionId": i, "DomainAddress": h, "ActionTime": t,
                                       "ActionType": a}) for i, (h, t, a) in enumerate(recs)))
    d = labels.certpl_domains(labels.parse_certpl([p])).set_index("domain")
    assert d.loc["evil.pl", "n_hosts"] == 2
    assert str(d.loc["evil.pl", "ref_time"].date()) == "2024-01-01"
    assert d.loc["ok.com", "unblocked"] and not d.loc["evil.pl", "unblocked"]


def test_build_labels_excludes_popular_unblocked_and_bad_benign():
    t = pd.Timestamp("2025-01-05", tz="UTC")
    certpl = pd.DataFrame({"domain": ["a.com", "pop.com", "u.com"], "ref_time": [t] * 3, "n_hosts": 1,
                           "unblocked": [False, False, True]})
    pdb = pd.DataFrame({"domain": ["b.com", "a.com"], "ref_time": [t, t]})
    tranco = pd.DataFrame({"rank": [1, 2, 200_000], "domain": ["pop.com", "good.com", "b.com"]})
    lab, stats = labels.build(certpl, pdb, tranco, pd.Series(["lt.org", "good.com", "a.com"]))
    got = lab.set_index("domain")
    assert got.loc["a.com", "source"] == "certpl"            # certpl wins over pdb
    assert "pop.com" not in got.index or got.loc["pop.com", "label"] == 0
    assert got.loc["b.com", "label"] == 1                    # malicious, not tranco benign
    assert "u.com" not in got.index                          # unblocked dropped
    assert got.loc["lt.org", "source"] == "longtail"
    assert got.loc["good.com", "source"] == "tranco"         # longtail excludes tranco


def test_release_for_respects_publication_lag():
    rel = graph.release_for(pd.Series(["2025-02", "2025-03", "2025-05", "2020-03"]))
    assert rel.iloc[0] == "cc-main-2024-oct-nov-dec"        # Dec + 2 months = Feb
    assert rel.iloc[1] == "cc-main-2024-oct-nov-dec"
    assert rel.iloc[2] == "cc-main-2025-jan-feb-mar"        # Mar + 2 = May
    assert rel.iloc[3] == "cc-main-2019-20-nov-dec-jan"


def test_scan_filtered(tmp_path):
    src = tmp_path / "r.gz"
    with gzip.open(src, "wt") as f:
        f.write("#hc_pos\thc_val\tpr_pos\tpr_val\thost_rev\tn_hosts\n")
        f.write("1\t0.5\t2\t0.1\tcom.example\t3\n2\t0.4\t1\t0.2\tcom.other\t1\n")
    w = tmp_path / "w.txt"
    w.write_text("com.example\n")
    out = tmp_path / "o.tsv"
    assert graph.scan_filtered(f"file://{src}", w, out) == 2
    assert out.read_text().split("\t")[4] == "com.example"


def test_word_coverage_and_features():
    v = frozenset({"oak", "journal", "home"})
    assert lexical.word_coverage("oakjournalhome", v) == (1.0, 3)
    assert lexical.word_coverage("xqzv", v)[0] == 0.0
    f = lexical.features(["paypal-login24.com", "kwiaty.pl"], ["paypal", "google"], processes=1)
    assert f.loc[0, "lex_brand"] == 1 and f.loc[0, "lex_keywords"] >= 1 and f.loc[0, "lex_digits"] == 2
    assert f.loc[1, "tld"] == "pl" and f.loc[1, "lex_brand"] == 0


def test_drift_schedules_never_train_on_test_month():
    months = [str(pd.Period("2020-03", "M") + k) for k in range(80)]
    for regime in ("frozen", "yearly", "monthly_12m"):
        for tr, te in drift.schedule(months, regime):
            assert max(tr) < min(te)
    mon = drift.schedule(months, "monthly_12m")
    assert all(len(tr) <= 12 for tr, _ in mon)


def test_expand_respects_tiers():
    rng = np.random.default_rng(0)
    c = attack.Cand(0, "paypal-login24", "xyz", "fresh", 0.0, 0, ())
    vocab = ["river", "stone"]
    t1 = attack.expand(c, 1, rng, vocab, 1, 10)
    assert t1 and all(x.lure == 0 and x.usd == 0 and x.graph == "fresh" for x in t1)
    t3 = attack.expand(c, 3, rng, vocab, 1, 10)
    drop = [x for x in t3 if "droplure" in x.moves]
    assert drop and "paypal" not in drop[0].sld and drop[0].lure >= 2
    paid = [x for x in attack.expand(c, 2, rng, vocab, 1, 10) if x.suffix == "com"]
    assert paid and paid[0].usd == attack.PRICE["com"] - 1
    t5 = attack.expand(c, 5, rng, vocab, 1, 10)
    assert any(x.graph == "aged" for x in t5) and any(x.graph == "links" for x in t5)


class _BrandDetector:
    """Flags names containing 'paypal' (score 5) and nothing else."""
    def score(self, df):
        return np.where(df["domain"].str.contains("paypal"), 5.0, -5.0)


def test_attack_finds_cheapest_tier():
    tops = ["google"]
    aged = pd.DataFrame({"domain": ["old.com"], "graph_in": [1], "graph_hc_pct": [0.5],
                         "graph_pr_pct": [0.5], "graph_log_hosts": [1.0]})
    scorer = attack.Scorer(_BrandDetector(), tops, aged, aged)
    targets = pd.DataFrame({"domain": ["paypal-login.xyz", "secure-paypal.top"]})
    res = attack.attack(targets, scorer, 0.0, ["river", "stone"], "score")
    assert res["evaded"].all()
    assert (res["tier"] == 1).all() and (res["lure"] == 0).all()  # typo keeps the lure, costs nothing
    assert res["moves"].str.contains("typo").all()


def test_threshold_and_recall():
    neg = np.arange(1000, dtype=float)
    t = model.threshold_at_fpr(neg, 0.01)
    assert (neg > t).mean() <= 0.011
    y = np.r_[np.zeros(1000), np.ones(10)]
    s = np.r_[neg, np.full(10, 2000.0)]
    assert model.recall_at_fpr(y, s, 0.01) == 1.0
