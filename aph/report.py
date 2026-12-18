"""results/SUMMARY.md and charts from the experiment outputs."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .config import DATA, RESULTS  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # fixed categorical order
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax, title: str, ylabel: str):
    ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8)


def _lines(ax, frame: pd.DataFrame, x: str, y: str, by: str, order: list[str], labels: dict | None = None):
    """One line per entity, colour fixed by entity order, names at the line ends."""
    for i, key in enumerate(order):
        g = frame[frame[by] == key].sort_values(x)
        if g.empty:
            continue
        ax.plot(g[x], g[y], color=SERIES[i], linewidth=2, label=(labels or {}).get(key, key))
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="best")


def drift_charts(d: pd.DataFrame) -> list[str]:
    out = []
    d = d.copy()
    d["t"] = pd.PeriodIndex(d["month"], freq="M").to_timestamp()
    ens = d[d["detector"] == "ens"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    _lines(ax, ens, "t", "recall@1%", "regime", ["frozen", "yearly", "monthly_12m"],
           {"frozen": "frozen (trained on 2020-21)", "yearly": "retrained yearly",
            "monthly_12m": "retrained monthly, 12-month window"})
    _style(ax, "Recall per month at a threshold fixed at 1% FPR during training (ensemble)", "recall")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(RESULTS / "drift_regimes.png", dpi=150)
    out.append("drift_regimes.png")

    fig, ax = plt.subplots(figsize=(8, 3.6))
    m = d[d["regime"] == "monthly_12m"]
    _lines(ax, m, "t", "recall@1%", "detector", ["gbm:lex", "gbm:graph", "ngram", "ens"],
           {"gbm:lex": "lexical", "gbm:graph": "graph ranks", "ngram": "char n-grams", "ens": "ensemble"})
    _style(ax, "Retrained monthly: recall at 1% FPR by detector", "recall")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(RESULTS / "drift_detectors.png", dpi=150)
    out.append("drift_detectors.png")

    fig, ax = plt.subplots(figsize=(8, 3.2))
    _lines(ax, ens, "t", "fpr@1%", "regime", ["frozen", "yearly", "monthly_12m"],
           {"frozen": "frozen", "yearly": "retrained yearly", "monthly_12m": "retrained monthly"})
    ax.axhline(0.01, color=TEXT2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(ens["t"].min(), 0.0105, "target 1%", color=TEXT2, fontsize=8, va="bottom")
    _style(ax, "Realised false positive rate per month at that threshold (ensemble)", "FPR")
    fig.tight_layout()
    fig.savefig(RESULTS / "drift_fpr.png", dpi=150)
    out.append("drift_fpr.png")
    plt.close("all")
    return out


def attack_charts(a: dict) -> list[str]:
    out = []
    r0 = pd.DataFrame(a["round0"])
    tiers = [c for c in r0.columns if c.startswith("evaded<= ")]
    sc = r0[r0["attacker"] == "score"].set_index("detector")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    names = {"gbm:lex": "lexical", "gbm:main": "lexical+graph", "ngram": "char n-grams", "ens": "ensemble"}
    for i, det in enumerate(["gbm:lex", "gbm:main", "ngram", "ens"]):
        if det in sc.index:
            ax.plot(range(1, len(tiers) + 1), sc.loc[det, tiers].to_numpy(float), color=SERIES[i],
                    linewidth=2, marker="o", markersize=5, label=names[det])
    ax.set_xticks(range(1, len(tiers) + 1), [t.replace("evaded<= ", "") for t in tiers])
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    ax.set_ylim(0, 1)
    _style(ax, "Round 0: share of flagged domains the attacker gets past, by highest move tier allowed",
           "evaded (cumulative)")
    fig.tight_layout()
    fig.savefig(RESULTS / "attack_tiers.png", dpi=150)
    out.append("attack_tiers.png")

    rows = []
    for defence, rs in a["games"].items():
        for r in rs:
            rows.append({"defence": defence, **{k: v for k, v in r.items() if not isinstance(v, dict)}})
    g = pd.DataFrame(rows)
    for col, title, fname, ylab in [
        ("B_evaded_overall", "Held-out campaign domains that end up unflagged after the attack, per round",
         "attack_rounds_evasion.png", "evaded"),
        ("fpr_wordy_benign", "Cost to legitimate traffic: FPR on benign dictionary-word names, per round",
         "attack_rounds_fpr.png", "FPR")]:
        fig, ax = plt.subplots(figsize=(8, 3.2))
        _lines(ax, g, "round", col, "defence", ["reactive", "proactive+reactive"],
               {"reactive": "reactive retraining", "proactive+reactive": "proactive augmentation + reactive"})
        ax.set_xticks(sorted(g["round"].unique()))
        ax.set_xlabel("round", color=TEXT2)
        if col == "B_evaded_overall":
            ax.set_ylim(0, 1)
        _style(ax, title, ylab)
        fig.tight_layout()
        fig.savefig(RESULTS / fname, dpi=150)
        out.append(fname)
    plt.close("all")
    return out


def _pct(x, digits=1):
    return "—" if pd.isna(x) else f"{100 * x:.{digits}f}%"


def run() -> None:
    lines = ["# adaptive-phish results", ""]
    stats = json.loads((DATA / "labels_stats.json").read_text())
    lines += ["## Data", "", pd.DataFrame(stats["counts"]).to_markdown(index=False), ""]

    d = pd.read_csv(RESULTS / "drift.csv")
    drift_charts(d)
    d["year"] = d["month"].str[:4]
    t = (d.groupby(["regime", "detector", "year"])[["recall@1%", "fpr@1%", "auc"]].mean()
         .reset_index())
    piv = t.pivot_table(index=["regime", "detector"], columns="year", values="recall@1%")
    lines += ["## Drift: mean monthly recall at the frozen 1%-FPR threshold", "",
              piv.map(_pct).to_markdown(), ""]
    piv = t.pivot_table(index=["regime", "detector"], columns="year", values="fpr@1%")
    lines += ["## Drift: mean monthly realised FPR at that threshold (target 1%)", "",
              piv.map(lambda x: _pct(x, 2)).to_markdown(), ""]
    fr = d[(d["regime"] == "frozen") & (d["detector"] == "ens")]
    lines += ["Frozen ensemble by model age (months since training data ended):", "",
              fr.groupby(pd.cut(fr["model_age"], [0, 6, 12, 24, 36, 48, 60]), observed=True)["recall@1%"]
              .mean().map(_pct).to_frame().to_markdown(), ""]
    nov = d[(d["regime"] == "monthly_12m") & (d["detector"] == "ens")][["month", "novel_tld_share", "recall@1%"]]
    lines += [f"Correlation, monthly retraining: share of malicious on TLDs rare in the training window "
              f"vs recall: {nov['novel_tld_share'].corr(nov['recall@1%']):.2f}", ""]

    cs = pd.read_csv(RESULTS / "cross_source.csv")
    piv = cs[cs["detector"] == "ens"].pivot_table(index="train", columns="test", values="recall@1%")
    lines += ["## Cross-source transfer (ensemble, recall at 1% FPR)", "", piv.map(_pct).to_markdown(), ""]

    fd = json.loads((RESULTS / "feature_drift.json").read_text())
    psi = pd.DataFrame(fd["psi_vs_2020_21"]).T
    top = psi.mean().sort_values(ascending=False).head(6).index
    lines += ["## Feature drift of malicious domains (PSI vs 2020-21; >0.25 = large)", "",
              psi[top].round(2).to_markdown(), ""]
    tl = pd.DataFrame({y: pd.Series(v).head(5).map(lambda x: f"{100 * x:.0f}%").reset_index()
                       .apply(lambda r: f"{r['index']} {r.iloc[1]}", axis=1).to_list()
                       for y, v in fd["top_tlds"].items()})
    lines += ["Top TLDs of malicious domains by year:", "", tl.to_markdown(index=False), ""]

    a = json.loads((RESULTS / "attack.json").read_text())
    attack_charts(a)
    lines += ["## Adaptive attacker", "", "Setup: " + ", ".join(f"{k}={v}" for k, v in a["setup"].items()), ""]
    r0 = pd.DataFrame(a["round0"])
    cols = ["detector", "attacker"] + [c for c in r0.columns if c.startswith("evaded<=")] + \
        ["mean_usd_if_evaded", "keeps_lure_if_evaded", "mean_queries"]
    lines += ["Round 0 (no adaptation by the defender yet), on flagged held-out domains:", "",
              r0[cols].to_markdown(index=False, floatfmt=".3f"), ""]
    for defence, rs in a["games"].items():
        g = pd.DataFrame(rs)
        keep = ["round", "B_evaded_overall"] + [c for c in g.columns if c.startswith("B_evaded<=")] + \
            ["B_mean_usd_if_evaded", "B_keeps_lure_if_evaded", "clean_test_recall", "fpr_benign_test",
             "fpr_wordy_benign"]
        lines += [f"Game, defence = {defence}:", "", g[keep].to_markdown(index=False, floatfmt=".3f"), "",
                  "Moves used by successful evasions per round: " +
                  "; ".join(f"r{r['round']}: " + ", ".join(f"{k} {v}" for k, v in r["moves_B"].items())
                            for r in rs), ""]

    p = RESULTS / "scale.json"
    if p.exists():
        s = json.loads(p.read_text())
        lines += ["## Web-scale scan", "",
                  f"{s['domains_scored']:,} domains of {s['release']} scored in {s['wall_seconds'] / 60:.1f} min "
                  f"({s['throughput_per_s']:,.0f}/s; stage seconds {', '.join(f'{k} {v:.0f}' for k, v in s['stage_seconds'].items())}; "
                  f"peak RSS {s['peak_rss_gb']:.1f} GB).", "",
                  "Alerts at thresholds set on training-period benign: " +
                  ", ".join(f"{k}: {v:,} ({100 * s['alerts_share'][k]:.2f}%)" for k, v in s["alerts_at_threshold"].items()), "",
                  pd.DataFrame(s["top_k_precision_proxy"]).T.to_markdown(floatfmt=".3f"), "",
                  f"Domains in the top 100k that CERT Polska blocked only after the training window: "
                  f"{s['future_hits_in_top_100k']:,}", ""]
    (RESULTS / "SUMMARY.md").write_text("\n".join(lines))
    print("\n".join(lines))
