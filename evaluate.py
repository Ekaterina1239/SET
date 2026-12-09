"""Score every saved answer and produce the paper's tables and figures.

Scoring (per answer):
  buggy / renamed input
    has_bug and a reported line within +-TOL of a ground-truth line -> TP  (detected + localized)
    has_bug but no reported line near ground truth                   -> MISLOC (detected, wrong place)
    no bug reported                                                  -> FN
  fixed input
    has_bug -> FP (false alarm) ;  no bug -> TN
  unparseable reply -> UNPARSED (counted as a miss / no alarm, and reported separately)

Outputs in results/:
  scored.csv            one row per answer
  summary.csv           one row per model x prompt  (Table 1 / Table 2)
  memorization.csv      recall original vs renamed  (Table 3)
  mcnemar.csv           pairwise tests on localized detection
  by_category.csv       recall per bug category (if categories are filled in)
  stability.csv         agreement across repeated runs (if --repeats was used)
  tables.tex            LaTeX versions of the main tables
  fig_recall_vs_fpr.png / fig_categories.png

Usage:  python evaluate.py [--tol 2]
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models import cost_usd

RNG = np.random.default_rng(42)


def outcome(rec: dict, gt: list[int], tol: int) -> str:
    p = rec.get("parsed")
    if p is None:
        return "UNPARSED"
    if rec["variant"] == "fixed":
        return "FP" if p["has_bug"] else "TN"
    if not p["has_bug"]:
        return "FN"
    near = any(abs(l - g) <= tol for l in p["lines"] for g in gt)
    return "TP" if near else "MISLOC"


def boot_ci(x: np.ndarray, n=2000):
    if len(x) == 0:
        return (np.nan, np.nan)
    means = RNG.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    from scipy.stats import binomtest
    b01 = int(((a == 1) & (b == 0)).sum())
    b10 = int(((a == 0) & (b == 1)).sum())
    n = b01 + b10
    p = 1.0 if n == 0 else binomtest(b01, n, 0.5).pvalue
    return b01, b10, p


def load(results: Path, dataset: Path, tol: int) -> pd.DataFrame:
    items = {it["id"]: it for it in json.loads(dataset.read_text())}
    rows = []
    for f in results.rglob("*.json"):
        rec = json.loads(f.read_text())
        it = items.get(rec["id"])
        if it is None:
            continue
        rows.append({
            "model": rec["model"], "prompt": rec["prompt"], "id": rec["id"], "variant": rec["variant"],
            "run": rec.get("run", 0), "project": it["project"], "category": it.get("category"),
            "outcome": outcome(rec, it["gt_lines"], tol),
            "input_tokens": rec.get("input_tokens"), "output_tokens": rec.get("output_tokens"),
            "latency_s": rec.get("latency_s"), "cost_usd": cost_usd(rec["model"], rec),
        })
    if not rows:
        raise SystemExit(f"no results found in {results}")
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    d0 = df[df.run == 0]
    for (m, p), g in d0.groupby(["model", "prompt"]):
        b = g[g.variant == "buggy"]
        f = g[g.variant == "fixed"]
        tp = (b.outcome == "TP").to_numpy().astype(float)
        det = b.outcome.isin(["TP", "MISLOC"]).to_numpy().astype(float)
        fp = (f.outcome == "FP").to_numpy().astype(float)
        n_flags = int(det.sum() + fp.sum())
        precision = tp.sum() / n_flags if n_flags else np.nan
        recall = tp.mean() if len(tp) else np.nan
        f1 = 2 * precision * recall / (precision + recall) if precision and recall else np.nan
        r_lo, r_hi = boot_ci(tp)
        f_lo, f_hi = boot_ci(fp)
        out.append({
            "model": m, "prompt": p, "n_buggy": len(b), "n_fixed": len(f),
            "recall": recall, "recall_ci_lo": r_lo, "recall_ci_hi": r_hi,
            "detect_rate": det.mean() if len(det) else np.nan,
            "mislocalized": (b.outcome == "MISLOC").mean() if len(b) else np.nan,
            "fpr": fp.mean() if len(fp) else np.nan, "fpr_ci_lo": f_lo, "fpr_ci_hi": f_hi,
            "precision": precision, "f1": f1,
            "unparsed_rate": (g.outcome == "UNPARSED").mean(),
            "mean_latency_s": g.latency_s.mean(),
            "cost_per_review_usd": g.cost_usd.mean() if g.cost_usd.notna().any() else np.nan,
        })
    return pd.DataFrame(out).sort_values(["recall"], ascending=False)


def memorization(df: pd.DataFrame) -> pd.DataFrame:
    d0 = df[(df.run == 0) & df.variant.isin(["buggy", "renamed"])]
    out = []
    for (m, p), g in d0.groupby(["model", "prompt"]):
        piv = g.pivot_table(index="id", columns="variant", values="outcome", aggfunc="first").dropna()
        if piv.empty or "renamed" not in piv:
            continue
        a = (piv["buggy"] == "TP").to_numpy().astype(int)
        r = (piv["renamed"] == "TP").to_numpy().astype(int)
        b01, b10, pv = mcnemar_exact(a, r)
        out.append({"model": m, "prompt": p, "n": len(piv), "recall_original": a.mean(),
                    "recall_renamed": r.mean(), "delta_pp": 100 * (a.mean() - r.mean()),
                    "only_original": b01, "only_renamed": b10, "mcnemar_p": pv})
    return pd.DataFrame(out)


def mcnemar_pairs(df: pd.DataFrame, min_n: int = 10) -> pd.DataFrame:
    d0 = df[(df.run == 0) & (df.variant == "buggy")].copy()
    d0["cfg"] = d0.model + " / " + d0.prompt
    counts = d0.groupby("cfg").id.nunique()
    keep = counts[counts >= min_n].index
    skipped = sorted(set(counts.index) - set(keep))
    if skipped:
        print(f"McNemar: skipped configs with < {min_n} bugs: {skipped}")
    d0 = d0[d0.cfg.isin(keep)]
    piv = d0.pivot_table(index="id", columns="cfg", values="outcome", aggfunc="first")
    out = []
    for a, b in itertools.combinations(piv.columns, 2):
        sub = piv[[a, b]].dropna()
        x = (sub[a] == "TP").to_numpy().astype(int)
        y = (sub[b] == "TP").to_numpy().astype(int)
        b01, b10, p = mcnemar_exact(x, y)
        out.append({"config_a": a, "config_b": b, "n": len(sub), "a_only": b01, "b_only": b10, "p_value": p})
    res = pd.DataFrame(out)
    if not res.empty:  # Holm correction for many comparisons
        order = res.p_value.argsort().to_numpy()
        m = len(res)
        adj = np.empty(m)
        running = 0.0
        for rank, idx in enumerate(order):
            running = max(running, min(1.0, (m - rank) * res.p_value.iloc[idx]))
            adj[idx] = running
        res["p_holm"] = adj
    return res


def by_category(df: pd.DataFrame) -> pd.DataFrame:
    d = df[(df.run == 0) & (df.variant == "buggy") & df.category.notna()]
    if d.empty:
        return pd.DataFrame()
    return (d.assign(tp=(d.outcome == "TP").astype(float))
             .groupby(["model", "prompt", "category"]).tp.agg(["mean", "count"])
             .rename(columns={"mean": "recall", "count": "n"}).reset_index())


def stability(df: pd.DataFrame) -> pd.DataFrame:
    if df.run.nunique() < 2:
        return pd.DataFrame()
    out = []
    for (m, p, v), g in df.groupby(["model", "prompt", "variant"]):
        per_item = g.groupby("id").outcome.nunique()
        if g.run.nunique() > 1:
            out.append({"model": m, "prompt": p, "variant": v,
                        "share_identical_across_runs": (per_item == 1).mean(), "n": len(per_item)})
    return pd.DataFrame(out)


def figures(summary: pd.DataFrame, cats: pd.DataFrame, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    markers = {"P1": "o", "P2": "s", "P3": "^"}
    for m, g in summary.groupby("model"):
        local = m.startswith("ollama:")
        for _, r in g.iterrows():
            ax.scatter(r.fpr * 100, r.recall * 100, marker=markers.get(r.prompt, "o"),
                       facecolors="none" if local else None, edgecolors="black" if local else None,
                       label=f"{m.split(':', 1)[1]} {r.prompt}", s=45)
    ax.set_xlabel("False-alarm rate on fixed code (%)")
    ax.set_ylabel("Bugs detected and localized (%)")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6, loc="best")
    fig.tight_layout()
    fig.savefig(out / "fig_recall_vs_fpr.png", dpi=300)
    plt.close(fig)

    if not cats.empty:
        best = cats[cats.prompt == cats.prompt.mode().iat[0]]
        piv = best.pivot_table(index="category", columns="model", values="recall")
        ax = (piv * 100).plot.bar(figsize=(5.5, 3.2), rot=20)
        ax.set_ylabel("Recall (%)")
        ax.legend(fontsize=6)
        plt.tight_layout()
        plt.savefig(out / "fig_categories.png", dpi=300)
        plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results/raw"))
    ap.add_argument("--dataset", type=Path, default=Path("data/dataset.json"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--tol", type=int, default=2, help="line tolerance for localization")
    ap.add_argument("--min-n", type=int, default=10,
                    help="McNemar: only compare configs with at least this many bugs")
    args = ap.parse_args()

    df = load(args.results, args.dataset, args.tol)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "scored.csv", index=False)
    summary = summarize(df)
    mem = memorization(df)
    pairs = mcnemar_pairs(df, args.min_n)
    cats = by_category(df)
    stab = stability(df)
    for name, t in [("summary", summary), ("memorization", mem), ("mcnemar", pairs),
                    ("by_category", cats), ("stability", stab)]:
        if not t.empty:
            t.to_csv(args.out / f"{name}.csv", index=False)

    cols = ["model", "prompt", "recall", "detect_rate", "fpr", "precision", "f1",
            "mean_latency_s", "cost_per_review_usd"]
    tex = summary[cols].to_latex(index=False, float_format="%.2f", na_rep="--")
    if not mem.empty:
        tex += "\n" + mem[["model", "prompt", "recall_original", "recall_renamed", "delta_pp", "mcnemar_p"]] \
            .to_latex(index=False, float_format="%.2f")
    (args.out / "tables.tex").write_text(tex)
    figures(summary, cats, args.out)

    pd.set_option("display.width", 160)
    print(summary[cols].round(3).to_string(index=False))
    if not mem.empty:
        print("\nMemorization check:\n", mem.round(3).to_string(index=False))
    print(f"\nwrote tables and figures to {args.out}/")


if __name__ == "__main__":
    main()