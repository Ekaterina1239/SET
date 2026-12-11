"""Figures for the paper (IEEE one-column width, 300 dpi, PNG + PDF).

  fig_discrimination  - alarm rate on faulty code (TPR) vs on fixed code (FPR) per model/prompt;
                        the diagonal = no discrimination (a detector that ignores the code)
  fig_vs_random       - localized recall vs a random guesser that flags the SAME number of
                        lines as the model, for the ±2-line rule and for exact lines
  fig_false_alarms    - categories of false alarms from your annotation CSV (if filled in)
  fig_reason_match    - does the model's reason match the real fix (annotation CSV)
Also writes results/figures_table.csv with TPR, FPR, discrimination and random baselines.

Usage:
  python figures.py                      # all models with results, first 60 bugs
  python figures.py --limit 60 --min-n 20  # hide models with < 20 answers per version
"""
from __future__ import annotations

import argparse
import csv
import json
from math import comb
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.titlesize": 8,
                     "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7})
COL_W = 3.5  # inches, one IEEE column
OUT = Path("results")


def short(model: str, prompt: str) -> str:
    """Readable label for figures, e.g. 'Qwen2.5-Coder 7B (P1)', 'Gemini 3.5-flash-lite (P1)'."""
    name = model.split(":", 1)[1]
    if name.startswith("qwen2.5-coder:"):
        name = "Qwen2.5-Coder " + name.split(":", 1)[1].upper()
    elif name.startswith("gemini-"):
        name = "Gemini " + name[len("gemini-"):]
    return f"{name} ({prompt})"


def p_hit_random(n: int, near: set[int], k: int) -> float:
    """P(at least one of k distinct random lines out of n lies in `near`)."""
    k = max(0, min(k, n))
    m = len(near)
    if k == 0 or m == 0:
        return 0.0
    return 1 - comb(n - m, k) / comb(n, k)


def load(results: Path, items: dict) -> pd.DataFrame:
    rows = []
    for f in results.rglob("*__r0.json"):
        r = json.loads(f.read_text())
        it = items.get(r["id"])
        if it is None or r["variant"] not in ("buggy", "fixed"):
            continue
        p = r.get("parsed") or {}
        flagged = bool(p.get("has_bug"))
        n = len((it["buggy_code"] if r["variant"] == "buggy" else it["fixed_code"]).split("\n"))
        lines = sorted({l for l in p.get("lines", []) if 1 <= l <= n}) if flagged else []
        row = {"model": r["model"], "prompt": r["prompt"], "id": r["id"], "variant": r["variant"],
               "flagged": flagged, "k": len(lines)}
        if r["variant"] == "buggy":
            for tol, tag in ((2, "pm2"), (0, "exact")):
                near = {l for g in it["gt_lines"] for l in range(g - tol, g + tol + 1) if 1 <= l <= n}
                row[f"hit_{tag}"] = flagged and any(l in near for l in lines)
                row[f"rand_{tag}"] = p_hit_random(n, near, len(lines)) if flagged else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def table(df: pd.DataFrame, min_n: int) -> pd.DataFrame:
    out = []
    for (m, p), g in df.groupby(["model", "prompt"]):
        b, f = g[g.variant == "buggy"], g[g.variant == "fixed"]
        if len(b) < min_n or len(f) < min_n:
            continue
        tpr, fpr = b.flagged.mean(), f.flagged.mean()
        out.append({"model": m, "prompt": p, "label": short(m, p), "n_buggy": len(b), "n_fixed": len(f),
                    "TPR_alarm_on_faulty": tpr, "FPR_alarm_on_fixed": fpr, "discrimination_TPR_minus_FPR": tpr - fpr,
                    "recall_pm2": b.hit_pm2.mean(), "random_pm2": b.rand_pm2.mean(),
                    "recall_exact": b.hit_exact.mean(), "random_exact": b.rand_exact.mean(),
                    "mean_lines_flagged": b[b.flagged].k.mean() if b.flagged.any() else 0})
    return pd.DataFrame(out)


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def fig_discrimination(t: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(COL_W, 3.0))
    ax.plot([0, 100], [0, 100], ls="--", lw=0.8, color="grey")
    ax.text(57, 51, "no discrimination", rotation=45, color="grey", fontsize=7,
            ha="center", va="center", rotation_mode="anchor")
    # text sits just below the diagonal, away from the points
    for _, r in t.iterrows():
        local = r.model.startswith("ollama:")
        ax.scatter(r.FPR_alarm_on_fixed * 100, r.TPR_alarm_on_faulty * 100, s=28,
                   marker="o" if local else "s", facecolors="black" if local else "white", edgecolors="black", zorder=3)
        x, y = r.FPR_alarm_on_fixed * 100, r.TPR_alarm_on_faulty * 100
        right = x > 60  # points near the right edge get their label on the left
        ax.annotate(f"{r.label}\n{y:.1f}% / {x:.1f}%", (x, y),
                    xytext=((-6, -8) if y > 90 else (-6, 2)) if right else (6, -2), textcoords="offset points",
                    ha="right" if right else "left", va="center", fontsize=6.5)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.set_xlabel("Alarms on fixed (correct) code, % (false-alarm rate)")
    ax.set_ylabel("Alarms on faulty code, %")
    ax.grid(alpha=0.3, lw=0.5)
    ax.set_aspect("equal")
    save(fig, "fig_discrimination")


def fig_vs_random(t: pd.DataFrame):
    order = sorted(t.label, key=lambda l: (not l.startswith("Qwen"), l))  # Qwen P1, Qwen P2, then cloud models
    t = t.set_index("label").loc[order].reset_index()
    labels = [l.replace("Qwen2.5-Coder ", "Qwen ").replace("3.5-flash-lite", "flash-lite").replace(" (", "\n(")
              for l in t.label]
    x = range(len(labels))
    w = 0.2
    fig, ax = plt.subplots(figsize=(COL_W, 2.6))
    bars = [("recall_pm2", "Model, ±2 lines", "black", None), ("random_pm2", "Random, ±2 lines", "white", None),
            ("recall_exact", "Model, exact line", "grey", None), ("random_exact", "Random, exact line", "white", "///")]
    for i, (col, name, color, hatch) in enumerate(bars):
        ax.bar([xi + (i - 1.5) * w for xi in x], t[col] * 100, w * 0.9, label=name, color=color,
               edgecolor="black", linewidth=0.5, hatch=hatch, zorder=3)
    ax.set_xticks(list(x)); ax.set_xticklabels(labels)
    ax.set_ylabel("Faults localized, %")
    ax.set_ylim(0, 70)
    ax.grid(axis="y", alpha=0.3, lw=0.5, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    # legend above the plot, so it never covers the bars
    ax.legend(ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save(fig, "fig_vs_random")


def annotation_figs():
    files = sorted(OUT.glob("annotate_*.csv"))
    for f in files:
        rows = list(csv.DictReader(f.open(encoding="utf-8-sig")))
        tag = f.stem.replace("annotate_", "")
        cats = pd.Series([r["category"].strip().lower() for r in rows
                          if r["variant"] == "fixed" and r["category"].strip()])
        if not cats.empty:
            c = cats.value_counts()
            fig, ax = plt.subplots(figsize=(COL_W, 0.35 * len(c) + 0.8))
            ax.barh(c.index[::-1], c.values[::-1], color="grey", edgecolor="black", linewidth=0.5)
            for i, v in enumerate(c.values[::-1]):
                ax.text(v + 0.2, i, f"{v} ({100 * v / c.sum():.0f}%)", va="center", fontsize=7)
            ax.set_xlabel(f"False alarms (n = {c.sum()} annotated)")
            ax.set_xlim(0, c.max() * 1.35)
            save(fig, f"fig_false_alarms_{tag}")
        match = pd.Series([r["reason_matches_fix"].strip().lower() for r in rows
                           if r["outcome"].startswith("DETECTED (line ok)") and r["reason_matches_fix"].strip()])
        if not match.empty:
            c = match.value_counts().reindex(["yes", "partly", "no"]).fillna(0).astype(int)
            fig, ax = plt.subplots(figsize=(COL_W, 1.5))
            ax.barh(c.index[::-1], c.values[::-1], color=["white", "grey", "black"], edgecolor="black", linewidth=0.5)
            for i, v in enumerate(c.values[::-1]):
                ax.text(v + 0.2, i, f"{v} ({100 * v / max(c.sum(), 1):.0f}%)", va="center", fontsize=7)
            ax.set_xlim(0, max(c.max(), 1) * 1.35)
            ax.set_xlabel(f"Localized detections: reason matches the fix? (n = {c.sum()})")
            save(fig, f"fig_reason_match_{tag}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=Path("data/dataset.json"))
    ap.add_argument("--results", type=Path, default=Path("results/raw"))
    ap.add_argument("--limit", type=int, default=60, help="use the first N bugs of the dataset")
    ap.add_argument("--min-n", type=int, default=1, help="skip model/prompt with fewer answers per version")
    args = ap.parse_args()
    items = {it["id"]: it for it in json.loads(args.dataset.read_text())[: args.limit]}
    OUT.mkdir(exist_ok=True)
    df = load(args.results, items)
    t = table(df, args.min_n)
    if t.empty:
        raise SystemExit("no results to plot")
    t.to_csv(OUT / "figures_table.csv", index=False)
    pd.set_option("display.width", 200)
    print(t.drop(columns=["model", "prompt"]).round(3).to_string(index=False))
    fig_discrimination(t)
    fig_vs_random(t)
    annotation_figs()


if __name__ == "__main__":
    main()