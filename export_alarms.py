"""Export one model's false alarms (and detections) to a CSV for manual annotation.

Usage:
  python export_alarms.py --model ollama:qwen2.5-coder:7b
  -> results/annotate_<model>.csv  (open in Excel, fill the last columns)

Rows: every answer on FIXED code where the model reported a bug (false alarm),
plus every answer on BUGGY code where it reported a bug (to check if the reason
matches the real fix). Columns 'category', 'reason_matches_fix', 'notes' are for you.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from bench import safe

FIELDS = ["id", "variant", "outcome", "model_lines", "gt_lines", "flagged_code", "model_reason",
          "real_fix", "category", "reason_matches_fix", "notes"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="P1")
    ap.add_argument("--dataset", type=Path, default=Path("data/dataset.json"))
    ap.add_argument("--tol", type=int, default=2)
    args = ap.parse_args()

    items = {it["id"]: it for it in json.loads(args.dataset.read_text())}
    folder = Path("results/raw") / safe(args.model) / args.prompt
    rows = []
    for f in sorted(folder.glob("*__r0.json")):
        r = json.loads(f.read_text())
        p, it = r.get("parsed"), items.get(r["id"])
        if not p or not p["has_bug"] or it is None or r["variant"] not in ("buggy", "fixed"):
            continue
        code = (it["fixed_code"] if r["variant"] == "fixed" else it["buggy_code"]).split("\n")
        flagged = " | ".join(f"{n}: {code[n - 1].strip()}" for n in p["lines"] if 1 <= n <= len(code))
        if r["variant"] == "fixed":
            outcome = "FALSE ALARM"
        else:
            near = any(abs(l - g) <= args.tol for l in p["lines"] for g in it["gt_lines"])
            outcome = "DETECTED (line ok)" if near else "DETECTED (wrong line)"
        b = it["buggy_code"].split("\n")
        real_fix = " | ".join(f"{g}: {b[g - 1].strip()}" for g in it["gt_lines"] if 1 <= g <= len(b))
        rows.append({"id": r["id"], "variant": r["variant"], "outcome": outcome,
                     "model_lines": p["lines"], "gt_lines": it["gt_lines"], "flagged_code": flagged,
                     "model_reason": p["reason"], "real_fix": "buggy lines -> " + real_fix,
                     "category": "", "reason_matches_fix": "", "notes": ""})
    rows.sort(key=lambda x: (x["variant"] != "fixed", x["id"]))
    out = Path("results") / f"annotate_{safe(args.model)}.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as fh:  # utf-8-sig opens cleanly in Excel
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    n_fa = sum(r["variant"] == "fixed" for r in rows)
    print(f"wrote {out}: {n_fa} false alarms + {len(rows) - n_fa} detections")


if __name__ == "__main__":
    main()