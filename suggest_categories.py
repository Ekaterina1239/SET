"""Pre-fill SUGGESTIONS for the manual annotation, to make it faster.

It does NOT fill your columns. It adds two helper columns:
  suggested_category   - a guess from keywords in model_reason (context / defensive / style / same_as_buggy)
  suggested_why        - which rule fired
You still read every row and write YOUR decision into `category`
(copy the suggestion if you agree, change it if you do not).
In the paper, report the annotation as manual (the suggestions are only a sorting aid).

Usage:
  python suggest_categories.py --model ollama:qwen2.5-coder:7b
  -> results/annotate_<model>_suggested.csv   (open in Excel, fill `category`, save as
     results/annotate_<model>.csv in UTF-8 CSV format)
"""
import argparse
import csv
import json
import re
from pathlib import Path

RULES = [
    ("context", r"not defined|undefined|not imported|is not provided|not shown|NameError|missing import|"
                r"imported|not available in the|outside (of )?the (provided|given)"),
    ("style", r"naming|docstring|readab|style|unused|redundant|unnecessary|inefficien|performance|duplicate"),
    ("defensive", r"\bNone\b|handle the case|does not handle|not handled|exception|error handling|\btry\b|"
                  r"validat|check (if|whether|for)|edge case|empty (string|list|input)|could fail|might fail|may fail"),
]


def safe(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ollama:qwen2.5-coder:7b")
    ap.add_argument("--prompt", default="P1")
    args = ap.parse_args()

    src = Path("results") / f"annotate_{safe(args.model)}.csv"
    raw = Path("results/raw") / safe(args.model) / args.prompt
    rows = list(csv.DictReader(src.open(encoding="utf-8-sig")))

    def answer(bug_id: str, variant: str) -> dict:
        f = raw / f"{bug_id}__{variant}__r0.json"
        return (json.loads(f.read_text(encoding="utf-8")).get("parsed") or {}) if f.exists() else {}

    counts = {}
    for r in rows:
        r["suggested_category"], r["suggested_why"] = "", ""
        if r["outcome"] != "FALSE ALARM":
            continue
        fixed, buggy = answer(r["id"], "fixed"), answer(r["id"], "buggy")
        reason = r["model_reason"] or ""
        if buggy.get("has_bug") and buggy.get("lines") == fixed.get("lines"):
            same_reason = buggy.get("reason", "").strip() == fixed.get("reason", "").strip()
            r["suggested_category"] = "same_as_buggy"
            r["suggested_why"] = "same lines" + (" and same reason" if same_reason else "") + " as for the buggy version"
        else:
            for cat, pattern in RULES:
                m = re.search(pattern, reason, flags=re.IGNORECASE)
                if m:
                    r["suggested_category"], r["suggested_why"] = cat, f"keyword: '{m.group(0)}'"
                    break
            else:
                r["suggested_category"], r["suggested_why"] = "?", "no rule - decide: wrong or other"
        counts[r["suggested_category"]] = counts.get(r["suggested_category"], 0) + 1

    out = src.with_name(src.stem + "_suggested.csv")
    fields = list(rows[0].keys())
    with out.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")
    print("suggestions for FALSE ALARM rows:", dict(sorted(counts.items(), key=lambda kv: -kv[1])))
    print("Now read each row and write your own decision into the `category` column.")


if __name__ == "__main__":
    main()