"""Run the experiment: every model x prompt x bug x variant (buggy / fixed / renamed).

Every answer is saved to its own JSON file immediately, so a crash or a
rate limit never costs you finished calls: re-run the same command and it
continues where it stopped.

Examples:
  python bench.py --models mock:test --limit 5                       # dry run, no API
  python bench.py --models openai:gpt-4o-mini --prompts P1 --limit 10   # pilot: check JSON + cost
  python bench.py --models openai:gpt-4o-mini anthropic:claude-sonnet-4-5 ollama:qwen2.5-coder:7b
  python bench.py --models ollama:qwen2.5-coder:7b --repeats 3 --limit 30   # stability check
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from models import call_model
from prompts import build_prompt

VARIANTS = {"buggy": "buggy_code", "fixed": "fixed_code", "renamed": "renamed_buggy_code"}


class DailyQuotaExhausted(Exception):
    """The provider's per-day limit is used up: stop this model, retrying is pointless."""


def is_daily_quota(e: Exception) -> bool:
    msg = str(e).lower()
    return ("perday" in msg or "per day" in msg) and ("429" in msg or "resource_exhausted" in msg or "quota" in msg)


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def parse_answer(text: str) -> dict | None:
    """Extract {"has_bug": bool, "lines": [int], "reason": str} from a model reply."""
    if not text:
        return None
    candidates = [text]
    m = re.search(r"\{.*\}", text, re.S)  # JSON wrapped in prose or ```json fences
    if m:
        candidates.append(m.group(0))
    for c in candidates:
        try:
            d = json.loads(c)
        except Exception:
            continue
        if not isinstance(d, dict) or "has_bug" not in d:
            continue
        hb = d["has_bug"]
        if isinstance(hb, str):
            hb = hb.strip().lower() in ("true", "yes", "1")
        lines = []
        for x in d.get("lines") or []:
            try:
                lines.append(int(x))
            except (TypeError, ValueError):
                pass
        return {"has_bug": bool(hb), "lines": lines, "reason": str(d.get("reason", ""))}
    return None


def run_one(spec, strategy, item, variant, run, out: Path, retries=4):
    if out.exists():
        return "cached"
    code = item.get(VARIANTS[variant])
    if not code:
        return "no_code"  # e.g. renaming failed for this bug
    system, user = build_prompt(strategy, code, item)
    delay = 5
    for attempt in range(retries + 1):
        try:
            r = call_model(spec, system, user)
            break
        except Exception as e:  # rate limits, timeouts, server errors
            if is_daily_quota(e):
                raise DailyQuotaExhausted(str(e)[:300])
            if attempt == retries:
                print(f"  FAILED {item['id']} {variant}: {e}", file=sys.stderr)
                return "error"
            print(f"  retry in {delay}s ({item['id']} {variant}): {str(e)[:80]}", file=sys.stderr, flush=True)
            time.sleep(delay)
            delay *= 2
    rec = {
        "model": spec, "prompt": strategy, "id": item["id"], "variant": variant, "run": run,
        "raw": r.text, "parsed": parse_answer(r.text),
        "input_tokens": r.input_tokens, "output_tokens": r.output_tokens, "latency_s": r.latency_s,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    return "ok" if rec["parsed"] else "unparsed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=Path("data/dataset.json"))
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--prompts", nargs="+", default=["P1", "P2", "P3"])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--limit", type=int, default=None, help="only the first N bugs (pilot)")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--results", type=Path, default=Path("results/raw"))
    args = ap.parse_args()

    items = json.loads(args.dataset.read_text())
    if args.limit:
        items = items[: args.limit]
    for spec in args.models:
      try:
        for strategy in args.prompts:
            counts: dict[str, int] = {}
            for run in range(args.repeats):
                for item in items:
                    for variant in args.variants:
                        out = args.results / safe(spec) / strategy / f"{item['id']}__{variant}__r{run}.json"
                        s = run_one(spec, strategy, item, variant, run, out)
                        counts[s] = counts.get(s, 0) + 1
                        if s != "cached":
                            print(f"  {item['id']} {variant}: {s}", file=sys.stderr, flush=True)
            print(f"{spec} {strategy}: {counts}", file=sys.stderr)
      except DailyQuotaExhausted as e:
        print(f"\nSTOP {spec}: daily free quota used up. Saved answers are kept; "
              f"run the same command again tomorrow to continue.\n  {e}", file=sys.stderr)


if __name__ == "__main__":
    main()