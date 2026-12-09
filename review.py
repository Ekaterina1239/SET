"""Local CLI reviewer: review one Python function with an LLM.

Uses the same prompts and answer format as the experiment, so the paper's
best configuration can be reused directly. With an ollama: model, the code
never leaves your machine.

Examples:
  python review.py my_function.py --model ollama:qwen2.5-coder:7b
  cat snippet.py | python review.py - --model ollama:qwen2.5-coder:7b --prompt P1
"""
from __future__ import annotations

import argparse
import sys

from bench import parse_answer
from models import call_model
from prompts import build_prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", help="Python file with the function to review, or - for stdin")
    ap.add_argument("--model", default="ollama:qwen2.5-coder:7b")
    ap.add_argument("--prompt", default="P2", choices=["P1", "P2", "P3"])
    args = ap.parse_args()

    code = sys.stdin.read() if args.file == "-" else open(args.file, encoding="utf-8").read()
    system, user = build_prompt(args.prompt, code.rstrip("\n"), {"path": args.file})
    r = call_model(args.model, system, user)
    ans = parse_answer(r.text)
    if ans is None:
        print("Could not parse the model's answer:\n" + r.text)
        sys.exit(2)
    lines = code.split("\n")
    if not ans["has_bug"]:
        print(f"No defect found ({args.model}, {r.latency_s}s).")
        return
    print(f"Possible defect ({args.model}, {r.latency_s}s): {ans['reason']}")
    for ln in ans["lines"]:
        if 1 <= ln <= len(lines):
            print(f"  line {ln}: {lines[ln - 1].strip()}")
    sys.exit(1)


if __name__ == "__main__":
    main()
