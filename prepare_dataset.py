"""Build the review dataset from BugsInPy.

Steps:
  1. Parse every BugsInPy bug patch (buggy -> fixed diff).
  2. Keep bugs whose fix touches exactly one non-test .py file and <= MAX_CHANGED lines.
  3. Fetch the buggy and fixed file from the project's GitHub repo (partial git clone).
  4. Find the single function that contains every changed line, in both versions.
  5. Record ground-truth faulty lines (1-based, relative to the buggy function).
  6. Sample N bugs with a per-project cap and a fixed seed.
  7. Create an identifier-renamed variant of each buggy function (memorization check).

Usage:
  git clone https://github.com/soarsmu/BugsInPy.git
  python prepare_dataset.py --bugsinpy ./BugsInPy --out data/dataset.json
"""
from __future__ import annotations

import argparse
import ast
import json
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from unidiff import PatchSet

from rename import rename_identifiers

MAX_CHANGED = 10      # max changed (added + removed) lines in the fix
MAX_FUNC_LINES = 120  # max length of the buggy function
N_SAMPLE = 150
PER_PROJECT_CAP = 15
SEED = 42


def read_info(path: Path) -> dict:
    info = {}
    for line in path.read_text(errors="replace").splitlines():
        m = re.match(r'\s*(\w+)\s*=\s*"(.*)"', line)
        if m:
            info[m.group(1)] = m.group(2)
    return info


def is_test_path(p: str) -> bool:
    parts = p.lower().split("/")
    name = parts[-1]
    return (
        any(x in ("test", "tests", "testing") for x in parts[:-1])
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
    )


def candidate_bugs(bugsinpy: Path):
    """Yield bugs that pass the patch-level filter."""
    for proj_dir in sorted((bugsinpy / "projects").iterdir()):
        if not proj_dir.is_dir():
            continue
        pinfo = read_info(proj_dir / "project.info")
        for bug_dir in sorted((proj_dir / "bugs").iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 0):
            patch_file = bug_dir / "bug_patch.txt"
            info_file = bug_dir / "bug.info"
            if not patch_file.exists() or not info_file.exists():
                continue
            try:
                patch = PatchSet(patch_file.read_text(errors="replace"))
            except Exception:
                continue
            src_files = [f for f in patch if f.path.endswith(".py") and not is_test_path(f.path)]
            if len(src_files) != 1 or len(patch) != 1:
                continue
            pf = src_files[0]
            if pf.is_added_file or pf.is_removed_file:
                continue
            changed = pf.added + pf.removed
            if changed == 0 or changed > MAX_CHANGED:
                continue
            removed_lines, added_lines, insert_points = [], [], []
            for hunk in pf:
                prev_src = None
                in_replacement = False  # added lines that directly follow removed lines replace them
                for line in hunk:
                    if line.is_removed:
                        removed_lines.append(line.source_line_no)
                        in_replacement = True
                    elif line.is_added:
                        added_lines.append(line.target_line_no)
                        if not in_replacement:
                            # pure insertion: the faulty spot is the buggy line just before it
                            insert_points.append(prev_src if prev_src else hunk.source_start)
                    else:
                        in_replacement = False
                    if line.source_line_no is not None:
                        prev_src = line.source_line_no
            info = read_info(info_file)
            yield {
                "project": proj_dir.name,
                "bug_id": int(bug_dir.name),
                "repo": pinfo.get("github_url", "").rstrip("/"),
                "buggy_commit": info.get("buggy_commit_id"),
                "fixed_commit": info.get("fixed_commit_id"),
                "path": pf.path,
                "removed_lines": removed_lines,
                "added_lines": added_lines,
                "insert_points": insert_points,
                "n_changed": changed,
            }


class RepoCache:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def repo_dir(self, url: str) -> Path:
        name = url.rstrip("/").split("/")[-1]
        d = self.root / name
        if not d.exists():
            subprocess.run(
                ["git", "clone", "--quiet", "--filter=blob:none", "--no-checkout", url + ".git", str(d)],
                check=True,
            )
        return d

    def show(self, url: str, commit: str, path: str) -> str | None:
        d = self.repo_dir(url)
        r = subprocess.run(["git", "-C", str(d), "show", f"{commit}:{path}"], capture_output=True)
        if r.returncode != 0:
            subprocess.run(["git", "-C", str(d), "fetch", "--quiet", "--filter=blob:none", "origin", commit],
                           capture_output=True)
            r = subprocess.run(["git", "-C", str(d), "show", f"{commit}:{path}"], capture_output=True)
            if r.returncode != 0:
                return None
        return r.stdout.decode("utf-8", errors="replace")


def functions_with_qualname(tree: ast.AST):
    """Yield (qualname, node) for every function, including nested ones and methods."""
    stack = [(tree, "")]
    while stack:
        node, prefix = stack.pop()
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                q = f"{prefix}.{child.name}" if prefix else child.name
                if not isinstance(child, ast.ClassDef):
                    yield q, child
                stack.append((child, q))
            else:
                stack.append((child, prefix))


def func_span(node) -> tuple[int, int]:
    start = min([node.lineno] + [d.lineno for d in node.decorator_list])
    return start, node.end_lineno


def innermost_function(tree, lines: list[int]):
    """The smallest function whose span contains all given lines."""
    best = None
    for q, node in functions_with_qualname(tree):
        s, e = func_span(node)
        if all(s <= ln <= e for ln in lines):
            if best is None or (e - s) < (best[2] - best[1]):
                best = (q, s, e, node)
    return best


def enclosing_class(qualname: str, tree) -> str | None:
    parts = qualname.split(".")
    if len(parts) < 2:
        return None
    classes = {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    return parts[-2] if parts[-2] in classes else None


def import_lines(src: str, tree) -> str:
    lines = src.splitlines()
    out = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            out.extend(lines[node.lineno - 1: node.end_lineno])
    return "\n".join(out)


def build_item(c: dict, repos: RepoCache) -> tuple[dict | None, str]:
    buggy_src = repos.show(c["repo"], c["buggy_commit"], c["path"])
    fixed_src = repos.show(c["repo"], c["fixed_commit"], c["path"])
    if buggy_src is None or fixed_src is None:
        return None, "fetch_failed"
    try:
        bt, ft = ast.parse(buggy_src), ast.parse(fixed_src)
    except SyntaxError:
        return None, "syntax_error"

    gt_abs = sorted(set(c["removed_lines"] + c["insert_points"]))
    buggy_touch = sorted(set(c["removed_lines"] + c["insert_points"]))
    bf = innermost_function(bt, buggy_touch)
    if bf is None:
        return None, "not_in_function"
    qual, bs, be, _ = bf
    fixed_touch = c["added_lines"] or []
    ff = None
    for q, node in functions_with_qualname(ft):
        if q == qual:
            s, e = func_span(node)
            if all(s <= ln <= e for ln in fixed_touch):
                ff = (q, s, e, node)
                break
    if ff is None:
        return None, "fixed_function_mismatch"
    if be - bs + 1 > MAX_FUNC_LINES:
        return None, "function_too_long"

    b_lines = buggy_src.splitlines()[bs - 1: be]
    f_lines = fixed_src.splitlines()[ff[1] - 1: ff[2]]
    buggy_code = "\n".join(b_lines)
    fixed_code = "\n".join(f_lines)
    if buggy_code.strip() == fixed_code.strip():
        return None, "identical"
    gt_rel = [ln - bs + 1 for ln in gt_abs if bs <= ln <= be]
    # blank or comment-only lines removed by the fix are not "faulty lines":
    # drop them unless nothing else is left (keeps localization scoring strict)
    def is_code(rel):
        s = b_lines[rel - 1].strip() if 1 <= rel <= len(b_lines) else ""
        return bool(s) and not s.startswith("#")
    gt_code = [ln for ln in gt_rel if is_code(ln)]
    gt_rel = gt_code or gt_rel
    if not gt_rel:
        return None, "no_gt_lines"

    try:
        renamed = rename_identifiers(buggy_code)
    except Exception:
        renamed = None

    return {
        "id": f"{c['project']}-{c['bug_id']}",
        "project": c["project"],
        "bug_id": c["bug_id"],
        "repo": c["repo"],
        "buggy_commit": c["buggy_commit"],
        "fixed_commit": c["fixed_commit"],
        "path": c["path"],
        "function": qual,
        "class_name": enclosing_class(qual, bt),
        "imports": import_lines(buggy_src, bt),
        "buggy_code": buggy_code,
        "fixed_code": fixed_code,
        "renamed_buggy_code": renamed,
        "gt_lines": gt_rel,
        "n_changed": c["n_changed"],
        "fix_only_adds": not c["removed_lines"],
        "category": None,  # fill in manually for RQ4 (see categories in README)
    }, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bugsinpy", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/dataset.json"))
    ap.add_argument("--cache", type=Path, default=Path(".repo_cache"))
    ap.add_argument("--n", type=int, default=N_SAMPLE)
    ap.add_argument("--cap", type=int, default=PER_PROJECT_CAP)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    cands = list(candidate_bugs(args.bugsinpy))
    print(f"patch-level candidates: {len(cands)}", file=sys.stderr)
    repos = RepoCache(args.cache)
    items, reasons = [], Counter()
    for i, c in enumerate(cands, 1):
        try:
            item, why = build_item(c, repos)
        except subprocess.CalledProcessError:
            item, why = None, "clone_failed"
        reasons[why] += 1
        if item:
            items.append(item)
        if i % 25 == 0:
            print(f"  {i}/{len(cands)} processed, {len(items)} eligible", file=sys.stderr)
    print(f"eligible: {len(items)}; reasons: {dict(reasons)}", file=sys.stderr)

    rng = random.Random(args.seed)
    by_proj = defaultdict(list)
    for it in items:
        by_proj[it["project"]].append(it)
    pool = []
    for proj, lst in sorted(by_proj.items()):
        rng.shuffle(lst)
        pool.extend(lst[: args.cap])
    rng.shuffle(pool)
    sample = sorted(pool[: args.n], key=lambda x: (x["project"], x["bug_id"]))
    print(f"sampled: {len(sample)} from {len(by_proj)} projects: "
          f"{dict(Counter(x['project'] for x in sample))}", file=sys.stderr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(sample, indent=2, ensure_ascii=False))
    (args.out.parent / "eligible_all.json").write_text(json.dumps(items, indent=2, ensure_ascii=False))
    print(f"wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
