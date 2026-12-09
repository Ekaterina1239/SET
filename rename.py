"""Semantics-preserving identifier renaming for the memorization check.

Renames a function's parameters and locally bound variables to v1, v2, ...
Line structure is preserved exactly, so ground-truth line numbers stay valid.
Only Name/arg nodes are rewritten (never attributes, keyword-argument names,
globals, builtins, imported names, `self` or `cls`).
"""
from __future__ import annotations

import ast
import builtins
import textwrap

KEEP = {"self", "cls", "_"} | set(dir(builtins))


def _locally_bound(fn: ast.AST) -> set[str]:
    bound, declared_outer, except_names = set(), set(), set()
    for node in ast.walk(fn):
        if isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            declared_outer.update(node.names)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            except_names.add(node.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node is not fn:
            except_names.add(node.name)  # nested defs: keep their names
    return bound - declared_outer - except_names - KEEP


def rename_identifiers(code: str) -> str:
    dedented = textwrap.dedent(code)
    lines_orig = code.split("\n")
    lines_ded = dedented.split("\n")
    # per-line indentation removed by dedent (in bytes; indentation is ASCII)
    shift = [len(o) - len(d) for o, d in zip(lines_orig, lines_ded)]

    tree = ast.parse(dedented)
    fn = next(n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))
    names = sorted(_locally_bound(fn), key=lambda n: (min_pos(fn, n), n))
    mapping = {n: f"v{i}" for i, n in enumerate(names, 1)}
    if not mapping:
        return code

    edits = []  # (line_idx, byte_col, old, new)
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and node.id in mapping:
            edits.append((node.lineno - 1, node.col_offset, node.id, mapping[node.id]))
        elif isinstance(node, ast.arg) and node.arg in mapping:
            edits.append((node.lineno - 1, node.col_offset, node.arg, mapping[node.arg]))

    out = [l.encode("utf-8") for l in lines_orig]
    for li, col, old, new in sorted(edits, key=lambda e: (e[0], -e[1])):
        b = out[li]
        c = col + shift[li]
        if b[c:c + len(old.encode())] != old.encode():
            raise ValueError(f"position mismatch at line {li + 1}")
        out[li] = b[:c] + new.encode() + b[c + len(old.encode()):]
    result = "\n".join(x.decode("utf-8") for x in out)
    ast.parse(textwrap.dedent(result))  # must still parse
    return result


def min_pos(fn, name):
    best = (10 ** 9, 10 ** 9)
    for node in ast.walk(fn):
        if (isinstance(node, ast.Name) and node.id == name) or (isinstance(node, ast.arg) and node.arg == name):
            best = min(best, (node.lineno, node.col_offset))
    return best


if __name__ == "__main__":
    demo = '''    def total(self, items, rate=0.1):
        result = 0
        for it in items:
            result += it.price * (1 + rate)
        return round(result, 2)'''
    print(rename_identifiers(demo))
