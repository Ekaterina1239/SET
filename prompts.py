"""The three prompting strategies (P1 zero-shot, P2 checklist, P3 context)."""
from __future__ import annotations

SYSTEM = (
    "You are an experienced Python code reviewer. You review a single function and "
    "report only real defects that would make the code behave incorrectly. "
    "Style issues, missing docstrings, naming and performance are NOT defects. "
    "If the function is correct, say so: answering that there is no bug is a valid and common answer."
)

OUTPUT_SPEC = (
    "Answer with a single JSON object and nothing else, in this exact format:\n"
    '{"has_bug": true or false, "lines": [line numbers of the faulty lines, empty if no bug], '
    '"reason": "one or two sentences"}'
)

CHECKLIST = (
    "Check the function systematically for these defect types:\n"
    "1. Wrong condition or logic (inverted or incomplete if/while conditions, wrong operator).\n"
    "2. Missing boundary or edge case (empty input, zero, last element, off-by-one).\n"
    "3. None / type handling (value may be None, wrong type, missing conversion).\n"
    "4. Wrong API use or argument (wrong function, wrong or missing argument, wrong order).\n"
    "5. Wrong value or assignment (wrong variable, constant, return value or default)."
)


def number_lines(code: str) -> str:
    lines = code.split("\n")
    width = len(str(len(lines)))
    return "\n".join(f"{i:>{width}} | {line}" for i, line in enumerate(lines, 1))


def build_prompt(strategy: str, code: str, item: dict | None = None) -> tuple[str, str]:
    """Return (system, user) messages for strategy P1, P2 or P3."""
    body = number_lines(code)
    parts = ["Review the following Python function. Line numbers are shown on the left."]
    if strategy == "P3" and item is not None:
        ctx = [f"File: {item.get('path', 'unknown')}"]
        if item.get("class_name"):
            ctx.append(f"Enclosing class: {item['class_name']}")
        if item.get("imports"):
            ctx.append("Module imports:\n" + item["imports"])
        parts.append("Context:\n" + "\n".join(ctx))
    parts.append("```python\n" + body + "\n```")
    if strategy == "P2":
        parts.append(CHECKLIST)
    elif strategy not in ("P1", "P3"):
        raise ValueError(f"unknown prompt strategy {strategy}")
    parts.append(OUTPUT_SPEC)
    return SYSTEM, "\n\n".join(parts)
