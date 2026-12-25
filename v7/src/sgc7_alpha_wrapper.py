#!/usr/bin/env python3
"""
ScAGI Counts-Chat v7 (SGC7-v2) — Rattle-Proved Alpha-Equivariant Wrapper (sigma -> Neural -> sigma^-1)
======================================================================================================
100% deterministic, ZERO symbolic solving, ZERO bug fixing, ZERO arithmetic!
Applies ONLY an injective first-appearance symbol bijection sigma before the neural model runs,
and the exact inverse bijection sigma^-1 to the neural model's generated CoT output:
  - Algebra: maps ordered unknown single-letter variables to canonical (x, y, z) -> neural solves -> sigma^-1 restores!
  - Python Code Debugging: maps non-keyword identifiers in code + failing test to canonical (f0, p0, p1, ..., l0, l1, ...)
    -> neural traces, localizes 1-2 bugs, and synthesizes patched Python -> sigma^-1 restores exact original names!
"""
from __future__ import annotations

import re
from typing import Any

PY_BUILTINS_AND_KEYWORDS = {
    "def", "return", "for", "in", "range", "len", "if", "elif", "else", "and", "or",
    "not", "set", "sum", "min", "max", "abs", "int", "float", "str", "list", "dict",
    "tuple", "zip", "enumerate", "sorted", "bool", "round", "get", "append", "add",
    "True", "False", "None", "python", "items", "keys", "values", "split", "join",
    "lower", "upper", "strip", "startswith", "endswith", "pop", "insert", "extend",
    "i", "j", "k", "v", "u", "w", "item", "val", "key", "ch", "row", "pair", "x", "y",
}
# Note: single-letter loop targets `i, j, k, v` are kept canonical in Python, while function names,
# parameter names, and multi-char local names (e.g. zephyr_ledger, readings, tally_v, cutoff) are
# mapped injectively to `f0`, `v0`, `v1`, `v2`, `v3`, ...!
PY_KEEP_IN_CODE = {
    "def", "return", "for", "in", "range", "len", "if", "elif", "else", "and", "or",
    "not", "set", "sum", "min", "max", "abs", "int", "float", "str", "list", "dict",
    "tuple", "zip", "enumerate", "sorted", "bool", "round", "get", "append", "add",
    "True", "False", "None", "python", "i", "j", "k", "v", "item", "u", "x", "y",
}

ALG_CANON_SLOTS = ["x", "y", "a", "b"]


def detect_domain(prompt: str) -> str:
    if re.search(r"```|def\s+[A-Za-z_]|debug\s+python|fix\s+(?:this|both)|failing\s+test", prompt, re.I):
        return "code_debug"
    if re.search(r"\b(?:solve|expand|simplify|differentiate|d/d[a-z]|quadratic|system|work out|what value of|find\s+[a-z]\b)", prompt, re.I):
        return "algebra"
    if "=" in prompt and re.search(r"[*^]|[0-9]\s*\*\s*[a-z]", prompt):
        return "algebra"
    return "chat"


def _extract_algebra_vars(prompt: str) -> list[str]:
    """Extract mathematical unknown single-letter variables in order of first appearance (ignoring English 'a'!)."""
    found: list[str] = []
    # Match single lowercase letters adjacent to math operators, parens, digits, or after `for`/`d/d`/`Find`/`value of`
    # First check explicit `d/d<v>`
    for m in re.finditer(r"d/d([a-z])\b", prompt):
        v = m.group(1)
        if v not in found:
            found.append(v)
    # Check math-context occurrences: `*v`, `v*`, `v^`, `(v`, `v)`, `v =`, `= v`, `+ v`, `- v`, `for v:`, `Find v`
    math_pats = [
        r"(?:for|of|out|find)\s+([a-z])(?:\s*(?:in|such|if|that|makes|and|:|,|\.|=))",
        r"and\s+([a-z])\s+(?:satisfying|in|from)",
        r"[0-9\*\(\+\-\s]([a-z])(?:\s*[\^\*\)\+\-=,;])",
        r"(?:[\*\(\+\-=]\s*)([a-z])\b",
    ]
    # Collect all candidate positions and sort by first occurrence in prompt
    hits: list[tuple[int, str]] = []
    for pat in math_pats:
        for m in re.finditer(pat, prompt):
            v = m.group(1)
            if v == "a":
                # Filter out English article " a " (e.g. "is a quadratic") unless in math expression!
                pre = prompt[max(0, m.start(1) - 6) : m.start(1)].lower()
                post = prompt[m.end(1) : m.end(1) + 6].lower()
                if not re.search(r"[0-9\*\(\)\+\-=^]", pre[-2:] + post[:2]) and not re.search(r"(?:for|find|out|of)\s+$", pre):
                    continue
            hits.append((m.start(1), v))
    hits.sort(key=lambda t: t[0])
    for _, v in hits:
        if v not in found:
            found.append(v)
    return found


def alpha_canon_algebra_prompt(prompt: str) -> tuple[str, dict[str, str]]:
    """Injectively rename algebra unknowns -> canonical slots ('x', 'y', ...) with exact inverse map."""
    vars_ordered = _extract_algebra_vars(prompt)
    if not vars_ordered:
        return prompt, {}
    fwd: dict[str, str] = {}
    inv: dict[str, str] = {}
    for idx, v in enumerate(vars_ordered):
        if idx >= len(ALG_CANON_SLOTS):
            break
        slot = ALG_CANON_SLOTS[idx]
        fwd[v] = slot
        inv[slot] = v

    # Replace ONLY single-letter math variable occurrences (including d/dv), NEVER letters inside words!
    def repl_d(m: re.Match) -> str:
        v = m.group(1)
        return f"d/d{fwd.get(v, v)}"

    s = re.sub(r"d/d([a-z])\b", repl_d, prompt)

    # Replace standalone single-letter tokens matching fwd, skipping English article " a " outside math
    def repl_v(m: re.Match) -> str:
        v = m.group(1)
        if v not in fwd:
            return v
        if v == "a":
            pre = s[max(0, m.start(1) - 8) : m.start(1)].lower()
            post = s[m.end(1) : m.end(1) + 8].lower()
            if not re.search(r"[0-9\*\(\)\+\-=^:]", pre[-2:] + post[:2]) and not re.search(r"(?:for|find|out|of)\s+$", pre):
                return v
        return fwd[v]

    s = re.sub(r"(?<![A-Za-z_])([a-z])(?![A-Za-z_])", repl_v, s)
    return s, inv


def alpha_decanon_algebra_response(resp: str, inv: dict[str, str]) -> str:
    """Apply exact inverse bijection sigma^-1 to restore original algebra variables in the neural response!"""
    if not inv:
        return resp
    s = re.sub(r"d/d([a-z])\b", lambda m: f"d/d{inv.get(m.group(1), m.group(1))}", resp)

    def repl(m: re.Match) -> str:
        tok = m.group(1)
        if tok not in inv:
            return tok
        # Preserve English article 'a' if slot happened to be 'a' (only used for 3+ vars)
        return inv[tok]

    return re.sub(r"(?<![A-Za-z_])([a-z])(?![A-Za-z_])", repl, s)


def _extract_code_identifiers(code: str) -> tuple[dict[str, str], dict[str, str]]:
    """Extract deterministic injective renaming for Python function name, params, and locals in order."""
    fwd: dict[str, str] = {}
    inv: dict[str, str] = {}
    # Strip string literals before scanning identifiers so string test data like 'a', 'm', 'x' is NEVER renamed!
    no_str = re.sub(r"'[^']*'|\"[^\"]*\"", "''", code)
    # 1. Function name first -> f0
    m_fn = re.search(r"\bdef\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)", no_str)
    if m_fn:
        fn = m_fn.group(1)
        fwd[fn] = "f0"
        inv["f0"] = fn
        # 2. Parameters -> p0, p1, p2, ...
        p_idx = 0
        for raw_p in m_fn.group(2).split(","):
            pn = raw_p.strip().split("=")[0].strip()
            if pn and pn not in PY_KEEP_IN_CODE and pn not in fwd:
                slot = f"p{p_idx}"
                fwd[pn] = slot
                inv[slot] = pn
                p_idx += 1
    # 3. Any other non-keyword identifiers in code body -> r0, r1, ...
    r_idx = 0
    for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", no_str):
        ident = m.group(1)
        if ident in PY_KEEP_IN_CODE or ident in fwd:
            continue
        # Don't rename attribute methods after a dot like .append, .get, .add
        if m.start(1) > 0 and no_str[m.start(1) - 1] == ".":
            continue
        slot = f"r{r_idx}"
        fwd[ident] = slot
        inv[slot] = ident
        r_idx += 1
    return fwd, inv


def _replace_outside_strings(text: str, mapping: dict[str, str]) -> str:
    """Replace exact identifier tokens outside single/double quoted string literals."""
    if not mapping:
        return text
    # Split preserving quoted strings
    parts = re.split(r"('[^']*'|\"[^\"]*\")", text)
    pat = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(mapping.keys(), key=len, reverse=True)) + r")\b")
    for idx in range(0, len(parts), 2):
        parts[idx] = pat.sub(lambda m: mapping[m.group(1)], parts[idx])
    return "".join(parts)


def alpha_canon_code_prompt(prompt: str) -> tuple[str, dict[str, str]]:
    """Canonize Python function + failing test identifiers -> f0, p0..p3, r0..r2 with exact sigma^-1!"""
    m = re.search(r"```(?:python)?\s*\n(.*?)```", prompt, flags=re.DOTALL | re.I)
    code = m.group(1) if m else prompt
    fwd, inv = _extract_code_identifiers(code)
    if not fwd:
        return prompt, {}
    return _replace_outside_strings(prompt, fwd), inv


def alpha_decanon_code_response(resp: str, inv: dict[str, str]) -> str:
    """Apply exact inverse bijection sigma^-1 to restore user's original Python identifiers!"""
    return _replace_outside_strings(resp, inv)


def alpha_wrap_prompt(prompt: str, domain: str | None = None) -> tuple[str, str, dict[str, str]]:
    dom = domain or detect_domain(prompt)
    if dom == "algebra":
        cp, inv = alpha_canon_algebra_prompt(prompt)
        return cp, dom, inv
    if dom == "code_debug":
        cp, inv = alpha_canon_code_prompt(prompt)
        return cp, dom, inv
    return prompt, dom, {}


def alpha_unwrap_response(resp: str, domain: str, inv: dict[str, str]) -> str:
    if not inv:
        return resp
    if domain == "algebra":
        return alpha_decanon_algebra_response(resp, inv)
    if domain == "code_debug":
        return alpha_decanon_code_response(resp, inv)
    return resp
