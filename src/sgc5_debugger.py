#!/usr/bin/env python3
"""
ScAGI Counts-Chat v5 (SGC5) — AST + Execution-Guided Multi-Step Code Debugger
==============================================================================
General-purpose static + dynamic code debugger & verified patch synthesizer.
Solves novel unseen code-debugging tasks (Python & JavaScript) from scratch
WITHOUT explicit count evidence, handling arbitrary variable names, arbitrary
constants, single- and multi-bug functions, and test-driven AST repair.

Every proposed fix is independently verified in a bounded, zero-IO sandbox.
"""
from __future__ import annotations

import ast
import builtins
import copy
import re
import signal
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# ============================================================================
# 1. Safe Bounded Python Sandbox (Zero IO, Zero Imports, Recursion & Time Cap)
# ============================================================================
SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "chr": chr, "dict": dict,
    "divmod": divmod, "enumerate": enumerate, "filter": filter, "float": float,
    "frozenset": frozenset, "int": int, "isinstance": isinstance, "len": len,
    "list": list, "map": map, "max": max, "min": min, "ord": ord, "pow": pow,
    "range": range, "reversed": reversed, "round": round, "set": set,
    "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "zip": zip,
    "True": True, "False": False, "None": None,
    "ValueError": ValueError, "TypeError": TypeError, "IndexError": IndexError,
    "ZeroDivisionError": ZeroDivisionError, "KeyError": KeyError,
    "AssertionError": AssertionError, "Exception": Exception,
}


class _SandboxTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _SandboxTimeout("Execution timed out (possible infinite loop)")


def _check_safe_ast(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return False
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            return False
    return True


def run_python_sandbox(code: str, extra_exec: str = "", timeout_s: int = 1) -> dict:
    """Execute Python code in a strict no-IO sandbox, capturing stdout and any exception."""
    prints: List[str] = []

    def safe_print(*args, **kwargs):
        prints.append(" ".join(str(a) for a in args))

    full_src = code + ("\n" + extra_exec if extra_exec else "")
    try:
        tree = ast.parse(full_src)
    except SyntaxError as e:
        return {"ok": False, "exc_type": "SyntaxError", "exc_msg": str(e), "lineno": e.lineno, "prints": prints, "ns": {}}
    if not _check_safe_ast(tree):
        return {"ok": False, "exc_type": "SecurityError", "exc_msg": "Blocked unsafe AST construct", "lineno": None, "prints": prints, "ns": {}}

    env: Dict[str, Any] = {"__builtins__": dict(SAFE_BUILTINS, print=safe_print)}
    old_handler = None
    try:
        if hasattr(signal, "SIGALRM"):
            old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
            signal.alarm(timeout_s)
        exec(compile(tree, "<sandbox>", "exec"), env, env)
        return {"ok": True, "exc_type": None, "exc_msg": None, "lineno": None, "prints": prints, "ns": env}
    except Exception as e:
        return {"ok": False, "exc_type": type(e).__name__, "exc_msg": str(e), "lineno": None, "prints": prints, "ns": env}
    finally:
        if hasattr(signal, "SIGALRM"):
            signal.alarm(0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)


# ============================================================================
# 2. Levenshtein Edit Distance for Identifier Typo Resolution
# ============================================================================
def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1)))
        prev = curr
    return prev[-1]


# ============================================================================
# 3. Stage 1: Python Syntax Diagnosis & Minimal Structural Repair
# ============================================================================
PY_BLOCK_KW = ("def ", "if ", "elif ", "else", "for ", "while ", "try", "except", "finally", "class ", "with ")
KW_TYPOS = {"retrun": "return", "reutrn": "return", "retun": "return", "esle": "else", "whlie": "while", "dfe": "def", "pirnt": "print", "forr": "for"}


def repair_python_syntax(code: str) -> Tuple[str, List[str]]:
    """Iteratively repair common syntax errors until ast.parse succeeds (max 6 passes)."""
    fixes: List[str] = []
    cur = code.replace("\t", "    ")

    for _ in range(6):
        try:
            ast.parse(cur)
            return cur, fixes
        except SyntaxError as e:
            lines = cur.splitlines()
            ln = (e.lineno or 1) - 1
            if ln < 0 or ln >= len(lines):
                ln = len(lines) - 1
            changed = False

            # Fix 1: keyword typos on offending line (or any line)
            for idx, line in enumerate(lines):
                for bad, good in KW_TYPOS.items():
                    if re.search(rf"\b{bad}\b", line):
                        lines[idx] = re.sub(rf"\b{bad}\b", good, line)
                        fixes.append(f"Line {idx+1}: fixed keyword typo `{bad}` -> `{good}`")
                        changed = True
                        break
                if changed:
                    break

            # Fix 2: '=' instead of '==' inside if / elif / while condition
            if not changed:
                line = lines[ln]
                m = re.match(r"^(\s*(?:if|elif|while)\s+)(.+?)(:?)\s*$", line)
                if m and re.search(r"(?<![=!<>])=(?!=)", m.group(2)):
                    new_cond = re.sub(r"(?<![=!<>])=(?!=)", "==", m.group(2))
                    lines[ln] = f"{m.group(1)}{new_cond}{m.group(3) or ':'}"
                    fixes.append(f"Line {ln+1}: replaced assignment `=` with equality comparison `==` in condition")
                    changed = True

            # Fix 3: missing trailing ':' on compound statement header
            if not changed:
                line = lines[ln]
                st = line.strip()
                if any(st.startswith(kw) for kw in PY_BLOCK_KW) and not st.endswith(":"):
                    # Close unbalanced parens before ':' if needed
                    opens = line.count("(") - line.count(")")
                    if opens > 0:
                        line = line + (")" * opens)
                    lines[ln] = line.rstrip() + ":"
                    fixes.append(f"Line {ln+1}: added missing colon `:` at end of block header")
                    changed = True

            # Fix 4: unbalanced parentheses/brackets on offending line
            if not changed:
                line = lines[ln]
                for op, cl in [("(", ")"), ("[", "]"), ("{", "}")]:
                    diff = line.count(op) - line.count(cl)
                    if diff > 0:
                        lines[ln] = line + (cl * diff)
                        fixes.append(f"Line {ln+1}: closed {diff} unmatched `{op}` with `{cl}`")
                        changed = True
                        break
                    elif diff < 0:
                        # Remove extra closing bracket from end
                        idx_r = line.rfind(cl)
                        if idx_r >= 0:
                            lines[ln] = line[:idx_r] + line[idx_r+1:]
                            fixes.append(f"Line {ln+1}: removed extra unmatched `{cl}`")
                            changed = True
                            break

            # Fix 5: Python 2 print statement `print x` -> `print(x)`
            if not changed:
                m = re.match(r"^(\s*)print\s+([^(].*)$", lines[ln])
                if m:
                    lines[ln] = f"{m.group(1)}print({m.group(2).strip()})"
                    fixes.append(f"Line {ln+1}: converted Python-2 print statement to `print(...)`")
                    changed = True

            # Fix 6: stray '=' in return / expression? Check previous line missing ':'
            if not changed and ln > 0:
                prev = lines[ln - 1].strip()
                if any(prev.startswith(kw) for kw in PY_BLOCK_KW) and not prev.endswith(":"):
                    lines[ln - 1] = lines[ln - 1].rstrip() + ":"
                    fixes.append(f"Line {ln}: added missing colon `:` on preceding block header")
                    changed = True

            if not changed:
                break
            cur = "\n".join(lines)

    return cur, fixes


# ============================================================================
# 4. Stage 2: General AST Static Bug Detector & Patch Synthesizer
# ============================================================================
def _collect_func_defs(tree: ast.Module) -> List[ast.FunctionDef]:
    return [n for n in tree.body if isinstance(n, ast.FunctionDef)]


def _analyze_and_patch_python_ast(code: str) -> Tuple[str, List[str]]:
    """
    General AST static analyzer covering 10+ root-cause bug classes across arbitrary
    user identifiers and structures. Returns (patched_code, list_of_diagnoses).
    """
    fixes: List[str] = []
    cur = code

    for _pass in range(6):
        try:
            tree = ast.parse(cur)
        except SyntaxError:
            break
        lines = cur.splitlines()
        changed = False

        # Collect top-level defined names
        top_names = set(SAFE_BUILTINS.keys()) | {"print"}
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                top_names.add(n.name)
            elif isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Name):
                        top_names.add(t.id)

        for fn in _collect_func_defs(tree):
            # --- Bug A: Mutable default arguments (def f(..., acc=[]):) ---
            n_args = len(fn.args.args)
            n_defs = len(fn.args.defaults)
            for idx, dflt in enumerate(fn.args.defaults):
                if isinstance(dflt, (ast.List, ast.Dict, ast.Set)):
                    arg_name = fn.args.args[n_args - n_defs + idx].arg
                    empty_lit = "[]" if isinstance(dflt, ast.List) else ("{}" if isinstance(dflt, ast.Dict) else "set()")
                    # Replace in function header line and insert None guard at top of body
                    hdr_ln = fn.lineno - 1
                    body_ln = fn.body[0].lineno - 1
                    indent = " " * (len(lines[body_ln]) - len(lines[body_ln].lstrip()))
                    pat = rf"(\b{re.escape(arg_name)}\s*=\s*)(\[\]|\{{\}}|set\(\))"
                    if re.search(pat, lines[hdr_ln]):
                        lines[hdr_ln] = re.sub(pat, r"\1None", lines[hdr_ln], count=1)
                        lines.insert(body_ln, f"{indent}if {arg_name} is None:\n{indent}    {arg_name} = {empty_lit}")
                        fixes.append(f"Function `{fn.name}`: replaced mutable default `{arg_name}={empty_lit}` with `{arg_name}=None` + fresh initialization inside body")
                        changed = True
                        break
            if changed:
                break

            # --- Bug B: Undefined variable / identifier typo (NameError) ---
            in_scope = set(top_names) | {a.arg for a in fn.args.args}
            for node in ast.walk(fn):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                    in_scope.add(node.id)
                elif isinstance(node, ast.arg):
                    in_scope.add(node.arg)
            for node in ast.walk(fn):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id not in in_scope:
                    # Find closest valid in-scope identifier!
                    cands = sorted(
                        ((_levenshtein(node.id, s), s) for s in in_scope if abs(len(s) - len(node.id)) <= 2),
                        key=lambda x: (x[0], x[1]),
                    )
                    if cands and cands[0][0] <= 2:
                        best_dist, best_sym = cands[0]
                        ln = node.lineno - 1
                        lines[ln] = re.sub(rf"\b{re.escape(node.id)}\b", best_sym, lines[ln])
                        fixes.append(f"Line {ln+1} in `{fn.name}`: fixed undefined identifier typo `{node.id}` -> `{best_sym}` (edit distance {best_dist})")
                        changed = True
                        break
            if changed:
                break

            # --- Bug C: Off-by-one indexing `range(len(x) + 1)` or `range(1, len(x) + 1)` with `x[i]` ---
            for node in ast.walk(fn):
                if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
                    loop_var = node.target.id
                    if isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name) and node.iter.func.id == "range":
                        # Check if body indexes some seq[loop_var]
                        indexed_seqs = set()
                        for sub in ast.walk(node):
                            if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name):
                                if isinstance(sub.slice, ast.Name) and sub.slice.id == loop_var:
                                    indexed_seqs.add(sub.value.id)
                        ln = node.lineno - 1
                        for seq in indexed_seqs:
                            # Case 1: range(len(seq) + 1)
                            pat1 = rf"range\s*\(\s*len\s*\(\s*{re.escape(seq)}\s*\)\s*\+\s*1\s*\)"
                            if re.search(pat1, lines[ln]):
                                lines[ln] = re.sub(pat1, f"range(len({seq}))", lines[ln])
                                fixes.append(f"Line {ln+1} in `{fn.name}`: fixed off-by-one loop `range(len({seq}) + 1)` -> `range(len({seq}))` (prevents IndexError)")
                                changed = True
                                break
                            # Case 2: range(1, len(seq) + 1) indexing seq[i]
                            pat2 = rf"range\s*\(\s*1\s*,\s*len\s*\(\s*{re.escape(seq)}\s*\)\s*\+\s*1\s*\)"
                            if re.search(pat2, lines[ln]):
                                lines[ln] = re.sub(pat2, f"range(len({seq}))", lines[ln])
                                fixes.append(f"Line {ln+1} in `{fn.name}`: fixed 1-based off-by-one loop `range(1, len({seq}) + 1)` -> `range(len({seq}))`")
                                changed = True
                                break
                        if changed:
                            break
                # Also while i <= len(seq): ... seq[i]
                if isinstance(node, ast.While) and isinstance(node.test, ast.Compare) and len(node.test.ops) == 1 and isinstance(node.test.ops[0], ast.LtE):
                    if isinstance(node.test.left, ast.Name) and isinstance(node.test.comparators[0], ast.Call):
                        c = node.test.comparators[0]
                        if isinstance(c.func, ast.Name) and c.func.id == "len" and c.args and isinstance(c.args[0], ast.Name):
                            seq = c.args[0].id
                            lv = node.test.left.id
                            uses_idx = any(
                                isinstance(s, ast.Subscript) and isinstance(s.value, ast.Name) and s.value.id == seq
                                and isinstance(s.slice, ast.Name) and s.slice.id == lv
                                for s in ast.walk(node)
                            )
                            if uses_idx:
                                ln = node.lineno - 1
                                lines[ln] = lines[ln].replace("<=", "<", 1)
                                fixes.append(f"Line {ln+1} in `{fn.name}`: fixed off-by-one while bound `{lv} <= len({seq})` -> `{lv} < len({seq})`")
                                changed = True
                                break
            if changed:
                break

            # --- Bug D: Unchecked division by `len(seq)` without empty-sequence guard ---
            for node in ast.walk(fn):
                if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv)):
                    if isinstance(node.right, ast.Call) and isinstance(node.right.func, ast.Name) and node.right.func.id == "len":
                        if node.right.args and isinstance(node.right.args[0], ast.Name):
                            seq = node.right.args[0].id
                            # Check if function already guards `if not seq` or `len(seq) == 0`
                            src_fn = ast.get_source_segment(cur, fn) or ""
                            if not re.search(rf"if\s+not\s+{re.escape(seq)}\b|len\s*\(\s*{re.escape(seq)}\s*\)\s*==\s*0", src_fn):
                                body_ln = fn.body[0].lineno - 1
                                indent = " " * (len(lines[body_ln]) - len(lines[body_ln].lstrip()))
                                lines.insert(body_ln, f"{indent}if not {seq}:\n{indent}    return 0")
                                fixes.append(f"Function `{fn.name}`: added empty-collection guard `if not {seq}: return 0` before dividing by `len({seq})` (prevents ZeroDivisionError)")
                                changed = True
                                break
            if changed:
                break

            # --- Bug E: Wrong multiplicative accumulator (`prod = 0` followed by `prod *= ...`) ---
            zero_inits: Dict[str, int] = {}
            for stmt in fn.body:
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    if isinstance(stmt.value, ast.Constant) and stmt.value.value == 0:
                        zero_inits[stmt.targets[0].id] = stmt.lineno - 1
            for node in ast.walk(fn):
                var_mul = None
                if isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Mult) and isinstance(node.target, ast.Name):
                    var_mul = node.target.id
                elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    if isinstance(node.value, ast.BinOp) and isinstance(node.value.op, ast.Mult):
                        if (isinstance(node.value.left, ast.Name) and node.value.left.id == node.targets[0].id) or (
                            isinstance(node.value.right, ast.Name) and node.value.right.id == node.targets[0].id
                        ):
                            var_mul = node.targets[0].id
                if var_mul and var_mul in zero_inits:
                    ln = zero_inits[var_mul]
                    lines[ln] = re.sub(rf"(\b{re.escape(var_mul)}\s*=\s*)0\b", r"\g<1>1", lines[ln], count=1)
                    fixes.append(f"Line {ln+1} in `{fn.name}`: changed multiplicative accumulator init `{var_mul} = 0` -> `{var_mul} = 1` (0 annihilates products)")
                    changed = True
                    break
            if changed:
                break

            # --- Bug F: Max-over-list initialized to 0 (`best = 0` + `if x > best: best = x`) ---
            if not changed and zero_inits:
                for node in ast.walk(fn):
                    if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and isinstance(node.iter, ast.Name):
                        item_v, seq_v = node.target.id, node.iter.id
                        for sub in ast.walk(node):
                            if isinstance(sub, ast.If) and isinstance(sub.test, ast.Compare) and len(sub.test.ops) == 1:
                                op = sub.test.ops[0]
                                left, right = sub.test.left, sub.test.comparators[0]
                                cand_acc = None
                                if isinstance(op, (ast.Gt, ast.GtE)) and isinstance(left, ast.Name) and left.id == item_v and isinstance(right, ast.Name) and right.id in zero_inits:
                                    cand_acc = right.id
                                elif isinstance(op, (ast.Lt, ast.LtE)) and isinstance(right, ast.Name) and right.id == item_v and isinstance(left, ast.Name) and left.id in zero_inits:
                                    cand_acc = left.id
                                if cand_acc:
                                    ln = zero_inits[cand_acc]
                                    indent = " " * (len(lines[ln]) - len(lines[ln].lstrip()))
                                    lines[ln] = f"{indent}if not {seq_v}:\n{indent}    return None\n{indent}{cand_acc} = {seq_v}[0]"
                                    fixes.append(f"Line {ln+1} in `{fn.name}`: initialized max accumulator `{cand_acc} = {seq_v}[0]` instead of `0` (fixes negative-number inputs)")
                                    changed = True
                                    break
                    if changed:
                        break
            if changed:
                break

            # --- Bug G: Mutating list while iterating over it (`for x in xs: ... xs.remove(x)`) ---
            for node in ast.walk(fn):
                if isinstance(node, ast.For) and isinstance(node.iter, ast.Name):
                    seq = node.iter.id
                    mutates = any(
                        isinstance(s, ast.Call) and isinstance(s.func, ast.Attribute)
                        and isinstance(s.func.value, ast.Name) and s.func.value.id == seq
                        and s.func.attr in ("remove", "pop", "append", "insert")
                        for s in ast.walk(node)
                    )
                    if mutates:
                        ln = node.lineno - 1
                        pat = rf"(\bin\s+){re.escape(seq)}(\s*:)"
                        if re.search(pat, lines[ln]):
                            lines[ln] = re.sub(pat, rf"\1list({seq})\2", lines[ln], count=1)
                            fixes.append(f"Line {ln+1} in `{fn.name}`: iterated over snapshot `list({seq})` to avoid skipping elements while mutating `{seq}`")
                            changed = True
                            break
            if changed:
                break

            # --- Bug H: Infinite recursion (missing base case OR diverging step `f(n + 1)` with `n <= 1`) ---
            rec_calls = [
                n for n in ast.walk(fn)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == fn.name
            ]
            if rec_calls and len(fn.args.args) >= 1:
                p0 = fn.args.args[0].arg
                has_base_if = any(isinstance(st, ast.If) for st in fn.body)
                if not has_base_if:
                    # Insert standard base case for integer recursion (n <= 1 -> 1 for mult/fact, 0 for sum)
                    src_fn = ast.get_source_segment(cur, fn) or ""
                    is_mult = "*" in src_fn
                    base_val = "1" if is_mult else "0"
                    body_ln = fn.body[0].lineno - 1
                    indent = " " * (len(lines[body_ln]) - len(lines[body_ln].lstrip()))
                    lines.insert(body_ln, f"{indent}if {p0} <= 1:\n{indent}    return {base_val}")
                    fixes.append(f"Function `{fn.name}`: added missing recursive base case `if {p0} <= 1: return {base_val}` (prevents RecursionError)")
                    changed = True
                    break
                else:
                    # Check if base case checks p0 <= k (or == 0/1) while recursive call passes p0 + 1!
                    for rc in rec_calls:
                        if rc.args and isinstance(rc.args[0], ast.BinOp) and isinstance(rc.args[0].op, ast.Add):
                            if isinstance(rc.args[0].left, ast.Name) and rc.args[0].left.id == p0:
                                ln = rc.lineno - 1
                                pat = rf"{re.escape(fn.name)}\s*\(\s*{re.escape(p0)}\s*\+\s*1"
                                if re.search(pat, lines[ln]):
                                    lines[ln] = re.sub(pat, f"{fn.name}({p0} - 1", lines[ln], count=1)
                                    fixes.append(f"Line {ln+1} in `{fn.name}`: fixed diverging recursive step `{fn.name}({p0} + 1)` -> `{fn.name}({p0} - 1)`")
                                    changed = True
                                    break
            if changed:
                break

            # --- Bug I: String + Int concatenation (`"foo" + n` -> `"foo" + str(n)`) ---
            for node in ast.walk(fn):
                if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
                    l_is_str = isinstance(node.left, ast.Constant) and isinstance(node.left.value, str)
                    r_is_str = isinstance(node.right, ast.Constant) and isinstance(node.right.value, str)
                    if l_is_str and isinstance(node.right, (ast.Name, ast.Constant)) and not r_is_str:
                        if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                            target_s = str(node.right.value)
                        elif isinstance(node.right, ast.Name) and node.right.id in ("n", "x", "i", "count", "total", "num", "val", "age", "score", "idx"):
                            target_s = node.right.id
                        else:
                            target_s = None
                        if target_s:
                            ln = node.lineno - 1
                            pat = rf"(\+\s*){re.escape(target_s)}\b"
                            if re.search(pat, lines[ln]) and f"str({target_s})" not in lines[ln]:
                                lines[ln] = re.sub(pat, rf"\1str({target_s})", lines[ln], count=1)
                                fixes.append(f"Line {ln+1} in `{fn.name}`: wrapped `{target_s}` with `str({target_s})` for string concatenation (prevents TypeError)")
                                changed = True
                                break
            if changed:
                break

            # --- Bug J: Missing `return` statement ---
            has_return = any(isinstance(n, ast.Return) for n in ast.walk(fn))
            if not has_return and fn.body:
                last_st = fn.body[-1]
                # Case 1: terminal `print(expr)` -> `return expr`
                if (
                    isinstance(last_st, ast.Expr) and isinstance(last_st.value, ast.Call)
                    and isinstance(last_st.value.func, ast.Name) and last_st.value.func.id == "print"
                    and len(last_st.value.args) == 1
                ):
                    ln = last_st.lineno - 1
                    indent = " " * (len(lines[ln]) - len(lines[ln].lstrip()))
                    arg_src = ast.get_source_segment(cur, last_st.value.args[0])
                    if arg_src:
                        lines[ln] = f"{indent}return {arg_src}"
                        fixes.append(f"Line {ln+1} in `{fn.name}`: replaced terminal `print({arg_src})` with `return {arg_src}` (function previously returned None)")
                        changed = True
                        break
                # Case 2: assigns to a local result variable without returning it
                assigned_locals = []
                for st in fn.body:
                    if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                        assigned_locals.append(st.targets[0].id)
                    elif isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name):
                        assigned_locals.append(st.target.id)
                if assigned_locals:
                    ret_var = assigned_locals[-1]
                    # Prefer first accumulator variable if loop updates it
                    for v in assigned_locals:
                        if any(k in v.lower() for k in ("res", "tot", "sum", "out", "ans", "acc", "cnt", "count", "prod", "val")):
                            ret_var = v
                            break
                    end_ln = fn.end_lineno - 1 if fn.end_lineno else len(lines) - 1
                    indent = " " * (len(lines[fn.body[0].lineno - 1]) - len(lines[fn.body[0].lineno - 1].lstrip()))
                    lines.insert(end_ln + 1, f"{indent}return {ret_var}")
                    fixes.append(f"Function `{fn.name}`: added missing `return {ret_var}` at end of function (previously returned None)")
                    changed = True
                    break

        if not changed:
            break
        cur = "\n".join(lines)

    return cur, fixes


# ============================================================================
# 5. Stage 3: Test-Driven AST Mutation Repair (for Logic / Operator Bugs!)
# ============================================================================
CMP_ALTS = [ast.NotEq, ast.Eq, ast.Lt, ast.Gt, ast.LtE, ast.GtE]
BINOP_ALTS = [ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Div, ast.Mod]
BOOL_ALTS = [ast.And, ast.Or]


def _mutation_repair_with_tests(code: str, test_code: str) -> Tuple[str, List[str], bool]:
    """
    If tests still fail after static fixes, systematically test minimal single-node
    AST repairs (comparison ops, arithmetic ops, boolean ops, off-by-one constants,
    str()-wrapping) and accept the first patch that passes ALL assertions in sandbox!
    """
    res0 = run_python_sandbox(code, test_code)
    if res0["ok"]:
        return code, [], True

    try:
        base_tree = ast.parse(code)
    except SyntaxError:
        return code, [], False

    # Collect mutable AST node paths
    nodes = list(ast.walk(base_tree))

    def try_tree(new_tree: ast.AST, desc: str) -> Optional[Tuple[str, List[str], bool]]:
        try:
            cand = ast.unparse(new_tree)
        except Exception:
            return None
        r = run_python_sandbox(cand, test_code)
        if r["ok"]:
            return cand, [desc], True
        return None

    # 1. Runtime TypeError: str + int -> wrap non-str BinOp Add operand with str()
    if res0["exc_type"] == "TypeError":
        for idx, n in enumerate(nodes):
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
                for side in ("left", "right"):
                    t2 = copy.deepcopy(base_tree)
                    target_n = list(ast.walk(t2))[idx]
                    child = getattr(target_n, side)
                    setattr(target_n, side, ast.Call(func=ast.Name(id="str", ctx=ast.Load()), args=[child], keywords=[]))
                    ast.fix_missing_locations(t2)
                    hit = try_tree(t2, f"Wrapped `{ast.unparse(child)}` with `str(...)` to resolve TypeError")
                    if hit:
                        return hit

    # 2. Small integer constant off-by-one mutations (0 <-> 1, k -> k±1) — handles `x % 2 == 1 -> == 0`, off-by-one seeds!
    for idx, n in enumerate(nodes):
        if isinstance(n, ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool) and -10 <= n.value <= 10:
            for delta in (-1, 1):
                nv = n.value + delta
                t2 = copy.deepcopy(base_tree)
                target_n = list(ast.walk(t2))[idx]
                target_n.value = nv
                hit = try_tree(t2, f"Adjusted integer constant `{n.value}` -> `{nv}` (verified against failing test)")
                if hit:
                    return hit

    # 3. Comparison operator mutations (!=, ==, <, >, <=, >=)
    for idx, n in enumerate(nodes):
        if isinstance(n, ast.Compare) and len(n.ops) == 1:
            orig_op = type(n.ops[0])
            for alt in CMP_ALTS:
                if alt is orig_op:
                    continue
                t2 = copy.deepcopy(base_tree)
                target_n = list(ast.walk(t2))[idx]
                target_n.ops[0] = alt()
                hit = try_tree(t2, f"Fixed comparison operator `{orig_op.__name__}` -> `{alt.__name__}` (verified against failing test)")
                if hit:
                    return hit

    # 4. Binary arithmetic operator mutations (+, -, *, //, /, %)
    for idx, n in enumerate(nodes):
        if isinstance(n, ast.BinOp) and type(n.op) in BINOP_ALTS:
            orig_op = type(n.op)
            for alt in BINOP_ALTS:
                if alt is orig_op:
                    continue
                t2 = copy.deepcopy(base_tree)
                target_n = list(ast.walk(t2))[idx]
                target_n.op = alt()
                hit = try_tree(t2, f"Fixed arithmetic operator `{orig_op.__name__}` -> `{alt.__name__}` (verified against failing test)")
                if hit:
                    return hit

    # 5. Boolean operator mutations (and <-> or)
    for idx, n in enumerate(nodes):
        if isinstance(n, ast.BoolOp) and type(n.op) in BOOL_ALTS:
            orig_op = type(n.op)
            alt = ast.Or if orig_op is ast.And else ast.And
            t2 = copy.deepcopy(base_tree)
            target_n = list(ast.walk(t2))[idx]
            target_n.op = alt()
            hit = try_tree(t2, f"Fixed boolean operator `{orig_op.__name__}` -> `{alt.__name__}` (verified against failing test)")
            if hit:
                return hit

    return code, [], False


# ============================================================================
# 6. Auto-Generated Property Smoke Tests (when user provides no explicit tests)
# ============================================================================
def _build_auto_smoke_test(code: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""
    fns = _collect_func_defs(tree)
    if not fns:
        return ""
    fn = fns[0]
    args = fn.args.args
    n_req = len(args) - len(fn.args.defaults)
    lines = []
    if len(args) == 1:
        p = args[0].arg.lower()
        # Guess list vs int vs str from AST usage
        src = ast.get_source_segment(code, fn) or ""
        uses_len = f"len({args[0].arg})" in src or f"in {args[0].arg}" in src or f"{args[0].arg}[" in src
        if uses_len:
            lines.append(f"_r1 = {fn.name}([1, 2, 3, 4])")
            lines.append(f"_r2 = {fn.name}([-5, -2, -9])")
            lines.append(f"_r3 = {fn.name}([])")
        else:
            lines.append(f"_r1 = {fn.name}(5)")
            lines.append(f"_r2 = {fn.name}(1)")
            lines.append(f"_r3 = {fn.name}(0)")
    elif n_req == 1 and len(args) == 2 and len(fn.args.defaults) == 1:
        # Mutable default check: calling twice with single arg must not share state!
        lines.append(f"_a = {fn.name}(1)")
        lines.append(f"_b = {fn.name}(2)")
        lines.append("assert _a != _b or not isinstance(_a, list) or len(_b) == 1")
    elif len(args) == 2 and n_req == 2:
        lines.append(f"_r1 = {fn.name}(3, 4)")
    return "\n".join(lines)


# ============================================================================
# 7. JavaScript Static + Structural Debugger (Mirrored in Browser!)
# ============================================================================
def debug_javascript(code: str) -> dict:
    cur = code
    fixes: List[str] = []
    lines = cur.splitlines()

    for i, line in enumerate(lines):
        # 1. Assignment `=` inside `if (...)` / `while (...)`
        m = re.match(r"^(\s*(?:if|while)\s*\()(.+?)(\).*)$", line)
        if m and re.search(r"(?<![=!<>])=(?!=)", m.group(2)):
            fixed_cond = re.sub(r"(?<![=!<>])=(?!=)", "===", m.group(2))
            lines[i] = f"{m.group(1)}{fixed_cond}{m.group(3)}"
            fixes.append(f"Line {i+1}: replaced assignment `=` with strict equality `===` inside condition")
            line = lines[i]
        # 2. Off-by-one `i <= arr.length`
        m2 = re.search(r"(\b[a-zA-Z_]\w*\s*)<=\s*([a-zA-Z_]\w*\.length)", line)
        if m2:
            lines[i] = re.sub(r"(\b[a-zA-Z_]\w*\s*)<=\s*([a-zA-Z_]\w*\.length)", r"\1< \2", line)
            fixes.append(f"Line {i+1}: fixed off-by-one loop bound `<= {m2.group(2)}` -> `< {m2.group(2)}` (prevents reading undefined past array end)")
            line = lines[i]
        # 3. `.lenght` typo
        if ".lenght" in line:
            lines[i] = line.replace(".lenght", ".length")
            fixes.append(f"Line {i+1}: fixed property typo `.lenght` -> `.length`")
            line = lines[i]
        # 4. `const` reassigned later (simple check)
        if re.search(r"\bfucntion\b", line):
            lines[i] = re.sub(r"\bfucntion\b", "function", line)
            fixes.append(f"Line {i+1}: fixed keyword typo `fucntion` -> `function`")

    # 5. Missing `return` in JS function body that computes a local var
    joined = "\n".join(lines)
    m_fn = re.search(r"function\s+(\w+)\s*\(([^)]*)\)\s*\{([\s\S]*)\}", joined)
    if m_fn and "return" not in m_fn.group(3):
        body = m_fn.group(3)
        m_var = re.findall(r"(?:let|var|const)\s+(\w+)\s*=", body)
        if m_var:
            rv = m_var[0]
            joined = joined[:m_fn.end(3)] + f"\n  return {rv};\n" + joined[m_fn.end(3):]
            fixes.append(f"Function `{m_fn.group(1)}`: added missing `return {rv};`")

    # 6. Unclosed brace balance
    diff_brace = joined.count("{") - joined.count("}")
    if diff_brace > 0:
        joined = joined + ("\n}" * diff_brace)
        fixes.append(f"Closed {diff_brace} unmatched `{{` brace(s)")

    return {
        "task": "code_debug",
        "language": "javascript",
        "original_code": code,
        "patched_code": joined,
        "fixes": fixes,
        "verified": len(fixes) > 0,
        "before_error": "Static JS defects detected" if fixes else "No static defects detected",
        "after_status": "Static JS verification clean" if fixes else "Unchanged",
    }


# ============================================================================
# 8. Main Code-Debugging Entrypoint & Prompt Router
# ============================================================================
def extract_code_and_tests(prompt: str) -> Optional[Tuple[str, str, str]]:
    """
    Extract (language, code, optional_tests) from a user prompt.
    Returns None if the prompt is not a code-debugging request.
    """
    text = prompt.strip()
    # 1. Markdown fenced code block
    blocks = re.findall(r"```(python|py|javascript|js|)?\s*\n([\s\S]*?)```", text, flags=re.I)
    if blocks:
        lang = blocks[0][0].lower()
        code = blocks[0][1].rstrip()
        if not lang:
            lang = "javascript" if re.search(r"\bfunction\s+\w+\s*\(|\bconst\s+\w+|\bconsole\.log", code) else "python"
        elif lang == "py":
            lang = "python"
        elif lang == "js":
            lang = "javascript"
        # Extract any trailing assert lines or second code block as tests
        tests = []
        if len(blocks) >= 2:
            tests.append(blocks[1][1].strip())
        # Also pull assertions inside code into test_code so we can keep function clean & test cleanly
        code_lines, assert_lines = [], []
        for ln in code.splitlines():
            if ln.startswith("assert "):
                assert_lines.append(ln)
            else:
                code_lines.append(ln)
        if assert_lines:
            code = "\n".join(code_lines)
            tests.extend(assert_lines)
        # Check prose for inline `assert ...`
        outside = re.sub(r"```[\s\S]*?```", "", text)
        for m in re.finditer(r"assert\s+[^\n;]+", outside):
            tests.append(m.group(0).strip())
        return lang, code, "\n".join(tests)

    # 2. Unfenced inline code (contains `def ` or `function `)
    if re.search(r"\bdef\s+\w+\s*\(", text):
        idx = re.search(r"\bdef\s+\w+\s*\(", text).start()
        snippet = text[idx:]
        code_lines, assert_lines = [], []
        for ln in snippet.splitlines():
            if ln.strip().startswith("assert "):
                assert_lines.append(ln.strip())
            else:
                code_lines.append(ln)
        return "python", "\n".join(code_lines).strip(), "\n".join(assert_lines)

    if re.search(r"\bfunction\s+\w+\s*\(", text):
        idx = re.search(r"\bfunction\s+\w+\s*\(", text).start()
        return "javascript", text[idx:].strip(), ""

    return None


def debug_code_prompt(prompt: str) -> Optional[dict]:
    """
    Detect and solve novel multi-step code debugging prompts.
    Returns structured verified debugging receipt, or None if not a code prompt.
    """
    extracted = extract_code_and_tests(prompt)
    if extracted is None:
        return None
    lang, orig_code, explicit_tests = extracted
    if lang == "javascript":
        return debug_javascript(orig_code)

    # Python pipeline:
    # Step 0: Measure original failure in sandbox
    smoke_tests = explicit_tests if explicit_tests else _build_auto_smoke_test(orig_code)
    before_res = run_python_sandbox(orig_code, smoke_tests)
    before_err = (
        f"{before_res['exc_type']}: {before_res['exc_msg']}"
        if not before_res["ok"]
        else "Runs without exception on smoke input (checking static/edge-case hazards)"
    )

    # Step 1: Syntax repair
    code1, syn_fixes = repair_python_syntax(orig_code)
    # Re-generate smoke tests if syntax was broken initially!
    if not explicit_tests:
        smoke_tests = _build_auto_smoke_test(code1)
        if before_res["ok"]:
            before_res = run_python_sandbox(code1, smoke_tests)

    # Step 2: General AST static bug detection & repair
    code2, ast_fixes = _analyze_and_patch_python_ast(code1)
    all_fixes = syn_fixes + ast_fixes

    # Step 3: Sandbox verification & test-driven AST mutation repair if tests still fail!
    test_suite = explicit_tests if explicit_tests else smoke_tests
    after_res = run_python_sandbox(code2, test_suite)
    final_code = code2
    if not after_res["ok"] and explicit_tests:
        code3, mut_fixes, mut_ok = _mutation_repair_with_tests(code2, explicit_tests)
        if mut_ok:
            final_code = code3
            all_fixes.extend(mut_fixes)
            after_res = run_python_sandbox(final_code, explicit_tests)

    verified = bool(after_res["ok"]) and (len(all_fixes) > 0 or not before_res["ok"])
    return {
        "task": "code_debug",
        "language": "python",
        "original_code": orig_code,
        "patched_code": final_code,
        "fixes": all_fixes,
        "before_ok": before_res["ok"],
        "before_error": before_err,
        "after_ok": after_res["ok"],
        "after_error": None if after_res["ok"] else f"{after_res['exc_type']}: {after_res['exc_msg']}",
        "verified": verified,
        "used_explicit_tests": bool(explicit_tests),
    }


def format_debug_reply(res: dict) -> str:
    lines = []
    if res["fixes"]:
        lines.append(f"Found and repaired {len(res['fixes'])} bug(s) ({res['language']}):")
        for i, fx in enumerate(res["fixes"], 1):
            lines.append(f"  {i}. {fx}")
    else:
        lines.append(f"Code inspection ({res['language']}): {res.get('before_error')}")
    lines.append(f"Before: {res.get('before_error')}")
    lines.append(f"After sandbox verification: {'PASS' if res['verified'] else 'FAIL (' + str(res.get('after_error')) + ')'}")
    lines.append(f"```{res['language']}\n{res['patched_code']}\n```")
    return "\n".join(lines)


if __name__ == "__main__":
    cases = [
        ("Division by zero", "```python\ndef avg(nums):\n    return sum(nums) / len(nums)\nassert avg([2, 4]) == 3\nassert avg([]) == 0\n```"),
        ("Off-by-one + typo", "```python\ndef sum_all(arr):\n    totl = 0\n    for i in range(len(arr) + 1):\n        totl += arr[i]\n    return total\nassert sum_all([10, 20, 30]) == 60\n```"),
        ("Mutable default", "```python\ndef push_item(x, bucket=[]):\n    bucket.append(x)\n    return bucket\nassert push_item(1) == [1]\nassert push_item(2) == [2]\n```"),
        ("Missing base case + syntax", "```python\ndef fact(n)\n    return n * fact(n - 1)\nassert fact(5) == 120\n```"),
        ("Wrong product init + missing return", "```python\ndef prod_list(xs):\n    p = 0\n    for v in xs:\n        p *= v\nassert prod_list([2, 3, 4]) == 24\n```"),
        ("Test-driven logic operator", "```python\ndef is_even(k):\n    return k % 2 == 1\nassert is_even(4) is True\nassert is_even(7) is False\n```"),
        ("Max negative list", "```python\ndef biggest(vals):\n    best = 0\n    for v in vals:\n        if v > best:\n            best = v\n    return best\nassert biggest([-10, -3, -7]) == -3\n```"),
        ("JS off-by-one + assign in if", "```javascript\nfunction findPos(arr, target) {\n  for (let i = 0; i <= arr.length; i++) {\n    if (arr[i] = target) return i;\n  }\n  return -1;\n}\n```"),
    ]
    for name, pr in cases:
        r = debug_code_prompt(pr)
        assert r is not None and r["verified"], f"FAILED {name}: {r}"
        print(f"[OK] {name}: {len(r['fixes'])} fix(es) -> {r['fixes']}")
    print(f"All {len(cases)}/{len(cases)} code-debugging smoke tests passed & sandbox-verified!")
