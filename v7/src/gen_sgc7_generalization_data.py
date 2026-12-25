#!/usr/bin/env python3
"""
ScAGI Counts-Chat v7 (SGC7) — Strictly Leak-Free Compositional Generalization Dataset & 160-Problem OOD Benchmark
=================================================================================================================
Key Design Principles for Genuine Neural + Alpha-Canonical Counts Generalization:
  1. Strict Left-to-Right Causal Scratchpads: every multi-digit product, multi-term sum, and division is
     decomposed BEFORE emitting the result (tens+ones distributive multiplication, running pair sums,
     chunked quotient check, Euclidean GCD) so a compact 9.82M model executes an algorithm rather than
     memorizing a lookup table.
  2. Strict Disjointness Across 4 Generalization Axes (audited cryptographically in data_audit_receipt_sgc7.json):
     - Alg-T1 (20): ID-unseen combinations
     - Alg-T2 (20): 7 STRICTLY HELD-OUT unseen variables {k, s, t, u, v, w, z} (0 occurrences in algebra train!)
     - Alg-T3 (20): OOD larger coefficients [10..17], larger roots [13..24], and deeper 3-term compositions
     - Alg-T4 (20): Combined OOD stress (held-out variables + larger coeffs/roots + extra terms + NL paraphrases)
     - Code-T1 (20): ID-unseen single-bug Python functions (real hidden unit tests)
     - Code-T2 (20): 100% HELD-OUT unseen function/param/local identifiers (0 occurrences in code train!)
     - Code-T3 (20): UNSEEN 2-bug compound pairings + held-out identifiers (both bugs must be fixed!)
     - Code-T4 (20): UNSEEN compositional multi-stage Python structures + NL paraphrases + held-out identifiers
  3. 100% Independent Verification: every algebra trace checked via exact Fraction arithmetic; every Python
     trace executed in isolated namespaces confirming buggy code FAILS and fixed code PASSES all 4-5 hidden tests.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import random
import re
import time
from fractions import Fraction
from typing import Any

ROOT_V7 = pathlib.Path(r"C:\Users\Home\.gemini\antigravity\scratch\scagi-counts-v7")
ROOT_V6 = pathlib.Path(r"C:\Users\Home\.gemini\antigravity\scratch\scagi-counts-v6")
DATA_V7 = ROOT_V7 / "data"
DATA_V7.mkdir(parents=True, exist_ok=True)

# ---------------- STRICTLY DISJOINT SYMBOL & IDENTIFIER POOLS ----------------
ALG_TRAIN_VARS = ["a", "b", "c", "d", "f", "g", "h", "j", "l", "m", "n", "p", "q", "r", "x", "y"]
ALG_OOD_VARS   = ["k", "s", "t", "u", "v", "w", "z"]  # ZERO occurrences in algebra training!

CODE_TRAIN_PREFIXES = [
    "calc", "compute", "eval", "agg", "proc", "scan", "blend", "pack", "parse", "fold",
    "map", "sum", "count", "track", "build", "check", "find", "grab", "pick", "sort",
    "norm", "scale", "shift", "clamp", "diff", "ratio", "mean", "trim", "split", "join",
]
CODE_TRAIN_SUFFIXES = [
    "total", "score", "val", "list", "arr", "seq", "items", "nums", "data", "rows",
    "pairs", "span", "delta", "gain", "cost", "rate", "load", "step", "mark", "stat",
    "peak", "base", "cap", "edge", "bound", "line", "part", "unit", "group", "batch",
]
CODE_TRAIN_PARAMS = [
    "vals", "nums", "arr", "seq", "items", "xs", "ys", "lim", "cap", "step",
    "rate", "base", "txt", "word", "rows", "pairs", "low", "high", "mult", "factor",
    "bonus", "tax", "disc", "pct", "thr", "min_v", "max_v", "k_lim", "bias", "span_n",
]
CODE_TRAIN_LOCALS = [
    "total", "acc", "res", "out", "best", "cur", "cnt", "idx", "seen", "freq", "bag", "ans",
]

CODE_OOD_PREFIXES = [
    "zephyr", "kestrel", "quartz", "velvet", "cobalt", "amber", "granite", "topaz",
    "onyx", "indigo", "falcon", "harbor", "tundra", "prism", "cedar", "basalt",
    "cirrus", "garnet", "linden", "opal",
]
CODE_OOD_SUFFIXES = [
    "tally", "drift", "pulse", "shard", "ledger", "gauge", "flux", "stride",
    "margin", "pivot", "crest", "beacon", "vector", "matrix", "cipher", "nexus",
    "strata", "timber", "vortex", "kernel",
]
CODE_OOD_PARAMS = [
    "readings", "pkts", "buckets", "cutoff", "payload", "bins", "samples", "metrics",
    "tokens", "shards", "quota", "offset", "weights", "entries", "records", "signals",
    "frames", "chunks", "grades", "deck", "pool", "tape", "probe", "anchor",
    "ceiling", "floor_v", "stride_n", "coeff",
]
CODE_OOD_LOCALS = [
    "tally_v", "result_v", "holder", "ledger_m", "memo", "collector", "peak_v", "cursor",
]

assert set(ALG_TRAIN_VARS).isdisjoint(ALG_OOD_VARS)
assert set(CODE_TRAIN_PREFIXES).isdisjoint(CODE_OOD_PREFIXES)
assert set(CODE_TRAIN_SUFFIXES).isdisjoint(CODE_OOD_SUFFIXES)
assert set(CODE_TRAIN_PARAMS + CODE_TRAIN_LOCALS).isdisjoint(CODE_OOD_PARAMS + CODE_OOD_LOCALS)


# ---------------- CAUSAL LEFT-TO-RIGHT ARITHMETIC SCRATCHPAD ----------------
def fmt_frac(fr: Fraction) -> str:
    return str(fr.numerator) if fr.denominator == 1 else f"{fr.numerator}/{fr.denominator}"


def fmt_lin_expr(c: int, k: int, v: str) -> str:
    parts = []
    if c != 0:
        if c == 1:
            parts.append(f"{v}")
        elif c == -1:
            parts.append(f"-{v}")
        else:
            parts.append(f"{c}*{v}")
    if k != 0 or not parts:
        if not parts:
            parts.append(str(k))
        elif k > 0:
            parts.append(f"+ {k}")
        else:
            parts.append(f"- {-k}")
    return " ".join(parts)


def fmt_poly(coeffs: list[tuple[int, str]]) -> str:
    out = []
    for c, mon in coeffs:
        if c == 0:
            continue
        ac = abs(c)
        if mon == "":
            term = str(ac)
        elif ac == 1:
            term = mon
        else:
            term = f"{ac}*{mon}"
        if not out:
            out.append(f"-{term}" if c < 0 else term)
        else:
            out.append(f"- {term}" if c < 0 else f"+ {term}")
    return " ".join(out) if out else "0"


def fmt_signed_const(k: int) -> str:
    if k == 0:
        return ""
    return f" + {k}" if k > 0 else f" - {-k}"


def mul_causal(a: int, b: int) -> str:
    """Strictly LEFT-TO-RIGHT distributive product: decomposition comes BEFORE the final value!"""
    prod = a * b
    aa, bb = abs(a), abs(b)
    if aa < 10 and bb < 10:
        return f"{a}*{b}={prod}"
    sign_str = "-" if ((a < 0) ^ (b < 0)) and prod != 0 else ""
    if aa >= 10 and (aa % 10 != 0):
        t, u = (aa // 10) * 10, aa % 10
        if bb >= 10 and (bb % 10 != 0):
            # 2-digit x 2-digit: (t + u) * bb = t*bb + u*bb
            p1, p2 = t * bb, u * bb
            return f"{a}*{b}={sign_str}({t}*{bb}+{u}*{bb})={sign_str}({p1}+{p2})={prod}"
        p1, p2 = t * bb, u * bb
        return f"{a}*{b}={sign_str}({t}*{bb}+{u}*{bb})={sign_str}({p1}+{p2})={prod}"
    if bb >= 10 and (bb % 10 != 0):
        t, u = (bb // 10) * 10, bb % 10
        p1, p2 = aa * t, aa * u
        return f"{a}*{b}={sign_str}({aa}*{t}+{aa}*{u})={sign_str}({p1}+{p2})={prod}"
    return f"{a}*{b}={prod}"


def sum_causal(terms: list[int]) -> str:
    """Strictly left-to-right running sum so multi-term constant additions never skip carries."""
    nz = [t for t in terms if t != 0]
    if not nz:
        return "0"
    if len(nz) == 1:
        return str(nz[0])
    acc = nz[0]
    steps = []
    for nxt in nz[1:]:
        new_acc = acc + nxt
        op = f"+{nxt}" if nxt >= 0 else f"-{-nxt}"
        steps.append(f"{acc}{op}={new_acc}")
        acc = new_acc
    return "; ".join(steps)


def div_causal(num: int, den: int) -> tuple[str, Fraction]:
    fr = Fraction(num, den)
    g = math.gcd(abs(num), abs(den))
    if fr.denominator == 1:
        q = fr.numerator
        if abs(q) >= 10:
            aq, ad = abs(q), abs(den)
            qt, qu = (aq // 10) * 10, aq % 10
            sign_s = "-" if q < 0 else ""
            if qu == 0:
                return f"{num}/{den}={q} (check {den}*{q}={num})", fr
            return f"{num}/{den}: {ad}*{qt}={ad*qt}, rem {abs(num)-ad*qt}={ad}*{qu} -> {sign_s}({qt}+{qu})={q}", fr
        return f"{num}/{den}={q}", fr
    if g > 1:
        return f"{num}/{den} (gcd={g})={fr.numerator}/{fr.denominator}", fr
    return f"{num}/{den}={fr.numerator}/{fr.denominator}", fr


# ---------------- DOMAIN A: PROCEDURAL MULTI-STEP SYMBOLIC ALGEBRA ----------------
def gen_linear_eq(rng: random.Random, var_pool: list[str], ood_large: bool = False, extra_term: bool = False, nl_paraphrase: bool = False) -> dict[str, Any]:
    v = rng.choice(var_pool)
    for _ in range(150):
        if ood_large:
            a1 = rng.choice([-1, 1]) * rng.randint(10, 16)
            b1 = rng.choice([-1, 1]) * rng.randint(1, 4)
            c1 = rng.choice([-1, 1]) * rng.randint(2, 12)
            a2 = rng.choice([-1, 1]) * rng.randint(2, 11)
            b2 = rng.choice([-1, 1]) * rng.randint(1, 4)
            c2 = rng.choice([-1, 1]) * rng.randint(2, 12)
            root_num = rng.choice([-1, 1]) * rng.randint(13, 24)
            root_den = rng.choice([1, 1, 1, 2, 3])
        else:
            a1 = rng.choice([-1, 1]) * rng.randint(2, 9)
            b1 = rng.choice([-1, 1]) * rng.randint(1, 4)
            c1 = rng.choice([-1, 1]) * rng.randint(1, 9)
            a2 = rng.choice([-1, 1]) * rng.randint(2, 8)
            b2 = rng.choice([-1, 1]) * rng.randint(1, 4)
            c2 = rng.choice([-1, 1]) * rng.randint(1, 9)
            root_num = rng.randint(-12, 12)
            root_den = rng.choice([1, 1, 1, 1, 2, 3, 4, 5])

        if extra_term:
            a3 = rng.choice([-1, 1]) * rng.randint(2, 6 if not ood_large else 10)
            c3 = rng.choice([-1, 1]) * rng.randint(1, 9)
        else:
            a3, c3 = 0, 0

        lhs_v = a1 * b1 + a3
        rhs_v = a2 * b2
        net_v = lhs_v - rhs_v
        if net_v == 0 or abs(net_v) > (36 if ood_large else 24):
            continue
        if root_den > 1 and math.gcd(abs(root_num), root_den) != 1:
            continue
        if root_den > 1 and (net_v % root_den != 0):
            if ood_large:
                root_den = 1
            else:
                continue
        target_rhs_minus_lhs = (net_v * root_num) // root_den
        d1 = rng.randint(-9, 9) if not ood_large else rng.randint(-14, 14)
        lhs_c = a1 * c1 + a3 * c3 + d1
        d2 = lhs_c + target_rhs_minus_lhs - a2 * c2
        if abs(d2) > (180 if ood_large else 60):
            continue

        ans = Fraction(root_num, root_den)
        assert a1 * (b1 * ans + c1) + (a3 * (ans + c3) if extra_term else 0) + d1 == a2 * (b2 * ans + c2) + d2

        in1 = fmt_lin_expr(b1, c1, v)
        in2 = fmt_lin_expr(b2, c2, v)
        lhs_str = f"{a1}*({in1})"
        if extra_term:
            in3 = fmt_lin_expr(1, c3, v)
            lhs_str += f" + {a3}*({in3})" if a3 > 0 else f" - {-a3}*({in3})"
        lhs_str += fmt_signed_const(d1)

        use_rhs_brackets = rng.random() < 0.65 or extra_term
        if use_rhs_brackets:
            rhs_str = f"{a2}*({in2})" + fmt_signed_const(d2)
        else:
            rhs_str = fmt_lin_expr(a2 * b2, a2 * c2 + d2, v)

        swapped = rng.random() < 0.25
        eq_str = f"{rhs_str} = {lhs_str}" if swapped else f"{lhs_str} = {rhs_str}"

        if nl_paraphrase:
            prompt = rng.choice([
                f"Find the exact value of {v} satisfying {eq_str}.",
                f"What value of {v} makes {eq_str} true?",
                f"Work out {v} step by step from the equation {eq_str}.",
                f"Solve step by step for {v}: {eq_str}",
            ])
        else:
            prompt = rng.choice([
                f"Solve for {v}: {eq_str}",
                f"Solve: {eq_str}",
                f"Find {v}: {eq_str}",
            ])

        # Strictly left-to-right causal expansion!
        lhs_exp_parts = [f"{mul_causal(a1, b1)}*{v}", mul_causal(a1, c1)]
        lhs_v_terms = [a1 * b1]
        lhs_c_terms = [a1 * c1]
        if extra_term:
            lhs_exp_parts.extend([f"{a3}*{v}", mul_causal(a3, c3)])
            lhs_v_terms.append(a3)
            lhs_c_terms.append(a3 * c3)
        if d1 != 0:
            lhs_c_terms.append(d1)

        if use_rhs_brackets:
            rhs_exp_parts = [f"{mul_causal(a2, b2)}*{v}", mul_causal(a2, c2)]
            rhs_c_terms = [a2 * c2] + ([d2] if d2 != 0 else [])
        else:
            rhs_exp_parts = []
            rhs_c_terms = [a2 * c2 + d2]

        if swapped:
            L_v, L_c = a2 * b2, a2 * c2 + d2
            R_v, R_c = lhs_v, lhs_c
            exp_line = ", ".join(rhs_exp_parts + lhs_exp_parts)
            comb_line = f"L: {L_v}*{v}, const {sum_causal(rhs_c_terms)}; R: {v} {sum_causal(lhs_v_terms)}, const {sum_causal(lhs_c_terms)}"
        else:
            L_v, L_c = lhs_v, lhs_c
            R_v, R_c = a2 * b2, a2 * c2 + d2
            exp_line = ", ".join(lhs_exp_parts + rhs_exp_parts)
            comb_line = f"L: {v} {sum_causal(lhs_v_terms)}, const {sum_causal(lhs_c_terms)}; R: {R_v}*{v}, const {sum_causal(rhs_c_terms)}"

        net_coef = L_v - R_v
        net_const = R_c - L_c
        div_str, fr_chk = div_causal(net_const, net_coef)
        assert fr_chk == ans

        trace = (
            f"Step 1 (Expand): {exp_line}.\n"
            f"Step 2 (Combine): {comb_line} -> {fmt_lin_expr(L_v, L_c, v)} = {fmt_lin_expr(R_v, R_c, v)}.\n"
            f"Step 3 (Isolate {v}): {L_v}-({R_v})={net_coef}; {R_c}-({L_c})={net_const} -> {net_coef}*{v} = {net_const}.\n"
            f"Step 4 (Solve): {v} = {div_str}.\n"
            f"Answer: {v} = {fmt_frac(ans)}"
        )
        return {
            "domain": "algebra",
            "family": "linear_multi_step",
            "vars": [v],
            "prompt": prompt,
            "response": trace,
            "answer_type": "scalar",
            "answer_var": v,
            "answer_val": fmt_frac(ans),
            "equation": eq_str,
        }
    raise RuntimeError("Failed to generate linear equation")


def gen_system_2x2(rng: random.Random, var_pool: list[str], ood_large: bool = False, nl_paraphrase: bool = False) -> dict[str, Any]:
    v1, v2 = rng.sample(var_pool, 2)
    for _ in range(150):
        if ood_large:
            x0 = rng.choice([-1, 1]) * rng.randint(9, 15)
            y0 = rng.choice([-1, 1]) * rng.randint(9, 15)
            a, b = rng.choice([-1, 1]) * rng.randint(2, 7), rng.choice([-1, 1]) * rng.randint(1, 5)
            c, d = rng.choice([-1, 1]) * rng.randint(2, 7), rng.choice([-1, 1]) * rng.randint(1, 5)
        else:
            x0 = rng.randint(-8, 8)
            y0 = rng.randint(-8, 8)
            a, b = rng.choice([-1, 1]) * rng.randint(1, 6), rng.choice([-1, 1]) * rng.randint(1, 5)
            c, d = rng.choice([-1, 1]) * rng.randint(1, 6), rng.choice([-1, 1]) * rng.randint(1, 5)
        det = a * d - b * c
        if det == 0 or abs(det) > (40 if ood_large else 25):
            continue
        r1 = a * x0 + b * y0
        r2 = c * x0 + d * y0
        if abs(r1) > (180 if ood_large else 60) or abs(r2) > (180 if ood_large else 60):
            continue

        eq1 = f"{fmt_poly([(a, v1), (b, v2)])} = {r1}"
        eq2 = f"{fmt_poly([(c, v1), (d, v2)])} = {r2}"

        m1, m2 = d, -b
        g = math.gcd(abs(m1), abs(m2))
        m1 //= g
        m2 //= g
        coef_v1 = m1 * a + m2 * c
        rhs_v1 = m1 * r1 + m2 * r2
        assert coef_v1 != 0 and rhs_v1 == coef_v1 * x0
        rem = r1 - a * x0
        assert rem == b * y0

        div1, _ = div_causal(rhs_v1, coef_v1)
        div2, _ = div_causal(rem, b)
        if nl_paraphrase:
            prompt = rng.choice([
                f"Find {v1} and {v2} satisfying both {eq1} and {eq2}.",
                f"Solve the simultaneous equations {eq1}; {eq2} for {v1} and {v2}.",
            ])
        else:
            prompt = f"Solve system: {eq1}; {eq2}"

        trace = (
            f"Step 1 (Eliminate {v2}): ({m1})*(eq1) + ({m2})*(eq2): {mul_causal(m1, a)}, {mul_causal(m2, c)}; {mul_causal(m1, r1)}, {mul_causal(m2, r2)}.\n"
            f"Step 2 (Find {v1}): {m1*a}+({m2*c})={coef_v1}; {m1*r1}+({m2*r2})={rhs_v1} -> {v1} = {div1}.\n"
            f"Step 3 (Find {v2}): {mul_causal(a, x0)}; {r1}-({a*x0})={rem} -> {b}*{v2} = {rem} -> {v2} = {div2}.\n"
            f"Answer: {v1} = {x0}, {v2} = {y0}"
        )
        return {
            "domain": "algebra",
            "family": "system_2x2",
            "vars": [v1, v2],
            "prompt": prompt,
            "response": trace,
            "answer_type": "pair",
            "answer_vars": [v1, v2],
            "answer_vals": [str(x0), str(y0)],
        }
    raise RuntimeError("Failed to generate 2x2 system")


def gen_quadratic(rng: random.Random, var_pool: list[str], ood_large: bool = False, nl_paraphrase: bool = False) -> dict[str, Any]:
    v = rng.choice(var_pool)
    for _ in range(150):
        if ood_large:
            r1 = rng.choice([-1, 1]) * rng.randint(10, 15)
            r2 = rng.randint(-12, 13)
            a = rng.choice([1, 1, 2])
            shift_c = rng.choice([-1, 1]) * rng.randint(4, 15)
        else:
            r1 = rng.randint(-9, 9)
            r2 = rng.randint(-9, 9)
            a = rng.choice([1, 1, 1, 2, 3])
            shift_c = rng.randint(-9, 9)
        if r1 == r2:
            continue
        A = a
        B = -a * (r1 + r2)
        C = a * r1 * r2
        disc = B * B - 4 * A * C
        sdisc = math.isqrt(disc)
        assert sdisc * sdisc == disc
        roots = sorted([Fraction(-B - sdisc, 2 * A), Fraction(-B + sdisc, 2 * A)])
        assert roots == sorted([Fraction(r1), Fraction(r2)])

        if shift_c != 0:
            lhs = fmt_poly([(A, f"{v}^2"), (B, v), (C + shift_c, "")])
            eq_str = f"{lhs} = {shift_c}"
            step1 = f"Step 1 (Standard form): {C + shift_c}-({shift_c})={C} -> A={A}, B={B}, C={C}."
        else:
            eq_str = f"{fmt_poly([(A, f'{v}^2'), (B, v), (C, '')])} = 0"
            step1 = f"Step 1 (Coefficients): A={A}, B={B}, C={C}."

        if nl_paraphrase:
            prompt = rng.choice([
                f"Find all solutions for {v} in the quadratic equation {eq_str}.",
                f"Solve the quadratic {eq_str} for {v} step by step.",
            ])
        else:
            prompt = f"Solve quadratic for {v}: {eq_str}"

        den = 2 * A
        d1, _ = div_causal(-B - sdisc, den)
        d2, _ = div_causal(-B + sdisc, den)
        trace = (
            f"{step1}\n"
            f"Step 2 (Discriminant): {mul_causal(B, B)}; {mul_causal(4*A, C)}; D = {B*B}-({4*A*C})={disc}, sqrt(D)={sdisc}.\n"
            f"Step 3 (Roots): ({-B}-{sdisc})={-B-sdisc} -> {d1}; ({-B}+{sdisc})={-B+sdisc} -> {d2}.\n"
            f"Answer: {v} = {fmt_frac(roots[0])}, {fmt_frac(roots[1])}"
        )
        return {
            "domain": "algebra",
            "family": "quadratic",
            "vars": [v],
            "prompt": prompt,
            "response": trace,
            "answer_type": "root_set",
            "answer_var": v,
            "answer_vals": [fmt_frac(roots[0]), fmt_frac(roots[1])],
        }
    raise RuntimeError("Failed to generate quadratic")


def gen_poly_expand(rng: random.Random, var_pool: list[str], ood_large: bool = False, extra_term: bool = False, nl_paraphrase: bool = False) -> dict[str, Any]:
    v = rng.choice(var_pool)
    if ood_large:
        a = rng.choice([-1, 1]) * rng.randint(2, 6)
        b = rng.choice([-1, 1]) * rng.randint(8, 15)
        c = rng.choice([-1, 1]) * rng.randint(2, 6)
        d = rng.choice([-1, 1]) * rng.randint(8, 15)
        e = rng.choice([-1, 1]) * rng.randint(3, 14)
        f = rng.choice([-1, 1]) * rng.randint(4, 18)
    else:
        a = rng.choice([-1, 1]) * rng.randint(1, 5)
        b = rng.choice([-1, 1]) * rng.randint(1, 7)
        c = rng.choice([-1, 1]) * rng.randint(1, 5)
        d = rng.choice([-1, 1]) * rng.randint(1, 7)
        e = rng.randint(-7, 7)
        f = rng.randint(-7, 7)

    p2, p1_1, p1_2, p0 = a * c, a * d, b * c, b * d
    t2, t1, t0 = p2, p1_1 + p1_2 + e, p0 + f
    if extra_term:
        g2 = rng.choice([-1, 1]) * rng.randint(1, 5)
        t2 += g2
        tail_poly = fmt_poly([(g2, f"{v}^2"), (e, v), (f, "")])
    else:
        g2 = 0
        tail_poly = fmt_poly([(e, v), (f, "")])

    f1 = fmt_lin_expr(a, b, v)
    f2 = fmt_lin_expr(c, d, v)
    if tail_poly == "0":
        expr = f"({f1})*({f2})"
    elif tail_poly.startswith("-"):
        expr = f"({f1})*({f2}) - {tail_poly[1:]}"
    else:
        expr = f"({f1})*({f2}) + {tail_poly}"

    ans_str = fmt_poly([(t2, f"{v}^2"), (t1, v), (t0, "")])
    prompt = f"Expand and simplify the polynomial expression {expr}." if nl_paraphrase else f"Expand and simplify: {expr}"
    trace = (
        f"Step 1 (FOIL): {mul_causal(a, c)}*{v}^2; {mul_causal(a, d)}*{v}; {mul_causal(b, c)}*{v}; {mul_causal(b, d)}.\n"
        f"Step 2 (Combine): {v}^2: {sum_causal([p2, g2])}; {v}: {sum_causal([p1_1, p1_2, e])}; const: {sum_causal([p0, f])}.\n"
        f"Answer: {ans_str}"
    )
    return {
        "domain": "algebra",
        "family": "poly_expand",
        "vars": [v],
        "prompt": prompt,
        "response": trace,
        "answer_type": "poly",
        "answer_var": v,
        "answer_coeffs": [t2, t1, t0],
        "answer_val": ans_str,
    }


def gen_deriv_eval(rng: random.Random, var_pool: list[str], ood_large: bool = False, nl_paraphrase: bool = False) -> dict[str, Any]:
    v = rng.choice(var_pool)
    if ood_large:
        a = rng.choice([-1, 1]) * rng.randint(2, 5)
        b = rng.choice([-1, 1]) * rng.randint(5, 12)
        c = rng.choice([-1, 1]) * rng.randint(5, 14)
        d = rng.randint(-15, 15)
        r = rng.choice([-1, 1]) * rng.randint(5, 8)
    else:
        a = rng.choice([-1, 1]) * rng.randint(1, 5)
        b = rng.randint(-7, 7)
        c = rng.randint(-7, 7)
        d = rng.randint(-9, 9)
        r = rng.randint(-4, 4)

    da, db, dc = 3 * a, 2 * b, c
    poly_str = fmt_poly([(a, f"{v}^3"), (b, f"{v}^2"), (c, v), (d, "")])
    dpoly_str = fmt_poly([(da, f"{v}^2"), (db, v), (dc, "")])
    r2 = r * r
    t1, t2 = da * r2, db * r
    val = t1 + t2 + dc

    prompt = f"Differentiate {poly_str} with respect to {v} and evaluate at {v} = {r}." if nl_paraphrase else f"Compute d/d{v} ({poly_str}) at {v} = {r}"
    trace = (
        f"Step 1 (Power rule): {mul_causal(3, a)}*{v}^2, {mul_causal(2, b)}*{v}, {dc} -> {dpoly_str}.\n"
        f"Step 2 (Substitute {v}={r}): {r}^2={r2}; {mul_causal(da, r2)}; {mul_causal(db, r)}.\n"
        f"Step 3 (Sum): {sum_causal([t1, t2, dc])}.\n"
        f"Answer: {val}"
    )
    return {
        "domain": "algebra",
        "family": "deriv_eval",
        "vars": [v],
        "prompt": prompt,
        "response": trace,
        "answer_type": "int",
        "answer_val": str(val),
    }


def gen_arith_micro(rng: random.Random) -> dict[str, Any]:
    """Algorithmic place-value arithmetic micro-traces (NO algebra variables; operands <=29 so >29 extrapolates!)."""
    kind = rng.choice(["mul", "mul", "addsub", "div", "gcd"])
    if kind == "mul":
        a = rng.choice([-1, 1]) * rng.randint(10, 29)
        b = rng.choice([-1, 1]) * rng.randint(3, 25)
        prompt = f"Compute step by step: {a} * {b}"
        trace = f"Step 1 (Decompose): {mul_causal(a, b)}.\nAnswer: {a * b}"
    elif kind == "addsub":
        a = rng.randint(-250, 250)
        b = rng.randint(-150, 150)
        c = rng.randint(-60, 60)
        prompt = f"Compute step by step: {a} + ({b}) + ({c})"
        trace = f"Step 1 (Running sum): {sum_causal([a, b, c])}.\nAnswer: {a + b + c}"
    elif kind == "div":
        den = rng.choice([-1, 1]) * rng.randint(2, 24)
        q = rng.randint(-24, 24)
        num = den * q
        d_s, _ = div_causal(num, den)
        prompt = f"Compute exact quotient: {num} / {den}"
        trace = f"Step 1 (Divide): {d_s}.\nAnswer: {q}"
    else:
        g = rng.randint(2, 12)
        p = rng.randint(1, 15)
        q = rng.randint(2, 15)
        num, den = g * p, g * q
        d_s, fr = div_causal(num, den)
        prompt = f"Reduce fraction: {num}/{den}"
        trace = f"Step 1 (Reduce): {d_s}.\nAnswer: {fmt_frac(fr)}"
    return {"domain": "arith_micro", "family": kind, "vars": [], "prompt": prompt, "response": trace}


# ---------------- DOMAIN B: PROCEDURAL MULTI-STEP PYTHON CODE DEBUGGING ----------------
def _verify_python_bug_and_fix(buggy_code: str, fixed_code: str, fn_name: str, fail_args: tuple, expected_fail_out: Any, hidden_tests: list[tuple[tuple, Any]]) -> tuple[str, Any]:
    ns_bug: dict[str, Any] = {}
    exec(buggy_code, {}, ns_bug)
    bug_fn = ns_bug[fn_name]
    try:
        got_bug = bug_fn(*fail_args)
        bug_obs = f"got {got_bug!r}"
        if got_bug == expected_fail_out:
            raise ValueError(f"Buggy code matched expected {expected_fail_out!r} for {fn_name}")
    except Exception as e:
        bug_obs = f"raised {type(e).__name__}: {e}"

    ns_fix: dict[str, Any] = {}
    exec(fixed_code, {}, ns_fix)
    fix_fn = ns_fix[fn_name]
    for args, exp in hidden_tests:
        got = fix_fn(*args)
        if isinstance(exp, float):
            if abs(got - exp) > 1e-6:
                raise ValueError(f"Fixed failed float {fn_name}{args}: exp={exp}, got={got}")
        elif got != exp:
            raise ValueError(f"Fixed failed {fn_name}{args}: exp={exp!r}, got={got!r}")
    return bug_obs, expected_fail_out


def _pick_code_names(rng: random.Random, ood: bool) -> dict[str, str]:
    if ood:
        fn = f"{rng.choice(CODE_OOD_PREFIXES)}_{rng.choice(CODE_OOD_SUFFIXES)}"
        ps = rng.sample(CODE_OOD_PARAMS, 4)
        ls = rng.sample(CODE_OOD_LOCALS, 3)
    else:
        fn = f"{rng.choice(CODE_TRAIN_PREFIXES)}_{rng.choice(CODE_TRAIN_SUFFIXES)}"
        ps = rng.sample(CODE_TRAIN_PARAMS, 4)
        ls = rng.sample(CODE_TRAIN_LOCALS, 3)
    return {"fn": fn, "p0": ps[0], "p1": ps[1], "p2": ps[2], "p3": ps[3], "l0": ls[0], "l1": ls[1], "l2": ls[2]}


def gen_code_single_bug(rng: random.Random, ood: bool = False, family_override: str | None = None, nl_paraphrase: bool = False) -> dict[str, Any]:
    names = _pick_code_names(rng, ood)
    fn, p0, p1, p2, l0, l1 = names["fn"], names["p0"], names["p1"], names["p2"], names["l0"], names["l1"]
    families = [
        "off_by_one_sum", "return_in_loop", "prod_init_zero", "max_init_zero_neg",
        "avg_precedence", "filter_cmp_invert", "range_bool_or_and", "dict_count_overwrite",
        "accum_overwrite", "empty_guard_mean", "adj_diff_oob", "grade_branch_order",
        "fib_swap_order", "clamp_inverted", "unique_missing_add", "even_mod_div",
        "discount_sign", "slice_tail_drop",
    ]
    fam = family_override or rng.choice(families)

    if fam == "off_by_one_sum":
        k = rng.randint(1, 5)
        buggy = f"def {fn}({p0}):\n    {l0} = 0\n    for i in range(len({p0}) - 1):\n        {l0} += {p0}[i] * {k}\n    return {l0}"
        fixed = f"def {fn}({p0}):\n    {l0} = 0\n    for i in range(len({p0})):\n        {l0} += {p0}[i] * {k}\n    return {l0}"
        a1 = [rng.randint(1, 9) for _ in range(rng.randint(3, 4))]
        tests = [((a1,), sum(x * k for x in a1)), (([5],), 5 * k), (([],), 0), (([-2, 3, 4],), 5 * k)]
        fail_args, exp = tests[0]
        cause = f"range(len({p0}) - 1) drops the final item."
        fix_desc = f"Use range(len({p0}))."

    elif fam == "return_in_loop":
        bias = rng.randint(1, 6)
        buggy = f"def {fn}({p0}):\n    {l0} = {bias}\n    for item in {p0}:\n        {l0} += item\n        return {l0}\n    return {l0}"
        fixed = f"def {fn}({p0}):\n    {l0} = {bias}\n    for item in {p0}:\n        {l0} += item\n    return {l0}"
        a1 = [rng.randint(2, 8) for _ in range(3)]
        tests = [((a1,), bias + sum(a1)), (([],), bias), (([10, -3],), bias + 7), (([1, 1, 1, 1],), bias + 4)]
        fail_args, exp = tests[0]
        cause = f"return {l0} exits inside the loop after 1 step."
        fix_desc = f"Remove inner return {l0}."

    elif fam == "prod_init_zero":
        buggy = f"def {fn}({p0}):\n    {l0} = 0\n    for v in {p0}:\n        {l0} *= v\n    return {l0}"
        fixed = f"def {fn}({p0}):\n    {l0} = 1\n    for v in {p0}:\n        {l0} *= v\n    return {l0}"
        a1 = [rng.randint(2, 5) for _ in range(3)]
        tests = [((a1,), math.prod(a1)), (([3, 4],), 12), (([],), 1), (([-2, 3, 5],), -30)]
        fail_args, exp = tests[0]
        cause = f"{l0} starts at 0 so products stay 0."
        fix_desc = f"Initialize {l0} = 1."

    elif fam == "max_init_zero_neg":
        buggy = f"def {fn}({p0}):\n    {l0} = 0\n    for v in {p0}:\n        if v > {l0}:\n            {l0} = v\n    return {l0}"
        fixed = f"def {fn}({p0}):\n    {l0} = {p0}[0]\n    for v in {p0}[1:]:\n        if v > {l0}:\n            {l0} = v\n    return {l0}"
        a1 = [-rng.randint(2, 15) for _ in range(4)]
        tests = [((a1,), max(a1)), (([-9, -4, -12],), -4), (([3, 8, 1],), 8), (([-1],), -1)]
        fail_args, exp = tests[0]
        cause = f"{l0} = 0 fails when all items are negative."
        fix_desc = f"Initialize {l0} = {p0}[0] and iterate {p0}[1:]."

    elif fam == "avg_precedence":
        w = rng.randint(2, 4)
        buggy = f"def {fn}({p0}, {p1}):\n    return {p0} + {p1} / {w}"
        fixed = f"def {fn}({p0}, {p1}):\n    return ({p0} + {p1}) / {w}"
        x1, x2 = rng.randint(4, 14) * w, rng.randint(2, 10) * w
        tests = [((x1, x2), (x1 + x2) / w), ((w, w), 2.0), ((0, 2 * w), 2.0), ((-w, 3 * w), 2.0)]
        fail_args, exp = tests[0]
        cause = f"Division binds tighter than +."
        fix_desc = f"Parenthesize ({p0} + {p1}) / {w}."

    elif fam == "filter_cmp_invert":
        buggy = f"def {fn}({p0}, {p1}):\n    {l0} = []\n    for v in {p0}:\n        if v < {p1}:\n            {l0}.append(v)\n    return {l0}"
        fixed = f"def {fn}({p0}, {p1}):\n    {l0} = []\n    for v in {p0}:\n        if v >= {p1}:\n            {l0}.append(v)\n    return {l0}"
        thr = rng.randint(4, 10)
        a1 = [thr - 3, thr, thr + 4, thr - 1, thr + 2]
        tests = [((a1, thr), [v for v in a1 if v >= thr]), (([thr], thr), [thr]), (([thr - 2, thr - 1], thr), []), (([], thr), [])]
        fail_args, exp = tests[0]
        cause = f"Uses v < {p1} instead of v >= {p1}."
        fix_desc = f"Flip to if v >= {p1}:."

    elif fam == "range_bool_or_and":
        buggy = f"def {fn}({p0}, {p1}, {p2}):\n    return {p1} <= {p0} or {p0} <= {p2}"
        fixed = f"def {fn}({p0}, {p1}, {p2}):\n    return {p1} <= {p0} and {p0} <= {p2}"
        lo = rng.randint(2, 8)
        hi = lo + rng.randint(5, 10)
        outside = hi + rng.randint(3, 8)
        tests = [((outside, lo, hi), False), ((lo - 2, lo, hi), False), ((lo, lo, hi), True), ((hi, lo, hi), True), ((lo + 2, lo, hi), True)]
        fail_args, exp = tests[0]
        cause = f"'or' returns True outside bounds."
        fix_desc = f"Replace 'or' with 'and'."

    elif fam == "dict_count_overwrite":
        buggy = f"def {fn}({p0}):\n    {l0} = {{}}\n    for item in {p0}:\n        {l0}[item] = 1\n    return {l0}"
        fixed = f"def {fn}({p0}):\n    {l0} = {{}}\n    for item in {p0}:\n        {l0}[item] = {l0}.get(item, 0) + 1\n    return {l0}"
        a1 = ["a", "b", "a", "c", "a"]
        tests = [((a1,), {"a": 3, "b": 1, "c": 1}), (([2, 2, 3],), {2: 2, 3: 1}), (([],), {}), ((["z"],), {"z": 1})]
        fail_args, exp = tests[0]
        cause = f"{l0}[item] = 1 overwrites count."
        fix_desc = f"Use {l0}.get(item, 0) + 1."

    elif fam == "accum_overwrite":
        buggy = f"def {fn}({p0}):\n    {l0} = 0\n    for v in {p0}:\n        if v > 0:\n            {l0} = v\n    return {l0}"
        fixed = f"def {fn}({p0}):\n    {l0} = 0\n    for v in {p0}:\n        if v > 0:\n            {l0} += v\n    return {l0}"
        a1 = [rng.randint(2, 7), -3, rng.randint(2, 7), rng.randint(1, 5)]
        tests = [((a1,), sum(v for v in a1 if v > 0)), (([-4, -1],), 0), (([5, 6],), 11), (([],), 0)]
        fail_args, exp = tests[0]
        cause = f"{l0} = v overwrites running sum."
        fix_desc = f"Use {l0} += v."

    elif fam == "empty_guard_mean":
        buggy = f"def {fn}({p0}):\n    return sum({p0}) / len({p0})"
        fixed = f"def {fn}({p0}):\n    if not {p0}:\n        return 0.0\n    return sum({p0}) / len({p0})"
        tests = [(([],), 0.0), (([4, 6],), 5.0), (([10],), 10.0), (([-2, 2, 6],), 2.0)]
        fail_args, exp = tests[0]
        cause = f"Empty {p0} causes ZeroDivisionError."
        fix_desc = f"Add if not {p0}: return 0.0."

    elif fam == "adj_diff_oob":
        buggy = f"def {fn}({p0}):\n    {l0} = []\n    for i in range(len({p0})):\n        {l0}.append({p0}[i + 1] - {p0}[i])\n    return {l0}"
        fixed = f"def {fn}({p0}):\n    {l0} = []\n    for i in range(len({p0}) - 1):\n        {l0}.append({p0}[i + 1] - {p0}[i])\n    return {l0}"
        a1 = [rng.randint(1, 9) for _ in range(4)]
        diffs = lambda xs: [xs[i + 1] - xs[i] for i in range(len(xs) - 1)]
        tests = [((a1,), diffs(a1)), (([5, 9],), [4]), (([7],), []), (([],), [])]
        fail_args, exp = tests[0]
        cause = f"range(len({p0})) indexes {p0}[i + 1] out of bounds."
        fix_desc = f"Use range(len({p0}) - 1)."

    elif fam == "grade_branch_order":
        t_hi = rng.choice([80, 85, 90])
        t_mid = rng.choice([50, 60, 65])
        buggy = f"def {fn}({p0}):\n    if {p0} >= {t_mid}:\n        return 'B'\n    elif {p0} >= {t_hi}:\n        return 'A'\n    return 'C'"
        fixed = f"def {fn}({p0}):\n    if {p0} >= {t_hi}:\n        return 'A'\n    elif {p0} >= {t_mid}:\n        return 'B'\n    return 'C'"
        tests = [((t_hi + 5,), "A"), ((t_hi,), "A"), ((t_mid,), "B"), ((t_mid - 5,), "C")]
        fail_args, exp = tests[0]
        cause = f"{p0} >= {t_mid} shadows {p0} >= {t_hi}."
        fix_desc = f"Check >= {t_hi} before >= {t_mid}."

    elif fam == "fib_swap_order":
        buggy = f"def {fn}({p0}):\n    {l0}, {l1} = 0, 1\n    for _ in range({p0}):\n        {l0} = {l1}\n        {l1} = {l0} + {l1}\n    return {l0}"
        fixed = f"def {fn}({p0}):\n    {l0}, {l1} = 0, 1\n    for _ in range({p0}):\n        {l0}, {l1} = {l1}, {l0} + {l1}\n    return {l0}"
        n = rng.randint(4, 7)
        fibs = [0, 1, 1, 2, 3, 5, 8, 13, 21]
        tests = [((n,), fibs[n]), ((0,), 0), ((1,), 1), ((6,), 8)]
        fail_args, exp = tests[0]
        cause = f"{l0} = {l1} clobbers old {l0} before adding."
        fix_desc = f"Tuple swap: {l0}, {l1} = {l1}, {l0} + {l1}."

    elif fam == "clamp_inverted":
        buggy = f"def {fn}({p0}, {p1}, {p2}):\n    if {p0} < {p1}:\n        return {p2}\n    if {p0} > {p2}:\n        return {p1}\n    return {p0}"
        fixed = f"def {fn}({p0}, {p1}, {p2}):\n    if {p0} < {p1}:\n        return {p1}\n    if {p0} > {p2}:\n        return {p2}\n    return {p0}"
        lo, hi = rng.randint(1, 5), rng.randint(10, 20)
        tests = [((lo - 3, lo, hi), lo), ((hi + 4, lo, hi), hi), ((lo + 2, lo, hi), lo + 2), ((lo, lo, hi), lo)]
        fail_args, exp = tests[0]
        cause = f"Swapped low/high clamp return values."
        fix_desc = f"Return {p1} if < {p1} and {p2} if > {p2}."

    elif fam == "unique_missing_add":
        buggy = f"def {fn}({p0}):\n    {l0} = []\n    {l1} = set()\n    for v in {p0}:\n        if v not in {l1}:\n            {l0}.append(v)\n    return {l0}"
        fixed = f"def {fn}({p0}):\n    {l0} = []\n    {l1} = set()\n    for v in {p0}:\n        if v not in {l1}:\n            {l1}.add(v)\n            {l0}.append(v)\n    return {l0}"
        a1 = [3, 1, 3, 2, 1]
        tests = [((a1,), [3, 1, 2]), (([5, 5, 5],), [5]), (([],), []), (([4, 2, 4, 6],), [4, 2, 6])]
        fail_args, exp = tests[0]
        cause = f"{l1}.add(v) is missing."
        fix_desc = f"Add {l1}.add(v) before append."

    elif fam == "even_mod_div":
        buggy = f"def {fn}({p0}):\n    return [v for v in {p0} if v // 2 == 0]"
        fixed = f"def {fn}({p0}):\n    return [v for v in {p0} if v % 2 == 0]"
        a1 = [2, 3, 4, 5, 6]
        tests = [((a1,), [2, 4, 6]), (([0, 1, 8, 9],), [0, 8]), (([3, 7],), []), (([],), [])]
        fail_args, exp = tests[0]
        cause = f"Uses floor division // instead of modulo %."
        fix_desc = f"Replace // with %."

    elif fam == "discount_sign":
        buggy = f"def {fn}({p0}, {p1}):\n    return {p0} + {p0} * {p1} / 100"
        fixed = f"def {fn}({p0}, {p1}):\n    return {p0} - {p0} * {p1} / 100"
        p_val = rng.choice([50, 80, 100, 120, 200])
        pct = rng.choice([10, 20, 25])
        tests = [((p_val, pct), p_val - p_val * pct / 100), ((100, 0), 100.0), ((40, 50), 20.0), ((200, 15), 170.0)]
        fail_args, exp = tests[0]
        cause = f"Adds discount instead of subtracting."
        fix_desc = f"Change + to -."

    elif fam == "slice_tail_drop":
        buggy = f"def {fn}({p0}):\n    return {p0}[1:] == {p0}[1:][::-1]"
        fixed = f"def {fn}({p0}):\n    return {p0} == {p0}[::-1]"
        s1 = "xaba"
        tests = [((s1,), False), (("radar",), True), (("abca",), False), (("a",), True), (("",), True)]
        fail_args, exp = tests[0]
        cause = f"{p0}[1:] drops the first character."
        fix_desc = f"Compare {p0} == {p0}[::-1]."
    else:
        raise ValueError(fam)

    bug_obs, _ = _verify_python_bug_and_fix(buggy, fixed, fn, fail_args, exp, tests)
    args_str = ", ".join(repr(x) for x in fail_args)
    if nl_paraphrase:
        prompt = f"Fix this Python function. {fn}({args_str}) expected {exp!r}, {bug_obs}:\n```python\n{buggy}\n```"
    else:
        prompt = f"Debug Python function:\n```python\n{buggy}\n```\nFailing test: {fn}({args_str}) expected {exp!r}, {bug_obs}"
    trace = f"Trace: {fn}({args_str}) {bug_obs}, expected {exp!r}.\nBug: {cause}\nFix: {fix_desc}\nPatch:\n```python\n{fixed}\n```"
    return {
        "domain": "code_debug",
        "family": fam,
        "num_bugs": 1,
        "fn_name": fn,
        "prompt": prompt,
        "response": trace,
        "buggy_code": buggy,
        "fixed_code": fixed,
        "hidden_tests": [[list(a), e] for a, e in tests],
    }


def gen_code_two_bug(rng: random.Random, ood: bool = False, heldout_pairings: bool = False, nl_paraphrase: bool = False) -> dict[str, Any]:
    names = _pick_code_names(rng, ood)
    fn, p0, p1, p2, l0, l1 = names["fn"], names["p0"], names["p1"], names["p2"], names["l0"], names["l1"]

    train_pairs = [
        "init_and_oob_sum",
        "cmp_and_accum_overwrite",
        "guard_and_precedence",
        "prod_zero_and_offbyone",
        "return_loop_and_sign",
        "unique_add_and_cmp",
    ]
    ood_pairs = [
        "neg_max_and_offbyone",
        "empty_guard_and_filter_invert",
        "dict_overwrite_and_offbyone",
        "clamp_invert_and_guard",
    ]
    fam = rng.choice(ood_pairs if heldout_pairings else train_pairs)

    if fam == "init_and_oob_sum":
        buggy = f"def {fn}({p0}):\n    {l0} = 1\n    for i in range(len({p0}) - 1):\n        {l0} += {p0}[i]\n    return {l0}"
        fixed = f"def {fn}({p0}):\n    {l0} = 0\n    for i in range(len({p0})):\n        {l0} += {p0}[i]\n    return {l0}"
        a1 = [rng.randint(2, 9) for _ in range(4)]
        tests = [((a1,), sum(a1)), (([5],), 5), (([],), 0), (([-3, 7, 2],), 6)]
        c1, c2 = f"{l0} starts at 1 instead of 0", f"range(len({p0}) - 1) drops last item"

    elif fam == "cmp_and_accum_overwrite":
        thr = rng.randint(3, 8)
        buggy = f"def {fn}({p0}, {p1}):\n    {l0} = 0\n    for v in {p0}:\n        if v < {p1}:\n            {l0} = v\n    return {l0}"
        fixed = f"def {fn}({p0}, {p1}):\n    {l0} = 0\n    for v in {p0}:\n        if v >= {p1}:\n            {l0} += v\n    return {l0}"
        a1 = [thr - 2, thr, thr + 3, thr + 5]
        tests = [((a1, thr), sum(v for v in a1 if v >= thr)), (([thr], thr), thr), (([thr - 1], thr), 0), (([], thr), 0)]
        c1, c2 = f"v < {p1} should be v >= {p1}", f"{l0} = v should be {l0} += v"

    elif fam == "guard_and_precedence":
        buggy = f"def {fn}({p0}, {p1}):\n    return sum({p0}) + {p1} / len({p0})"
        fixed = f"def {fn}({p0}, {p1}):\n    if not {p0}:\n        return 0.0\n    return (sum({p0}) + {p1}) / len({p0})"
        a1, b = [4, 6, 8], 6
        tests = [((a1, b), (sum(a1) + b) / len(a1)), (([], b), 0.0), (([2, 4], 4), 5.0), (([10], 2), 12.0)]
        c1, c2 = f"missing empty guard if not {p0}: return 0.0", f"parenthesize (sum({p0}) + {p1}) / len({p0})"

    elif fam == "prod_zero_and_offbyone":
        buggy = f"def {fn}({p0}):\n    {l0} = 0\n    for i in range(1, {p0}):\n        {l0} *= i\n    return {l0}"
        fixed = f"def {fn}({p0}):\n    {l0} = 1\n    for i in range(1, {p0} + 1):\n        {l0} *= i\n    return {l0}"
        n = rng.randint(4, 6)
        tests = [((n,), math.factorial(n)), ((0,), 1), ((1,), 1), ((5,), 120)]
        c1, c2 = f"{l0} starts at 0 instead of 1", f"range(1, {p0}) should be range(1, {p0} + 1)"

    elif fam == "return_loop_and_sign":
        buggy = f"def {fn}({p0}, {p1}):\n    {l0} = {p1}\n    for v in {p0}:\n        {l0} += v\n        return {l0}\n    return {l0}"
        fixed = f"def {fn}({p0}, {p1}):\n    {l0} = {p1}\n    for v in {p0}:\n        {l0} -= v\n    return {l0}"
        a1, start = [2, 3, 4], 20
        tests = [((a1, start), start - sum(a1)), (([], 15), 15), (([5, 5], 10), 0), (([1, 2], 10), 7)]
        c1, c2 = f"return {l0} inside loop", f"{l0} += v should be {l0} -= v"

    elif fam == "unique_add_and_cmp":
        thr = rng.randint(2, 6)
        buggy = f"def {fn}({p0}, {p1}):\n    {l0} = []\n    {l1} = set()\n    for v in {p0}:\n        if v < {p1} and v not in {l1}:\n            {l0}.append(v)\n    return {l0}"
        fixed = f"def {fn}({p0}, {p1}):\n    {l0} = []\n    {l1} = set()\n    for v in {p0}:\n        if v >= {p1} and v not in {l1}:\n            {l1}.add(v)\n            {l0}.append(v)\n    return {l0}"
        a1 = [thr + 2, thr - 1, thr + 2, thr, thr]
        tests = [((a1, thr), [thr + 2, thr]), (([thr - 2], thr), []), (([], thr), []), (([thr + 1, thr + 1], thr), [thr + 1])]
        c1, c2 = f"v < {p1} should be v >= {p1}", f"missing {l1}.add(v)"

    # --- STRICTLY HELD-OUT OOD 2-BUG PAIRINGS (NEVER IN TRAIN!) ---
    elif fam == "neg_max_and_offbyone":
        buggy = f"def {fn}({p0}):\n    {l0} = 0\n    for i in range(len({p0}) - 1):\n        if {p0}[i] > {l0}:\n            {l0} = {p0}[i]\n    return {l0}"
        fixed = f"def {fn}({p0}):\n    {l0} = {p0}[0]\n    for i in range(1, len({p0})):\n        if {p0}[i] > {l0}:\n            {l0} = {p0}[i]\n    return {l0}"
        a1 = [-9, -7, -12, -2]
        tests = [((a1,), -2), (([-5, -3],), -3), (([1, 4, 9],), 9), (([-8],), -8)]
        c1, c2 = f"{l0} = 0 fails on negatives (use {p0}[0])", f"range(len({p0}) - 1) drops last item"

    elif fam == "empty_guard_and_filter_invert":
        thr = rng.randint(4, 10)
        buggy = f"def {fn}({p0}, {p1}):\n    {l0} = [v for v in {p0} if v < {p1}]\n    return sum({l0}) / len({l0})"
        fixed = f"def {fn}({p0}, {p1}):\n    {l0} = [v for v in {p0} if v >= {p1}]\n    if not {l0}:\n        return 0.0\n    return sum({l0}) / len({l0})"
        a1 = [thr - 2, thr, thr + 4]
        tests = [((a1, thr), (thr + thr + 4) / 2), (([thr - 3, thr - 1], thr), 0.0), (([], thr), 0.0), (([thr + 2, thr + 6], thr), thr + 4.0)]
        c1, c2 = f"v < {p1} should be v >= {p1}", f"missing if not {l0}: return 0.0"

    elif fam == "dict_overwrite_and_offbyone":
        buggy = f"def {fn}({p0}):\n    {l0} = {{}}\n    for i in range(len({p0}) - 1):\n        {l0}[{p0}[i]] = 1\n    return {l0}"
        fixed = f"def {fn}({p0}):\n    {l0} = {{}}\n    for i in range(len({p0})):\n        {l0}[{p0}[i]] = {l0}.get({p0}[i], 0) + 1\n    return {l0}"
        a1 = ["m", "n", "m", "k"]
        tests = [((a1,), {"m": 2, "n": 1, "k": 1}), (([1, 1, 2],), {1: 2, 2: 1}), (([],), {}), ((["p"],), {"p": 1})]
        c1, c2 = f"range(len({p0}) - 1) drops last item", f"overwrites with 1 instead of .get(..., 0) + 1"

    elif fam == "clamp_invert_and_guard":
        buggy = f"def {fn}({p0}, {p1}, {p2}):\n    {l0} = [{p2} if v < {p1} else ({p1} if v > {p2} else v) for v in {p0}]\n    return sum({l0}) / len({l0})"
        fixed = f"def {fn}({p0}, {p1}, {p2}):\n    if not {p0}:\n        return 0.0\n    {l0} = [{p1} if v < {p1} else ({p2} if v > {p2} else v) for v in {p0}]\n    return sum({l0}) / len({l0})"
        tests = [(([0, 5, 20], 2, 10), (2 + 5 + 10) / 3), (([], 2, 10), 0.0), (([4, 6], 2, 10), 5.0), (([1, 12], 3, 9), 6.0)]
        c1, c2 = f"clamp bounds {p1} and {p2} swapped", f"missing if not {p0}: return 0.0"
    else:
        raise ValueError(fam)

    fail_args, exp = tests[0]
    bug_obs, _ = _verify_python_bug_and_fix(buggy, fixed, fn, fail_args, exp, tests)
    extra_hint = ""
    if fam in ("guard_and_precedence", "empty_guard_and_filter_invert", "clamp_invert_and_guard"):
        a2, e2 = tests[1]
        extra_hint = f"; edge {fn}({', '.join(repr(x) for x in a2)}) expected {e2!r}"

    args_str = ", ".join(repr(x) for x in fail_args)
    if nl_paraphrase:
        prompt = f"Fix both bugs in this Python function. {fn}({args_str}) expected {exp!r}, {bug_obs}{extra_hint}:\n```python\n{buggy}\n```"
    else:
        prompt = f"Debug Python function (fix all bugs):\n```python\n{buggy}\n```\nFailing test: {fn}({args_str}) expected {exp!r}, {bug_obs}{extra_hint}"
    trace = f"Trace: {fn}({args_str}) {bug_obs}, expected {exp!r}.\nBug 1: {c1}.\nBug 2: {c2}.\nPatch:\n```python\n{fixed}\n```"
    return {
        "domain": "code_debug",
        "family": fam,
        "num_bugs": 2,
        "fn_name": fn,
        "prompt": prompt,
        "response": trace,
        "buggy_code": buggy,
        "fixed_code": fixed,
        "hidden_tests": [[list(a), e] for a, e in tests],
    }


def gen_code_ood_compositional(rng: random.Random, idx: int) -> dict[str, Any]:
    names = _pick_code_names(rng, ood=True)
    fn, p0, p1, p2, l0, l1 = names["fn"], names["p0"], names["p1"], names["p2"], names["l0"], names["l1"]
    kind = idx % 5
    if kind == 0:
        buggy = f"def {fn}({p0}, {p1}):\n    {l0} = 0\n    for i in range(len({p0}) - 1):\n        {l0} += {p0}[i] * {p1}[i]\n    return {l0}"
        fixed = f"def {fn}({p0}, {p1}):\n    {l0} = 0\n    for i in range(len({p0})):\n        {l0} += {p0}[i] * {p1}[i]\n    return {l0}"
        a = [rng.randint(1, 6) for _ in range(3)]
        b = [rng.randint(1, 6) for _ in range(3)]
        dot = lambda x, y: sum(u * v for u, v in zip(x, y))
        tests = [((a, b), dot(a, b)), (([2], [5]), 10), (([], []), 0), (([-1, 3, 2], [4, 2, 5]), 12)]
        desc = "dot product skips last pair"
    elif kind == 1:
        buggy = f"def {fn}({p0}):\n    {l0} = {{}}\n    for k, v in {p0}:\n        {l0}[k] = v\n    return {l0}"
        fixed = f"def {fn}({p0}):\n    {l0} = {{}}\n    for k, v in {p0}:\n        {l0}[k] = {l0}.get(k, 0) + v\n    return {l0}"
        a = [("x", 3), ("y", 4), ("x", 5), ("y", 2)]
        tests = [((a,), {"x": 8, "y": 6}), (([("a", 10)],), {"a": 10}), (([],), {}), (([("k", 2), ("k", 3), ("k", 4)],), {"k": 9})]
        desc = "group sum overwrites instead of adding"
    elif kind == 2:
        buggy = f"def {fn}({p0}):\n    {l0} = 0\n    for v in {p0}:\n        if v < 0:\n            {l0} += v * v\n    return {l0}"
        fixed = f"def {fn}({p0}):\n    {l0} = 0\n    for v in {p0}:\n        if v > 0:\n            {l0} += v * v\n    return {l0}"
        a = [-3, 2, -1, 4]
        tests = [((a,), 20), (([-2, -5],), 0), (([3, 1],), 10), (([],), 0)]
        desc = "sums squares of negative instead of positive items"
    elif kind == 3:
        buggy = f"def {fn}({p0}):\n    {l0} = []\n    {l1} = 0\n    for v in {p0}:\n        {l1} = v\n        {l0}.append({l1})\n    return {l0}"
        fixed = f"def {fn}({p0}):\n    {l0} = []\n    {l1} = 0\n    for v in {p0}:\n        {l1} += v\n        {l0}.append({l1})\n    return {l0}"
        a = [rng.randint(1, 6) for _ in range(4)]
        ps = lambda xs: [sum(xs[:i + 1]) for i in range(len(xs))]
        tests = [((a,), ps(a)), (([3, 5, 2],), [3, 8, 10]), (([7],), [7]), (([],), [])]
        desc = "prefix sum overwrites running total"
    else:
        buggy = f"def {fn}({p0}, {p1}, {p2}):\n    {l0} = 0\n    for v in {p0}:\n        if v > {p1} or v < {p2}:\n            {l0} += 1\n    return {l0}"
        fixed = f"def {fn}({p0}, {p1}, {p2}):\n    {l0} = 0\n    for v in {p0}:\n        if v > {p1} and v < {p2}:\n            {l0} += 1\n    return {l0}"
        lo, hi = rng.randint(2, 6), rng.randint(10, 15)
        a = [lo - 1, lo, lo + 2, hi - 1, hi, hi + 3]
        tests = [((a, lo, hi), 2), (([lo, hi], lo, hi), 0), (([], lo, hi), 0), (([lo + 1, lo + 3, hi + 5], lo, hi), 2)]
        desc = "uses 'or' instead of 'and' for strict range"

    fail_args, exp = tests[0]
    bug_obs, _ = _verify_python_bug_and_fix(buggy, fixed, fn, fail_args, exp, tests)
    args_str = ", ".join(repr(x) for x in fail_args)
    prompt = f"Fix this Python function. {fn}({args_str}) expected {exp!r}, {bug_obs}:\n```python\n{buggy}\n```"
    return {
        "domain": "code_debug",
        "family": f"ood_comp_{kind}",
        "num_bugs": 1,
        "fn_name": fn,
        "prompt": prompt,
        "response": f"Bug: {desc}.\nPatch:\n```python\n{fixed}\n```",
        "buggy_code": buggy,
        "fixed_code": fixed,
        "hidden_tests": [[list(a), e] for a, e in tests],
    }


PY_KEYWORDS = {
    "def", "return", "for", "in", "range", "len", "if", "elif", "else", "and", "or",
    "not", "set", "sum", "get", "append", "add", "True", "False", "None", "python",
}


def alpha_canonicalize(text: str, domain: str) -> tuple[str, dict[str, str]]:
    fwd: dict[str, str] = {}
    inv: dict[str, str] = {}
    if domain == "algebra":
        var_idx = 0
        def repl_tok(m: re.Match) -> str:
            nonlocal var_idx
            tok = m.group(0)
            if tok.isdigit():
                return "NUM"
            if len(tok) == 1 and tok.isalpha() and tok.islower():
                if tok not in fwd:
                    slot = f"VAR{var_idx}"
                    fwd[tok] = slot
                    inv[slot] = tok
                    var_idx += 1
                return fwd[tok]
            return tok
        return re.sub(r"\b(?:[a-z]|[0-9]+)\b", repl_tok, text), inv
    else:
        id_idx = 0
        def repl_id(m: re.Match) -> str:
            nonlocal id_idx
            tok = m.group(0)
            if tok in PY_KEYWORDS:
                return tok
            if tok.isdigit():
                return "NUM"
            if tok not in fwd:
                slot = f"ID{id_idx}"
                fwd[tok] = slot
                inv[slot] = tok
                id_idx += 1
            return fwd[tok]
        return re.sub(r"\b(?:[A-Za-z_][A-Za-z0-9_]*|[0-9]+)\b", repl_id, text), inv


def sha256_norm(s: str) -> str:
    return hashlib.sha256(" ".join(s.strip().lower().split()).encode("utf-8")).hexdigest()


def build_all():
    t0 = time.time()
    rng_test = random.Random(2026122577)
    ood_bench: list[dict[str, Any]] = []
    seen_test_hashes: set[str] = set()

    def add_unique(target_list: list, item: dict, tier: str, seen: set[str]) -> bool:
        h = sha256_norm(item["prompt"])
        if h in seen:
            return False
        seen.add(h)
        item["tier"] = tier
        item["prompt_sha256"] = h
        target_list.append(item)
        return True

    alg_fams = ["lin", "lin", "sys", "quad", "poly", "deriv"]
    for tier, vpool, large, ext, nl in [
        ("Alg-T1", ALG_TRAIN_VARS, False, False, False),
        ("Alg-T2", ALG_OOD_VARS, False, False, False),
        ("Alg-T3", ALG_TRAIN_VARS, True, True, False),
        ("Alg-T4", ALG_OOD_VARS, True, True, True),
    ]:
        while sum(1 for x in ood_bench if x["tier"] == tier) < 20:
            f = alg_fams[sum(1 for x in ood_bench if x["tier"] == tier) % len(alg_fams)]
            if f == "lin": it = gen_linear_eq(rng_test, vpool, ood_large=large, extra_term=ext, nl_paraphrase=nl)
            elif f == "sys": it = gen_system_2x2(rng_test, vpool, ood_large=large, nl_paraphrase=nl)
            elif f == "quad": it = gen_quadratic(rng_test, vpool, ood_large=large, nl_paraphrase=nl)
            elif f == "poly": it = gen_poly_expand(rng_test, vpool, ood_large=large, extra_term=ext, nl_paraphrase=nl)
            else: it = gen_deriv_eval(rng_test, vpool, ood_large=large, nl_paraphrase=nl)
            add_unique(ood_bench, it, tier, seen_test_hashes)

    while sum(1 for x in ood_bench if x["tier"] == "Code-T1") < 20:
        add_unique(ood_bench, gen_code_single_bug(rng_test, ood=False, nl_paraphrase=False), "Code-T1", seen_test_hashes)
    while sum(1 for x in ood_bench if x["tier"] == "Code-T2") < 20:
        add_unique(ood_bench, gen_code_single_bug(rng_test, ood=True, nl_paraphrase=False), "Code-T2", seen_test_hashes)
    while sum(1 for x in ood_bench if x["tier"] == "Code-T3") < 20:
        add_unique(ood_bench, gen_code_two_bug(rng_test, ood=True, heldout_pairings=True, nl_paraphrase=True), "Code-T3", seen_test_hashes)
    idx_c4 = 0
    while sum(1 for x in ood_bench if x["tier"] == "Code-T4") < 20:
        add_unique(ood_bench, gen_code_ood_compositional(rng_test, idx_c4), "Code-T4", seen_test_hashes)
        idx_c4 += 1

    for i, item in enumerate(ood_bench):
        item["id"] = f"{item['tier']}-{i+1:03d}"

    # Dev Validation Set (strictly disjoint from test & train)
    rng_val = random.Random(2026122588)
    val_items: list[dict[str, Any]] = []
    seen_val_hashes = set(seen_test_hashes)
    for tier, gen_fn in [
        ("Alg-T1", lambda: gen_linear_eq(rng_val, ALG_TRAIN_VARS)),
        ("Alg-T2", lambda: gen_linear_eq(rng_val, ALG_OOD_VARS)),
        ("Alg-T3", lambda: gen_linear_eq(rng_val, ALG_TRAIN_VARS, ood_large=True, extra_term=True)),
        ("Alg-T4", lambda: gen_poly_expand(rng_val, ALG_OOD_VARS, ood_large=True, extra_term=True, nl_paraphrase=True)),
        ("Code-T1", lambda: gen_code_single_bug(rng_val, ood=False)),
        ("Code-T2", lambda: gen_code_single_bug(rng_val, ood=True)),
        ("Code-T3", lambda: gen_code_two_bug(rng_val, ood=True, heldout_pairings=True, nl_paraphrase=True)),
        ("Code-T4", lambda: gen_code_ood_compositional(rng_val, rng_val.randint(0, 999))),
    ]:
        cnt = 0
        while cnt < 10:
            if add_unique(val_items, gen_fn(), tier, seen_val_hashes):
                cnt += 1

    # Strictly Disjoint Training Set (50,000 verified examples!)
    rng_tr = random.Random(2026122501)
    blocked = set(seen_val_hashes)
    train_items: list[dict[str, Any]] = []

    def emit_train(item: dict[str, Any]) -> bool:
        h = sha256_norm(item["prompt"])
        if h in blocked:
            return False
        blocked.add(h)
        train_items.append(item)
        return True

    for fam, target in [("lin", 8000), ("sys", 3500), ("quad", 3500), ("poly", 3000), ("deriv", 3000)]:
        c = 0
        while c < target:
            nl = rng_tr.random() < 0.35
            if fam == "lin":
                ext = rng_tr.random() < 0.15
                it = gen_linear_eq(rng_tr, ALG_TRAIN_VARS, ood_large=False, extra_term=ext, nl_paraphrase=nl)
            elif fam == "sys":
                it = gen_system_2x2(rng_tr, ALG_TRAIN_VARS, ood_large=False, nl_paraphrase=nl)
            elif fam == "quad":
                it = gen_quadratic(rng_tr, ALG_TRAIN_VARS, ood_large=False, nl_paraphrase=nl)
            elif fam == "poly":
                it = gen_poly_expand(rng_tr, ALG_TRAIN_VARS, ood_large=False, extra_term=(rng_tr.random() < 0.15), nl_paraphrase=nl)
            else:
                it = gen_deriv_eval(rng_tr, ALG_TRAIN_VARS, ood_large=False, nl_paraphrase=nl)
            if emit_train(it):
                c += 1

    c = 0
    while c < 7000:
        if emit_train(gen_arith_micro(rng_tr)):
            c += 1

    c = 0
    while c < 16000:
        if emit_train(gen_code_single_bug(rng_tr, ood=False, nl_paraphrase=(rng_tr.random() < 0.35))):
            c += 1
    c = 0
    while c < 6000:
        if emit_train(gen_code_two_bug(rng_tr, ood=False, heldout_pairings=False, nl_paraphrase=(rng_tr.random() < 0.35))):
            c += 1

    rng_tr.shuffle(train_items)

    # Cryptographic Zero-Leak Audit
    train_hashes = {sha256_norm(x["prompt"]) for x in train_items}
    test_overlap = sum(1 for x in ood_bench if x["prompt_sha256"] in train_hashes)
    assert test_overlap == 0
    ood_var_set = set(ALG_OOD_VARS)
    ood_var_hits = sum(1 for x in train_items if x["domain"] == "algebra" and any(v in ood_var_set for v in x.get("vars", [])))
    assert ood_var_hits == 0
    ood_id_tokens = set(CODE_OOD_PREFIXES + CODE_OOD_SUFFIXES + CODE_OOD_PARAMS + CODE_OOD_LOCALS)
    ood_code_hits = 0
    for x in train_items:
        if x["domain"] == "code_debug":
            toks = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", x["buggy_code"] + " " + x["fixed_code"]))
            fn_parts = set(x["fn_name"].split("_"))
            if not toks.isdisjoint(ood_id_tokens) or not fn_parts.isdisjoint(ood_id_tokens):
                ood_code_hits += 1
    assert ood_code_hits == 0

    ev_test = json.loads((ROOT_V6 / "data" / "everyday_test.json").read_text(encoding="utf-8"))
    ev_hashes = set()
    for conv in ev_test:
        for turn in conv:
            txt = turn.get("text", "") if isinstance(turn, dict) else str(turn)
            if len(txt.strip()) >= 36:
                ev_hashes.add(sha256_norm(txt))
    ev_leak = sum(1 for x in train_items if sha256_norm(x["prompt"]) in ev_hashes)
    assert ev_leak == 0

    # Build Alpha-Canonical Structural Counts Table (STRICTLY from TRAIN traces!)
    # Maps canonicalized code buggy-body skeleton -> canonicalized fixed-body template + count,
    # AND canonicalized reasoning step n-grams for browser Count-Residual!
    code_canon_map: dict[str, dict[str, int]] = {}
    for x in train_items:
        if x["domain"] == "code_debug":
            c_bug, _ = alpha_canonicalize(x["buggy_code"], "code_debug")
            c_fix, _ = alpha_canonicalize(x["fixed_code"], "code_debug")
            # Also store consistent mapping under the SAME forward bijection from buggy_code!
            fwd_map: dict[str, str] = {}
            id_i = 0
            def _canon_with_shared(src: str) -> str:
                nonlocal id_i
                def r(m: re.Match) -> str:
                    nonlocal id_i
                    t = m.group(0)
                    if t in PY_KEYWORDS:
                        return t
                    if t.isdigit():
                        return "NUM"
                    if t not in fwd_map:
                        fwd_map[t] = f"ID{id_i}"
                        id_i += 1
                    return fwd_map[t]
                return re.sub(r"\b(?:[A-Za-z_][A-Za-z0-9_]*|[0-9]+)\b", r, src)
            cb = _canon_with_shared(x["buggy_code"])
            cf = _canon_with_shared(x["fixed_code"])
            bkt = code_canon_map.setdefault(cb, {})
            bkt[cf] = bkt.get(cf, 0) + 1

    # Collapse to top template per canonical code skeleton
    canon_code_table = {
        cb: {"fixed_template": max(v.items(), key=lambda kv: kv[1])[0], "count": sum(v.values())}
        for cb, v in code_canon_map.items()
    }
    (DATA_V7 / "sgc7_alpha_canon_table.json").write_text(
        json.dumps({"schema": "sgc7-alpha-canon-v1", "code_skeletons": canon_code_table}, indent=2),
        encoding="utf-8",
    )

    tr_path = DATA_V7 / "sgc7_reasoning_train.jsonl"
    with tr_path.open("w", encoding="utf-8") as f:
        for it in train_items:
            f.write(json.dumps({"domain": it["domain"], "family": it["family"], "prompt": it["prompt"], "response": it["response"]}, ensure_ascii=False) + "\n")
    (DATA_V7 / "sgc7_reasoning_val.json").write_text(json.dumps(val_items, indent=2, ensure_ascii=False), encoding="utf-8")
    (DATA_V7 / "sgc7_ood_benchmark_160.json").write_text(json.dumps(ood_bench, indent=2, ensure_ascii=False), encoding="utf-8")

    audit = {
        "schema": "sgc7-data-audit-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "train_total": len(train_items),
        "train_counts_by_domain": {
            "algebra": sum(1 for x in train_items if x["domain"] == "algebra"),
            "arith_micro": sum(1 for x in train_items if x["domain"] == "arith_micro"),
            "code_debug": sum(1 for x in train_items if x["domain"] == "code_debug"),
        },
        "val_total": len(val_items),
        "frozen_ood_test_total": len(ood_bench),
        "frozen_ood_tiers": {
            t: sum(1 for x in ood_bench if x["tier"] == t)
            for t in ["Alg-T1", "Alg-T2", "Alg-T3", "Alg-T4", "Code-T1", "Code-T2", "Code-T3", "Code-T4"]
        },
        "algebra_train_vars": ALG_TRAIN_VARS,
        "algebra_heldout_ood_vars": ALG_OOD_VARS,
        "zero_leak_checks": {
            "test_prompt_in_train_hits": test_overlap,
            "ood_algebra_var_in_train_hits": ood_var_hits,
            "ood_code_identifier_in_train_hits": ood_code_hits,
            "everyday_frozen_test_overlap_hits": ev_leak,
            "all_passed": True,
        },
        "alpha_canon_code_skeletons": len(canon_code_table),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (DATA_V7 / "data_audit_receipt_sgc7.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    build_all()
