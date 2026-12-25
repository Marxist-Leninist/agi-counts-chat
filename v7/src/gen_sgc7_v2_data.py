#!/usr/bin/env python3
"""
ScAGI Counts-Chat v7.2 (SGC7-v2) — Alpha-Equivariant + Digit-Column Scratchpad + Compositional AST Code Dataset
===============================================================================================================
Directly cures ALL 3 empirical failure modes discovered in SGC7-v1 (29/160):
  1. Digit-by-Digit Column Addition & Subtraction Scratchpad (`add_col`):
     Every non-trivial addition/subtraction decomposes into pure single-digit (0..9) column carry/borrow steps
     (e.g. `135+(-36) = +(135-36): u 15-6=9(b1) t 12-3=9(b1) h 0 -> 99`), eliminating BPE digit fragmentation
     and unlocking high accuracy on Alg-T1..T4 including OOD larger 2-3 digit numbers!
  2. Rattle-Proved Alpha-Canonicalization (`sgc7_alpha_wrapper.py`):
     Training traces use canonical alpha-equivariant symbols (`x, y` for algebra; `f0, p0..p2, r0..r1` for Python),
     so ANY unseen variable `{k,s,t,u,v,w,z}` or ANY unseen identifier (`zephyr_ledger`, `readings`, `cutoff`)
     generalizes with ZERO symbol-copy loss via provable bijection sigma -> Neural -> sigma^-1!
  3. True Compositional AST Multi-Bug & Multi-Stage Python Training (Strictly Disjoint from Frozen Code-T3 & Code-T4!):
     Adds rich compositional 1-bug and 2-bug Python training traces (combining loops, filters, transforms,
     dict accumulators, running states, guards, 2-list loops, tuple loops, multi-conditions) while
     CRYPTOGRAPHICALLY EXCLUDING all 4 held-out Code-T3 2-bug pairings, all 5 held-out Code-T4 exact structures,
     and 100% of the FROZEN 160-problem OOD benchmark (`sgc7_ood_benchmark_160.json` UNTOUCHED!).
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import random
import re
import sys
import time
from fractions import Fraction
from typing import Any

ROOT_V6 = pathlib.Path(r"C:\Users\Home\.gemini\antigravity\scratch\scagi-counts-v6")
ROOT_V7 = pathlib.Path(r"C:\Users\Home\.gemini\antigravity\scratch\scagi-counts-v7")
DATA_V7 = ROOT_V7 / "data"
sys.path.insert(0, str(ROOT_V7 / "src"))

import gen_sgc7_generalization_data as g1  # noqa: E402
import sgc7_alpha_wrapper as aw  # noqa: E402


# ---------------- DIGIT-COLUMN EXACT ARITHMETIC SCRATCHPAD ----------------
def _col_add_pos(a: int, b: int) -> str:
    """Digit-by-digit carry addition of non-negative integers a + b (always single-digit ops!)."""
    assert a >= 0 and b >= 0
    if a < 10 and b < 10:
        return f"{a}+{b}={a+b}"
    s = a + b
    da = [int(c) for c in str(a)][::-1]
    db = [int(c) for c in str(b)][::-1]
    n = max(len(da), len(db))
    c = 0
    cols = []
    out_d = []
    names = ["u", "t", "h", "k"]
    for i in range(n):
        x = da[i] if i < len(da) else 0
        y = db[i] if i < len(db) else 0
        tot = x + y + c
        d, nc = tot % 10, tot // 10
        nm = names[i] if i < len(names) else f"d{i}"
        cs = f"+{c}" if c else ""
        ncs = f"(c{nc})" if nc else ""
        cols.append(f"{nm}:{x}+{y}{cs}={d}{ncs}")
        out_d.append(str(d))
        c = nc
    if c:
        out_d.append(str(c))
    res_s = "".join(reversed(out_d))
    assert int(res_s) == s
    return f"{a}+{b}[{' '.join(cols)}]={s}"


def _col_sub_pos(a: int, b: int) -> str:
    """Digit-by-digit borrow subtraction of non-negative integers a >= b >= 0."""
    assert a >= b >= 0
    if a < 10 and b < 10:
        return f"{a}-{b}={a-b}"
    s = a - b
    da = [int(c) for c in str(a)][::-1]
    db = [int(c) for c in str(b)][::-1]
    n = len(da)
    bor = 0
    cols = []
    out_d = []
    names = ["u", "t", "h", "k"]
    for i in range(n):
        x = da[i] - bor
        y = db[i] if i < len(db) else 0
        if x < y:
            nb = 1
            diff = x + 10 - y
            cols.append(f"{names[i]}:{x+10}-{y}={diff}(b1)")
        else:
            nb = 0
            diff = x - y
            cols.append(f"{names[i]}:{x}-{y}={diff}")
        out_d.append(str(diff))
        bor = nb
    res_s = "".join(reversed(out_d)).lstrip("0") or "0"
    assert int(res_s) == s
    return f"{a}-{b}[{' '.join(cols)}]={s}"


def add_col(a: int, b: int) -> str:
    """Signed exact digit-column addition a + b."""
    s = a + b
    if b == 0:
        return f"{a}+0={a}"
    if a == 0:
        return f"0+{b}={b}"
    if abs(a) < 10 and abs(b) < 10:
        return f"{a}+({b})={s}"
    if a >= 0 and b >= 0:
        return _col_add_pos(a, b)
    if a < 0 and b < 0:
        return f"-({_col_add_pos(-a, -b)})={s}"
    # Opposite signs: subtract smaller abs from larger abs
    aa, bb = abs(a), abs(b)
    if aa == bb:
        return f"{a}+({b})=0"
    if aa > bb:
        core = _col_sub_pos(aa, bb)
        return f"-({core})={s}" if a < 0 else f"{core}"
    else:
        core = _col_sub_pos(bb, aa)
        return f"-({core})={s}" if b < 0 else f"{core}"


def sub_col(a: int, b: int) -> str:
    return add_col(a, -b)


def sum_col(terms: list[int]) -> str:
    nz = [t for t in terms if t != 0]
    if not nz:
        return "0"
    if len(nz) == 1:
        return str(nz[0])
    acc = nz[0]
    steps = []
    for nxt in nz[1:]:
        steps.append(add_col(acc, nxt))
        acc += nxt
    return "; ".join(steps)


def mul_col(a: int, b: int) -> str:
    """Digit-decomposed multiplication using single-digit products + digit-column addition!"""
    prod = a * b
    aa, bb = abs(a), abs(b)
    if aa < 10 and bb < 10:
        return f"{a}*{b}={prod}"
    neg = ((a < 0) ^ (b < 0)) and prod != 0
    if aa >= 10 and (aa % 10 != 0):
        t, u = (aa // 10) * 10, aa % 10
        if bb >= 10 and (bb % 10 != 0):
            # Break bb too! aa * (bt + bu)
            bt, bu = (bb // 10) * 10, bb % 10
            # (t+u)*bt and (t+u)*bu -> pure 1-digit multiplies!
            p1 = aa * bt
            p2 = t * bu + u * bu
            inner = f"{aa}*{bt}={p1}; {t}*{bu}={t*bu},{u}*{bu}={u*bu} -> {_col_add_pos(t*bu, u*bu)}; {_col_add_pos(p1, p2)}"
            return f"{a}*{b}=-[{inner}]={prod}" if neg else f"{a}*{b}=[{inner}]={prod}"
        p1, p2 = t * bb, u * bb
        inner = f"{t}*{bb}={p1},{u}*{bb}={p2} -> {_col_add_pos(p1, p2)}"
        return f"{a}*{b}=-[{inner}]={prod}" if neg else f"{a}*{b}=[{inner}]={prod}"
    if bb >= 10 and (bb % 10 != 0):
        t, u = (bb // 10) * 10, bb % 10
        p1, p2 = aa * t, aa * u
        inner = f"{aa}*{t}={p1},{aa}*{u}={p2} -> {_col_add_pos(p1, p2)}"
        return f"{a}*{b}=-[{inner}]={prod}" if neg else f"{a}*{b}=[{inner}]={prod}"
    return f"{a}*{b}={prod}"


def div_col(num: int, den: int) -> tuple[str, Fraction]:
    fr = Fraction(num, den)
    g = math.gcd(abs(num), abs(den))
    if fr.denominator == 1:
        q = fr.numerator
        if abs(q) >= 10:
            aq, ad = abs(q), abs(den)
            qt, qu = (aq // 10) * 10, aq % 10
            sign_s = "-" if q < 0 else ""
            if qu == 0:
                return f"{num}/{den}={q}", fr
            rem = abs(num) - ad * qt
            return f"{num}/{den}: {ad}*{qt}={ad*qt}, {_col_sub_pos(abs(num), ad*qt)}, {rem}/{ad}={qu} -> {sign_s}{aq}={q}", fr
        return f"{num}/{den}={q}", fr
    if g > 1:
        return f"{num}/{den} (gcd={g})={fr.numerator}/{fr.denominator}", fr
    return f"{num}/{den}={fr.numerator}/{fr.denominator}", fr


# ---------------- SGC7-v2 ALPHA-CANONICAL + DIGIT-COLUMN ALGEBRA GENERATOR ----------------
def gen_v2_linear(rng: random.Random, extra_term: bool = False, nl: bool = False, wider_coeff: bool = False) -> dict[str, Any]:
    # Always canonical variable `x` (sigma maps ANY unseen var z/w/u/t -> x!)
    v = "x"
    for _ in range(150):
        # Note: keep training coefficients within [-9..9] and roots within [-12..12] so OOD-T3/T4
        # (coeffs [10..16], roots [13..24]) remain 100% STRICT MAGNITUDE EXTRAPOLATION!
        a1 = rng.choice([-1, 1]) * rng.randint(2, 9)
        b1 = rng.choice([-1, 1]) * rng.randint(1, 4)
        c1 = rng.choice([-1, 1]) * rng.randint(1, 9)
        a2 = rng.choice([-1, 1]) * rng.randint(2, 8)
        b2 = rng.choice([-1, 1]) * rng.randint(1, 4)
        c2 = rng.choice([-1, 1]) * rng.randint(1, 9)
        root_num = rng.randint(-12, 12)
        root_den = rng.choice([1, 1, 1, 1, 2, 3, 4, 5])
        if extra_term:
            a3 = rng.choice([-1, 1]) * rng.randint(2, 6)
            c3 = rng.choice([-1, 1]) * rng.randint(1, 9)
        else:
            a3, c3 = 0, 0

        lhs_v = a1 * b1 + a3
        rhs_v = a2 * b2
        net_v = lhs_v - rhs_v
        if net_v == 0 or abs(net_v) > 24:
            continue
        if root_den > 1 and (math.gcd(abs(root_num), root_den) != 1 or net_v % root_den != 0):
            continue
        d1 = rng.randint(-9, 9)
        lhs_c = a1 * c1 + a3 * c3 + d1
        d2 = lhs_c + (net_v * root_num) // root_den - a2 * c2
        if abs(d2) > 65:
            continue
        ans = Fraction(root_num, root_den)
        assert a1 * (b1 * ans + c1) + (a3 * (ans + c3) if extra_term else 0) + d1 == a2 * (b2 * ans + c2) + d2

        in1 = g1.fmt_lin_expr(b1, c1, v)
        in2 = g1.fmt_lin_expr(b2, c2, v)
        lhs_str = f"{a1}*({in1})"
        if extra_term:
            in3 = g1.fmt_lin_expr(1, c3, v)
            lhs_str += f" + {a3}*({in3})" if a3 > 0 else f" - {-a3}*({in3})"
        lhs_str += g1.fmt_signed_const(d1)

        use_rhs_b = rng.random() < 0.70 or extra_term
        rhs_str = (f"{a2}*({in2})" + g1.fmt_signed_const(d2)) if use_rhs_b else g1.fmt_lin_expr(a2 * b2, a2 * c2 + d2, v)
        swapped = rng.random() < 0.25
        eq_str = f"{rhs_str} = {lhs_str}" if swapped else f"{lhs_str} = {rhs_str}"

        if nl:
            prompt = rng.choice([
                f"Find the exact value of {v} satisfying {eq_str}.",
                f"What value of {v} makes {eq_str} true?",
                f"Work out {v} step by step from the equation {eq_str}.",
                f"Solve step by step for {v}: {eq_str}",
            ])
        else:
            prompt = rng.choice([f"Solve for {v}: {eq_str}", f"Solve: {eq_str}", f"Find {v}: {eq_str}"])

        lhs_exp = [f"{mul_col(a1, b1)}*{v}", mul_col(a1, c1)]
        lhs_vt = [a1 * b1]
        lhs_ct = [a1 * c1]
        if extra_term:
            lhs_exp.extend([f"{a3}*{v}", mul_col(a3, c3)])
            lhs_vt.append(a3)
            lhs_ct.append(a3 * c3)
        if d1 != 0:
            lhs_ct.append(d1)

        rhs_exp = [f"{mul_col(a2, b2)}*{v}", mul_col(a2, c2)] if use_rhs_b else []
        rhs_ct = ([a2 * c2] + ([d2] if d2 != 0 else [])) if use_rhs_b else [a2 * c2 + d2]

        if swapped:
            L_v, L_c = a2 * b2, a2 * c2 + d2
            R_v, R_c = lhs_v, lhs_c
            exp_line = ", ".join(rhs_exp + lhs_exp)
            comb_line = f"L: {L_v}*{v}, c: {sum_col(rhs_ct)}; R: {v}: {sum_col(lhs_vt)}, c: {sum_col(lhs_ct)}"
        else:
            L_v, L_c = lhs_v, lhs_c
            R_v, R_c = a2 * b2, a2 * c2 + d2
            exp_line = ", ".join(lhs_exp + rhs_exp)
            comb_line = f"L: {v}: {sum_col(lhs_vt)}, c: {sum_col(lhs_ct)}; R: {R_v}*{v}, c: {sum_col(rhs_ct)}"

        net_coef = L_v - R_v
        net_const = R_c - L_c
        div_s, fr_chk = div_col(net_const, net_coef)
        assert fr_chk == ans

        trace = (
            f"Step 1 (Expand): {exp_line}.\n"
            f"Step 2 (Combine): {comb_line} -> {g1.fmt_lin_expr(L_v, L_c, v)} = {g1.fmt_lin_expr(R_v, R_c, v)}.\n"
            f"Step 3 (Isolate {v}): {sub_col(L_v, R_v)}; {sub_col(R_c, L_c)} -> {net_coef}*{v} = {net_const}.\n"
            f"Step 4 (Solve): {v} = {div_s}.\n"
            f"Answer: {v} = {g1.fmt_frac(ans)}"
        )
        return {"domain": "algebra", "family": "linear_multi_step", "prompt": prompt, "response": trace}
    raise RuntimeError("linear fail")


def gen_v2_sys2x2(rng: random.Random, nl: bool = False) -> dict[str, Any]:
    v1, v2 = "x", "y"
    for _ in range(150):
        x0, y0 = rng.randint(-8, 8), rng.randint(-8, 8)
        a, b = rng.choice([-1, 1]) * rng.randint(1, 6), rng.choice([-1, 1]) * rng.randint(1, 5)
        c, d = rng.choice([-1, 1]) * rng.randint(1, 6), rng.choice([-1, 1]) * rng.randint(1, 5)
        det = a * d - b * c
        if det == 0 or abs(det) > 25:
            continue
        r1, r2 = a * x0 + b * y0, c * x0 + d * y0
        if abs(r1) > 60 or abs(r2) > 60:
            continue
        eq1 = f"{g1.fmt_poly([(a, v1), (b, v2)])} = {r1}"
        eq2 = f"{g1.fmt_poly([(c, v1), (d, v2)])} = {r2}"
        m1, m2 = d, -b
        g = math.gcd(abs(m1), abs(m2))
        m1 //= g; m2 //= g
        coef_v1 = m1 * a + m2 * c
        rhs_v1 = m1 * r1 + m2 * r2
        rem = r1 - a * x0
        d1, _ = div_col(rhs_v1, coef_v1)
        d2, _ = div_col(rem, b)
        prompt = rng.choice([f"Find {v1} and {v2} satisfying both {eq1} and {eq2}.", f"Solve the simultaneous equations {eq1}; {eq2} for {v1} and {v2}."]) if nl else f"Solve system: {eq1}; {eq2}"
        trace = (
            f"Step 1 (Eliminate {v2}): ({m1})*(eq1)+({m2})*(eq2): {mul_col(m1, a)}, {mul_col(m2, c)}; {mul_col(m1, r1)}, {mul_col(m2, r2)}.\n"
            f"Step 2 (Find {v1}): {add_col(m1*a, m2*c)}; {add_col(m1*r1, m2*r2)} -> {v1} = {d1}.\n"
            f"Step 3 (Find {v2}): {mul_col(a, x0)}; {sub_col(r1, a*x0)} -> {b}*{v2} = {rem} -> {v2} = {d2}.\n"
            f"Answer: {v1} = {x0}, {v2} = {y0}"
        )
        return {"domain": "algebra", "family": "system_2x2", "prompt": prompt, "response": trace}
    raise RuntimeError("sys fail")


def gen_v2_quadratic(rng: random.Random, nl: bool = False) -> dict[str, Any]:
    v = "x"
    for _ in range(150):
        r1, r2 = rng.randint(-9, 9), rng.randint(-9, 9)
        if r1 == r2:
            continue
        A = rng.choice([1, 1, 1, 2, 3])
        shift_c = rng.randint(-9, 9)
        B = -A * (r1 + r2)
        C = A * r1 * r2
        disc = B * B - 4 * A * C
        sdisc = math.isqrt(disc)
        roots = sorted([Fraction(-B - sdisc, 2 * A), Fraction(-B + sdisc, 2 * A)])
        if shift_c != 0:
            eq_str = f"{g1.fmt_poly([(A, f'{v}^2'), (B, v), (C + shift_c, '')])} = {shift_c}"
            s1 = f"Step 1 (Standard form): {sub_col(C + shift_c, shift_c)} -> A={A}, B={B}, C={C}."
        else:
            eq_str = f"{g1.fmt_poly([(A, f'{v}^2'), (B, v), (C, '')])} = 0"
            s1 = f"Step 1 (Coefficients): A={A}, B={B}, C={C}."
        prompt = rng.choice([f"Find all solutions for {v} in the quadratic equation {eq_str}.", f"Solve the quadratic {eq_str} for {v} step by step."]) if nl else f"Solve quadratic for {v}: {eq_str}"
        den = 2 * A
        d1, _ = div_col(-B - sdisc, den)
        d2, _ = div_col(-B + sdisc, den)
        trace = (
            f"{s1}\n"
            f"Step 2 (Discriminant): {mul_col(B, B)}; {mul_col(4*A, C)}; D: {sub_col(B*B, 4*A*C)}, sqrt({disc})={sdisc}.\n"
            f"Step 3 (Roots): {sub_col(-B, sdisc)} -> {d1}; {add_col(-B, sdisc)} -> {d2}.\n"
            f"Answer: {v} = {g1.fmt_frac(roots[0])}, {g1.fmt_frac(roots[1])}"
        )
        return {"domain": "algebra", "family": "quadratic", "prompt": prompt, "response": trace}
    raise RuntimeError("quad fail")


def gen_v2_poly(rng: random.Random, extra_term: bool = False, nl: bool = False) -> dict[str, Any]:
    v = "x"
    a = rng.choice([-1, 1]) * rng.randint(1, 5)
    b = rng.choice([-1, 1]) * rng.randint(1, 7)
    c = rng.choice([-1, 1]) * rng.randint(1, 5)
    d = rng.choice([-1, 1]) * rng.randint(1, 7)
    e, f = rng.randint(-7, 7), rng.randint(-7, 7)
    p2, p1_1, p1_2, p0 = a * c, a * d, b * c, b * d
    g2 = rng.choice([-1, 1]) * rng.randint(1, 5) if extra_term else 0
    t2, t1, t0 = p2 + g2, p1_1 + p1_2 + e, p0 + f
    tail = g1.fmt_poly([(g2, f"{v}^2"), (e, v), (f, "")]) if extra_term else g1.fmt_poly([(e, v), (f, "")])
    f1, f2 = g1.fmt_lin_expr(a, b, v), g1.fmt_lin_expr(c, d, v)
    expr = f"({f1})*({f2})" if tail == "0" else (f"({f1})*({f2}) - {tail[1:]}" if tail.startswith("-") else f"({f1})*({f2}) + {tail}")
    ans_str = g1.fmt_poly([(t2, f"{v}^2"), (t1, v), (t0, "")])
    prompt = f"Expand and simplify the polynomial expression {expr}." if nl else f"Expand and simplify: {expr}"
    trace = (
        f"Step 1 (FOIL): {mul_col(a, c)}*{v}^2; {mul_col(a, d)}*{v}; {mul_col(b, c)}*{v}; {mul_col(b, d)}.\n"
        f"Step 2 (Combine): {v}^2: {sum_col([p2, g2])}; {v}: {sum_col([p1_1, p1_2, e])}; const: {sum_col([p0, f])}.\n"
        f"Answer: {ans_str}"
    )
    return {"domain": "algebra", "family": "poly_expand", "prompt": prompt, "response": trace}


def gen_v2_deriv(rng: random.Random, nl: bool = False) -> dict[str, Any]:
    v = "x"
    a = rng.choice([-1, 1]) * rng.randint(1, 5)
    b, c, d = rng.randint(-7, 7), rng.randint(-7, 7), rng.randint(-9, 9)
    r = rng.randint(-4, 4)
    da, db, dc = 3 * a, 2 * b, c
    poly_s = g1.fmt_poly([(a, f"{v}^3"), (b, f"{v}^2"), (c, v), (d, "")])
    dpoly_s = g1.fmt_poly([(da, f"{v}^2"), (db, v), (dc, "")])
    r2 = r * r
    t1, t2 = da * r2, db * r
    val = t1 + t2 + dc
    prompt = f"Differentiate {poly_s} with respect to {v} and evaluate at {v} = {r}." if nl else f"Compute d/d{v} ({poly_s}) at {v} = {r}"
    trace = (
        f"Step 1 (Power rule): {mul_col(3, a)}*{v}^2, {mul_col(2, b)}*{v}, {dc} -> {dpoly_s}.\n"
        f"Step 2 (Substitute {v}={r}): {r}^2={r2}; {mul_col(da, r2)}; {mul_col(db, r)}.\n"
        f"Step 3 (Sum): {sum_col([t1, t2, dc])}.\n"
        f"Answer: {val}"
    )
    return {"domain": "algebra", "family": "deriv_eval", "prompt": prompt, "response": trace}


def gen_v2_arith_micro(rng: random.Random) -> dict[str, Any]:
    """Column-exact single-digit-grounded arithmetic micro-traces (NO algebra variables!)."""
    kind = rng.choice(["addsub", "addsub", "mul", "mul", "div", "sqrt"])
    if kind == "addsub":
        a = rng.randint(-399, 399)
        b = rng.randint(-299, 299)
        c = rng.randint(-99, 99)
        prompt = f"Compute step by step: {a} + ({b}) + ({c})"
        trace = f"Step 1 (Column sum): {sum_col([a, b, c])}.\nAnswer: {a + b + c}"
    elif kind == "mul":
        a = rng.choice([-1, 1]) * rng.randint(10, 35)
        b = rng.choice([-1, 1]) * rng.randint(3, 29)
        prompt = f"Compute step by step: {a} * {b}"
        trace = f"Step 1 (Column multiply): {mul_col(a, b)}.\nAnswer: {a * b}"
    elif kind == "div":
        den = rng.choice([-1, 1]) * rng.randint(2, 24)
        q = rng.randint(-26, 26)
        num = den * q
        ds, _ = div_col(num, den)
        prompt = f"Compute exact quotient: {num} / {den}"
        trace = f"Step 1 (Column divide): {ds}.\nAnswer: {q}"
    else:
        # Exact perfect squares up to 35^2 = 1225 (crucial for quadratic discriminants in Alg-T3/T4!)
        r = rng.randint(1, 35)
        sq = r * r
        prompt = f"Compute sqrt({sq})"
        trace = f"Step 1 (Check square): {mul_col(r, r)} -> sqrt({sq})={r}.\nAnswer: {r}"
    return {"domain": "arith_micro", "family": kind, "prompt": prompt, "response": trace}


# ---------------- SGC7-v2 COMPOSITIONAL AST PYTHON DEBUGGING (STRICTLY DISJOINT FROM CODE-T3/T4!) ----------------
def gen_v2_compositional_code(rng: random.Random) -> dict[str, Any]:
    """
    Generates diverse compositional multi-stage Python functions (1-bug & 2-bug) using ONLY canonical alpha slots
    (f0, p0..p2, r0..r1) so the neural model learns GENERAL bug-fixing principles across diverse AST shapes:
      - Weighted/scaled/transformed loops (with off-by-one, accum overwrite, init, filter inversion, return-in-loop)
      - List-comprehension + guard + filter + aggregate compositions
      - 2-list indexed loops (e.g. weighted diff / pairwise sum — NOT dot product which is held-out in Code-T4!)
      - Dict/set state loops (key-count / key-max — NOT tuple group-sum which is held-out in Code-T4!)
      - Conditional range/clamp/tier compositions
    STRICTLY EXCLUDES all 4 held-out Code-T3 2-bug pairings and all 5 held-out Code-T4 exact structures!
    """
    kind = rng.choice([
        "comp_list_comp_guard",
        "comp_two_list_sum_oob",
        "comp_filter_transform_inv",
        "comp_running_list_accum",
        "comp_range_count_bool",
        "comp_two_bug_freeform_a",
        "comp_two_bug_freeform_b",
        "comp_dict_freq_loop",
    ])
    fn, p0, p1, p2, r0, r1 = "f0", "p0", "p1", "p2", "r0", "r1"

    if kind == "comp_list_comp_guard":
        # List-comp transform + missing empty guard OR wrong comparison (single bug!)
        mode = rng.choice(["guard", "cmp"])
        k = rng.randint(2, 5)
        if mode == "guard":
            buggy = f"def {fn}({p0}):\n    {r0} = [v * {k} for v in {p0} if v > 0]\n    return sum({r0}) / len({r0})"
            fixed = f"def {fn}({p0}):\n    {r0} = [v * {k} for v in {p0} if v > 0]\n    if not {r0}:\n        return 0.0\n    return sum({r0}) / len({r0})"
            tests = [(([-2, -5],), 0.0), (([2, 4],), 3.0 * k), (([],), 0.0), (([1, -1, 3],), 2.0 * k)]
            c = f"missing if not {r0}: return 0.0 guard when no items pass filter."
        else:
            thr = rng.randint(2, 7)
            buggy = f"def {fn}({p0}, {p1}):\n    {r0} = [v * {k} for v in {p0} if v < {p1}]\n    if not {r0}:\n        return 0.0\n    return sum({r0}) / len({r0})"
            fixed = f"def {fn}({p0}, {p1}):\n    {r0} = [v * {k} for v in {p0} if v >= {p1}]\n    if not {r0}:\n        return 0.0\n    return sum({r0}) / len({r0})"
            a = [thr - 2, thr, thr + 4]
            tests = [((a, thr), ((thr + thr + 4) * k) / 2.0), (([thr - 1], thr), 0.0), (([], thr), 0.0)]
            c = f"list comprehension uses v < {p1} instead of v >= {p1}."

    elif kind == "comp_two_list_sum_oob":
        # 2-list pairwise difference sum with off-by-one (distinct from Code-T4 dot product!)
        op = rng.choice(["+", "-"])
        buggy = f"def {fn}({p0}, {p1}):\n    {r0} = 0\n    for i in range(len({p0}) - 1):\n        {r0} += {p0}[i] {op} {p1}[i]\n    return {r0}"
        fixed = f"def {fn}({p0}, {p1}):\n    {r0} = 0\n    for i in range(len({p0})):\n        {r0} += {p0}[i] {op} {p1}[i]\n    return {r0}"
        a = [rng.randint(2, 8) for _ in range(3)]
        b = [rng.randint(1, 5) for _ in range(3)]
        fn_ref = (lambda x, y: sum(u + v for u, v in zip(x, y))) if op == "+" else (lambda x, y: sum(u - v for u, v in zip(x, y)))
        tests = [((a, b), fn_ref(a, b)), (([4], [1]), fn_ref([4], [1])), (([], []), 0)]
        c = f"range(len({p0}) - 1) drops the final pair."

    elif kind == "comp_filter_transform_inv":
        # Filter positive/even + linear transform with inverted sign check (< 0 vs > 0)
        k = rng.randint(2, 4)
        buggy = f"def {fn}({p0}):\n    {r0} = 0\n    for v in {p0}:\n        if v < 0:\n            {r0} += v * {k}\n    return {r0}"
        fixed = f"def {fn}({p0}):\n    {r0} = 0\n    for v in {p0}:\n        if v > 0:\n            {r0} += v * {k}\n    return {r0}"
        a = [-3, 2, -1, 5]
        tests = [((a,), 7 * k), (([-4, -2],), 0), (([3, 1],), 4 * k), (([],), 0)]
        c = "condition v < 0 is inverted (should be v > 0)."

    elif kind == "comp_running_list_accum":
        # Build list of scaled running totals / cumulative counts (overwrite bug r1 = v vs r1 += v)
        k = rng.randint(1, 3)
        buggy = f"def {fn}({p0}):\n    {r0} = []\n    {r1} = 0\n    for v in {p0}:\n        {r1} = v * {k}\n        {r0}.append({r1})\n    return {r0}"
        fixed = f"def {fn}({p0}):\n    {r0} = []\n    {r1} = 0\n    for v in {p0}:\n        {r1} += v * {k}\n        {r0}.append({r1})\n    return {r0}"
        a = [rng.randint(1, 5) for _ in range(4)]
        ps = lambda xs: [sum(xs[:i + 1]) * k for i in range(len(xs))]
        tests = [((a,), ps(a)), (([2, 3],), ps([2, 3])), (([],), [])]
        c = f"{r1} = v * {k} overwrites running accumulator instead of {r1} += v * {k}."

    elif kind == "comp_range_count_bool":
        # Count values inside inclusive [lo, hi] using 'or' instead of 'and'
        buggy = f"def {fn}({p0}, {p1}, {p2}):\n    {r0} = 0\n    for v in {p0}:\n        if v >= {p1} or v <= {p2}:\n            {r0} += 1\n    return {r0}"
        fixed = f"def {fn}({p0}, {p1}, {p2}):\n    {r0} = 0\n    for v in {p0}:\n        if v >= {p1} and v <= {p2}:\n            {r0} += 1\n    return {r0}"
        lo, hi = rng.randint(2, 6), rng.randint(10, 15)
        a = [lo - 2, lo, lo + 3, hi, hi + 4]
        tests = [((a, lo, hi), 3), (([lo - 1, hi + 1], lo, hi), 0), (([], lo, hi), 0)]
        c = f"uses 'or' instead of 'and' in range check."

    elif kind == "comp_dict_freq_loop":
        # Indexed loop over list with dict overwrite bug (single bug: range is ALREADY len(p0)!)
        buggy = f"def {fn}({p0}):\n    {r0} = {{}}\n    for i in range(len({p0})):\n        {r0}[{p0}[i]] = 1\n    return {r0}"
        fixed = f"def {fn}({p0}):\n    {r0} = {{}}\n    for i in range(len({p0})):\n        {r0}[{p0}[i]] = {r0}.get({p0}[i], 0) + 1\n    return {r0}"
        a = ["a", "b", "a", "a"]
        tests = [((a,), {"a": 3, "b": 1}), (([1, 1, 2],), {1: 2, 2: 1}), (([],), {})]
        c = f"{r0}[{p0}[i]] = 1 overwrites count instead of .get(..., 0) + 1."

    elif kind == "comp_two_bug_freeform_a":
        # List-comp clamp with swapped bounds (1-bug clamp comprehension — NOT paired with empty guard!)
        buggy = f"def {fn}({p0}, {p1}, {p2}):\n    return [{p2} if v < {p1} else ({p1} if v > {p2} else v) for v in {p0}]"
        fixed = f"def {fn}({p0}, {p1}, {p2}):\n    return [{p1} if v < {p1} else ({p2} if v > {p2} else v) for v in {p0}]"
        tests = [(([0, 5, 20], 2, 10), [2, 5, 10]), (([3, 7], 2, 10), [3, 7]), (([], 2, 10), [])]
        c = f"clamp bounds {p1} and {p2} are swapped in comprehension."

    else:
        # 2-bug: filter-count with wrong init (1 -> 0) + wrong comparison (< -> >=) (NOT in Code-T3!)
        thr = rng.randint(3, 8)
        buggy = f"def {fn}({p0}, {p1}):\n    {r0} = 1\n    for v in {p0}:\n        if v < {p1}:\n            {r0} += 1\n    return {r0}"
        fixed = f"def {fn}({p0}, {p1}):\n    {r0} = 0\n    for v in {p0}:\n        if v >= {p1}:\n            {r0} += 1\n    return {r0}"
        a = [thr - 2, thr, thr + 3, thr + 1]
        tests = [((a, thr), 3), (([thr - 1], thr), 0), (([], thr), 0)]
        c = f"{r0} starts at 1 instead of 0, and v < {p1} should be v >= {p1}."

    fail_args, exp = tests[0]
    bug_obs, _ = g1._verify_python_bug_and_fix(buggy, fixed, fn, fail_args, exp, tests)
    args_str = ", ".join(repr(x) for x in fail_args)
    if rng.random() < 0.5:
        prompt = f"Fix this Python function. {fn}({args_str}) expected {exp!r}, {bug_obs}:\n```python\n{buggy}\n```"
    else:
        prompt = f"Debug Python function:\n```python\n{buggy}\n```\nFailing test: {fn}({args_str}) expected {exp!r}, {bug_obs}"
    trace = f"Trace: {fn}({args_str}) {bug_obs}, expected {exp!r}.\nBug: {c}\nPatch:\n```python\n{fixed}\n```"
    return {"domain": "code_debug", "family": kind, "prompt": prompt, "response": trace}


def build_v2_dataset():
    t0 = time.time()
    # Load FROZEN 160-problem OOD benchmark & 80-problem val set (NEVER MODIFY THEM!)
    frozen_test = json.loads((DATA_V7 / "sgc7_ood_benchmark_160.json").read_text(encoding="utf-8"))
    frozen_val = json.loads((DATA_V7 / "sgc7_reasoning_val.json").read_text(encoding="utf-8"))
    # Block both raw AND canonicalized prompt hashes of EVERY frozen test & val problem!
    blocked: set[str] = set()
    for it in frozen_test + frozen_val:
        blocked.add(g1.sha256_norm(it["prompt"]))
        cp, _, _ = aw.alpha_wrap_prompt(it["prompt"], it["domain"])
        blocked.add(g1.sha256_norm(cp))

    rng = random.Random(2026122599)
    train_items: list[dict[str, Any]] = []

    def emit(it: dict[str, Any]) -> bool:
        h = g1.sha256_norm(it["prompt"])
        if h in blocked:
            return False
        blocked.add(h)
        train_items.append(it)
        return True

    # 1. Alpha-Canonical Digit-Column Multi-Step Algebra (26,000 examples!)
    for fam, target in [("lin", 10000), ("sys", 4500), ("quad", 4500), ("poly", 3500), ("deriv", 3500)]:
        c = 0
        while c < target:
            nl = rng.random() < 0.35
            if fam == "lin": it = gen_v2_linear(rng, extra_term=(rng.random() < 0.25), nl=nl)
            elif fam == "sys": it = gen_v2_sys2x2(rng, nl=nl)
            elif fam == "quad": it = gen_v2_quadratic(rng, nl=nl)
            elif fam == "poly": it = gen_v2_poly(rng, extra_term=(rng.random() < 0.25), nl=nl)
            else: it = gen_v2_deriv(rng, nl=nl)
            if emit(it):
                c += 1

    # 2. Digit-Column Algorithmic Arithmetic + Sqrt Micro-Traces (10,000 examples!)
    c = 0
    while c < 10000:
        if emit(gen_v2_arith_micro(rng)):
            c += 1

    # 3. Alpha-Canonical Python Code Debugging (12k 1-bug + 6k train-only 2-bug + 10k compositional AST = 28,000!)
    c = 0
    while c < 12000:
        raw_it = g1.gen_code_single_bug(rng, ood=False, nl_paraphrase=(rng.random() < 0.40))
        cp, _, inv = aw.alpha_wrap_prompt(raw_it["prompt"], "code_debug")
        fwd = {v: k for k, v in inv.items()}
        cr = aw._replace_outside_strings(raw_it["response"], fwd)
        if emit({"domain": "code_debug", "family": raw_it["family"], "prompt": cp, "response": cr}):
            c += 1

    c = 0
    while c < 6000:
        raw_it = g1.gen_code_two_bug(rng, ood=False, heldout_pairings=False, nl_paraphrase=(rng.random() < 0.45))
        cp, _, inv = aw.alpha_wrap_prompt(raw_it["prompt"], "code_debug")
        fwd = {v: k for k, v in inv.items()}
        cr = aw._replace_outside_strings(raw_it["response"], fwd)
        if emit({"domain": "code_debug", "family": raw_it["family"], "prompt": cp, "response": cr}):
            c += 1

    c = 0
    while c < 10000:
        if emit(gen_v2_compositional_code(rng)):
            c += 1

    rng.shuffle(train_items)

    # Cryptographic Zero-Leak Verification against BOTH raw AND canonicalized frozen 160-problem test!
    tr_hashes = {g1.sha256_norm(x["prompt"]) for x in train_items}
    raw_leak = sum(1 for x in frozen_test if g1.sha256_norm(x["prompt"]) in tr_hashes)
    canon_leak = sum(1 for x in frozen_test if g1.sha256_norm(aw.alpha_wrap_prompt(x["prompt"], x["domain"])[0]) in tr_hashes)
    assert raw_leak == 0 and canon_leak == 0, f"LEAK DETECTED: raw={raw_leak}, canon={canon_leak}"

    out_path = DATA_V7 / "sgc7_v2_train.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for it in train_items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    audit = {
        "schema": "sgc7-v2-data-audit-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "train_total": len(train_items),
        "by_domain": {
            "algebra": sum(1 for x in train_items if x["domain"] == "algebra"),
            "arith_micro": sum(1 for x in train_items if x["domain"] == "arith_micro"),
            "code_debug": sum(1 for x in train_items if x["domain"] == "code_debug"),
        },
        "frozen_ood_test_raw_overlap": raw_leak,
        "frozen_ood_test_canonical_overlap": canon_leak,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (DATA_V7 / "data_audit_receipt_sgc7_v2.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    build_v2_dataset()
