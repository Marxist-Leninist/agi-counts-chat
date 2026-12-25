#!/usr/bin/env python3
"""
ScAGI Counts-Chat v5 (SGC5) — Exact-Rational Symbolic Algebra Engine & Verifier
===============================================================================
Zero external dependencies (pure Python stdlib + exact Fraction arithmetic).
Solves novel multi-step symbolic algebra problems from scratch WITHOUT explicit
count evidence, deriving step-by-step proofs and verifying every solution by
independent exact substitution / re-expansion into the original AST.

Mirrored 1-to-1 by web/sgc5_algebra.js for 100% offline client-side execution.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Optional, Tuple


# ============================================================================
# 1. Exact Multivariate Polynomial Ring Q[x1, ..., xk]
# ============================================================================
Monomial = Tuple[Tuple[str, int], ...]  # sorted ((var, pow), ...), pow > 0


def _canon_mono(items: Dict[str, int]) -> Monomial:
    return tuple(sorted((v, p) for v, p in items.items() if p > 0))


class Poly:
    """Exact multivariate polynomial over Q."""

    def __init__(self, terms: Optional[Dict[Monomial, Fraction]] = None):
        self.terms: Dict[Monomial, Fraction] = {}
        if terms:
            for m, c in terms.items():
                c = Fraction(c)
                if c != 0:
                    self.terms[m] = self.terms.get(m, Fraction(0)) + c
                    if self.terms[m] == 0:
                        del self.terms[m]

    @staticmethod
    def const(val: Fraction | int | str) -> "Poly":
        return Poly({(): Fraction(val)})

    @staticmethod
    def var(name: str) -> "Poly":
        return Poly({((name, 1),): Fraction(1)})

    def is_zero(self) -> bool:
        return len(self.terms) == 0

    def is_const(self) -> bool:
        return len(self.terms) == 0 or (len(self.terms) == 1 and () in self.terms)

    def const_val(self) -> Fraction:
        return self.terms.get((), Fraction(0))

    def variables(self) -> List[str]:
        vs = set()
        for m in self.terms:
            for v, _ in m:
                vs.add(v)
        return sorted(vs)

    def total_degree(self) -> int:
        if not self.terms:
            return 0
        return max(sum(p for _, p in m) for m in self.terms)

    def degree(self, var: str) -> int:
        d = 0
        for m in self.terms:
            for v, p in m:
                if v == var and p > d:
                    d = p
        return d

    def coeff_univar(self, var: str, power: int) -> Fraction:
        m: Monomial = () if power == 0 else ((var, power),)
        return self.terms.get(m, Fraction(0))

    def __neg__(self) -> "Poly":
        return Poly({m: -c for m, c in self.terms.items()})

    def __add__(self, other: "Poly") -> "Poly":
        out = dict(self.terms)
        for m, c in other.terms.items():
            out[m] = out.get(m, Fraction(0)) + c
        return Poly(out)

    def __sub__(self, other: "Poly") -> "Poly":
        return self + (-other)

    def __mul__(self, other: "Poly") -> "Poly":
        out: Dict[Monomial, Fraction] = {}
        for m1, c1 in self.terms.items():
            d1 = dict(m1)
            for m2, c2 in other.terms.items():
                d = dict(d1)
                for v, p in m2:
                    d[v] = d.get(v, 0) + p
                m = _canon_mono(d)
                out[m] = out.get(m, Fraction(0)) + c1 * c2
        return Poly(out)

    def scale(self, k: Fraction) -> "Poly":
        return Poly({m: c * k for m, c in self.terms.items()})

    def pow_int(self, n: int) -> "Poly":
        if n < 0 or n > 12:
            raise ValueError(f"Unsupported polynomial exponent: {n}")
        res = Poly.const(1)
        base = self
        e = n
        while e > 0:
            if e & 1:
                res = res * base
            base = base * base
            e >>= 1
        return res

    def eval_rat(self, env: Dict[str, Fraction]) -> Fraction:
        total = Fraction(0)
        for m, c in self.terms.items():
            term = c
            for v, p in m:
                if v not in env:
                    raise ValueError(f"Missing variable {v}")
                term *= env[v] ** p
            total += term
        return total

    def eval_complex(self, env: Dict[str, complex]) -> complex:
        total = 0j
        for m, c in self.terms.items():
            term = complex(float(c))
            for v, p in m:
                term *= env[v] ** p
            total += term
        return total

    def diff(self, var: str) -> "Poly":
        out: Dict[Monomial, Fraction] = {}
        for m, c in self.terms.items():
            d = dict(m)
            if var in d:
                p = d[var]
                if p == 1:
                    del d[var]
                else:
                    d[var] = p - 1
                nm = _canon_mono(d)
                out[nm] = out.get(nm, Fraction(0)) + c * p
        return Poly(out)

    def integrate(self, var: str) -> "Poly":
        out: Dict[Monomial, Fraction] = {}
        for m, c in self.terms.items():
            d = dict(m)
            p = d.get(var, 0) + 1
            d[var] = p
            nm = _canon_mono(d)
            out[nm] = out.get(nm, Fraction(0)) + c / p
        return Poly(out)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Poly) and self.terms == other.terms

    def format_str(self) -> str:
        if not self.terms:
            return "0"

        def sort_key(item):
            m, _ = item
            deg = sum(p for _, p in m)
            lex = tuple((v, -p) for v, p in m)
            return (-deg, lex)

        items = sorted(self.terms.items(), key=sort_key)
        parts = []
        for idx, (m, c) in enumerate(items):
            neg = c < 0
            ac = -c if neg else c
            m_str = ""
            for v, p in m:
                m_str += v if p == 1 else f"{v}^{p}"
            if m_str:
                if ac == 1:
                    body = m_str
                else:
                    body = f"{fmt_frac(ac)}{m_str}" if ac.denominator == 1 else f"({fmt_frac(ac)}){m_str}"
            else:
                body = fmt_frac(ac)
            if idx == 0:
                parts.append(f"-{body}" if neg else body)
            else:
                parts.append(f" - {body}" if neg else f" + {body}")
        return "".join(parts)


def fmt_frac(f: Fraction) -> str:
    f = Fraction(f)
    if f.denominator == 1:
        return str(f.numerator)
    return f"{f.numerator}/{f.denominator}"


def fmt_frac_with_dec(f: Fraction) -> str:
    f = Fraction(f)
    if f.denominator == 1:
        return str(f.numerator)
    return f"{f.numerator}/{f.denominator} ({float(f):.6g})"


# ============================================================================
# 2. Expression AST & Recursive-Descent Parser (with Implicit Multiplication)
# ============================================================================
@dataclass
class Expr:
    kind: str  # 'num', 'var', 'neg', 'add', 'sub', 'mul', 'div', 'pow'
    val: object = None
    left: Optional["Expr"] = None
    right: Optional["Expr"] = None

    def to_poly(self) -> Poly:
        if self.kind == "num":
            return Poly.const(self.val)
        if self.kind == "var":
            return Poly.var(str(self.val))
        if self.kind == "neg":
            return -self.left.to_poly()
        if self.kind == "add":
            return self.left.to_poly() + self.right.to_poly()
        if self.kind == "sub":
            return self.left.to_poly() - self.right.to_poly()
        if self.kind == "mul":
            return self.left.to_poly() * self.right.to_poly()
        if self.kind == "div":
            lp = self.left.to_poly()
            rp = self.right.to_poly()
            if rp.is_const():
                rv = rp.const_val()
                if rv == 0:
                    raise ZeroDivisionError("Division by zero")
                return lp.scale(Fraction(1) / rv)
            raise ValueError("Non-constant polynomial denominator")
        if self.kind == "pow":
            lp = self.left.to_poly()
            rp = self.right.to_poly()
            if rp.is_const() and rp.const_val().denominator == 1:
                exp_i = rp.const_val().numerator
                if exp_i >= 0:
                    return lp.pow_int(exp_i)
                if lp.is_const():
                    lv = lp.const_val()
                    if lv == 0:
                        raise ZeroDivisionError("0 to negative power")
                    return Poly.const(lv ** exp_i)
            raise ValueError("Unsupported exponent")
        raise ValueError(f"Unknown expr kind: {self.kind}")

    def eval_rat(self, env: Dict[str, Fraction]) -> Fraction:
        if self.kind == "num":
            return Fraction(self.val)
        if self.kind == "var":
            return env[str(self.val)]
        if self.kind == "neg":
            return -self.left.eval_rat(env)
        if self.kind == "add":
            return self.left.eval_rat(env) + self.right.eval_rat(env)
        if self.kind == "sub":
            return self.left.eval_rat(env) - self.right.eval_rat(env)
        if self.kind == "mul":
            return self.left.eval_rat(env) * self.right.eval_rat(env)
        if self.kind == "div":
            d = self.right.eval_rat(env)
            if d == 0:
                raise ZeroDivisionError("Division by zero")
            return self.left.eval_rat(env) / d
        if self.kind == "pow":
            b = self.left.eval_rat(env)
            e = self.right.eval_rat(env)
            if e.denominator != 1:
                raise ValueError("Non-integer power in exact rat eval")
            return b ** e.numerator
        raise ValueError(f"Unknown expr kind: {self.kind}")

    def eval_complex(self, env: Dict[str, complex]) -> complex:
        if self.kind == "num":
            return complex(float(self.val))
        if self.kind == "var":
            return env[str(self.val)]
        if self.kind == "neg":
            return -self.left.eval_complex(env)
        if self.kind == "add":
            return self.left.eval_complex(env) + self.right.eval_complex(env)
        if self.kind == "sub":
            return self.left.eval_complex(env) - self.right.eval_complex(env)
        if self.kind == "mul":
            return self.left.eval_complex(env) * self.right.eval_complex(env)
        if self.kind == "div":
            return self.left.eval_complex(env) / self.right.eval_complex(env)
        if self.kind == "pow":
            return self.left.eval_complex(env) ** self.right.eval_complex(env)
        raise ValueError(f"Unknown expr kind: {self.kind}")


TOKEN_RE = re.compile(
    r"\s*(?:(\d+(?:\.\d+)?)|(\*\*|\^|[+\-*/()\[\]])|([A-Za-z]))"
)


def tokenize_expr(s: str) -> List[Tuple[str, str]]:
    s = s.replace("−", "-").replace("–", "-").replace("×", "*").replace("÷", "/")
    s = s.replace("²", "^2").replace("³", "^3").replace("⁴", "^4")
    pos = 0
    raw_toks: List[Tuple[str, str]] = []
    while pos < len(s):
        if s[pos].isspace():
            pos += 1
            continue
        m = TOKEN_RE.match(s, pos)
        if not m:
            raise ValueError(f"Unexpected character '{s[pos]}' at pos {pos} in '{s}'")
        num, op, var = m.groups()
        if num is not None:
            raw_toks.append(("NUM", num))
        elif op is not None:
            if op == "**":
                op = "^"
            elif op == "[":
                op = "("
            elif op == "]":
                op = ")"
            raw_toks.append((op, op))
        elif var is not None:
            raw_toks.append(("VAR", var.lower()))
        pos = m.end()

    # Insert implicit multiplication: NUM/VAR/')' followed by VAR/'('
    toks: List[Tuple[str, str]] = []
    for i, t in enumerate(raw_toks):
        if i > 0:
            prev_k = raw_toks[i - 1][0]
            curr_k = t[0]
            if prev_k in ("NUM", "VAR", ")") and curr_k in ("VAR", "(", "NUM"):
                toks.append(("*", "*"))
        toks.append(t)
    toks.append(("EOF", ""))
    return toks


class ExprParser:
    def __init__(self, toks: List[Tuple[str, str]]):
        self.toks = toks
        self.pos = 0

    def peek(self) -> Tuple[str, str]:
        return self.toks[self.pos]

    def eat(self, kind: str) -> Tuple[str, str]:
        t = self.toks[self.pos]
        if t[0] != kind:
            raise ValueError(f"Expected {kind}, got {t}")
        self.pos += 1
        return t

    def parse(self) -> Expr:
        e = self.parse_add()
        if self.peek()[0] != "EOF":
            raise ValueError(f"Trailing token: {self.peek()}")
        return e

    def parse_add(self) -> Expr:
        left = self.parse_mul()
        while self.peek()[0] in ("+", "-"):
            op = self.eat(self.peek()[0])[0]
            right = self.parse_mul()
            left = Expr("add" if op == "+" else "sub", left=left, right=right)
        return left

    def parse_mul(self) -> Expr:
        left = self.parse_unary()
        while self.peek()[0] in ("*", "/"):
            op = self.eat(self.peek()[0])[0]
            right = self.parse_unary()
            left = Expr("mul" if op == "*" else "div", left=left, right=right)
        return left

    def parse_unary(self) -> Expr:
        if self.peek()[0] == "-":
            self.eat("-")
            return Expr("neg", left=self.parse_unary())
        if self.peek()[0] == "+":
            self.eat("+")
            return self.parse_unary()
        return self.parse_pow()

    def parse_pow(self) -> Expr:
        base = self.parse_primary()
        if self.peek()[0] == "^":
            self.eat("^")
            exp = self.parse_unary()  # right-associative, allows x^-2 or -x^2 = -(x^2)
            return Expr("pow", left=base, right=exp)
        return base

    def parse_primary(self) -> Expr:
        k, v = self.peek()
        if k == "NUM":
            self.eat("NUM")
            return Expr("num", val=Fraction(v))
        if k == "VAR":
            self.eat("VAR")
            return Expr("var", val=v)
        if k == "(":
            self.eat("(")
            e = self.parse_add()
            self.eat(")")
            return e
        raise ValueError(f"Unexpected token {self.peek()}")


def parse_expr(s: str) -> Expr:
    return ExprParser(tokenize_expr(s)).parse()


# ============================================================================
# 3. Exact Number-Theory Helpers (Square-Free Radicals, Divisors, Factoring)
# ============================================================================
def _isqrt_exact(n: int) -> Optional[int]:
    if n < 0:
        return None
    r = math.isqrt(n)
    return r if r * r == n else None


def _simplify_sqrt_int(n: int) -> Tuple[int, int]:
    """Return (out, inside) such that sqrt(n) = out * sqrt(inside) with inside square-free."""
    out = 1
    rem = n
    d = 2
    while d * d <= rem:
        while rem % (d * d) == 0:
            out *= d
            rem //= d * d
        d += 1 if d == 2 else 2
    return out, rem


def _divisors(n: int) -> List[int]:
    n = abs(n)
    if n == 0:
        return [1]
    small, large = [], []
    d = 1
    while d * d <= n:
        if n % d == 0:
            small.append(d)
            if d * d != n:
                large.append(n // d)
        d += 1
    return small + large[::-1]


def _poly_to_univar_coeffs(p: Poly, var: str) -> List[Fraction]:
    """Return [c0, c1, ..., cd] where p(var) = sum ci * var^i."""
    deg = p.degree(var)
    return [p.coeff_univar(var, i) for i in range(deg + 1)]


def _poly_div_linear(coeffs: List[Fraction], root: Fraction) -> Tuple[List[Fraction], Fraction]:
    """Synthetic division of sum c_i x^i by (x - root). Returns (quot_coeffs, remainder)."""
    deg = len(coeffs) - 1
    q = [Fraction(0)] * deg
    acc = coeffs[deg]
    for i in range(deg - 1, -1, -1):
        q[i] = acc
        acc = acc * root + coeffs[i]
    return q, acc


def _find_rational_roots(coeffs: List[Fraction]) -> List[Fraction]:
    """Find all rational roots (with multiplicity) via Rational Root Theorem + deflation."""
    c = list(coeffs)
    while len(c) > 1 and c[-1] == 0:
        c.pop()
    roots: List[Fraction] = []
    # Factor out x = 0 roots
    while len(c) > 1 and c[0] == 0:
        roots.append(Fraction(0))
        c = c[1:]
    # Clear denominators to Z[x]
    while len(c) > 1:
        lcm_den = 1
        for x in c:
            lcm_den = math.lcm(lcm_den, x.denominator)
        ic = [int(x * lcm_den) for x in c]
        g = 0
        for x in ic:
            g = math.gcd(g, abs(x))
        if g > 1:
            ic = [x // g for x in ic]
        c0, cn = abs(ic[0]), abs(ic[-1])
        if c0 == 0:
            roots.append(Fraction(0))
            c = c[1:]
            continue
        if len(c) == 2:
            r = Fraction(-c[0], c[1])
            roots.append(r)
            break
        found = None
        ps = _divisors(c0)
        qs = _divisors(cn)
        seen = set()
        for p in ps:
            for q in qs:
                for sign in (1, -1):
                    cand = Fraction(sign * p, q)
                    if cand in seen:
                        continue
                    seen.add(cand)
                    _, rem = _poly_div_linear(c, cand)
                    if rem == 0:
                        found = cand
                        break
                if found is not None:
                    break
            if found is not None:
                break
        if found is None:
            break
        roots.append(found)
        c, _ = _poly_div_linear(c, found)
    return roots


def _fmt_linear_factor(var: str, r: Fraction) -> str:
    # Represents (q*var - p) for r = p/q
    p, q = r.numerator, r.denominator
    if p == 0:
        return var
    lhs = var if q == 1 else f"{q}{var}"
    if p > 0:
        return f"({lhs} - {p})"
    return f"({lhs} + {-p})"


# ============================================================================
# 4. Solvers with Step-by-Step Derivation + Independent Exact Verification
# ============================================================================
def solve_linear_1var(lhs_e: Expr, rhs_e: Expr, var: str, lhs_s: str, rhs_s: str) -> dict:
    lp, rp = lhs_e.to_poly(), rhs_e.to_poly()
    diff = lp - rp
    a = diff.coeff_univar(var, 1)
    b = diff.coeff_univar(var, 0)
    steps = [
        f"Start with: {lhs_s.strip()} = {rhs_s.strip()}",
        f"Expand and move all terms to LHS: ({lp.format_str()}) - ({rp.format_str()}) = 0  ==>  {diff.format_str()} = 0",
    ]
    if a == 0:
        if b == 0:
            return {
                "task": "linear_1var",
                "status": "identity",
                "verified": True,
                "steps": steps + ["0 = 0 (true for all real/complex values)."],
                "answer": f"Identity: infinitely many solutions (all {var}).",
            }
        return {
            "task": "linear_1var",
            "status": "inconsistent",
            "verified": True,
            "steps": steps + [f"{fmt_frac(b)} = 0 is a contradiction."],
            "answer": "No solution (inconsistent equation).",
        }
    sol = -b / a
    steps.append(f"Isolate {var}: {fmt_frac(a)}*{var} = {fmt_frac(-b)}  ==>  {var} = {fmt_frac_with_dec(sol)}")
    # Independent exact substitution into ORIGINAL un-expanded AST!
    lv = lhs_e.eval_rat({var: sol})
    rv = rhs_e.eval_rat({var: sol})
    verified = (lv == rv)
    steps.append(f"Exact verification: LHS({var}={fmt_frac(sol)}) = {fmt_frac(lv)}, RHS = {fmt_frac(rv)} -> {'PASS (exact 0 residual)' if verified else 'FAIL'}")
    return {
        "task": "linear_1var",
        "status": "solved",
        "var": var,
        "solutions": [fmt_frac(sol)],
        "solutions_float": [float(sol)],
        "verified": verified,
        "steps": steps,
        "answer": f"{var} = {fmt_frac_with_dec(sol)}",
    }


def solve_quadratic_1var(lhs_e: Expr, rhs_e: Expr, var: str, lhs_s: str, rhs_s: str) -> dict:
    lp, rp = lhs_e.to_poly(), rhs_e.to_poly()
    diff = lp - rp
    a = diff.coeff_univar(var, 2)
    b = diff.coeff_univar(var, 1)
    c = diff.coeff_univar(var, 0)
    disc = b * b - 4 * a * c
    steps = [
        f"Start with: {lhs_s.strip()} = {rhs_s.strip()}",
        f"Standard form: {diff.format_str()} = 0  (a = {fmt_frac(a)}, b = {fmt_frac(b)}, c = {fmt_frac(c)})",
        f"Discriminant: D = b^2 - 4ac = ({fmt_frac(b)})^2 - 4({fmt_frac(a)})({fmt_frac(c)}) = {fmt_frac(disc)}",
    ]
    if disc >= 0:
        sn = _isqrt_exact(disc.numerator)
        sd = _isqrt_exact(disc.denominator)
        if sn is not None and sd is not None:
            sdisc = Fraction(sn, sd)
            r1 = (-b - sdisc) / (2 * a)
            r2 = (-b + sdisc) / (2 * a)
            roots = sorted({r1, r2})
            checks = []
            all_ok = True
            for r in roots:
                lv = lhs_e.eval_rat({var: r})
                rv = rhs_e.eval_rat({var: r})
                ok = (lv == rv)
                all_ok = all_ok and ok
                checks.append(f"{var}={fmt_frac(r)}: LHS={fmt_frac(lv)}, RHS={fmt_frac(rv)} ({'OK' if ok else 'FAIL'})")
            sol_str = ", ".join(f"{var} = {fmt_frac_with_dec(r)}" for r in roots)
            steps.append(f"Exact rational roots: {sol_str}")
            steps.append("Exact verification: " + "; ".join(checks))
            return {
                "task": "quadratic_1var",
                "status": "solved",
                "var": var,
                "solutions": [fmt_frac(r) for r in roots],
                "solutions_float": [float(r) for r in roots],
                "verified": all_ok,
                "steps": steps,
                "answer": sol_str,
            }
        # Real irrational roots: simplify sqrt(disc)
        # Write disc = num/den = (num*den)/den^2
        scaled_n = disc.numerator * disc.denominator
        out_k, rad_d = _simplify_sqrt_int(scaled_n)
        # sqrt(disc) = (out_k / disc.denominator) * sqrt(rad_d)
        k_coeff = Fraction(out_k, disc.denominator)
        # roots = (-b ± k_coeff * sqrt(rad_d)) / (2a)
        m_part = -b / (2 * a)
        r_part = abs(k_coeff / (2 * a))
        f1 = float(m_part) - float(r_part) * math.sqrt(rad_d)
        f2 = float(m_part) + float(r_part) * math.sqrt(rad_d)
        err1 = abs(lhs_e.eval_complex({var: f1}) - rhs_e.eval_complex({var: f1}))
        err2 = abs(lhs_e.eval_complex({var: f2}) - rhs_e.eval_complex({var: f2}))
        verified = (err1 < 1e-9 and err2 < 1e-9)
        r_coeff_s = "" if r_part == 1 else f"{fmt_frac(r_part)}*"
        m_s = "" if m_part == 0 else f"{fmt_frac(m_part)} ± "
        exact_s = f"{var} = {m_s}{r_coeff_s}sqrt({rad_d})" if m_part != 0 else f"{var} = ±{r_coeff_s}sqrt({rad_d})"
        steps.append(f"Exact radical roots: {exact_s}  (approx {f1:.6g}, {f2:.6g})")
        steps.append(f"Substitution check: max |LHS - RHS| = {max(err1, err2):.2e} -> {'PASS' if verified else 'FAIL'}")
        return {
            "task": "quadratic_1var",
            "status": "solved",
            "var": var,
            "solutions": [f"{f1:.6g}", f"{f2:.6g}"],
            "solutions_float": sorted([f1, f2]),
            "verified": verified,
            "steps": steps,
            "answer": f"{exact_s} (≈ {f1:.6g}, {f2:.6g})",
        }
    else:
        # Complex conjugate roots
        re_p = -b / (2 * a)
        im_mag = math.sqrt(float(-disc)) / abs(float(2 * a))
        z1 = complex(float(re_p), -im_mag)
        z2 = complex(float(re_p), im_mag)
        err1 = abs(lhs_e.eval_complex({var: z1}) - rhs_e.eval_complex({var: z1}))
        err2 = abs(lhs_e.eval_complex({var: z2}) - rhs_e.eval_complex({var: z2}))
        verified = (err1 < 1e-9 and err2 < 1e-9)
        scaled_n = (-disc).numerator * (-disc).denominator
        out_k, rad_d = _simplify_sqrt_int(scaled_n)
        k_coeff = Fraction(out_k, (-disc).denominator)
        r_part = abs(k_coeff / (2 * a))
        im_s = (fmt_frac(r_part) + "i") if rad_d == 1 else f"{'' if r_part == 1 else fmt_frac(r_part) + '*'}sqrt({rad_d})i"
        exact_s = f"{var} = {fmt_frac(re_p)} ± {im_s}" if re_p != 0 else f"{var} = ±{im_s}"
        steps.append(f"Complex roots (D < 0): {exact_s}")
        steps.append(f"Complex verification: max |LHS - RHS| = {max(err1, err2):.2e} -> {'PASS' if verified else 'FAIL'}")
        return {
            "task": "quadratic_1var",
            "status": "solved_complex",
            "var": var,
            "solutions": [exact_s],
            "verified": verified,
            "steps": steps,
            "answer": exact_s,
        }


def solve_poly_higher(lhs_e: Expr, rhs_e: Expr, var: str, lhs_s: str, rhs_s: str) -> dict:
    diff = lhs_e.to_poly() - rhs_e.to_poly()
    coeffs = _poly_to_univar_coeffs(diff, var)
    roots = sorted(set(_find_rational_roots(coeffs)))
    steps = [
        f"Start with: {lhs_s.strip()} = {rhs_s.strip()}",
        f"Standard form (degree {len(coeffs)-1}): {diff.format_str()} = 0",
    ]
    if not roots:
        return {"task": "poly_higher", "status": "no_rational_roots", "verified": False, "steps": steps, "answer": "No rational roots found."}
    all_ok = True
    for r in roots:
        lv = lhs_e.eval_rat({var: r})
        rv = rhs_e.eval_rat({var: r})
        all_ok = all_ok and (lv == rv)
    sol_str = ", ".join(f"{var} = {fmt_frac_with_dec(r)}" for r in roots)
    steps.append(f"Rational Root Theorem + synthetic deflation: {sol_str}")
    steps.append(f"Exact verification: all {len(roots)} root(s) satisfy LHS == RHS -> {'PASS' if all_ok else 'FAIL'}")
    return {
        "task": "poly_higher",
        "status": "solved",
        "var": var,
        "solutions": [fmt_frac(r) for r in roots],
        "solutions_float": [float(r) for r in roots],
        "verified": all_ok,
        "steps": steps,
        "answer": sol_str,
    }


def solve_linear_system(eq_strs: List[str]) -> dict:
    parsed = []
    all_vars = set()
    for es in eq_strs:
        parts = es.split("=")
        if len(parts) != 2:
            raise ValueError(f"Expected equation with '=': {es}")
        le, re_ = parse_expr(parts[0]), parse_expr(parts[1])
        dp = le.to_poly() - re_.to_poly()
        if dp.total_degree() > 1:
            raise ValueError("Non-linear system")
        all_vars.update(dp.variables())
        parsed.append((es.strip(), le, re_, dp))
    vars_list = sorted(all_vars)
    n = len(vars_list)
    m = len(parsed)
    if m < n:
        raise ValueError("Underdetermined system")
    # Build augmented matrix [A | b] where sum a_ij x_j = b_i
    mat = []
    for _, _, _, dp in parsed:
        row = [dp.terms.get(((v, 1),), Fraction(0)) for v in vars_list]
        rhs_val = -dp.const_val()
        row.append(rhs_val)
        mat.append(row)
    steps = [f"Linear system in ({', '.join(vars_list)}): " + " ; ".join(p[0] for p in parsed)]
    # Exact Rational Gauss-Jordan Elimination
    row_idx = 0
    for col in range(n):
        piv = None
        for r in range(row_idx, m):
            if mat[r][col] != 0:
                piv = r
                break
        if piv is None:
            continue
        mat[row_idx], mat[piv] = mat[piv], mat[row_idx]
        pv = mat[row_idx][col]
        mat[row_idx] = [x / pv for x in mat[row_idx]]
        for r in range(m):
            if r != row_idx and mat[r][col] != 0:
                fac = mat[r][col]
                mat[r] = [mat[r][c] - fac * mat[row_idx][c] for c in range(n + 1)]
        row_idx += 1
    # Check inconsistency
    for r in range(row_idx, m):
        if mat[r][n] != 0:
            return {"task": "linear_system", "status": "inconsistent", "verified": True, "steps": steps + ["Elimination yields 0 = non-zero contradiction."], "answer": "No solution (inconsistent system)."}
    if row_idx < n:
        return {"task": "linear_system", "status": "underdetermined", "verified": True, "steps": steps + ["Rank < number of variables."], "answer": "Infinitely many solutions (dependent system)."}
    sol = {vars_list[i]: mat[i][n] for i in range(n)}
    steps.append("Exact Gauss-Jordan RREF: " + ", ".join(f"{v} = {fmt_frac_with_dec(sol[v])}" for v in vars_list))
    # Independent exact substitution into ALL original AST equations!
    all_ok = True
    checks = []
    for raw_s, le, re_, _ in parsed:
        lv = le.eval_rat(sol)
        rv = re_.eval_rat(sol)
        ok = (lv == rv)
        all_ok = all_ok and ok
        checks.append(f"({raw_s}): {fmt_frac(lv)} == {fmt_frac(rv)} ({'OK' if ok else 'FAIL'})")
    steps.append("Exact verification: " + "; ".join(checks))
    ans = ", ".join(f"{v} = {fmt_frac_with_dec(sol[v])}" for v in vars_list)
    return {
        "task": "linear_system",
        "status": "solved",
        "vars": vars_list,
        "solution_map": {v: fmt_frac(sol[v]) for v in vars_list},
        "solution_float_map": {v: float(sol[v]) for v in vars_list},
        "verified": all_ok,
        "steps": steps,
        "answer": ans,
    }


def solve_inequality(lhs_s: str, op: str, rhs_s: str) -> dict:
    le, re_ = parse_expr(lhs_s), parse_expr(rhs_s)
    dp = le.to_poly() - re_.to_poly()
    vs = dp.variables()
    if len(vs) != 1 or dp.total_degree() != 1:
        raise ValueError("Only linear 1-variable inequalities supported")
    v = vs[0]
    a = dp.coeff_univar(v, 1)
    b = dp.coeff_univar(v, 0)
    flip = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}
    final_op = op if a > 0 else flip[op]
    bound = -b / a
    # Verify with an interior test point
    test_pt = bound + (Fraction(1) if final_op in (">", ">=") else Fraction(-1))
    lv, rv = le.eval_rat({v: test_pt}), re_.eval_rat({v: test_pt})
    ops = {"<": lv < rv, "<=": lv <= rv, ">": lv > rv, ">=": lv >= rv}
    verified = ops[op]
    steps = [
        f"Start with: {lhs_s.strip()} {op} {rhs_s.strip()}",
        f"Rearrange: {fmt_frac(a)}*{v} {op} {fmt_frac(-b)}",
        f"Divide by {fmt_frac(a)}{' (flip inequality sign)' if a < 0 else ''}: {v} {final_op} {fmt_frac_with_dec(bound)}",
        f"Interior verification at {v}={fmt_frac(test_pt)}: LHS={fmt_frac(lv)} {op} RHS={fmt_frac(rv)} -> {'PASS' if verified else 'FAIL'}",
    ]
    return {
        "task": "inequality",
        "status": "solved",
        "var": v,
        "op": final_op,
        "bound": fmt_frac(bound),
        "verified": verified,
        "steps": steps,
        "answer": f"{v} {final_op} {fmt_frac_with_dec(bound)}",
    }


def factor_poly_1var(expr_s: str) -> dict:
    e = parse_expr(expr_s)
    p = e.to_poly()
    vs = p.variables()
    if len(vs) != 1:
        raise ValueError("Factoring requires 1 variable")
    var = vs[0]
    coeffs = _poly_to_univar_coeffs(p, var)
    deg = len(coeffs) - 1
    roots = _find_rational_roots(coeffs)
    # Reconstruct remaining factor
    rem = list(coeffs)
    for r in roots:
        rem, rrem = _poly_div_linear(rem, r)
        assert rrem == 0
    # Pull out denominators from linear factors (x - p/q) -> (qx - p)/q
    lead_scale = rem[-1]
    factors = []
    # Group x^k
    x_pow = sum(1 for r in roots if r == 0)
    nz_roots = [r for r in roots if r != 0]
    for r in nz_roots:
        lead_scale /= r.denominator
    # Also normalize remaining irreducible factor if degree >= 1
    rem_poly = Poly({(() if i == 0 else ((var, i),)): c / rem[-1] for i, c in enumerate(rem) if c != 0})
    rem_lcm = 1
    for c in rem_poly.terms.values():
        rem_lcm = math.lcm(rem_lcm, c.denominator)
    rem_poly_int = rem_poly.scale(Fraction(rem_lcm))
    lead_scale /= rem_lcm

    # Build factored string and verify by re-expanding!
    rebuilt = Poly.const(lead_scale)
    parts = []
    if lead_scale == -1:
        parts.append("-")
    elif lead_scale != 1:
        parts.append(fmt_frac(lead_scale))
    if x_pow == 1:
        parts.append(var)
        rebuilt = rebuilt * Poly.var(var)
    elif x_pow > 1:
        parts.append(f"{var}^{x_pow}")
        rebuilt = rebuilt * Poly.var(var).pow_int(x_pow)

    # Group repeated roots nicely
    from collections import Counter
    rc = Counter(nz_roots)
    for r in sorted(rc.keys()):
        cnt = rc[r]
        f_str = _fmt_linear_factor(var, r)
        parts.append(f_str if cnt == 1 else f"{f_str}^{cnt}")
        lin = Poly({((var, 1),): Fraction(r.denominator), (): Fraction(-r.numerator)})
        rebuilt = rebuilt * lin.pow_int(cnt)

    if len(rem) > 1:
        parts.append(f"({rem_poly_int.format_str()})")
        rebuilt = rebuilt * rem_poly_int

    factored_str = "".join(parts) if parts else "1"
    verified = (rebuilt == p)
    steps = [
        f"Expanded polynomial: {p.format_str()}",
        f"Rational roots found: {[fmt_frac(r) for r in sorted(roots)]}" if roots else "No rational roots (irreducible over Q).",
        f"Factored form: {factored_str}",
        f"Exact re-expansion check: expanded(factored) == original -> {'PASS' if verified else 'FAIL'}",
    ]
    return {
        "task": "factor",
        "status": "solved",
        "var": var,
        "factored": factored_str,
        "verified": verified,
        "steps": steps,
        "answer": factored_str,
    }


def differentiate_expr(expr_s: str, var: Optional[str] = None) -> dict:
    e = parse_expr(expr_s)
    p = e.to_poly()
    vs = p.variables()
    v = var or (vs[0] if vs else "x")
    dp = p.diff(v)
    # Independent verification: integral(d/dv p) differs from p by constant only!
    reint = dp.integrate(v)
    diff_const = p - reint
    # Must have zero degree in v
    verified = (diff_const.degree(v) == 0)
    steps = [
        f"Expand polynomial: f({v}) = {p.format_str()}",
        f"Apply power & linearity rules term-by-term: d/d{v}[c*{v}^n] = c*n*{v}^(n-1)",
        f"Result: f'({v}) = {dp.format_str()}",
        f"Exact fundamental-theorem check: deg_{v}(f - integral(f')) == 0 -> {'PASS' if verified else 'FAIL'}",
    ]
    return {
        "task": "derivative",
        "status": "solved",
        "var": v,
        "result": dp.format_str(),
        "verified": verified,
        "steps": steps,
        "answer": f"d/d{v}({p.format_str()}) = {dp.format_str()}",
    }


def integrate_expr(expr_s: str, var: Optional[str] = None, bounds: Optional[Tuple[str, str]] = None) -> dict:
    e = parse_expr(expr_s)
    p = e.to_poly()
    vs = p.variables()
    v = var or (vs[0] if vs else "x")
    F = p.integrate(v)
    # Independent verification: d/dv(F) == p identically!
    verified = (F.diff(v) == p)
    steps = [
        f"Expand integrand: f({v}) = {p.format_str()}",
        f"Antiderivative: F({v}) = {F.format_str()} + C",
        f"Exact verification: d/d{v}(F({v})) == f({v}) -> {'PASS' if verified else 'FAIL'}",
    ]
    if bounds is not None:
        a = parse_expr(bounds[0]).to_poly().const_val()
        b = parse_expr(bounds[1]).to_poly().const_val()
        val = F.eval_rat({v: b}) - F.eval_rat({v: a})
        steps.append(f"Definite integral [{fmt_frac(a)}, {fmt_frac(b)}]: F({fmt_frac(b)}) - F({fmt_frac(a)}) = {fmt_frac_with_dec(val)}")
        return {
            "task": "definite_integral",
            "status": "solved",
            "var": v,
            "result": fmt_frac(val),
            "result_float": float(val),
            "verified": verified,
            "steps": steps,
            "answer": f"{fmt_frac_with_dec(val)}  (F({v}) = {F.format_str()})",
        }
    return {
        "task": "integral",
        "status": "solved",
        "var": v,
        "result": f"{F.format_str()} + C",
        "verified": verified,
        "steps": steps,
        "answer": f"{F.format_str()} + C",
    }


def simplify_or_eval_expr(expr_s: str) -> dict:
    e = parse_expr(expr_s)
    p = e.to_poly()
    if p.is_const():
        val = p.const_val()
        # Verify by direct AST evaluation
        direct = e.eval_rat({})
        verified = (val == direct)
        return {
            "task": "arithmetic",
            "status": "solved",
            "result": fmt_frac(val),
            "result_float": float(val),
            "verified": verified,
            "steps": [
                f"Parse expression: {expr_s.strip()}",
                f"Exact rational evaluation: {fmt_frac_with_dec(val)}",
                f"AST vs polynomial verification: {fmt_frac(val)} == {fmt_frac(direct)} -> {'PASS' if verified else 'FAIL'}",
            ],
            "answer": fmt_frac_with_dec(val),
        }
    # Symbolic simplify/expand: verify at 3 distinct rational test points!
    vs = p.variables()
    ok = True
    for k in (2, -3, 5):
        env = {v: Fraction(k + i * 2) for i, v in enumerate(vs)}
        if e.eval_rat(env) != p.eval_rat(env):
            ok = False
    return {
        "task": "simplify",
        "status": "solved",
        "result": p.format_str(),
        "verified": ok,
        "steps": [
            f"Parse expression: {expr_s.strip()}",
            f"Expand and combine like terms: {p.format_str()}",
            f"Multi-point exact identity verification (3 points): {'PASS' if ok else 'FAIL'}",
        ],
        "answer": p.format_str(),
    }


# ============================================================================
# 5. Natural-Language Algebra Router & Word-Problem Translator
# ============================================================================
WORD_NUMS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "half": "(1/2)", "twice": "2*", "double": "2*",
    "triple": "3*", "thrice": "3*", "quadruple": "4*",
}


def _try_word_problem(prompt: str) -> Optional[str]:
    low = prompt.lower().strip().rstrip("?.!")
    # Pattern 1: "sum of two numbers is A and their difference is B"
    m = re.search(r"sum of two numbers is\s*(-?\d+(?:\.\d+)?)\s*(?:and|,)\s*(?:their\s+)?difference is\s*(-?\d+(?:\.\d+)?)", low)
    if m:
        return f"x + y = {m.group(1)}; x - y = {m.group(2)}"
    # Pattern 2: "A times a number plus/minus B equals/is C"
    if "a number" in low or "the number" in low:
        s = re.sub(r"^(?:if\s+)?(?:find\s+the\s+number\s+(?:if|where)\s+)?", "", low)
        s = re.sub(r",?\s*what is (?:the|that) number.*$", "", s)
        s = re.sub(r"\b(?:a|the)\s+number\b", "x", s)
        s = re.sub(r"\b(twice|double|triple|thrice|quadruple)\s+x\b", lambda m: WORD_NUMS[m.group(1)] + "x", s)
        for w, d in WORD_NUMS.items():
            if w not in ("twice", "double", "triple", "thrice", "quadruple"):
                s = re.sub(rf"\b{w}\b", d, s)
        s = re.sub(r"\btimes\b", "*", s)
        s = re.sub(r"\bmultiplied by\b", "*", s)
        s = re.sub(r"\bdivided by\b", "/", s)
        s = re.sub(r"\bplus\b|\badded to\b|\bmore than\b", "+", s)
        s = re.sub(r"\bminus\b|\bless\b|\bsubtracted by\b", "-", s)
        s = re.sub(r"\bequals\b|\bis equal to\b|\bgives\b|\bis\b", "=", s)
        s = re.sub(r"\bsquared\b", "^2", s)
        s = re.sub(r"\bcubed\b", "^3", s)
        s = re.sub(r"[^0-9a-z+\-*/^=()., ]", "", s).strip()
        if "=" in s and "x" in s:
            return s
    return None


def _strip_prompt_prefix(text: str) -> str:
    t = text.strip().rstrip("?.!")
    t = re.sub(r"^(?:please\s+|can you\s+|could you\s+)?", "", t, flags=re.I)
    return t.strip()


def solve_algebra_prompt(prompt: str) -> Optional[dict]:
    """
    Detect and solve novel symbolic algebra / math queries.
    Returns structured verified result dict, or None if not an algebra/math prompt.
    """
    raw = prompt.strip()
    if not raw or len(raw) > 500:
        return None
    # Skip if clearly code (def / function / import / braces / class)
    if re.search(r"\b(def |class |import |function |const |let |var |console\.log|print\(|return )", raw):
        return None

    # 0. Word problem translation
    wp = _try_word_problem(raw)
    if wp:
        raw_use = wp
    else:
        raw_use = raw

    low = _strip_prompt_prefix(raw_use)
    low_l = low.lower()

    # 1. Derivative
    m_diff = re.match(
        r"^(?:find\s+the\s+|compute\s+the\s+|calculate\s+the\s+|what\s+is\s+the\s+)?"
        r"(?:derivative|differentiate|d/d([a-z]))\s*(?:of\s+)?(?:with respect to\s+([a-z])\s*(?:of\s+)?)?(.+)$",
        low, flags=re.I,
    )
    if m_diff:
        v = m_diff.group(1) or m_diff.group(2)
        body = m_diff.group(3).strip()
        m_wrt = re.search(r"\s+(?:with respect to|wrt)\s+([a-z])$", body, flags=re.I)
        if m_wrt:
            v = m_wrt.group(1).lower()
            body = body[:m_wrt.start()].strip()
        body = re.sub(r"^[a-z]\([a-z]\)\s*=\s*", "", body, flags=re.I)
        try:
            return differentiate_expr(body, v.lower() if v else None)
        except Exception:
            return None

    # 2. Integral (indefinite or definite)
    m_int = re.match(
        r"^(?:find\s+the\s+|compute\s+the\s+|calculate\s+the\s+|what\s+is\s+the\s+)?"
        r"(?:definite\s+|indefinite\s+)?(?:integral|integrate)\s*(?:of\s+)?(.+)$",
        low, flags=re.I,
    )
    if m_int:
        body = m_int.group(1).strip()
        bounds = None
        m_b = re.search(r"\s+from\s+([^\s]+)\s+to\s+([^\s]+)$", body, flags=re.I)
        if m_b:
            bounds = (m_b.group(1), m_b.group(2))
            body = body[:m_b.start()].strip()
        v = None
        m_dx = re.search(r"\s*d([a-z])$", body, flags=re.I)
        if m_dx:
            v = m_dx.group(1).lower()
            body = body[:m_dx.start()].strip()
        try:
            return integrate_expr(body, v, bounds)
        except Exception:
            return None

    # 3. Factor
    m_fac = re.match(r"^(?:factor|factorize|factorise)\s+(.+)$", low, flags=re.I)
    if m_fac:
        try:
            return factor_poly_1var(m_fac.group(1).strip())
        except Exception:
            return None

    # 4. Expand / Simplify / Evaluate explicit keyword
    m_sim = re.match(r"^(?:expand|simplify|evaluate|calculate|compute)\s+(.+)$", low, flags=re.I)
    if m_sim:
        body = m_sim.group(1).strip()
        if "=" not in body:
            try:
                return simplify_or_eval_expr(body)
            except Exception:
                return None

    # 5. Strip "solve ..." / "find x:" / "what is ..." wrappers
    body = re.sub(
        r"^(?:solve(?:\s+for\s+[a-z](?:\s*,\s*[a-z])*)?(?:\s+the\s+system)?|find\s+[a-z](?:\s*(?:,|and)\s*[a-z])*\s*(?:if|where|when|for)?|what\s+is)\s*:?\s*",
        "",
        low,
        flags=re.I,
    ).strip()
    body = re.sub(r"\s+for\s+[a-z](?:\s*(?:,|and)\s*[a-z])*$", "", body, flags=re.I).strip()

    # 6. Linear system (2+ equations separated by ';', ',', '\n', or ' and ')
    if body.count("=") >= 2:
        eqs = [s.strip() for s in re.split(r";|\n|\band\b|,(?=\s*[^,]*=)", body) if "=" in s]
        if len(eqs) >= 2:
            try:
                return solve_linear_system(eqs)
            except Exception:
                return None

    # 7. Single inequality
    m_ineq = re.match(r"^([^<>]+?)\s*(<=|>=|<|>)\s*([^<>]+)$", body)
    if m_ineq and "=" not in m_ineq.group(1) and "=" not in m_ineq.group(3):
        try:
            return solve_inequality(m_ineq.group(1), m_ineq.group(2), m_ineq.group(3))
        except Exception:
            return None

    # 8. Single equation (linear, quadratic, or higher-degree polynomial)
    if body.count("=") == 1:
        lhs_s, rhs_s = body.split("=", 1)
        try:
            le, re_ = parse_expr(lhs_s), parse_expr(rhs_s)
            dp = le.to_poly() - re_.to_poly()
            vs = dp.variables()
            if len(vs) == 1:
                v = vs[0]
                deg = dp.degree(v)
                if deg <= 1:
                    return solve_linear_1var(le, re_, v, lhs_s, rhs_s)
                if deg == 2:
                    return solve_quadratic_1var(le, re_, v, lhs_s, rhs_s)
                if deg <= 5:
                    return solve_poly_higher(le, re_, v, lhs_s, rhs_s)
            elif len(vs) == 0:
                lv, rv = le.eval_rat({}), re_.eval_rat({})
                eq = (lv == rv)
                return {
                    "task": "equation_const",
                    "status": "solved",
                    "verified": True,
                    "steps": [f"LHS = {fmt_frac(lv)}, RHS = {fmt_frac(rv)}"],
                    "answer": f"{'True' if eq else 'False'} ({fmt_frac(lv)} {'==' if eq else '!='} {fmt_frac(rv)})",
                }
        except Exception:
            return None

    # 9. Bare arithmetic or algebraic expression (must contain at least one math operator and digit!)
    if re.search(r"[+\-*/^]", body) and re.search(r"\d", body) and re.fullmatch(r"[0-9a-zA-Z+\-*/^()\[\].\s]+", body):
        # Reject English sentences like "2-year-old dog" (multi-letter words)
        if not re.search(r"[a-zA-Z]{2,}", body):
            try:
                return simplify_or_eval_expr(body)
            except Exception:
                return None

    return None


def format_algebra_reply(res: dict) -> str:
    lines = [f"Answer: {res['answer']}"]
    for i, st in enumerate(res["steps"], 1):
        lines.append(f"  {i}. {st}")
    return "\n".join(lines)


if __name__ == "__main__":
    tests = [
        "solve 3(2x - 5) + 4 = 2(x + 7) - 1",
        "solve 2x^2 - 11x + 12 = 0",
        "solve x^2 - 2x - 5 = 0",
        "solve x^2 + 4x + 13 = 0",
        "solve 3x + 2y = 16 and x - y = 2",
        "solve x + y + z = 6; 2x - y + z = 3; x + 2y - z = 2",
        "factor 6x^2 - 11x - 10",
        "derivative of 4x^4 - 3x^2 + 7x - 1",
        "integral of 3x^2 + 4x - 5 from 0 to 2",
        "expand (2x - 3)(3x + 5) - x^2",
        "solve 3x - 7 > 5x + 1",
        "If three times a number minus 7 equals 20, what is the number?",
        "what is (17 * 23 - 45) / 2?",
        "solve x^3 - 6x^2 + 11x - 6 = 0",
    ]
    ok = 0
    for q in tests:
        r = solve_algebra_prompt(q)
        assert r is not None and r["verified"], f"FAILED: {q} -> {r}"
        ok += 1
        print(f"[OK] {q}  ==>  {r['answer']}")
    print(f"All {ok}/{len(tests)} smoke tests passed & verified!")
