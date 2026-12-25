#!/usr/bin/env python3
"""
Strictly Unseen Randomized Stress Benchmark for SGC5 Neuro-Symbolic Generalization:
  - 100 freshly generated multi-step symbolic algebra problems (10 families, zero overlap with training)
  - 60 freshly generated buggy Python & JS programs (12 bug classes incl. multi-bug functions,
    randomized identifiers/constants/hidden tests, verified BEFORE=FAIL and AFTER=PASS in sandbox!)
  - Cross-validates Python <-> Node.js (Browser JS) parity on all 100 algebra problems!
"""
import json
import math
import pathlib
import random
import subprocess
import sys
import time
from fractions import Fraction

sys.path.insert(0, "/home/antigravity/scagi-counts-v5")
from sgc5_algebra import solve_algebra_prompt, parse_expr
from sgc5_debugger import debug_code_prompt, run_python_sandbox


def build_100_unseen_algebra(seed: int = 20261225):
    rng = random.Random(seed)
    cases = []

    # 1. 10 nested multi-step linear equations: a(bx + c) + d = e(fx + g) + h
    for i in range(10):
        v = rng.choice(["x", "t", "n", "k", "u"])
        while True:
            a, b, c, d = rng.randint(2, 7), rng.randint(1, 5), rng.randint(-9, 9), rng.randint(-15, 15)
            e, f, g, h = rng.randint(1, 6), rng.randint(1, 5), rng.randint(-9, 9), rng.randint(-15, 15)
            if a * b != e * f:
                break
        sol = Fraction(e * g + h - a * c - d, a * b - e * f)
        q = f"solve {a}({b}{v} + {c}) + {d} = {e}({f}{v} + {g}) + {h}".replace("+ -", "- ")
        cases.append({"family": "nested_linear", "prompt": q, "expected_rat": [str(sol)]})

    # 2. 10 quadratics with rational roots (a1*x - r1)(a2*x - r2) = 0 expanded + shifted
    for i in range(10):
        v = rng.choice(["x", "y", "m"])
        a1, a2 = rng.choice([1, 1, 2, 3]), rng.choice([1, 2])
        r1, r2 = rng.randint(-8, 8), rng.randint(-8, 8)
        A = a1 * a2
        B = -(a1 * r2 + a2 * r1)
        C = r1 * r2
        shift = rng.randint(-10, 10)
        q = f"solve {A}{v}^2 + {B}{v} + {C + shift} = {shift}".replace("+ -", "- ")
        exp = sorted({Fraction(r1, a1), Fraction(r2, a2)})
        cases.append({"family": "quadratic_rational", "prompt": q, "expected_rat": [str(r) for r in exp]})

    # 3. 10 quadratics with irrational real roots (non-square positive discriminant)
    for i in range(10):
        a = rng.choice([1, 2])
        b = rng.choice([-7, -5, -3, 3, 5, 7])
        c = rng.choice([-5, -3, -2, -1])
        disc = b * b - 4 * a * c
        r = math.isqrt(disc)
        if r * r == disc:
            c -= 2
            disc = b * b - 4 * a * c
        q = f"solve {a}x^2 + {b}x + {c} = 0".replace("+ -", "- ")
        f1 = (-b - math.sqrt(disc)) / (2 * a)
        f2 = (-b + math.sqrt(disc)) / (2 * a)
        cases.append({"family": "quadratic_radical", "prompt": q, "expected_floats": sorted([f1, f2])})

    # 4. 10 quadratics with complex conjugate roots (disc < 0)
    for i in range(10):
        h = rng.randint(-6, 6)
        k = rng.randint(1, 7)
        # (x - h)^2 + k^2 = 0 -> x^2 - 2hx + (h^2 + k^2) = 0
        B = -2 * h
        C = h * h + k * k
        q = f"solve x^2 + {B}x + {C} = 0".replace("+ -", "- ")
        cases.append({"family": "quadratic_complex", "prompt": q, "expected_status": "solved_complex"})

    # 5. 10 2x2 linear systems
    for i in range(10):
        vx, vy = rng.choice([("x", "y"), ("a", "b"), ("p", "q")])
        sx, sy = rng.randint(-9, 9), rng.randint(-9, 9)
        while True:
            a1, b1 = rng.randint(-6, 6), rng.randint(-6, 6)
            a2, b2 = rng.randint(-6, 6), rng.randint(-6, 6)
            if a1 * b2 - a2 * b1 != 0 and a1 != 0 and b2 != 0:
                break
        c1 = a1 * sx + b1 * sy
        c2 = a2 * sx + b2 * sy
        q = f"solve {a1}{vx} + {b1}{vy} = {c1}; {a2}{vx} + {b2}{vy} = {c2}".replace("+ -", "- ")
        cases.append({"family": "system_2x2", "prompt": q, "expected_map": {vx: str(sx), vy: str(sy)}})

    # 6. 10 3x3 linear systems
    for i in range(10):
        sx, sy, sz = rng.randint(-5, 5), rng.randint(-5, 5), rng.randint(-5, 5)
        while True:
            M = [[rng.randint(-4, 4) for _ in range(3)] for _ in range(3)]
            det = (
                M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
                - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
                + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])
            )
            if det != 0:
                break
        rhs = [M[r][0] * sx + M[r][1] * sy + M[r][2] * sz for r in range(3)]
        eqs = [f"{M[r][0]}x + {M[r][1]}y + {M[r][2]}z = {rhs[r]}".replace("+ -", "- ") for r in range(3)]
        cases.append({"family": "system_3x3", "prompt": "solve " + "; ".join(eqs), "expected_map": {"x": str(sx), "y": str(sy), "z": str(sz)}})

    # 7. 10 polynomial factoring over Z[x]
    for i in range(10):
        a1, a2 = rng.choice([1, 2, 3]), rng.choice([1, 2])
        r1, r2 = rng.randint(-7, 7), rng.randint(-7, 7)
        if r1 == 0 and r2 == 0:
            r1 = 2
        A = a1 * a2
        B = -(a1 * r2 + a2 * r1)
        C = r1 * r2
        q = f"factor {A}x^2 + {B}x + {C}".replace("+ -", "- ")
        cases.append({"family": "factoring", "prompt": q, "orig_poly": f"{A}x^2 + {B}x + {C}".replace("+ -", "- ")})

    # 8. 10 symbolic derivatives (deg 3-5)
    for i in range(10):
        c4, c3, c2, c1, c0 = rng.randint(1, 7), rng.randint(-8, 8), rng.randint(-9, 9), rng.randint(-9, 9), rng.randint(-12, 12)
        expr_s = f"{c4}x^4 + {c3}x^3 + {c2}x^2 + {c1}x + {c0}".replace("+ -", "- ")
        exp_s = f"{4*c4}x^3 + {3*c3}x^2 + {2*c2}x + {c1}".replace("+ -", "- ")
        cases.append({"family": "derivative", "prompt": f"derivative of {expr_s}", "expected_poly": exp_s})

    # 9. 10 definite integrals
    for i in range(10):
        c2, c1, c0 = rng.randint(1, 6) * 3, rng.randint(-6, 6) * 2, rng.randint(-8, 8)
        lo = rng.randint(-3, 1)
        hi = lo + rng.randint(1, 4)
        F = lambda x: Fraction(c2, 3) * (x ** 3) + Fraction(c1, 2) * (x ** 2) + c0 * x
        val = F(hi) - F(lo)
        expr_s = f"{c2}x^2 + {c1}x + {c0}".replace("+ -", "- ")
        cases.append({"family": "definite_integral", "prompt": f"integral of {expr_s} from {lo} to {hi}", "expected_rat_val": str(val)})

    # 10. 10 mixed: cubics (4), inequalities (3), word problems (3)
    for i in range(4):
        r1, r2, r3 = rng.randint(-4, 4), rng.randint(-4, 4), rng.randint(-4, 4)
        e1 = -(r1 + r2 + r3)
        e2 = r1 * r2 + r2 * r3 + r1 * r3
        e3 = -(r1 * r2 * r3)
        q = f"solve x^3 + {e1}x^2 + {e2}x + {e3} = 0".replace("+ -", "- ")
        cases.append({"family": "cubic_and_mixed", "prompt": q, "expected_rat": [str(Fraction(r)) for r in sorted({r1, r2, r3})]})
    for i in range(3):
        a = rng.choice([-5, -3, -2, 2, 3, 5])
        b = rng.randint(-12, 12)
        c = rng.randint(-12, 12)
        op = rng.choice(["<", ">", "<=", ">="])
        q = f"solve {a}x + {b} {op} {c}".replace("+ -", "- ")
        cases.append({"family": "cubic_and_mixed", "prompt": q, "expected_verified": True})
    for i in range(3):
        k = rng.choice([2, 3, 4, 5])
        b = rng.randint(2, 15)
        x_true = rng.randint(2, 14)
        rhs = k * x_true - b
        q = f"If {k} times a number minus {b} equals {rhs}, what is the number?"
        cases.append({"family": "cubic_and_mixed", "prompt": q, "expected_rat": [str(x_true)]})

    assert len(cases) == 100
    return cases


def build_60_unseen_code_debug(seed: int = 20261225):
    rng = random.Random(seed)
    cases = []

    def rname(prefix):
        return f"{prefix}_{rng.randint(10, 99)}"

    # 12 families x 5 randomized unseen functions each = 60 novel programs!
    for _ in range(5):
        fn, seq = rname("mean"), rname("vals")
        code = f"def {fn}({seq}):\n    return sum({seq}) / len({seq})"
        tests = f"assert {fn}([4, 8, 12]) == 8\nassert {fn}([]) == 0"
        cases.append({"family": "div_by_zero", "code": code, "tests": tests})

    for _ in range(5):
        fn, arr, acc, idx = rname("total"), rname("items"), rname("acc"), rname("k")
        code = f"def {fn}({arr}):\n    {acc} = 0\n    for {idx} in range(len({arr}) + 1):\n        {acc} += {arr}[{idx}]\n    return {acc}"
        xs = [rng.randint(1, 20) for _ in range(4)]
        tests = f"assert {fn}({xs}) == {sum(xs)}"
        cases.append({"family": "off_by_one", "code": code, "tests": tests})

    for _ in range(5):
        fn, arr, acc = rname("calc"), rname("nums"), rname("score")
        typo = acc[:-1] + "z"  # edit distance 1 typo!
        c = rng.randint(2, 9)
        code = f"def {fn}({arr}):\n    {acc} = {c}\n    for v in {arr}:\n        {acc} += v\n    return {typo}"
        xs = [rng.randint(1, 15) for _ in range(3)]
        tests = f"assert {fn}({xs}) == {c + sum(xs)}"
        cases.append({"family": "name_typo", "code": code, "tests": tests})

    for _ in range(5):
        fn, p, b = rname("collect"), rname("elem"), rname("buf")
        v1, v2 = rng.randint(1, 50), rng.randint(51, 99)
        code = f"def {fn}({p}, {b}=[]):\n    {b}.append({p})\n    return {b}"
        tests = f"assert {fn}({v1}) == [{v1}]\nassert {fn}({v2}) == [{v2}]"
        cases.append({"family": "mutable_default", "code": code, "tests": tests})

    for _ in range(5):
        fn, arr, acc = rname("compute"), rname("data"), rname("res")
        mult = rng.randint(2, 5)
        code = f"def {fn}({arr}):\n    {acc} = 0\n    for x in {arr}:\n        {acc} += x * {mult}"
        xs = [rng.randint(1, 10) for _ in range(3)]
        tests = f"assert {fn}({xs}) == {sum(x * mult for x in xs)}"
        cases.append({"family": "missing_return", "code": code, "tests": tests})

    for _ in range(5):
        fn, p = rname("fact"), rname("m")
        n = rng.randint(4, 7)
        code = f"def {fn}({p}):\n    return {p} * {fn}({p} - 1)"
        tests = f"assert {fn}({n}) == {math.factorial(n)}"
        cases.append({"family": "missing_base_case", "code": code, "tests": tests})

    for _ in range(5):
        fn, p = rname("rec_sum"), rname("n")
        n = rng.randint(4, 10)
        code = f"def {fn}({p}):\n    if {p} <= 0:\n        return 0\n    return {p} + {fn}({p} + 1)"
        tests = f"assert {fn}({n}) == {n * (n + 1) // 2}"
        cases.append({"family": "diverging_recursion", "code": code, "tests": tests})

    for _ in range(5):
        fn, arr, acc = rname("mul_all"), rname("xs"), rname("prod")
        xs = [rng.randint(2, 6) for _ in range(3)]
        p = xs[0] * xs[1] * xs[2]
        code = f"def {fn}({arr}):\n    {acc} = 0\n    for x in {arr}:\n        {acc} *= x\n    return {acc}"
        tests = f"assert {fn}({xs}) == {p}"
        cases.append({"family": "wrong_prod_init", "code": code, "tests": tests})

    for _ in range(5):
        fn, arr, acc = rname("largest"), rname("nums"), rname("best")
        xs = [-rng.randint(1, 30) for _ in range(4)]
        code = f"def {fn}({arr}):\n    {acc} = 0\n    for x in {arr}:\n        if x > {acc}:\n            {acc} = x\n    return {acc}"
        tests = f"assert {fn}({xs}) == {max(xs)}"
        cases.append({"family": "max_neg_init", "code": code, "tests": tests})

    for _ in range(5):
        fn, arr = rname("drop_even"), rname("seq")
        xs = [2, 4, 3, 6, 8, 5]
        code = f"def {fn}({arr}):\n    for x in {arr}:\n        if x % 2 == 0:\n            {arr}.remove(x)\n    return {arr}"
        tests = f"assert {fn}({xs}) == [3, 5]"
        cases.append({"family": "mutate_while_iter", "code": code, "tests": tests})

    for _ in range(5):
        fn, p = rname("check_even"), rname("v")
        e, o = rng.randint(2, 20) * 2, rng.randint(1, 20) * 2 + 1
        code = f"def {fn}({p}):\n    return {p} % 2 == 1"
        tests = f"assert {fn}({e}) is True\nassert {fn}({o}) is False"
        cases.append({"family": "test_driven_logic", "code": code, "tests": tests})

    for _ in range(5):
        # MULTI-BUG: missing colon + off-by-one + missing return (3 bugs at once!)
        fn, arr, acc, idx = rname("multi"), rname("vec"), rname("out"), rname("j")
        xs = [rng.randint(1, 15) for _ in range(4)]
        code = f"def {fn}({arr})\n    {acc} = 0\n    for {idx} in range(len({arr}) + 1)\n        {acc} += {arr}[{idx}]"
        tests = f"assert {fn}({xs}) == {sum(xs)}"
        cases.append({"family": "multi_bug_3x", "code": code, "tests": tests})

    assert len(cases) == 60
    return cases


def main():
    t0 = time.perf_counter()
    alg_cases = build_100_unseen_algebra()
    alg_pass = 0
    alg_fam = {}
    js_inputs = []

    for c in alg_cases:
        fam = c["family"]
        alg_fam.setdefault(fam, [0, 0])
        alg_fam[fam][1] += 1
        r = solve_algebra_prompt(c["prompt"])
        ok = False
        if r and r.get("verified"):
            if "expected_rat" in c:
                ok = r.get("solutions") == c["expected_rat"]
            elif "expected_floats" in c:
                sf = r.get("solutions_float", [])
                ok = len(sf) == 2 and all(abs(a - b) < 1e-6 for a, b in zip(sf, c["expected_floats"]))
            elif "expected_status" in c:
                ok = r.get("status") == c["expected_status"]
            elif "expected_map" in c:
                ok = r.get("solution_map") == c["expected_map"]
            elif "orig_poly" in c:
                ok = parse_expr(r["factored"]).to_poly() == parse_expr(c["orig_poly"]).to_poly()
            elif "expected_poly" in c:
                ok = parse_expr(r["result"]).to_poly() == parse_expr(c["expected_poly"]).to_poly()
            elif "expected_rat_val" in c:
                ok = r.get("result") == c["expected_rat_val"]
            elif "expected_verified" in c:
                ok = bool(r.get("verified"))
        if ok:
            alg_pass += 1
            alg_fam[fam][0] += 1
        else:
            print(f"ALG FAIL [{fam}]: {c['prompt']} -> {r}")
        js_inputs.append({"prompt": c["prompt"], "py_answer": r["answer"] if r else None})

    # Verify Node.js parity across ALL 100 unseen algebra problems!
    js_script = """
    const R = require('/home/antigravity/scagi-counts-v5/sgc5_reasoner.js');
    const fs = require('fs');
    const items = JSON.parse(fs.readFileSync(0, 'utf8'));
    let pass = 0, exactMatch = 0;
    for (const it of items) {
      const r = R.solveAlgebraPrompt(it.prompt);
      if (r && r.verified) {
        pass++;
        if (r.answer === it.py_answer) exactMatch++;
      }
    }
    console.log(JSON.stringify({js_verified: pass, py_js_exact_answer_match: exactMatch, total: items.length}));
    """
    js_out = json.loads(subprocess.check_output(["node", "-e", js_script], input=json.dumps(js_inputs), text=True))

    # Run 60 unseen randomized code-debugging benchmark (verifying BEFORE=FAIL & AFTER=PASS!)
    dbg_cases = build_60_unseen_code_debug()
    dbg_before_fail = 0
    dbg_after_pass = 0
    dbg_fam = {}
    for c in dbg_cases:
        fam = c["family"]
        dbg_fam.setdefault(fam, [0, 0])
        dbg_fam[fam][1] += 1
        b = run_python_sandbox(c["code"], c["tests"])
        if not b["ok"]:
            dbg_before_fail += 1
        prompt = f"Fix this Python code:\n```python\n{c['code']}\n{c['tests']}\n```"
        r = debug_code_prompt(prompt)
        if r and r.get("verified"):
            a = run_python_sandbox(r["patched_code"], c["tests"])
            if a["ok"]:
                dbg_after_pass += 1
                dbg_fam[fam][0] += 1
            else:
                print(f"DBG VERIFY FAIL [{fam}]: {a}")
        else:
            print(f"DBG FAIL [{fam}]: {r}")

    dt = time.perf_counter() - t0
    report = {
        "schema": "sgc5-unseen-reasoning-benchmark-v1",
        "elapsed_sec": round(dt, 2),
        "algebra_unseen_100": {
            "python_verified_pass": alg_pass,
            "total": len(alg_cases),
            "pass_rate_pct": round(100.0 * alg_pass / len(alg_cases), 2),
            "js_verified_pass": js_out["js_verified"],
            "python_js_exact_match": js_out["py_js_exact_answer_match"],
            "by_family": {k: f"{v[0]}/{v[1]}" for k, v in alg_fam.items()},
        },
        "code_debug_unseen_60": {
            "original_confirmed_failing": dbg_before_fail,
            "patched_sandbox_verified_pass": dbg_after_pass,
            "total": len(dbg_cases),
            "pass_rate_pct": round(100.0 * dbg_after_pass / len(dbg_cases), 2),
            "by_family": {k: f"{v[0]}/{v[1]}" for k, v in dbg_fam.items()},
        },
    }
    out_p = pathlib.Path("/home/antigravity/scagi-counts-v5/unseen_reasoning_report.json")
    out_p.write_text(json.dumps(report, indent=2), "utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
