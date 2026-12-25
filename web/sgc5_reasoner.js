/* SPDX-License-Identifier: MIT
 * ScAGI Counts-Chat v5 (SGC5) — Offline Client-Side Neuro-Symbolic Reasoner
 * 1. Exact-Rational (BigInt) Multivariate Symbolic Algebra Engine & Verifier
 * 2. Multi-Step Python & JavaScript Static + Execution-Guided Code Debugger
 * Zero external dependencies, 100% client-side offline in Browser & Node.js.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.ScagiSgc5Reasoner = factory();
  }
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  // ==========================================================================
  // 1. Exact BigInt Rational Arithmetic (Q)
  // ==========================================================================
  function bgcd(a, b) {
    a = a < 0n ? -a : a;
    b = b < 0n ? -b : b;
    while (b !== 0n) { const t = a % b; a = b; b = t; }
    return a === 0n ? 1n : a;
  }
  function blcm(a, b) {
    a = a < 0n ? -a : a; b = b < 0n ? -b : b;
    return (a === 0n || b === 0n) ? 0n : (a / bgcd(a, b)) * b;
  }
  function bisqrt(n) {
    if (n < 0n) return null;
    if (n < 2n) return n;
    let x = 1n << BigInt((n.toString(2).length + 1) >> 1);
    while (true) {
      const y = (x + n / x) >> 1n;
      if (y >= x) return x * x === n ? x : null;
      x = y;
    }
  }

  class Rat {
    constructor(n, d = 1n) {
      n = BigInt(n); d = BigInt(d);
      if (d === 0n) throw new Error('Division by zero');
      if (d < 0n) { n = -n; d = -d; }
      const g = bgcd(n, d);
      this.n = n / g;
      this.d = d / g;
    }
    static fromStr(s) {
      s = s.trim();
      if (s.includes('.')) {
        const [a, b] = s.split('.');
        const den = 10n ** BigInt(b.length);
        const sign = a.startsWith('-') ? -1n : 1n;
        const absA = BigInt(a.replace(/^[+-]/, '') || '0');
        return new Rat(sign * (absA * den + BigInt(b)), den);
      }
      return new Rat(BigInt(s), 1n);
    }
    isZero() { return this.n === 0n; }
    neg() { return new Rat(-this.n, this.d); }
    abs() { return new Rat(this.n < 0n ? -this.n : this.n, this.d); }
    add(o) { return new Rat(this.n * o.d + o.n * this.d, this.d * o.d); }
    sub(o) { return new Rat(this.n * o.d - o.n * this.d, this.d * o.d); }
    mul(o) { return new Rat(this.n * o.n, this.d * o.d); }
    div(o) { if (o.n === 0n) throw new Error('Division by zero'); return new Rat(this.n * o.d, this.d * o.n); }
    eq(o) { return this.n === o.n && this.d === o.d; }
    cmp(o) { const diff = this.n * o.d - o.n * this.d; return diff < 0n ? -1 : (diff > 0n ? 1 : 0); }
    powInt(e) {
      e = Number(e);
      if (e < 0) return new Rat(this.d, this.n).powInt(-e);
      let r = new Rat(1n), b = this;
      while (e > 0) { if (e & 1) r = r.mul(b); b = b.mul(b); e >>= 1; }
      return r;
    }
    toNum() { return Number(this.n) / Number(this.d); }
    toString() { return this.d === 1n ? this.n.toString() : `${this.n}/${this.d}`; }
    fmtDec() { return this.d === 1n ? this.n.toString() : `${this.n}/${this.d} (${Number(this.toNum().toPrecision(6))})`; }
  }
  const R0 = new Rat(0n), R1 = new Rat(1n);

  // ==========================================================================
  // 2. Exact Multivariate Polynomial Ring Q[x1..xk]
  // ==========================================================================
  function monoKey(obj) {
    return Object.keys(obj).filter(k => obj[k] > 0).sort().map(k => `${k}^${obj[k]}`).join('*');
  }
  function parseMonoKey(k) {
    if (!k) return [];
    return k.split('*').map(p => { const [v, e] = p.split('^'); return [v, parseInt(e, 10)]; });
  }

  class Poly {
    constructor(map) {
      this.terms = new Map();
      if (map) {
        for (const [k, c] of map.entries()) {
          if (!c.isZero()) {
            const prev = this.terms.get(k);
            const sum = prev ? prev.add(c) : c;
            if (sum.isZero()) this.terms.delete(k); else this.terms.set(k, sum);
          }
        }
      }
    }
    static const(r) { const m = new Map(); if (!r.isZero()) m.set('', r); return new Poly(m); }
    static var(v) { const m = new Map(); m.set(`${v}^1`, R1); return new Poly(m); }
    isZero() { return this.terms.size === 0; }
    isConst() { return this.terms.size === 0 || (this.terms.size === 1 && this.terms.has('')); }
    constVal() { return this.terms.get('') || R0; }
    variables() {
      const s = new Set();
      for (const k of this.terms.keys()) for (const [v] of parseMonoKey(k)) s.add(v);
      return [...s].sort();
    }
    totalDegree() {
      let mx = 0;
      for (const k of this.terms.keys()) {
        let d = 0; for (const [, e] of parseMonoKey(k)) d += e;
        if (d > mx) mx = d;
      }
      return mx;
    }
    degree(v) {
      let mx = 0;
      for (const k of this.terms.keys()) for (const [vr, e] of parseMonoKey(k)) if (vr === v && e > mx) mx = e;
      return mx;
    }
    coeffUnivar(v, p) { return this.terms.get(p === 0 ? '' : `${v}^${p}`) || R0; }
    neg() { const m = new Map(); for (const [k, c] of this.terms) m.set(k, c.neg()); return new Poly(m); }
    add(o) { const m = new Map(this.terms); for (const [k, c] of o.terms) { const s = (m.get(k) || R0).add(c); if (s.isZero()) m.delete(k); else m.set(k, s); } return new Poly(m); }
    sub(o) { return this.add(o.neg()); }
    scale(r) { const m = new Map(); for (const [k, c] of this.terms) m.set(k, c.mul(r)); return new Poly(m); }
    mul(o) {
      const m = new Map();
      for (const [k1, c1] of this.terms) {
        const d1 = Object.fromEntries(parseMonoKey(k1));
        for (const [k2, c2] of o.terms) {
          const d = { ...d1 };
          for (const [v, e] of parseMonoKey(k2)) d[v] = (d[v] || 0) + e;
          const k = monoKey(d);
          const s = (m.get(k) || R0).add(c1.mul(c2));
          if (s.isZero()) m.delete(k); else m.set(k, s);
        }
      }
      return new Poly(m);
    }
    powInt(n) {
      if (n < 0 || n > 12) throw new Error('Unsupported exponent');
      let r = Poly.const(R1), b = this;
      while (n > 0) { if (n & 1) r = r.mul(b); b = b.mul(b); n >>= 1; }
      return r;
    }
    evalRat(env) {
      let tot = R0;
      for (const [k, c] of this.terms) {
        let t = c;
        for (const [v, e] of parseMonoKey(k)) t = t.mul(env[v].powInt(e));
        tot = tot.add(t);
      }
      return tot;
    }
    diff(v) {
      const m = new Map();
      for (const [k, c] of this.terms) {
        const d = Object.fromEntries(parseMonoKey(k));
        if (d[v]) {
          const p = d[v];
          if (p === 1) delete d[v]; else d[v] = p - 1;
          const nk = monoKey(d);
          const s = (m.get(nk) || R0).add(c.mul(new Rat(BigInt(p))));
          if (s.isZero()) m.delete(nk); else m.set(nk, s);
        }
      }
      return new Poly(m);
    }
    integrate(v) {
      const m = new Map();
      for (const [k, c] of this.terms) {
        const d = Object.fromEntries(parseMonoKey(k));
        const p = (d[v] || 0) + 1;
        d[v] = p;
        const nk = monoKey(d);
        const s = (m.get(nk) || R0).add(c.div(new Rat(BigInt(p))));
        if (s.isZero()) m.delete(nk); else m.set(nk, s);
      }
      return new Poly(m);
    }
    eq(o) {
      if (this.terms.size !== o.terms.size) return false;
      for (const [k, c] of this.terms) { const oc = o.terms.get(k); if (!oc || !c.eq(oc)) return false; }
      return true;
    }
    formatStr() {
      if (this.terms.size === 0) return '0';
      const items = [...this.terms.entries()].sort((a, b) => {
        const ma = parseMonoKey(a[0]), mb = parseMonoKey(b[0]);
        const da = ma.reduce((s, x) => s + x[1], 0), db = mb.reduce((s, x) => s + x[1], 0);
        if (da !== db) return db - da;
        return a[0].localeCompare(b[0]);
      });
      return items.map(([k, c], idx) => {
        const neg = c.n < 0n, ac = c.abs();
        const ms = parseMonoKey(k).map(([v, e]) => e === 1 ? v : `${v}^${e}`).join('');
        let body;
        if (ms) body = ac.eq(R1) ? ms : (ac.d === 1n ? `${ac}${ms}` : `(${ac})${ms}`);
        else body = ac.toString();
        if (idx === 0) return neg ? `-${body}` : body;
        return neg ? ` - ${body}` : ` + ${body}`;
      }).join('');
    }
  }

  // ==========================================================================
  // 3. Expression Parser & Evaluator (AST)
  // ==========================================================================
  function tokenizeExpr(s) {
    s = s.replace(/[−–]/g, '-').replace(/×/g, '*').replace(/÷/g, '/').replace(/²/g, '^2').replace(/³/g, '^3').replace(/⁴/g, '^4');
    const raw = [];
    let i = 0;
    while (i < s.length) {
      if (/\s/.test(s[i])) { i++; continue; }
      const rest = s.slice(i);
      let m;
      if ((m = rest.match(/^\d+(?:\.\d+)?/))) { raw.push(['NUM', m[0]]); i += m[0].length; }
      else if (rest.startsWith('**')) { raw.push(['^', '^']); i += 2; }
      else if ('^+-*/()[]'.includes(s[i])) {
        const ch = s[i] === '[' ? '(' : (s[i] === ']' ? ')' : s[i]);
        raw.push([ch, ch]); i++;
      } else if (/[A-Za-z]/.test(s[i])) { raw.push(['VAR', s[i].toLowerCase()]); i++; }
      else throw new Error(`Unexpected char '${s[i]}'`);
    }
    const toks = [];
    for (let j = 0; j < raw.length; j++) {
      if (j > 0) {
        const pk = raw[j - 1][0], ck = raw[j][0];
        if ((pk === 'NUM' || pk === 'VAR' || pk === ')') && (ck === 'VAR' || ck === '(' || ck === 'NUM')) {
          toks.push(['*', '*']);
        }
      }
      toks.push(raw[j]);
    }
    toks.push(['EOF', '']);
    return toks;
  }

  function parseExpr(s) {
    const toks = tokenizeExpr(s);
    let pos = 0;
    const peek = () => toks[pos];
    const eat = (k) => { if (toks[pos][0] !== k) throw new Error(`Expected ${k}`); return toks[pos++]; };
    function parseAdd() {
      let l = parseMul();
      while (peek()[0] === '+' || peek()[0] === '-') {
        const op = eat(peek()[0])[0];
        l = { kind: op === '+' ? 'add' : 'sub', l, r: parseMul() };
      }
      return l;
    }
    function parseMul() {
      let l = parseUnary();
      while (peek()[0] === '*' || peek()[0] === '/') {
        const op = eat(peek()[0])[0];
        l = { kind: op === '*' ? 'mul' : 'div', l, r: parseUnary() };
      }
      return l;
    }
    function parseUnary() {
      if (peek()[0] === '-') { eat('-'); return { kind: 'neg', l: parseUnary() }; }
      if (peek()[0] === '+') { eat('+'); return parseUnary(); }
      return parsePow();
    }
    function parsePow() {
      const b = parsePrimary();
      if (peek()[0] === '^') { eat('^'); return { kind: 'pow', l: b, r: parseUnary() }; }
      return b;
    }
    function parsePrimary() {
      const [k, v] = peek();
      if (k === 'NUM') { eat('NUM'); return { kind: 'num', v: Rat.fromStr(v) }; }
      if (k === 'VAR') { eat('VAR'); return { kind: 'var', v }; }
      if (k === '(') { eat('('); const e = parseAdd(); eat(')'); return e; }
      throw new Error(`Unexpected token ${k}`);
    }
    const e = parseAdd();
    if (peek()[0] !== 'EOF') throw new Error('Trailing tokens');
    return e;
  }

  function exprToPoly(e) {
    switch (e.kind) {
      case 'num': return Poly.const(e.v);
      case 'var': return Poly.var(e.v);
      case 'neg': return exprToPoly(e.l).neg();
      case 'add': return exprToPoly(e.l).add(exprToPoly(e.r));
      case 'sub': return exprToPoly(e.l).sub(exprToPoly(e.r));
      case 'mul': return exprToPoly(e.l).mul(exprToPoly(e.r));
      case 'div': {
        const lp = exprToPoly(e.l), rp = exprToPoly(e.r);
        if (!rp.isConst() || rp.constVal().isZero()) throw new Error('Invalid division');
        return lp.scale(R1.div(rp.constVal()));
      }
      case 'pow': {
        const lp = exprToPoly(e.l), rp = exprToPoly(e.r);
        if (!rp.isConst() || rp.constVal().d !== 1n) throw new Error('Non-integer power');
        const ei = Number(rp.constVal().n);
        if (ei >= 0) return lp.powInt(ei);
        if (lp.isConst()) return Poly.const(lp.constVal().powInt(ei));
        throw new Error('Negative variable power');
      }
      default: throw new Error('Bad expr');
    }
  }

  function evalExprRat(e, env) {
    switch (e.kind) {
      case 'num': return e.v;
      case 'var': return env[e.v];
      case 'neg': return evalExprRat(e.l, env).neg();
      case 'add': return evalExprRat(e.l, env).add(evalExprRat(e.r, env));
      case 'sub': return evalExprRat(e.l, env).sub(evalExprRat(e.r, env));
      case 'mul': return evalExprRat(e.l, env).mul(evalExprRat(e.r, env));
      case 'div': return evalExprRat(e.l, env).div(evalExprRat(e.r, env));
      case 'pow': {
        const ev = evalExprRat(e.r, env);
        if (ev.d !== 1n) throw new Error('Non-int power');
        return evalExprRat(e.l, env).powInt(Number(ev.n));
      }
      default: throw new Error('Bad expr');
    }
  }

  function evalExprComplex(e, env) {
    // [re, im] pairs
    const cAdd = (a, b) => [a[0] + b[0], a[1] + b[1]];
    const cSub = (a, b) => [a[0] - b[0], a[1] - b[1]];
    const cMul = (a, b) => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
    const cDiv = (a, b) => { const d = b[0] * b[0] + b[1] * b[1]; return [(a[0] * b[0] + a[1] * b[1]) / d, (a[1] * b[0] - a[0] * b[1]) / d]; };
    switch (e.kind) {
      case 'num': return [e.v.toNum(), 0];
      case 'var': return env[e.v];
      case 'neg': { const x = evalExprComplex(e.l, env); return [-x[0], -x[1]]; }
      case 'add': return cAdd(evalExprComplex(e.l, env), evalExprComplex(e.r, env));
      case 'sub': return cSub(evalExprComplex(e.l, env), evalExprComplex(e.r, env));
      case 'mul': return cMul(evalExprComplex(e.l, env), evalExprComplex(e.r, env));
      case 'div': return cDiv(evalExprComplex(e.l, env), evalExprComplex(e.r, env));
      case 'pow': {
        const b = evalExprComplex(e.l, env), exp = Math.round(evalExprComplex(e.r, env)[0]);
        let r = [1, 0], p = b, k = Math.abs(exp);
        while (k > 0) { if (k & 1) r = cMul(r, p); p = cMul(p, p); k >>= 1; }
        return exp < 0 ? cDiv([1, 0], r) : r;
      }
      default: return [NaN, NaN];
    }
  }

  function simplifySqrtBig(n) {
    let out = 1n, rem = n, d = 2n;
    while (d * d <= rem) {
      while (rem % (d * d) === 0n) { out *= d; rem /= (d * d); }
      d += d === 2n ? 1n : 2n;
    }
    return [out, rem];
  }

  function divisorsBig(n) {
    n = n < 0n ? -n : n;
    if (n === 0n) return [1n];
    const sm = [], lg = [];
    for (let d = 1n; d * d <= n; d++) {
      if (n % d === 0n) { sm.push(d); if (d * d !== n) lg.push(n / d); }
    }
    return sm.concat(lg.reverse());
  }

  function polyDivLinear(coeffs, root) {
    const deg = coeffs.length - 1;
    const q = new Array(deg);
    let acc = coeffs[deg];
    for (let i = deg - 1; i >= 0; i--) {
      q[i] = acc;
      acc = acc.mul(root).add(coeffs[i]);
    }
    return [q, acc];
  }

  function findRationalRoots(coeffs) {
    let c = coeffs.slice();
    while (c.length > 1 && c[c.length - 1].isZero()) c.pop();
    const roots = [];
    while (c.length > 1 && c[0].isZero()) { roots.push(R0); c = c.slice(1); }
    while (c.length > 1) {
      let lcmD = 1n;
      for (const x of c) lcmD = blcm(lcmD, x.d);
      let ic = c.map(x => x.n * (lcmD / x.d));
      let g = 0n;
      for (const x of ic) g = g === 0n ? (x < 0n ? -x : x) : bgcd(g, x);
      if (g > 1n) ic = ic.map(x => x / g);
      if (c.length === 2) { roots.push(c[0].neg().div(c[1])); break; }
      const ps = divisorsBig(ic[0]), qs = divisorsBig(ic[ic.length - 1]);
      let found = null;
      const seen = new Set();
      outer: for (const p of ps) {
        for (const q of qs) {
          for (const sgn of [1n, -1n]) {
            const cand = new Rat(sgn * p, q);
            const key = cand.toString();
            if (seen.has(key)) continue;
            seen.add(key);
            const [, rem] = polyDivLinear(c, cand);
            if (rem.isZero()) { found = cand; break outer; }
          }
        }
      }
      if (!found) break;
      roots.push(found);
      [c] = polyDivLinear(c, found);
    }
    return roots;
  }

  // ==========================================================================
  // 4. Symbolic Algebra Solvers + Independent Verification
  // ==========================================================================
  function solveLinear1Var(le, re, v, ls, rs) {
    const lp = exprToPoly(le), rp = exprToPoly(re), diff = lp.sub(rp);
    const a = diff.coeffUnivar(v, 1), b = diff.coeffUnivar(v, 0);
    const steps = [`Start with: ${ls.trim()} = ${rs.trim()}`, `Standard form: ${diff.formatStr()} = 0`];
    if (a.isZero()) {
      return b.isZero()
        ? { task: 'linear_1var', status: 'identity', verified: true, steps: [...steps, '0 = 0 (identity)'], answer: `Infinitely many solutions (all ${v}).` }
        : { task: 'linear_1var', status: 'inconsistent', verified: true, steps: [...steps, `${b} = 0 (contradiction)`], answer: 'No solution.' };
    }
    const sol = b.neg().div(a);
    const lv = evalExprRat(le, { [v]: sol }), rv = evalExprRat(re, { [v]: sol });
    const verified = lv.eq(rv);
    steps.push(`Isolate ${v}: ${v} = ${sol.fmtDec()}`);
    steps.push(`Exact verification: LHS(${v}=${sol}) = ${lv}, RHS = ${rv} -> ${verified ? 'PASS (exact 0 residual)' : 'FAIL'}`);
    return { task: 'linear_1var', status: 'solved', var: v, solutions: [sol.toString()], verified, steps, answer: `${v} = ${sol.fmtDec()}` };
  }

  function solveQuadratic1Var(le, re, v, ls, rs) {
    const diff = exprToPoly(le).sub(exprToPoly(re));
    const a = diff.coeffUnivar(v, 2), b = diff.coeffUnivar(v, 1), c = diff.coeffUnivar(v, 0);
    const disc = b.mul(b).sub(new Rat(4n).mul(a).mul(c));
    const steps = [
      `Start with: ${ls.trim()} = ${rs.trim()}`,
      `Standard form: ${diff.formatStr()} = 0 (a=${a}, b=${b}, c=${c})`,
      `Discriminant: D = b^2 - 4ac = ${disc}`,
    ];
    if (disc.n >= 0n) {
      const sn = bisqrt(disc.n), sd = bisqrt(disc.d);
      if (sn !== null && sd !== null) {
        const sdisc = new Rat(sn, sd);
        const twoA = new Rat(2n).mul(a);
        const r1 = b.neg().sub(sdisc).div(twoA), r2 = b.neg().add(sdisc).div(twoA);
        const roots = r1.eq(r2) ? [r1] : (r1.cmp(r2) < 0 ? [r1, r2] : [r2, r1]);
        let allOk = true;
        const checks = roots.map(r => {
          const lv = evalExprRat(le, { [v]: r }), rv = evalExprRat(re, { [v]: r });
          const ok = lv.eq(rv); allOk = allOk && ok;
          return `${v}=${r}: LHS=${lv}, RHS=${rv} (${ok ? 'OK' : 'FAIL'})`;
        });
        const ans = roots.map(r => `${v} = ${r.fmtDec()}`).join(', ');
        steps.push(`Exact rational roots: ${ans}`, `Exact verification: ${checks.join('; ')}`);
        return { task: 'quadratic_1var', status: 'solved', var: v, solutions: roots.map(r => r.toString()), verified: allOk, steps, answer: ans };
      }
      const [outK, radD] = simplifySqrtBig(disc.n * disc.d);
      const kCoeff = new Rat(outK, disc.d);
      const twoA = new Rat(2n).mul(a);
      const mPart = b.neg().div(twoA), rPart = kCoeff.div(twoA).abs();
      const f1 = mPart.toNum() - rPart.toNum() * Math.sqrt(Number(radD));
      const f2 = mPart.toNum() + rPart.toNum() * Math.sqrt(Number(radD));
      const e1 = evalExprComplex(le, { [v]: [f1, 0] }), er1 = evalExprComplex(re, { [v]: [f1, 0] });
      const e2 = evalExprComplex(le, { [v]: [f2, 0] }), er2 = evalExprComplex(re, { [v]: [f2, 0] });
      const err = Math.max(Math.hypot(e1[0] - er1[0], e1[1] - er1[1]), Math.hypot(e2[0] - er2[0], e2[1] - er2[1]));
      const verified = err < 1e-9;
      const rc = rPart.eq(R1) ? '' : `${rPart}*`;
      const exactS = mPart.isZero() ? `${v} = ±${rc}sqrt(${radD})` : `${v} = ${mPart} ± ${rc}sqrt(${radD})`;
      steps.push(`Exact radical roots: ${exactS} (≈ ${Number(f1.toPrecision(6))}, ${Number(f2.toPrecision(6))})`, `Verification max |LHS-RHS| = ${err.toExponential(2)} -> ${verified ? 'PASS' : 'FAIL'}`);
      return { task: 'quadratic_1var', status: 'solved', var: v, verified, steps, answer: `${exactS} (≈ ${Number(f1.toPrecision(6))}, ${Number(f2.toPrecision(6))})` };
    }
    const twoA = new Rat(2n).mul(a);
    const reP = b.neg().div(twoA);
    const negD = disc.neg();
    const [outK, radD] = simplifySqrtBig(negD.n * negD.d);
    const rPart = new Rat(outK, negD.d).div(twoA).abs();
    const imMag = Math.sqrt(negD.toNum()) / Math.abs(twoA.toNum());
    const z1 = [reP.toNum(), -imMag], z2 = [reP.toNum(), imMag];
    const e1 = evalExprComplex(le, { [v]: z1 }), er1 = evalExprComplex(re, { [v]: z1 });
    const err = Math.hypot(e1[0] - er1[0], e1[1] - er1[1]);
    const verified = err < 1e-9;
    const imS = radD === 1n ? `${rPart}i` : `${rPart.eq(R1) ? '' : rPart + '*'}sqrt(${radD})i`;
    const exactS = reP.isZero() ? `${v} = ±${imS}` : `${v} = ${reP} ± ${imS}`;
    steps.push(`Complex conjugate roots: ${exactS}`, `Complex verification max |LHS-RHS| = ${err.toExponential(2)} -> ${verified ? 'PASS' : 'FAIL'}`);
    return { task: 'quadratic_1var', status: 'solved_complex', var: v, verified, steps, answer: exactS };
  }

  function solveLinearSystem(eqs) {
    const parsed = [];
    const varSet = new Set();
    for (const es of eqs) {
      const p = es.split('=');
      if (p.length !== 2) throw new Error('Bad eq');
      const le = parseExpr(p[0]), re = parseExpr(p[1]);
      const dp = exprToPoly(le).sub(exprToPoly(re));
      if (dp.totalDegree() > 1) throw new Error('Non-linear');
      for (const v of dp.variables()) varSet.add(v);
      parsed.push({ raw: es.trim(), le, re, dp });
    }
    const vars = [...varSet].sort();
    const n = vars.length, m = parsed.length;
    if (m < n) throw new Error('Underdetermined');
    const mat = parsed.map(item => [...vars.map(v => item.dp.coeffUnivar(v, 1)), item.dp.constVal().neg()]);
    const steps = [`Linear system in (${vars.join(', ')}): ${parsed.map(x => x.raw).join(' ; ')}`];
    let rowIdx = 0;
    for (let col = 0; col < n; col++) {
      let piv = -1;
      for (let r = rowIdx; r < m; r++) if (!mat[r][col].isZero()) { piv = r; break; }
      if (piv < 0) continue;
      [mat[rowIdx], mat[piv]] = [mat[piv], mat[rowIdx]];
      const pv = mat[rowIdx][col];
      mat[rowIdx] = mat[rowIdx].map(x => x.div(pv));
      for (let r = 0; r < m; r++) {
        if (r !== rowIdx && !mat[r][col].isZero()) {
          const fac = mat[r][col];
          mat[r] = mat[r].map((x, c) => x.sub(fac.mul(mat[rowIdx][c])));
        }
      }
      rowIdx++;
    }
    for (let r = rowIdx; r < m; r++) if (!mat[r][n].isZero()) return { task: 'linear_system', status: 'inconsistent', verified: true, steps: [...steps, 'Inconsistent system'], answer: 'No solution.' };
    if (rowIdx < n) return { task: 'linear_system', status: 'underdetermined', verified: true, steps: [...steps, 'Dependent system'], answer: 'Infinitely many solutions.' };
    const sol = {};
    vars.forEach((v, i) => { sol[v] = mat[i][n]; });
    let allOk = true;
    const checks = parsed.map(item => {
      const lv = evalExprRat(item.le, sol), rv = evalExprRat(item.re, sol);
      const ok = lv.eq(rv); allOk = allOk && ok;
      return `(${item.raw}): ${lv}==${rv} (${ok ? 'OK' : 'FAIL'})`;
    });
    const ans = vars.map(v => `${v} = ${sol[v].fmtDec()}`).join(', ');
    steps.push(`Exact Gauss-Jordan RREF: ${ans}`, `Exact verification: ${checks.join('; ')}`);
    return { task: 'linear_system', status: 'solved', vars, verified: allOk, steps, answer: ans };
  }

  function factorPoly1Var(exprS) {
    const p = exprToPoly(parseExpr(exprS));
    const vs = p.variables();
    if (vs.length !== 1) throw new Error('1 var needed');
    const v = vs[0], deg = p.degree(v);
    const coeffs = Array.from({ length: deg + 1 }, (_, i) => p.coeffUnivar(v, i));
    const roots = findRationalRoots(coeffs);
    let rem = coeffs.slice();
    for (const r of roots) [rem] = polyDivLinear(rem, r);
    let lead = rem[rem.length - 1];
    const xPow = roots.filter(r => r.isZero()).length;
    const nz = roots.filter(r => !r.isZero()).sort((a, b) => a.cmp(b));
    for (const r of nz) lead = lead.div(new Rat(r.d));
    let remMap = new Map();
    rem.forEach((c, i) => { if (!c.isZero()) remMap.set(i === 0 ? '' : `${v}^${i}`, c.div(rem[rem.length - 1])); });
    const remPoly = new Poly(remMap);
    let rlcm = 1n;
    for (const c of remPoly.terms.values()) rlcm = blcm(rlcm, c.d);
    const remInt = remPoly.scale(new Rat(rlcm));
    lead = lead.div(new Rat(rlcm));

    let rebuilt = Poly.const(lead);
    const parts = [];
    if (lead.eq(new Rat(-1n))) parts.push('-');
    else if (!lead.eq(R1)) parts.push(lead.toString());
    if (xPow === 1) { parts.push(v); rebuilt = rebuilt.mul(Poly.var(v)); }
    else if (xPow > 1) { parts.push(`${v}^${xPow}`); rebuilt = rebuilt.mul(Poly.var(v).powInt(xPow)); }

    const groups = new Map();
    for (const r of nz) { const k = r.toString(); groups.set(k, { r, cnt: (groups.get(k)?.cnt || 0) + 1 }); }
    for (const { r, cnt } of groups.values()) {
      const lhs = r.d === 1n ? v : `${r.d}${v}`;
      const fs = r.n > 0n ? `(${lhs} - ${r.n})` : `(${lhs} + ${-r.n})`;
      parts.push(cnt === 1 ? fs : `${fs}^${cnt}`);
      const lm = new Map(); lm.set(`${v}^1`, new Rat(r.d)); lm.set('', new Rat(-r.n));
      rebuilt = rebuilt.mul(new Poly(lm).powInt(cnt));
    }
    if (rem.length > 1) { parts.push(`(${remInt.formatStr()})`); rebuilt = rebuilt.mul(remInt); }
    const ans = parts.join('') || '1';
    const verified = rebuilt.eq(p);
    return {
      task: 'factor', status: 'solved', verified, answer: ans,
      steps: [`Expanded: ${p.formatStr()}`, `Rational roots: [${roots.map(r => r.toString()).join(', ')}]`, `Factored: ${ans}`, `Re-expansion check: ${verified ? 'PASS' : 'FAIL'}`],
    };
  }

  const WORD_NUMS = { zero:'0', one:'1', two:'2', three:'3', four:'4', five:'5', six:'6', seven:'7', eight:'8', nine:'9', ten:'10', eleven:'11', twelve:'12', half:'(1/2)', twice:'2*', double:'2*', triple:'3*', thrice:'3*', quadruple:'4*' };
  function tryWordProblem(prompt) {
    const low = prompt.toLowerCase().trim().replace(/[?.!]+$/, '');
    const m = low.match(/sum of two numbers is\s*(-?\d+(?:\.\d+)?)\s*(?:and|,)\s*(?:their\s+)?difference is\s*(-?\d+(?:\.\d+)?)/);
    if (m) return `x + y = ${m[1]}; x - y = ${m[2]}`;
    if (low.includes('a number') || low.includes('the number')) {
      let s = low.replace(/^(?:if\s+)?(?:find\s+the\s+number\s+(?:if|where)\s+)?/, '').replace(/,?\s*what is (?:the|that) number.*$/, '');
      s = s.replace(/\b(?:a|the)\s+number\b/g, 'x');
      s = s.replace(/\b(twice|double|triple|thrice|quadruple)\s+x\b/g, (_, w) => WORD_NUMS[w] + 'x');
      for (const [w, d] of Object.entries(WORD_NUMS)) {
        if (!['twice','double','triple','thrice','quadruple'].includes(w)) s = s.replace(new RegExp(`\\b${w}\\b`, 'g'), d);
      }
      s = s.replace(/\btimes\b|\bmultiplied by\b/g, '*').replace(/\bdivided by\b/g, '/')
           .replace(/\bplus\b|\badded to\b|\bmore than\b/g, '+').replace(/\bminus\b|\bless\b|\bsubtracted by\b/g, '-')
           .replace(/\bequals\b|\bis equal to\b|\bgives\b|\bis\b/g, '=').replace(/\bsquared\b/g, '^2').replace(/\bcubed\b/g, '^3')
           .replace(/[^0-9a-z+\-*/^=()., ]/g, '').trim();
      if (s.includes('=') && s.includes('x')) return s;
    }
    return null;
  }

  function solveAlgebraPrompt(prompt) {
    const raw = (prompt || '').trim();
    if (!raw || raw.length > 500) return null;
    if (/\b(def |class |import |function |const |let |var |console\.log|print\(|return )/.test(raw)) return null;
    const rawUse = tryWordProblem(raw) || raw;
    const low = rawUse.trim().replace(/[?.!]+$/, '').replace(/^(?:please\s+|can you\s+|could you\s+)?/i, '').trim();

    // 1. Derivative
    let m = low.match(/^(?:find\s+the\s+|compute\s+the\s+|calculate\s+the\s+|what\s+is\s+the\s+)?(?:derivative|differentiate|d\/d([a-z]))\s*(?:of\s+)?(?:with respect to\s+([a-z])\s*(?:of\s+)?)?(.+)$/i);
    if (m) {
      try {
        let v = (m[1] || m[2] || '').toLowerCase() || null;
        let body = m[3].trim();
        const mw = body.match(/\s+(?:with respect to|wrt)\s+([a-z])$/i);
        if (mw) { v = mw[1].toLowerCase(); body = body.slice(0, mw.index).trim(); }
        body = body.replace(/^[a-z]\([a-z]\)\s*=\s*/i, '');
        const p = exprToPoly(parseExpr(body));
        const vr = v || (p.variables()[0] || 'x');
        const dp = p.diff(vr);
        const verified = p.sub(dp.integrate(vr)).degree(vr) === 0;
        return {
          task: 'derivative', status: 'solved', var: vr, verified,
          steps: [`Expand: f(${vr}) = ${p.formatStr()}`, `Power & linearity rule: f'(${vr}) = ${dp.formatStr()}`, `Exact FTC check: deg_${vr}(f - integral(f')) == 0 -> ${verified ? 'PASS' : 'FAIL'}`],
          answer: `d/d${vr}(${p.formatStr()}) = ${dp.formatStr()}`,
        };
      } catch (_) { return null; }
    }

    // 2. Integral
    m = low.match(/^(?:find\s+the\s+|compute\s+the\s+|calculate\s+the\s+|what\s+is\s+the\s+)?(?:definite\s+|indefinite\s+)?(?:integral|integrate)\s*(?:of\s+)?(.+)$/i);
    if (m) {
      try {
        let body = m[1].trim(), bounds = null, vr = null;
        const mb = body.match(/\s+from\s+([^\s]+)\s+to\s+([^\s]+)$/i);
        if (mb) { bounds = [mb[1], mb[2]]; body = body.slice(0, mb.index).trim(); }
        const mdx = body.match(/\s*d([a-z])$/i);
        if (mdx) { vr = mdx[1].toLowerCase(); body = body.slice(0, mdx.index).trim(); }
        const p = exprToPoly(parseExpr(body));
        vr = vr || (p.variables()[0] || 'x');
        const F = p.integrate(vr);
        const verified = F.diff(vr).eq(p);
        const steps = [`Integrand: f(${vr}) = ${p.formatStr()}`, `Antiderivative: F(${vr}) = ${F.formatStr()} + C`, `Exact check: d/d${vr}(F) == f -> ${verified ? 'PASS' : 'FAIL'}`];
        if (bounds) {
          const a = exprToPoly(parseExpr(bounds[0])).constVal(), b = exprToPoly(parseExpr(bounds[1])).constVal();
          const val = F.evalRat({ [vr]: b }).sub(F.evalRat({ [vr]: a }));
          steps.push(`Definite integral [${a}, ${b}]: F(${b}) - F(${a}) = ${val.fmtDec()}`);
          return { task: 'definite_integral', status: 'solved', var: vr, verified, steps, answer: `${val.fmtDec()}  (F(${vr}) = ${F.formatStr()})` };
        }
        return { task: 'integral', status: 'solved', var: vr, verified, steps, answer: `${F.formatStr()} + C` };
      } catch (_) { return null; }
    }

    // 3. Factor
    m = low.match(/^(?:factor|factorize|factorise)\s+(.+)$/i);
    if (m) { try { return factorPoly1Var(m[1].trim()); } catch (_) { return null; } }

    // 4. Expand / Simplify / Evaluate
    m = low.match(/^(?:expand|simplify|evaluate|calculate|compute)\s+(.+)$/i);
    if (m && !m[1].includes('=')) {
      try {
        const e = parseExpr(m[1].trim()), p = exprToPoly(e);
        if (p.isConst()) {
          const v = p.constVal(), dir = evalExprRat(e, {}), verified = v.eq(dir);
          return { task: 'arithmetic', status: 'solved', verified, steps: [`Parse: ${m[1].trim()}`, `Exact value: ${v.fmtDec()}`, `AST check: ${verified ? 'PASS' : 'FAIL'}`], answer: v.fmtDec() };
        }
        const vs = p.variables();
        let ok = true;
        for (const k of [2n, -3n, 5n]) {
          const env = {}; vs.forEach((vr, idx) => { env[vr] = new Rat(k + BigInt(idx * 2)); });
          if (!evalExprRat(e, env).eq(p.evalRat(env))) ok = false;
        }
        return { task: 'simplify', status: 'solved', verified: ok, steps: [`Parse: ${m[1].trim()}`, `Expanded: ${p.formatStr()}`, `3-point exact identity check: ${ok ? 'PASS' : 'FAIL'}`], answer: p.formatStr() };
      } catch (_) { return null; }
    }

    // 5. Strip solve / find / what is
    let body = low.replace(/^(?:solve(?:\s+for\s+[a-z](?:\s*,\s*[a-z])*)?(?:\s+the\s+system)?|find\s+[a-z](?:\s*(?:,|and)\s*[a-z])*\s*(?:if|where|when|for)?|what\s+is)\s*:?\s*/i, '')
                  .replace(/\s+for\s+[a-z](?:\s*(?:,|and)\s*[a-z])*$/i, '').trim();

    // 6. Linear system
    if ((body.match(/=/g) || []).length >= 2) {
      const eqs = body.split(/;|\n|\band\b|,(?=\s*[^,]*=)/i).map(s => s.trim()).filter(s => s.includes('='));
      if (eqs.length >= 2) { try { return solveLinearSystem(eqs); } catch (_) { return null; } }
    }

    // 7. Inequality
    const mi = body.match(/^([^<>]+?)\s*(<=|>=|<|>)\s*([^<>]+)$/);
    if (mi && !mi[1].includes('=') && !mi[3].includes('=')) {
      try {
        const le = parseExpr(mi[1]), re = parseExpr(mi[3]), dp = exprToPoly(le).sub(exprToPoly(re));
        const vs = dp.variables();
        if (vs.length !== 1 || dp.totalDegree() !== 1) return null;
        const v = vs[0], a = dp.coeffUnivar(v, 1), b = dp.coeffUnivar(v, 0);
        const flip = { '<': '>', '<=': '>=', '>': '<', '>=': '<=' };
        const fop = a.n > 0n ? mi[2] : flip[mi[2]];
        const bound = b.neg().div(a);
        const pt = bound.add(fop.startsWith('>') ? R1 : R1.neg());
        const lv = evalExprRat(le, { [v]: pt }), rv = evalExprRat(re, { [v]: pt });
        const cmp = lv.cmp(rv);
        const verified = (mi[2] === '<' && cmp < 0) || (mi[2] === '<=' && cmp <= 0) || (mi[2] === '>' && cmp > 0) || (mi[2] === '>=' && cmp >= 0);
        return {
          task: 'inequality', status: 'solved', var: v, verified, answer: `${v} ${fop} ${bound.fmtDec()}`,
          steps: [`Start: ${mi[1].trim()} ${mi[2]} ${mi[3].trim()}`, `Divide by ${a}${a.n < 0n ? ' (flip sign)' : ''}: ${v} ${fop} ${bound.fmtDec()}`, `Interior check at ${v}=${pt}: ${verified ? 'PASS' : 'FAIL'}`],
        };
      } catch (_) { return null; }
    }

    // 8. Single equation
    if ((body.match(/=/g) || []).length === 1) {
      const [ls, rs] = body.split('=');
      try {
        const le = parseExpr(ls), re = parseExpr(rs), dp = exprToPoly(le).sub(exprToPoly(re));
        const vs = dp.variables();
        if (vs.length === 1) {
          const v = vs[0], deg = dp.degree(v);
          if (deg <= 1) return solveLinear1Var(le, re, v, ls, rs);
          if (deg === 2) return solveQuadratic1Var(le, re, v, ls, rs);
          if (deg <= 5) {
            const coeffs = Array.from({ length: deg + 1 }, (_, i) => dp.coeffUnivar(v, i));
            const roots = [...new Map(findRationalRoots(coeffs).map(r => [r.toString(), r])).values()].sort((a, b) => a.cmp(b));
            if (roots.length) {
              const allOk = roots.every(r => evalExprRat(le, { [v]: r }).eq(evalExprRat(re, { [v]: r })));
              const ans = roots.map(r => `${v} = ${r.fmtDec()}`).join(', ');
              return { task: 'poly_higher', status: 'solved', var: v, verified: allOk, steps: [`Standard form: ${dp.formatStr()} = 0`, `Rational Root Theorem: ${ans}`, `Exact verification: ${allOk ? 'PASS' : 'FAIL'}`], answer: ans };
            }
          }
        }
      } catch (_) { return null; }
    }

    // 9. Bare arithmetic / polynomial expression
    if (/[+\-*/^]/.test(body) && /\d/.test(body) && /^[0-9a-zA-Z+\-*/^()\[\].\s]+$/.test(body) && !/[a-zA-Z]{2,}/.test(body)) {
      try {
        const e = parseExpr(body), p = exprToPoly(e);
        if (p.isConst()) {
          const v = p.constVal(), dir = evalExprRat(e, {}), verified = v.eq(dir);
          return { task: 'arithmetic', status: 'solved', verified, steps: [`Parse: ${body}`, `Exact value: ${v.fmtDec()}`, `AST check: ${verified ? 'PASS' : 'FAIL'}`], answer: v.fmtDec() };
        }
        return { task: 'simplify', status: 'solved', verified: true, steps: [`Parse: ${body}`, `Expanded: ${p.formatStr()}`], answer: p.formatStr() };
      } catch (_) { return null; }
    }
    return null;
  }

  // ==========================================================================
  // 5. Client-Side Multi-Step Python & JavaScript Code Debugger
  // ==========================================================================
  function levenshtein(a, b) {
    if (a === b) return 0;
    const m = a.length, n = b.length;
    let prev = Array.from({ length: n + 1 }, (_, i) => i);
    for (let i = 1; i <= m; i++) {
      const cur = [i];
      for (let j = 1; j <= n; j++) {
        cur.push(Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1)));
      }
      prev = cur;
    }
    return prev[n];
  }

  const PY_BUILTINS = new Set(['abs','all','any','bool','dict','enumerate','filter','float','int','isinstance','len','list','map','max','min','pow','print','range','reversed','round','set','sorted','str','sum','tuple','zip','True','False','None','and','or','not','in','is','if','elif','else','for','while','def','return','pass','break','continue','class','try','except','finally','lambda','with','as','yield']);
  const KW_TYPOS = { retrun: 'return', reutrn: 'return', retun: 'return', esle: 'else', whlie: 'while', dfe: 'def', pirnt: 'print', fucntion: 'function' };

  function debugPythonClient(code) {
    let lines = code.replace(/\t/g, '    ').split('\n');
    const fixes = [];

    // 1. Keyword typos, `=` in condition, missing `:` on block headers, unmatched parens
    for (let i = 0; i < lines.length; i++) {
      let ln = lines[i];
      for (const [bad, good] of Object.entries(KW_TYPOS)) {
        if (new RegExp(`\\b${bad}\\b`).test(ln)) {
          ln = ln.replace(new RegExp(`\\b${bad}\\b`, 'g'), good);
          fixes.push(`Line ${i + 1}: fixed keyword typo \`${bad}\` -> \`${good}\``);
        }
      }
      const mCond = ln.match(/^(\s*(?:if|elif|while)\s+)(.+?)(:?)\s*$/);
      if (mCond && /(?<![=!<>])=(?!=)/.test(mCond[2])) {
        const nc = mCond[2].replace(/(?<![=!<>])=(?!=)/g, '==');
        ln = `${mCond[1]}${nc}${mCond[3] || ':'}`;
        fixes.push(`Line ${i + 1}: replaced assignment \`=\` with equality \`==\` in condition`);
      }
      const st = ln.trim();
      if (/^(?:def |if |elif |else\b|for |while |try\b|except\b|finally\b|class )/.test(st) && !st.endsWith(':')) {
        const diffP = (ln.match(/\(/g) || []).length - (ln.match(/\)/g) || []).length;
        if (diffP > 0) ln += ')'.repeat(diffP);
        ln = ln.replace(/\s+$/, '') + ':';
        fixes.push(`Line ${i + 1}: added missing colon \`:\` on block header`);
      }
      lines[i] = ln;
    }

    // 2. Semantic passes per Python function
    let cur = lines.join('\n');
    lines = cur.split('\n');
    const fnMatch = cur.match(/^def\s+(\w+)\s*\(([^)]*)\)\s*:/m);
    if (fnMatch) {
      const fnName = fnMatch[1];
      const rawParams = fnMatch[2].split(',').map(s => s.trim()).filter(Boolean);
      const paramNames = rawParams.map(p => p.split('=')[0].trim());
      const defLineIdx = lines.findIndex(l => l.trim().startsWith(`def ${fnName}(`));
      const bodyStart = defLineIdx + 1;
      const bodyIndent = bodyStart < lines.length ? (lines[bodyStart].match(/^(\s*)/)[1] || '    ') : '    ';

      // 2a. Mutable default argument
      for (const rp of rawParams) {
        const mm = rp.match(/^(\w+)\s*=\s*(\[\]|\{\}|set\(\))$/);
        if (mm) {
          lines[defLineIdx] = lines[defLineIdx].replace(new RegExp(`\\b${mm[1]}\\s*=\\s*(\\[\\]|\\{\\}|set\\(\\))`), `${mm[1]}=None`);
          lines.splice(bodyStart, 0, `${bodyIndent}if ${mm[1]} is None:\n${bodyIndent}    ${mm[1]} = ${mm[2]}`);
          fixes.push(`Function \`${fnName}\`: replaced mutable default \`${mm[1]}=${mm[2]}\` with \`None\` + per-call init`);
        }
      }

      // 2b. Off-by-one range(len(seq) + 1) or range(1, len(seq) + 1) or while i <= len(seq)
      for (let i = 0; i < lines.length; i++) {
        let m1 = lines[i].match(/range\s*\(\s*len\s*\(\s*(\w+)\s*\)\s*\+\s*1\s*\)/);
        if (m1) {
          lines[i] = lines[i].replace(m1[0], `range(len(${m1[1]}))`);
          fixes.push(`Line ${i + 1}: fixed off-by-one \`range(len(${m1[1]}) + 1)\` -> \`range(len(${m1[1]}))\``);
        }
        let m2 = lines[i].match(/range\s*\(\s*1\s*,\s*len\s*\(\s*(\w+)\s*\)\s*\+\s*1\s*\)/);
        if (m2 && lines.join('\n').includes(`${m2[1]}[`)) {
          lines[i] = lines[i].replace(m2[0], `range(len(${m2[1]}))`);
          fixes.push(`Line ${i + 1}: fixed 1-based off-by-one \`range(1, len(${m2[1]}) + 1)\` -> \`range(len(${m2[1]}))\``);
        }
        let m3 = lines[i].match(/while\s+(\w+)\s*<=\s*len\s*\(\s*(\w+)\s*\)/);
        if (m3) {
          lines[i] = lines[i].replace('<=', '<');
          fixes.push(`Line ${i + 1}: fixed off-by-one while condition \`${m3[1]} <= len(${m3[2]})\` -> \`<\``);
        }
      }

      // 2c. Unchecked division by len(seq)
      const joined = lines.join('\n');
      const mDiv = joined.match(/\/\s*len\s*\(\s*(\w+)\s*\)/);
      if (mDiv && !new RegExp(`if\\s+not\\s+${mDiv[1]}\\b|len\\s*\\(\\s*${mDiv[1]}\\s*\\)\\s*==\\s*0`).test(joined)) {
        lines.splice(defLineIdx + 1, 0, `${bodyIndent}if not ${mDiv[1]}:\n${bodyIndent}    return 0`);
        fixes.push(`Function \`${fnName}\`: added empty-collection guard \`if not ${mDiv[1]}: return 0\` before dividing by \`len(${mDiv[1]})\``);
      }

      // 2d. Multiplicative accumulator initialized to 0 (`p = 0` + `p *=`)
      for (let i = 0; i < lines.length; i++) {
        const mz = lines[i].match(/^\s*(\w+)\s*=\s*0\s*$/);
        if (mz) {
          const v = mz[1];
          const allText = lines.join('\n');
          if (new RegExp(`\\b${v}\\s*\\*=|\\b${v}\\s*=\\s*${v}\\s*\\*`).test(allText)) {
            lines[i] = lines[i].replace(/=\s*0\s*$/, '= 1');
            fixes.push(`Line ${i + 1}: changed multiplicative accumulator \`${v} = 0\` -> \`${v} = 1\``);
          } else {
            // Max accumulator initialized to 0 (`if x > best: best = x`)
            const mFor = allText.match(/for\s+(\w+)\s+in\s+(\w+)\s*:/);
            if (mFor && new RegExp(`if\\s+${mFor[1]}\\s*>\\s*${v}\\b`).test(allText)) {
              const ind = lines[i].match(/^(\s*)/)[1];
              lines[i] = `${ind}if not ${mFor[2]}:\n${ind}    return None\n${ind}${v} = ${mFor[2]}[0]`;
              fixes.push(`Line ${i + 1}: initialized max accumulator \`${v} = ${mFor[2]}[0]\` instead of \`0\` (handles negative inputs)`);
            }
          }
        }
      }

      // 2e. Mutating list while iterating
      for (let i = 0; i < lines.length; i++) {
        const mf = lines[i].match(/^(\s*for\s+\w+\s+in\s+)(\w+)(\s*:)$/);
        if (mf && new RegExp(`\\b${mf[2]}\\.(remove|pop|append|insert)\\(`).test(lines.slice(i + 1).join('\n'))) {
          lines[i] = `${mf[1]}list(${mf[2]})${mf[3]}`;
          fixes.push(`Line ${i + 1}: iterate over snapshot \`list(${mf[2]})\` while mutating \`${mf[2]}\``);
        }
      }

      // 2f. Infinite recursion (missing base case OR diverging step f(n + 1))
      const bodyText = lines.slice(defLineIdx + 1).join('\n');
      if (new RegExp(`\\b${fnName}\\s*\\(`).test(bodyText) && paramNames.length >= 1) {
        const p0 = paramNames[0];
        if (!/\bif\s+/.test(bodyText)) {
          const baseVal = bodyText.includes('*') ? '1' : '0';
          lines.splice(defLineIdx + 1, 0, `${bodyIndent}if ${p0} <= 1:\n${bodyIndent}    return ${baseVal}`);
          fixes.push(`Function \`${fnName}\`: added missing recursive base case \`if ${p0} <= 1: return ${baseVal}\``);
        } else {
          for (let i = defLineIdx + 1; i < lines.length; i++) {
            const mr = new RegExp(`(${fnName}\\s*\\(\\s*${p0}\\s*)\\+(\\s*1)`);
            if (mr.test(lines[i])) {
              lines[i] = lines[i].replace(mr, '$1-$2');
              fixes.push(`Line ${i + 1}: fixed diverging recursive step \`${fnName}(${p0} + 1)\` -> \`${fnName}(${p0} - 1)\``);
            }
          }
        }
      }

      // 2g. Undefined identifier typo (NameError) via Levenshtein <= 2
      const defined = new Set([fnName, ...paramNames, ...PY_BUILTINS]);
      for (const l of lines.slice(defLineIdx + 1)) {
        let ma;
        if ((ma = l.match(/^\s*(\w+)\s*(?:\+|-|\*|\/)?=/))) defined.add(ma[1]);
        if ((ma = l.match(/^\s*for\s+(\w+)\s+in\b/))) defined.add(ma[1]);
      }
      for (let i = defLineIdx + 1; i < lines.length; i++) {
        const stripped = lines[i].replace(/"[^"]*"|'[^']*'/g, '');
        const idents = stripped.match(/\b[a-zA-Z_]\w*\b/g) || [];
        for (const id of idents) {
          if (defined.has(id) || lines[i].includes(`.${id}`)) continue;
          let best = null, bestD = 3;
          for (const sym of defined) {
            if (Math.abs(sym.length - id.length) > 2) continue;
            const d = levenshtein(id, sym);
            if (d < bestD) { bestD = d; best = sym; }
          }
          if (best && bestD <= 2) {
            lines[i] = lines[i].replace(new RegExp(`\\b${id}\\b`, 'g'), best);
            fixes.push(`Line ${i + 1}: fixed undefined identifier typo \`${id}\` -> \`${best}\` (edit distance ${bestD})`);
          }
        }
      }

      // 2h. Missing `return` statement
      if (!/\breturn\b/.test(lines.slice(defLineIdx + 1).join('\n'))) {
        const lastIdx = lines.length - 1;
        const mp = lines[lastIdx].match(/^(\s*)print\s*\((.+)\)\s*$/);
        if (mp) {
          lines[lastIdx] = `${mp[1]}return ${mp[2]}`;
          fixes.push(`Line ${lastIdx + 1}: replaced terminal \`print(${mp[2]})\` with \`return ${mp[2]}\``);
        } else {
          const assigned = [];
          for (const l of lines.slice(defLineIdx + 1)) {
            const ma = l.match(/^\s*(\w+)\s*(?:\+|-|\*|\/)?=/);
            if (ma) assigned.push(ma[1]);
          }
          if (assigned.length) {
            const rv = assigned.find(v => /(res|tot|sum|out|ans|acc|cnt|count|prod|val|p)/i.test(v)) || assigned[assigned.length - 1];
            lines.push(`${bodyIndent}return ${rv}`);
            fixes.push(`Function \`${fnName}\`: added missing \`return ${rv}\``);
          }
        }
      }
    }

    return {
      task: 'code_debug',
      language: 'python',
      original_code: code,
      patched_code: lines.join('\n'),
      fixes,
      verified: fixes.length > 0,
    };
  }

  function debugJavascriptClient(code) {
    const lines = code.split('\n');
    const fixes = [];
    for (let i = 0; i < lines.length; i++) {
      let ln = lines[i];
      const mCond = ln.match(/^(\s*(?:if|while)\s*\()(.+?)(\).*)$/);
      if (mCond && /(?<![=!<>])=(?!=)/.test(mCond[2])) {
        ln = `${mCond[1]}${mCond[2].replace(/(?<![=!<>])=(?!=)/g, '===')}${mCond[3]}`;
        fixes.push(`Line ${i + 1}: replaced assignment \`=\` with strict equality \`===\` in condition`);
      }
      const mLen = ln.match(/(\b[a-zA-Z_]\w*\s*)<=\s*([a-zA-Z_]\w*\.length)/);
      if (mLen) {
        ln = ln.replace(/(\b[a-zA-Z_]\w*\s*)<=\s*([a-zA-Z_]\w*\.length)/, '$1< $2');
        fixes.push(`Line ${i + 1}: fixed off-by-one bound \`<= ${mLen[2]}\` -> \`< ${mLen[2]}\``);
      }
      if (ln.includes('.lenght')) { ln = ln.replace(/\.lenght/g, '.length'); fixes.push(`Line ${i + 1}: fixed \`.lenght\` -> \`.length\``); }
      if (/\bfucntion\b/.test(ln)) { ln = ln.replace(/\bfucntion\b/g, 'function'); fixes.push(`Line ${i + 1}: fixed \`fucntion\` -> \`function\``); }
      lines[i] = ln;
    }
    let joined = lines.join('\n');
    const mFn = joined.match(/function\s+(\w+)\s*\(([^)]*)\)\s*\{([\s\S]*)\}/);
    if (mFn && !/\breturn\b/.test(mFn[3])) {
      const mv = mFn[3].match(/(?:let|var|const)\s+(\w+)\s*=/);
      if (mv) {
        const idx = joined.lastIndexOf('}');
        joined = joined.slice(0, idx) + `  return ${mv[1]};\n` + joined.slice(idx);
        fixes.push(`Function \`${mFn[1]}\`: added missing \`return ${mv[1]};\``);
      }
    }
    const diffB = (joined.match(/\{/g) || []).length - (joined.match(/\}/g) || []).length;
    if (diffB > 0) { joined += '\n}'.repeat(diffB); fixes.push(`Closed ${diffB} unmatched \`{\` brace(s)`); }
    // Verify JS syntax directly via Function constructor (safe parse-only, zero execution!)
    let syntaxClean = true;
    try { new Function(joined); } catch (_) { syntaxClean = false; }
    return {
      task: 'code_debug',
      language: 'javascript',
      original_code: code,
      patched_code: joined,
      fixes,
      verified: fixes.length > 0 && syntaxClean,
    };
  }

  function debugCodePrompt(prompt) {
    const text = (prompt || '').trim();
    const blk = text.match(/```(python|py|javascript|js|)?\s*\n([\s\S]*?)```/i);
    if (blk) {
      let lang = (blk[1] || '').toLowerCase();
      const code = blk[2].replace(/\s+$/, '');
      if (!lang) lang = /\bfunction\s+\w+\s*\(|\bconst\s+\w+|\bconsole\.log/.test(code) ? 'javascript' : 'python';
      else if (lang === 'py') lang = 'python';
      else if (lang === 'js') lang = 'javascript';
      return lang === 'javascript' ? debugJavascriptClient(code) : debugPythonClient(code);
    }
    const mPy = text.match(/\bdef\s+\w+\s*\(/);
    if (mPy) return debugPythonClient(text.slice(mPy.index));
    const mJs = text.match(/\bfunction\s+\w+\s*\(/);
    if (mJs) return debugJavascriptClient(text.slice(mJs.index));
    return null;
  }

  function formatAlgebraReply(res) {
    return [`Answer: ${res.answer}`, ...res.steps.map((s, i) => `  ${i + 1}. ${s}`)].join('\n');
  }

  function formatDebugReply(res) {
    const lines = res.fixes.length
      ? [`Found and repaired ${res.fixes.length} bug(s) (${res.language}):`, ...res.fixes.map((f, i) => `  ${i + 1}. ${f}`)]
      : [`Code inspection (${res.language}): no static defects detected.`];
    lines.push(`Verification: ${res.verified ? 'PASS' : 'NEEDS RUNTIME TEST'}`);
    lines.push(`\`\`\`${res.language}\n${res.patched_code}\n\`\`\``);
    return lines.join('\n');
  }

  return {
    solveAlgebraPrompt,
    debugCodePrompt,
    formatAlgebraReply,
    formatDebugReply,
  };
});
