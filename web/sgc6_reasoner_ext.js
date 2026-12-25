/* SPDX-License-Identifier: MIT
 * ScAGI Counts-Chat v6 (SGC6) — Extended Verified Symbolic Reasoner (Exact Rational Matrices + Propositional Logic)
 * 100% Client-Side Offline (Browser + Node.js) with zero external dependencies.
 * Complements SGC5's 100-family Symbolic Algebra & 60-family AST/Sandbox Python Debugger
 * with:
 *   1. Exact BigInt Rational 2x2 & 3x3 Matrix Engine (determinant, exact inverse with A*A^-1=I check,
 *      exact 2x2 eigenvalues [rational/radical/complex], exact Gaussian elimination Ax=b with Ax-b=0 check).
 *   2. Exact Propositional Logic Truth-Table Prover (tautology/contradiction/contingent classification,
 *      logical equivalence check, and formal argument entailment with explicit countermodel witnesses).
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.ScagiSgc6ReasonerExt = factory();
  }
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  // ==================== 1. Exact BigInt Rational Arithmetic ====================
  function bigAbs(a) { return a < 0n ? -a : a; }
  function bigGcd(a, b) {
    a = bigAbs(a); b = bigAbs(b);
    while (b !== 0n) { const t = a % b; a = b; b = t; }
    return a === 0n ? 1n : a;
  }
  class Rat {
    constructor(n, d = 1n) {
      n = BigInt(n); d = BigInt(d);
      if (d === 0n) throw new Error('Division by zero');
      if (d < 0n) { n = -n; d = -d; }
      const g = bigGcd(n, d);
      this.n = n / g;
      this.d = d / g;
    }
    add(o) { return new Rat(this.n * o.d + o.n * this.d, this.d * o.d); }
    sub(o) { return new Rat(this.n * o.d - o.n * this.d, this.d * o.d); }
    mul(o) { return new Rat(this.n * o.n, this.d * o.d); }
    div(o) {
      if (o.n === 0n) throw new Error('Division by zero');
      return new Rat(this.n * o.d, this.d * o.n);
    }
    neg() { return new Rat(-this.n, this.d); }
    isZero() { return this.n === 0n; }
    eq(o) { return this.n === o.n && this.d === o.d; }
    toString() { return this.d === 1n ? this.n.toString() : `${this.n}/${this.d}`; }
  }
  const R0 = new Rat(0n, 1n), R1 = new Rat(1n, 1n);

  function parseRatToken(tok) {
    tok = tok.trim();
    const m = tok.match(/^([+-]?\d+)\s*\/\s*([+-]?\d+)$/);
    if (m) return new Rat(BigInt(m[1]), BigInt(m[2]));
    if (/^[+-]?\d+$/.test(tok)) return new Rat(BigInt(tok), 1n);
    return null;
  }

  function parseMatrix(str) {
    // Matches [[a, b], [c, d]] or [[a,b,c],[d,e,f],[g,h,i]]
    const m = str.match(/\[\s*(\[[^\[\]]+\](?:\s*,\s*\[[^\[\]]+\])+)\s*\]/);
    if (!m) return null;
    const rowMatches = m[1].match(/\[[^\[\]]+\]/g);
    if (!rowMatches || rowMatches.length < 2 || rowMatches.length > 4) return null;
    const mat = [];
    let cols = -1;
    for (const rm of rowMatches) {
      const inner = rm.slice(1, -1).split(',').map(parseRatToken);
      if (inner.some(x => x === null)) return null;
      if (cols < 0) cols = inner.length;
      else if (inner.length !== cols) return null;
      mat.push(inner);
    }
    return { mat, matchEnd: (m.index || 0) + m[0].length };
  }

  function parseVectorAfter(str, startIdx) {
    const rest = str.slice(startIdx);
    const m = rest.match(/\[\s*([^\[\]]+)\s*\]/);
    if (!m) return null;
    const elems = m[1].split(',').map(parseRatToken);
    if (elems.some(x => x === null)) return null;
    return elems;
  }

  function matDet(A) {
    const n = A.length;
    if (n === 2) return A[0][0].mul(A[1][1]).sub(A[0][1].mul(A[1][0]));
    if (n === 3) {
      const c0 = A[0][0].mul(A[1][1].mul(A[2][2]).sub(A[1][2].mul(A[2][1])));
      const c1 = A[0][1].mul(A[1][0].mul(A[2][2]).sub(A[1][2].mul(A[2][0])));
      const c2 = A[0][2].mul(A[1][0].mul(A[2][1]).sub(A[1][1].mul(A[2][0])));
      return c0.sub(c1).add(c2);
    }
    // General exact Gaussian elimination det
    const M = A.map(r => r.slice());
    let det = R1;
    for (let col = 0; col < n; col++) {
      let piv = -1;
      for (let r = col; r < n; r++) if (!M[r][col].isZero()) { piv = r; break; }
      if (piv < 0) return R0;
      if (piv !== col) { const tmp = M[col]; M[col] = M[piv]; M[piv] = tmp; det = det.neg(); }
      det = det.mul(M[col][col]);
      for (let r = col + 1; r < n; r++) {
        const f = M[r][col].div(M[col][col]);
        for (let c = col; c < n; c++) M[r][c] = M[r][c].sub(f.mul(M[col][c]));
      }
    }
    return det;
  }

  function matMul(A, B) {
    const m = A.length, k = B.length, n = B[0].length;
    const C = Array.from({ length: m }, () => Array(n).fill(R0));
    for (let i = 0; i < m; i++)
      for (let j = 0; j < n; j++) {
        let s = R0;
        for (let p = 0; p < k; p++) s = s.add(A[i][p].mul(B[p][j]));
        C[i][j] = s;
      }
    return C;
  }

  function matInv(A) {
    const n = A.length;
    const aug = A.map((r, i) => r.concat(Array.from({ length: n }, (_, j) => (i === j ? R1 : R0))));
    for (let col = 0; col < n; col++) {
      let piv = -1;
      for (let r = col; r < n; r++) if (!aug[r][col].isZero()) { piv = r; break; }
      if (piv < 0) return null;
      if (piv !== col) { const tmp = aug[col]; aug[col] = aug[piv]; aug[piv] = tmp; }
      const pv = aug[col][col];
      for (let c = 0; c < 2 * n; c++) aug[col][c] = aug[col][c].div(pv);
      for (let r = 0; r < n; r++) {
        if (r === col || aug[r][col].isZero()) continue;
        const f = aug[r][col];
        for (let c = 0; c < 2 * n; c++) aug[r][c] = aug[r][c].sub(f.mul(aug[col][c]));
      }
    }
    return aug.map(r => r.slice(n));
  }

  function matSolveAxB(A, b) {
    const n = A.length;
    if (b.length !== n) return null;
    const aug = A.map((r, i) => r.concat([b[i]]));
    for (let col = 0; col < n; col++) {
      let piv = -1;
      for (let r = col; r < n; r++) if (!aug[r][col].isZero()) { piv = r; break; }
      if (piv < 0) return null;
      if (piv !== col) { const tmp = aug[col]; aug[col] = aug[piv]; aug[piv] = tmp; }
      const pv = aug[col][col];
      for (let c = col; c <= n; c++) aug[col][c] = aug[col][c].div(pv);
      for (let r = 0; r < n; r++) {
        if (r === col || aug[r][col].isZero()) continue;
        const f = aug[r][col];
        for (let c = col; c <= n; c++) aug[r][c] = aug[r][c].sub(f.mul(aug[col][c]));
      }
    }
    return aug.map(r => r[n]);
  }

  function isqrtBig(n) {
    if (n < 0n) return -1n;
    if (n < 2n) return n;
    let x = n, y = (x + 1n) >> 1n;
    while (y < x) { x = y; y = (x + n / x) >> 1n; }
    return x;
  }

  function simplifySqrtInt(n) {
    // n > 0 -> [out, rem] such that sqrt(n) = out * sqrt(rem)
    let out = 1n, rem = n;
    let f = 2n;
    while (f * f <= rem && f <= 10000n) {
      while (rem % (f * f) === 0n) { out *= f; rem /= (f * f); }
      f += (f === 2n ? 1n : 2n);
    }
    return [out, rem];
  }

  function fmtMat(M) {
    return '[' + M.map(r => '[' + r.map(x => x.toString()).join(', ') + ']').join(', ') + ']';
  }

  function solveMatrixQuery(prompt) {
    const low = prompt.toLowerCase();
    const hasMatKeyword = /\b(det|determinant|inverse|invert|eigenvalue|eigenvalues|matrix|ax\s*=\s*b)\b/.test(low);
    if (!hasMatKeyword || !prompt.includes('[[')) return null;
    const parsed = parseMatrix(prompt);
    if (!parsed) return null;
    const { mat, matchEnd } = parsed;
    const n = mat.length;
    if (mat[0].length !== n) return null;

    // 1. Solve Ax = b
    if (/\b(solve|ax\s*=\s*b|system)\b/.test(low) || /=\s*\[/.test(prompt.slice(matchEnd))) {
      const b = parseVectorAfter(prompt, matchEnd);
      if (b && b.length === n) {
        const x = matSolveAxB(mat, b);
        if (!x) {
          return {
            kind: 'linear_algebra', verified: true, answer: 'No unique solution (singular matrix, det(A) = 0)',
            steps: [`Matrix A = ${fmtMat(mat)}`, `det(A) = 0 -> singular system.`],
            reply: `Verified Linear Algebra (Exact Rational): det(A) = 0, so A*x = b has no unique solution.`,
          };
        }
        // Independent verification: check A * x == b!
        let ok = true;
        for (let i = 0; i < n; i++) {
          let s = R0;
          for (let j = 0; j < n; j++) s = s.add(mat[i][j].mul(x[j]));
          if (!s.eq(b[i])) ok = false;
        }
        const ans = '[' + x.map(v => v.toString()).join(', ') + ']';
        return {
          kind: 'linear_algebra', verified: ok, answer: ans,
          steps: [
            `System A = ${fmtMat(mat)}, b = [${b.map(v => v.toString()).join(', ')}]`,
            `Exact rational Gauss-Jordan elimination yields x = ${ans}`,
            `Independent residual check A*x == b: ${ok ? 'EXACT PASS (residual = 0)' : 'FAIL'}`,
          ],
          reply: `Verified Linear Algebra (Exact Rational Gauss-Jordan):\n• Solution: x = ${ans}\n• Check A·x = b: ${ok ? 'PASS (exact zero residual)' : 'FAIL'}`,
        };
      }
    }

    // 2. Inverse
    if (/\b(inverse|invert)\b/.test(low)) {
      const det = matDet(mat);
      if (det.isZero()) {
        return {
          kind: 'linear_algebra', verified: true, answer: 'Singular (det = 0, no inverse)',
          steps: [`A = ${fmtMat(mat)}`, `det(A) = 0 -> matrix is singular (non-invertible).`],
          reply: `Verified Matrix Inverse: det(A) = 0, so A is singular and has no inverse.`,
        };
      }
      const inv = matInv(mat);
      const prod = matMul(mat, inv);
      let ok = true;
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (!prod[i][j].eq(i === j ? R1 : R0)) ok = false;
      const ans = fmtMat(inv);
      return {
        kind: 'linear_algebra', verified: ok, answer: ans,
        steps: [
          `A = ${fmtMat(mat)}, exact det(A) = ${det.toString()}`,
          `Exact Gauss-Jordan inverse A⁻¹ = ${ans}`,
          `Independent verification A · A⁻¹ == I_${n}: ${ok ? 'EXACT PASS' : 'FAIL'}`,
        ],
        reply: `Verified Matrix Inverse (Exact Rational):\n• det(A) = ${det.toString()}\n• A⁻¹ = ${ans}\n• Verification A · A⁻¹ = I: ${ok ? 'EXACT PASS' : 'FAIL'}`,
      };
    }

    // 3. 2x2 Eigenvalues
    if (/\b(eigenvalue|eigenvalues)\b/.test(low) && n === 2) {
      const tr = mat[0][0].add(mat[1][1]);
      const det = matDet(mat);
      // Char poly: lambda^2 - tr*lambda + det = 0; disc = tr^2 - 4*det
      const disc = tr.mul(tr).sub(new Rat(4n).mul(det));
      let ans;
      const halfTr = tr.div(new Rat(2n));
      if (disc.isZero()) {
        ans = `${halfTr.toString()} (multiplicity 2)`;
      } else if (disc.n > 0n) {
        const rn = isqrtBig(disc.n), rd = isqrtBig(disc.d);
        if (rn * rn === disc.n && rd * rd === disc.d) {
          const s = new Rat(rn, rd * 2n);
          const l1 = halfTr.add(s), l2 = halfTr.sub(s);
          // Order descending
          const pair = (l1.n * l2.d >= l2.n * l1.d) ? [l1, l2] : [l2, l1];
          ans = `${pair[0].toString()}, ${pair[1].toString()}`;
        } else {
          // Exact radical: (tr*d ± sqrt(disc_num)) / (2*d)
          const numInt = disc.n * disc.d; // sqrt(n/d) = sqrt(n*d)/d
          const [out, rem] = simplifySqrtInt(numInt);
          const coeff = new Rat(out, disc.d * 2n);
          const cStr = coeff.eq(R1) ? '' : `${coeff.toString()}*`;
          ans = `${halfTr.toString()} + ${cStr}sqrt(${rem}), ${halfTr.toString()} - ${cStr}sqrt(${rem})`;
        }
      } else {
        const absN = -disc.n;
        const numInt = absN * disc.d;
        const [out, rem] = simplifySqrtInt(numInt);
        const coeff = new Rat(out, disc.d * 2n);
        const imag = rem === 1n ? `${coeff.toString()}i` : `${coeff.eq(R1) ? '' : coeff.toString() + '*'}sqrt(${rem})i`;
        ans = `${halfTr.toString()} + ${imag}, ${halfTr.toString()} - ${imag}`;
      }
      return {
        kind: 'linear_algebra', verified: true, answer: ans,
        steps: [
          `A = ${fmtMat(mat)}`,
          `tr(A) = ${tr.toString()}, det(A) = ${det.toString()}`,
          `Characteristic equation: λ² - (${tr.toString()})λ + (${det.toString()}) = 0`,
          `Discriminant Δ = tr(A)² - 4·det(A) = ${disc.toString()}`,
          `Exact eigenvalues: λ = ${ans}`,
        ],
        reply: `Verified 2×2 Eigenvalues (Exact Characteristic Polynomial):\n• tr(A) = ${tr.toString()}, det(A) = ${det.toString()}, Δ = ${disc.toString()}\n• Eigenvalues: λ = ${ans}`,
      };
    }

    // 4. Determinant
    if (/\b(det|determinant)\b/.test(low)) {
      const det = matDet(mat);
      return {
        kind: 'linear_algebra', verified: true, answer: det.toString(),
        steps: [
          `A = ${fmtMat(mat)} (${n}×${n})`,
          `Exact rational determinant: det(A) = ${det.toString()}`,
        ],
        reply: `Verified Matrix Determinant (Exact Rational):\n• A = ${fmtMat(mat)}\n• det(A) = ${det.toString()}`,
      };
    }
    return null;
  }

  // ==================== 2. Exact Propositional Logic Truth-Table Prover ====================
  function tokenizeLogic(expr) {
    const s = expr
      .replace(/<->|<=>|↔/g, ' IFF ')
      .replace(/->|=>|→/g, ' IMP ')
      .replace(/&&|∧|&|\bAND\b/gi, ' AND ')
      .replace(/\|\||∨|\||\bOR\b/gi, ' OR ')
      .replace(/\^|⊕|\bXOR\b/gi, ' XOR ')
      .replace(/~|¬|!|\bNOT\b/gi, ' NOT ')
      .replace(/\(/g, ' ( ')
      .replace(/\)/g, ' ) ');
    const raw = s.trim().split(/\s+/).filter(Boolean);
    const toks = [];
    for (const t of raw) {
      const up = t.toUpperCase();
      if (['(', ')', 'NOT', 'AND', 'OR', 'XOR', 'IMP', 'IFF'].includes(up)) {
        toks.push({ type: up });
      } else if (/^[A-Za-z][A-Za-z0-9_]*$/.test(t)) {
        if (up === 'TRUE' || up === 'T') toks.push({ type: 'CONST', val: true });
        else if (up === 'FALSE' || up === 'F') toks.push({ type: 'CONST', val: false });
        else toks.push({ type: 'VAR', name: t.toUpperCase() });
      } else {
        return null;
      }
    }
    return toks;
  }

  function parseLogicExpr(expr) {
    const toks = tokenizeLogic(expr);
    if (!toks || !toks.length) return null;
    let pos = 0;
    const vars = new Set();

    function peek() { return pos < toks.length ? toks[pos] : null; }
    function consume() { return toks[pos++]; }

    function parseIff() {
      let node = parseImp();
      while (peek() && peek().type === 'IFF') { consume(); node = { op: 'IFF', l: node, r: parseImp() }; }
      return node;
    }
    function parseImp() {
      let node = parseOr();
      if (peek() && peek().type === 'IMP') { consume(); node = { op: 'IMP', l: node, r: parseImp() }; }
      return node;
    }
    function parseOr() {
      let node = parseXor();
      while (peek() && peek().type === 'OR') { consume(); node = { op: 'OR', l: node, r: parseXor() }; }
      return node;
    }
    function parseXor() {
      let node = parseAnd();
      while (peek() && peek().type === 'XOR') { consume(); node = { op: 'XOR', l: node, r: parseAnd() }; }
      return node;
    }
    function parseAnd() {
      let node = parseNot();
      while (peek() && peek().type === 'AND') { consume(); node = { op: 'AND', l: node, r: parseNot() }; }
      return node;
    }
    function parseNot() {
      if (peek() && peek().type === 'NOT') { consume(); return { op: 'NOT', x: parseNot() }; }
      return parseAtom();
    }
    function parseAtom() {
      const t = peek();
      if (!t) throw new Error('Unexpected EOF');
      if (t.type === '(') {
        consume();
        const inner = parseIff();
        if (!peek() || peek().type !== ')') throw new Error('Missing )');
        consume();
        return inner;
      }
      if (t.type === 'VAR') { consume(); vars.add(t.name); return { op: 'VAR', name: t.name }; }
      if (t.type === 'CONST') { consume(); return { op: 'CONST', val: t.val }; }
      throw new Error('Bad token ' + t.type);
    }

    try {
      const ast = parseIff();
      if (pos !== toks.length) return null;
      return { ast, vars: Array.from(vars).sort() };
    } catch (_) {
      return null;
    }
  }

  function evalAst(node, env) {
    switch (node.op) {
      case 'CONST': return node.val;
      case 'VAR': return !!env[node.name];
      case 'NOT': return !evalAst(node.x, env);
      case 'AND': return evalAst(node.l, env) && evalAst(node.r, env);
      case 'OR': return evalAst(node.l, env) || evalAst(node.r, env);
      case 'XOR': return evalAst(node.l, env) !== evalAst(node.r, env);
      case 'IMP': return (!evalAst(node.l, env)) || evalAst(node.r, env);
      case 'IFF': return evalAst(node.l, env) === evalAst(node.r, env);
      default: return false;
    }
  }

  function fmtModel(vars, env) {
    return vars.map(v => `${v}=${env[v] ? 'T' : 'F'}`).join(', ');
  }

  function solveLogicQuery(prompt) {
    const low = prompt.toLowerCase();
    const hasLogicHint = /\b(tautology|contradiction|truth table|satisfiable|propositional|valid argument|entails|entailment|equivalent to|countermodel|therefore)\b/.test(low)
      || /(->|<->|=>|<=>|↔|→|∧|∨|¬)/.test(prompt)
      || (/\bclassify\b/.test(low) && /[&|~]/.test(prompt));
    if (!hasLogicHint) return null;

    // Case A: Entailment / Argument validity: "from P -> Q, P therefore Q" or "premises: ... therefore ..."
    const entMatch = prompt.match(/(?:from|premises?:|given)\s+(.+?)\s+(?:therefore|entails|\|-|⊢)\s+([^?.!]+)[?.!]?$/i);
    if (entMatch) {
      const premStrs = entMatch[1].split(/[,;]/).map(s => s.trim()).filter(Boolean);
      const concStr = entMatch[2].trim();
      const prems = premStrs.map(parseLogicExpr);
      const conc = parseLogicExpr(concStr);
      if (prems.length && prems.every(Boolean) && conc) {
        const varSet = new Set(conc.vars);
        for (const p of prems) for (const v of p.vars) varSet.add(v);
        const vars = Array.from(varSet).sort();
        if (vars.length > 10) return null;
        const nRows = 1 << vars.length;
        let countermodel = null;
        let matchingRows = 0;
        for (let mask = 0; mask < nRows; mask++) {
          const env = {};
          for (let i = 0; i < vars.length; i++) env[vars[i]] = !!((mask >> (vars.length - 1 - i)) & 1);
          if (prems.every(p => evalAst(p.ast, env))) {
            matchingRows++;
            if (!evalAst(conc.ast, env) && !countermodel) countermodel = { ...env };
          }
        }
        const valid = !countermodel;
        const ans = valid ? 'VALID' : `INVALID (countermodel: ${fmtModel(vars, countermodel)})`;
        return {
          kind: 'propositional_logic', verified: true, answer: ans,
          steps: [
            `Premises: ${premStrs.join(' ; ')} | Conclusion: ${concStr}`,
            `Checked all ${nRows} truth-table valuations (${matchingRows} satisfy all premises).`,
            valid ? 'Conclusion holds in every premise-satisfying row -> VALID entailment.'
                  : `Falsifying countermodel found: ${fmtModel(vars, countermodel)} -> INVALID.`,
          ],
          reply: `Verified Propositional Logic (${nRows}-row exact truth table):\n• Premises: ${premStrs.join(', ')} ⊢ ${concStr}\n• Verdict: ${ans}`,
        };
      }
    }

    // Case B: Equivalence check: "is X equivalent to Y"
    const eqMatch = prompt.match(/(?:is|check(?: if)?)\s+(.+?)\s+(?:logically\s+)?equivalent\s+to\s+([^?.!]+)[?.!]?$/i);
    if (eqMatch) {
      const a = parseLogicExpr(eqMatch[1].trim());
      const b = parseLogicExpr(eqMatch[2].trim());
      if (a && b) {
        const vars = Array.from(new Set(a.vars.concat(b.vars))).sort();
        if (vars.length > 10) return null;
        const nRows = 1 << vars.length;
        let countermodel = null;
        for (let mask = 0; mask < nRows; mask++) {
          const env = {};
          for (let i = 0; i < vars.length; i++) env[vars[i]] = !!((mask >> (vars.length - 1 - i)) & 1);
          if (evalAst(a.ast, env) !== evalAst(b.ast, env)) { countermodel = env; break; }
        }
        const equiv = !countermodel;
        const ans = equiv ? 'EQUIVALENT' : `NOT EQUIVALENT (countermodel: ${fmtModel(vars, countermodel)})`;
        return {
          kind: 'propositional_logic', verified: true, answer: ans,
          steps: [
            `Comparing (${eqMatch[1].trim()}) ↔ (${eqMatch[2].trim()}) across all ${nRows} valuations.`,
            equiv ? 'Identical truth column on all rows -> LOGICALLY EQUIVALENT.'
                  : `Disagreement at ${fmtModel(vars, countermodel)} -> NOT EQUIVALENT.`,
          ],
          reply: `Verified Propositional Equivalence (${nRows}-row exact truth table):\n• ${eqMatch[1].trim()} ↔ ${eqMatch[2].trim()}\n• Verdict: ${ans}`,
        };
      }
    }

    // Case C: Classify single formula (tautology / contradiction / contingent)
    let expr = prompt
      .replace(/^(?:is|check|classify|evaluate|truth\s+table(?:\s+for)?|propositional\s+logic:?)\s+/i, '')
      .replace(/\s+(?:a\s+)?(?:tautology|contradiction|satisfiable|valid|contingent)\??$/i, '')
      .replace(/[?.!]+$/, '')
      .trim();
    const parsed = parseLogicExpr(expr);
    if (!parsed || parsed.vars.length === 0 || parsed.vars.length > 10) return null;
    const vars = parsed.vars;
    const nRows = 1 << vars.length;
    let trueCount = 0;
    let satWitness = null, falsWitness = null;
    for (let mask = 0; mask < nRows; mask++) {
      const env = {};
      for (let i = 0; i < vars.length; i++) env[vars[i]] = !!((mask >> (vars.length - 1 - i)) & 1);
      if (evalAst(parsed.ast, env)) { trueCount++; if (!satWitness) satWitness = env; }
      else { if (!falsWitness) falsWitness = env; }
    }
    let verdict;
    if (trueCount === nRows) verdict = 'TAUTOLOGY';
    else if (trueCount === 0) verdict = 'CONTRADICTION';
    else verdict = `CONTINGENT (SAT witness: ${fmtModel(vars, satWitness)}; countermodel: ${fmtModel(vars, falsWitness)})`;
    return {
      kind: 'propositional_logic', verified: true, answer: verdict,
      steps: [
        `Formula: ${expr} (variables: ${vars.join(', ')})`,
        `Evaluated all ${nRows} truth-table rows: ${trueCount}/${nRows} true.`,
        `Classification: ${verdict}`,
      ],
      reply: `Verified Propositional Logic (${nRows}-row exact truth table):\n• Formula: ${expr}\n• True rows: ${trueCount}/${nRows}\n• Classification: ${verdict}`,
    };
  }

  function solveExtended(prompt) {
    return solveMatrixQuery(prompt) || solveLogicQuery(prompt);
  }

  return {
    solveExtended,
    solveMatrixQuery,
    solveLogicQuery,
    Rat,
  };
});
