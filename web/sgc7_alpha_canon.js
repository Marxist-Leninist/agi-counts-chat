/* SPDX-License-Identifier: MIT
 * ScAGI Counts-Chat v7 (SGC7) — Browser JS Alpha-Canonicalization & Guarded Rattle Parity Kernel
 * ===============================================================================================
 * Exact 4-way bit-parity match with Pure Rattle (-O3 --no-fallback) + C11 (-Werror) + Python:
 *   1. Deterministic Alpha-Canonicalization (keywords/operators < 1024 preserved; unseen variables /
 *      identifiers >= 1024 mapped to disjoint slots 1024 + slot with exact inverse bijection sigma^-1)
 *   2. Guarded Sparse Top-16 Logit Fusion with Zero-Count-Evidence Identity (countsEnabled === 0 => 0 boost)
 *   3. Human-readable Alpha-Canonicalizer for live X-Ray inspection in SGC7 Web Studio
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.ScagiSgc7AlphaCanon = factory();
  }
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const PY_KEYWORDS = new Set([
    'def', 'return', 'for', 'in', 'range', 'len', 'if', 'elif', 'else', 'and', 'or',
    'not', 'set', 'sum', 'get', 'append', 'add', 'True', 'False', 'None', 'python',
  ]);

  function alphaEncodeSlot(rawSym, slotIdx, maxSlots) {
    if (rawSym < 1024) return rawSym;
    if (maxSlots > 64 || slotIdx >= maxSlots) return 0;
    return 1024 + slotIdx;
  }

  function alphaDecodeSlot(canonSym, origSym, maxSlots) {
    if (canonSym < 1024) return canonSym;
    if (maxSlots > 64 || canonSym >= 1024 + maxSlots) return 0;
    return origSym;
  }

  function alphaCanonStream(inSyms, n) {
    const len = Math.min(32, n >>> 0);
    const outCanon = new Array(len);
    const invTable = [];
    for (let i = 0; i < len; i++) {
      const sym = inSyms[i] >>> 0;
      if (sym < 1024) {
        outCanon[i] = sym;
      } else {
        let found = invTable.indexOf(sym);
        if (found >= 0) {
          outCanon[i] = alphaEncodeSlot(sym, found, 32);
        } else if (invTable.length < 32) {
          const slot = invTable.length;
          invTable.push(sym);
          outCanon[i] = alphaEncodeSlot(sym, slot, 32);
        } else {
          outCanon[i] = 0;
        }
      }
    }
    return { outCanon, invTable, nSlots: invTable.length };
  }

  function alphaDecanonStream(canonSyms, invTable, nSlots, n) {
    const len = Math.min(32, n >>> 0);
    const maxS = Math.min(32, nSlots >>> 0);
    const outSyms = new Array(len);
    for (let i = 0; i < len; i++) {
      const c = canonSyms[i] >>> 0;
      if (c < 1024) outSyms[i] = c;
      else if (c < 1024 + maxS) outSyms[i] = alphaDecodeSlot(c, invTable[c - 1024], maxS);
      else outSyms[i] = 0;
    }
    return outSyms;
  }

  function fuseSparseStepGuardedFixed(baseLogits, cntIds, cntLlrQ, gMlpM, gEpM, countsEnabled) {
    const arr = baseLogits.slice();
    let app = 0;
    if ((countsEnabled >>> 0) === 0) return { applied: 0, logits: arr };
    const g = (gMlpM > 2500 || gEpM > 2500) ? 2500 : Math.min(2500, gMlpM + gEpM);
    for (let k = 0; k < 16; k++) {
      const tid = cntIds[k] >>> 0;
      const lq = cntLlrQ[k] >>> 0;
      if (tid < 4096 && lq > 0 && lq <= 255) {
        const boost = Math.floor((g * Math.floor((lq * 8000) / 255)) / 1000);
        if (arr[tid] <= 1000000000) {
          arr[tid] += boost;
          app++;
        }
      }
    }
    return { applied: app, logits: arr };
  }

  // Human-readable Alpha-Canonicalizer for Algebra & Python (used by Glass-Box X-Ray & Pure Alpha-Canon lookup)
  function canonicalizeText(text, domain) {
    const fwd = Object.create(null);
    const inv = Object.create(null);
    const nums = [];
    let idx = 0;
    if (domain === 'algebra') {
      const canon = String(text || '').replace(/\b(?:[a-z]|[0-9]+)\b/g, tok => {
        if (/^[0-9]+$/.test(tok)) { nums.push(tok); return 'NUM'; }
        if (tok.length === 1 && tok >= 'a' && tok <= 'z') {
          if (!fwd[tok]) { const s = 'VAR' + (idx++); fwd[tok] = s; inv[s] = tok; }
          return fwd[tok];
        }
        return tok;
      });
      return { canon, fwd, inv, nums };
    }
    const canon = String(text || '').replace(/\b(?:[A-Za-z_][A-Za-z0-9_]*|[0-9]+)\b/g, tok => {
      if (PY_KEYWORDS.has(tok)) return tok;
      if (/^[0-9]+$/.test(tok)) { nums.push(tok); return 'NUM'; }
      if (!fwd[tok]) { const s = 'ID' + (idx++); fwd[tok] = s; inv[s] = tok; }
      return fwd[tok];
    });
    return { canon, fwd, inv, nums };
  }

  function decanonicalizeCode(template, inv, nums) {
    let ni = 0;
    return String(template || '').replace(/\b(?:ID\d+|NUM)\b/g, tok => {
      if (Object.prototype.hasOwnProperty.call(inv, tok)) return inv[tok];
      if (tok === 'NUM' && ni < nums.length) return nums[ni++];
      return tok;
    });
  }

  // Async WebCrypto SHA-256 helper for live browser 4-way parity self-test
  async function sha256Hex(str) {
    if (typeof crypto !== 'undefined' && crypto.subtle) {
      const enc = new TextEncoder().encode(str);
      const buf = await crypto.subtle.digest('SHA-256', enc);
      return Array.from(new Uint8Array(buf)).map(b => b.toString(16).padStart(2, '0')).join('');
    }
    const nodeCrypto = require('crypto');
    return nodeCrypto.createHash('sha256').update(str).digest('hex');
  }

  async function run4WayParitySelfTest(receipt) {
    const baseL = new Array(4096);
    for (let i = 0; i < 4096; i++) baseL[i] = 10000 + ((i * 13) % 5000);
    const streamA = [10, 2001, 20, 2002, 30, 2001, 40, 2002, 50, 100, 2001, 200];
    const streamB = [10, 9001, 20, 9002, 30, 9001, 40, 9002, 50, 100, 9001, 200];
    const ca = alphaCanonStream(streamA, 12);
    const cb = alphaCanonStream(streamB, 12);
    const recA = alphaDecanonStream(ca.outCanon, ca.invTable, ca.nSlots, 12);
    const recB = alphaDecanonStream(cb.outCanon, cb.invTable, cb.nSlots, 12);
    const alphaHash = await sha256Hex(ca.outCanon.join(','));
    const alphaOk =
      JSON.stringify(ca.outCanon) === JSON.stringify(cb.outCanon) &&
      JSON.stringify(recA) === JSON.stringify(streamA) &&
      JSON.stringify(recB) === JSON.stringify(streamB) &&
      (!receipt || alphaHash === receipt.alpha_equivalence_4way.sha256_4way);

    const fixtures = [
      { name: 'zero_count_evidence_identity', g_mlp_m: 2000, g_ep_m: 500, enabled: 0,
        cids: [42, 318, 262, 198, 4095, 11, 13, 290, 284, 345, 500, 1024, 2048, 3000, 12, 99],
        cllr: [255, 210, 180, 160, 140, 120, 100, 90, 80, 70, 60, 50, 40, 30, 20, 10] },
      { name: 'base_chat_normal', g_mlp_m: 820, g_ep_m: 0, enabled: 1,
        cids: [42, 318, 262, 198, 4095, 11, 13, 290, 284, 345, 500, 1024, 2048, 3000, 12, 99],
        cllr: [255, 210, 180, 160, 140, 120, 100, 90, 80, 70, 60, 50, 40, 30, 20, 10] },
      { name: 'episodic_override_fire', g_mlp_m: 1650, g_ep_m: 780, enabled: 1,
        cids: [777, 888, 999, 4095, 123, 456, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        cllr: [255, 240, 225, 190, 110, 85, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
      { name: 'adversarial_oob_clamped', g_mlp_m: 2400, g_ep_m: 1200, enabled: 1,
        cids: [4096, 50000, 17, 4095, 55, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        cllr: [255, 200, 256, 128, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
    ];
    const rows = [];
    let allOk = alphaOk;
    for (let i = 0; i < fixtures.length; i++) {
      const fx = fixtures[i];
      const r = fuseSparseStepGuardedFixed(baseL, fx.cids, fx.cllr, fx.g_mlp_m, fx.g_ep_m, fx.enabled);
      const h = await sha256Hex(r.logits.join(','));
      const exp = receipt && receipt.fusion_4way_bit_parity ? receipt.fusion_4way_bit_parity[i] : null;
      const ok = !exp || (r.applied === exp.applied && h === exp.sha256_4way);
      if (!ok) allOk = false;
      rows.push({ name: fx.name, applied: r.applied, sha256: h, ok });
    }
    return { allOk, alphaOk, alphaHash, rows };
  }

  const PY_KEEP_IN_CODE = new Set([
    'def', 'return', 'for', 'in', 'range', 'len', 'if', 'elif', 'else', 'and', 'or',
    'not', 'set', 'sum', 'min', 'max', 'abs', 'int', 'float', 'str', 'list', 'dict',
    'tuple', 'zip', 'enumerate', 'sorted', 'bool', 'round', 'get', 'append', 'add',
    'True', 'False', 'None', 'python', 'i', 'j', 'k', 'v', 'item', 'u', 'x', 'y',
  ]);
  const ALG_CANON_SLOTS = ['x', 'y', 'a', 'b'];

  function extractAlgebraVars(prompt) {
    const found = [];
    const dRe = /d\/d([a-z])\b/g;
    let m;
    while ((m = dRe.exec(prompt)) !== null) if (!found.includes(m[1])) found.push(m[1]);
    const pats = [
      /(?:for|of|out|find)\s+([a-z])(?:\s*(?:in|such|if|that|makes|and|:|,|\.|=))/gi,
      /and\s+([a-z])\s+(?:satisfying|in|from)/gi,
      /[0-9*(\+\-\s]([a-z])(?:\s*[\^*)+=\-,;])/g,
      /(?:[*(\+\-=]\s*)([a-z])\b/g,
    ];
    const hits = [];
    for (const p of pats) {
      while ((m = p.exec(prompt)) !== null) {
        const v = m[1];
        if (v !== v.toLowerCase() || v < 'a' || v > 'z') continue;
        const pos = m.index + m[0].lastIndexOf(v);
        if (v === 'a') {
          const pre = prompt.slice(Math.max(0, pos - 6), pos).toLowerCase();
          const post = prompt.slice(pos + 1, pos + 7).toLowerCase();
          if (!/[0-9*()+=\-^]/.test(pre.slice(-2) + post.slice(0, 2)) && !/(?:for|find|out|of)\s+$/.test(pre)) continue;
        }
        hits.push([pos, v]);
      }
    }
    hits.sort((a, b) => a[0] - b[0]);
    for (const [, v] of hits) if (!found.includes(v)) found.push(v);
    return found;
  }

  function replaceOutsideStrings(text, mapping) {
    const keys = Object.keys(mapping).sort((a, b) => b.length - a.length);
    if (!keys.length) return text;
    const esc = keys.map(k => k.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|');
    const pat = new RegExp('\\b(' + esc + ')\\b', 'g');
    const parts = String(text).split(/('[^']*'|"[^"]*")/);
    for (let i = 0; i < parts.length; i += 2) {
      parts[i] = parts[i].replace(pat, (_, g1) => mapping[g1]);
    }
    return parts.join('');
  }

  function alphaWrapPrompt(prompt, domain) {
    const inv = Object.create(null);
    const fwd = Object.create(null);
    if (domain === 'algebra') {
      const vars = extractAlgebraVars(prompt);
      for (let i = 0; i < vars.length && i < ALG_CANON_SLOTS.length; i++) {
        fwd[vars[i]] = ALG_CANON_SLOTS[i];
        inv[ALG_CANON_SLOTS[i]] = vars[i];
      }
      if (!Object.keys(fwd).length) return { wrapped: prompt, domain, inv };
      let s = prompt.replace(/d\/d([a-z])\b/g, (_, v) => 'd/d' + (fwd[v] || v));
      s = s.replace(/(^|[^A-Za-z_])([a-z])(?![A-Za-z_])/g, (full, pre, v, off) => {
        if (!fwd[v]) return full;
        if (v === 'a') {
          const ctxPre = s.slice(Math.max(0, off + pre.length - 8), off + pre.length).toLowerCase();
          const ctxPost = s.slice(off + pre.length + 1, off + pre.length + 9).toLowerCase();
          if (!/[0-9*()+=\-^:]/.test(ctxPre.slice(-2) + ctxPost.slice(0, 2)) && !/(?:for|find|out|of)\s+$/.test(ctxPre)) return full;
        }
        return pre + fwd[v];
      });
      return { wrapped: s, domain, inv };
    }
    if (domain === 'code_debug') {
      const bm = prompt.match(/```(?:python)?\s*\n([\s\S]*?)```/i);
      const code = bm ? bm[1] : prompt;
      const noStr = code.replace(/'[^']*'|"[^"]*"/g, "''");
      const fm = noStr.match(/\bdef\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)/);
      if (fm) {
        fwd[fm[1]] = 'f0'; inv['f0'] = fm[1];
        let pi = 0;
        for (const rawP of fm[2].split(',')) {
          const pn = rawP.trim().split('=')[0].trim();
          if (pn && !PY_KEEP_IN_CODE.has(pn) && !fwd[pn]) {
            const slot = 'p' + (pi++); fwd[pn] = slot; inv[slot] = pn;
          }
        }
      }
      let ri = 0;
      const idRe = /\b([A-Za-z_][A-Za-z0-9_]*)\b/g;
      let im;
      while ((im = idRe.exec(noStr)) !== null) {
        const id = im[1];
        if (PY_KEEP_IN_CODE.has(id) || fwd[id]) continue;
        if (im.index > 0 && noStr[im.index - 1] === '.') continue;
        const slot = 'r' + (ri++); fwd[id] = slot; inv[slot] = id;
      }
      return { wrapped: replaceOutsideStrings(prompt, fwd), domain, inv };
    }
    return { wrapped: prompt, domain, inv };
  }

  function alphaUnwrapResponse(resp, domain, inv) {
    if (!inv || !Object.keys(inv).length) return resp;
    if (domain === 'algebra') {
      let s = resp.replace(/d\/d([a-z])\b/g, (_, v) => 'd/d' + (inv[v] || v));
      return s.replace(/(^|[^A-Za-z_])([a-z])(?![A-Za-z_])/g, (full, pre, v) => inv[v] ? (pre + inv[v]) : full);
    }
    if (domain === 'code_debug') return replaceOutsideStrings(resp, inv);
    return resp;
  }

  return {
    alphaEncodeSlot,
    alphaDecodeSlot,
    alphaCanonStream,
    alphaDecanonStream,
    fuseSparseStepGuardedFixed,
    canonicalizeText,
    decanonicalizeCode,
    alphaWrapPrompt,
    alphaUnwrapResponse,
    run4WayParitySelfTest,
  };
});
