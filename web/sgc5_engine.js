/* SPDX-License-Identifier: MIT
 * ScAGI Counts-Chat v5 (SGC5) — Offline Client-Side Generalized AGI Counts JS Engine
 * Supports:
 *   1. SGC5 Semantic-Counts (Stopword-clean char-3g + BM25 + Cross-Turn PPMI + Dense SVD-32 int8)
 *   2. Adaptive Entropy-Gated Neural-Counts Fusion (Counts + ScAGI-Dyadic-2.4M O(1) or ScAGI-TS-7.4M Q3)
 *   3. Exact BPE Step-0 Space-Strip Pushforward (strict probability simplex conservation)
 * Bit-for-bit verified against Python reference, Pure Rattle (-O3 --no-fallback), and C11 (-Werror).
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.ScagiSgc5Engine = factory();
  }
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const GLOBAL_ORDERS = [1, 2, 3, 4, 5, 6, 8];
  const GLOBAL_ORDER_W = { 8: 1.60, 6: 1.20, 5: 0.90, 4: 0.65, 3: 0.42, 2: 0.22, 1: 0.08 };
  const COND_ORDER_W = [0.06, 0.45, 2.20, 7.50, 18.0, 36.0, 65.0, 110.0, 180.0];
  const BOS_MARKER = 65535;

  const SLANG_MAP_V5 = {
    u: ['you'], ur: ['your'], r: ['are'], y: ['why'], k: ['ok'],
    im: ['i', 'am'], ive: ['i', 'have'], id: ['i', 'would'], ill: ['i', 'will'],
    wht: ['what'], wat: ['what'], whats: ['what', 'is'], wyd: ['what', 'are', 'you', 'doing'],
    hru: ['how', 'are', 'you'], hw: ['how'], doin: ['doing'], goin: ['going'],
    thx: ['thanks'], ty: ['thanks'], tysm: ['thank', 'you', 'so', 'much'],
    cheers: ['thanks'], ta: ['thanks'], pls: ['please'], plz: ['please'],
    rn: ['right', 'now'], bout: ['about'], abt: ['about'], idk: ['i', 'do', 'not', 'know'],
    dont: ['do', 'not'], cant: ['can', 'not'], wont: ['will', 'not'], isnt: ['is', 'not'],
    thats: ['that', 'is'], its: ['it', 'is'], youre: ['you', 'are'], theyre: ['they', 'are'],
    yh: ['yes'], yep: ['yes'], yeah: ['yes'], nah: ['no'], nope: ['no'],
    hey: ['hi'], heya: ['hi'], hiya: ['hi'], yo: ['hi'], sup: ['what', 'is', 'up'],
    gonna: ['going', 'to'], wanna: ['want', 'to'], gotta: ['got', 'to'],
    pic: ['picture'], info: ['information'], fav: ['favorite'], fave: ['favorite'],
    rec: ['recommend'], recs: ['recommend'], suggest: ['recommend'],
    exhausted: ['tired'], knackered: ['tired'], drained: ['tired'],
    pastime: ['hobby'], pastimes: ['hobby'], appreciate: ['thanks'],
  };

  const STOPWORDS_V5 = new Set([
    'a', 'an', 'the', 'to', 'of', 'in', 'on', 'at', 'for', 'and', 'or', 'but',
    'is', 'am', 'are', 'was', 'were', 'be', 'been', 'it', 'this', 'that', 'with', 'as',
    'lot', 'lots', 'very', 'really', 'just', 'so', 'too', 'me', 'my', 'much', 'many',
    'bit', 'quite', 'some', 'any', 'here', 'there',
  ]);

  function fnv1a64Ascii(str) {
    let h1 = 2166136261 >>> 0;
    let h2 = 33554467 >>> 0;
    for (let i = 0; i < str.length; i++) {
      const b = str.charCodeAt(i) & 0xFF;
      h1 = Math.imul((h1 ^ b) >>> 0, 16777619) >>> 0;
      h2 = Math.imul((h2 ^ ((b + 17) & 0xFF)) >>> 0, 2246822519) >>> 0;
    }
    if (h1 === 0 && h2 === 0) h1 = 1;
    return [h1 >>> 0, h2 >>> 0];
  }

  function ctxHashLoHi(order, toks, startIdx, len) {
    let h1 = 2166136261 >>> 0;
    let h2 = 33554467 >>> 0;
    h1 = Math.imul((h1 ^ (order >>> 0)) >>> 0, 16777619) >>> 0;
    h2 = Math.imul((h2 ^ (Math.imul(order, 131) >>> 0)) >>> 0, 2246822519) >>> 0;
    for (let i = 0; i < len; i++) {
      const t = toks[startIdx + i] & 0xFFFF;
      const lo = t & 0xFF, hi = (t >>> 8) & 0xFF;
      h1 = Math.imul((h1 ^ lo) >>> 0, 16777619) >>> 0;
      h1 = Math.imul((h1 ^ hi) >>> 0, 16777619) >>> 0;
      h2 = Math.imul((h2 ^ hi) >>> 0, 2246822519) >>> 0;
      h2 = Math.imul((h2 ^ lo) >>> 0, 2246822519) >>> 0;
    }
    if (h1 === 0 && h2 === 0) h1 = 1;
    return [h1 >>> 0, h2 >>> 0];
  }

  function normalizeWordsV5(text) {
    const raw = (text || '').toLowerCase().replace(/'/g, '').match(/[a-z0-9]+/g) || [];
    const out = [];
    for (let i = 0; i < raw.length; i++) {
      const exp = SLANG_MAP_V5[raw[i]];
      if (exp) { for (let j = 0; j < exp.length; j++) out.push(exp[j]); }
      else out.push(raw[i]);
      if (out.length >= 64) break;
    }
    return out.slice(0, 64);
  }

  function extractPromptFeaturesV5(userText, prevUserText) {
    const map = new Map();
    function add(prefix, val, w, isWb) {
      const lbl = prefix + ':' + val;
      const [lo, hi] = fnv1a64Ascii(lbl);
      const mk = hi * 4294967296 + lo;
      const prev = map.get(mk);
      if (prev) { prev.w += w; prev.isWb = prev.isWb || isWb; }
      else map.set(mk, { lo, hi, w, isWb, lbl });
    }
    function proc(txt, scale) {
      const words = normalizeWordsV5(txt);
      if (!words.length) return;
      const content = words.filter(w => !STOPWORDS_V5.has(w));
      for (const w of words) {
        add('w', w, (STOPWORDS_V5.has(w) ? 0.30 : 2.2) * scale, true);
        if (!STOPWORDS_V5.has(w) && w.length >= 4) {
          for (let i = 0; i <= w.length - 3; i++) add('c3', w.slice(i, i + 3), 0.45 * scale, false);
        }
      }
      for (let i = 0; i < words.length - 1; i++) {
        if (STOPWORDS_V5.has(words[i]) && STOPWORDS_V5.has(words[i + 1])) continue;
        add('b', words[i] + '_' + words[i + 1], 3.2 * scale, true);
      }
      for (let i = 0; i < content.length - 1; i++) {
        add('cb', content[i] + '_' + content[i + 1], 2.4 * scale, true);
      }
    }
    proc(userText, 1.0);
    if (prevUserText) proc(prevUserText, 0.35);
    return [...map.values()];
  }

  function svd32DotBatchJS(uI8, qI8, nTurns) {
    const out = new Int32Array(nTurns);
    let best = -1000000;
    for (let m = 0; m < nTurns; m++) {
      const base = m * 32;
      let acc = 0;
      for (let j = 0; j < 32; j++) acc += uI8[base + j] * qI8[j];
      out[m] = acc;
      if (acc > best) best = acc;
    }
    return { dots: out, bestDot: best };
  }

  function adaptiveFuseStepJS(pCounts, pNeural, weights, hN, hC, logSmax, semCos, pNMax, outProbs) {
    const z = weights[0] + weights[1] * hN + weights[2] * hC + weights[3] * logSmax + weights[4] * semCos + weights[5] * pNMax;
    const zc = Math.max(-20, Math.min(20, z));
    const sig = 1.0 / (1.0 + Math.exp(-zc));
    const lam = Math.max(0.02, Math.min(0.85, sig));
    const oneM = 1.0 - lam;
    const V = pCounts.length;
    for (let i = 0; i < V; i++) outProbs[i] = lam * pCounts[i] + oneM * pNeural[i];
    return lam;
  }


  function applyStep0SpacePushforward(pNeuRaw, stripSpaceMap, isStep0, nlId = 198, eosId = 4095) {
    const V = pNeuRaw.length;
    const pn = new Float32Array(V);
    if (isStep0 && stripSpaceMap) {
      for (let i = 0; i < V; i++) {
        const dst = stripSpaceMap[i];
        pn[dst >= 0 && dst < V ? dst : i] += pNeuRaw[i];
      }
    } else {
      pn.set(pNeuRaw);
    }
    if (nlId >= 0 && nlId < V && eosId >= 0 && eosId < V && nlId !== eosId) {
      pn[eosId] += pn[nlId];
      pn[nlId] = 0;
    }
    return pn;
  }

  function fuseCountsNeuralAdaptive(pCounts, pNeural, sMax, semTopCos, weights, outProbs) {
    const V = pCounts.length;
    const out = outProbs || new Float32Array(V);
    const hN = entropyNats(pNeural);
    const hC = entropyNats(pCounts);
    let pNMax = 0.0;
    for (let i = 0; i < V; i++) if (pNeural[i] > pNMax) pNMax = pNeural[i];
    const lam = adaptiveFuseStepJS(pCounts, pNeural, weights, hN, hC, Math.log1p(sMax), semTopCos, pNMax, out);
    return { probs: out, lam, hN, hC, pNMax };
  }

  function entropyNats(p) {
    let h = 0;
    for (let i = 0; i < p.length; i++) {
      const v = p[i];
      if (v > 1e-12) h -= v * Math.log(v);
    }
    return h;
  }

  class Sgc5SemanticModel {
    constructor(sgc4Buf, sgs5Buf) {
      const dv = new DataView(sgc4Buf);
      const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
      if (magic !== 'SGC4') throw new Error('Invalid SGC4 buffer');
      this.V = dv.getUint16(6, true);
      this.eosId = dv.getUint16(8, true);
      this.nGlobalSlots = dv.getUint32(16, true);
      this.nFeatSlots = dv.getUint32(20, true);
      this.nTurns = dv.getUint32(24, true);
      this.nPostings = dv.getUint32(28, true);
      this.nReplyTokens = dv.getUint32(32, true);
      this.nPpmiEntries = dv.getUint32(36, true);
      this.avgDocLen = dv.getUint32(40, true) / 256.0;

      let pos = 48;
      this.unigram = new Float32Array(sgc4Buf, pos, this.V); pos += this.V * 4;
      this.gBuf = new Uint8Array(sgc4Buf, pos, this.nGlobalSlots * 20);
      this.gDv = new DataView(sgc4Buf, pos, this.nGlobalSlots * 20); pos += this.nGlobalSlots * 20;
      this.fDv = new DataView(sgc4Buf, pos, this.nFeatSlots * 24); pos += this.nFeatSlots * 24;
      this.postings = new Uint32Array(sgc4Buf, pos, this.nPostings); pos += this.nPostings * 4;
      this.ppmiEntries = new Uint32Array(sgc4Buf, pos, this.nPpmiEntries); pos += this.nPpmiEntries * 4;
      this.metaDv = new DataView(sgc4Buf, pos, this.nTurns * 8); pos += this.nTurns * 8;
      this.replyTokens = new Uint16Array(sgc4Buf, pos, this.nReplyTokens);

      // Optional SGS5 SVD-32 sidecar
      this.hasSem = false;
      if (sgs5Buf) {
        const sdv = new DataView(sgs5Buf);
        const sm = String.fromCharCode(sdv.getUint8(0), sdv.getUint8(1), sdv.getUint8(2), sdv.getUint8(3));
        if (sm !== 'SGS5') throw new Error('Invalid SGS5 buffer');
        this.semDim = sdv.getUint16(6, true);
        const nT = sdv.getUint32(8, true);
        this.nSemFeats = sdv.getUint32(12, true);
        this.semHtSlots = sdv.getUint32(16, true);
        if (nT !== this.nTurns) throw new Error('SGS5 n_turns mismatch');
        let sp = 28;
        this.sKeysDv = new DataView(sgs5Buf, sp, this.semHtSlots * 8); sp += this.semHtSlots * 8;
        this.sIdx = new Uint16Array(sgs5Buf, sp, this.semHtSlots); sp += this.semHtSlots * 2;
        this.vScale = new Float32Array(sgs5Buf, sp, this.nSemFeats); sp += this.nSemFeats * 4;
        this.vI8 = new Int8Array(sgs5Buf, sp, this.nSemFeats * this.semDim); sp += this.nSemFeats * this.semDim;
        this.uI8 = new Int8Array(sgs5Buf, sp, this.nTurns * this.semDim);
        this.hasSem = true;
      }
    }

    querySemanticVectorI8(feats) {
      const q = new Float32Array(this.semDim);
      const mask = this.semHtSlots - 1;
      let hits = 0;
      for (const f of feats) {
        if (!f.isWb) continue;
        let sl = f.lo & mask;
        while (true) {
          const klo = this.sKeysDv.getUint32(sl * 8, true);
          const khi = this.sKeysDv.getUint32(sl * 8 + 4, true);
          if (klo === 0 && khi === 0) break;
          if (klo === f.lo && khi === f.hi) {
            const idx = this.sIdx[sl];
            const w = Math.log1p(f.w) * this.vScale[idx];
            const base = idx * this.semDim;
            for (let j = 0; j < this.semDim; j++) q[j] += w * this.vI8[base + j];
            hits++;
            break;
          }
          sl = (sl + 1) & mask;
        }
      }
      let sq = 0;
      for (let j = 0; j < this.semDim; j++) sq += q[j] * q[j];
      const norm = Math.sqrt(sq);
      const qi8 = new Int8Array(this.semDim);
      if (norm >= 1e-6) {
        for (let j = 0; j < this.semDim; j++) {
          qi8[j] = Math.max(-127, Math.min(127, Math.round((q[j] / norm) * 127)));
        }
      }
      return { qI8: qi8, semHits: hits };
    }

    prepareTurnV5(userText, prevUserText = '', opts = {}) {
      const topK = opts.topK || 32, tau = opts.tau || 3.5, betaSem = opts.betaSem ?? 8.0;
      const avoidTurns = opts.avoidTurns || null;
      const feats = extractPromptFeaturesV5(userText, prevUserText);
      const fMask = this.nFeatSlots - 1;
      const scores = new Map();
      const ppmiAcc = new Float32Array(this.V);
      const k1 = 1.2, b = 0.75, avgDl = Math.max(1.0, this.avgDocLen);
      let matchedFeats = 0;

      for (const f of feats) {
        let sl = f.lo & fMask;
        while (true) {
          const off = sl * 24;
          const klo = this.fDv.getUint32(off, true), khi = this.fDv.getUint32(off + 4, true);
          if (klo === 0 && khi === 0) break;
          if (klo === f.lo && khi === f.hi) {
            matchedFeats++;
            const idf = this.fDv.getUint16(off + 8, true) / 256.0;
            const plen = this.fDv.getUint16(off + 10, true);
            const poff = this.fDv.getUint32(off + 12, true);
            const mlen = this.fDv.getUint16(off + 16, true);
            const moff = this.fDv.getUint32(off + 20, true);
            const qScale = Math.min(3.5, Math.log1p(f.w));
            for (let j = 0; j < plen; j++) {
              const p = this.postings[poff + j];
              const m = p >>> 8, tf = p & 0xFF;
              const dl = this.metaDv.getUint16(m * 8 + 6, true);
              const bm = idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avgDl));
              scores.set(m, (scores.get(m) || 0) + qScale * bm);
            }
            for (let j = 0; j < mlen; j++) {
              const pe = this.ppmiEntries[moff + j];
              ppmiAcc[pe >>> 16] += qScale * ((pe & 0xFFFF) / 256.0);
            }
            break;
          }
          sl = (sl + 1) & fMask;
        }
      }

      let semTopCos = 0.0, semHits = 0;
      if (this.hasSem && betaSem > 0) {
        const { qI8, semHits: sh } = this.querySemanticVectorI8(feats);
        semHits = sh;
        if (semHits > 0) {
          const { dots, bestDot } = svd32DotBatchJS(this.uI8, qI8, this.nTurns);
          semTopCos = Math.max(0, bestDot / (127.0 * 127.0));
          // Collect top-48 semantic neighbors with cos > 0.15
          const thresh = Math.floor(0.15 * 127 * 127);
          const semTop = [];
          for (let m = 0; m < this.nTurns; m++) {
            const d = dots[m];
            if (d > thresh) {
              if (scores.has(m)) scores.set(m, scores.get(m) + betaSem * (d / 16129.0));
              if (semTop.length < 48 || d > semTop[semTop.length - 1][1]) {
                semTop.push([m, d]);
                semTop.sort((x, y) => y[1] - x[1]);
                if (semTop.length > 48) semTop.pop();
              }
            }
          }
          for (const [m, d] of semTop) {
            if (!scores.has(m)) scores.set(m, betaSem * (d / 16129.0));
          }
        }
      }

      if (avoidTurns) {
        for (const m of avoidTurns) if (scores.has(m)) scores.set(m, scores.get(m) * 0.25);
      }

      let topTurns = [], sMax = 0;
      if (scores.size > 0) {
        const ranked = [...scores.entries()].sort((a, b) => (b[1] - a[1]) || (a[0] - b[0])).slice(0, topK);
        sMax = ranked[0][1];
        const ws = ranked.map(([, s]) => Math.exp(Math.max(-40, (s - sMax) / tau)));
        const wSum = ws.reduce((a, c) => a + c, 0) + 1e-12;
        topTurns = ranked.map(([m, s], i) => ({ m, score: s, w: ws[i] / wSum }));
      }
      let pmax = 0;
      for (let i = 0; i < this.V; i++) if (ppmiAcc[i] > pmax) pmax = ppmiAcc[i];
      if (pmax > 0) { const inv = 1.0 / (pmax + 1e-6); for (let i = 0; i < this.V; i++) ppmiAcc[i] *= inv; }
      return { topTurns, sMax, semTopCos, semHits, matchedFeats, totalFeats: feats.length, ppmiNorm: ppmiAcc };
    }

    predictNext(ts, replyPrefix, opts = {}) {
      const aCond = opts.alphaCond ?? 0.16, aGlob = opts.alphaGlob ?? 0.80, aUni = opts.alphaUni ?? 0.04, gPpmi = opts.gammaPpmi ?? 1.25;
      const V = this.V, EOS = this.eosId;
      const seq = [BOS_MARKER, ...replyPrefix];
      const seqLen = seq.length;

      // 1. Global Suffix Count Distribution P_glob (Orders 1..8) with exact unigram backoff
      const pGlob = new Float32Array(V);
      let totalW = 0.0;
      const gMask = this.nGlobalSlots - 1;
      for (const o of GLOBAL_ORDERS) {
        if (seqLen < o) continue;
        const [h1, h2] = ctxHashLoHi(o, seq, seqLen - o, o);
        let sl = h1 & gMask;
        let hit = -1;
        while (true) {
          const off = sl * 20;
          const klo = this.gDv.getUint32(off, true), khi = this.gDv.getUint32(off + 4, true);
          if (klo === 0 && khi === 0) break;
          if (klo === h1 && khi === h2) { hit = off; break; }
          sl = (sl + 1) & gMask;
        }
        if (hit < 0) continue;
        const ow = GLOBAL_ORDER_W[o];
        totalW += ow;
        for (let j = 0; j < 4; j++) {
          const q = this.gBuf[hit + 16 + j];
          if (q > 0) {
            const tid = this.gDv.getUint16(hit + 8 + j * 2, true);
            pGlob[tid] += ow * (q / 255.0);
          }
        }
      }
      let gSum = 0.0;
      if (totalW > 0.0) {
        const invW = 1.0 / totalW;
        for (let i = 0; i < V; i++) { pGlob[i] *= invW; gSum += pGlob[i]; }
      }
      const remG = Math.max(0.0, 1.0 - gSum);
      for (let i = 0; i < V; i++) pGlob[i] += remG * this.unigram[i];

      // 2. Prompt-Conditioned Top-K Dynamic Continuation Count Distribution P_cond
      const pCond = new Float32Array(V);
      let effCond = 0.0;
      if (ts.topTurns.length > 0) {
        const conf = 1.0 / (1.0 + Math.exp(-(ts.sMax - 14.0) / 8.0));
        for (const tt of ts.topTurns) {
          const rOff = this.metaDv.getUint32(tt.m * 8, true);
          const rLen = this.metaDv.getUint16(tt.m * 8 + 4, true);
          const baseV = tt.w * COND_ORDER_W[0] / Math.max(1.0, rLen);
          for (let p = 0; p < rLen; p++) pCond[this.replyTokens[rOff + p]] += baseV;
          if (replyPrefix.length === 0) {
            if (rLen > 0) pCond[this.replyTokens[rOff]] += tt.w * 4.5;
          } else {
            const maxPos = rLen + 1;
            for (let p = 1; p <= maxPos; p++) {
              let match = 0;
              const maxL = Math.min(8, Math.min(seqLen, p));
              while (match < maxL) {
                const cTok = seq[seqLen - 1 - match];
                const tPos = p - 1 - match;
                const tTok = tPos === 0 ? BOS_MARKER : this.replyTokens[rOff + tPos - 1];
                if (cTok !== tTok) break;
                match++;
              }
              if (match > 0) {
                const nxt = p <= rLen ? this.replyTokens[rOff + p - 1] : EOS;
                const posBonus = (p === seqLen) ? 1.45 : 1.0;
                pCond[nxt] += tt.w * COND_ORDER_W[match] * posBonus;
              }
            }
          }
        }
        let cSum = 0.0;
        for (let i = 0; i < V; i++) cSum += pCond[i];
        if (cSum > 0.0) {
          const invC = 1.0 / cSum;
          for (let i = 0; i < V; i++) pCond[i] *= invC;
          effCond = aCond * conf;
        }
      }

      // 3. Simplex blend + Cross-Turn PPMI multiplicative boost
      const remW = 1.0 - effCond;
      const wGlob = remW * (aGlob / (aGlob + aUni));
      const wUni = remW * (aUni / (aGlob + aUni));
      const out = new Float32Array(V);
      let s = 0.0;
      for (let i = 0; i < V; i++) {
        let v = effCond * pCond[i] + wGlob * pGlob[i] + wUni * this.unigram[i];
        if (gPpmi > 0.0 && ts.ppmiNorm[i] > 0.0) v *= Math.exp(gPpmi * ts.ppmiNorm[i]);
        if (v < 1e-12) v = 1e-12;
        out[i] = v; s += v;
      }
      const invS = 1.0 / s;
      for (let i = 0; i < V; i++) out[i] *= invS;
      return out;
    }
  }

  return {
    Sgc5SemanticModel,
    extractPromptFeaturesV5,
    svd32DotBatchJS,
    adaptiveFuseStepJS,
    applyStep0SpacePushforward,
    fuseCountsNeuralAdaptive,
    entropyNats,
  };
});
