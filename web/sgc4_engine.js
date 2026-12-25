/* SPDX-License-Identifier: MIT
 * ScAGI-Counts-Chat (SGC4) — Pure Client-Side Zero-Matmul JavaScript Engine
 * 100% Pure Counting: ZERO neural networks, ZERO matrix multiplications, ZERO server API.
 * Bit-for-bit verified against Python reference, Pure Rattle (-O3 --no-fallback), and C11 (-Werror).
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.ScagiCountsChatEngine = factory();
  }
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const GLOBAL_ORDERS = [1, 2, 3, 4, 5, 6, 8];
  const GLOBAL_ORDER_W = { 8: 1.60, 6: 1.20, 5: 0.90, 4: 0.65, 3: 0.42, 2: 0.22, 1: 0.08 };
  const COND_ORDER_W = [0.06, 0.45, 2.20, 7.50, 18.0, 36.0, 65.0, 110.0, 180.0];
  const BOS_MARKER = 65535;

  const SLANG_MAP = {
    u: ['you'], ur: ['your'], r: ['are'], y: ['why'], k: ['ok'],
    im: ['i', 'am'], ive: ['i', 'have'], id: ['i', 'would'], ill: ['i', 'will'],
    wht: ['what'], wat: ['what'], whats: ['what', 'is'], wyd: ['what', 'are', 'you', 'doing'],
    hru: ['how', 'are', 'you'], hw: ['how'], doin: ['doing'], goin: ['going'],
    thx: ['thanks'], ty: ['thanks'], pls: ['please'], plz: ['please'],
    rn: ['right', 'now'], bout: ['about'], abt: ['about'], idk: ['i', 'do', 'not', 'know'],
    dont: ['do', 'not'], cant: ['can', 'not'], wont: ['will', 'not'], isnt: ['is', 'not'],
    thats: ['that', 'is'], its: ['it', 'is'], youre: ['you', 'are'], theyre: ['they', 'are'],
    yh: ['yes'], yep: ['yes'], yeah: ['yes'], nah: ['no'], nope: ['no'],
    hey: ['hi'], heya: ['hi'], hiya: ['hi'], yo: ['hi'], sup: ['what', 'is', 'up'],
    gonna: ['going', 'to'], wanna: ['want', 'to'], gotta: ['got', 'to'],
    pic: ['picture'], info: ['information'], fav: ['favorite'], fave: ['favorite'],
    rec: ['recommend'], recs: ['recommend'], suggest: ['recommend'],
  };

  const STOPWORDS = new Set([
    'a', 'an', 'the', 'to', 'of', 'in', 'on', 'at', 'for', 'and', 'or', 'but',
    'is', 'am', 'are', 'was', 'were', 'be', 'been', 'it', 'this', 'that', 'with', 'as',
    'lot', 'lots', 'very', 'really', 'just', 'so', 'too', 'me', 'my',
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
      const lo = t & 0xFF;
      const hi = (t >>> 8) & 0xFF;
      h1 = Math.imul((h1 ^ lo) >>> 0, 16777619) >>> 0;
      h1 = Math.imul((h1 ^ hi) >>> 0, 16777619) >>> 0;
      h2 = Math.imul((h2 ^ hi) >>> 0, 2246822519) >>> 0;
      h2 = Math.imul((h2 ^ lo) >>> 0, 2246822519) >>> 0;
    }
    if (h1 === 0 && h2 === 0) h1 = 1;
    return [h1 >>> 0, h2 >>> 0];
  }

  function normalizeWords(text) {
    const cleaned = (text || '').toLowerCase().replace(/'/g, '');
    const raw = cleaned.match(/[a-z0-9]+/g) || [];
    const out = [];
    for (let i = 0; i < raw.length; i++) {
      const w = raw[i];
      const exp = Object.prototype.hasOwnProperty.call(SLANG_MAP, w) ? SLANG_MAP[w] : null;
      if (exp) {
        for (let j = 0; j < exp.length; j++) out.push(exp[j]);
      } else {
        out.push(w);
      }
      if (out.length >= 64) break;
    }
    return out.slice(0, 64);
  }

  function extractPromptFeatures(userText, prevUserText) {
    // Map keyed by "lo:hi" -> { lo, hi, w, label }
    const map = new Map();
    function addFeat(label, multW) {
      const [lo, hi] = fnv1a64Ascii(label);
      const mk = lo + ':' + hi;
      const cur = map.get(mk);
      if (cur) cur.w += multW;
      else map.set(mk, { lo, hi, w: multW, label });
    }
    function addTurn(txt, mult) {
      const words = normalizeWords(txt);
      if (!words.length) return;
      for (let i = 0; i < words.length; i++) {
        const w = words[i];
        const isStop = STOPWORDS.has(w);
        addFeat('w:' + w, (isStop ? 1.0 : 3.0) * mult);
        if (w.length >= 4 && !isStop) {
          const nTri = Math.min(w.length - 2, 6);
          for (let j = 0; j < nTri; j++) addFeat('c:' + w.slice(j, j + 3), 0.8 * mult);
        }
      }
      for (let i = 0; i < words.length - 1; i++) {
        addFeat('b:' + words[i] + '_' + words[i + 1], 4.0 * mult);
      }
    }
    addTurn(userText, 1.0);
    if (prevUserText) addTurn(prevUserText, 0.35);
    return Array.from(map.values());
  }

  // Exact SGTK OpenAI r50k_base V=4096 Tokenizer
  class SgtkTokenizer {
    constructor(arrayBuffer) {
      const u8 = arrayBuffer instanceof Uint8Array ? arrayBuffer : new Uint8Array(arrayBuffer);
      const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
      if (String.fromCharCode(u8[0], u8[1], u8[2], u8[3]) !== 'SGTK') throw new Error('Bad SGTK magic');
      this.vocabSize = dv.getUint16(6, true);
      this.nMerges = dv.getUint16(8, true);
      this.eosId = dv.getUint16(10, true);
      let off = 12;
      this.byteToId = u8.slice(off, off + 256); off += 256;
      const blobLen = dv.getUint32(off, true); off += 4;
      const metaOff = off; off += this.vocabSize * 3;
      const blob = u8.slice(off, off + blobLen); off += blobLen;
      this.idToBytes = new Array(this.vocabSize);
      for (let i = 0; i < this.vocabSize; i++) {
        const bo = dv.getUint16(metaOff + i * 3, true);
        const bl = u8[metaOff + i * 3 + 2];
        this.idToBytes[i] = blob.slice(bo, bo + bl);
      }
      this.pairToMerge = new Map();
      for (let r = 0; r < this.nMerges; r++) {
        const lid = dv.getUint16(off + r * 4, true);
        const rid = dv.getUint16(off + r * 4 + 2, true);
        this.pairToMerge.set((lid << 16) | rid, 256 + r);
      }
      this.textEncoder = new TextEncoder();
      this.textDecoder = new TextDecoder('utf-8');
    }

    encode(text) {
      const re = /'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+/g;
      const chunks = (text || '').match(re) || [];
      const out = [];
      for (let ci = 0; ci < chunks.length; ci++) {
        const bytes = this.textEncoder.encode(chunks[ci]);
        const toks = [];
        for (let b = 0; b < bytes.length; b++) toks.push(this.byteToId[bytes[b]]);
        while (toks.length > 1) {
          let bestId = 0xFFFF, bestI = -1;
          for (let i = 0; i < toks.length - 1; i++) {
            const mid = this.pairToMerge.get((toks[i] << 16) | toks[i + 1]);
            if (mid !== undefined && mid < bestId) { bestId = mid; bestI = i; }
          }
          if (bestI < 0) break;
          toks[bestI] = bestId;
          toks.splice(bestI + 1, 1);
        }
        for (let i = 0; i < toks.length; i++) out.push(toks[i]);
      }
      return out;
    }

    decode(ids) {
      let total = 0;
      for (let i = 0; i < ids.length; i++) {
        const id = ids[i];
        if (id >= 0 && id < this.vocabSize && id !== this.eosId) total += this.idToBytes[id].length;
      }
      const out = new Uint8Array(total);
      let p = 0;
      for (let i = 0; i < ids.length; i++) {
        const id = ids[i];
        if (id >= 0 && id < this.vocabSize && id !== this.eosId) {
          const b = this.idToBytes[id];
          out.set(b, p); p += b.length;
        }
      }
      return this.textDecoder.decode(out);
    }

    tokenToString(id) {
      if (id === this.eosId) return '<EOS>';
      if (id < 0 || id >= this.vocabSize) return '';
      return this.textDecoder.decode(this.idToBytes[id]);
    }
  }

  // Exact SGC4 Pure-Count Zero-Matmul Chat Engine
  class Sgc4Engine {
    constructor(arrayBuffer) {
      const u8 = arrayBuffer instanceof Uint8Array ? arrayBuffer : new Uint8Array(arrayBuffer);
      const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
      if (String.fromCharCode(u8[0], u8[1], u8[2], u8[3]) !== 'SGC4') throw new Error('Bad SGC4 magic');
      this.version = dv.getUint16(4, true);
      this.V = dv.getUint16(6, true);
      this.eosId = dv.getUint16(8, true);
      this.maxOrder = dv.getUint16(10, true);
      this.topKSlot = dv.getUint16(12, true);
      this.nGlobalSlots = dv.getUint32(16, true);
      this.nFeatSlots = dv.getUint32(20, true);
      this.nTurns = dv.getUint32(24, true);
      this.nPostings = dv.getUint32(28, true);
      this.nReplyTokens = dv.getUint32(32, true);
      this.nPpmiEntries = dv.getUint32(36, true);
      this.avgDocLen = dv.getUint32(40, true) / 256.0;
      this.byteLength = u8.byteLength;

      let pos = 48;
      this.unigram = new Float32Array(this.V);
      for (let i = 0; i < this.V; i++) { this.unigram[i] = dv.getFloat32(pos, true); pos += 4; }

      // Section 2: Global suffix table (20 B/slot)
      const ng = this.nGlobalSlots;
      this.gLo = new Uint32Array(ng);
      this.gHi = new Uint32Array(ng);
      this.gToks = new Uint16Array(ng * 4);
      this.gP8 = new Uint8Array(ng * 4);
      for (let i = 0; i < ng; i++) {
        this.gLo[i] = dv.getUint32(pos, true);
        this.gHi[i] = dv.getUint32(pos + 4, true);
        const b4 = i * 4;
        this.gToks[b4] = dv.getUint16(pos + 8, true);
        this.gToks[b4 + 1] = dv.getUint16(pos + 10, true);
        this.gToks[b4 + 2] = dv.getUint16(pos + 12, true);
        this.gToks[b4 + 3] = dv.getUint16(pos + 14, true);
        this.gP8[b4] = u8[pos + 16];
        this.gP8[b4 + 1] = u8[pos + 17];
        this.gP8[b4 + 2] = u8[pos + 18];
        this.gP8[b4 + 3] = u8[pos + 19];
        pos += 20;
      }

      // Section 3: Feature hash table (24 B/slot)
      const nf = this.nFeatSlots;
      this.fLo = new Uint32Array(nf);
      this.fHi = new Uint32Array(nf);
      this.fIdf = new Float32Array(nf);
      this.fPostLen = new Uint16Array(nf);
      this.fPostOff = new Uint32Array(nf);
      this.fPpmiLen = new Uint16Array(nf);
      this.fPpmiOff = new Uint32Array(nf);
      for (let i = 0; i < nf; i++) {
        this.fLo[i] = dv.getUint32(pos, true);
        this.fHi[i] = dv.getUint32(pos + 4, true);
        this.fIdf[i] = dv.getUint16(pos + 8, true) / 256.0;
        this.fPostLen[i] = dv.getUint16(pos + 10, true);
        this.fPostOff[i] = dv.getUint32(pos + 12, true);
        this.fPpmiLen[i] = dv.getUint16(pos + 16, true);
        this.fPpmiOff[i] = dv.getUint32(pos + 20, true);
        pos += 24;
      }

      // Section 4: Postings
      this.postings = new Uint32Array(this.nPostings);
      for (let i = 0; i < this.nPostings; i++) { this.postings[i] = dv.getUint32(pos, true); pos += 4; }

      // Section 5: Cross-Turn PPMI entries
      this.ppmiEntries = new Uint32Array(this.nPpmiEntries);
      for (let i = 0; i < this.nPpmiEntries; i++) { this.ppmiEntries[i] = dv.getUint32(pos, true); pos += 4; }

      // Section 6: Turn metadata
      this.replyOff = new Uint32Array(this.nTurns);
      this.replyLen = new Uint16Array(this.nTurns);
      this.docLen = new Uint16Array(this.nTurns);
      for (let m = 0; m < this.nTurns; m++) {
        this.replyOff[m] = dv.getUint32(pos, true);
        this.replyLen[m] = dv.getUint16(pos + 4, true);
        this.docLen[m] = dv.getUint16(pos + 6, true);
        pos += 8;
      }

      // Section 7: Packed reply tokens
      this.replyTokens = new Uint16Array(this.nReplyTokens);
      for (let i = 0; i < this.nReplyTokens; i++) { this.replyTokens[i] = dv.getUint16(pos, true); pos += 2; }
    }

    prepareTurn(userText, prevUserText = '', topK = 32, tau = 3.5, avoidTurns = null) {
      const feats = extractPromptFeatures(userText, prevUserText);
      const fMask = this.nFeatSlots - 1;
      const scores = new Map();
      const ppmiAcc = new Float32Array(this.V);
      const k1 = 1.2, b = 0.75;
      const avgDl = Math.max(1.0, this.avgDocLen);
      let matchedFeats = 0;
      const matchedLabels = [];

      for (let fi = 0; fi < feats.length; fi++) {
        const f = feats[fi];
        let slot = f.lo & fMask;
        let found = -1;
        while (true) {
          const klo = this.fLo[slot], khi = this.fHi[slot];
          if (klo === 0 && khi === 0) break;
          if (klo === f.lo && khi === f.hi) { found = slot; break; }
          slot = (slot + 1) & fMask;
        }
        if (found < 0) continue;
        matchedFeats++;
        const idf = this.fIdf[found];
        if (f.label.startsWith('w:') || f.label.startsWith('b:')) {
          matchedLabels.push({ label: f.label, idf, w: f.w * idf });
        }
        const po = this.fPostOff[found], pl = this.fPostLen[found];
        for (let idx = po; idx < po + pl; idx++) {
          const packed = this.postings[idx];
          const m = packed & 0xFFFFFF;
          const tf = packed >>> 24;
          const dl = this.docLen[m];
          const bm25 = idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avgDl));
          scores.set(m, (scores.get(m) || 0.0) + f.w * bm25);
        }
        const mo = this.fPpmiOff[found], ml = this.fPpmiLen[found];
        for (let idx = mo; idx < mo + ml; idx++) {
          const packed = this.ppmiEntries[idx];
          const rtok = packed & 0xFFFF;
          const pq = (packed >>> 16) / 256.0;
          ppmiAcc[rtok] += f.w * idf * pq;
        }
      }

      if (avoidTurns && avoidTurns.size) {
        avoidTurns.forEach(am => { if (scores.has(am)) scores.set(am, scores.get(am) * 0.15); });
      }

      const items = Array.from(scores.entries());
      items.sort((a, c) => (c[1] !== a[1] ? c[1] - a[1] : a[0] - c[0]));
      const top = items.slice(0, topK);
      let sMax = 0.0;
      const topTurns = [];
      if (top.length > 0) {
        sMax = top[0][1];
        let esum = 1e-12;
        const exps = new Float64Array(top.length);
        for (let i = 0; i < top.length; i++) {
          const e = Math.exp(Math.max(-40.0, (top[i][1] - sMax) / tau));
          exps[i] = e; esum += e;
        }
        for (let i = 0; i < top.length; i++) {
          topTurns.push({ m: top[i][0], sc: top[i][1], w: exps[i] / esum });
        }
      }

      let pmax = 0.0;
      for (let i = 0; i < this.V; i++) if (ppmiAcc[i] > pmax) pmax = ppmiAcc[i];
      const ppmiNorm = new Float32Array(this.V);
      if (pmax > 0.0) {
        const inv = 1.0 / (pmax + 1e-6);
        for (let i = 0; i < this.V; i++) ppmiNorm[i] = ppmiAcc[i] * inv;
      }

      matchedLabels.sort((a, c) => c.w - a.w);
      return {
        topTurns, sMax, matchedFeats, totalFeats: feats.length,
        ppmiNorm, topMatchedFeatures: matchedLabels.slice(0, 8),
      };
    }

    predictNext(turnState, replyPrefix, opts = {}) {
      const alphaCond = opts.alphaCond !== undefined ? opts.alphaCond : 0.58;
      const alphaGlob = opts.alphaGlob !== undefined ? opts.alphaGlob : 0.38;
      const alphaUni = opts.alphaUni !== undefined ? opts.alphaUni : 0.04;
      const gammaPpmi = opts.gammaPpmi !== undefined ? opts.gammaPpmi : 0.95;

      const V = this.V, EOS = this.eosId;
      const seq = new Uint16Array(replyPrefix.length + 1);
      seq[0] = BOS_MARKER;
      for (let i = 0; i < replyPrefix.length; i++) seq[i + 1] = replyPrefix[i];
      const seqLen = seq.length;

      // 1. Global Suffix Counts (Orders 1..8)
      const pGlob = new Float32Array(V);
      const gMask = this.nGlobalSlots - 1;
      let totalW = 0.0;
      for (let oi = 0; oi < GLOBAL_ORDERS.length; oi++) {
        const o = GLOBAL_ORDERS[oi];
        if (seqLen < o) continue;
        const [lo, hi] = ctxHashLoHi(o, seq, seqLen - o, o);
        let slot = lo & gMask, found = -1;
        while (true) {
          const klo = this.gLo[slot], khi = this.gHi[slot];
          if (klo === 0 && khi === 0) break;
          if (klo === lo && khi === hi) { found = slot; break; }
          slot = (slot + 1) & gMask;
        }
        if (found < 0) continue;
        const ow = GLOBAL_ORDER_W[o];
        totalW += ow;
        const b4 = found * 4;
        for (let j = 0; j < 4; j++) {
          const q = this.gP8[b4 + j];
          if (q > 0) pGlob[this.gToks[b4 + j]] += ow * (q / 255.0);
        }
      }
      let gSum = 0.0;
      if (totalW > 0.0) {
        const inv = 1.0 / totalW;
        for (let i = 0; i < V; i++) { pGlob[i] *= inv; gSum += pGlob[i]; }
      }
      const rem = Math.max(0.0, 1.0 - gSum);
      for (let i = 0; i < V; i++) pGlob[i] += rem * this.unigram[i];

      // 2. Prompt-Conditioned Top-K Continuation Counts
      const pCond = new Float32Array(V);
      let effCond = 0.0;
      if (turnState.topTurns.length > 0) {
        const conf = 1.0 / (1.0 + Math.exp(-(turnState.sMax - 14.0) / 8.0));
        for (let ti = 0; ti < turnState.topTurns.length; ti++) {
          const tr = turnState.topTurns[ti];
          const roff = this.replyOff[tr.m], rlen = this.replyLen[tr.m], wm = tr.w;
          const baseV = wm * COND_ORDER_W[0] / Math.max(1.0, rlen);
          for (let pi = 0; pi < rlen; pi++) pCond[this.replyTokens[roff + pi]] += baseV;
          if (replyPrefix.length === 0) {
            pCond[this.replyTokens[roff]] += wm * 4.5;
          } else {
            for (let pi = 1; pi <= rlen; pi++) {
              let mlen = 0;
              while (mlen < 8 && mlen < seqLen && mlen < pi) {
                const srcTok = (pi - 1 - mlen === 0) ? BOS_MARKER : this.replyTokens[roff + pi - 2 - mlen];
                if (srcTok !== seq[seqLen - 1 - mlen]) break;
                mlen++;
              }
              if (mlen > 0) {
                const nxtTok = (pi === rlen + 1) ? EOS : this.replyTokens[roff + pi - 1];
                const posBonus = (pi === seqLen) ? 1.45 : 1.0;
                pCond[nxtTok] += wm * COND_ORDER_W[mlen] * posBonus;
              }
            }
            // Check end-of-reply EOS match (pi = rlen + 1)
            let mlenEnd = 0;
            const piEnd = rlen + 1;
            while (mlenEnd < 8 && mlenEnd < seqLen && mlenEnd < piEnd) {
              const srcTok = (piEnd - 1 - mlenEnd === 0) ? BOS_MARKER : this.replyTokens[roff + piEnd - 2 - mlenEnd];
              if (srcTok !== seq[seqLen - 1 - mlenEnd]) break;
              mlenEnd++;
            }
            if (mlenEnd > 0) {
              const posBonus = (piEnd === seqLen) ? 1.45 : 1.0;
              pCond[EOS] += wm * COND_ORDER_W[mlenEnd] * posBonus;
            }
          }
        }
        let cSum = 0.0;
        for (let i = 0; i < V; i++) cSum += pCond[i];
        if (cSum > 0.0) {
          const invC = 1.0 / cSum;
          for (let i = 0; i < V; i++) pCond[i] *= invC;
          effCond = alphaCond * conf;
        }
      }

      // 3. Blend simplex + Cross-Turn PPMI Bayes boost
      const remW = 1.0 - effCond;
      const wGlob = remW * (alphaGlob / (alphaGlob + alphaUni));
      const wUni = remW * (alphaUni / (alphaGlob + alphaUni));
      const probs = new Float32Array(V);
      let pSum = 0.0;
      const ppmiN = turnState.ppmiNorm;
      for (let i = 0; i < V; i++) {
        let v = effCond * pCond[i] + wGlob * pGlob[i] + wUni * this.unigram[i];
        if (gammaPpmi > 0.0) v *= Math.exp(gammaPpmi * ppmiN[i]);
        if (v < 1e-12) v = 1e-12;
        probs[i] = v; pSum += v;
      }
      const invP = 1.0 / pSum;
      for (let i = 0; i < V; i++) probs[i] *= invP;
      return { probs, effCond, pCond, pGlob };
    }

    decodeTurnReply(tok, m) {
      const roff = this.replyOff[m], rlen = this.replyLen[m];
      const ids = [];
      for (let i = 0; i < rlen; i++) ids.push(this.replyTokens[roff + i]);
      return tok.decode(ids);
    }
  }

  function createRng(seed) {
    let s = (seed >>> 0) || 2026;
    return function () {
      s = (s + 0x6D2B79F5) >>> 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  return { SgtkTokenizer, Sgc4Engine, extractPromptFeatures, normalizeWords, createRng };
});
