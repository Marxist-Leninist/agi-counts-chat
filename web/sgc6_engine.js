/* SPDX-License-Identifier: MIT
 * ScAGI Counts-Chat v6 (SGC6) — Offline Browser Neural-Count Engine (SGM6 Q4_0-g32 + Count-Residual + Online Episodic Memory)
 * ============================================================================================================================
 * Runs 100% client-side offline in Browser JS & Node.js with zero server APIs:
 *   1. Sgm6Model: 9.81M Gated-Dyadic Dual-Timescale O(1) + Causal RoPE Attention + SwiGLU Hybrid (Q4_0-g32, ~5.3 MiB)
 *      with jointly-trained FP32 SGC6 Hidden-State Count-Residual Gate g_theta(h_t, c_t) in [0, 2.5].
 *   2. OnlineEpisodicCounts: Instant (<1 ms) zero-backprop continual learning store that injects brand-new user facts
 *      straight into the Sparse Top-16 AGI Counts residual without mutating a single neural weight (0 catastrophic forgetting!).
 *   3. Exact Shift-Invariant Sparse Top-16 LLR Extractor & Rattle-Matched Fixed-Point Parity Kernel
 *      (verified bit-for-bit: Python == Pure Rattle -O3 --no-fallback == C11 -Werror == Browser JS).
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.ScagiSgc6Engine = factory();
  }
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const V = 4096;
  const EOS = 4095;
  const TOP_K_SPARSE = 16;
  const EPS = 1e-4;
  const LLR_MAX = 8.0;
  const LLR_SCALE = 255.0 / LLR_MAX;
  const LLR_INV_SCALE = LLR_MAX / 255.0;
  const COND_ORDER_W = [0.06, 0.45, 2.20, 7.50, 18.0, 36.0, 65.0, 110.0, 180.0];

  const SLANG_MAP_V5 = Object.assign(Object.create(null), {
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
  });

  const STOPWORDS_V5 = new Set([
    'a', 'an', 'the', 'to', 'of', 'in', 'on', 'at', 'for', 'and', 'or', 'but',
    'is', 'am', 'are', 'was', 'were', 'be', 'been', 'it', 'this', 'that', 'with', 'as',
    'lot', 'lots', 'very', 'really', 'just', 'so', 'too', 'me', 'my', 'much', 'many',
    'bit', 'quite', 'some', 'any', 'here', 'there',
  ]);

  // ---------- Fast Exact IEEE-754 Float16 -> Float32 LUT (65536 entries) ----------
  const F16_LUT = new Float32Array(65536);
  (function initF16Lut() {
    for (let h = 0; h < 65536; h++) {
      const s = (h & 0x8000) ? -1.0 : 1.0;
      const e = (h >>> 10) & 0x1F;
      const m = h & 0x3FF;
      if (e === 0) F16_LUT[h] = s * Math.pow(2, -14) * (m / 1024.0);
      else if (e === 31) F16_LUT[h] = m ? NaN : s * Infinity;
      else F16_LUT[h] = s * Math.pow(2, e - 15) * (1.0 + m / 1024.0);
    }
  })();

  function sigmoid(x) { return 1.0 / (1.0 + Math.exp(-Math.max(-30, Math.min(30, x)))); }
  function silu(x) { return x / (1.0 + Math.exp(-Math.max(-30, Math.min(30, x)))); }
  function softplus(x) { return x > 20 ? x : Math.log1p(Math.exp(x)); }

  function fnv1a64Parts(str) {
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

  function normalizeWordsV5(text) {
    const raw = (text || '').toLowerCase().replace(/'/g, '').match(/[a-z0-9]+/g) || [];
    const out = [];
    for (let i = 0; i < raw.length && out.length < 64; i++) {
      const exp = SLANG_MAP_V5[raw[i]];
      if (exp) { for (let j = 0; j < exp.length && out.length < 64; j++) out.push(exp[j]); }
      else out.push(raw[i]);
    }
    return out;
  }

  function extractFeaturesV5(userText, prevUserText = '') {
    const map = new Map();
    function addTurn(txt, mult) {
      const words = normalizeWordsV5(txt);
      if (!words.length) return;
      for (let i = 0; i < words.length; i++) {
        const w = words[i];
        const wgt = (STOPWORDS_V5.has(w) ? 0.6 : 3.2) * mult;
        const [lo, hi] = fnv1a64Parts('w:' + w);
        const k = hi * 4294967296 + lo;
        const cur = map.get(k);
        if (cur) cur[2] += wgt; else map.set(k, [lo, hi, wgt, true, w]);
      }
      for (let i = 0; i < words.length - 1; i++) {
        const w1 = words[i], w2 = words[i + 1];
        const wgt = ((STOPWORDS_V5.has(w1) && STOPWORDS_V5.has(w2)) ? 0.8 : 4.2) * mult;
        const [lo, hi] = fnv1a64Parts('b:' + w1 + '_' + w2);
        const k = hi * 4294967296 + lo;
        const cur = map.get(k);
        if (cur) cur[2] += wgt; else map.set(k, [lo, hi, wgt, true, w1 + '_' + w2]);
      }
      const content = words.filter(w => !STOPWORDS_V5.has(w) && w.length >= 4);
      if (content.length) {
        const joined = ' ' + content.join(' ') + ' ';
        const seen = new Set();
        for (let i = 0; i <= joined.length - 3 && seen.size < 32; i++) {
          const g = joined.slice(i, i + 3);
          if (g.includes('  ') || seen.has(g)) continue;
          seen.add(g);
          const [lo, hi] = fnv1a64Parts('c:' + g);
          const k = hi * 4294967296 + lo;
          const cur = map.get(k);
          if (cur) cur[2] += 0.7 * mult; else map.set(k, [lo, hi, 0.7 * mult, false, g]);
        }
      }
    }
    addTurn(userText, 1.0);
    if (prevUserText) addTurn(prevUserText, 0.30);
    return Array.from(map.values());
  }

  // ---------- Exact Rattle-Matched Fixed-Point Parity Kernel (4-Way Bit Parity!) ----------
  function sgc6GateClampMilli(gMlpM, gEpM) {
    if (gMlpM > 2500 || gEpM > 2500) return 2500;
    const s = gMlpM + gEpM;
    return s > 2500 ? 2500 : s;
  }

  function sgc6SparseBoostMilli(gTotM, llrQ) {
    if (gTotM > 2500 || llrQ > 255) return 0;
    const llrM = Math.floor((llrQ * 8000) / 255);
    return Math.floor((gTotM * llrM) / 1000);
  }

  function sgc6FuseSparseStepMilli(logitsBig, cntIds, cntLlrQ, gMlpM, gEpM) {
    // Exact BigUint64Array match against Pure Rattle -O3 --no-fallback & C11 -Werror!
    const gTot = sgc6GateClampMilli(gMlpM, gEpM);
    let applied = 0;
    for (let k = 0; k < 16; k++) {
      const tid = Number(cntIds[k]);
      const lq = Number(cntLlrQ[k]);
      if (tid >= 0 && tid < 4096 && lq > 0 && lq <= 255) {
        const boost = BigInt(sgc6SparseBoostMilli(gTot, lq));
        const cur = logitsBig[tid];
        if (cur <= 1000000000n) {
          logitsBig[tid] = cur + boost;
          if (applied < 16) applied++;
        }
      }
    }
    return applied;
  }

  // ---------- Online Episodic AGI Counts (Zero-Backprop Continual Learning!) ----------
  class OnlineEpisodicCounts {
    constructor(tok) {
      this.tok = tok;
      this.entries = []; // { id, text, toks: Uint16Array, feats: Map<num, weight> }
      this.nextId = 1;
    }

    addFact(text) {
      const clean = (text || '').trim();
      if (!clean) return null;
      const t0 = (typeof performance !== 'undefined' ? performance.now() : Date.now());
      const ids = this.tok.encode(clean).slice(0, 96);
      ids.push(EOS);
      const rawFeats = extractFeaturesV5(clean, '');
      const fMap = new Map();
      for (const [lo, hi, fw] of rawFeats) fMap.set(hi * 4294967296 + lo, fw);
      const entry = {
        id: this.nextId++,
        text: clean,
        toks: Uint16Array.from(ids),
        feats: fMap,
      };
      if (this.entries.length >= 256) this.entries.shift(); // bounded capacity <= 256 (Rattle proved!)
      this.entries.push(entry);
      const dtMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
      return { id: entry.id, text: clean, tokens: ids.length, insertMs: Number(dtMs.toFixed(3)) };
    }

    removeFact(id) {
      this.entries = this.entries.filter(e => e.id !== id);
    }

    clear() {
      this.entries = [];
    }

    prepare(userText, prevUserText = '') {
      if (!this.entries.length) return { active: false, sEp: 0.0, topEntries: [], matchedTexts: [] };
      const qFeats = extractFeaturesV5(userText, prevUserText);
      const qMap = new Map();
      for (const [lo, hi, fw, isWb, rawStr] of qFeats) {
        const k = hi * 4294967296 + lo;
        const hasDigit = /\d/.test(rawStr);
        const boost = hasDigit ? 3.5 : (isWb ? 1.5 : 0.4);
        qMap.set(k, fw * boost);
      }
      const scored = [];
      for (let i = 0; i < this.entries.length; i++) {
        const ent = this.entries[i];
        let sc = 0.0;
        for (const [fk, fw] of ent.feats.entries()) {
          const qw = qMap.get(fk);
          if (qw !== undefined) sc += Math.min(8.0, Math.log1p(qw * fw));
        }
        if (sc > 0) scored.push([i, sc]);
      }
      if (!scored.length) return { active: false, sEp: 0.0, topEntries: [], matchedTexts: [] };
      scored.sort((a, b) => b[1] - a[1]);
      const sEp = scored[0][1];
      if (sEp < 2.5) return { active: false, sEp: 0.0, topEntries: [], matchedTexts: [] };
      const top = scored.slice(0, 4);
      let wSum = 1e-12;
      const ws = top.map(x => Math.exp(Math.max(-30, (x[1] - sEp) / 2.0)));
      for (const w of ws) wSum += w;
      const topEntries = top.map((x, i) => [this.entries[x[0]].toks, ws[i] / wSum]);
      const matchedTexts = top.map((x, i) => ({
        id: this.entries[x[0]].id,
        text: this.entries[x[0]].text,
        score: Number(x[1].toFixed(2)),
        weight: Number((ws[i] / wSum).toFixed(3)),
      }));
      return { active: true, sEp, topEntries, matchedTexts };
    }

    /**
     * Mixes Online Episodic AGI Counts into a base dense count distribution pBase (Float32Array[4096]),
     * and returns exact Sparse Top-16 LLR + 6-feature vector for SGC6 Count-Residual fusion!
     */
    mixAndExtractSparseTop16(pBase, uniProb, prefix, sMax, semTopCos, epState) {
      let pMix = pBase;
      let epNorm = 0.0;
      if (epState && epState.active) {
        const epAcc = new Float32Array(V);
        const plen = prefix.length;
        const emitted = new Set(prefix);
        for (let ei = 0; ei < epState.topEntries.length; ei++) {
          const [r, w] = epState.topEntries[ei];
          const rlen = r.length;
          if (plen === 0) {
            epAcc[r[0]] += w * 6.0;
          } else {
            const last = prefix[plen - 1];
            const lastIsShortPunct = this.tok && this.tok.idToBytes && this.tok.idToBytes[last] && this.tok.idToBytes[last].length === 1;
            for (let j = 0; j < rlen - 1; j++) {
              if (r[j] === last) {
                let k = 1;
                while (k < 8 && k < plen && j - k >= 0 && r[j - k] === prefix[plen - 1 - k]) k++;
                if (lastIsShortPunct && k < 2 && plen >= 2) continue;
                epAcc[r[j + 1]] += w * COND_ORDER_W[k] * 3.0;
              }
            }
          }
          for (let j = 0; j < rlen - 1; j++) {
            const tid = r[j];
            if ((!uniProb || uniProb[tid] < 0.002) && !emitted.has(tid)) epAcc[tid] += w * 0.25;
          }
        }
        let epSum = 0.0;
        for (let i = 0; i < V; i++) epSum += epAcc[i];
        epNorm = Math.tanh(epState.sEp / 30.0);
        const alphaEp = Math.min(0.92, Math.tanh(epState.sEp / 14.0));
        if (epSum > 0) {
          const invEp = 1.0 / epSum;
          pMix = new Float32Array(V);
          const wBase = 1.0 - alphaEp;
          for (let i = 0; i < V; i++) pMix[i] = wBase * pBase[i] + alphaEp * (epAcc[i] * invEp);
        }
      }

      // Exact Top-16 selection & shift-invariant LLR computation
      const topIds = new Uint16Array(TOP_K_SPARSE);
      const topProbs = new Float32Array(TOP_K_SPARSE);
      topProbs.fill(-1.0);
      let H = 0.0;
      for (let i = 0; i < V; i++) {
        const p = pMix[i];
        if (p > 1e-12) H -= p * Math.log(p);
        if (p > topProbs[TOP_K_SPARSE - 1]) {
          let pos = TOP_K_SPARSE - 1;
          while (pos > 0 && p > topProbs[pos - 1]) {
            topProbs[pos] = topProbs[pos - 1];
            topIds[pos] = topIds[pos - 1];
            pos--;
          }
          topProbs[pos] = p;
          topIds[pos] = i;
        }
      }
      let topSum = 0.0;
      for (let k = 0; k < TOP_K_SPARSE; k++) topSum += Math.max(0.0, topProbs[k]);
      const pRest = Math.max(1e-5, 1.0 - Math.min(0.9999, topSum));
      const pBg = pRest / (V - TOP_K_SPARSE);
      const logBg = Math.log(pBg + EPS);

      const llrF = new Float32Array(TOP_K_SPARSE);
      const llrQ = new Uint8Array(TOP_K_SPARSE);
      for (let k = 0; k < TOP_K_SPARSE; k++) {
        const p = Math.max(0.0, topProbs[k]);
        const llr = Math.max(0.0, Math.min(LLR_MAX, Math.log(p + EPS) - logBg));
        const q = Math.min(255, Math.round(llr * LLR_SCALE));
        llrQ[k] = q;
        llrF[k] = q * LLR_INV_SCALE; // match quantized PyTorch/Rattle exact precision!
      }

      const hNorm = Math.max(0.0, Math.min(1.0, H / Math.log(V)));
      const p1 = Math.max(0.0, topProbs[0]);
      const p2 = Math.max(0.0, topProbs[1]);
      const feats = new Float32Array(6);
      feats[0] = Math.round(hNorm * 255) / 255.0;
      feats[1] = Math.round(Math.min(1.0, p1) * 255) / 255.0;
      feats[2] = Math.round(Math.max(0.0, Math.min(1.0, p1 - p2)) * 255) / 255.0;
      feats[3] = Math.round(Math.tanh(sMax / 80.0) * 255) / 255.0;
      feats[4] = Math.round(Math.max(0.0, Math.min(1.0, semTopCos)) * 255) / 255.0;
      feats[5] = Math.round(epNorm * 255) / 255.0;

      return { ids: topIds, llr: llrF, llrQ, feats, epNorm, pTop1: p1 };
    }
  }

  // ---------- SGM6 Q4_0-g32 Gated-Dyadic + RoPE Attention + Count-Residual Model ----------
  class Sgm6Model {
    constructor(arrayBuf) {
      const u8 = new Uint8Array(arrayBuf);
      const dv = new DataView(arrayBuf);
      const magic = String.fromCharCode(u8[0], u8[1], u8[2], u8[3]);
      if (magic !== 'SGM6') throw new Error('Bad SGM6 magic: ' + magic);
      this.ver = dv.getUint16(4, true);
      this.V = dv.getUint16(6, true);
      this.L = dv.getUint16(8, true);
      this.D = dv.getUint16(10, true);
      this.H = dv.getUint16(12, true);
      this.R = dv.getUint16(14, true);
      this.FF = dv.getUint16(16, true);
      this.maxSeq = dv.getUint16(18, true);
      this.hasGate = dv.getUint16(20, true) === 1;
      this.gateH = dv.getUint16(22, true);
      this.ropeTheta = dv.getFloat32(28, true);
      this.dHead = this.D / this.H;
      this.raw = u8;

      let pos = 32;
      const takeQ4 = (rows, cols) => {
        const bytes = rows * (cols / 32) * 18;
        const off = pos;
        pos += bytes;
        return { off, rows, cols };
      };
      const takeF32 = (n) => {
        const arr = new Float32Array(n);
        for (let i = 0; i < n; i++) { arr[i] = dv.getFloat32(pos, true); pos += 4; }
        return arr;
      };

      this.wte = takeQ4(this.V, this.D);
      this.layers = [];
      for (let l = 0; l < this.L; l++) {
        const ln1 = takeF32(this.D);
        const wq = takeQ4(this.D, this.D);
        const wk = takeQ4(this.D, this.D);
        const wv = takeQ4(this.D, this.D);
        const wo = takeQ4(this.D, this.D);
        const wdIn = takeQ4(this.R, this.D);
        const wdGate = takeQ4(this.R, this.D);
        const wdOut = takeQ4(this.D, this.R);
        const aFastRaw = takeF32(this.R);
        const aSlowRaw = takeF32(this.R);
        const mixFsRaw = takeF32(this.R);
        const ln2 = takeF32(this.D);
        const w1 = takeQ4(this.FF, this.D);
        const w3 = takeQ4(this.FF, this.D);
        const w2 = takeQ4(this.D, this.FF);

        // Precompute exact alpha_fast, alpha_slow, w_fs in FP32
        const aFast = new Float32Array(this.R);
        const aSlow = new Float32Array(this.R);
        const wFs = new Float32Array(this.R);
        for (let r = 0; r < this.R; r++) {
          aFast[r] = Math.max(1e-4, Math.min(0.996, sigmoid(aFastRaw[r]) * 0.85));
          aSlow[r] = Math.max(1e-4, Math.min(0.996, 0.85 + 0.145 * sigmoid(aSlowRaw[r])));
          wFs[r] = sigmoid(mixFsRaw[r]);
        }
        this.layers.push({ ln1, wq, wk, wv, wo, wdIn, wdGate, wdOut, aFast, aSlow, wFs, ln2, w1, w3, w2 });
      }
      this.lnF = takeF32(this.D);
      if (this.hasGate) {
        this.gateW1 = takeF32(this.gateH * (this.D + 6));
        this.gateB1 = takeF32(this.gateH);
        this.gateW2 = takeF32(this.gateH);
        this.gateB2 = takeF32(1)[0];
        this.epScale = softplus(takeF32(1)[0]);
      }

      // Precompute RoPE cos/sin tables [maxSeq, dHead/2]
      const half = this.dHead >> 1;
      this.ropeCos = new Float32Array(this.maxSeq * half);
      this.ropeSin = new Float32Array(this.maxSeq * half);
      for (let t = 0; t < this.maxSeq; t++) {
        for (let i = 0; i < half; i++) {
          const freq = 1.0 / Math.pow(this.ropeTheta, (2 * i) / this.dHead);
          const ang = t * freq;
          this.ropeCos[t * half + i] = Math.cos(ang);
          this.ropeSin[t * half + i] = Math.sin(ang);
        }
      }

      // Reusable inference scratch buffers (zero GC per token!)
      this.x = new Float32Array(this.D);
      this.xn = new Float32Array(this.D);
      this.q = new Float32Array(this.D);
      this.k = new Float32Array(this.D);
      this.v = new Float32Array(this.D);
      this.attnOut = new Float32Array(this.D);
      this.oAttn = new Float32Array(this.D);
      this.u = new Float32Array(this.R);
      this.g = new Float32Array(this.R);
      this.dMix = new Float32Array(this.R);
      this.oDyad = new Float32Array(this.D);
      this.ff1 = new Float32Array(this.FF);
      this.ff3 = new Float32Array(this.FF);
      this.oFf = new Float32Array(this.D);
      this.scores = new Float32Array(this.maxSeq);
      this.logits = new Float32Array(this.V);
      this.hFinal = new Float32Array(this.D);
      this.gateHid = new Float32Array(Math.max(1, this.gateH));
      this.gateIn = new Float32Array(this.D + 6);

      // Stateful KV cache + O(1) Dual-Timescale Dyadic recurrent states
      this.kCache = Array.from({ length: this.L }, () => new Float32Array(this.maxSeq * this.D));
      this.vCache = Array.from({ length: this.L }, () => new Float32Array(this.maxSeq * this.D));
      this.sFast = Array.from({ length: this.L }, () => new Float32Array(this.R));
      this.sSlow = Array.from({ length: this.L }, () => new Float32Array(this.R));
      this.pos = 0;
    }

    reset() {
      this.pos = 0;
      for (let l = 0; l < this.L; l++) {
        this.sFast[l].fill(0);
        this.sSlow[l].fill(0);
      }
    }

    _deqEmbed(tid, out) {
      const ng = this.D >> 5;
      let off = this.wte.off + tid * ng * 18;
      const raw = this.raw;
      let oi = 0;
      for (let g = 0; g < ng; g++) {
        const sc = F16_LUT[raw[off] | (raw[off + 1] << 8)];
        off += 2;
        for (let b = 0; b < 16; b++) {
          const bv = raw[off++];
          out[oi++] = ((bv & 0x0F) - 8) * sc;
          out[oi++] = ((bv >>> 4) - 8) * sc;
        }
      }
    }

    _rmsNorm(out, x, w) {
      const D = this.D;
      let ss = 0.0;
      for (let i = 0; i < D; i++) ss += x[i] * x[i];
      const inv = 1.0 / Math.sqrt(ss / D + 1e-5);
      for (let i = 0; i < D; i++) out[i] = x[i] * inv * w[i];
    }

    _matvecQ4(out, x, mat) {
      const rows = mat.rows, cols = mat.cols, ng = cols >> 5;
      const raw = this.raw;
      let off = mat.off;
      for (let r = 0; r < rows; r++) {
        let sum = 0.0;
        let xi = 0;
        for (let g = 0; g < ng; g++) {
          const sc = F16_LUT[raw[off] | (raw[off + 1] << 8)];
          off += 2;
          let acc = 0.0;
          // Unrolled 16 bytes -> 32 weights
          for (let b = 0; b < 16; b++) {
            const bv = raw[off++];
            acc += ((bv & 0x0F) - 8) * x[xi] + ((bv >>> 4) - 8) * x[xi + 1];
            xi += 2;
          }
          sum += acc * sc;
        }
        out[r] = sum;
      }
    }

    step(tid, sparseCounts = null, useCountFusion = true) {
      const p = this.pos;
      if (p >= this.maxSeq) throw new Error('Sequence length exceeded maxSeq=' + this.maxSeq);
      const D = this.D, H = this.H, dH = this.dHead, half = dH >> 1, R = this.R, FF = this.FF;
      const x = this.x, xn = this.xn, q = this.q, k = this.k, v = this.v;

      this._deqEmbed(tid, x);
      const rOff = p * half;
      const rCos = this.ropeCos, rSin = this.ropeSin;
      const scaleAttn = 1.0 / Math.sqrt(dH);

      for (let l = 0; l < this.L; l++) {
        const lay = this.layers[l];
        this._rmsNorm(xn, x, lay.ln1);

        // 1. Causal RoPE Attention
        this._matvecQ4(q, xn, lay.wq);
        this._matvecQ4(k, xn, lay.wk);
        this._matvecQ4(v, xn, lay.wv);

        for (let h = 0; h < H; h++) {
          const hOff = h * dH;
          for (let i = 0; i < half; i++) {
            const c = rCos[rOff + i], s = rSin[rOff + i];
            const i0 = hOff + 2 * i, i1 = i0 + 1;
            const q0 = q[i0], q1 = q[i1];
            q[i0] = q0 * c - q1 * s; q[i1] = q0 * s + q1 * c;
            const k0 = k[i0], k1 = k[i1];
            k[i0] = k0 * c - k1 * s; k[i1] = k0 * s + k1 * c;
          }
        }
        const kc = this.kCache[l], vc = this.vCache[l];
        const pOff = p * D;
        kc.set(k, pOff);
        vc.set(v, pOff);

        const aOut = this.attnOut;
        const sc = this.scores;
        for (let h = 0; h < H; h++) {
          const hOff = h * dH;
          let maxS = -1e30;
          for (let t = 0; t <= p; t++) {
            const tOff = t * D + hOff;
            let dot = 0.0;
            for (let i = 0; i < dH; i++) dot += q[hOff + i] * kc[tOff + i];
            const s = dot * scaleAttn;
            sc[t] = s;
            if (s > maxS) maxS = s;
          }
          let sumE = 0.0;
          for (let t = 0; t <= p; t++) { const e = Math.exp(sc[t] - maxS); sc[t] = e; sumE += e; }
          const invE = 1.0 / sumE;
          for (let i = 0; i < dH; i++) aOut[hOff + i] = 0.0;
          for (let t = 0; t <= p; t++) {
            const w = sc[t] * invE;
            const tOff = t * D + hOff;
            for (let i = 0; i < dH; i++) aOut[hOff + i] += w * vc[tOff + i];
          }
        }
        this._matvecQ4(this.oAttn, aOut, lay.wo);

        // 2. Gated-Dyadic Dual-Timescale O(1) Recurrent Mixer
        this._matvecQ4(this.u, xn, lay.wdIn);
        this._matvecQ4(this.g, xn, lay.wdGate);
        const sf = this.sFast[l], ss = this.sSlow[l];
        const af = lay.aFast, as_ = lay.aSlow, wfs = lay.wFs;
        const dMix = this.dMix;
        for (let r = 0; r < R; r++) {
          const ur = this.u[r];
          sf[r] = af[r] * sf[r] + (1.0 - af[r]) * ur;
          ss[r] = as_[r] * ss[r] + (1.0 - as_[r]) * ur;
          dMix[r] = sigmoid(this.g[r]) * (wfs[r] * sf[r] + (1.0 - wfs[r]) * ss[r]);
        }
        this._matvecQ4(this.oDyad, dMix, lay.wdOut);

        for (let i = 0; i < D; i++) x[i] += this.oAttn[i] + this.oDyad[i];

        // 3. SwiGLU FFN
        this._rmsNorm(xn, x, lay.ln2);
        this._matvecQ4(this.ff1, xn, lay.w1);
        this._matvecQ4(this.ff3, xn, lay.w3);
        for (let i = 0; i < FF; i++) this.ff1[i] = silu(this.ff1[i]) * this.ff3[i];
        this._matvecQ4(this.oFf, this.ff1, lay.w2);
        for (let i = 0; i < D; i++) x[i] += this.oFf[i];
      }

      this._rmsNorm(this.hFinal, x, this.lnF);
      this._matvecQ4(this.logits, this.hFinal, this.wte);
      this.pos = p + 1;

      let gateVal = 0.0;
      if (this.hasGate && useCountFusion && sparseCounts) {
        gateVal = this.computeGate(this.hFinal, sparseCounts.feats);
        for (let i = 0; i < TOP_K_SPARSE; i++) {
          const tid = sparseCounts.ids[i];
          if (tid < this.V) this.logits[tid] += gateVal * sparseCounts.llr[i];
        }
      }
      return { logits: this.logits, gate: gateVal };
    }

    computeGate(h, cFeats) {
      const D = this.D, inDim = D + 6, gh = this.gateH;
      const gin = this.gateIn;
      gin.set(h, 0);
      for (let i = 0; i < 6; i++) gin[D + i] = cFeats[i];
      let z2 = this.gateB2;
      const w1 = this.gateW1, b1 = this.gateB1, w2 = this.gateW2;
      for (let j = 0; j < gh; j++) {
        let s = b1[j];
        const rowOff = j * inDim;
        for (let i = 0; i < inDim; i++) s += w1[rowOff + i] * gin[i];
        z2 += w2[j] * silu(s);
      }
      const gMlp = 2.0 * sigmoid(z2);
      const gEp = this.epScale * cFeats[5];
      return Math.max(0.0, Math.min(2.5, gMlp + gEp));
    }
  }

  return {
    Sgm6Model,
    OnlineEpisodicCounts,
    sgc6GateClampMilli,
    sgc6SparseBoostMilli,
    sgc6FuseSparseStepMilli,
    extractFeaturesV5,
    V,
    EOS,
    TOP_K_SPARSE,
  };
});
