#!/usr/bin/env node
/**
 * ScAGI Counts-Chat v6 (SGC6) — Fast SharedArrayBuffer Multi-Worker 2-Fold OOF AGI Counts Builder
 * ===============================================================================================
 * Builds Fold0 & Fold1 compact SGC4-format tables ONCE on the main thread (~12s), then shares them
 * zero-copy via SharedArrayBuffer across 6 worker threads to pack all 69,278 leak-free conversations
 * (~76,232 turns) into seq_len=256 windows with strict out-of-fold Top-16 LLR + 6-feature tensors!
 */
'use strict';

const fs = require('fs');
const path = require('path');
const os = require('os');
const { Worker, isMainThread, parentPort, workerData } = require('worker_threads');

const ROOT = 'C:\\Users\\Home\\.gemini\\antigravity\\scratch\\scagi-counts-v6';
const DATA = path.join(ROOT, 'data');
const PACKED = path.join(DATA, 'packed');

const V = 4096;
const EOS = 4095;
const SEQ_LEN = 256;
const TOP_K_SPARSE = 16;
const EPS = 1e-4;
const LLR_MAX = 8.0;
const LLR_SCALE = 255.0 / LLR_MAX;
const BOS_MARKER = 65535;
const GLOBAL_ORDERS = [1, 2, 3, 4, 5, 6, 8];
const GLOBAL_ORDER_W = { 8: 1.60, 6: 1.20, 5: 0.90, 4: 0.65, 3: 0.42, 2: 0.22, 1: 0.08 };
const COND_ORDER_W = [0.06, 0.45, 2.20, 7.50, 18.0, 36.0, 65.0, 110.0, 180.0];

// Null-prototype map prevents JS Object.prototype collisions ("constructor", "toString", etc.)!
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

class SgtkTokenizer {
  constructor(buf) {
    const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    this.V = dv.getUint16(6, true);
    this.nMerges = dv.getUint16(8, true);
    this.eosId = dv.getUint16(10, true);
    this.byteToId = new Uint8Array(buf.buffer, buf.byteOffset + 12, 256);
    let off = 12 + 256;
    const blobLen = dv.getUint32(off, true); off += 4;
    const offs = new Array(this.V);
    for (let i = 0; i < this.V; i++) offs[i] = [dv.getUint16(off + i * 3, true), buf[off + i * 3 + 2]];
    off += this.V * 3;
    const blob = buf.subarray(off, off + blobLen); off += blobLen;
    this.idToBytes = new Array(this.V);
    for (let i = 0; i < this.V; i++) this.idToBytes[i] = blob.subarray(offs[i][0], offs[i][0] + offs[i][1]);
    this.merges = new Map();
    for (let r = 0; r < this.nMerges; r++) {
      this.merges.set((dv.getUint16(off + r * 4, true) << 12) | dv.getUint16(off + r * 4 + 2, true), 256 + r);
    }
    this.chunkRe = /'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+/g;
    this.cache = new Map();
  }
  encode(text) {
    const ids = [];
    const chunks = (text || '').match(this.chunkRe);
    if (!chunks) return ids;
    for (let ci = 0; ci < chunks.length; ci++) {
      const ch = chunks[ci];
      let cached = this.cache.get(ch);
      if (cached !== undefined) { for (let j = 0; j < cached.length; j++) ids.push(cached[j]); continue; }
      const bytes = Buffer.from(ch, 'utf8');
      const toks = new Array(bytes.length);
      for (let i = 0; i < bytes.length; i++) toks[i] = this.byteToId[bytes[i]];
      while (toks.length > 1) {
        let bestId = 0xFFFF, bestI = -1;
        for (let i = 0; i < toks.length - 1; i++) {
          const mid = this.merges.get((toks[i] << 12) | toks[i + 1]);
          if (mid !== undefined && mid < bestId) { bestId = mid; bestI = i; }
        }
        if (bestI < 0) break;
        toks[bestI] = bestId;
        toks.splice(bestI + 1, 1);
      }
      if (this.cache.size < 150000) this.cache.set(ch, toks);
      for (let j = 0; j < toks.length; j++) ids.push(toks[j]);
    }
    return ids;
  }
}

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

function ctxHashLoHi(order, arr, endExclusive) {
  let h1 = 2166136261 >>> 0;
  let h2 = 33554467 >>> 0;
  h1 = Math.imul((h1 ^ (order >>> 0)) >>> 0, 16777619) >>> 0;
  h2 = Math.imul((h2 ^ (Math.imul(order, 131) >>> 0)) >>> 0, 2246822519) >>> 0;
  const start = endExclusive - order;
  for (let i = 0; i < order; i++) {
    const t = (start + i < 0 ? BOS_MARKER : arr[start + i]) & 0xFFFF;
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
  for (let i = 0; i < raw.length && out.length < 64; i++) {
    const exp = SLANG_MAP_V5[raw[i]];
    if (exp) {
      for (let j = 0; j < exp.length && out.length < 64; j++) out.push(exp[j]);
    } else {
      out.push(raw[i]);
    }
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
      const c3Seen = new Set();
      for (let i = 0; i <= joined.length - 3 && c3Seen.size < 32; i++) {
        const g = joined.slice(i, i + 3);
        if (g.includes('  ') || c3Seen.has(g)) continue;
        c3Seen.add(g);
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

// ---------- Build Flat SharedArrayBuffer SGC4-Format Engine ONCE on Main Thread! ----------
function buildSharedFoldEngine(turns, tok, nGlobalSlots = 65536, nFeatSlots = 65536) {
  const nTurns = turns.length;
  const uni = new Float64Array(V);
  uni.fill(0.5);

  const globMap = new Map();
  const postings = new Map();
  const featReply = new Map();
  const replyDocFreq = new Uint32Array(V);
  const replyList = new Array(nTurns);
  const docLen = new Uint16Array(nTurns);
  let totalReplyToks = 0;
  let dlSum = 0;

  for (let m = 0; m < nTurns; m++) {
    const t = turns[m];
    const rIds = tok.encode(t.assistant).slice(0, 128);
    rIds.push(EOS);
    replyList[m] = rIds;
    totalReplyToks += rIds.length;
    for (let i = 0; i < rIds.length; i++) uni[rIds[i]] += 1.0;

    for (let pos = 0; pos < rIds.length; pos++) {
      const nxt = rIds[pos];
      for (let oi = 0; oi < GLOBAL_ORDERS.length; oi++) {
        const ord = GLOBAL_ORDERS[oi];
        if (ord > pos + 1) continue;
        const [lo, hi] = ctxHashLoHi(ord, rIds, pos);
        const key = hi * 4294967296 + lo;
        let ent = globMap.get(key);
        if (!ent) { ent = [lo, hi, new Map()]; globMap.set(key, ent); }
        const mp = ent[2];
        mp.set(nxt, (mp.get(nxt) || 0) + 1);
      }
    }

    const feats = extractFeaturesV5(t.user, t.prev_user || '');
    let dl = 0;
    for (let fi = 0; fi < feats.length; fi++) dl += feats[fi][2];
    docLen[m] = Math.min(65535, Math.max(1, Math.round(dl)));
    dlSum += docLen[m];

    const uniqR = new Set();
    for (let i = 0; i < Math.min(64, rIds.length - 1); i++) uniqR.add(rIds[i]);
    for (const rt of uniqR) replyDocFreq[rt]++;

    for (let fi = 0; fi < feats.length; fi++) {
      const [lo, hi, fw, isWb] = feats[fi];
      const fk = hi * 4294967296 + lo;
      let pl = postings.get(fk);
      if (!pl) { pl = [lo, hi, []]; postings.set(fk, pl); }
      pl[2].push(m, Math.min(255, Math.max(1, Math.round(fw * 4))));
      if (isWb) {
        let fr = featReply.get(fk);
        if (!fr) { fr = new Map(); featReply.set(fk, fr); }
        for (const rt of uniqR) fr.set(rt, (fr.get(rt) || 0) + 1);
      }
    }
  }
  const avgDocLen = dlSum / Math.max(1, nTurns);

  // Rank global suffix contexts and keep top 65% of nGlobalSlots
  const gEntries = [];
  for (const [lo, hi, mp] of globMap.values()) {
    let tot = 0;
    for (const c of mp.values()) tot += c;
    if (tot >= 2) gEntries.push([tot, lo, hi, mp]);
  }
  gEntries.sort((a, b) => b[0] - a[0]);
  const gKeep = gEntries.slice(0, Math.floor(nGlobalSlots * 0.65));

  // Rank features and keep top 65% of nFeatSlots
  const fEntries = [];
  for (const [fk, [lo, hi, pl]] of postings.entries()) {
    const df = pl.length >> 1;
    fEntries.push([df, fk, lo, hi, pl]);
  }
  fEntries.sort((a, b) => b[0] - a[0]);
  const fKeep = fEntries.slice(0, Math.floor(nFeatSlots * 0.65));

  // Build flat posting & ppmi arrays
  const postFlat = [];
  const ppmiFlat = [];
  const fMeta = [];
  for (const [df, fk, lo, hi, pl] of fKeep) {
    const idf = Math.log(1.0 + (nTurns - df + 0.5) / (df + 0.5));
    const pOff = postFlat.length;
    if (df <= 64) {
      for (let i = 0; i < df; i++) postFlat.push(((pl[i * 2] << 8) | pl[i * 2 + 1]) >>> 0);
    } else {
      const step = df / 64;
      for (let i = 0; i < 64; i++) {
        const idx = Math.floor(i * step);
        postFlat.push(((pl[idx * 2] << 8) | pl[idx * 2 + 1]) >>> 0);
      }
    }
    const pLen = postFlat.length - pOff;
    const mOff = ppmiFlat.length;
    const fr = featReply.get(fk);
    if (fr && df >= 2) {
      const sc = [];
      for (const [rt, co] of fr.entries()) {
        if (co < 2) continue;
        const pmi = Math.log((co * nTurns) / (df * Math.max(1, replyDocFreq[rt])));
        if (pmi > 0.35) sc.push([rt, pmi]);
      }
      sc.sort((a, b) => b[1] - a[1]);
      for (let i = 0; i < Math.min(16, sc.length); i++) {
        const q = Math.min(65535, Math.round(sc[i][1] * 256.0));
        ppmiFlat.push(((sc[i][0] << 16) | q) >>> 0);
      }
    }
    const mLen = ppmiFlat.length - mOff;
    fMeta.push([lo, hi, idf, pOff, pLen, mOff, mLen]);
  }

  // Allocate ONE SharedArrayBuffer holding all flat arrays!
  function allocSab(TypedArr, len) {
    const sab = new SharedArrayBuffer(len * TypedArr.BYTES_PER_ELEMENT);
    return { sab, view: new TypedArr(sab) };
  }
  const uniS = allocSab(Float32Array, V);
  let uSum = 0; for (let i = 0; i < V; i++) uSum += uni[i];
  for (let i = 0; i < V; i++) uniS.view[i] = uni[i] / uSum;

  const gLo = allocSab(Uint32Array, nGlobalSlots);
  const gHi = allocSab(Uint32Array, nGlobalSlots);
  const gTot = allocSab(Uint32Array, nGlobalSlots);
  const gTok = allocSab(Uint16Array, nGlobalSlots * 8);
  const gCnt = allocSab(Uint16Array, nGlobalSlots * 8);
  const gMask = nGlobalSlots - 1;
  for (const [tot, lo, hi, mp] of gKeep) {
    let sl = lo & gMask;
    while (gLo.view[sl] !== 0 || gHi.view[sl] !== 0) sl = (sl + 1) & gMask;
    gLo.view[sl] = lo; gHi.view[sl] = hi; gTot.view[sl] = tot;
    const arr = Array.from(mp.entries()).sort((a, b) => b[1] - a[1]).slice(0, 8);
    const base = sl * 8;
    for (let i = 0; i < arr.length; i++) {
      gTok.view[base + i] = arr[i][0];
      gCnt.view[base + i] = Math.min(65535, arr[i][1]);
    }
  }

  const fLo = allocSab(Uint32Array, nFeatSlots);
  const fHi = allocSab(Uint32Array, nFeatSlots);
  const fIdf = allocSab(Float32Array, nFeatSlots);
  const fPoff = allocSab(Uint32Array, nFeatSlots);
  const fPlen = allocSab(Uint16Array, nFeatSlots);
  const fMoff = allocSab(Uint32Array, nFeatSlots);
  const fMlen = allocSab(Uint16Array, nFeatSlots);
  const fMask = nFeatSlots - 1;
  for (const [lo, hi, idf, pOff, pLen, mOff, mLen] of fMeta) {
    let sl = lo & fMask;
    while (fLo.view[sl] !== 0 || fHi.view[sl] !== 0) sl = (sl + 1) & fMask;
    fLo.view[sl] = lo; fHi.view[sl] = hi; fIdf.view[sl] = idf;
    fPoff.view[sl] = pOff; fPlen.view[sl] = pLen; fMoff.view[sl] = mOff; fMlen.view[sl] = mLen;
  }

  const postS = allocSab(Uint32Array, Math.max(1, postFlat.length));
  postS.view.set(postFlat);
  const ppmiS = allocSab(Uint32Array, Math.max(1, ppmiFlat.length));
  ppmiS.view.set(ppmiFlat);
  const dlS = allocSab(Uint16Array, nTurns);
  dlS.view.set(docLen);
  const rOffS = allocSab(Uint32Array, nTurns);
  const rLenS = allocSab(Uint16Array, nTurns);
  const rTokS = allocSab(Uint16Array, totalReplyToks);
  let ro = 0;
  for (let m = 0; m < nTurns; m++) {
    rOffS.view[m] = ro;
    rLenS.view[m] = replyList[m].length;
    rTokS.view.set(replyList[m], ro);
    ro += replyList[m].length;
  }

  return {
    nTurns, nGlobalSlots, nFeatSlots, avgDocLen,
    uni: uniS.sab,
    gLo: gLo.sab, gHi: gHi.sab, gTot: gTot.sab, gTok: gTok.sab, gCnt: gCnt.sab,
    fLo: fLo.sab, fHi: fHi.sab, fIdf: fIdf.sab, fPoff: fPoff.sab, fPlen: fPlen.sab, fMoff: fMoff.sab, fMlen: fMlen.sab,
    post: postS.sab, ppmi: ppmiS.sab, dl: dlS.sab, rOff: rOffS.sab, rLen: rLenS.sab, rTok: rTokS.sab,
  };
}

class FlatCountsView {
  constructor(desc) {
    this.nTurns = desc.nTurns;
    this.nGlobalSlots = desc.nGlobalSlots;
    this.nFeatSlots = desc.nFeatSlots;
    this.avgDocLen = Math.max(1.0, desc.avgDocLen);
    this.uniProb = new Float32Array(desc.uni);
    this.gLo = new Uint32Array(desc.gLo);
    this.gHi = new Uint32Array(desc.gHi);
    this.gTot = new Uint32Array(desc.gTot);
    this.gTok = new Uint16Array(desc.gTok);
    this.gCnt = new Uint16Array(desc.gCnt);
    this.fLo = new Uint32Array(desc.fLo);
    this.fHi = new Uint32Array(desc.fHi);
    this.fIdf = new Float32Array(desc.fIdf);
    this.fPoff = new Uint32Array(desc.fPoff);
    this.fPlen = new Uint16Array(desc.fPlen);
    this.fMoff = new Uint32Array(desc.fMoff);
    this.fMlen = new Uint16Array(desc.fMlen);
    this.postings = new Uint32Array(desc.post);
    this.ppmiEntries = new Uint32Array(desc.ppmi);
    this.docLen = new Uint16Array(desc.dl);
    this.replyOff = new Uint32Array(desc.rOff);
    this.replyLen = new Uint16Array(desc.rLen);
    this.replyToks = new Uint16Array(desc.rTok);
    // Optional SVD-32 semantic arrays (loaded for frozen SGC5 eval!)
    this.hasSem = false;
  }

  prepareTurn(userText, prevUserText = '', betaSem = 0.0) {
    const feats = extractFeaturesV5(userText, prevUserText);
    const fMask = this.nFeatSlots - 1;
    const scores = new Map();
    const ppmiMap = new Map();
    const k1 = 1.2, b = 0.75;
    const avgDl = this.avgDocLen;

    for (let fi = 0; fi < feats.length; fi++) {
      const [lo, hi, fw] = feats[fi];
      let sl = lo & fMask;
      while ((this.fLo[sl] !== 0 || this.fHi[sl] !== 0) &&
             (this.fLo[sl] !== lo || this.fHi[sl] !== hi)) {
        sl = (sl + 1) & fMask;
      }
      if (this.fLo[sl] !== lo || this.fHi[sl] !== hi) continue;
      const idf = this.fIdf[sl];
      const qScale = Math.min(3.5, Math.log1p(fw));
      const poff = this.fPoff[sl], plen = this.fPlen[sl];
      for (let j = 0; j < plen; j++) {
        const p = this.postings[poff + j];
        const m = p >>> 8;
        const tf = p & 0xFF;
        const dl = this.docLen[m];
        const bm = idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avgDl));
        scores.set(m, (scores.get(m) || 0.0) + qScale * bm);
      }
      const moff = this.fMoff[sl], mlen = this.fMlen[sl];
      for (let j = 0; j < mlen; j++) {
        const pe = this.ppmiEntries[moff + j];
        const rt = pe >>> 16;
        const pmi = (pe & 0xFFFF) / 256.0;
        ppmiMap.set(rt, (ppmiMap.get(rt) || 0.0) + qScale * pmi);
      }
    }

    let semTopCos = 0.0;
    if (this.hasSem) {
      const q = new Float32Array(this.semDim);
      const sMask = this.semHtSlots - 1;
      let semHits = 0;
      for (let fi = 0; fi < feats.length; fi++) {
        const [lo, hi, fw, isWb] = feats[fi];
        if (!isWb) continue;
        let sl = lo & sMask;
        while ((this.sKeysLo[sl] !== 0 || this.sKeysHi[sl] !== 0) &&
               (this.sKeysLo[sl] !== lo || this.sKeysHi[sl] !== hi)) {
          sl = (sl + 1) & sMask;
        }
        if (this.sKeysLo[sl] === lo && this.sKeysHi[sl] === hi) {
          const idx = this.sIdx[sl];
          const w = Math.log1p(fw) * this.vScale[idx];
          const base = idx * this.semDim;
          for (let d = 0; d < this.semDim; d++) q[d] += w * this.V_i8[base + d];
          semHits++;
        }
      }
      if (semHits > 0) {
        let norm = 0.0;
        for (let d = 0; d < this.semDim; d++) norm += q[d] * q[d];
        norm = Math.sqrt(norm);
        if (norm > 1e-6) {
          const qi8 = new Int8Array(this.semDim);
          for (let d = 0; d < this.semDim; d++) qi8[d] = Math.max(-127, Math.min(127, Math.round((q[d] / norm) * 127.0)));
          const inv = 1.0 / (127.0 * 127.0);
          const dim = this.semDim;
          let bestCos = 0.0;
          const topSem = [];
          for (let m = 0; m < this.nTurns; m++) {
            const base = m * dim;
            let dot = 0;
            for (let d = 0; d < dim; d++) dot += this.U_i8[base + d] * qi8[d];
            const c = dot * inv;
            if (c > bestCos) bestCos = c;
            if (c > 0.25) topSem.push([m, c]);
          }
          semTopCos = bestCos;
          if (betaSem > 0) {
            topSem.sort((a, b) => b[1] - a[1]);
            for (let i = 0; i < Math.min(64, topSem.length); i++) {
              const [m, c] = topSem[i];
              scores.set(m, (scores.get(m) || 0.0) + betaSem * c);
            }
          }
        }
      }
    }

    let topTurns = [], sMax = 0.0;
    if (scores.size > 0) {
      const arr = Array.from(scores.entries());
      arr.sort((a, b) => (b[1] - a[1]) || (a[0] - b[0]));
      const sliced = arr.slice(0, 24);
      sMax = sliced[0][1];
      let wSum = 1e-12;
      const ws = sliced.map(x => Math.exp(Math.max(-40.0, (x[1] - sMax) / 3.5)));
      for (const w of ws) wSum += w;
      topTurns = sliced.map((x, i) => [x[0], ws[i] / wSum]);
    }
    let pMax = 0.0;
    for (const v of ppmiMap.values()) if (v > pMax) pMax = v;
    if (pMax > 0) for (const [k, v] of ppmiMap.entries()) ppmiMap.set(k, v / (pMax + 1e-6));
    return { topTurns, ppmiMap, sMax, semTopCos };
  }

  predictSparseTop16(ts, prefix, epState = null) {
    const condMap = new Map();
    const plen = prefix.length;
    for (let ti = 0; ti < ts.topTurns.length; ti++) {
      const [m, w] = ts.topTurns[ti];
      const roff = this.replyOff[m], rlen = this.replyLen[m];
      if (plen === 0) {
        if (rlen > 0) {
          const t0 = this.replyToks[roff];
          condMap.set(t0, (condMap.get(t0) || 0.0) + w * 2.5);
        }
        continue;
      }
      const last = prefix[plen - 1];
      for (let j = 0; j < rlen - 1; j++) {
        if (this.replyToks[roff + j] === last) {
          let k = 1;
          while (k < 8 && k < plen && j - k >= 0 && this.replyToks[roff + j - k] === prefix[plen - 1 - k]) k++;
          const nxt = this.replyToks[roff + j + 1];
          condMap.set(nxt, (condMap.get(nxt) || 0.0) + w * COND_ORDER_W[k]);
        }
      }
    }
    let condSum = 0.0;
    for (const v of condMap.values()) condSum += v;

    const globMap = new Map();
    const gMask = this.nGlobalSlots - 1;
    for (let oi = 0; oi < GLOBAL_ORDERS.length; oi++) {
      const ord = GLOBAL_ORDERS[oi];
      if (ord > plen + 1) continue;
      const [lo, hi] = ctxHashLoHi(ord, prefix, plen);
      let sl = lo & gMask;
      while ((this.gLo[sl] !== 0 || this.gHi[sl] !== 0) &&
             (this.gLo[sl] !== lo || this.gHi[sl] !== hi)) {
        sl = (sl + 1) & gMask;
      }
      if (this.gLo[sl] !== lo || this.gHi[sl] !== hi) continue;
      const tot = this.gTot[sl];
      if (tot === 0) continue;
      const ow = GLOBAL_ORDER_W[ord] * Math.min(2.5, Math.log1p(tot) * 0.5);
      const base = sl * 8;
      for (let i = 0; i < 8; i++) {
        const cnt = this.gCnt[base + i];
        if (cnt === 0) break;
        const tid = this.gTok[base + i];
        globMap.set(tid, (globMap.get(tid) || 0.0) + ow * (cnt / tot));
      }
    }
    let globSum = 0.0;
    for (const v of globMap.values()) globSum += v;

    const candSet = new Set();
    for (const k of condMap.keys()) candSet.add(k);
    for (const k of globMap.keys()) candSet.add(k);
    for (const k of ts.ppmiMap.keys()) candSet.add(k);
    if (epState && epState.active) for (const k of epState.allToks) candSet.add(k);

    let epMap = null, epSum = 0.0, alphaEp = 0.0, epNorm = 0.0;
    if (epState && epState.active) {
      epMap = new Map();
      for (let ei = 0; ei < epState.topEntries.length; ei++) {
        const [r, w] = epState.topEntries[ei];
        const rlen = r.length;
        if (plen === 0) {
          epMap.set(r[0], (epMap.get(r[0]) || 0.0) + w * 4.0);
        } else {
          const last = prefix[plen - 1];
          for (let j = 0; j < rlen - 1; j++) {
            if (r[j] === last) {
              let k = 1;
              while (k < 8 && k < plen && j - k >= 0 && r[j - k] === prefix[plen - 1 - k]) k++;
              epMap.set(r[j + 1], (epMap.get(r[j + 1]) || 0.0) + w * COND_ORDER_W[k] * 2.0);
            }
          }
        }
        for (let j = 0; j < rlen - 1; j++) {
          const tid = r[j];
          if (this.uniProb[tid] < 0.002) epMap.set(tid, (epMap.get(tid) || 0.0) + w * 0.35);
        }
      }
      for (const v of epMap.values()) epSum += v;
      epNorm = Math.tanh(epState.sEp / 30.0);
      alphaEp = Math.min(0.92, Math.tanh(epState.sEp / 14.0));
    }

    const aCond = condSum > 0 ? 0.62 : 0.0;
    const aGlob = globSum > 0 ? (condSum > 0 ? 0.34 : 0.90) : 0.0;
    const aUni = Math.max(0.04, 1.0 - aCond - aGlob);

    const scored = [];
    for (const tid of candSet) {
      const pc = condSum > 0 ? ((condMap.get(tid) || 0.0) / condSum) : 0.0;
      const pg = globSum > 0 ? ((globMap.get(tid) || 0.0) / globSum) : 0.0;
      const pu = this.uniProb[tid];
      let pBase = aCond * pc + aGlob * pg + aUni * pu;
      const pmi = ts.ppmiMap.get(tid) || 0.0;
      if (pmi > 0) pBase *= (1.0 + 0.85 * pmi);
      if (epMap && epSum > 0) {
        const pe = (epMap.get(tid) || 0.0) / epSum;
        pBase = (1.0 - alphaEp) * pBase + alphaEp * pe;
      }
      if (pBase > 1e-6) scored.push([tid, pBase]);
    }
    let actSum = 0.0;
    for (let i = 0; i < scored.length; i++) actSum += scored[i][1];
    const bgTotal = Math.max(0.01, aUni * (1.0 - alphaEp) * 0.35);
    const Z = actSum + bgTotal;
    for (let i = 0; i < scored.length; i++) scored[i][1] /= Z;
    scored.sort((a, b) => (b[1] - a[1]) || (a[0] - b[0]));

    const ids = new Uint16Array(TOP_K_SPARSE);
    const llrQ = new Uint8Array(TOP_K_SPARSE);
    let topSum = 0.0;
    const kUse = Math.min(TOP_K_SPARSE, scored.length);
    for (let i = 0; i < kUse; i++) topSum += scored[i][1];
    const pRest = Math.max(1e-5, 1.0 - Math.min(0.9999, topSum));
    const pBg = pRest / (V - TOP_K_SPARSE);
    const logBg = Math.log(pBg + EPS);

    let H = -pRest * Math.log(Math.max(pBg, 1e-12));
    for (let i = 0; i < kUse; i++) {
      const tid = scored[i][0];
      const p = scored[i][1];
      ids[i] = tid;
      const llr = Math.max(0.0, Math.min(LLR_MAX, Math.log(p + EPS) - logBg));
      llrQ[i] = Math.min(255, Math.round(llr * LLR_SCALE));
      H -= p * Math.log(Math.max(p, 1e-12));
    }
    const p1 = kUse > 0 ? scored[0][1] : pBg;
    const p2 = kUse > 1 ? scored[1][1] : pBg;
    const hNorm = Math.max(0.0, Math.min(1.0, H / Math.log(V)));
    const featsQ = new Uint8Array(6);
    featsQ[0] = Math.min(255, Math.round(hNorm * 255));
    featsQ[1] = Math.min(255, Math.round(Math.min(1.0, p1) * 255));
    featsQ[2] = Math.min(255, Math.round(Math.max(0.0, Math.min(1.0, p1 - p2)) * 255));
    featsQ[3] = Math.min(255, Math.round(Math.tanh(ts.sMax / 80.0) * 255));
    featsQ[4] = Math.min(255, Math.round(Math.max(0.0, Math.min(1.0, ts.semTopCos)) * 255));
    featsQ[5] = Math.min(255, Math.round(epNorm * 255));
    return { ids, llrQ, featsQ };
  }
}

function loadFrozenSgc5IntoFlatView(sgc4Path, sgs5Path) {
  const buf = fs.readFileSync(sgc4Path);
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  if (buf.toString('ascii', 0, 4) !== 'SGC4') throw new Error('Bad SGC4 magic');
  const nTurns = dv.getUint32(12, true);
  const nGlobalSlots = dv.getUint32(16, true);
  const nFeatSlots = dv.getUint32(20, true);
  const nPostings = dv.getUint32(24, true);
  const nPpmi = dv.getUint32(28, true);
  const nReplyToks = dv.getUint32(32, true);
  const avgDocLen = dv.getFloat32(36, true);
  let pos = 40;

  function rdF32(n) { const a = new Float32Array(n); for (let i = 0; i < n; i++) { a[i] = dv.getFloat32(pos, true); pos += 4; } return a; }
  function rdU32(n) { const a = new Uint32Array(n); for (let i = 0; i < n; i++) { a[i] = dv.getUint32(pos, true); pos += 4; } return a; }
  function rdU16(n) { const a = new Uint16Array(n); for (let i = 0; i < n; i++) { a[i] = dv.getUint16(pos, true); pos += 2; } return a; }
  function rdU64LoHi(n) {
    const lo = new Uint32Array(n), hi = new Uint32Array(n);
    for (let i = 0; i < n; i++) { lo[i] = dv.getUint32(pos, true); hi[i] = dv.getUint32(pos + 4, true); pos += 8; }
    return [lo, hi];
  }

  const uniProb = rdF32(V);
  const [gLo, gHi] = rdU64LoHi(nGlobalSlots);
  const gTot = rdU32(nGlobalSlots);
  const gTok = rdU16(nGlobalSlots * 8);
  const gCnt = rdU16(nGlobalSlots * 8);
  const [fLo, fHi] = rdU64LoHi(nFeatSlots);
  const fIdf = rdF32(nFeatSlots);
  const fPoff = rdU32(nFeatSlots);
  const fPlen = rdU16(nFeatSlots);
  const fMoff = rdU32(nFeatSlots);
  const fMlen = rdU16(nFeatSlots);
  const postings = rdU32(nPostings);
  const ppmiEntries = rdU32(nPpmi);
  const docLen = rdU16(nTurns);
  const replyOff = rdU32(nTurns);
  const replyLen = rdU16(nTurns);
  const replyToks = rdU16(nReplyToks);

  const view = Object.create(FlatCountsView.prototype);
  Object.assign(view, {
    nTurns, nGlobalSlots, nFeatSlots, avgDocLen: Math.max(1.0, avgDocLen),
    uniProb, gLo, gHi, gTot, gTok, gCnt,
    fLo, fHi, fIdf, fPoff, fPlen, fMoff, fMlen,
    postings, ppmiEntries, docLen, replyOff, replyLen, replyToks, hasSem: true,
  });

  const sbuf = fs.readFileSync(sgs5Path);
  const sdv = new DataView(sbuf.buffer, sbuf.byteOffset, sbuf.byteLength);
  view.semDim = sdv.getUint16(6, true);
  view.nSemFeats = sdv.getUint32(12, true);
  view.semHtSlots = sdv.getUint32(16, true);
  let sp = 28;
  view.sKeysLo = new Uint32Array(view.semHtSlots);
  view.sKeysHi = new Uint32Array(view.semHtSlots);
  for (let i = 0; i < view.semHtSlots; i++) {
    view.sKeysLo[i] = sdv.getUint32(sp, true);
    view.sKeysHi[i] = sdv.getUint32(sp + 4, true);
    sp += 8;
  }
  view.sIdx = new Uint16Array(view.semHtSlots);
  for (let i = 0; i < view.semHtSlots; i++) { view.sIdx[i] = sdv.getUint16(sp, true); sp += 2; }
  view.vScale = new Float32Array(view.nSemFeats);
  for (let i = 0; i < view.nSemFeats; i++) { view.vScale[i] = sdv.getFloat32(sp, true); sp += 4; }
  view.V_i8 = new Int8Array(sbuf.buffer, sbuf.byteOffset + sp, view.nSemFeats * view.semDim);
  sp += view.nSemFeats * view.semDim;
  view.U_i8 = new Int8Array(sbuf.buffer, sbuf.byteOffset + sp, view.nTurns * view.semDim);
  return view;
}

function prepareOnlineEpisodic(facts, userText, prevUserText, tok) {
  if (!facts || !facts.length) return { active: false, sEp: 0, topEntries: [], allToks: [] };
  const qFeats = extractFeaturesV5(userText, prevUserText);
  const qMap = new Map();
  for (const [lo, hi, fw, isWb, rawStr] of qFeats) {
    const k = hi * 4294967296 + lo;
    const hasDigit = /\d/.test(rawStr);
    const boost = hasDigit ? 3.5 : (isWb ? 1.5 : 0.4);
    qMap.set(k, fw * boost);
  }
  const scored = [];
  for (let i = 0; i < facts.length; i++) {
    const fFeats = extractFeaturesV5(facts[i], '');
    let sc = 0.0;
    for (const [lo, hi, fw] of fFeats) {
      const qw = qMap.get(hi * 4294967296 + lo);
      if (qw !== undefined) sc += Math.min(8.0, Math.log1p(qw * fw));
    }
    if (sc > 0) scored.push([i, sc]);
  }
  if (!scored.length) return { active: false, sEp: 0, topEntries: [], allToks: [] };
  scored.sort((a, b) => b[1] - a[1]);
  const sEp = scored[0][1];
  if (sEp < 2.5) return { active: false, sEp: 0, topEntries: [], allToks: [] };
  const top = scored.slice(0, 4);
  let wSum = 1e-12;
  const ws = top.map(x => Math.exp(Math.max(-30, (x[1] - sEp) / 2.0)));
  for (const w of ws) wSum += w;
  const topEntries = [];
  const allToks = new Set();
  for (let i = 0; i < top.length; i++) {
    const toks = tok.encode(facts[top[i][0]]).slice(0, 96);
    toks.push(EOS);
    topEntries.push([Uint16Array.from(toks), ws[i] / wSum]);
    for (const t of toks) allToks.add(t);
  }
  return { active: true, sEp, topEntries, allToks };
}

function packConversations(convs, eng0, eng1, tok, allEpFacts, rngSeed) {
  const nlToks = tok.encode('\n');
  let seed = rngSeed >>> 0;
  function randInt(n) { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed % n; }

  const seqIn = [], seqTgt = [], seqMask = [], seqCid = [], seqCllr = [], seqCfeat = [];
  let curIn = new Uint16Array(SEQ_LEN);
  let curTgt = new Uint16Array(SEQ_LEN);
  let curMask = new Uint8Array(SEQ_LEN);
  let curCid = new Uint16Array(SEQ_LEN * TOP_K_SPARSE);
  let curCllr = new Uint8Array(SEQ_LEN * TOP_K_SPARSE);
  let curCfeat = new Uint8Array(SEQ_LEN * 6);
  let pos = 0;

  function flushSeq() {
    if (pos === 0) return;
    let sup = 0;
    for (let i = 0; i < pos; i++) sup += curMask[i];
    if (sup >= 4) {
      seqIn.push(curIn); seqTgt.push(curTgt); seqMask.push(curMask);
      seqCid.push(curCid); seqCllr.push(curCllr); seqCfeat.push(curCfeat);
    }
    curIn = new Uint16Array(SEQ_LEN); curTgt = new Uint16Array(SEQ_LEN); curMask = new Uint8Array(SEQ_LEN);
    curCid = new Uint16Array(SEQ_LEN * TOP_K_SPARSE); curCllr = new Uint8Array(SEQ_LEN * TOP_K_SPARSE);
    curCfeat = new Uint8Array(SEQ_LEN * 6);
    pos = 0;
  }

  function pushStep(inTok, tgtTok, maskBit, sparse) {
    if (pos >= SEQ_LEN) flushSeq();
    curIn[pos] = inTok; curTgt[pos] = tgtTok; curMask[pos] = maskBit;
    if (maskBit && sparse) {
      curCid.set(sparse.ids, pos * TOP_K_SPARSE);
      curCllr.set(sparse.llrQ, pos * TOP_K_SPARSE);
      curCfeat.set(sparse.featsQ, pos * 6);
    }
    pos++;
  }

  for (let ci = 0; ci < convs.length; ci++) {
    const conv = convs[ci];
    if (pos > SEQ_LEN - 48) flushSeq();
    const eng = conv.fold === 0 ? eng1 : eng0; // STRICT OUT-OF-FOLD!
    let prevU = '';
    for (let ti = 0; ti < conv.turns.length; ti++) {
      const turn = conv.turns[ti];
      const pStr = (ti > 0 ? '\n' : '') + `User: ${turn.user}\nScAGI:`;
      const pIds = tok.encode(pStr);
      const rIds = tok.encode(turn.assistant).slice(0, 128);
      if (!rIds.length || !pIds.length) continue;
      if (pIds.length + rIds.length + 2 > SEQ_LEN) {
        const keep = Math.max(16, SEQ_LEN - rIds.length - 4);
        pIds.splice(0, pIds.length - keep);
      }
      if (pos + pIds.length + rIds.length + 2 > SEQ_LEN && pos > 0) flushSeq();

      const ts = eng.prepareTurn(turn.user, prevU, 0.0);
      let epState = null;
      if (conv.is_episodic && conv.ep_fact) {
        const epList = [conv.ep_fact];
        for (let d = 0; d < 4 && allEpFacts.length > 5; d++) epList.push(allEpFacts[randInt(allEpFacts.length)]);
        epState = prepareOnlineEpisodic(epList, turn.user, prevU, tok);
      }
      for (let i = 0; i < pIds.length - 1; i++) pushStep(pIds[i], pIds[i + 1], 0, null);
      const prefix = [];
      let prevTok = pIds[pIds.length - 1];
      for (let s = 0; s <= rIds.length; s++) {
        const target = s < rIds.length ? rIds[s] : EOS;
        const sparse = eng.predictSparseTop16(ts, prefix, epState);
        pushStep(prevTok, target, 1, sparse);
        prefix.push(target);
        prevTok = target;
      }
      prevU = turn.user;
    }
    if (pos < SEQ_LEN) pushStep(EOS, nlToks[0], 0, null);
  }
  flushSeq();
  return { seqIn, seqTgt, seqMask, seqCid, seqCllr, seqCfeat };
}

if (!isMainThread) {
  const { chunk, eng0Desc, eng1Desc, allEpFacts, workerIdx } = workerData;
  const tok = new SgtkTokenizer(fs.readFileSync(path.join(DATA, 'tok_r50k_4096.bin')));
  const eng0 = new FlatCountsView(eng0Desc);
  const eng1 = new FlatCountsView(eng1Desc);
  const res = packConversations(chunk, eng0, eng1, tok, allEpFacts, 20261225 + workerIdx * 7919);
  const n = res.seqIn.length;
  const outIn = new Uint16Array(n * SEQ_LEN);
  const outTgt = new Uint16Array(n * SEQ_LEN);
  const outMask = new Uint8Array(n * SEQ_LEN);
  const outCid = new Uint16Array(n * SEQ_LEN * TOP_K_SPARSE);
  const outCllr = new Uint8Array(n * SEQ_LEN * TOP_K_SPARSE);
  const outCfeat = new Uint8Array(n * SEQ_LEN * 6);
  for (let i = 0; i < n; i++) {
    outIn.set(res.seqIn[i], i * SEQ_LEN);
    outTgt.set(res.seqTgt[i], i * SEQ_LEN);
    outMask.set(res.seqMask[i], i * SEQ_LEN);
    outCid.set(res.seqCid[i], i * SEQ_LEN * TOP_K_SPARSE);
    outCllr.set(res.seqCllr[i], i * SEQ_LEN * TOP_K_SPARSE);
    outCfeat.set(res.seqCfeat[i], i * SEQ_LEN * 6);
  }
  parentPort.postMessage(
    { n, outIn, outTgt, outMask, outCid, outCllr, outCfeat },
    [outIn.buffer, outTgt.buffer, outMask.buffer, outCid.buffer, outCllr.buffer, outCfeat.buffer]
  );
  process.exit(0);
}

async function main() {
  const t0 = Date.now();
  fs.mkdirSync(PACKED, { recursive: true });
  const tok = new SgtkTokenizer(fs.readFileSync(path.join(DATA, 'tok_r50k_4096.bin')));
  const allConvs = JSON.parse(fs.readFileSync(path.join(DATA, 'sgc6_train_convs.json'), 'utf8'));

  const fold0Turns = [], fold1Turns = [], allEpFacts = [];
  for (const c of allConvs) {
    if (c.is_episodic) { allEpFacts.push(c.ep_fact); continue; }
    let prevU = '';
    for (const t of c.turns) {
      const row = { prev_user: prevU, user: t.user, assistant: t.assistant };
      if (c.fold === 0) fold0Turns.push(row); else fold1Turns.push(row);
      prevU = t.user;
    }
  }
  console.log(`Building shared Fold0 (15K turns) & Fold1 (15K turns) ONCE on main thread...`);
  const eng0Desc = buildSharedFoldEngine(fold0Turns.slice(0, 15000), tok, 65536, 65536);
  const eng1Desc = buildSharedFoldEngine(fold1Turns.slice(0, 15000), tok, 65536, 65536);
  console.log(`Fold engines ready in ${((Date.now() - t0) / 1000).toFixed(1)}s! Spawning workers...`);

  const nWorkers = Math.min(6, Math.max(1, os.cpus().length - 1));
  const chunks = Array.from({ length: nWorkers }, () => []);
  for (let i = 0; i < allConvs.length; i++) chunks[i % nWorkers].push(allConvs[i]);

  const parts = await Promise.all(chunks.map((chunk, idx) => new Promise((resolve, reject) => {
    const w = new Worker(__filename, {
      workerData: { chunk, eng0Desc, eng1Desc, allEpFacts, workerIdx: idx },
    });
    w.on('message', resolve);
    w.on('error', reject);
  })));

  let totalSeq = 0;
  for (const p of parts) totalSeq += p.n;
  console.log(`Workers finished in ${((Date.now() - t0) / 1000).toFixed(1)}s -> ${totalSeq.toLocaleString()} packed 256-tok sequences`);

  const fIn = fs.openSync(path.join(PACKED, 'train_in.u16'), 'w');
  const fTgt = fs.openSync(path.join(PACKED, 'train_tgt.u16'), 'w');
  const fMask = fs.openSync(path.join(PACKED, 'train_mask.u8'), 'w');
  const fCid = fs.openSync(path.join(PACKED, 'train_cid.u16'), 'w');
  const fCllr = fs.openSync(path.join(PACKED, 'train_cllr.u8'), 'w');
  const fCfeat = fs.openSync(path.join(PACKED, 'train_cfeat.u8'), 'w');
  let supToks = 0;
  for (const p of parts) {
    fs.writeSync(fIn, Buffer.from(p.outIn.buffer, p.outIn.byteOffset, p.outIn.byteLength));
    fs.writeSync(fTgt, Buffer.from(p.outTgt.buffer, p.outTgt.byteOffset, p.outTgt.byteLength));
    fs.writeSync(fMask, Buffer.from(p.outMask.buffer, p.outMask.byteOffset, p.outMask.byteLength));
    fs.writeSync(fCid, Buffer.from(p.outCid.buffer, p.outCid.byteOffset, p.outCid.byteLength));
    fs.writeSync(fCllr, Buffer.from(p.outCllr.buffer, p.outCllr.byteOffset, p.outCllr.byteLength));
    fs.writeSync(fCfeat, Buffer.from(p.outCfeat.buffer, p.outCfeat.byteOffset, p.outCfeat.byteLength));
    for (let i = 0; i < p.outMask.length; i++) supToks += p.outMask[i];
  }
  for (const fd of [fIn, fTgt, fMask, fCid, fCllr, fCfeat]) fs.closeSync(fd);

  console.log('Precomputing frozen SGC5 sparse Top-16 counts for val & frozen 119-conv test...');
  const frozenEng = loadFrozenSgc5IntoFlatView(
    path.join(DATA, 'scagi_counts_v5_web.sgc4'),
    path.join(DATA, 'scagi_counts_v5_web.sgs5')
  );

  function buildEvalBundle(name, convList) {
    const turnsOut = [];
    let totToks = 0, totBytes = 0;
    for (const conv of convList) {
      let prevU = '', hist = '';
      for (let i = 0; i < conv.length - 1; i++) {
        const r0 = conv[i].role || conv[i][0];
        const r1 = conv[i + 1].role || conv[i + 1][0];
        const c0 = (conv[i].content || conv[i][1] || '').trim();
        const c1 = (conv[i + 1].content || conv[i + 1][1] || '').trim();
        if (r0 === 'user' && r1 === 'assistant' && c0 && c1) {
          const rIds = tok.encode(c1).slice(0, 128);
          if (!rIds.length) continue;
          const prompt = (hist ? hist + '\n' : '') + `User: ${c0}\nScAGI:`;
          const pIds = tok.encode(prompt);
          const ts = frozenEng.prepareTurn(c0, prevU, 8.0);
          const prefix = [], stepCids = [], stepCllrs = [], stepCfeats = [];
          for (let s = 0; s <= rIds.length; s++) {
            const target = s < rIds.length ? rIds[s] : EOS;
            const sp = frozenEng.predictSparseTop16(ts, prefix, null);
            stepCids.push(Array.from(sp.ids));
            stepCllrs.push(Array.from(sp.llrQ));
            stepCfeats.push(Array.from(sp.featsQ));
            totToks++;
            totBytes += (target === EOS ? 1 : tok.idToBytes[target].length);
            prefix.push(target);
          }
          turnsOut.push({
            p_ids: pIds.slice(-192), r_ids: rIds,
            cids: stepCids, cllrs: stepCllrs, cfeats: stepCfeats,
            s_max: ts.sMax, sem_top_cos: ts.semTopCos,
          });
          hist = (hist ? hist + '\n' : '') + `User: ${c0}\nScAGI:${c1}`;
          prevU = c0;
        }
      }
    }
    fs.writeFileSync(path.join(PACKED, `${name}_eval.json`), JSON.stringify({ turns: turnsOut, totToks, totBytes }));
    console.log(`  Saved ${name}_eval.json: ${turnsOut.length} turns, ${totToks} tokens, ${totBytes} bytes`);
    return { turns: turnsOut.length, totToks, totBytes };
  }

  const evTest = JSON.parse(fs.readFileSync(path.join(DATA, 'everyday_test.json'), 'utf8'));
  const evVal = JSON.parse(fs.readFileSync(path.join(DATA, 'val_convs.json'), 'utf8'));
  const oasstValRaw = JSON.parse(fs.readFileSync(path.join(DATA, 'val_unseen_oasst.json'), 'utf8'));
  const oasstValConvs = oasstValRaw.map(r => {
    const c = [];
    if (r.prev_user) c.push(['user', r.prev_user], ['assistant', 'Okay.']);
    c.push(['user', r.user], ['assistant', r.assistant]);
    return c;
  });

  const testInfo = buildEvalBundle('everyday_test', evTest);
  const valEvInfo = buildEvalBundle('val_everyday', evVal);
  const valOaInfo = buildEvalBundle('val_oasst', oasstValConvs);

  const meta = {
    schema: 'sgc6-packed-oof-v1',
    seq_len: SEQ_LEN, top_k_sparse: TOP_K_SPARSE, llr_max: LLR_MAX, eps: EPS,
    n_train_seqs: totalSeq, n_train_supervised_toks: supToks,
    everyday_test: testInfo, val_everyday: valEvInfo, val_oasst: valOaInfo,
    elapsed_sec: Number(((Date.now() - t0) / 1000).toFixed(2)),
  };
  fs.writeFileSync(path.join(PACKED, 'packed_meta.json'), JSON.stringify(meta, null, 2));
  console.log('ALL DONE:', JSON.stringify(meta, null, 2));
}

main().catch(err => { console.error(err); process.exit(1); });
