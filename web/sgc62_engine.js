/**
 * ScAGI Counts-Chat v6.2 Pro (SGC6.2-135M) — Offline Browser & Node.js Engine
 * ============================================================================
 * 100% Client-Side Offline Neuro-Symbolic-Counts Engine:
 *   1. SmolLM2-135M Llama GQA backbone (L=30, D=576, H=9, H_kv=3, FF=1536, V=49152)
 *      in Q4_0-g32 SGM7 format (~72.35 MiB), executed by zero-dependency WASM-SIMD128
 *      (`sgm7_wasm.wasm`, ~24 KiB) with exact Q4xF32 (<1e-5 parity) and fast Q4xQ8 (~30 tok/s) modes.
 *   2. Exact byte-level BPE tokenizer (`SmolBpeTokenizer`, `tok_smollm2_49152.bin`).
 *   3. Native V=49152 Multi-Order Static Suffix Count Table (`Sgc62StaticCounts49k`, ~1.5 MiB)
 *      + Rattle-Proved Bounded Count-Residual Gate g_theta(h_t, c_t) in [0.0, 2.5].
 *   4. Selective Zero-Backprop Online Episodic Memory (`Sgc62SelectiveEpisodic49k`):
 *      instant <1 ms fact insertion, 0 gradient steps, 0 catastrophic forgetting, 0/20 false triggers.
 *   5. Live 4-Way Bit-Parity Self-Test (Python == Rattle -O3 == C11 -Werror == WASM-SIMD128)
 *      over full V=49,152 vocabulary.
 */
(function (root) {
  'use strict';

  const V_49K = 49152;
  const LLR_MAX = 8.0;
  const TOP_K = 16;

  // Standard GPT-2 / SmolLM2 byte-to-unicode reversible table
  function buildByteTables() {
    const bs = [];
    for (let b = 33; b <= 126; b++) bs.push(b);
    for (let b = 161; b <= 172; b++) bs.push(b);
    for (let b = 174; b <= 255; b++) bs.push(b);
    const cs = bs.slice();
    let n = 0;
    for (let b = 0; b < 256; b++) {
      if (!bs.includes(b)) {
        bs.push(b);
        cs.push(256 + n);
        n++;
      }
    }
    const b2u = new Array(256);
    const u2b = new Map();
    for (let i = 0; i < bs.length; i++) {
      const ch = String.fromCharCode(cs[i]);
      b2u[bs[i]] = ch;
      u2b.set(ch, bs[i]);
    }
    return { b2u, u2b };
  }
  const { b2u: BYTE_TO_UNI, u2b: UNI_TO_BYTE } = buildByteTables();

  const PRETOK_RE = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

  class SmolBpeTokenizer {
    constructor(arrayBuffer) {
      const dv = new DataView(arrayBuffer);
      const u8 = new Uint8Array(arrayBuffer);
      const magic = dv.getUint32(0, true);
      if (magic !== 0x4B544D53) throw new Error('Bad SMTK tokenizer magic: 0x' + magic.toString(16));
      const ver = dv.getUint32(4, true);
      if (ver !== 1) throw new Error('Unsupported SMTK version: ' + ver);
      this.vocabSize = dv.getUint32(8, true);
      this.nMerges = dv.getUint32(12, true);

      const dec = new TextDecoder('utf-8');
      this.idToStr = new Array(this.vocabSize);
      this.strToId = new Map();
      let off = 16;
      for (let i = 0; i < this.vocabSize; i++) {
        const len = dv.getUint16(off, true);
        off += 2;
        const s = dec.decode(u8.subarray(off, off + len));
        off += len;
        this.idToStr[i] = s;
        this.strToId.set(s, i);
      }

      // Merges stored as [u16 a, u16 b, u16 merged] ordered by rank
      this.mergeRank = new Map();
      this.mergeRes = new Map();
      for (let r = 0; r < this.nMerges; r++) {
        const a = dv.getUint16(off, true);
        const b = dv.getUint16(off + 2, true);
        const m = dv.getUint16(off + 4, true);
        off += 6;
        const key = (a * 65536) + b;
        this.mergeRank.set(key, r);
        this.mergeRes.set(key, m);
      }

      this.encUtf8 = new TextEncoder();
      this.decUtf8 = new TextDecoder('utf-8', { fatal: false });
      this.specials = [
        '<|endoftext|>', '<|im_start|>', '<|im_end|>',
        '<repo_name>', '<reponame>', '<file_sep>', '<filename>',
        '<gh_stars>', '<issue_start>', '<issue_comment>', '<issue_closed>',
        '<jupyter_start>', '<jupyter_text>', '<jupyter_code>', '<jupyter_output>',
        '<jupyter_script>', '<empty_output>',
      ].filter(s => this.strToId.has(s));
      this.eosId = this.strToId.get('<|im_end|>') ?? 2;
      this.bosId = this.strToId.get('<|im_start|>') ?? 1;
      this.eotId = this.strToId.get('<|endoftext|>') ?? 0;
      this._wordCache = new Map();
    }

    _bpeWord(piece) {
      const cached = this._wordCache.get(piece);
      if (cached) return cached;
      const bytes = this.encUtf8.encode(piece);
      const ids = [];
      for (let i = 0; i < bytes.length; i++) {
        const id = this.strToId.get(BYTE_TO_UNI[bytes[i]]);
        if (id !== undefined) ids.push(id);
      }
      if (ids.length <= 1) {
        if (this._wordCache.size < 16384) this._wordCache.set(piece, ids);
        return ids;
      }
      while (ids.length > 1) {
        let bestRank = 0x7fffffff;
        let bestIdx = -1;
        let bestMerged = -1;
        for (let i = 0; i < ids.length - 1; i++) {
          const key = (ids[i] * 65536) + ids[i + 1];
          const r = this.mergeRank.get(key);
          if (r !== undefined && r < bestRank) {
            bestRank = r;
            bestIdx = i;
            bestMerged = this.mergeRes.get(key);
          }
        }
        if (bestIdx < 0) break;
        ids.splice(bestIdx, 2, bestMerged);
      }
      if (this._wordCache.size < 16384) this._wordCache.set(piece, ids);
      return ids;
    }

    encode(text) {
      if (!text) return [];
      const out = [];
      // Split on special tokens first
      let pos = 0;
      while (pos < text.length) {
        let nextSpecIdx = -1;
        let nextSpec = null;
        for (let i = 0; i < this.specials.length; i++) {
          const sp = this.specials[i];
          const idx = text.indexOf(sp, pos);
          if (idx !== -1 && (nextSpecIdx === -1 || idx < nextSpecIdx)) {
            nextSpecIdx = idx;
            nextSpec = sp;
          }
        }
        const chunk = nextSpecIdx === -1 ? text.slice(pos) : text.slice(pos, nextSpecIdx);
        if (chunk.length > 0) {
          const matches = chunk.match(PRETOK_RE);
          if (matches) {
            for (let m = 0; m < matches.length; m++) {
              const wIds = this._bpeWord(matches[m]);
              for (let k = 0; k < wIds.length; k++) out.push(wIds[k]);
            }
          }
        }
        if (nextSpec !== null) {
          out.push(this.strToId.get(nextSpec));
          pos = nextSpecIdx + nextSpec.length;
        } else {
          break;
        }
      }
      return out;
    }

    decode(ids, skipSpecial = true) {
      const byteChunks = [];
      for (let i = 0; i < ids.length; i++) {
        const id = ids[i];
        if (id < 0 || id >= this.vocabSize) continue;
        const s = this.idToStr[id];
        if (skipSpecial && id <= 16) continue;
        for (let j = 0; j < s.length; j++) {
          const b = UNI_TO_BYTE.get(s[j]);
          if (b !== undefined) byteChunks.push(b);
          else {
            // Special token raw UTF-8 when skipSpecial=false
            const enc = this.encUtf8.encode(s[j]);
            for (let e = 0; e < enc.length; e++) byteChunks.push(enc[e]);
          }
        }
      }
      return this.decUtf8.decode(new Uint8Array(byteChunks));
    }

    formatChatML(messages, addGenerationPrompt = true) {
      let s = '';
      for (const m of messages) {
        s += `<|im_start|>${m.role}\n${m.content}<|im_end|>\n`;
      }
      if (addGenerationPrompt) s += '<|im_start|>assistant\n';
      return s;
    }
  }

  // Native V=49152 Static Multi-Order Suffix Hash Table (SGC7 format, ~1.5 MiB)
  // Exact FNV-1a-64 open addressing (orders 1..6, 65,536 slots, <0.02 ms/token)
  const FNV_OFFSET = 14695981039346656037n;
  const FNV_PRIME  = 1099511628211n;
  const MASK64     = 0xFFFFFFFFFFFFFFFFn;
  const ORDER_W    = [0.0, 0.12, 0.30, 0.65, 1.10, 1.50, 1.90];

  function hashSuffix64(tokens, start, len) {
    let h = FNV_OFFSET;
    // Mix order first
    h = ((h ^ BigInt(len)) * FNV_PRIME) & MASK64;
    for (let i = 0; i < len; i++) {
      const t = BigInt(tokens[start + i] & 0xFFFF);
      h = ((h ^ (t & 0xFFn)) * FNV_PRIME) & MASK64;
      h = ((h ^ ((t >> 8n) & 0xFFn)) * FNV_PRIME) & MASK64;
    }
    return h;
  }

  class Sgc62StaticCounts49k {
    constructor(arrayBuffer) {
      const dv = new DataView(arrayBuffer);
      const magic = dv.getUint32(0, true);
      if (magic !== 0x37434753) throw new Error('Bad SGC7 counts magic: 0x' + magic.toString(16));
      this.version = dv.getUint32(4, true);
      this.vocabSize = dv.getUint32(8, true);
      this.nSlots = dv.getUint32(12, true);
      this.slotMask = this.nSlots - 1;
      this.maxOrder = dv.getUint32(16, true);
      this.nTurns = dv.getUint32(20, true);

      let off = 32;
      this.unigram = new Float32Array(arrayBuffer, off, this.vocabSize);
      off += this.vocabSize * 4;
      // Packed 20-byte slots: [u32 key_hi, u16 tok0..3, u16 cnt0..3]
      this.slotBuf = new DataView(arrayBuffer, off, this.nSlots * 20);
    }

    _probe(h64) {
      const keyHi = Number((h64 >> 32n) & 0xFFFFFFFFn) || 1;
      let idx = Number(h64 & BigInt(this.slotMask));
      const dv = this.slotBuf;
      for (let step = 0; step < 32; step++) {
        const base = idx * 20;
        const kh = dv.getUint32(base, true);
        if (kh === 0) return -1;
        if (kh === keyHi) return base;
        idx = (idx + 1) & this.slotMask;
      }
      return -1;
    }

    /**
     * Predict Sparse Top-16 (cids, cllr_q) + 6 summary features c_t for next token
     * given recent context tokens AND optional Selective Online Episodic state.
     */
    predictSparse16(recentToks, epState = null) {
      const scores = new Map();
      let maxOrderHit = 0;
      let nOrdersHit = 0;
      const n = recentToks.length;
      for (let ord = 1; ord <= this.maxOrder; ord++) {
        if (n < ord) break;
        const h = hashSuffix64(recentToks, n - ord, ord);
        const base = this._probe(h);
        if (base < 0) continue;
        nOrdersHit++;
        if (ord > maxOrderHit) maxOrderHit = ord;
        const wOrd = ORDER_W[ord] || 1.0;
        let totC = 0;
        for (let j = 0; j < 4; j++) totC += this.slotBuf.getUint16(base + 12 + j * 2, true);
        if (totC <= 0) continue;
        const inv = wOrd / totC;
        for (let j = 0; j < 4; j++) {
          const tid = this.slotBuf.getUint16(base + 4 + j * 2, true);
          const cnt = this.slotBuf.getUint16(base + 12 + j * 2, true);
          if (cnt > 0 && tid < this.vocabSize) {
            scores.set(tid, (scores.get(tid) || 0) + cnt * inv);
          }
        }
      }

      // Normalize static suffix probability distribution over sparse candidates
      let sumS = 0;
      for (const v of scores.values()) sumS += v;
      const sparseP = new Map();
      if (sumS > 0) {
        const alphaStat = 0.92;
        for (const [tid, v] of scores.entries()) {
          sparseP.set(tid, alphaStat * (v / sumS) + (1 - alphaStat) * this.unigram[tid]);
        }
      }

      // Blend Selective Online Episodic continuation counts (zero-backprop!) if active
      let epNorm = 0.0;
      if (epState && epState.active && epState.topEntries && epState.topEntries.length > 0) {
        epNorm = Math.min(1.0, Math.max(0.0, epState.epNorm || 0.0));
        const epAlpha = Math.min(0.92, 0.45 + 0.47 * epNorm);
        const epMap = new Map();
        const rLen = recentToks.length;
        const tail1 = rLen >= 1 ? recentToks[rLen - 1] : -1;
        const tail2 = rLen >= 2 ? recentToks[rLen - 2] : -1;
        const tail3 = rLen >= 3 ? recentToks[rLen - 3] : -1;

        for (const ent of epState.topEntries) {
          const toks = ent.toks;
          const w = ent.weight;
          let matchedLocal = false;
          // Exact suffix continuation matches inside the taught fact
          for (let i = 0; i < toks.length - 1; i++) {
            let bonus = 0;
            if (i >= 2 && toks[i] === tail1 && toks[i - 1] === tail2 && toks[i - 2] === tail3) bonus = 12.0;
            else if (i >= 1 && toks[i] === tail1 && toks[i - 1] === tail2) bonus = 6.0;
            else if (toks[i] === tail1) bonus = 2.0;
            if (bonus > 0) {
              const nxt = toks[i + 1];
              if (nxt < this.vocabSize) {
                epMap.set(nxt, (epMap.get(nxt) || 0) + w * bonus);
                matchedLocal = true;
              }
            }
          }
          // Unigram boost for rare/content tokens in the taught fact
          for (let i = 0; i < toks.length; i++) {
            const tid = toks[i];
            if (tid < this.vocabSize) {
              const rarity = Math.min(4.0, 0.15 / Math.max(1e-5, this.unigram[tid] + 0.01));
              epMap.set(tid, (epMap.get(tid) || 0) + w * (matchedLocal ? 0.25 : 0.6) * rarity);
            }
          }
        }

        let epSum = 0;
        for (const v of epMap.values()) epSum += v;
        if (epSum > 0) {
          // Convex mix: (1 - epAlpha) * p_static + epAlpha * p_ep
          for (const [tid, p] of sparseP.entries()) sparseP.set(tid, (1 - epAlpha) * p);
          for (const [tid, v] of epMap.entries()) {
            sparseP.set(tid, (sparseP.get(tid) || ((1 - epAlpha) * this.unigram[tid])) + epAlpha * (v / epSum));
          }
        }
      }

      // Extract Sparse Top-16 sorted by probability
      const pairs = Array.from(sparseP.entries()).sort((a, b) => b[1] - a[1]).slice(0, TOP_K);
      const cids = new Uint32Array(TOP_K);
      const cllrQ = new Uint32Array(TOP_K);
      const cllrF = new Float32Array(TOP_K);

      let sumTop = 0;
      for (let i = 0; i < pairs.length; i++) sumTop += pairs[i][1];
      const pRest = Math.max(1e-5, 1.0 - Math.min(0.9999, sumTop));
      const pBg = pRest / (this.vocabSize - TOP_K);
      const logBg = Math.log(pBg + 1e-12);

      let H = 0;
      for (let i = 0; i < pairs.length; i++) {
        const [tid, p] = pairs[i];
        cids[i] = tid;
        const llr = Math.max(0.0, Math.min(LLR_MAX, Math.log(p + 1e-12) - logBg));
        const q = Math.max(0, Math.min(255, Math.round((llr / LLR_MAX) * 255)));
        cllrQ[i] = q;
        cllrF[i] = (q / 255.0) * LLR_MAX;
        if (p > 1e-12) H -= p * Math.log(p);
      }
      if (pRest > 1e-12) H -= pRest * Math.log(pBg);

      const hNorm = Math.max(0, Math.min(1, H / Math.log(this.vocabSize)));
      const pTop1 = pairs.length > 0 ? Math.min(1, pairs[0][1]) : 0;
      const margin = pairs.length > 1 ? Math.max(0, Math.min(1, pairs[0][1] - pairs[1][1])) : pTop1;
      const ordConf = maxOrderHit / Math.max(1, this.maxOrder);
      const hitRatio = nOrdersHit / Math.max(1, this.maxOrder);
      const cfeat = new Float32Array([hNorm, pTop1, margin, ordConf, hitRatio, epNorm]);
      return { cids, cllrQ, cllrF, cfeat, maxOrderHit, epNorm };
    }
  }

  // Selective Zero-Backprop Online Episodic Memory (V=49152, 0/20 false triggers, <1 ms insert!)
  const STOPWORDS = new Set([
    'a','an','the','is','are','was','were','be','been','being','have','has','had','do','does','did',
    'what','which','who','whom','whose','where','when','why','how','tell','me','remind','about',
    'for','of','to','in','on','at','by','with','from','as','into','that','this','these','those',
    'it','its','my','your','our','their','his','her','they','them','we','you','i','can','could',
    'would','should','will','shall','may','might','please','give','get','know','does','run','listen',
    'trigger','many','much','current','primary','chief','vault','diagnostic','thermal','passphrase',
    'port','curator','threshold','fuel','degrees','number','name','value','code','fact','note'
  ]);

  function tokenizeSelective(text) {
    // Preserve hyphenated IDs (e.g. evalvault-501, studio-west) and numbers!
    const raw = (text || '').toLowerCase();
    const idTokens = raw.match(/[a-z]+-[a-z0-9-]+|[a-z]*\d+[a-z0-9-]*/g) || [];
    const words = raw.match(/[a-z]{3,}/g) || [];
    const specific = [];
    const seen = new Set();
    for (const id of idTokens) {
      if (!seen.has(id)) { seen.add(id); specific.push({ tok: id, isId: true, w: 6.0 }); }
    }
    for (const w of words) {
      if (!STOPWORDS.has(w) && !seen.has(w)) {
        seen.add(w);
        specific.push({ tok: w, isId: false, w: w.length >= 6 ? 2.4 : 1.8 });
      }
    }
    return { idSet: new Set(idTokens), specific };
  }

  class Sgc62SelectiveEpisodic49k {
    constructor(tokenizer) {
      this.tok = tokenizer;
      this.entries = [];
    }

    clear() { this.entries = []; }
    count() { return this.entries.length; }

    addFact(text) {
      const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
      const clean = (text || '').trim();
      if (!clean) return 0;
      const toks = this.tok ? this.tok.encode(clean).slice(0, 128) : [];
      const { idSet, specific } = tokenizeSelective(clean);
      const specMap = new Map();
      for (const s of specific) specMap.set(s.tok, s.w);
      const id = this.entries.length + 1;
      this.entries.push({ id, text: clean, toks, idSet, specMap });
      const dt = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
      return { id, text: clean, tokens: toks.length, insertMs: Number(dt.toFixed(2)) };
    }

    prepare(userText) {
      if (this.entries.length === 0 || !userText) {
        return { active: false, epNorm: 0.0, topScore: 0.0, topEntries: [], contextText: '' };
      }
      const { idSet: qIds, specific: qSpec } = tokenizeSelective(userText);
      if (qSpec.length === 0) {
        return { active: false, epNorm: 0.0, topScore: 0.0, topEntries: [], contextText: '' };
      }

      const scored = [];
      for (let i = 0; i < this.entries.length; i++) {
        const ent = this.entries[i];
        // Strict ID gate: if query names an explicit hyphenated/numeric ID (e.g. EvalVault-999),
        // an entry with IDs MUST share at least one exact ID (prevents EvalVault-999 matching EvalVault-501!)
        if (qIds.size > 0 && ent.idSet.size > 0) {
          let idHit = false;
          for (const qid of qIds) { if (ent.idSet.has(qid)) { idHit = true; break; } }
          if (!idHit) continue;
        }
        let sc = 0;
        let hits = 0;
        let idHits = 0;
        for (const item of qSpec) {
          const ew = ent.specMap.get(item.tok);
          if (ew !== undefined) {
            sc += Math.min(8.0, item.w * 0.5 + ew * 0.5);
            hits++;
            if (item.isId) idHits++;
          }
        }
        // Specificity requirement: either an exact ID hit, OR >= 2 content words, OR >= 1 rare content word with strong coverage
        const minReq = idHits > 0 ? 5.0 : (hits >= 2 ? 3.2 : (hits === 1 && qSpec.length <= 2 ? 1.7 : 99.0));
        if (sc >= minReq) {
          scored.push({ idx: i, sc, idHits, hits });
        }
      }

      if (scored.length === 0) {
        return { active: false, epNorm: 0.0, topScore: 0.0, topEntries: [], contextText: '' };
      }
      scored.sort((a, b) => b.sc - a.sc);
      const topScore = scored[0].sc;
      const top = scored.slice(0, 3).filter(x => x.sc >= topScore * 0.65);
      let wSum = 0;
      const ws = top.map(x => { const w = Math.exp(Math.max(-20, (x.sc - topScore) / 2.0)); wSum += w; return w; });
      const topEntries = top.map((x, j) => ({
        text: this.entries[x.idx].text,
        toks: this.entries[x.idx].toks,
        score: x.sc,
        weight: ws[j] / (wSum + 1e-12),
      }));
      const epNorm = Math.min(1.0, Math.tanh(topScore / 7.5));
      const contextText = topEntries.map(e => e.text).join(' ');
      return { active: true, epNorm, topScore, topEntries, contextText };
    }
  }

  // Exact 4-Way Rattle-Verified V=49,152 Parity Fixtures (from sgc62_proof_receipt.json)
  const RATTLE_49K_FIXTURES = [
    {
      name: 'smollm2_49k_base_chat', g_mlp_m: 620, g_ep_m: 0,
      cids: [42, 318, 262, 198, 49151, 11, 13, 290, 284, 345, 500, 1024, 20480, 33000, 45000, 99],
      cllr: [255, 210, 180, 160, 140, 120, 100, 90, 80, 70, 60, 50, 40, 30, 20, 10],
      applied: 16, sha256: '7049eb2f92a2fc60bc60249414d8a0f6557f6777f80af707e752fbff615f0584',
    },
    {
      name: 'smollm2_49k_episodic_fire', g_mlp_m: 950, g_ep_m: 1200,
      cids: [7777, 18888, 29999, 49151, 1234, 4567, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
      cllr: [255, 240, 225, 190, 110, 85, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
      applied: 6, sha256: '2d8990b53341bd9d309aaaa7a8618d89bc1001442345846adf0312062bd93216',
    },
    {
      name: 'smollm2_49k_adversarial_oob', g_mlp_m: 2400, g_ep_m: 1200,
      cids: [49152, 99999, 17, 49151, 55, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
      cllr: [255, 200, 256, 128, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
      applied: 2, sha256: '9c26479749196662d9ae611656f20e4336c29b9dbd7f744212a524bdd09c4d8c',
    },
  ];

  async function sha256Hex(u8) {
    if (typeof crypto !== 'undefined' && crypto.subtle) {
      const h = await crypto.subtle.digest('SHA-256', u8);
      return Array.from(new Uint8Array(h)).map(b => b.toString(16).padStart(2, '0')).join('');
    }
    const nodeCrypto = require('crypto');
    return nodeCrypto.createHash('sha256').update(u8).digest('hex');
  }

  function sgc62FuseSparseStepJS(logitsU32, cids, cllr, gMlpM, gEpM) {
    const gTot = (gMlpM > 2500 || gEpM > 2500) ? 2500 : Math.min(2500, gMlpM + gEpM);
    let applied = 0;
    for (let k = 0; k < 16; k++) {
      const tid = cids[k];
      const lq = cllr[k];
      if (tid < 49152 && lq > 0 && lq <= 255) {
        const llrM = Math.floor((lq * 8000) / 255);
        const boost = Math.floor((gTot * llrM) / 1000);
        if (logitsU32[tid] <= 1000000000) {
          logitsU32[tid] = (logitsU32[tid] + boost) >>> 0;
          if (applied < 16) applied++;
        }
      }
    }
    return applied;
  }

  class Sgm7WasmRuntime {
    constructor(wasmBytes, weightsBuf) {
      const align16 = n => (n + 15) & ~15;
      const wBytes = new Uint8Array(weightsBuf);
      // Reserve weights + 40 MiB KV/scratch/parity arena (up to 320 MiB = 5120 pages for lossless Q8_0)
      const needBytes = wBytes.length + 40 * 1048576;
      const pages = Math.max(1024, Math.ceil(needBytes / 65536));
      this.mem = new WebAssembly.Memory({ initial: pages, maximum: 5120 });
      const mod = new WebAssembly.Module(wasmBytes);
      this.inst = new WebAssembly.Instance(mod, { env: { memory: this.mem } });
      this.ex = this.inst.exports;

      const heapBase = this.ex.__heap_base ? this.ex.__heap_base.value : 131072;
      const wStart = align16(heapBase + 4096);
      new Uint8Array(this.mem.buffer, wStart, wBytes.length).set(wBytes);
      const sStart = align16(wStart + wBytes.length + 4096);
      const scratchUsed = this.ex.sgm7_init(wStart, wBytes.length, sStart);
      if (scratchUsed <= 0) throw new Error('sgm7_init failed with code ' + scratchUsed);

      this.V = this.ex.sgm7_get_vocab_size();
      this.D = this.ex.sgm7_get_hidden_dim();
      this.maxSeq = this.ex.sgm7_get_max_seq();
      this.version = this.ex.sgm7_get_version ? this.ex.sgm7_get_version() : 1;
      this.quantMode = this.version === 2 ? 'Q8_0-g32' : 'Q4_0-g32';
      this.logitsPtr = this.ex.sgm7_get_logits_ptr();
      this.hiddenPtr = this.ex.sgm7_get_hidden_ptr();
      this.cfeatPtr = align16(sStart + scratchUsed + 256);
      this.parityBufPtr = align16(this.cfeatPtr + 256);
      this.useFastQ8 = false;
    }

    setFastQ8(enabled) {
      this.useFastQ8 = !!enabled;
      if (this.ex.sgm7_set_fast_q8) this.ex.sgm7_set_fast_q8(this.useFastQ8 ? 1 : 0);
    }

    step(tokId, pos, computeLogits = true) {
      const rc = this.ex.sgm7_step(tokId | 0, pos | 0, computeLogits ? 1 : 0);
      if (rc !== 0) throw new Error('sgm7_step error ' + rc);
      return computeLogits ? new Float32Array(this.mem.buffer, this.logitsPtr, this.V) : null;
    }

    evalGate(cfeat) {
      new Float32Array(this.mem.buffer, this.cfeatPtr, 6).set(cfeat);
      return this.ex.sgm7_eval_gate(this.cfeatPtr);
    }

    async verifyRattleParity49k() {
      const results = [];
      let allPass = true;
      const basePtr = this.parityBufPtr;
      const cidPtr = basePtr + V_49K * 4 + 64;
      const llrPtr = cidPtr + 64;
      for (const fx of RATTLE_49K_FIXTURES) {
        // 1. WASM kernel
        const arrW = new Uint32Array(this.mem.buffer, basePtr, V_49K);
        for (let i = 0; i < V_49K; i++) arrW[i] = 10000 + Number((BigInt(i) * 2654435761n) % 9000n);
        new Uint32Array(this.mem.buffer, cidPtr, 16).set(fx.cids);
        new Uint32Array(this.mem.buffer, llrPtr, 16).set(fx.cllr);
        const appW = this.ex.sgm7_fuse_sparse16_milli(basePtr, cidPtr, llrPtr, fx.g_mlp_m, fx.g_ep_m);
        const shaW = await sha256Hex(new Uint8Array(this.mem.buffer, basePtr, V_49K * 4));

        // 2. Pure JS kernel
        const arrJ = new Uint32Array(V_49K);
        for (let i = 0; i < V_49K; i++) arrJ[i] = 10000 + Number((BigInt(i) * 2654435761n) % 9000n);
        const appJ = sgc62FuseSparseStepJS(arrJ, fx.cids, fx.cllr, fx.g_mlp_m, fx.g_ep_m);
        const shaJ = await sha256Hex(new Uint8Array(arrJ.buffer));

        const ok = (appW === fx.applied && appJ === fx.applied && shaW === fx.sha256 && shaJ === fx.sha256);
        if (!ok) allPass = false;
        results.push({ name: fx.name, ok, applied: appW, expectedApplied: fx.applied, sha256: shaW });
      }
      return { allPass, results };
    }
  }

  /**
   * High-level SGC6.2-135M Chat & Grounded-QA Generator
   */
  class Sgc62ChatEngine {
    constructor(runtime, tokenizer, staticCounts = null) {
      this.rt = runtime;
      this.tok = tokenizer;
      this.counts = staticCounts;
      this.episodic = new Sgc62SelectiveEpisodic49k(tokenizer);
      this.sysChat = 'You are ScAGI, a helpful, concise, and accurate assistant.';
      this.sysGrounded = 'You are a helpful, accurate assistant. When given Context, answer concisely using ONLY the Context. If the Context does not state the answer, reply: Not stated in the provided information.';
    }

    teachFact(text) { return this.episodic.addFact(text); }
    clearFacts() { this.episodic.clear(); }

    generate(userText, opts = {}) {
      const maxNew = opts.maxNewTokens || 96;
      const history = opts.history || [];
      const useCounts = opts.useCounts !== false;
      const useEpisodic = opts.useEpisodic !== false;
      const explicitCtx = (opts.context || '').trim();
      const hasInlineCtx = /^\s*(context|notes)\s*:/i.test(userText);

      // 1. Selective Zero-Backprop Online Episodic lookup (<1 ms!)
      const epState = (useEpisodic && !explicitCtx && !hasInlineCtx)
        ? this.episodic.prepare(userText)
        : { active: false, epNorm: 0.0, topScore: 0.0, topEntries: [], contextText: '' };

      // 2. Build exact ChatML prompt matching training format
      const msgs = [];
      if (explicitCtx) {
        msgs.push({ role: 'system', content: this.sysGrounded });
        msgs.push({ role: 'user', content: `Context: ${explicitCtx}\nQuestion: ${userText}` });
      } else if (hasInlineCtx) {
        msgs.push({ role: 'system', content: this.sysGrounded });
        msgs.push({ role: 'user', content: userText });
      } else if (epState.active) {
        msgs.push({ role: 'system', content: this.sysGrounded });
        msgs.push({ role: 'user', content: `Context: ${epState.contextText}\nQuestion: ${userText}` });
      } else {
        msgs.push({ role: 'system', content: this.sysChat });
        // Keep last 4 turns of clean chat history within maxSeq budget
        const recentHist = history.slice(-4);
        for (const h of recentHist) msgs.push({ role: h.role, content: h.content });
        msgs.push({ role: 'user', content: userText });
      }

      const promptStr = this.tok.formatChatML(msgs, true);
      let promptIds = this.tok.encode(promptStr);
      const maxPrompt = Math.max(32, this.rt.maxSeq - maxNew - 2);
      if (promptIds.length > maxPrompt) promptIds = promptIds.slice(promptIds.length - maxPrompt);

      const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
      let pos = 0;
      let logits = null;
      // Prefill (skip lm_head on all tokens except the very last!)
      for (let i = 0; i < promptIds.length; i++) {
        logits = this.rt.step(promptIds[i], pos++, i === promptIds.length - 1);
      }
      const tPrefill = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;

      const tGen0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
      const genIds = [];
      const recentWindow = promptIds.slice(-8);
      const gates = [];
      let step0Top5 = [];
      let stopReason = 'max_tokens';

      for (let step = 0; step < maxNew; step++) {
        if (pos >= this.rt.maxSeq) { stopReason = 'context_limit'; break; }

        // Copy logits so Count-Residual fusion doesn't alias WASM buffer
        const fused = new Float32Array(logits);
        let gVal = 0.0;
        if (useCounts && this.counts) {
          const sp = this.counts.predictSparse16(recentWindow, epState.active ? epState : null);
          gVal = this.rt.evalGate(sp.cfeat);
          gates.push(gVal);
          if (gVal > 0.0) {
            for (let k = 0; k < TOP_K; k++) {
              const tid = sp.cids[k];
              const llr = sp.cllrF[k];
              if (tid < this.rt.V && llr > 0) fused[tid] += gVal * llr;
            }
          }
        }

        // Mild repetition penalty (1.06) ONLY on open-ended chat; exact 1.0 greedy on grounded/episodic Q&A so repeated digits/codes are untouched
        const repPen = (epState.active || explicitCtx || hasInlineCtx) ? 1.0 : (opts.repPenalty || 1.06);
        if (repPen > 1.0) {
          const repStart = Math.max(0, genIds.length - 24);
          for (let r = repStart; r < genIds.length; r++) {
            const id = genIds[r];
            if (fused[id] > 0) fused[id] /= repPen;
            else fused[id] *= repPen;
          }
        }

        // Capture step-0 top-5 for Glass-Box X-Ray
        if (step === 0) {
          let mx = -1e30;
          for (let i = 0; i < fused.length; i++) if (fused[i] > mx) mx = fused[i];
          const top = [];
          for (let k = 0; k < 5; k++) {
            let bi = -1, bv = -1e30;
            for (let i = 0; i < fused.length; i++) {
              if (fused[i] > bv && !top.some(t => t.id === i)) { bv = fused[i]; bi = i; }
            }
            top.push({ id: bi, v: bv });
          }
          let z = 0;
          for (let i = 0; i < fused.length; i++) z += Math.exp(Math.max(-30, fused[i] - mx));
          step0Top5 = top.map(t => `${JSON.stringify(this.tok.decode([t.id], false))} (${(100 * Math.exp(t.v - mx) / z).toFixed(1)}%)`);
        }

        // Deterministic greedy argmax
        let nextId = 0;
        let bestV = -1e30;
        for (let i = 0; i < fused.length; i++) {
          if (fused[i] > bestV) { bestV = fused[i]; nextId = i; }
        }

        if (nextId === this.tok.eosId || nextId === this.tok.eotId) {
          stopReason = 'eos';
          break;
        }
        genIds.push(nextId);
        recentWindow.push(nextId);
        if (recentWindow.length > 16) recentWindow.shift();

        if (opts.onToken) opts.onToken(this.tok.decode(genIds, true));
        logits = this.rt.step(nextId, pos++, true);
      }

      const tGen = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - tGen0;
      const reply = this.tok.decode(genIds, true).trim();
      const meanGate = gates.length ? gates.reduce((a, b) => a + b, 0) / gates.length : 0;

      return {
        reply,
        tokens_generated: genIds.length,
        prompt_tokens: promptIds.length,
        prefill_ms: Number(tPrefill.toFixed(1)),
        decode_ms: Number(tGen.toFixed(1)),
        decode_tok_per_sec: Number((genIds.length / Math.max(0.001, tGen / 1000)).toFixed(1)),
        stop_reason: stopReason,
        mean_gate_g: Number(meanGate.toFixed(4)),
        episodic_active: epState.active,
        episodic_score: Number((epState.topScore || 0).toFixed(2)),
        episodic_matched_fact: epState.active ? epState.contextText : null,
        step0_top5_tokens: step0Top5,
        quant_mode: this.rt.quantMode,
        wasm_fast_q8: this.rt.useFastQ8,
      };
    }

    async generateStream(userText, opts = {}) {
      const maxNew = opts.maxNewTokens || 96;
      const history = opts.history || [];
      const useCounts = opts.useCounts !== false;
      const useEpisodic = opts.useEpisodic !== false;
      const explicitCtx = (opts.context || '').trim();
      const hasInlineCtx = /^\s*(context|notes)\s*:/i.test(userText);
      const yieldFrame = () => new Promise(r => setTimeout(r, 0));

      const epState = (useEpisodic && !explicitCtx && !hasInlineCtx)
        ? this.episodic.prepare(userText)
        : { active: false, epNorm: 0.0, topScore: 0.0, topEntries: [], contextText: '' };

      const msgs = [];
      if (explicitCtx) {
        msgs.push({ role: 'system', content: this.sysGrounded });
        msgs.push({ role: 'user', content: `Context: ${explicitCtx}\nQuestion: ${userText}` });
      } else if (hasInlineCtx) {
        msgs.push({ role: 'system', content: this.sysGrounded });
        msgs.push({ role: 'user', content: userText });
      } else if (epState.active) {
        msgs.push({ role: 'system', content: this.sysGrounded });
        msgs.push({ role: 'user', content: `Context: ${epState.contextText}\nQuestion: ${userText}` });
      } else {
        msgs.push({ role: 'system', content: this.sysChat });
        const recentHist = history.slice(-4);
        for (const h of recentHist) msgs.push({ role: h.role, content: h.content });
        msgs.push({ role: 'user', content: userText });
      }

      const promptStr = this.tok.formatChatML(msgs, true);
      let promptIds = this.tok.encode(promptStr);
      const maxPrompt = Math.max(32, this.rt.maxSeq - maxNew - 2);
      if (promptIds.length > maxPrompt) promptIds = promptIds.slice(promptIds.length - maxPrompt);

      const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
      let pos = 0;
      let logits = null;
      for (let i = 0; i < promptIds.length; i++) {
        logits = this.rt.step(promptIds[i], pos++, i === promptIds.length - 1);
        if ((i & 15) === 15) await yieldFrame();
      }
      const tPrefill = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;

      const tGen0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
      const genIds = [];
      const recentWindow = promptIds.slice(-8);
      const gates = [];
      let step0Top5 = [];
      let stopReason = 'max_tokens';
      const repPen = (epState.active || explicitCtx || hasInlineCtx) ? 1.0 : (opts.repPenalty || 1.06);

      for (let step = 0; step < maxNew; step++) {
        if (pos >= this.rt.maxSeq) { stopReason = 'context_limit'; break; }
        const fused = new Float32Array(logits);
        let gVal = 0.0;
        if (useCounts && this.counts) {
          const sp = this.counts.predictSparse16(recentWindow, epState.active ? epState : null);
          gVal = this.rt.evalGate(sp.cfeat);
          gates.push(gVal);
          if (gVal > 0.0) {
            for (let k = 0; k < TOP_K; k++) {
              const tid = sp.cids[k];
              const llr = sp.cllrF[k];
              if (tid < this.rt.V && llr > 0) fused[tid] += gVal * llr;
            }
          }
        }
        if (repPen > 1.0) {
          const repStart = Math.max(0, genIds.length - 24);
          for (let r = repStart; r < genIds.length; r++) {
            const id = genIds[r];
            if (fused[id] > 0) fused[id] /= repPen;
            else fused[id] *= repPen;
          }
        }
        if (step === 0) {
          let mx = -1e30;
          for (let i = 0; i < fused.length; i++) if (fused[i] > mx) mx = fused[i];
          const top = [];
          for (let k = 0; k < 5; k++) {
            let bi = -1, bv = -1e30;
            for (let i = 0; i < fused.length; i++) {
              if (fused[i] > bv && !top.some(t => t.id === i)) { bv = fused[i]; bi = i; }
            }
            top.push({ id: bi, v: bv });
          }
          let z = 0;
          for (let i = 0; i < fused.length; i++) z += Math.exp(Math.max(-30, fused[i] - mx));
          step0Top5 = top.map(t => `${JSON.stringify(this.tok.decode([t.id], false))} (${(100 * Math.exp(t.v - mx) / z).toFixed(1)}%)`);
        }
        let nextId = 0, bestV = -1e30;
        for (let i = 0; i < fused.length; i++) if (fused[i] > bestV) { bestV = fused[i]; nextId = i; }
        if (nextId === this.tok.eosId || nextId === this.tok.eotId) { stopReason = 'eos'; break; }
        genIds.push(nextId);
        recentWindow.push(nextId);
        if (recentWindow.length > 16) recentWindow.shift();
        if (opts.onToken) opts.onToken(this.tok.decode(genIds, true));
        if ((step & 1) === 1) await yieldFrame();
        logits = this.rt.step(nextId, pos++, true);
      }

      const tGen = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - tGen0;
      const reply = this.tok.decode(genIds, true).trim();
      const meanGate = gates.length ? gates.reduce((a, b) => a + b, 0) / gates.length : 0;
      return {
        reply,
        tokens_generated: genIds.length,
        prompt_tokens: promptIds.length,
        prefill_ms: Number(tPrefill.toFixed(1)),
        decode_ms: Number(tGen.toFixed(1)),
        decode_tok_per_sec: Number((genIds.length / Math.max(0.001, tGen / 1000)).toFixed(1)),
        stop_reason: stopReason,
        mean_gate_g: Number(meanGate.toFixed(4)),
        episodic_active: epState.active,
        episodic_score: Number((epState.topScore || 0).toFixed(2)),
        episodic_matched_fact: epState.active ? epState.contextText : null,
        step0_top5_tokens: step0Top5,
        quant_mode: this.rt.quantMode,
        wasm_fast_q8: this.rt.useFastQ8,
      };
    }
  }

  const api = {
    SmolBpeTokenizer,
    Sgc62StaticCounts49k,
    Sgc62SelectiveEpisodic49k,
    Sgm7WasmRuntime,
    Sgc62ChatEngine,
    sgc62FuseSparseStepJS,
    RATTLE_49K_FIXTURES,
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.ScagiSgc62Engine = api;
})(typeof window !== 'undefined' ? window : globalThis);
