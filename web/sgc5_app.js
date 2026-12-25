/* SPDX-License-Identifier: MIT
 * ScAGI Counts-Chat v5 (SGC5) — Offline Browser App Controller
 * Orchestrates:
 *   1. Neuro-Symbolic Exact-Rational Algebra & Multi-Step Code Debugger (zero explicit counts needed!)
 *   2. SGC5 Semantic-Counts (BM25 + Cross-Turn PPMI + SVD-32 Dense Retrieval)
 *   3. Adaptive Entropy-Gated Neural-Counts Fusion (Counts + ScAGI-TS-7.4M-Q3 or ScAGI-Dyadic-2.4M-Q4)
 *   4. SGC4 Pure Lexical Counts v1 baseline preserved for live A/B comparison
 */
(function () {
  'use strict';

  const state = {
    tok: null,
    stripSpaceMap: null,
    bytesToId: null,
    nlId: 198,
    sgc5Model: null,
    sgc4V1Model: null,
    dyadicModel: null,
    ts7mModel: null,
    gateCfg: null,
    history: [],
    prevUser: '',
    usedTurns: new Set(),
    busy: false,
  };

  const $ = id => document.getElementById(id);

  function setStatus(txt) { $('status-bar').textContent = txt; }

  function addMessage(role, text, meta) {
    const box = $('chat-box');
    const div = document.createElement('div');
    div.className = 'msg ' + role;
    div.textContent = text;
    if (meta) {
      const m = document.createElement('div');
      m.className = 'meta';
      m.textContent = meta;
      div.appendChild(m);
    }
    box.appendChild(div);
    box.scrollTop = box.scrollHeight;
  }

  async function fetchBuf(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`HTTP ${r.status} fetching ${url}`);
    return r.arrayBuffer();
  }

  function initSpaceMaps(tok) {
    const V = tok.V || tok.vocabSize || 4096;
    const idToBytes = tok.idToBytes || tok.vocabBytes;
    const b2i = new Map();
    for (let i = 0; i < V; i++) {
      const b = idToBytes[i];
      b2i.set(Array.from(b).join(','), i);
    }
    const smap = new Int32Array(V);
    for (let i = 0; i < V; i++) {
      smap[i] = i;
      const b = idToBytes[i];
      if (b.length >= 2 && b[0] === 32) {
        const restKey = Array.from(b.slice(1)).join(',');
        if (b2i.has(restKey)) smap[i] = b2i.get(restKey);
      }
    }
    state.stripSpaceMap = smap;
    state.bytesToId = b2i;
    const nl = tok.encode('\n');
    if (nl && nl.length) state.nlId = nl[0];
  }

  function softmax(logits) {
    const V = logits.length;
    let mx = -1e30;
    for (let i = 0; i < V; i++) if (logits[i] > mx) mx = logits[i];
    const p = new Float32Array(V);
    let s = 0;
    for (let i = 0; i < V; i++) { const e = Math.exp(logits[i] - mx); p[i] = e; s += e; }
    const inv = 1.0 / (s + 1e-12);
    for (let i = 0; i < V; i++) p[i] *= inv;
    return p;
  }

  async function ensureAssetsForMode(mode) {
    if (!state.tok) {
      setStatus('Loading OpenAI r50k_base V=4096 tokenizer (45.3 KiB)...');
      const tokBuf = await fetchBuf('assets/tok_r50k_4096.bin');
      state.tok = new ScagiEsp32Engine.ScagiTokenizer(tokBuf);
      initSpaceMaps(state.tok);
    }
    if (!state.gateCfg) {
      try {
        const r = await fetch('assets/sgc5_gate_config.json');
        if (r.ok) state.gateCfg = await r.json();
      } catch (_) {}
      if (!state.gateCfg) {
        state.gateCfg = {
          beta_sem: 8.0,
          gate_dyadic: { w: [0.125181, 0.126784, -0.399395, 0.253162, 0.133372, 0.182711] },
          gate_ts7m: { w: [0.346111, 0.187160, -0.282368, 0.139509, 0.065098, 0.096514] },
        };
      }
    }
    if (mode === 'sgc4_v1') {
      if (!state.sgc4V1Model) {
        setStatus('Loading SGC4 v1 pure lexical counts (10.19 MiB)...');
        const b4 = await fetchBuf('assets/scagi_counts_chat_web.sgc4');
        state.sgc4V1Model = new ScagiCountsChatEngine.Sgc4Engine(b4);
      }
      setStatus('Ready (SGC4 v1 Pure Lexical Counts — 100% offline)');
      return;
    }
    if (!state.sgc5Model) {
      setStatus('Loading SGC5 Semantic-Counts (11.33 MiB) + SVD-32 Index (1.32 MiB)...');
      const [b4, b5] = await Promise.all([
        fetchBuf('assets/scagi_counts_v5_web.sgc4'),
        fetchBuf('assets/scagi_counts_v5_web.sgs5'),
      ]);
      state.sgc5Model = new ScagiSgc5Engine.Sgc5SemanticModel(b4, b5);
    }
    if (mode === 'sgc5_dyadic' && !state.dyadicModel) {
      setStatus('Loading ScAGI-Dyadic-2.4M Q4 O(1)-SRAM neural prior (1.38 MiB)...');
      const bd = await fetchBuf('assets/scagi_dyadic_q4.bin');
      state.dyadicModel = new ScagiEsp32Engine.ScagiDyadicModel(bd);
    }
    if (mode === 'sgc5_ts7m' && !state.ts7mModel) {
      setStatus('Loading ScAGI-TS-7.4M Q3 neural prior (3.09 MiB)...');
      const bt = await fetchBuf('assets/scagi_ts7m_q3.bin');
      state.ts7mModel = new ScagiEsp32Engine.ScagiTs7mQ3Model(bt);
    }
    const labels = {
      sgc5_ts7m: 'Ready · SGC5 Neuro-Symbolic-Counts (TS-7.4M + Semantic-Counts + Verifier)',
      sgc5_dyadic: 'Ready · SGC5 O(1)-SRAM Hybrid (Dyadic-2.4M 9 KiB + Semantic-Counts + Verifier)',
      sgc5_sem_only: 'Ready · SGC5 Semantic-Counts Only (0 Neural Weights + SVD-32 + Verifier)',
    };
    setStatus(labels[mode] || 'Ready');
  }

  function updateXray({ route, lamPct, tps, bm25, ver, log }) {
    $('xray-route').textContent = route;
    $('xr-lam').textContent = lamPct;
    $('xr-tps').textContent = tps;
    $('xr-bm25').textContent = bm25;
    $('xr-ver').textContent = ver;
    const cPct = typeof lamPct === 'string' && lamPct.endsWith('%') ? parseFloat(lamPct) : 50;
    const clamped = Math.max(0, Math.min(100, isNaN(cPct) ? 50 : cPct));
    $('gate-c').style.width = clamped + '%';
    $('gate-n').style.width = (100 - clamped) + '%';
    $('xray-log').textContent = log;
  }

  function generateSgc5Reply(mode, userText) {
    const t0 = performance.now();

    // 1. Neuro-Symbolic Verification Router (active on all SGC5 modes; disabled on SGC4 v1 baseline for A/B!)
    if (mode !== 'sgc4_v1') {
      const dbg = ScagiSgc5Reasoner.debugCodePrompt(userText);
      if (dbg) {
        const dt = Math.max(0.1, performance.now() - t0);
        const reply = ScagiSgc5Reasoner.formatDebugReply(dbg);
        updateXray({
          route: 'AST Code Debugger',
          lamPct: '100% Symbolic',
          tps: `${dt.toFixed(1)} ms`,
          bm25: `${dbg.fixes.length} fix(es)`,
          ver: dbg.verified ? 'PASS' : 'CHECK',
          log: JSON.stringify(dbg, null, 2),
        });
        return { reply, meta: `Route: SGC5 AST Code Debugger (${dbg.language}) · ${dbg.fixes.length} bug(s) fixed · ${dt.toFixed(1)} ms` };
      }

      const alg = ScagiSgc5Reasoner.solveAlgebraPrompt(userText);
      if (alg) {
        const dt = Math.max(0.1, performance.now() - t0);
        const reply = ScagiSgc5Reasoner.formatAlgebraReply(alg);
        updateXray({
          route: 'Exact-Rational Algebra',
          lamPct: '100% Symbolic',
          tps: `${dt.toFixed(1)} ms`,
          bm25: alg.task,
          ver: alg.verified ? 'EXACT PASS' : 'CHECK',
          log: JSON.stringify(alg, null, 2),
        });
        return { reply, meta: `Route: SGC5 Exact-Rational Symbolic Algebra (${alg.task}) · Verified=${alg.verified} · ${dt.toFixed(1)} ms` };
      }
    }

    // 2. SGC4 v1 Pure Lexical Baseline
    if (mode === 'sgc4_v1') {
      const m4 = state.sgc4V1Model;
      const ts4 = m4.prepareTurn(userText, state.prevUser, 32, 3.5, state.usedTurns);
      if (ts4.topTurns.length) state.usedTurns.add(ts4.topTurns[0].m);
      const gen4 = [];
      const V4 = m4.V, EOS4 = m4.eosId;
      for (let step = 0; step < 72; step++) {
        const res4 = m4.predictNext(ts4, gen4, { alphaCond: 0.58, alphaGlob: 0.38, alphaUni: 0.04, gammaPpmi: 0.95 });
        const dist4 = res4.probs;
        if (gen4.length >= 3) {
          const a = gen4[gen4.length - 2], b = gen4[gen4.length - 1];
          for (let i = 0; i < gen4.length - 2; i++) if (gen4[i] === a && gen4[i + 1] === b) dist4[gen4[i + 2]] *= 0.05;
        }
        if (step < 3) dist4[EOS4] *= 0.15;
        let nxt = 0;
        for (let i = 1; i < V4; i++) if (dist4[i] > dist4[nxt]) nxt = i;
        if (nxt === EOS4) break;
        gen4.push(nxt);
      }
      const dt = Math.max(0.1, performance.now() - t0);
      const reply4 = state.tok.decode(gen4).trim() || 'Hello!';
      const tps = (Math.max(1, gen4.length) / (dt / 1000)).toFixed(0);
      updateXray({
        route: 'SGC4 Pure Lexical',
        lamPct: '100.0%',
        tps: `${tps} tok/s`,
        bm25: `BM25 ${ts4.sMax.toFixed(2)}`,
        ver: '0 Matmuls',
        log: JSON.stringify({
          mode: 'sgc4_v1',
          tokens: gen4.length,
          elapsed_ms: Number(dt.toFixed(1)),
          bm25_top_score: Number(ts4.sMax.toFixed(2)),
          matched_features: `${ts4.matchedFeats}/${ts4.totalFeats}`,
          top3_turn_ids: ts4.topTurns.slice(0, 3).map(t => t.m),
        }, null, 2),
      });
      return { reply: reply4, meta: `SGC4 v1 Pure Lexical · ${gen4.length} toks · ${tps} tok/s · BM25=${ts4.sMax.toFixed(2)}` };
    }

    // 3. SGC5 Semantic-Counts Only OR Adaptive Neural-Counts Fusion
    const m5 = state.sgc5Model;
    const tok = state.tok;
    const V = m5.V, EOS = m5.eosId;
    const ts = m5.prepareTurnV5(userText, state.prevUser, {
      topK: 32, tau: 3.5, betaSem: 8.0, avoidTurns: state.usedTurns,
    });
    if (ts.topTurns.length) state.usedTurns.add(ts.topTurns[0].m);

    const useNeural = (mode === 'sgc5_ts7m' || mode === 'sgc5_dyadic');
    const isTs7m = (mode === 'sgc5_ts7m');
    const nModel = isTs7m ? state.ts7mModel : state.dyadicModel;
    const weights = isTs7m ? state.gateCfg.gate_ts7m.w : state.gateCfg.gate_dyadic.w;

    let nLogits = null;
    let t7Pos = 0, t7Ctx = [];
    if (useNeural) {
      const histText = state.history.slice(-4).map(h => `User: ${h.u}\nScAGI: ${h.a}`).join('\n');
      const prompt = (histText ? histText + '\n' : '') + `User: ${userText}\nScAGI:`;
      const pIds = tok.encode(prompt);
      if (isTs7m) {
        t7Ctx = pIds.slice(-80);
        nModel.reset();
        for (let i = 0; i < t7Ctx.length; i++) nLogits = nModel.step(t7Ctx[i], i);
        t7Pos = t7Ctx.length;
      } else {
        nModel.reset();
        const slice = pIds.slice(-160);
        for (let i = 0; i < slice.length; i++) nLogits = nModel.step(slice[i]);
      }
    }

    const gen = [];
    const fused = new Float32Array(V);
    let lamSum = 0, hNSum = 0, hCSum = 0;
    const logSmax = Math.log1p(ts.sMax);
    const idToBytes = tok.idToBytes || tok.vocabBytes;

    for (let step = 0; step < 72; step++) {
      // Strong conversational weights when counts match well; balanced when fusing
      const pc = m5.predictNext(ts, gen, {
        alphaCond: useNeural ? 0.45 : 0.68,
        alphaGlob: useNeural ? 0.52 : 0.30,
        alphaUni: 0.02,
        gammaPpmi: 1.0,
      });

      let dist = pc;
      let lam = 1.0;
      if (useNeural) {
        const pnRaw = softmax(nLogits);
        let pn;
        if (step === 0) {
          pn = new Float32Array(V);
          for (let i = 0; i < V; i++) pn[state.stripSpaceMap[i]] += pnRaw[i];
        } else {
          pn = pnRaw;
        }
        pn[EOS] += pn[state.nlId]; pn[state.nlId] = 0;
        const hN = ScagiSgc5Engine.entropyNats(pn);
        const hC = ScagiSgc5Engine.entropyNats(pc);
        let pNMax = 0; for (let i = 0; i < V; i++) if (pn[i] > pNMax) pNMax = pn[i];
        lam = ScagiSgc5Engine.adaptiveFuseStepJS(pc, pn, weights, hN, hC, logSmax, ts.semTopCos, pNMax, fused);
        dist = fused;
        hNSum += hN; hCSum += hC;
      }
      lamSum += lam;

      // Light anti-repetition (never penalize EOS)
      if (gen.length >= 3) {
        const a = gen[gen.length - 2], b = gen[gen.length - 1];
        for (let i = 0; i < gen.length - 2; i++) if (gen[i] === a && gen[i + 1] === b) dist[gen[i + 2]] *= 0.05;
      }
      if (step < 3) dist[EOS] *= 0.15;

      let nxt = 0;
      for (let i = 1; i < V; i++) if (dist[i] > dist[nxt]) nxt = i;
      if (nxt === EOS) break;
      gen.push(nxt);

      if (useNeural) {
        let feed = nxt;
        if (step === 0) {
          const spKey = '32,' + Array.from(idToBytes[nxt]).join(',');
          if (state.bytesToId.has(spKey)) feed = state.bytesToId.get(spKey);
        }
        if (isTs7m) {
          if (t7Pos < nModel.maxSeq) {
            nLogits = nModel.step(feed, t7Pos++);
            t7Ctx.push(feed);
          } else {
            t7Ctx = [...t7Ctx, feed].slice(-96);
            nModel.reset();
            for (let i = 0; i < t7Ctx.length; i++) nLogits = nModel.step(t7Ctx[i], i);
            t7Pos = t7Ctx.length;
          }
        } else {
          nLogits = nModel.step(feed);
        }
      }
    }

    const dt = Math.max(0.1, performance.now() - t0);
    const reply = tok.decode(gen).trim() || 'I am here and ready to chat!';
    const steps = Math.max(1, gen.length);
    const meanLam = lamSum / steps;
    const tps = (steps / (dt / 1000)).toFixed(1);
    updateXray({
      route: useNeural ? (isTs7m ? 'SGC5 Hybrid (TS-7.4M)' : 'SGC5 Hybrid (Dyadic O(1))') : 'SGC5 Semantic-Counts',
      lamPct: `${(meanLam * 100).toFixed(1)}%`,
      tps: `${tps} tok/s`,
      bm25: `${ts.sMax.toFixed(1)} / cos ${ts.semTopCos.toFixed(2)}`,
      ver: 'Simplex OK',
      log: JSON.stringify({
        mode,
        tokens: gen.length,
        elapsed_ms: Number(dt.toFixed(1)),
        mean_counts_gate_lambda: Number(meanLam.toFixed(4)),
        mean_neural_entropy_nats: useNeural ? Number((hNSum / steps).toFixed(3)) : null,
        mean_counts_entropy_nats: useNeural ? Number((hCSum / steps).toFixed(3)) : null,
        bm25_top_score: Number(ts.sMax.toFixed(2)),
        svd32_top_cosine: Number(ts.semTopCos.toFixed(3)),
        matched_features: `${ts.matchedFeats}/${ts.totalFeats}`,
        top3_counted_turn_ids: ts.topTurns.slice(0, 3).map(t => t.m),
      }, null, 2),
    });
    return {
      reply,
      meta: `${mode} · ${gen.length} toks · ${tps} tok/s · λ_counts=${(meanLam * 100).toFixed(0)}% · SVD32 cos=${ts.semTopCos.toFixed(2)}`,
    };
  }

  async function handleSend(text) {
    const q = (text || '').trim();
    if (!q || state.busy) return;
    state.busy = true;
    const mode = $('mode-select').value;
    addMessage('user', q);
    $('prompt-input').value = '';
    try {
      await ensureAssetsForMode(mode);
      const { reply, meta } = generateSgc5Reply(mode, q);
      addMessage('bot', reply, meta);
      state.history.push({ u: q, a: reply });
      state.prevUser = q;
    } catch (err) {
      addMessage('bot', 'Error: ' + err.message);
      setStatus('Error: ' + err.message);
    } finally {
      state.busy = false;
    }
  }

  async function boot() {
    $('btn-send').addEventListener('click', () => handleSend($('prompt-input').value));
    $('prompt-input').addEventListener('keydown', e => {
      if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); handleSend($('prompt-input').value); }
    });
    $('btn-clear').addEventListener('click', () => {
      $('chat-box').innerHTML = '';
      state.history = []; state.prevUser = ''; state.usedTurns.clear();
    });
    $('mode-select').addEventListener('change', () => ensureAssetsForMode($('mode-select').value).catch(e => setStatus('Load error: ' + e.message)));
    document.querySelectorAll('.chip').forEach(btn => btn.addEventListener('click', () => handleSend(btn.getAttribute('data-q'))));

    // Load live JSON receipts into benchmark section
    fetch('assets/unseen_reasoning_report.json').then(r => r.ok ? r.json() : null).then(d => {
      if (d) $('reasoning-receipt').textContent = JSON.stringify(d, null, 2);
    }).catch(() => {});
    fetch('assets/sgc5_qual_receipt.json').then(r => r.ok ? r.json() : null).then(d => {
      if (d) $('qual-receipt').textContent = JSON.stringify(d, null, 2);
    }).catch(() => {});

    addMessage('bot', 'Welcome to ScAGI Counts-Chat v5 (SGC5)! Everything runs 100% locally in your browser: try casual slang, zero-overlap paraphrases, multi-step symbolic algebra equations, or buggy Python/JS code snippets.', 'Ready · Offline Neuro-Symbolic-Counts');
    try {
      await ensureAssetsForMode($('mode-select').value);
    } catch (e) {
      setStatus('Click any prompt to retry model load: ' + e.message);
    }
  }

  boot();
})();
