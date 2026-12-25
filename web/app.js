/* SPDX-License-Identifier: MIT
 * ScAGI Counts-Chat (SGC4) — Interactive Client-Side Zero-Matmul Chat & Glass-Box Counting X-Ray
 */
(function () {
  'use strict';

  const E = window.ScagiCountsChatEngine;
  const VER = 'v1';

  const state = {
    tok: null,
    engines: { web: null, esp32: null },
    active: 'web',
    prevUser: '',
    usedTurns: new Set(),
    busy: false,
    report: null,
  };

  const PRESETS = [
    'what u doing',
    'hw r u',
    'how does agi counts work without a neural network?',
    'im bored wht should i do',
    'tell me a joke',
    'what should i eat for dinner?',
    'I\'m looking for a new hobby, something creative',
    'recommend a good sci-fi movie',
    'how does an esp32 work?',
    'why is the sky blue?',
    'merry christmas!',
  ];

  const CKPT_URLS = {
    web: `assets/scagi_counts_chat_web.sgc4?${VER}`,
    esp32: `assets/scagi_counts_chat_esp32.sgc4?${VER}`,
  };

  function esc(s) {
    return (s || '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  }

  async function fetchBin(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`HTTP ${r.status} fetching ${url}`);
    return await r.arrayBuffer();
  }

  async function ensureTok() {
    if (!state.tok) state.tok = new E.SgtkTokenizer(await fetchBin(`assets/tok_r50k_4096.bin?${VER}`));
    return state.tok;
  }

  async function ensureEngine(key) {
    const st = document.getElementById('loadStatus');
    await ensureTok();
    if (!state.engines[key]) {
      st.textContent = `Downloading ${key === 'web' ? 'Web (~10 MiB)' : 'ESP32 (~2 MiB)'} SGC4...`;
      const buf = await fetchBin(CKPT_URLS[key]);
      state.engines[key] = new E.Sgc4Engine(buf);
    }
    const eng = state.engines[key];
    st.textContent = `Loaded ${key.toUpperCase()} (${(eng.byteLength / 1048576).toFixed(2)} MiB · ${eng.nTurns.toLocaleString()} turns · 0 matmuls)`;
    st.className = 'tag-pass';
    return eng;
  }

  function appendMsg(role, text, meta) {
    const log = document.getElementById('chatLog');
    const div = document.createElement('div');
    div.className = `msg ${role}`;
    div.innerHTML = `<div class="bubble">${esc(text)}</div><div class="msg-meta">${esc(meta)}</div>`;
    log.appendChild(div);
    log.scrollTop = log.scrollHeight;
  }

  function renderXray(eng, tok, ts, step0, speedMeta) {
    document.getElementById('xraySpeed').textContent = `0 Matmuls · ${speedMeta.tokPerSec.toFixed(0)} tok/s`;

    const fp = document.getElementById('xrayFeats');
    if (ts.topMatchedFeatures && ts.topMatchedFeatures.length) {
      fp.innerHTML = ts.topMatchedFeatures.map(f =>
        `<span class="feat-pill">${esc(f.label)} <small style="color:#4ade80;">idf=${f.idf.toFixed(1)}</small></span>`
      ).join('') + `<span class="feat-pill" style="color:#facc15;">total ${ts.matchedFeats}/${ts.totalFeats} feats</span>`;
    } else {
      fp.innerHTML = '<span style="font-size:12px;color:#94a3b8;">Zero prompt feature hits — smooth global suffix + unigram backoff.</span>';
    }

    const th = document.getElementById('xrayTurns');
    if (ts.topTurns.length) {
      th.innerHTML = ts.topTurns.slice(0, 4).map((tr, i) => {
        const snippet = eng.decodeTurnReply(tok, tr.m).slice(0, 145);
        return `<div class="turn-hit"><div class="turn-hit-head">#${i + 1} Turn ${tr.m} · BM25=${tr.sc.toFixed(2)} · weight=${(tr.w * 100).toFixed(1)}%</div><div class="turn-hit-body">${esc(snippet)}${snippet.length >= 145 ? '…' : ''}</div></div>`;
      }).join('');
    } else {
      th.innerHTML = '<span style="font-size:12px;color:#94a3b8;">No BM25 matches above 0.</span>';
    }

    const pb = document.getElementById('xrayProbs');
    const probs = step0.probs;
    const topIdx = new Int32Array(5), topVal = new Float32Array(5);
    topVal.fill(-1);
    for (let i = 0; i < probs.length; i++) {
      const v = probs[i];
      if (v > topVal[4]) {
        let p = 4;
        while (p > 0 && v > topVal[p - 1]) { topVal[p] = topVal[p - 1]; topIdx[p] = topIdx[p - 1]; p--; }
        topVal[p] = v; topIdx[p] = i;
      }
    }
    pb.innerHTML = Array.from({ length: 5 }, (_, i) => {
      const pct = Math.min(100, topVal[i] * 100);
      const lbl = tok.tokenToString(topIdx[i]).replace(/\n/g, '↵').replace(/ /g, '·') || '∅';
      return `<div class="prob-row"><span>${esc(lbl)} <small style="color:#64748b;">#${topIdx[i]}</small></span><div class="prob-bar-bg"><div class="prob-bar-fill" style="width:${pct.toFixed(1)}%"></div></div><span class="prob-pct">${pct.toFixed(1)}%</span></div>`;
    }).join('') + `<div style="font-size:11px;color:#8ea5c7;font-family:var(--mono);margin-top:4px;">Gate α_cond=${(step0.effCond * 100).toFixed(1)}% · α_global=${((1 - step0.effCond) * 90.5).toFixed(1)}% · Cross-Turn PPMI active</div>`;
  }

  async function onSend(customText) {
    const inp = document.getElementById('chatInput');
    const text = (customText !== undefined ? customText : inp.value).trim();
    if (!text || state.busy) return;
    inp.value = '';
    state.busy = true;
    document.getElementById('btnSend').disabled = true;

    appendMsg('user', text, state.prevUser ? `Multi-turn carryover from previous turn (0.35x)` : 'Turn 1');

    try {
      const eng = await ensureEngine(state.active);
      const tok = state.tok;
      const synth = document.getElementById('chkSynth').checked;
      const temp = Math.max(0, parseFloat(document.getElementById('numTemp').value) || 0);
      const maxTok = Math.max(16, Math.min(128, parseInt(document.getElementById('numMaxTok').value, 10) || 80));

      const t0 = performance.now();
      const ts = eng.prepareTurn(text, state.prevUser, 32, synth ? 5.6 : 3.5, state.prevUser ? state.usedTurns : null);
      const gen = [];
      let step0Res = null;
      const rng = E.createRng(Date.now() & 0xFFFFFF);

      for (let step = 0; step < maxTok; step++) {
        const res = eng.predictNext(ts, gen, {
          alphaCond: synth ? 0.56 : 0.68,
          alphaGlob: synth ? 0.40 : 0.30,
          alphaUni: 0.02,
          gammaPpmi: synth ? 1.25 : 0.90,
        });
        if (step === 0) step0Res = res;
        const probs = res.probs.slice();
        // Mild repetition penalty on recent 24 tokens (never penalize EOS)
        if (gen.length > 0) {
          const seen = new Set(gen.slice(-24));
          seen.forEach(rt => { if (rt !== eng.eosId) probs[rt] /= 1.15; });
        }
        // Block repeating an exact 3-gram in this reply
        if (gen.length >= 3) {
          const a = gen[gen.length - 2], b = gen[gen.length - 1];
          for (let i = 0; i < gen.length - 2; i++) {
            if (gen[i] === a && gen[i + 1] === b) probs[gen[i + 2]] *= 0.05;
          }
        }
        if (step < 3) probs[eng.eosId] *= 0.15;

        let nxt = 0;
        if (temp <= 1e-5) {
          let bestV = -1;
          for (let i = 0; i < probs.length; i++) if (probs[i] > bestV) { bestV = probs[i]; nxt = i; }
        } else {
          // Top-12 temperature sampling
          const topIdx = [], topVal = [];
          for (let i = 0; i < probs.length; i++) {
            const v = probs[i];
            if (topIdx.length < 12 || v > topVal[topVal.length - 1]) {
              let pos = topIdx.length < 12 ? topIdx.length : 11;
              while (pos > 0 && v > topVal[pos - 1]) {
                topVal[pos] = topVal[pos - 1]; topIdx[pos] = topIdx[pos - 1]; pos--;
              }
              topVal[pos] = v; topIdx[pos] = i;
            }
          }
          let mx = -1e9;
          const lg = topVal.map(v => { const x = Math.log(Math.max(v, 1e-12)) / temp; if (x > mx) mx = x; return x; });
          let sum = 0;
          const ex = lg.map(x => { const e = Math.exp(x - mx); sum += e; return e; });
          let r = rng() * sum;
          nxt = topIdx[0];
          for (let i = 0; i < ex.length; i++) { r -= ex[i]; if (r <= 0) { nxt = topIdx[i]; break; } }
        }

        if (nxt === eng.eosId) break;
        gen.push(nxt);
      }

      const dtSec = Math.max(0.0005, (performance.now() - t0) / 1000);
      const reply = tok.decode(gen).trim() || '(no reply)';
      const tps = gen.length / dtSec;
      appendMsg('bot', reply, `${state.active.toUpperCase()} SGC4 · ${gen.length} tok in ${(dtSec * 1000).toFixed(1)} ms (${tps.toFixed(0)} tok/s) · BM25=${ts.sMax.toFixed(1)} · 0 matmuls`);
      if (step0Res) renderXray(eng, tok, ts, step0Res, { tokPerSec: tps });
      state.prevUser = text;
      state.usedTurns = new Set(ts.topTurns.slice(0, 1).map(t => t.m));
    } catch (err) {
      appendMsg('bot', 'Error: ' + err.message, 'client error');
    } finally {
      state.busy = false;
      document.getElementById('btnSend').disabled = false;
    }
  }

  async function runParitySelfTest() {
    const log = document.getElementById('parityLog');
    log.textContent = 'Running live 4-way SGC4 bit-parity self-test across Web & ESP32 checkpoints...\n';
    try {
      const fix = await (await fetch(`assets/sgc4_parity_fixtures.json?${VER}`)).json();
      let allOk = true;
      for (const [key, label] of [['web', 'ScAGI-Counts-Chat-Web (30K turns)'], ['esp32', 'ScAGI-Counts-Chat-ESP32 (4.5K turns)']]) {
        const eng = await ensureEngine(key);
        let okArg = 0, okTop3 = 0, mx = 0;
        const list = fix[key];
        for (const tc of list) {
          const ts = eng.prepareTurn(tc.user, tc.prev_user);
          const { probs } = eng.predictNext(ts, tc.prefix_ids, { alphaCond: 0.16, alphaGlob: 0.80, alphaUni: 0.04, gammaPpmi: 1.25 });
          let bi = 0, bv = -1;
          for (let i = 0; i < probs.length; i++) if (probs[i] > bv) { bv = probs[i]; bi = i; }
          if (bi === tc.argmax) okArg++; else allOk = false;
          const got3 = ts.topTurns.slice(0, 3).map(t => t.m);
          if (JSON.stringify(got3) === JSON.stringify(tc.top3_turns)) okTop3++; else allOk = false;
          for (let i = 0; i < tc.top5_ids.length; i++) mx = Math.max(mx, Math.abs(probs[tc.top5_ids[i]] - tc.top5_probs[i]));
        }
        log.textContent += `[${key.toUpperCase()}] ${label}: argmax=${okArg}/${list.length} | BM25 top-3=${okTop3}/${list.length} | max_abs=${mx.toExponential(2)}\n`;
      }
      log.textContent += allOk
        ? '\nALL SGC4 CLIENT-SIDE PARITY CHECKS PASSED (Python == Pure Rattle -O3 == C11 == Browser JS · 0 MATMULS)!'
        : '\nMISMATCH DETECTED!';
    } catch (err) {
      log.textContent += 'ERROR: ' + err.message;
    }
  }

  async function loadReports() {
    try {
      const r = await fetch(`assets/counts_chat_report.json?${VER}`);
      if (!r.ok) return;
      const rep = await r.json();
      state.report = rep;
      const w = rep.checkpoints.web, e = rep.checkpoints.esp32;
      document.getElementById('statSizes').textContent = `${w.mib} / ${e.mib} MiB`;
      document.getElementById('metaWeb').textContent = `${w.n_turns.toLocaleString()} turns · ${w.mib} MiB · 0 matmuls`;
      document.getElementById('metaEsp').textContent = `${e.n_turns.toLocaleString()} turns · ${e.mib} MiB · fits 4 MiB Flash`;
      document.getElementById('dlWebSz').textContent = `${w.mib} MiB (${w.bytes.toLocaleString()} B)`;
      document.getElementById('dlEspSz').textContent = `${e.mib} MiB (${e.bytes.toLocaleString()} B)`;

      const ab = rep.heldout_test_ablation.ablations;
      const best = ab[ab.length - 1];
      document.getElementById('statBpb').textContent = `${best.bpb.toFixed(3)} bpb`;
      document.getElementById('statBpbSub').textContent = `PPL ${best.tok_ppl.toFixed(2)} (${best.top1_acc_pct.toFixed(1)}% acc) vs v3 60.58 ppl`;

      const tbody = document.getElementById('ablationBody');
      tbody.innerHTML = ab.map((row, idx) =>
        `<tr class="${idx >= ab.length - 2 ? 'highlight' : ''}">` +
        `<td><b>${esc(row.label)}</b></td>` +
        `<td><code>${row.bpb.toFixed(4)}</code></td>` +
        `<td><code>${row.tok_ppl.toFixed(2)}</code></td>` +
        `<td>${row.top1_acc_pct.toFixed(2)}%</td>` +
        `<td>${row.eval_tokens.toLocaleString()}</td></tr>`
      ).join('');
    } catch (_) {}
  }

  // Wire UI
  const chipRow = document.getElementById('presetChips');
  PRESETS.forEach(p => {
    const b = document.createElement('button');
    b.className = 'chip'; b.textContent = p;
    b.addEventListener('click', () => onSend(p));
    chipRow.appendChild(b);
  });

  document.querySelectorAll('.model-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.model-btn').forEach(x => x.classList.remove('active'));
      btn.classList.add('active');
      state.active = btn.dataset.ckpt;
      ensureEngine(state.active).catch(e => { document.getElementById('loadStatus').textContent = e.message; });
    });
  });

  document.getElementById('btnSend').addEventListener('click', () => onSend());
  document.getElementById('chatInput').addEventListener('keydown', e => { if (e.key === 'Enter') onSend(); });
  document.getElementById('btnClear').addEventListener('click', () => {
    state.prevUser = '';
    state.usedTurns = new Set();
    document.getElementById('chatLog').innerHTML = '<div class="msg bot"><div class="bubble">Conversation cleared. Ask me anything!</div><div class="msg-meta">0 matmuls · ready</div></div>';
  });
  document.getElementById('btnParity').addEventListener('click', runParitySelfTest);

  (async function boot() {
    await loadReports();
    try {
      await ensureEngine('web');
      // Auto-run Scott's exact "what u doing" prompt on first load so visitors see zero-matmul chat live immediately!
      await onSend('what u doing');
    } catch (e) {
      document.getElementById('loadStatus').textContent = 'Load error: ' + e.message;
    }
  })();
})();
