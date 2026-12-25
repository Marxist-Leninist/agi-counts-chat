#!/usr/bin/env node
/**
 * Verifies exact step-by-step numerical & argmax parity between PyTorch Q4_0-g32 dequantized SGC6
 * and Offline Browser JS Sgm6Model (web/sgc6_engine.js), PLUS live browser JS token speed benchmark!
 */
'use strict';

const fs = require('fs');
const path = require('path');
const sgc6 = require('C:\\Users\\Home\\.gemini\\antigravity\\scratch\\scagi-counts-v6\\web\\sgc6_engine.js');

const ART = 'C:\\Users\\Home\\.gemini\\antigravity\\scratch\\scagi-counts-v6\\artifacts';
const rec = JSON.parse(fs.readFileSync(path.join(ART, 'sgc6_continual_learning_report.json'), 'utf8'));
const raw = fs.readFileSync(path.join(ART, 'scagi_sgc6_countres_10m_q4.sgm6'));
const ab = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
const model = new sgc6.Sgm6Model(ab);

const LLR_INV = 8.0 / 255.0;

function top5(logits) {
  const arr = [];
  for (let i = 0; i < logits.length; i++) arr.push([i, logits[i]]);
  arr.sort((a, b) => b[1] - a[1]);
  return arr.slice(0, 5);
}

let maxLogitDiff = 0.0;
let maxGateDiff = 0.0;
const checks = [];

for (const fx of rec.sgm6_js_parity_fixtures) {
  // 1. Pure neural step parity (no counts)
  model.reset();
  let res;
  for (let i = 0; i < fx.p_ids.length; i++) {
    res = model.step(fx.p_ids[i], null, false);
  }
  const t5p = top5(res.logits);
  const pArgmaxMatch = t5p[0][0] === fx.pure_top5_ids[0];
  for (let k = 0; k < 5; k++) {
    const id = fx.pure_top5_ids[k];
    const diff = Math.abs(res.logits[id] - fx.pure_top5_logits[k]);
    if (diff > maxLogitDiff) maxLogitDiff = diff;
  }

  // 2. Count-Residual fused step parity (with gate + sparse Top-16 LLR)
  model.reset();
  for (let i = 0; i < fx.p_ids.length - 1; i++) model.step(fx.p_ids[i], null, false);
  const sparse = {
    ids: Uint16Array.from(fx.sparse_cids),
    llr: Float32Array.from(fx.sparse_cllr_q.map(q => q * LLR_INV)),
    feats: Float32Array.from(fx.sparse_cfeat),
  };
  const resF = model.step(fx.p_ids[fx.p_ids.length - 1], sparse, true);
  const t5f = top5(resF.logits);
  const fArgmaxMatch = t5f[0][0] === fx.fused_top5_ids[0];
  const gDiff = Math.abs(resF.gate - fx.expected_gate);
  if (gDiff > maxGateDiff) maxGateDiff = gDiff;
  for (let k = 0; k < 5; k++) {
    const id = fx.fused_top5_ids[k];
    const diff = Math.abs(resF.logits[id] - fx.fused_top5_logits[k]);
    if (diff > maxLogitDiff) maxLogitDiff = diff;
  }

  checks.push({
    prompt: fx.prompt,
    pure_argmax_match: pArgmaxMatch,
    fused_argmax_match: fArgmaxMatch,
    py_gate: fx.expected_gate,
    js_gate: Number(resF.gate.toFixed(5)),
    gate_abs_diff: Number(gDiff.toFixed(6)),
    js_top1_pure: t5p[0][0],
    js_top1_fused: t5f[0][0],
  });
  if (!pArgmaxMatch || !fArgmaxMatch || gDiff > 1e-3 || maxLogitDiff > 0.05) {
    throw new Error('SGM6 JS PARITY FAIL: ' + JSON.stringify(checks[checks.length - 1]));
  }
}

// Speed benchmark: 32 autoregressive decode steps in JS
model.reset();
const p0 = rec.sgm6_js_parity_fixtures[0].p_ids;
for (let i = 0; i < p0.length; i++) model.step(p0[i], null, false);
const t0 = performance.now();
let tokId = 42;
for (let s = 0; s < 32; s++) {
  const r = model.step(tokId, null, false);
  let best = 0;
  for (let i = 1; i < 4096; i++) if (r.logits[i] > r.logits[best]) best = i;
  tokId = best;
}
const dtMs = performance.now() - t0;
const tps = 32 / (dtMs / 1000);

const out = {
  schema: 'sgm6-js-parity-receipt-v1',
  passed: true,
  max_logit_abs_diff: Number(maxLogitDiff.toFixed(5)),
  max_gate_abs_diff: Number(maxGateDiff.toFixed(6)),
  js_decode_tok_per_sec: Number(tps.toFixed(1)),
  js_ms_per_tok: Number((dtMs / 32).toFixed(2)),
  checks,
};
fs.writeFileSync(path.join(ART, 'sgm6_js_parity_receipt.json'), JSON.stringify(out, null, 2));
console.log('SGM6_JS_PARITY_PASS:', JSON.stringify(out, null, 2));
