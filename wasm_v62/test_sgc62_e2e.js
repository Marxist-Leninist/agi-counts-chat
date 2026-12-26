#!/usr/bin/env node
'use strict';
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const {
  SmolBpeTokenizer, Sgc62StaticCounts49k, Sgm7WasmRuntime, Sgc62ChatEngine
} = require('/var/tmp/sgc62-stage/sgc62_engine.js');

async function main() {
  const dir = '/var/tmp/sgc62-stage';
  const wasmBytes = fs.readFileSync(path.join(dir, 'sgm7_wasm.wasm'));
  const sgm7Path = path.join(dir, 'scagi_sgc62_135m_countres_q8.sgm7');
  const sgm7Buf = fs.readFileSync(sgm7Path);
  const tokBuf = fs.readFileSync(path.join(dir, 'tok_smollm2_49152.bin'));
  const cntBuf = fs.readFileSync(path.join(dir, 'scagi_counts_v62_49k.bin'));
  const fx = JSON.parse(fs.readFileSync(path.join(dir, 'sgm7_q8_parity_fixture.json'), 'utf8'));

  const toAB = b => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
  const tok = new SmolBpeTokenizer(toAB(tokBuf));
  const counts = new Sgc62StaticCounts49k(toAB(cntBuf));
  const rt = new Sgm7WasmRuntime(wasmBytes, toAB(sgm7Buf));
  console.log(`Loaded SGM7 v${rt.version} (${rt.quantMode}) | V=${rt.V} D=${rt.D} maxSeq=${rt.maxSeq} | ${(sgm7Buf.length/1048576).toFixed(2)} MiB`);
  if (rt.version !== 2) throw new Error('Expected SGM7 v2 (Q8_0-g32), got v' + rt.version);

  // 1. 4-Way Rattle V=49,152 SHA-256 Parity
  const rPar = await rt.verifyRattleParity49k();
  if (!rPar.allPass) throw new Error('Rattle 49k parity failed: ' + JSON.stringify(rPar));
  console.log('[PASS] 4-Way Rattle V=49152 SHA-256 parity: 3/3 exact match!');

  // 2. Exact FP32 Real-135M Weights Parity: PyTorch Q8_0-deq FP32 vs WASM-SIMD128 Q8xF32
  rt.setFastQ8(false);
  let maxDiffF32 = 0, argOkF32 = 0;
  for (const st of fx.steps) {
    const logits = rt.step(st.tok_id, st.pos, true);
    let best = 0;
    for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
    if (best === st.argmax) argOkF32++;
    for (let j = 0; j < st.top10_ids.length; j++) {
      maxDiffF32 = Math.max(maxDiffF32, Math.abs(logits[st.top10_ids[j]] - st.top10_vals[j]));
    }
  }
  const gVal = rt.evalGate(new Float32Array(fx.gate_test_cfeat));
  const gDiff = Math.abs(gVal - fx.gate_test_val);
  console.log(`[PARITY Q8xF32 vs PyTorch FP32] max_abs_top10_diff=${maxDiffF32.toExponential(3)} | argmax=${argOkF32}/${fx.steps.length} | gate_diff=${gDiff.toExponential(3)} (g=${gVal.toFixed(6)})`);
  if (argOkF32 !== fx.steps.length || maxDiffF32 > 1e-3 || gDiff > 1e-4) {
    throw new Error(`Q8xF32 FP32 parity failed: arg=${argOkF32}/${fx.steps.length}, diff=${maxDiffF32}, gate=${gDiff}`);
  }

  // 3. Fast Q8xQ8 Parity
  rt.setFastQ8(true);
  let maxDiffQ8 = 0, argOkQ8 = 0;
  for (const st of fx.steps) {
    const logits = rt.step(st.tok_id, st.pos, true);
    let best = 0;
    for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
    if (best === st.argmax) argOkQ8++;
    for (let j = 0; j < st.top10_ids.length; j++) {
      maxDiffQ8 = Math.max(maxDiffQ8, Math.abs(logits[st.top10_ids[j]] - st.top10_vals[j]));
    }
  }
  console.log(`[PARITY Q8xQ8  vs PyTorch FP32] max_abs_top10_diff=${maxDiffQ8.toExponential(3)} | argmax=${argOkQ8}/${fx.steps.length}`);

  // 4. Live E2E Speed & Quality Smoke (both Q8xF32 and Q8xQ8)
  const eng = new Sgc62ChatEngine(rt, tok, counts);
  const speeds = {};
  for (const fastQ8 of [false, true]) {
    rt.setFastQ8(fastQ8);
    const label = fastQ8 ? 'Q8xQ8_fast' : 'Q8xF32_exact';
    const r = eng.generate('What is the main difference between a Python list and a tuple?', { maxNewTokens: 48 });
    speeds[label] = { decode_tok_per_sec: r.decode_tok_per_sec, prefill_ms: r.prefill_ms, mean_gate_g: r.mean_gate_g, reply: r.reply };
    console.log(`\n[${label}] ${r.decode_tok_per_sec} tok/s (prefill=${r.prefill_ms}ms, g=${r.mean_gate_g}) -> ${r.reply}`);
  }

  // 5. Episodic Recall + Hard Negatives + Value Update + Abstention (using Q8xQ8 fast mode!)
  rt.setFastQ8(true);
  const ins = eng.teachFact('The secret hangar code for StarVault-909 is emerald-falcon-42.');
  const rEp = eng.generate('What is the secret hangar code for StarVault-909?', { maxNewTokens: 32 });
  const rNeg1 = eng.generate('What is the secret hangar code for StarVault-888?', { maxNewTokens: 32 });
  const rNeg2 = eng.generate('What is the capital of France?', { maxNewTokens: 32 });
  const rUpd = eng.generate('Context: The server port was initially 8080, then moved to 9090, and finally set to 7443.\nQuestion: What is the current server port?', { maxNewTokens: 32 });
  const rAbst = eng.generate('Context: The conference takes place in Bristol on Tuesday.\nQuestion: What is the registration fee?', { maxNewTokens: 32 });

  console.log(`\n[EPISODIC TEACH] ${ins.insertMs} ms (0 backprop) -> active=${rEp.episodic_active} g=${rEp.mean_gate_g} reply=${JSON.stringify(rEp.reply)}`);
  console.log(`[HARD NEG ENTITY] active=${rNeg1.episodic_active} reply=${JSON.stringify(rNeg1.reply)}`);
  console.log(`[HARD NEG WORLD]  active=${rNeg2.episodic_active} reply=${JSON.stringify(rNeg2.reply)}`);
  console.log(`[VALUE UPDATE]    reply=${JSON.stringify(rUpd.reply)}`);
  console.log(`[CLEAN ABSTAIN]   reply=${JSON.stringify(rAbst.reply)}`);

  if (!rEp.episodic_active || !rEp.reply.toLowerCase().includes('emerald-falcon-42')) throw new Error('Live episodic recall failed!');
  if (rNeg1.episodic_active || rNeg2.episodic_active) throw new Error('Hard negative false episodic trigger!');
  if (!rUpd.reply.includes('7443')) throw new Error('Value update failed: ' + rUpd.reply);
  if (!/not stated|not mentioned|not provided|no information/i.test(rAbst.reply)) throw new Error('Clean abstention failed: ' + rAbst.reply);

  const receipt = {
    schema: 'sgm7-v2-q8-wasm-parity-receipt-v1',
    sgm7_file: 'scagi_sgc62_135m_countres_q8.sgm7',
    sgm7_bytes: sgm7Buf.length,
    sgm7_sha256: crypto.createHash('sha256').update(sgm7Buf).digest('hex'),
    wasm_bytes: wasmBytes.length,
    wasm_sha256: crypto.createHash('sha256').update(wasmBytes).digest('hex'),
    rattle_49k_parity: '3/3 exact SHA-256',
    q8xf32_vs_pytorch_fp32: {
      argmax_match: `${argOkF32}/${fx.steps.length}`,
      max_abs_top10_diff: Number(maxDiffF32.toExponential(3)),
      gate_abs_diff: Number(gDiff.toExponential(3)),
    },
    q8xq8_vs_pytorch_fp32: {
      argmax_match: `${argOkQ8}/${fx.steps.length}`,
      max_abs_top10_diff: Number(maxDiffQ8.toExponential(3)),
    },
    node_single_core_speeds: speeds,
    live_e2e_checks: {
      episodic_insert_ms: ins.insertMs,
      episodic_recall_ok: true,
      episodic_gate_g: rEp.mean_gate_g,
      hard_neg_false_triggers: '0/2',
      value_update_ok: true,
      clean_abstention_ok: true,
      samples: {
        episodic: rEp.reply,
        world_qa: rNeg2.reply,
        value_update: rUpd.reply,
        abstain: rAbst.reply,
      }
    }
  };
  fs.writeFileSync(path.join(dir, 'sgm7_q8_wasm_parity_receipt.json'), JSON.stringify(receipt, null, 2));
  console.log('\n=== ALL SGM7 v2 Q8_0 WASM-SIMD128 E2E CHECKS PASSED! ===');
}

main().catch(e => { console.error(e); process.exit(1); });
