# ScAGI Counts-Chat v6.2 Pro (SGC6.2) — 135M Lossless Q8_0 WASM-SIMD Count-Residual Neuro-Symbolic AGI

**Live Offline Playground (100% Client-Side, 0 Server APIs):**
- Primary: https://opentransformers.dynv6.net/scagi-counts-chat/
- Mirror SG1: https://sg1.opentransformers.dynv6.net/scagi-counts-chat/
- Mirror SG2: https://sg2.opentransformers.dynv6.net/scagi-counts-chat/
- Mirror zqx: https://zqx.lat/scagi-counts-chat/
- Hugging Face Weights: https://huggingface.co/ScAGI/agi-counts-chat
- GitHub Code & Proofs: https://github.com/Marxist-Leninist/agi-counts-chat

## What Changed in SGC6.2 Pro 135M

To dramatically improve real answer intelligence, grounded reading comprehension, value-update tracking, and honest missing-evidence abstention while keeping **100% offline browser execution**, **zero-backprop continual learning**, and **Pure Rattle formal verification**, SGC6.2 Pro combines:

1. **Pretrained Apache-2.0 Backbone (`SmolLM2-135M-Instruct`, 134.5M params, 30L, D=576, H=9 / H_kv=3 GQA, FF=1536, V=49,152 tied)** fine-tuned with zero-leak Stage-1 LoRA (`r=16, alpha=32`) for grounded reading comprehension, latest-value update tracking, and honest missing-evidence abstention (zero decode-time refusal-phrase suppression).
2. **Rattle-Proved Bounded Count-Residual Gate (`g_θ(h_t, c_t) ∈ [0.0, 2.5]`, 18,689 FP32 params)** co-adapted over strict 2-fold out-of-fold `V=49,152` static suffix counts (`1.44 MiB`) + strictly disjoint train-only meta-episodic episodes (`25%` count-dropout).
3. **Selective Online Episodic AGI Counts (`V=49,152`)** — instant `0.10 ms/fact` continual learning with **0 gradient steps**, **0 neural weights modified**, **0.0000 bpb catastrophic forgetting**, and **0/20 hard-negative false triggers** (`0/455` false triggers on `Everyday-119`).
4. **Lossless `SGM7 v2` Full `Q8_0-g32` Offline WASM-SIMD128 Runtime (`wasm_v62/sgm7_wasm.c` -> `30 KiB` `.wasm`)** — runs at **`22.3–25.1 tok/s`** single-core in `Q8×Q8` SIMD mode (`5/5` argmax) and matches PyTorch FP32 to **`1.526e-5`** max abs diff (`5/5` argmax, `0.000e+0` gate diff) in `Q8×F32` mode.
5. **200-Problem Verified Symbolic Reasoner** (preserved active for exact linear algebra, propositional logic, AST code debugging, and exact-rational algebra).

## 4-Arm Frozen Zero-Leak Benchmark (`frozen_benchmarks_v62.json`, SHA-256 `2dc7d15093f705c5`)

| Model Arm | Binary Size | Benign QA (30) | Grounded QA (40) | Updates / Abstain | Everyday-119 bpb ↓ | Dolly-200 bpb ↓ | Episodic 50 (0-BP) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **1. SGC6 Fast 10M (`Q4_0`)** | 5.32 MiB | 5/30 (16.7%) | 3/40 (7.5%) | 0/10 · 0/15 | 1.0044 | — | 90/100 (SGC6.1: 100/100) |
| **2a. Stock SmolLM2-135M (FP16)** | 256.6 MiB | 21/30 (70.0%) | 21/40 (52.5%) | 8/10 · 2/15 | 0.3860 | 0.7979 | 0/100 |
| **2b. Stock SmolLM2-135M (`Q8_0`)** | 136.33 MiB | 22/30 (73.3%) | 21/40 (52.5%) | 8/10 · 3/15 | 0.3860 | 0.7990 | 0/100 |
| **3a. SGC6.2 LoRA-Only (FP16, 0 Counts)** | 256.6 MiB | 20/30 (66.7%) | 32/40 (80.0%) | 10/10 · 14/15 | 0.3641 | 0.7309 | 0/100 (0/10 ctrl) |
| **3b. SGC6.2 LoRA-Only (`Q8_0`, 0 Counts)** | 136.33 MiB | 19/30 (63.3%) | 32/40 (80.0%) | 10/10 · 14/15 | 0.3646 | 0.7310 | 0/100 (0/10 ctrl) |
| **4a. SGC6.2 Pro (`Q4_0` — Abandoned)** | 72.35 MiB | 13/30 (43.3%) | 17/40 (42.5%) | 0/10 · 14/15 | 0.4820 | 0.8969 | 100/100 (0/20 neg) |
| **4b. SGC6.2 Pro 135M (Full `Q8_0` — Live)** | **136.47 MiB** | **19/30 (63.3%)** | **32/40 (80.0%)** | **10/10 · 14/15** | **0.3648** | **0.7312** | **94/100 (100% Dir · 0/20 neg)** |

### Key Scientific Discoveries & Honest Limitations

- **Why Full `Q8_0-g32` Replaced `Q4_0`**: Controlled 4-way quantization ablation (`src_v62/ablate_quant.py`) proved 4-bit `Q4_0` breaks narrow 30-layer 135M models (`Everyday-119`: `0.364 -> 0.482 bpb`, `value_update`: `10/10 -> 0/10`), whereas Full `Q8_0-g32` (`136.47 MiB`) preserves `99.98%` of FP16 accuracy (`0.3648` vs `0.3644` FP16, `10/10` updates, `32/40` grounded) AND runs faster in WASM-SIMD128 `Q8×Q8` because it avoids nibble bit-unpacking.
- **Distribution Disclosure**: Because Apache-2.0 `SmolLM2-135M-Instruct` shares HuggingFaceTB's SmolTalk distribution on `Everyday-119`, we also evaluate strictly non-SmolTalk `Dolly-200` (`0.7990 -> 0.7312 bpb`), fresh `BENIGN_QA_30`, fresh `GROUNDED_40`, and unseen `EPISODIC_50 + 20 Hard Neg`.
- **Honest Tradeoffs & Limits**: SGC6.2 Pro traded ~2–3 general-world QA items vs Stock 135M (`19/30` vs `21–22/30`) in exchange for jumping grounded missing-evidence abstention from `2–3/15 -> 14/15` (`80.0%` vs `52.5%` Grounded). At 135M parameters, raw neural generation still misses multi-step mental arithmetic/syllogisms (e.g. `15% of 200`), which is why the deterministic 200-problem symbolic verifier remains active. First-time browser load downloads `136.47 MiB` and caches it permanently via the Cache API; Mode #2 (`SGC6 Fast 10M`, `5.32 MiB`) remains available for instant loading.

## Pure Rattle Formal Proofs (`rattle_v62/`, ZERO `--unproved`)

- `rattle theorem` (`5.52s`) -> `rattle typing` (`2.06s`) -> unconditional native `rattle verdict` ELF (`63,352 B`, `rc=0`) and `libscagi_sgc62_rattle.so` (`134,048 B`, `5.04 us/step`).
- **8/8 negative soundness mutants rejected** (gate upper-bound breach `> 2500`, bad-gate boost accepted, `tid >= 49152` OOB, GQA KV-head OOB, episodic simplex drift, episodic static overwrite, nibble overflow, unaligned block accepted).
- **4-Way Bit Parity (`Python == Pure Rattle -O3 == C11 -Werror == Browser JS/WASM-SIMD128`)**: `3/3` exact `V=49,152` SHA-256 match.
- **Proof Boundary**: Rattle proves boundedness, memory safety, GQA indexing, shift-invariant sparse fusion, and episodic static isolation; neural weight generalization and open-ended conversational factuality remain outside the proved kernel.
