# ScAGI Counts-Chat v6 (SGC6) — Two-Stage Count-Residual Neural-Symbolic AGI & Zero-Backprop Continual Learning

100% client-side offline chatbot evolving **AGI Counts** (`SGC4` pure counts → `SGC5` post-hoc hybrid) into **SGC6**: a **9.82M Gated-Dyadic + RoPE Attention** neural backbone co-adapted via **Two-Stage Count-Residual Sparse Top-16 Logit Fusion** (`5.32 MiB` `Q4_0-g32`), **Live Online Episodic AGI Counts** (instant `<1 ms` zero-backprop continual learning with zero catastrophic forgetting), a **200-problem verified symbolic algebra, linear algebra, propositional logic & AST/sandbox code debugger**, and **Pure Rattle formal verification (`ZERO --unproved`, `7/7` negative soundness mutants rejected, 4-way SHA-256 bit parity)**.

## Live Offline Websites (100% Client-Side, All 4 HTTPS Mirrors)
- Primary: https://opentransformers.dynv6.net/scagi-counts-chat/
- Mirror SG1: https://sg1.opentransformers.dynv6.net/scagi-counts-chat/
- Mirror SG2: https://sg2.opentransformers.dynv6.net/scagi-counts-chat/
- Mirror zqx: https://zqx.lat/scagi-counts-chat/
- Preserved legacy interfaces: `/scagi-counts-chat/v5.html` (SGC5) and `/scagi-counts-chat/v1.html` (pure non-neural SGC4), also selectable inside the SGC6 mode switcher.

## Checkpoints & Source Code
- Hugging Face: https://huggingface.co/ScAGI/agi-counts-chat
- GitHub: https://github.com/Marxist-Leninist/agi-counts-chat

## Key Scientific Discovery & Matched-Compute Frozen Held-Out Test Benchmark

Evaluated on the **exact frozen 119 SHA-256-disjoint Everyday Conversations test split** (`17,122` tokens / `58,481` bytes, shared OpenAI `r50k_base` `V=4096` tokenizer, **0** test/val leakage verified across `76,232` training turns). All 10M models share the exact same `8L D=288 H=9 R=96 FF=768` Gated-Dyadic + RoPE Attention architecture, dataset, and matched `3,000`-step (`24.58M` tokens) RTX 2060 budget.

| Variant | Held-Out bpb ↓ | Token PPL ↓ | Top-1 Acc ↑ | Notes |
| --- | ---: | ---: | ---: | --- |
| 1. SGC4 v1 Pure Lexical Counts Web (0 neural) | 1.7081 | 57.04 | 37.41% | Original pure-counting zero-matmul baseline |
| 2. SGC5 Semantic-Counts Web (0 neural) | 1.7036 | 56.44 | 38.00% | Clean char-3g + SVD-32 semantic retrieval |
| 3. SGC5 Adaptive-Gated Hybrid (TS-7.4M + Counts) | 1.2455 | 19.08 | 48.81% | Prior SGC5 best (post-hoc TinyStories mix) |
| 4. SGC6 From-Scratch Joint (2,400 steps, FP32) | 1.0659 | 12.47 | 51.24% | Reveals early **count-shortcut gradient starvation** |
| 5. Matched NeuralOnly-10M Control (3,000 steps, Q4_0 `5.29 MiB`) | 1.0180 | 11.14 | 52.83% | Pure neural matched control (0 counts) |
| 6. SGC6 Stage-2 Counts-Ablated Off (3,000 steps, FP32) | 1.0136 | 11.02 | 52.87% | 25% Count-Dropout prevents neural laziness |
| 7. Matched NeuralOnly-10M Control (3,000 steps, FP32) | 1.0077 | 10.87 | 53.00% | Strongest pure-neural baseline (0 counts) |
| 8. **SGC6 Stage-2 Count-Residual 10M (Q4_0 `5.32 MiB`)** | **1.0044** | **10.78** | **53.25%** | Quantized browser binary beats matched NeuralOnly FP32 & Q4! |
| 9. Matched NeuralOnly-10M + Post-Hoc Sparse Counts (`g=0.06`) | 0.9995 | 10.66 | 53.28% | Val-calibrated scalar count boost breaks `<1.00 bpb` |
| 10. **SGC6 Stage-2 Count-Residual 10M (FP32 — #1 Overall)** | **0.9942** | **10.53** | **53.47%** | **-81.5% PPL vs SGC4, -44.8% PPL vs SGC5, beats all controls!** |

**Why Two-Stage Count-Residual Beats Naive From-Scratch Joint Training:**
In our controlled 2,400-step run, initializing joint training from scratch with strong out-of-fold AGI Counts caused early **count-shortcut gradient starvation** (`1.0659` vs `1.0250 bpb`, with the counts-off backbone dropping to `1.1569 bpb`). **Two-Stage Neural-First + Count-Residual Co-Adaptation** (pretraining the Gated-Dyadic+RoPE backbone first, then co-adapting the 9.6K-param hidden-state trust gate $g_\theta(h_t, \mathbf{c}_t)$ + Online Episodic bypass with 25% count-dropout at matched 3,000-step compute) eliminates gradient starvation completely and wins across `val_everyday`, `val_oasst`, and frozen `everyday_test`.

## Zero-Backprop Continual Learning & 200-Problem Symbolic Verification
- **50-Fact Unseen Continual Learning Benchmark (`artifacts/sgc6_continual_learning_report.json`)**:
  - Taught 50 strictly unseen novel facts (`0` occurrences in training) in **`11.58 ms` total (`0.23 ms/fact`, `0` gradient steps, `0` neural weights modified)**.
  - Recall across 100 unseen queries (50 direct + 50 paraphrased): **`ScAGI-Chat-10M-NeuralOnly` `0/100` (0.0%)** vs **`SGC6 Base (Episodic OFF)` `0/100` (0.0%)** vs **`SGC6 + Online Episodic AGI Counts` `90/100` (`49/50 = 98.0%` direct, `41/50 = 82.0%` paraphrased)**!
  - Learned gate automatically spikes **`13.5×`** (`0.0795 → 1.0759`) on episodic hits; **Catastrophic Forgetting = `0.0000 bpb`** on the frozen 119-conversation Everyday test split (`0/455` false episodic triggers).
  - Offline Browser JS (`sgc6_engine.js`) parity verified vs PyTorch `Q4_0-g32`: `max_logit_abs_diff = 5e-5`, `max_gate_abs_diff = 2e-6`, decoding at **`64.1 tok/s` (`15.6 ms/tok`)**!
- **200-Problem Unseen Symbolic Suite (`artifacts/sgc6_extended_symbolic_40.json` + SGC5 `unseen_reasoning_report.json`)**:
  - **100/100** Exact-Rational Symbolic Algebra (10 families)
  - **60/60** AST/Sandbox Python Code Debugging (12 bug classes incl. 3-bug multi-bug)
  - **20/20** Exact-Rational Linear Algebra & Matrices (`det`, `A^-1` verified `A*A^-1=I`, 2x2 rational/radical/complex eigenvalues, 3x3 `Ax=b` verified `Ax-b=0`)
  - **20/20** Exact Propositional Logic Truth-Table & Countermodel Prover (tautologies, contradictions, contingencies, equivalences, valid/fallacious entailment countermodels)

## Pure Rattle Formal Proofs & 4-Way Bit Parity (`artifacts/sgc6_proof_receipt.json`)
- **AnTT + Rattle (`Sgc6Bounds.antt`, `scagi_sgc6_rattle.rt`)**: `theorem` (7.34s), `typing` (2.61s), unconditional `verdict` standalone ELF (`63,352 B`) + `-O3 --no-fallback` cdylib `libscagi_sgc6_rattle.so` (`133,968 B`, 10 foreign-caller-safe C exports, **`ZERO --unproved`**).
- **Native Throughput**: Pure Rattle `-O3 --no-fallback` `4.21 µs/step` (~237K steps/sec) vs C11 `-O3 -Werror` `4.57 µs/step`.
- **Adversarial Soundness**: **`7/7` negative soundness mutants rejected (`rc=1`, zero `.theorem` emitted)**.
- **4-Way Bit Parity**: **3/3 exact SHA-256 matches** across Python == Pure Rattle `-O3 --no-fallback` == C11 `-Werror` == Offline Browser JS (`sgc6_engine.js`).

## Scientific Honesty & Proof Boundaries
- SGC6 is a compact `9.82M`-parameter (`5.32 MiB` Q4_0) offline research hybrid trained locally on a single RTX 2060 over `24.58M` tokens — not a frontier 70B+ LLM.
- Rattle formally proves the bounded gate (`g_tot ∈ [0, 2.5]`), shift-invariant sparse Top-16 fusion bounds & fail-closed OOB guards, Online Episodic static-table isolation & simplex conservation, dual-timescale Dyadic BIBO stability, and Q4_0 group-32 integer safety; neural weight generalization and arbitrary open-world factual accuracy remain outside the proved kernel.
