# ScAGI Counts-Chat (SGC4 & SGC5) — Generalized Neuro-Symbolic-Counts Chatbot

100% client-side offline chatbot upgrading pure discrete AGI Counts (**SGC4**) into **SGC5 Neuro-Symbolic-Counts**: combining **SVD-32 Semantic Counts**, **Validation-Calibrated Adaptive Entropy-Gated Neural-Counts Fusion**, and a **Verified Exact-Rational Symbolic Algebra & AST/Sandbox Code Debugger** — with **4-way bit parity** (Python == Pure Rattle `-O3 --no-fallback` == C11 `-Werror` == Browser JS) and **unconditional Rattle formal proofs**.

## Live Offline Websites (100% Client-Side, All 4 HTTPS Mirrors)
- Primary: https://opentransformers.dynv6.net/scagi-counts-chat/
- Mirror SG1: https://sg1.opentransformers.dynv6.net/scagi-counts-chat/
- Mirror SG2: https://sg2.opentransformers.dynv6.net/scagi-counts-chat/
- Mirror zqx: https://zqx.lat/scagi-counts-chat/
- Classic SGC4 v1 interface preserved at `/scagi-counts-chat/v1.html` and inside the v5 mode dropdown.

## Hugging Face Weights & Checkpoints
- https://huggingface.co/ScAGI/agi-counts-chat

## Frozen Held-Out Test Benchmark (119 SHA-256-Disjoint Everyday Conversations, 17,122 Tokens / 58,481 Bytes)

All SGC5 gate parameters were calibrated strictly on 200 mutually-unseen OASST1 validation turns (disjoint from Counts training, Neural training, and Test; zero test leakage).

| Variant | Held-Out bpb ↓ | Token PPL ↓ | Top-1 Acc ↑ | Notes |
| --- | ---: | ---: | ---: | --- |
| 1. SGC4 v1 Pure Lexical Counts Web (0 neural) | 1.7081 | 57.04 | 37.41% | Original v1 baseline |
| 2. SGC5 Semantic-Counts Web (0 neural transformer) | 1.7036 | 56.44 | 38.00% | Clean char-3g + SVD-32 |
| 3. SGC5 Semantic-Counts ESP32 (2.79 + 0.25 MiB) | 1.8614 | 82.01 | 32.33% | ESP32-sized counts |
| 4. Standalone Neural ScAGI-Dyadic-2.4M-Q4 (O(1) 9 KiB) | 1.3943 | 27.14 | 42.42% | Pure O(1)-SRAM neural |
| 5. SGC5-ESP32 + Dyadic-2.4M O(1) Hybrid | 1.3696 | 25.60 | 43.77% | Beats both pure ESP32 counts & pure Dyadic |
| 6. Standalone Neural ScAGI-TS-7.4M-Q3 (3.09 MiB) | 1.3280 | 23.20 | 46.30% | Pure 7.4M Q3 Transformer |
| 7. **SGC5-Web + Dyadic-2.4M O(1) Hybrid** (static / adaptive) | **1.3253** / 1.3272 | **23.05** / 23.15 | **45.49%** / 45.35% | 2.4M O(1) + Counts beats pure 7.4M Transformer! |
| 8. **SGC5-Web + TS-7.4M Adaptive-Gated Hybrid** | **1.2455** | **19.08** | **48.81%** | **#1 Overall: -66.5% PPL vs SGC4, -17.8% PPL vs pure TS-7.4M** |

*(Diagnostic note: on Everyday Conversations itself, a lower static counts weight lambda ~ 0.25 scored `1.2146 bpb / 17.73 PPL`; we report the strictly leak-free OASST1-calibrated `1.2455 bpb / 19.08 PPL` as the official benchmark. On sparse OASST1 validation, `beta_sem = 0.0` minimized raw BM25 NLL while SVD-32 cosine still contributed positively as an adaptive gate feature and rescues zero-overlap paraphrases.)*

## 160-Problem Unseen Symbolic Algebra & Code-Debugging Suite (`benchmarks/unseen_reasoning_report.json`)
- **Symbolic Algebra:** **100 / 100 (100.0%)** strictly unseen randomized problems across 10 families (`nested_linear`, `quadratic_rational`, `quadratic_radical`, `quadratic_complex`, `system_2x2`, `system_3x3`, `factoring`, `derivative`, `definite_integral`, `cubic_and_mixed`) — **100/100 verified in Python, 100/100 verified in Node.js, 100/100 exact answer match**.
- **Code Debugging:** **60 / 60 (100.0%)** strictly unseen randomized buggy Python programs across 12 bug classes (including `5/5` 3-bug multi-bug functions) — **60/60 confirmed failing before patch, 60/60 passing after patch** in the bounded no-IO sandbox.

## Rattle Formal Proofs & 4-Way Bit Parity (`benchmarks/sgc5_qual_receipt.json`)
- **Formal Proofs:** `rattle theorem` (rc=0), `rattle typing` (rc=0), **unconditional `rattle verdict` native ELF** (`sgc5_verdict.elf`, rc=0, zero `--unproved`), **5/5 negative soundness mutants rejected**.
- **Native Performance:** Pure Rattle (`-O3 --no-fallback`) runs the 28,900-turn SVD-32 int8 scan in `1.873 ms/query` and adaptive convex fusion in `0.0316 ms/step`.
- **4-Way Bit Parity:** Python == Pure Rattle (`-O3 --no-fallback`) == C11 (`-O3 -Wall -Wextra -Werror`) == Browser JS (`5/5` SVD-32 exact, `5/5` argmax exact, `max_abs_diff = 0.0` natively, `max_prob_diff <= 6e-8` in JS).

## Honest Scope Limits
- Formal Rattle proofs cover the explicitly specified mathematical contracts (`rattle/sgc5_contracts.rt`, `rattle/Sgc5Generalization.antt`), not the full browser JS engine, Python interpreter, or host OS.
- In-browser JS code debugging performs static/dataflow repair without executing arbitrary user code, whereas `src/sgc5_debugger.py` (Python CLI) runs bounded no-IO sandbox execution and test-driven AST mutation repair.
- SGC5's neural priors (`2.4M` Dyadic and `7.4M` Transformer) are compact edge models (~1.4–3.1 MiB) trained on small corpora; they do not match frontier 70B+ cloud LLMs on encyclopedic trivia or long-form essays.

## License
MIT
