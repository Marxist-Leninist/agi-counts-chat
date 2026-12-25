# ScAGI Counts-Chat v7 (`SGC7-Generalize-10M`)

**Compositional Generalization & Alpha-Canonical AGI Counts — Solving Novel Multi-Step Symbolic Algebra & Python Code Debugging From Scratch (Zero Solver Shortcuts, Zero Explicit Count Evidence)**

- **Live Offline Web Studio (SGC7 alongside preserved SGC6.1b / SGC5 / SGC4):**
  - https://opentransformers.dynv6.net/scagi-counts-chat/v7.html
  - https://sg1.opentransformers.dynv6.net/scagi-counts-chat/v7.html
  - https://sg2.opentransformers.dynv6.net/scagi-counts-chat/v7.html
  - https://zqx.lat/scagi-counts-chat/v7.html
- **GitHub Source & Release (`v4.0-sgc7-generalize`):** https://github.com/Marxist-Leninist/agi-counts-chat
- **Hugging Face Checkpoints & Benchmarks:** https://huggingface.co/ScAGI/agi-counts-chat

---

## Research Motivation

Prior ScAGI Counts-Chat releases (`SGC5`, `SGC6`) achieved `200/200` on symbolic algebra and code debugging via **deterministic JS/Python symbolic verifiers**, while the raw neural/count-residual model (`SGC6-Stage2-10M`) scored **`0 / 160`** when tested on novel multi-step symbolic algebra and Python debugging **without** deterministic solver shortcuts or explicit count hits.

`SGC7` attacks this exact generalization gap directly inside a **`9.82M`-parameter (`5.324 MiB` `Q4_0-g32`, `max_seq=512`) offline browser model** trained on a single local RTX 2060 (`$0` spend, zero Vast.ai disruption).

---

## Key Architectural & Algorithmic Innovations

1. **Rattle-Proved Alpha-Equivariant Bijection (`σ → Neural CoT → σ⁻¹`)**:
   - Deterministic, zero-solver first-appearance variable/identifier canonicalization (`z, w → x, y` for algebra; `zephyr_tally(readings) → f0(p0)` for Python) with exact inverse bijection `σ⁻¹` restoring the user's exact symbols in the neural model's own Chain-of-Thought output.
   - Does **zero** math, **zero** bug localization, and **zero** code patching — yet proves mathematical α-equivalence so a `10M` model never wastes capacity memorizing arbitrary unseen variable or function spellings.
2. **Single-Digit Column Carry/Borrow Arithmetic Scratchpad**:
   - Eliminates chaotic BPE multi-digit merge fragmentation in OpenAI `r50k_base` (`V=4096`) by decomposing every multi-digit addition, subtraction, multiplication, and chunked division inside the neural CoT into pure single-digit (`0..9`) column carry/borrow micro-steps (e.g., `135-36[u:15-6=9(b1) t:12-3=9(b1) h:0-0=0]=99; 99+2[u:9+2=1(c1) t:9+0+1=0(c1)]=101`).
3. **Two-Stage Anti-Starvation Training + Compositional AST Code Debugging**:
   - Stage 1 (`3,600` steps, `Counts = OFF`, pos-0 length-bucketed batching, response-only loss) on `64,000` verified zero-leak traces (`26k` algebra + `10k` digit-column arithmetic/sqrt + `28k` 1-bug, train-only 2-bug, and compositional AST Python debugging) + `23,958` chat replay turns.
   - Stage 2 (`900` steps) co-adapts the `9.5K`-param FP32 Count-Residual Gate + episodic bypass on strict 2-fold out-of-fold chat/episodic counts alongside zero-count reasoning.

---

## Frozen 160-Problem 4-Tier OOD Generalization Benchmark

Every test problem is cryptographically audited (`0` raw overlap, `0` canonical overlap with training; `7` held-out unseen algebra variables `{k, s, t, u, v, w, z}` with `0` training occurrences; `100%` held-out unseen Python function/param/local names; `4` held-out 2-bug pairings; `5` held-out compositional Python structures). Graded **strictly** by exact rational/polynomial evaluation (Algebra) and isolated Python subprocess execution against 4–5 hidden unit tests per function (Code Debugging) — **ZERO hardcoded symbolic solver, ZERO explicit count evidence**:

| Model / Variant (Exact Same 160 Frozen OOD Problems) | Alg-T1 (ID) | Alg-T2 (7 Unseen Vars) | Alg-T3/T4 (OOD Large) | Code-T1 (ID) | Code-T2 (Unseen IDs) | Code-T3 (Unseen 2-Bug) | Code-T4 (Unseen Struct) | Total / 160 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. `SGC6-Stage2-10M` (Pre-Gen Baseline, 0 Solver) | `0/20` | `0/20` | `0/40` | `0/20` | `0/20` | `0/20` | `0/20` | **`0/160` (0.0%)** |
| 2. `SGC7 Pure Alpha-Canonical Counts` (0 Neural) | `0/20` | `0/20` | `0/40` | `9/20` | `14/20` | `0/20` | `0/20` | **`23/160` (14.4%)** |
| 3. `SGC7-v1 Raw-Surface Neural 10M` (`Q4_0`, No α-Wrap/Col +/-) | `7/20` | `2/20` | `0/40` | `20/20` | `0/20` | `0/20` | `0/20` | **`29/160` (18.1%)** |
| 4. `SGC7-v2 Alpha-Equiv + Digit-Column 10M` (`Q4_0`, `max_new=320`) | `16/20` | `13/20` | `0/40` | `12/20` | `13/20` | `0/20` | `4/20` | **`58/160` (36.3%)** |
| **5. `SGC7-v2 Alpha-Equiv + Digit-Column 10M` (`Q4_0 5.32 MiB`, `max_new=450`)** | **`16/20` (80%)** | **`15/20` (75%)** | `0/40` | **`12/20` (60%)** | **`13/20` (65%)** | `0/20` | **`4/20` (20%)** | **`60/160` (37.5%)** |

---

## Frozen 119-Conv Everyday Conversations Chat Fluency (Preserved)

| Variant | Test BPB ↓ | Token PPL ↓ | Top-1 Acc ↑ |
| :--- | :---: | :---: | :---: |
| SGC4 v1 Pure Lexical Counts | `1.7081` | `57.04` | `37.41%` |
| SGC5 Adaptive-Gated Hybrid (`TS-7.4M`) | `1.2455` | `19.08` | `48.81%` |
| SGC7-v2 (`Counts = OFF`, Q4_0) | `1.1336` | `14.92` | — |
| SGC7-v2 (`Counts = OFF`, FP32) | `1.1196` | `14.34` | — |
| **SGC7-v2 (`Counts = ON`, `Q4_0 5.32 MiB`)** | **`1.0901`** | **`13.21`** | — |
| **SGC7-v2 (`Counts = ON`, FP32)** | **`1.0784`** | **`12.85`** | — |

---

## Selective Zero-Backprop Online Episodic Continual Learning & Browser JS Parity

- **50 Strictly Unseen Synthetic Facts (`100` queries + `20` topic-adjacent negative controls + `455` frozen Everyday turns):**
  - Insert latency: **`17.01 ms` total (`0.340 ms/fact`, `0` gradient steps, `0` neural weights modified)**
  - Recall: **`92 / 100`** (**`50/50 = 100.0%`** direct, **`42/50 = 84.0%`** paraphrased) vs **`0 / 100`** without episodic memory (`gate` spikes `0.1131 → 0.8594`, peak `1.12`)
  - **Selective Recall & Forgetting:** **`0 / 20`** false episodic triggers on unrelated topic-adjacent queries (`Project Unrelated-999`, `Server Unseen-888`, etc.), **`0 / 455`** false triggers on frozen Everyday test (**`0.0000 bpb` catastrophic forgetting**), and **`0 / 20`** spurious boilerplate refusals (zero decode-time suppression hacks).
- **Offline Browser JS `Sgm6Model` Parity (`max_seq=512`, `scagi_sgc7_generalize_10m_q4.sgm6` `5.324 MiB`):**
  - `max_logit_abs_diff = 0.00001`, `max_gate_abs_diff = 0.000000`, `100%` argmax match across Chat + Unseen-`z` Algebra + Unseen-`zephyr_tally` Python, running at **`42.7 tok/s`** (`23.43 ms/tok`) in V8 JS.

---

## Pure Rattle Formal Verification (`ZERO --unproved`, `9/9` Mutants, 4-Way Bit Parity)

- **Proved Artifacts (`proof/SGC7_PROOF_RECEIPT.json`):**
  - `scagi_sgc7_rattle.elf` (`63,352 B`, `rc=0`, sha256 `8b91ad6b9f0f0122...`)
  - `libscagi_sgc7_rattle.so` (`139,824 B`, `-O3 --no-fallback`, `13` foreign-caller-safe C exports, **`5.24 µs/step`** vs C11 `-O3 -Werror` `6.73 µs/step`)
- **Proved Contracts:** Alpha-Canonical keyword/slot disjointness (`< 1024` vs `1024 + slot`), exact roundtrip bijection (`decanon(σ⁻¹, canon(s)) == s`), Alpha-Equivalence across renamed streams (`x, y → z, w`), Zero-Count-Evidence Identity (`counts_enabled == 0 ⇒ 0` boost), `max_seq=512` position & `<10 MiB` KV budget, bounded Count-Residual gate `[0, 2.5]`, episodic simplex conservation & static disjointness, dyadic BIBO contraction, and `Q4_0-g32` zero int16 overflow.
- **Negative Soundness Mutants:** **`9/9` rejected (`rc=1`, `0` `.theorem` emitted)**.
- **4-Way Exact SHA-256 Bit Parity (`Python == Rattle -O3 == C11 -Werror == Browser JS`):** Passed on Alpha-Equivalence + all 4 guarded fusion fixtures.

---

## Honest Scope & Limitations

- `SGC7-Generalize-10M` is a compact `9.82M` (`5.32 MiB` `Q4_0`) offline browser research model, not a frontier 70B+ LLM.
- While it jumps from `0/160` → `60/160` (`77.5%` on Alg-T1/T2, `62.5%` on Code-T1/T2, `20%` zero-shot structural transfer on Code-T4) with zero solver shortcuts and zero count evidence, extreme out-of-distribution magnitude + 3-bracket algebra (`Alg-T3/T4: 0/40`) and completely unseen simultaneous 2-bug pairings (`Code-T3: 0/20`) still fail exact-match grading due to compounding multi-step arithmetic/patch slips over 300+ tokens.
- Rattle proves the deterministic Alpha-Canonical bijection bounds, Zero-Count-Evidence identity, fusion bounds, and quantization invariants — not learned neural generalization accuracy.
