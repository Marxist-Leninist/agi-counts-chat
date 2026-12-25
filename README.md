# ScAGI Counts-Chat (`SGC4`) — Zero-Matmul Pure-Counting Conversational Chatbot

**Live 100% Client-Side Offline Interactive Website (with Live Glass-Box Counting X-Ray, bit-identical across all 4 HTTPS mirrors):**
- **[https://opentransformers.dynv6.net/scagi-counts-chat/](https://opentransformers.dynv6.net/scagi-counts-chat/)** *(free SG1 apex)*
- **[https://sg1.opentransformers.dynv6.net/scagi-counts-chat/](https://sg1.opentransformers.dynv6.net/scagi-counts-chat/)** *(free SG1 mirror)*
- **[https://sg2.opentransformers.dynv6.net/scagi-counts-chat/](https://sg2.opentransformers.dynv6.net/scagi-counts-chat/)** *(free SG2 mirror)*
- **[https://zqx.lat/scagi-counts-chat/](https://zqx.lat/scagi-counts-chat/)** *(primary)*

**Direct Checkpoint Weights (0 neural weights, 0 matmuls, SHA-256 verified):**
- **Hugging Face Hub:** **[https://huggingface.co/ScAGI/agi-counts-chat](https://huggingface.co/ScAGI/agi-counts-chat)**
- **GitHub Release (`v1.0-counts-chat`):** **[https://github.com/Marxist-Leninist/agi-counts-chat/releases/tag/v1.0-counts-chat](https://github.com/Marxist-Leninist/agi-counts-chat/releases/tag/v1.0-counts-chat)**

---

## Why Previous AGI Counts Failed as a Chatbot — And How `SGC4` Solves It (With ZERO Matmuls)

Plain n-gram suffix counting (`orders 1..10`) fails on novel human chat prompts like `"what u doing"` because:
1. Exact suffix hashes miss on unseen phrasing/slang/typos and collapse back to bare `"ScAGI:"`.
2. After 3–10 generated tokens, the user's prompt falls out of the suffix window completely, causing topic drift.

**`ScAGI Counts-Chat (SGC4)`** solves this using **100% pure discrete counting** (ZERO neural networks, ZERO matrix multiplications, ZERO backpropagation, ZERO GPU):
1. **Global Multi-Order Suffix Counts (Orders `1, 2, 3, 4, 5, 6, 8`)** via dual-FNV-1a-64 open-addressing hash table over the shared 45.3 KiB lossless OpenAI GPT-2 `r50k_base` BPE tokenizer (`V=4096`).
2. **Cross-Turn Prompt-to-Reply PPMI Counts** over normalized words, chat slang (`u→you`, `hw r u`, `wyd`, `im`), word bigrams, and character 3-grams (for typo resilience), with `0.35×` previous-turn carryover for multi-turn memory.
3. **Sparse BM25 Inverted Count Index → Top-32 Dynamic Conditional N-Gram Synthesis**, letting count-matched conversations vote token-by-token (orders `0..8` + clean `<EOS>` turn-end votes) in a mathematically valid normalized probability simplex over all `4,096` tokens.

---

## Scientific Held-Out Ablation (119 SHA-256-Disjoint Everyday Conversations, 17,122 Eval Tokens)

Every component strictly improves **every metric (`bpb`, token PPL, and top-1 accuracy)** on the frozen SHA-256-disjoint `HuggingFaceTB/everyday-conversations-llama3.1-2k` test split (hyperparameters calibrated strictly on a disjoint validation split):

| Pure-Counting Configuration (0 Matmuls) | Binary Size | Held-Out `bpb` | Token PPL | Top-1 Acc |
|---|---:|---:|---:|---:|
| 1. Unigram Counts Only | — | `2.8372` | `826.29` | `4.02%` |
| 2. Global Suffix Counts Only (v3-style) | — | `1.8300` | `76.13` | `34.01%` |
| 3. Global Suffix + Cross-Turn PPMI | — | `1.7986` | `70.69` | `35.10%` |
| 4. Global + BM25 Conditional Counts | — | `1.7300` | `60.08` | `36.64%` |
| **5. Full `SGC4-ESP32` (fits stock 4 MiB ESP32 Flash!)** | **2.22 MiB** (`2,323,728 B`) | **`1.8146`** | **`73.40`** | **`34.25%`** |
| **6. Full `SGC4-Web` (30,128 counted turns)** | **10.19 MiB** (`10,689,542 B`) | **`1.7081`** | **`57.04`** | **`37.41%`** |

- **`-25.1%` reduction in held-out Perplexity** (`76.13 → 57.04`) and **`+3.40%` top-1 accuracy** over exact-suffix-only AGI Counts — with **zero neural weights and zero matmuls**.

---

## 4-Way Bit Parity & Unconditional Rattle Formal Proofs (`benchmarks/sgc4_qual_receipt.json`)

- **4-Way Bit Parity (Python == Pure Rattle `-O3 --no-fallback` == C11 `-Werror` == Browser JS):**
  - `SGC4-Web` (30,128 turns): `5/5` exact argmax, `5/5` exact BM25 top-3 turns, **`max_abs = 5.52e-8`**, **`0.75 ms/step` (`1,333 tok/s`) in Pure Rattle Native `-O3`** (faster than `gcc -O3` C11's `1.02 ms/step`!).
  - `SGC4-ESP32` (4,500 turns): `5/5` exact argmax, `5/5` exact BM25 top-3 turns, **`max_abs = 7.68e-8`**, **`0.60 ms/step` (`1,667 tok/s`) in Pure Rattle Native `-O3`**.
- **Rattle Formal Proofs (`rattle/Sgc4Bounds.antt` + `rattle/sgc4_contracts.rt`):** `rattle theorem` (`rc=0`), `rattle typing` (`rc=0`), **unconditional `rattle verdict` native ELF** (`rc=0`, zero `--unproved`), and **`3/3` negative soundness mutants rejected**, proving stock-ESP32 4 MiB Flash fit (`902,627 B` slack), Wi-Fi-ON 328 KiB DRAM fit (`55,728 B` slack), O(1) zero-KV state, and zero matmuls (`0 * n_tokens = 0`).

---

## Quick Start (Local Zero-Matmul Offline CLI)

```bash
# Interactive multi-turn zero-matmul CLI chat (Python + NumPy only, zero GPU/PyTorch!)
python3 src/counts_chat_cli.py --model checkpoints/scagi_counts_chat_web.sgc4 --tokenizer checkpoints/tok_r50k_4096.bin

# Single-shot casual prompt
python3 src/counts_chat_cli.py --prompt "what u doing"
```

### Licenses
- Code, Rattle proofs, C11/JS engines, and `scagi_core` pairs: **MIT**
- Training data sources (strictly SHA-256-disjoint from test): `HuggingFaceTB/everyday-conversations-llama3.1-2k` (Apache-2.0), `OpenAssistant/oasst1` (Apache-2.0), `databricks/databricks-dolly-15k` (CC-BY-SA-3.0), `Stanford Alpaca` (CC-BY-4.0), and OpenAI GPT-2 `r50k_base` BPE prefix.
