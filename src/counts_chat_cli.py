#!/usr/bin/env python3
"""
ScAGI Counts-Chat (SGC4) — Zero-Matmul Standalone Offline CLI Chatbot
Run completely offline with ZERO GPU, ZERO PyTorch, ZERO neural weights, ZERO matrix multiplications.

Usage:
  python3 counts_chat_cli.py
  python3 counts_chat_cli.py --model artifacts/scagi_counts_chat_esp32.sgc4 --prompt "what u doing"
  python3 counts_chat_cli.py --synthesis
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from build_counts_chat import SgtkTokenizer, Sgc4Engine


def main():
    base = pathlib.Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="ScAGI Counts-Chat (SGC4) — Zero-Matmul Pure-Count Chatbot")
    ap.add_argument("--model", type=pathlib.Path, default=base / "artifacts/scagi_counts_chat_web.sgc4")
    ap.add_argument("--tokenizer", type=pathlib.Path, default=base / "data/tok_r50k_4096.bin")
    ap.add_argument("--prompt", type=str, default=None, help="Single-shot prompt")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy deterministic counts; 0.35 = creative blend")
    ap.add_argument("--synthesis", action="store_true", help="Enable wider Top-K n-gram synthesis blending")
    ap.add_argument("--max-tokens", type=int, default=80)
    args = ap.parse_args()

    tok = SgtkTokenizer(args.tokenizer)
    eng = Sgc4Engine(args.model)
    mb = args.model.stat().st_size / 1048576.0
    print(f"Loaded {args.model.name} ({mb:.2f} MiB | {eng.n_turns:,} counted turns | 0 neural weights | 0 matmuls)")

    if args.prompt:
        reply, meta = eng.generate(tok, args.prompt, "", max_new_tokens=args.max_tokens, temperature=args.temperature, synthesis_blend=args.synthesis)
        print(f"ScAGI-Counts> {reply}")
        print(f"  [{meta['tokens']} tok in {meta['elapsed_ms']} ms = {meta['tok_per_sec']} tok/s | BM25={meta['bm25_top_score']} | matched_feats={meta['matched_feats']}/{meta['total_feats']}]")
        return

    print("Interactive Zero-Matmul AGI Counts-Chat REPL (type 'exit' to quit, 'reset' to clear history)\n")
    prev_user = ""
    while True:
        try:
            q = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q.lower() in ("exit", "quit"):
            break
        if q.lower() == "reset":
            prev_user = ""
            print("  [conversation history cleared]")
            continue
        reply, meta = eng.generate(tok, q, prev_user, max_new_tokens=args.max_tokens, temperature=args.temperature, synthesis_blend=args.synthesis)
        print(f"Counts> {reply}")
        print(f"  [{meta['tokens']} tok | {meta['tok_per_sec']} tok/s | BM25={meta['bm25_top_score']} | 0 matmuls]\n")
        prev_user = q


if __name__ == "__main__":
    main()
