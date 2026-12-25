#!/usr/bin/env python3
"""ScAGI Counts-Chat v5 (SGC5) CLI — Neuro-Symbolic-Counts Generalizer."""
import argparse, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import sgc5_algebra, sgc5_debugger


def run_prompt(prompt: str) -> str:
    dbg = sgc5_debugger.debug_code_prompt(prompt)
    if dbg is not None:
        return sgc5_debugger.format_debug_reply(dbg)
    alg = sgc5_algebra.solve_algebra_prompt(prompt)
    if alg is not None:
        return sgc5_algebra.format_algebra_reply(alg)
    return (
        "Conversational prompt detected. For interactive offline SGC5 hybrid chat "
        "(TS-7.4M + Dyadic-2.4M + SVD-32 Semantic-Counts), open web/index.html or "
        "https://opentransformers.dynv6.net/scagi-counts-chat/."
    )


def main():
    ap = argparse.ArgumentParser(description="ScAGI Counts-Chat v5 (SGC5) CLI")
    ap.add_argument("--prompt", type=str, default=None, help="Single prompt to evaluate")
    args = ap.parse_args()
    if args.prompt:
        print(run_prompt(args.prompt))
        return
    print("ScAGI Counts-Chat v5 (SGC5) Interactive Symbolic & Debug CLI (Ctrl-D to quit)")
    while True:
        try:
            q = input("User> ").strip()
        except EOFError:
            break
        if q:
            print("SGC5>", run_prompt(q))


if __name__ == "__main__":
    main()
