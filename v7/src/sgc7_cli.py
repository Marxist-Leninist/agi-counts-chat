#!/usr/bin/env python3
"""
ScAGI Counts-Chat v7 (SGC7-Generalize-10M) — Local CLI Runner
=============================================================
Run SGC7-Generalize-10M directly from the terminal with STRICT Zero-Count-Evidence / Zero-Solver mode
(or optional maj@4 pure-neural self-consistency).

Examples:
  python src/sgc7_cli.py --prompt "Solve for z: 14*(z - 3) + 5 = 4*z + 13"
  python src/sgc7_cli.py --prompt "Debug Python function:\n```python\ndef zephyr_sum(readings):\n    res = 0\n    for i in range(len(readings) - 1):\n        res += readings[i]\n    return res\n```\nFailing test: zephyr_sum([4, 7, 2]) expected 13, got 11"
  python src/sgc7_cli.py --interactive
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import torch

ROOT_V6 = pathlib.Path(r"C:\Users\Home\.gemini\antigravity\scratch\scagi-counts-v6")
ROOT_V7 = pathlib.Path(r"C:\Users\Home\.gemini\antigravity\scratch\scagi-counts-v7")
sys.path.insert(0, str(ROOT_V6 / "src"))
sys.path.insert(0, str(ROOT_V7 / "src"))

import prep_sgc6_data as prep6  # noqa: E402
import eval_sgc7_ood as ev7  # noqa: E402
import sgc7_alpha_wrapper as aw  # noqa: E402


def run_one(model, tok, prompt: str, temp: float, max_new: int, device, use_alpha: bool) -> str:
    dom = aw.detect_domain(prompt)
    if use_alpha and dom in ("algebra", "code_debug"):
        wp, dom, inv = aw.alpha_wrap_prompt(prompt, dom)
        raw = ev7.generate_batch_zero_counts(
            model, tok, [wp], max_new_tokens=max_new, max_seq=512, device=device, temperature=temp, batch_size=1
        )[0]
        return aw.alpha_unwrap_response(raw, dom, inv)
    return ev7.generate_batch_zero_counts(
        model, tok, [prompt], max_new_tokens=max_new, max_seq=512, device=device, temperature=temp, batch_size=1
    )[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT_V7 / "artifacts" / "scagi_sgc7_generalize_10m_q4deq.pt"))
    ap.add_argument("--prompt", type=str, default="")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--no-alpha", action="store_true")
    ap.add_argument("--interactive", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = prep6.SgtkTokenizer(ROOT_V6 / "data" / "tok_r50k_4096.bin")
    model = ev7.load_sgc_model(pathlib.Path(args.ckpt), max_seq=512, device=device)

    if args.prompt:
        print(run_one(model, tok, args.prompt.replace("\\n", "\n"), args.temp, args.max_new, device, not args.no_alpha))
        return

    print("ScAGI Counts-Chat v7 (SGC7-Generalize-10M, Pure Neural Zero-Count-Evidence + Alpha-Equivariant Mode). Type 'quit' to exit.")
    while True:
        try:
            q = input("\nUser> ").strip()
        except EOFError:
            break
        if not q or q.lower() in ("quit", "exit"):
            break
        print(f"\nScAGI-SGC7>\n{run_one(model, tok, q.replace('\\n', '\n'), args.temp, args.max_new, device, not args.no_alpha)}")


if __name__ == "__main__":
    main()
