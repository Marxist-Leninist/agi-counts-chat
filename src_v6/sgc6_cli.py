#!/usr/bin/env python3
"""
ScAGI Counts-Chat v6 (SGC6) — Standalone Offline CLI (Count-Residual 10M + Online Zero-Backprop Teaching)
=========================================================================================================
Run interactive chat offline with:
  python sgc6_cli.py
Commands inside chat:
  remember: <fact>   -> Teaches a brand-new fact into Online Episodic AGI Counts in <1 ms (0 backprop!)
  /facts             -> Lists all taught episodic facts
  /clear             -> Clears chat history (keeps Online Episodic facts intact!)
  /counts on|off     -> Toggles Count-Residual Fusion live
  /quit              -> Exit
"""
import argparse
import pathlib
import sys
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from sgc6_train_and_eval import ScagiSgc6Model, export_sgm6_and_dequantize
from build_eval_bundles_sgc6 import Sgc5SparseEvaluator, SgtkTokenizer
from bench_sgc6_continual_learning import PythonOnlineEpisodicCounts, generate_reply


def main():
    ap = argparse.ArgumentParser(description="ScAGI Counts-Chat v6 (SGC6) Offline CLI")
    ap.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parent.parent))
    ap.add_argument("--prompt", default="", help="Optional single-shot prompt")
    ap.add_argument("--teach", action="append", default=[], help="Optional fact(s) to teach before prompting")
    args = ap.parse_args()

    root = pathlib.Path(args.root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = SgtkTokenizer(root / "data/tok_r50k_4096.bin")
    base_eng = Sgc5SparseEvaluator(root / "data/scagi_counts_v5_web.sgc4", root / "data/scagi_counts_v5_web.sgs5")
    ep_eng = PythonOnlineEpisodicCounts(tok)

    m = ScagiSgc6Model(use_counts=True)
    m.load_state_dict(torch.load(root / "artifacts/scagi_sgc6_countres_10m_fp32.pt", map_location="cpu"))
    m = m.to(device).eval()

    for f in args.teach:
        ms = ep_eng.add_fact(f)
        print(f"[Taught in {ms:.3f} ms, 0 backprop]: {f}")

    if args.prompt:
        rep, meta = generate_reply(m, tok, base_eng, ep_eng, args.prompt, use_counts=True, device=device)
        print(f"ScAGI-v6: {rep}")
        print(f"  [meta: {meta}]")
        return

    print("ScAGI Counts-Chat v6 (SGC6) Ready! Type 'remember: <fact>' to teach instantly (0 backprop), '/quit' to exit.")
    prev_u = ""
    use_counts = True
    while True:
        try:
            u = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not u:
            continue
        if u == "/quit":
            break
        if u == "/facts":
            for i, e in enumerate(ep_eng.entries, 1):
                print(f"  {i}. {e['text']}")
            continue
        if u == "/clear":
            prev_u = ""
            print("[Chat cleared; Online Episodic facts preserved]")
            continue
        if u.lower().startswith("/counts "):
            use_counts = (u.split()[1].lower() == "on")
            print(f"[Count-Residual Fusion = {'ON' if use_counts else 'OFF'}]")
            continue
        if u.lower().startswith("remember:"):
            fact = u.split(":", 1)[1].strip()
            ms = ep_eng.add_fact(fact)
            print(f"ScAGI-v6> Memorized in {ms:.3f} ms (0 gradient steps): {fact}")
            continue
        rep, meta = generate_reply(m, tok, base_eng, ep_eng, u, prev_u, use_counts=use_counts, device=device)
        print(f"ScAGI-v6> {rep}")
        print(f"  [gate g={meta['mean_gate_g']} | ep_active={meta['ep_active']} | s_ep={meta['s_ep']}]")
        prev_u = u


if __name__ == "__main__":
    main()
