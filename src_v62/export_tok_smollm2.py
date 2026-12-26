#!/usr/bin/env python3
"""Export HuggingFaceTB/SmolLM2-135M-Instruct exact BPE tokenizer to compact binary SMTK format."""
import hashlib, json, pathlib, struct
from transformers import AutoTokenizer

WORKDIR = pathlib.Path("/workspace/agy-sgc62-135m-20261225")
MID = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(MID)
# Save tokenizer.json to parse exact vocab + merges
tmp_dir = WORKDIR / "tok_dump"
tok.save_pretrained(tmp_dir)
tj = json.loads((tmp_dir / "tokenizer.json").read_text("utf-8"))

vocab_map = dict(tj["model"]["vocab"])
for at in tj.get("added_tokens", []):
    vocab_map[at["content"]] = at["id"]

V = 49152
id_to_str = [""] * V
for s, idx in vocab_map.items():
    if 0 <= idx < V:
        id_to_str[idx] = s

str_to_id = {s: i for i, s in enumerate(id_to_str)}
merges_raw = tj["model"]["merges"]
merges_packed = []
for m in merges_raw:
    if isinstance(m, list):
        a, b = m[0], m[1]
    else:
        a, b = m.split(" ", 1)
    ab = a + b
    if a in str_to_id and b in str_to_id and ab in str_to_id:
        merges_packed.append((str_to_id[a], str_to_id[b], str_to_id[ab]))

buf = bytearray()
buf += struct.pack("<4I", 0x4B544D53, 1, V, len(merges_packed))
for s in id_to_str:
    b = s.encode("utf-8")
    buf += struct.pack("<H", len(b)) + b
for a, b, ab in merges_packed:
    buf += struct.pack("<HHH", a, b, ab)

out_p = WORKDIR / "tok_smollm2_49152.bin"
out_p.write_bytes(bytes(buf))
print(f"Exported {out_p.name}: {len(buf):,} B | V={V} | merges={len(merges_packed)} | sha256={hashlib.sha256(buf).hexdigest()[:16]}")

# Export golden tokenizations for exact JS SmolBpeTokenizer parity test!
test_strs = [
    "Hello! How are you doing today?",
    "what u doing",
    "What is 15 percent of 200?",
    "Context: Server node Kestrel-14 runs on port 8443.\nQuestion: What port does it run on?",
    "<|im_start|>system\nYou are ScAGI, a helpful, concise, and accurate assistant.<|im_end|>\n<|im_start|>user\nExplain Python lists vs tuples!<|im_end|>\n<|im_start|>assistant\n",
    "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)",
    "The vault passphrase for EvalVault-501 is copper-anchor-42.",
    "Not stated in the provided information.",
    "Café résumé naïve — 2026-12-25 €100 £50",
    "  leading   multiple   spaces\n\nand newlines\t\ttabs!",
]
golden = [{"text": s, "ids": tok.encode(s, add_special_tokens=False)} for s in test_strs]
(WORKDIR / "tok_golden.json").write_text(json.dumps(golden, indent=2), encoding="utf-8")
print("Saved tok_golden.json (10 test strings)")
