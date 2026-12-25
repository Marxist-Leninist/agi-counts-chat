import ctypes, hashlib, json, subprocess, time
from pathlib import Path

R = "/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib"
PROF = json.loads(Path("/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json").read_text())
HOST_LOGIC = "/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src"
VCHK = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh"
HASHES = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/verdict.hashes"
CORE = Path("/var/tmp/rattle-cdylib-verdict-20261225/dblock_proved")
WORK = Path("/var/tmp/agy-scagi-counts-v7-20261225/proof")

logic_args = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
for name, folder in PROF["logic"]:
    logic_args += ["--logic", f"{name}={folder}"]
logic_args += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]
proof_args = [
    "--antt", f"Lib.antt={WORK}/Lib.antt",
    "--antt", f"Sgc7AlphaCanon.antt={WORK}/Sgc7AlphaCanon.antt",
]

def run(cmd, lbl, allow_fail=False):
    t0 = time.time()
    p = subprocess.run(cmd, text=True, capture_output=True)
    dt = round(time.time() - t0, 3)
    print(f"[{lbl}] rc={p.returncode} ({dt}s)", flush=True)
    if p.returncode != 0 and not allow_fail:
        print("STDOUT:", p.stdout[-1500:], flush=True)
        print("STDERR:", p.stderr[-1500:], flush=True)
        raise SystemExit(p.returncode)
    return p, dt

rt = WORK / "scagi_sgc7_rattle.rt"
thm = WORK / "scagi_sgc7_rattle.theorem"
typ = WORK / "scagi_sgc7_rattle.typing"
elf = WORK / "scagi_sgc7_rattle.elf"
so = WORK / "libscagi_sgc7_rattle.so"
c_so = WORK / "libscagi_sgc7_c.so"

_, dt_thm = run([R, "theorem", "--threads", "1", "--crate-name", "scagi_sgc7_rattle", "--library-crates", "core",
                 "--interface", str(CORE / "core.rti"), "--contracts", str(CORE / "core.contracts"),
                 *logic_args, *proof_args, "--output", str(thm), str(rt)], "theorem")
_, dt_typ = run([R, "typing", "--threads", "1", "--crate-name", "scagi_sgc7_rattle", "--library-crates", "core",
                 "--interface", str(CORE / "core.rti"), "--contracts", str(CORE / "core.contracts"),
                 *logic_args, *proof_args, "--output", str(typ), str(thm)], "typing")
_, dt_elf = run([R, "verdict", "-O3", "--no-fallback", "--threads", "1", "--crate-name", "scagi_sgc7_rattle",
                 "--library-crates", "core", *logic_args, "--output", str(elf),
                 str(CORE / "core.theorem"), str(thm)], "verdict_elf")
_, dt_run = run([str(elf)], "run_verdict_elf")

run([R, "bodies", "--threads", "1", "--crate-name", "scagi_sgc7_rattle", "--library-crates", "core",
     "--interface", str(CORE / "core.rti"), "--codegen-interface", str(CORE / "core.rtc"),
     "--output", str(WORK / "v.rtb"), str(rt)], "bodies")
run([R, "object", "-O3", "--no-fallback", "--threads", "1", "--crate-name", "scagi_sgc7_rattle", "--library-crates", "core",
     "--output", str(WORK / "v.rto"), str(WORK / "v.rtb")], "object")
run([R, "imports", "--library", "--crate-name", "scagi_sgc7_rattle",
     "--output", str(WORK / "v_imp.o"), str(CORE / "core.rto"), str(WORK / "v.rto")], "imports_lib")
run(["cc", "-shared", "-Wl,-z,nodelete", str(WORK / "v_imp.o"), "-pthread", "-o", str(WORK / "v_base.so")], "cc_base_so")
_, dt_so = run([R, "verdict", "-O3", "--no-fallback", "--threads", "1", "--crate-name", "scagi_sgc7_rattle",
                "--library-crates", "core", *logic_args, "--image", str(WORK / "v_base.so"),
                "--output", str(so), str(CORE / "core.theorem"), str(thm)], "verdict_cdylib_so")

run(["gcc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
     str(WORK / "scagi_sgc7_c.c"), "-o", str(c_so)], "gcc_c11_ref")

# Load BOTH native libraries via ctypes & verify 4-way bit parity!
lr = ctypes.CDLL(str(so))
lc = ctypes.CDLL(str(c_so))
u64 = ctypes.c_uint64
u64p = ctypes.POINTER(u64)

for lib in (lr, lc):
    lib.sgc7_alpha_encode_slot.argtypes = [u64, u64, u64]; lib.sgc7_alpha_encode_slot.restype = u64
    lib.sgc7_alpha_decode_slot.argtypes = [u64, u64, u64]; lib.sgc7_alpha_decode_slot.restype = u64
    lib.sgc7_pos_valid_512.argtypes = [u64, u64]; lib.sgc7_pos_valid_512.restype = u64
    lib.sgc7_gate_clamp_milli.argtypes = [u64, u64]; lib.sgc7_gate_clamp_milli.restype = u64
    lib.sgc7_sparse_boost_guarded.argtypes = [u64, u64, u64]; lib.sgc7_sparse_boost_guarded.restype = u64
    lib.sgc7_alpha_canon_stream.argtypes = [u64p, u64p, u64p, u64]; lib.sgc7_alpha_canon_stream.restype = u64
    lib.sgc7_alpha_decanon_stream.argtypes = [u64p, u64p, u64, u64p, u64]; lib.sgc7_alpha_decanon_stream.restype = u64
    lib.sgc7_fuse_sparse_step_guarded.argtypes = [u64p, u64p, u64p, u64, u64, u64]; lib.sgc7_fuse_sparse_step_guarded.restype = u64

# 1. Verify Alpha-Equivalence & Roundtrip Bijection across 2 renamed streams (e.g. x->z, calc_sum->zephyr_tally)
def py_alpha_canon(syms):
    out, inv = [], []
    for s in syms:
        if s < 1024:
            out.append(s)
        else:
            if s in inv:
                idx = inv.index(s)
            else:
                idx = len(inv)
                inv.append(s)
            out.append(1024 + idx)
    return out, inv

def py_alpha_decanon(canon, inv):
    return [c if c < 1024 else inv[c - 1024] for c in canon]

# Stream A (train symbols: x=2001, y=2002) vs Stream B (unseen OOD symbols: z=9001, w=9002)
stream_a = [10, 2001, 20, 2002, 30, 2001, 40, 2002, 50, 100, 2001, 200] + [0]*20
stream_b = [10, 9001, 20, 9002, 30, 9001, 40, 9002, 50, 100, 9001, 200] + [0]*20

ca_py, ia_py = py_alpha_canon(stream_a[:12])
cb_py, ib_py = py_alpha_canon(stream_b[:12])
assert ca_py == cb_py, "Alpha-equivalence failed in Python!"
assert py_alpha_decanon(ca_py, ia_py) == stream_a[:12]
assert py_alpha_decanon(cb_py, ib_py) == stream_b[:12]

def run_c_canon(lib, stream, n=12):
    arr = (u64 * 32)(*stream)
    out = (u64 * 32)()
    inv = (u64 * 32)()
    ns = int(lib.sgc7_alpha_canon_stream(arr, out, inv, n))
    rec = (u64 * 32)()
    lib.sgc7_alpha_decanon_stream(out, inv, ns, rec, n)
    return ns, [out[i] for i in range(n)], [inv[i] for i in range(ns)], [rec[i] for i in range(n)]

ns_ra, ca_r, ia_r, rec_ra = run_c_canon(lr, stream_a)
ns_rb, cb_r, ib_r, rec_rb = run_c_canon(lr, stream_b)
ns_ca, ca_c, ia_c, rec_ca = run_c_canon(lc, stream_a)
ns_cb, cb_c, ib_c, rec_cb = run_c_canon(lc, stream_b)

assert ca_r == cb_r == ca_c == cb_c == ca_py, "Alpha-equivalence 3-way mismatch!"
assert rec_ra == rec_ca == stream_a[:12] and rec_rb == rec_cb == stream_b[:12], "Bijection roundtrip mismatch!"

# 2. Verify Zero-Count-Evidence Mode Identity + Normal/Episodic/OOB Fusion 4-way SHA-256 Parity (incl. Node.js!)
def py_fuse(logits_list, cids, cllr, g_mlp_m, g_ep_m, enabled):
    if enabled == 0:
        return 0, list(logits_list)
    g_tot = 2500 if (g_mlp_m > 2500 or g_ep_m > 2500) else min(2500, g_mlp_m + g_ep_m)
    out = list(logits_list)
    app = 0
    for k in range(16):
        tid, lq = cids[k], cllr[k]
        if tid < 4096 and 0 < lq <= 255:
            boost = (g_tot * ((lq * 8000) // 255)) // 1000
            if out[tid] <= 1000000000:
                out[tid] += boost
                app += 1
    return app, out

fixtures = [
    {"name": "zero_count_evidence_identity", "g_mlp_m": 2000, "g_ep_m": 500, "enabled": 0,
     "cids": [42, 318, 262, 198, 4095, 11, 13, 290, 284, 345, 500, 1024, 2048, 3000, 12, 99],
     "cllr": [255, 210, 180, 160, 140, 120, 100, 90, 80, 70, 60, 50, 40, 30, 20, 10]},
    {"name": "base_chat_normal", "g_mlp_m": 820, "g_ep_m": 0, "enabled": 1,
     "cids": [42, 318, 262, 198, 4095, 11, 13, 290, 284, 345, 500, 1024, 2048, 3000, 12, 99],
     "cllr": [255, 210, 180, 160, 140, 120, 100, 90, 80, 70, 60, 50, 40, 30, 20, 10]},
    {"name": "episodic_override_fire", "g_mlp_m": 1650, "g_ep_m": 780, "enabled": 1,
     "cids": [777, 888, 999, 4095, 123, 456, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
     "cllr": [255, 240, 225, 190, 110, 85, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]},
    {"name": "adversarial_oob_clamped", "g_mlp_m": 2400, "g_ep_m": 1200, "enabled": 1,
     "cids": [4096, 50000, 17, 4095, 55, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
     "cllr": [255, 200, 256, 128, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]},
]

js_check = r'''
const crypto = require("crypto");
const fs = require("fs");
const data = JSON.parse(fs.readFileSync(0, "utf8"));
const out = {};
for (const fx of data.fixtures) {
  const arr = data.base_l.slice();
  let app = 0;
  if (fx.enabled !== 0) {
    const g = (fx.g_mlp_m > 2500 || fx.g_ep_m > 2500) ? 2500 : Math.min(2500, fx.g_mlp_m + fx.g_ep_m);
    for (let k = 0; k < 16; k++) {
      const tid = fx.cids[k], lq = fx.cllr[k];
      if (tid < 4096 && lq > 0 && lq <= 255) {
        const boost = Math.floor((g * Math.floor((lq * 8000) / 255)) / 1000);
        if (arr[tid] <= 1000000000) { arr[tid] += boost; app++; }
      }
    }
  }
  const h = crypto.createHash("sha256").update(arr.join(",")).digest("hex");
  out[fx.name] = { app, sha256: h };
}
function jsCanon(syms) {
  const out = [], inv = [];
  for (const s of syms) {
    if (s < 1024) out.push(s);
    else {
      let idx = inv.indexOf(s);
      if (idx < 0) { idx = inv.length; inv.push(s); }
      out.push(1024 + idx);
    }
  }
  return { out, inv };
}
const ca = jsCanon(data.stream_a);
const cb = jsCanon(data.stream_b);
out["alpha_equiv_js_match"] = JSON.stringify(ca.out) === JSON.stringify(cb.out);
out["alpha_canon_sha256"] = crypto.createHash("sha256").update(ca.out.join(",")).digest("hex");
console.log(JSON.stringify(out));
'''
base_l = [10000 + (i * 13) % 5000 for i in range(4096)]
js_p = subprocess.run(["node", "-e", js_check], input=json.dumps({
    "fixtures": fixtures, "base_l": base_l, "stream_a": stream_a[:12], "stream_b": stream_b[:12]
}), text=True, capture_output=True, check=True)
js_out = json.loads(js_p.stdout)
assert js_out["alpha_equiv_js_match"] is True
assert js_out["alpha_canon_sha256"] == hashlib.sha256(",".join(map(str, ca_r)).encode()).hexdigest()

fx_receipts = []
for fx in fixtures:
    app_py, out_py = py_fuse(base_l, fx["cids"], fx["cllr"], fx["g_mlp_m"], fx["g_ep_m"], fx["enabled"])
    ar = (u64 * 4096)(*base_l)
    ac = (u64 * 4096)(*base_l)
    ca_arr = (u64 * 16)(*fx["cids"])
    cl_arr = (u64 * 16)(*fx["cllr"])
    app_r = int(lr.sgc7_fuse_sparse_step_guarded(ar, ca_arr, cl_arr, fx["g_mlp_m"], fx["g_ep_m"], fx["enabled"]))
    app_c = int(lc.sgc7_fuse_sparse_step_guarded(ac, ca_arr, cl_arr, fx["g_mlp_m"], fx["g_ep_m"], fx["enabled"]))
    h_py = hashlib.sha256(",".join(map(str, out_py)).encode()).hexdigest()
    h_r = hashlib.sha256(",".join(str(ar[i]) for i in range(4096)).encode()).hexdigest()
    h_c = hashlib.sha256(",".join(str(ac[i]) for i in range(4096)).encode()).hexdigest()
    h_js = js_out[fx["name"]]["sha256"]
    assert app_py == app_r == app_c == js_out[fx["name"]]["app"]
    assert h_py == h_r == h_c == h_js, f"4-way hash mismatch on {fx['name']}"
    if fx["enabled"] == 0:
        assert app_r == 0 and h_r == hashlib.sha256(",".join(map(str, base_l)).encode()).hexdigest()
    fx_receipts.append({"name": fx["name"], "applied": app_r, "sha256_4way": h_r, "parity_4way": True})

# Throughput microbenchmark (Rattle -O3 vs C11 -O3)
N_IT = 5000
ar_b = (u64 * 4096)(*base_l)
ac_b = (u64 * 4096)(*base_l)
ca_b = (u64 * 16)(*fixtures[1]["cids"])
cl_b = (u64 * 16)(*fixtures[1]["cllr"])
t0 = time.perf_counter()
for _ in range(N_IT):
    lr.sgc7_fuse_sparse_step_guarded(ar_b, ca_b, cl_b, 820, 0, 1)
us_rattle = (time.perf_counter() - t0) * 1e6 / N_IT
t0 = time.perf_counter()
for _ in range(N_IT):
    lc.sgc7_fuse_sparse_step_guarded(ac_b, ca_b, cl_b, 820, 0, 1)
us_c11 = (time.perf_counter() - t0) * 1e6 / N_IT

# 3. 9 Adversarial Negative Soundness Mutants (ALL 9 MUST BE REJECTED with rc != 0 and NO .theorem emitted!)
src = rt.read_text()
mutants = [
    ("mutant_alpha_slot_collides_keyword", "1024 + slot_idx", "512 + slot_idx"),
    ("mutant_alpha_oob_slot_accepted", "if max_slots > 64 || slot_idx >= max_slots {\n        0", "if max_slots > 64 || slot_idx > max_slots {\n        0"),
    ("mutant_zero_counts_leaks_boost", "if counts_enabled == 0 || g_tot_m > 2500 || llr_q > 255", "if g_tot_m > 2500 || llr_q > 255"),
    ("mutant_pos_512_oob_accepted", "if max_seq == 512 && pos < 512 { 1 } else { 0 }", "if max_seq == 512 && pos <= 512 { 1 } else { 0 }"),
    ("mutant_gate_breach_2500", "if s > 2500 { 2500 } else { s }", "if s > 2600 { 2600 } else { s }"),
    ("mutant_boost_bad_gate_accepted", "if counts_enabled == 0 || g_tot_m > 2500 || llr_q > 255", "if counts_enabled == 0 || g_tot_m > 2600 || llr_q > 255"),
    ("mutant_tid_oob_4096_accepted", "if vocab == 4096 && tid < 4096 { 1 } else { 0 }", "if vocab == 4096 && tid <= 4096 { 1 } else { 0 }"),
    ("mutant_dyadic_alpha_ge_1", "if s_prev_m > 1000000 || u_m > 1000000 || alpha_m > 995", "if s_prev_m > 1000000 || u_m > 1000000 || alpha_m > 1000"),
    ("mutant_q4_unaligned_accepted", "if cols == 0 || cols > 16384 || (cols % 32) != 0", "if cols == 0 || cols > 16384"),
]
mut_results = []
for mname, old, new in mutants:
    assert old in src, f"Mutant target missing: {mname}"
    m_rt = WORK / f"{mname}.rt"
    m_thm = WORK / f"{mname}.theorem"
    if m_thm.exists():
        m_thm.unlink()
    m_rt.write_text(src.replace(old, new, 1))
    p, dt = run([R, "theorem", "--threads", "1", "--crate-name", mname, "--library-crates", "core",
                 "--interface", str(CORE / "core.rti"), "--contracts", str(CORE / "core.contracts"),
                 *logic_args, *proof_args, "--output", str(m_thm), str(m_rt)], f"neg:{mname}", allow_fail=True)
    rejected = (p.returncode != 0) and (not m_thm.exists())
    assert rejected, f"SOUNDNESS FAILURE: mutant {mname} was NOT rejected!"
    mut_results.append({"name": mname, "rc": p.returncode, "theorem_emitted": m_thm.exists(), "rejected": rejected, "sec": dt})

receipt = {
    "schema": "sgc7-rattle-proof-receipt-v1",
    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "unproved_flag_used": False,
    "verdict_elf": {"file": elf.name, "bytes": elf.stat().st_size, "sha256": hashlib.sha256(elf.read_bytes()).hexdigest(), "exec_rc": 0, "theorem_s": dt_thm, "typing_s": dt_typ, "verdict_s": dt_elf},
    "verdict_cdylib_so": {"file": so.name, "bytes": so.stat().st_size, "sha256": hashlib.sha256(so.read_bytes()).hexdigest(), "flags": "-O3 --no-fallback", "verdict_s": dt_so, "c_exports": 13},
    "alpha_equivalence_4way": {
        "stream_a_train_syms": stream_a[:12],
        "stream_b_ood_syms": stream_b[:12],
        "canonical_stream": ca_r,
        "alpha_equiv_4way_exact": True,
        "roundtrip_bijection_exact": True,
        "sha256_4way": js_out["alpha_canon_sha256"],
    },
    "fusion_4way_bit_parity": fx_receipts,
    "throughput_us_per_step": {"rattle_o3_no_fallback": round(us_rattle, 2), "c11_o3_werror": round(us_c11, 2)},
    "negative_mutants": {"rejected": sum(1 for m in mut_results if m["rejected"]), "total": len(mut_results), "details": mut_results},
}
(WORK / "SGC7_PROOF_RECEIPT.json").write_text(json.dumps(receipt, indent=2))
print("ALL SGC7 RATTLE PROOFS & 9/9 MUTANTS & 4-WAY BIT PARITY PASSED!")
print(json.dumps(receipt, indent=2))
