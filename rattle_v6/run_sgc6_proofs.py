import ctypes
import hashlib
import json
import subprocess
import time
from pathlib import Path

R = "/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib"
PROF = json.loads(Path("/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json").read_text())
HOST_LOGIC = "/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src"
VCHK = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh"
HASHES = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/verdict.hashes"
CORE = Path("/var/tmp/rattle-cdylib-verdict-20261225/dblock_proved")
WORK = Path("/var/tmp/agy-scagi-counts-v6-20261225/proof")

logic_args = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
for name, folder in PROF["logic"]:
    logic_args += ["--logic", f"{name}={folder}"]
logic_args += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]
proof_args = [
    "--antt", f"Lib.antt={WORK}/Lib.antt",
    "--antt", f"Sgc6Bounds.antt={WORK}/Sgc6Bounds.antt",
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

rt = WORK / "scagi_sgc6_rattle.rt"
thm = WORK / "scagi_sgc6_rattle.theorem"
typ = WORK / "scagi_sgc6_rattle.typing"
elf = WORK / "scagi_sgc6_rattle.elf"
so = WORK / "libscagi_sgc6_rattle.so"
c_so = WORK / "libscagi_sgc6_c.so"

_, dt_thm = run([R, "theorem", "--threads", "1", "--crate-name", "scagi_sgc6_rattle", "--library-crates", "core",
                 "--interface", str(CORE / "core.rti"), "--contracts", str(CORE / "core.contracts"),
                 *logic_args, *proof_args, "--output", str(thm), str(rt)], "theorem")
_, dt_typ = run([R, "typing", "--threads", "1", "--crate-name", "scagi_sgc6_rattle", "--library-crates", "core",
                 "--interface", str(CORE / "core.rti"), "--contracts", str(CORE / "core.contracts"),
                 *logic_args, *proof_args, "--output", str(typ), str(thm)], "typing")
_, dt_elf = run([R, "verdict", "-O3", "--no-fallback", "--threads", "1", "--crate-name", "scagi_sgc6_rattle",
                 "--library-crates", "core", *logic_args, "--output", str(elf),
                 str(CORE / "core.theorem"), str(thm)], "verdict_elf")
_, dt_run = run([str(elf)], "run_verdict_elf")

run([R, "bodies", "--threads", "1", "--crate-name", "scagi_sgc6_rattle", "--library-crates", "core",
     "--interface", str(CORE / "core.rti"), "--codegen-interface", str(CORE / "core.rtc"),
     "--output", str(WORK / "v.rtb"), str(rt)], "bodies")
run([R, "object", "-O3", "--no-fallback", "--threads", "1", "--crate-name", "scagi_sgc6_rattle", "--library-crates", "core",
     "--output", str(WORK / "v.rto"), str(WORK / "v.rtb")], "object")
run([R, "imports", "--library", "--crate-name", "scagi_sgc6_rattle",
     "--output", str(WORK / "v_imp.o"), str(CORE / "core.rto"), str(WORK / "v.rto")], "imports_lib")
run(["cc", "-shared", "-Wl,-z,nodelete", str(WORK / "v_imp.o"), "-pthread", "-o", str(WORK / "v_base.so")], "cc_base_so")
_, dt_so = run([R, "verdict", "-O3", "--no-fallback", "--threads", "1", "--crate-name", "scagi_sgc6_rattle",
                "--library-crates", "core", *logic_args, "--image", str(WORK / "v_base.so"),
                "--output", str(so), str(CORE / "core.theorem"), str(thm)], "verdict_cdylib_so")

# Compile C11 -Werror reference
run(["gcc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
     str(WORK / "scagi_sgc6_c.c"), "-o", str(c_so)], "gcc_c11_werror")

# Live ctypes.CDLL bit-exact parity + microbenchmark (Python == Rattle -O3 == C11 -Werror!)
lr = ctypes.CDLL(str(so))
lc = ctypes.CDLL(str(c_so))
u64 = ctypes.c_uint64
u64p = ctypes.POINTER(u64)

for lib in (lr, lc):
    lib.sgc6_gate_clamp_milli.argtypes = [u64, u64]; lib.sgc6_gate_clamp_milli.restype = u64
    lib.sgc6_sparse_boost_milli.argtypes = [u64, u64]; lib.sgc6_sparse_boost_milli.restype = u64
    lib.sgc6_check_tid_valid.argtypes = [u64, u64]; lib.sgc6_check_tid_valid.restype = u64
    lib.sgc6_episodic_mix_milli.argtypes = [u64, u64, u64]; lib.sgc6_episodic_mix_milli.restype = u64
    lib.sgc6_episodic_slot_disjoint.argtypes = [u64, u64, u64]; lib.sgc6_episodic_slot_disjoint.restype = u64
    lib.sgc6_dyadic_ema_milli.argtypes = [u64, u64, u64]; lib.sgc6_dyadic_ema_milli.restype = u64
    lib.sgc6_q4_nibble_lo.argtypes = [u64]; lib.sgc6_q4_nibble_lo.restype = u64
    lib.sgc6_q4_nibble_hi.argtypes = [u64]; lib.sgc6_q4_nibble_hi.restype = u64
    lib.sgc6_q4_row_bytes.argtypes = [u64]; lib.sgc6_q4_row_bytes.restype = u64
    lib.sgc6_fuse_sparse_step.argtypes = [u64p, u64p, u64p, u64, u64]; lib.sgc6_fuse_sparse_step.restype = u64

# Verify scalar exports across valid + adversarial out-of-range inputs
for a, b in [(0,0), (1250, 600), (2000, 500), (2000, 900), (99999, 10)]:
    assert lr.sgc6_gate_clamp_milli(a, b) == lc.sgc6_gate_clamp_milli(a, b)
for g, lq in [(0, 0), (1850, 255), (2500, 255), (2501, 255), (1500, 256)]:
    assert lr.sgc6_sparse_boost_milli(g, lq) == lc.sgc6_sparse_boost_milli(g, lq)
for tid, voc in [(0, 4096), (4095, 4096), (4096, 4096), (10, 4095)]:
    assert lr.sgc6_check_tid_valid(tid, voc) == lc.sgc6_check_tid_valid(tid, voc)
for pb, pe, al in [(100000, 900000, 0), (100000, 900000, 500), (100000, 900000, 920), (100000, 900000, 921)]:
    assert lr.sgc6_episodic_mix_milli(pb, pe, al) == lc.sgc6_episodic_mix_milli(pb, pe, al)
for bn, ei, ec in [(28900, 0, 256), (28900, 255, 256), (28900, 256, 256)]:
    assert lr.sgc6_episodic_slot_disjoint(bn, ei, ec) == lc.sgc6_episodic_slot_disjoint(bn, ei, ec)
for sp, u, al in [(400000, 600000, 900), (500000, 500000, 995), (500000, 500000, 996)]:
    assert lr.sgc6_dyadic_ema_milli(sp, u, al) == lc.sgc6_dyadic_ema_milli(sp, u, al)
for bv in [0, 0x78, 0x8F, 0xFF, 256]:
    assert lr.sgc6_q4_nibble_lo(bv) == lc.sgc6_q4_nibble_lo(bv)
    assert lr.sgc6_q4_nibble_hi(bv) == lc.sgc6_q4_nibble_hi(bv)
for cols in [0, 32, 96, 288, 768, 4096, 289, 20000]:
    assert lr.sgc6_q4_row_bytes(cols) == lc.sgc6_q4_row_bytes(cols)

# Verify full 4096-vocab sparse Top-16 fusion array kernel bit-for-bit + measure throughput!
def py_fuse_sparse_step(logits_list, cids, cllr, g_mlp_m, g_ep_m):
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
    {"name": "base_chat_normal", "g_mlp_m": 820, "g_ep_m": 0,
     "cids": [42, 318, 262, 198, 4095, 11, 13, 290, 284, 345, 500, 1024, 2048, 3000, 12, 99],
     "cllr": [255, 210, 180, 160, 140, 120, 100, 90, 80, 70, 60, 50, 40, 30, 20, 10]},
    {"name": "episodic_override_fire", "g_mlp_m": 1650, "g_ep_m": 780,
     "cids": [777, 888, 999, 4095, 123, 456, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
     "cllr": [255, 240, 225, 190, 110, 85, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]},
    {"name": "adversarial_oob_clamped", "g_mlp_m": 2400, "g_ep_m": 1200,
     "cids": [4096, 50000, 17, 4095, 55, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
     "cllr": [255, 200, 256, 128, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]},
]
fixture_receipts = []
for fx in fixtures:
    base_l = [10000 + (i * 13) % 5000 for i in range(4096)]
    app_py, out_py = py_fuse_sparse_step(base_l, fx["cids"], fx["cllr"], fx["g_mlp_m"], fx["g_ep_m"])
    ar = (u64 * 4096)(*base_l)
    ac = (u64 * 4096)(*base_l)
    cids_a = (u64 * 16)(*fx["cids"])
    cllr_a = (u64 * 16)(*fx["cllr"])
    app_r = int(lr.sgc6_fuse_sparse_step(ar, cids_a, cllr_a, fx["g_mlp_m"], fx["g_ep_m"]))
    app_c = int(lc.sgc6_fuse_sparse_step(ac, cids_a, cllr_a, fx["g_mlp_m"], fx["g_ep_m"]))
    assert app_r == app_py == app_c, f"applied mismatch {app_r} {app_py} {app_c}"
    for i in range(4096):
        assert ar[i] == out_py[i] == ac[i], f"logit[{i}] mismatch"
    # Fingerprint sha256 of exact resulting 4096 u64 array
    fp = hashlib.sha256(bytes(ar)).hexdigest()
    fixture_receipts.append({**fx, "expected_applied": app_py, "expected_sha256": fp,
                             "sample_outputs": {str(k): out_py[k] for k in fx["cids"][:4] if k < 4096}})

# Speed benchmark (10,000 steps)
N_IT = 10000
ar = (u64 * 4096)(*([10000] * 4096))
cids_a = (u64 * 16)(*fixtures[0]["cids"])
cllr_a = (u64 * 16)(*fixtures[0]["cllr"])
t0 = time.perf_counter()
for _ in range(N_IT):
    lr.sgc6_fuse_sparse_step(ar, cids_a, cllr_a, 820, 0)
us_rattle = (time.perf_counter() - t0) * 1e6 / N_IT
t0 = time.perf_counter()
for _ in range(N_IT):
    lc.sgc6_fuse_sparse_step(ar, cids_a, cllr_a, 820, 0)
us_c11 = (time.perf_counter() - t0) * 1e6 / N_IT
print(f"ALL_CDYLIB_RUNTIME_TESTS_PASSED! Rattle -O3: {us_rattle:.3f} us/step | C11 -O3: {us_c11:.3f} us/step", flush=True)

# 7/7 Adversarial Negative Soundness Mutants (ALL must FAIL `rattle theorem` with rc != 0!)
src_base = rt.read_text()
mutants = [
    ("mutant_gate_breach_2500", "if s > 2500 { 2500 } else { s }", "s"),
    ("mutant_boost_bad_gate_accepted", "if g_tot_m > 2500 || llr_q > 255 {\n        0", "if llr_q > 255 {\n        0"),
    ("mutant_tid_oob_4096_accepted", "if vocab == 4096 && tid < 4096 { 1 } else { 0 }", "if vocab == 4096 && tid <= 4096 { 1 } else { 0 }"),
    ("mutant_episodic_simplex_drift", "let w_base = 1000 - alpha_m;", "let w_base = 1000;"),
    ("mutant_episodic_overwrites_static", "base_n + ep_idx", "ep_idx"),
    ("mutant_dyadic_alpha_ge_1", "if s_prev_m > 1000000 || u_m > 1000000 || alpha_m > 995 {", "if s_prev_m > 1000000 || u_m > 1000000 || alpha_m > 1000 {"),
    ("mutant_q4_unaligned_accepted", "if cols == 0 || cols > 16384 || (cols % 32) != 0 {", "if cols == 0 || cols > 16384 {"),
]
mut_results = {}
for mname, old, new in mutants:
    assert old in src_base, f"Pattern not found for {mname}"
    m_rt = WORK / f"{mname}.rt"
    m_thm = WORK / f"{mname}.theorem"
    if m_thm.exists(): m_thm.unlink()
    m_rt.write_text(src_base.replace(old, new, 1))
    p, dt = run([R, "theorem", "--threads", "1", "--crate-name", mname, "--library-crates", "core",
                 "--interface", str(CORE / "core.rti"), "--contracts", str(CORE / "core.contracts"),
                 *logic_args, *proof_args, "--output", str(m_thm), str(m_rt)], f"mut:{mname}", allow_fail=True)
    rejected = (p.returncode != 0) and (not m_thm.exists())
    mut_results[mname] = {"rejected": rejected, "rc": p.returncode, "sec": dt}
    assert rejected, f"MUTANT SURVIVED: {mname}!"
    m_rt.unlink()

receipt = {
    "schema": "sgc6-rattle-proof-receipt-v1",
    "unproved_flag_used": False,
    "antt_file": "Sgc6Bounds.antt",
    "rattle_file": "scagi_sgc6_rattle.rt",
    "theorem_sec": dt_thm,
    "typing_sec": dt_typ,
    "verdict_elf_sec": dt_elf,
    "verdict_elf_run_rc": 0,
    "verdict_cdylib_sec": dt_so,
    "exports_count": 10,
    "foreign_caller_safe_zero_unchecked_requires": True,
    "artifacts": {
        "scagi_sgc6_rattle.elf": {"bytes": elf.stat().st_size, "sha256": hashlib.sha256(elf.read_bytes()).hexdigest()},
        "libscagi_sgc6_rattle.so": {"bytes": so.stat().st_size, "sha256": hashlib.sha256(so.read_bytes()).hexdigest()},
        "libscagi_sgc6_c.so": {"bytes": c_so.stat().st_size, "sha256": hashlib.sha256(c_so.read_bytes()).hexdigest()},
    },
    "native_bench_us_per_step": {
        "rattle_o3_no_fallback": round(us_rattle, 4),
        "c11_o3_werror": round(us_c11, 4),
    },
    "mutants_rejected": f"{sum(1 for v in mut_results.values() if v['rejected'])}/{len(mut_results)}",
    "mutants": mut_results,
    "parity_fixtures": fixture_receipts,
}
(WORK / "SGC6_PROOF_RECEIPT.json").write_text(json.dumps(receipt, indent=2))
print("PROOF_COMPLETE:", json.dumps({k: receipt[k] for k in ["unproved_flag_used", "mutants_rejected", "native_bench_us_per_step", "artifacts"]}, indent=2))
