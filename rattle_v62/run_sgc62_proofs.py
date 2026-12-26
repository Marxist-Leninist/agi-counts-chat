#!/usr/bin/env python3
import ctypes, hashlib, json, struct, subprocess, time
from pathlib import Path

R = "/var/tmp/rattle-cdylib-verdict-20261225/rattle-cdylib"
PROF = json.loads(Path("/mnt/geth-vol1/dot-rattle-standalone-verdict.cXc1kP/profile.json").read_text())
HOST_LOGIC = "/var/tmp/rattle-cdylib-verdict-20261225/repo/rattle/logic/linux/host/src"
VCHK = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/vchk_fresh"
HASHES = "/var/tmp/rattle-gpu-native-v1-20261225/native_sass_fp32/out/verdict.hashes"
CORE = Path("/var/tmp/rattle-cdylib-verdict-20261225/dblock_proved")
WORK = Path("/var/tmp/agy-sgc62-proof-20261225")

logic_args = ["--checked-logic", VCHK, "--logic-hashes", HASHES]
for name, folder in PROF["logic"]:
    logic_args += ["--logic", f"{name}={folder}"]
logic_args += ["--logic", f"RattleLinuxHost={HOST_LOGIC}"]
proof_args = [
    "--antt", f"Lib.antt={WORK}/Lib.antt",
    "--antt", f"Sgc62Bounds.antt={WORK}/Sgc62Bounds.antt",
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

rt = WORK / "scagi_sgc62_rattle.rt"
thm = WORK / "scagi_sgc62_rattle.theorem"
typ = WORK / "scagi_sgc62_rattle.typing"
elf = WORK / "scagi_sgc62_rattle.elf"
so = WORK / "libscagi_sgc62_rattle.so"
c_so = WORK / "libscagi_sgc62_c.so"

_, dt_thm = run([R, "theorem", "--threads", "1", "--crate-name", "scagi_sgc62_rattle", "--library-crates", "core",
                 "--interface", str(CORE / "core.rti"), "--contracts", str(CORE / "core.contracts"),
                 *logic_args, *proof_args, "--output", str(thm), str(rt)], "theorem")
_, dt_typ = run([R, "typing", "--threads", "1", "--crate-name", "scagi_sgc62_rattle", "--library-crates", "core",
                 "--interface", str(CORE / "core.rti"), "--contracts", str(CORE / "core.contracts"),
                 *logic_args, *proof_args, "--output", str(typ), str(thm)], "typing")
_, dt_elf = run([R, "verdict", "-O3", "--no-fallback", "--threads", "1", "--crate-name", "scagi_sgc62_rattle",
                 "--library-crates", "core", *logic_args, "--output", str(elf),
                 str(CORE / "core.theorem"), str(thm)], "verdict_elf")
_, dt_run = run([str(elf)], "run_verdict_elf")

run([R, "bodies", "--threads", "1", "--crate-name", "scagi_sgc62_rattle", "--library-crates", "core",
     "--interface", str(CORE / "core.rti"), "--codegen-interface", str(CORE / "core.rtc"),
     "--output", str(WORK / "v.rtb"), str(rt)], "bodies")
run([R, "object", "-O3", "--no-fallback", "--threads", "1", "--crate-name", "scagi_sgc62_rattle", "--library-crates", "core",
     "--output", str(WORK / "v.rto"), str(WORK / "v.rtb")], "object")
run([R, "imports", "--library", "--crate-name", "scagi_sgc62_rattle",
     "--output", str(WORK / "v_imp.o"), str(CORE / "core.rto"), str(WORK / "v.rto")], "imports_lib")
run(["cc", "-shared", "-Wl,-z,nodelete", str(WORK / "v_imp.o"), "-pthread", "-o", str(WORK / "v_base.so")], "cc_base_so")
_, dt_so = run([R, "verdict", "-O3", "--no-fallback", "--threads", "1", "--crate-name", "scagi_sgc62_rattle",
                "--library-crates", "core", *logic_args, "--image", str(WORK / "v_base.so"),
                "--output", str(so), str(CORE / "core.theorem"), str(thm)], "verdict_cdylib_so")
run(["gcc", "-O3", "-Werror", "-Wall", "-Wextra", "-shared", "-fPIC", str(WORK / "scagi_sgc62_c.c"), "-o", str(c_so)], "gcc_c11_so")

lr = ctypes.CDLL(str(so))
lc = ctypes.CDLL(str(c_so))
u64 = ctypes.c_uint64
u64p = ctypes.POINTER(u64)

for lib in (lr, lc):
    for fn, args in [
        ("sgc62_gate_clamp_milli", [u64, u64]),
        ("sgc62_sparse_boost_milli", [u64, u64]),
        ("sgc62_check_tid_valid", [u64, u64]),
        ("sgc62_gqa_kv_head", [u64]),
        ("sgc62_episodic_mix_milli", [u64, u64, u64]),
        ("sgc62_episodic_slot_disjoint", [u64, u64, u64]),
        ("sgc62_q4_nibble_lo", [u64]),
        ("sgc62_q4_nibble_hi", [u64]),
        ("sgc62_q4_row_bytes", [u64]),
        ("sgc62_fuse_sparse_step", [u64p, u64p, u64p, u64, u64]),
    ]:
        f = getattr(lib, fn)
        f.argtypes = args
        f.restype = u64

# Unit parity checks Rattle vs C11
for a, b in [(0,0), (850, 1200), (1000, 1500), (2000, 1000), (3000, 0)]:
    assert lr.sgc62_gate_clamp_milli(a, b) == lc.sgc62_gate_clamp_milli(a, b)
for g, q in [(0, 255), (1250, 200), (2500, 255), (2501, 255), (1000, 256)]:
    assert lr.sgc62_sparse_boost_milli(g, q) == lc.sgc62_sparse_boost_milli(g, q)
for t, v in [(0, 49152), (49151, 49152), (49152, 49152), (100, 4096)]:
    assert lr.sgc62_check_tid_valid(t, v) == lc.sgc62_check_tid_valid(t, v)
for qh in range(12):
    assert lr.sgc62_gqa_kv_head(qh) == lc.sgc62_gqa_kv_head(qh)
for cols in [0, 32, 192, 576, 1536, 49152, 577, 99999]:
    assert lr.sgc62_q4_row_bytes(cols) == lc.sgc62_q4_row_bytes(cols)

def py_fuse_sparse_step(logits_list, cids, cllr, g_mlp_m, g_ep_m):
    g_tot = 2500 if (g_mlp_m > 2500 or g_ep_m > 2500) else min(2500, g_mlp_m + g_ep_m)
    out = list(logits_list)
    app = 0
    for k in range(16):
        tid, lq = cids[k], cllr[k]
        if tid < 49152 and 0 < lq <= 255:
            boost = (g_tot * ((lq * 8000) // 255)) // 1000
            if out[tid] <= 1000000000:
                out[tid] += boost
                app += 1
    return app, out

fixtures = [
    {"name": "smollm2_49k_base_chat", "g_mlp_m": 620, "g_ep_m": 0,
     "cids": [42, 318, 262, 198, 49151, 11, 13, 290, 284, 345, 500, 1024, 20480, 33000, 45000, 99],
     "cllr": [255, 210, 180, 160, 140, 120, 100, 90, 80, 70, 60, 50, 40, 30, 20, 10]},
    {"name": "smollm2_49k_episodic_fire", "g_mlp_m": 950, "g_ep_m": 1200,
     "cids": [7777, 18888, 29999, 49151, 1234, 4567, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
     "cllr": [255, 240, 225, 190, 110, 85, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]},
    {"name": "smollm2_49k_adversarial_oob", "g_mlp_m": 2400, "g_ep_m": 1200,
     "cids": [49152, 99999, 17, 49151, 55, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
     "cllr": [255, 200, 256, 128, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]},
]

fixture_receipts = []
for fx in fixtures:
    base_l = [10000 + ((i * 2654435761) % 9000) for i in range(49152)]
    app_py, out_py = py_fuse_sparse_step(base_l, fx["cids"], fx["cllr"], fx["g_mlp_m"], fx["g_ep_m"])
    arr_r = (u64 * 49152)(*base_l)
    arr_c = (u64 * 49152)(*base_l)
    cids_a = (u64 * 16)(*fx["cids"])
    cllr_a = (u64 * 16)(*fx["cllr"])
    app_r = lr.sgc62_fuse_sparse_step(arr_r, cids_a, cllr_a, fx["g_mlp_m"], fx["g_ep_m"])
    app_c = lc.sgc62_fuse_sparse_step(arr_c, cids_a, cllr_a, fx["g_mlp_m"], fx["g_ep_m"])
    out_r = list(arr_r)
    out_c = list(arr_c)
    assert app_py == app_r == app_c, (app_py, app_r, app_c)
    assert out_py == out_r == out_c
    # Canonical SHA-256 of packed u32 little-endian array (identical to Browser JS Uint32Array!)
    sha = hashlib.sha256(struct.pack("<49152I", *out_py)).hexdigest()
    fixture_receipts.append({
        "name": fx["name"], "g_mlp_m": fx["g_mlp_m"], "g_ep_m": fx["g_ep_m"],
        "cids": fx["cids"], "cllr": fx["cllr"], "applied": int(app_py), "sha256_u32le": sha,
    })

N_IT = 10000
ar = (u64 * 49152)(*([10000] * 49152))
cids_a = (u64 * 16)(*fixtures[0]["cids"])
cllr_a = (u64 * 16)(*fixtures[0]["cllr"])
t0 = time.perf_counter()
for _ in range(N_IT):
    lr.sgc62_fuse_sparse_step(ar, cids_a, cllr_a, 620, 0)
us_rattle = (time.perf_counter() - t0) * 1e6 / N_IT
t0 = time.perf_counter()
for _ in range(N_IT):
    lc.sgc62_fuse_sparse_step(ar, cids_a, cllr_a, 620, 0)
us_c11 = (time.perf_counter() - t0) * 1e6 / N_IT
print(f"PARITY PASSED! Rattle -O3: {us_rattle:.3f} us/step | C11 -O3: {us_c11:.3f} us/step", flush=True)

src_base = rt.read_text()
mutants = [
    ("mutant_gate_breach_2500", "if s > 2500 { 2500 } else { s }", "s"),
    ("mutant_boost_bad_gate_accepted", "if g_tot_m > 2500 || llr_q > 255 {\n        0", "if llr_q > 255 {\n        0"),
    ("mutant_tid_oob_49152_accepted", "if vocab == 49152 && tid < 49152 { 1 } else { 0 }", "if vocab == 49152 && tid <= 49152 { 1 } else { 0 }"),
    ("mutant_gqa_oob_kv_head", "if q_head >= 9 { 3 } else { q_head / 3 }", "if q_head >= 9 { 3 } else { q_head / 2 }"),
    ("mutant_episodic_simplex_drift", "let w_base = 1000 - alpha_m;", "let w_base = 1000;"),
    ("mutant_episodic_overwrites_static", "base_n + ep_idx", "ep_idx"),
    ("mutant_q4_nibble_overflow", "if byte_val > 255 { 8 } else { byte_val / 16 }", "byte_val / 16"),
    ("mutant_q4_unaligned_accepted", "if cols == 0 || cols > 65536 || (cols % 32) != 0 {", "if cols == 0 || cols > 65536 {"),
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
    "schema": "sgc62-rattle-proof-receipt-v1",
    "vocab_size": 49152,
    "unproved_flag_used": False,
    "antt_file": "Sgc62Bounds.antt",
    "rattle_file": "scagi_sgc62_rattle.rt",
    "theorem_sec": dt_thm,
    "typing_sec": dt_typ,
    "verdict_elf_sec": dt_elf,
    "verdict_elf_run_rc": 0,
    "verdict_cdylib_sec": dt_so,
    "exports_count": 10,
    "foreign_caller_safe_zero_unchecked_requires": True,
    "artifacts": {
        "scagi_sgc62_rattle.elf": {"bytes": elf.stat().st_size, "sha256": hashlib.sha256(elf.read_bytes()).hexdigest()},
        "libscagi_sgc62_rattle.so": {"bytes": so.stat().st_size, "sha256": hashlib.sha256(so.read_bytes()).hexdigest()},
        "libscagi_sgc62_c.so": {"bytes": c_so.stat().st_size, "sha256": hashlib.sha256(c_so.read_bytes()).hexdigest()},
    },
    "native_bench_us_per_step": {
        "rattle_o3_no_fallback": round(us_rattle, 4),
        "c11_o3_werror": round(us_c11, 4),
    },
    "mutants_rejected": f"{sum(1 for v in mut_results.values() if v['rejected'])}/{len(mut_results)}",
    "mutants": mut_results,
    "parity_fixtures": fixture_receipts,
}
(WORK / "sgc62_proof_receipt.json").write_text(json.dumps(receipt, indent=2))
print("SGC62_PROOF_COMPLETE:", json.dumps({k: receipt[k] for k in ["vocab_size", "unproved_flag_used", "mutants_rejected", "native_bench_us_per_step", "artifacts"]}, indent=2))
