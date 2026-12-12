#!/usr/bin/env python3
"""test_converter_vetting.py — real-execution tests for the Phase 2 converter
gate tooling (gguf_validate.py + vet_dispatch_coverage.py).

Fixtures are GENERATED (no committed binary blobs): a valid UD-style split set
plus corrupted variants, and a synthetic role-coverage GGUF + synthetic
rate-matrix CSV for the vetting tool. Every case runs the actual CLI as a
subprocess and asserts the verdict.

Run: python3 scripts/test_converter_vetting.py [-v]
Exit: 0 = all pass, 1 = >=1 fail.
"""
import json
import os
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
VALIDATE = os.path.join(HERE, "gguf_validate.py")
VET = os.path.join(HERE, "vet_dispatch_coverage.py")
with open(os.path.join(HERE, "data", "ggml_type_sizes.json")) as f:
    TYPETAB = {int(k): v for k, v in json.load(f)["types"].items()}

F32, BF16, F16, Q4_K, IQ2_XXS, IQ4_NL = 0, 30, 1, 12, 16, 20
PLE = "per_layer_token_embd.weight"

_n_pass = _n_fail = 0
_VERBOSE = "-v" in sys.argv


def check(name, cond, detail=""):
    global _n_pass, _n_fail
    if cond:
        _n_pass += 1
        print(f"  PASS  {name}" + (f"  ({detail})" if _VERBOSE and detail else ""))
    else:
        _n_fail += 1
        print(f"  FAIL  {name}" + (f"  ({detail})" if detail else ""))
    return cond


# --------------------------------------------------------------------------
# GGUF fixture writer (mirrors the byte layout proven by scripts/val_split_ple.py)
# --------------------------------------------------------------------------
def _kv_str(key, val_bytes):
    kb = key.encode()
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 8) + \
        struct.pack("<Q", len(val_bytes)) + val_bytes


def _kv_scalar(key, type_id, val):
    fmt = {2: "<H", 4: "<I", 5: "<i", 0: "<B"}[type_id]
    kb = key.encode()
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", type_id) + struct.pack(fmt, val)


def _kv_array_i32(key, vals):
    kb = key.encode()
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 9) + \
        struct.pack("<I", 5) + struct.pack("<Q", len(vals)) + \
        b"".join(struct.pack("<i", v) for v in vals)


def _tensor_size(type_id, dims):
    te = TYPETAB[type_id]
    ne = 1
    for d in dims:
        ne *= d
    blck = te["blck_size"]
    assert blck > 0 and ne % blck == 0, f"fixture tensor not block-multiple: {type_id} {dims}"
    return te["type_size"] * ne // blck


def _align32(x):
    return (x + 31) & ~31


def write_gguf(path, kv_entries, tensors, version=3):
    """tensors: list of (name, type_id, dims). kv_entries: list of raw KV byte blobs."""
    nt = len(tensors)
    nv = len(kv_entries)
    # tensor-info section
    infos = []
    for name, tid, dims in tensors:
        nb = name.encode()
        info = struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims))
        info += struct.pack("<" + "Q" * len(dims), *dims)
        info += struct.pack("<I", tid)
        info += struct.pack("<Q", 0)  # offset placeholder
        infos.append(bytearray(info))
    info_len = sum(len(x) for x in infos)
    info_end = 24 + sum(len(k) for k in kv_entries) + info_len
    data_start = _align32(info_end)
    # sequential 32-aligned offsets
    off = 0
    offsets = []
    for name, tid, dims in tensors:
        offsets.append(off)
        off = _align32(off + _tensor_size(tid, dims))
    # patch offsets into infos
    for i, (name, tid, dims) in enumerate(tensors):
        nb = name.encode()
        pos = 8 + len(nb) + 4 + 8 * len(dims) + 4  # off field position within entry
        struct.pack_into("<Q", infos[i], pos, offsets[i])
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<I", version) + struct.pack("<QQ", nt, nv))
        for k in kv_entries:
            f.write(k)
        f.write(b"".join(bytes(x) for x in infos))  # patched (offsets applied above)
        f.write(b"\0" * (data_start - info_end))
        for (name, tid, dims), o in zip(tensors, offsets):
            f.write(b"\xaa" * _tensor_size(tid, dims))
    return path


def split_kv(no, count, total, count_type=2, total_type=5):
    return [_kv_scalar("split.no", 2, no),
            _kv_scalar("split.count", count_type, count),
            _kv_scalar("split.tensors.count", total_type, total)]


MODEL_KV = [_kv_str("general.architecture", b"qwen4exp"),
            _kv_str("general.name", b"Fixture-1B"),
            _kv_array_i32("qwen4exp.ple.layers", [1])]

BODY_TENSORS = [("token_embd.weight", F32, [8, 8]),
                ("blk.0.attn_q.weight", BF16, [8, 8]),
                ("blk.1.ple_conv1d.weight", BF16, [4, 8])]
PLE_TENSOR = [(PLE, F32, [8, 8])]


def build_valid_set(d):
    """UD-style: part-1 body (3 tensors) + part-2 PLE-only. Returns (p1, p2, dir)."""
    p1 = os.path.join(d, "fix-00001-of-00002.gguf")
    p2 = os.path.join(d, "fix-00002-of-00002.gguf")
    write_gguf(p1, MODEL_KV + split_kv(0, 2, 4), BODY_TENSORS)
    write_gguf(p2, split_kv(1, 2, 4), PLE_TENSOR)
    return p1, p2, d


def run(args):
    r = subprocess.run([sys.executable] + args, capture_output=True, text=True, timeout=120)
    return r.returncode, r.stdout, r.stderr


def val_json(path):
    rc, out, err = run([VALIDATE, path, "--json"])
    try:
        return rc, json.loads(out), err
    except json.JSONDecodeError:
        return rc, None, err or out


def fails_of(doc, cid=None):
    if doc is None:
        return []
    res = [r for s in doc["sets"] for r in s["results"] if r["sev"] == "FAIL"]
    return [r for r in res if cid is None or r["cid"] == cid]


def vets_of(doc, cid):
    return [r for s in doc["sets"] for r in s["results"] if r["cid"] == cid]


# --------------------------------------------------------------------------
# Validator cases
# --------------------------------------------------------------------------
def test_validator(tmp):
    print("== gguf_validate.py ==")
    # 1. valid split set (dir mode + file mode)
    d = os.path.join(tmp, "valid")
    os.makedirs(d)
    p1, p2, _ = build_valid_set(d)
    rc, doc, _ = val_json(d)
    check("valid split set: exit 0", rc == 0, f"rc={rc}")
    check("valid split set: no FAILs", doc and not fails_of(doc))
    c11 = vets_of(doc, "C11") if doc else []
    check("valid split set: PLE isolation PASS",
          any(r["sev"] == "PASS" and "isolated" in r["msg"] for r in c11))
    c4 = vets_of(doc, "C4") if doc else []
    check("valid split set: split set complete PASS",
          any(r["sev"] == "PASS" and "complete" in r["msg"] for r in c4))
    rc2, _, _ = run([VALIDATE, p1, "--json"])
    check("valid split set via part-1 file arg: exit 0 (sibling discovery)", rc2 == 0)

    # 2. valid single-file artifact (no split KV)
    d2 = os.path.join(tmp, "single")
    os.makedirs(d2)
    sp = os.path.join(d2, "single.gguf")
    write_gguf(sp, MODEL_KV, BODY_TENSORS + PLE_TENSOR)
    rc, doc, _ = val_json(sp)
    check("single-file artifact: exit 0", rc == 0, f"rc={rc}")
    check("single-file artifact: no split.* keys -> INFO not FAIL",
          doc and any(r["sev"] == "INFO" and "single-file" in r["msg"] for r in vets_of(doc, "C3")))

    # 3. corrupted split.count KV type (u32 instead of u16)
    d3 = os.path.join(tmp, "bad_splitcount_type")
    os.makedirs(d3)
    p1 = os.path.join(d3, "fix-00001-of-00002.gguf")
    p2 = os.path.join(d3, "fix-00002-of-00002.gguf")
    write_gguf(p1, MODEL_KV + split_kv(0, 2, 4, count_type=4), BODY_TENSORS)
    write_gguf(p2, split_kv(1, 2, 4), PLE_TENSOR)
    rc, doc, _ = val_json(d3)
    check("split.count wrong type (u32): exit 1", rc == 1, f"rc={rc}")
    c3 = [r for r in fails_of(doc, "C3")]
    check("split.count wrong type: FAIL cites type + expected UINT16",
          any("split.count" in r["msg"] and "UINT16" in r["msg"] for r in c3),
          c3[0]["msg"] if c3 else "no C3 fail")

    # 4. wrong split.tensors.count
    d4 = os.path.join(tmp, "bad_tensorcount")
    os.makedirs(d4)
    write_gguf(os.path.join(d4, "fix-00001-of-00002.gguf"), MODEL_KV + split_kv(0, 2, 5),
               BODY_TENSORS)
    write_gguf(os.path.join(d4, "fix-00002-of-00002.gguf"), split_kv(1, 2, 5), PLE_TENSOR)
    rc, doc, _ = val_json(d4)
    check("split.tensors.count off-by-one: exit 1", rc == 1, f"rc={rc}")
    check("split.tensors.count off-by-one: C5 FAIL", bool(fails_of(doc, "C5")))

    # 5. PLE tensor missing from part-2 (renamed -> not PLE-only, set has no PLE)
    d5 = os.path.join(tmp, "ple_missing")
    os.makedirs(d5)
    write_gguf(os.path.join(d5, "fix-00001-of-00002.gguf"), MODEL_KV + split_kv(0, 2, 4),
               BODY_TENSORS)
    write_gguf(os.path.join(d5, "fix-00002-of-00002.gguf"), split_kv(1, 2, 4),
               [("per_layer_token_embd.weightX", F32, [8, 8])])
    rc, doc, _ = val_json(d5)
    check("PLE missing from set: exit 1", rc == 1, f"rc={rc}")
    check("PLE missing: C11 FAIL (required PLE absent)",
          any("NO per_layer_token_embd" in r["msg"] for r in fails_of(doc, "C11")))

    # 6. PLE tensor duplicated across parts (declared total updated so C5 passes)
    d6 = os.path.join(tmp, "ple_dup")
    os.makedirs(d6)
    write_gguf(os.path.join(d6, "fix-00001-of-00002.gguf"), MODEL_KV + split_kv(0, 2, 5),
               BODY_TENSORS + PLE_TENSOR)
    write_gguf(os.path.join(d6, "fix-00002-of-00002.gguf"), split_kv(1, 2, 5), PLE_TENSOR)
    rc, doc, _ = val_json(d6)
    check("PLE duplicated across parts: exit 1", rc == 1, f"rc={rc}")
    check("PLE duplicated: C11 FAIL (duplicated)",
          any("duplicated" in r["msg"] for r in fails_of(doc, "C11")))
    check("PLE duplicated: C10 FAIL (cross-part duplicate name)", bool(fails_of(doc, "C10")))

    # 7. non-monotonic offsets (swap first two tensor offsets in part-1 header)
    d7 = os.path.join(tmp, "bad_offsets")
    os.makedirs(d7)
    p1 = os.path.join(d7, "fix-00001-of-00002.gguf")
    write_gguf(p1, MODEL_KV + split_kv(0, 2, 4), BODY_TENSORS)
    write_gguf(os.path.join(d7, "fix-00002-of-00002.gguf"), split_kv(1, 2, 4), PLE_TENSOR)
    # rewrite offsets: walk header, swap the off fields of T0/T1 in tensor-info
    SKIP_SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip_kv_value(f, t):
        if t == 8:
            (sl,) = struct.unpack("<Q", f.read(8))
            f.read(sl)
        elif t == 9:
            (et,) = struct.unpack("<I", f.read(4))
            (n,) = struct.unpack("<Q", f.read(8))
            for _ in range(n):
                skip_kv_value(f, et)
        else:
            f.read(SKIP_SZ[t])

    with open(p1, "r+b") as f:
        f.seek(8)
        _nt, nv_ = struct.unpack("<QQ", f.read(16))
        f.seek(24)
        for _ in range(nv_):
            (klen,) = struct.unpack("<Q", f.read(8))
            f.read(klen)
            (t,) = struct.unpack("<I", f.read(4))
            skip_kv_value(f, t)
        offs_pos = []
        for _ in range(2):
            (nlen,) = struct.unpack("<Q", f.read(8))
            f.read(nlen)
            (nd,) = struct.unpack("<I", f.read(4))
            f.read(8 * nd + 4)
            offs_pos.append(f.tell())
            f.read(8)
        f.seek(offs_pos[0])
        o0 = f.read(8)
        f.seek(offs_pos[1])
        o1 = f.read(8)
        f.seek(offs_pos[0])
        f.write(o1)
        f.seek(offs_pos[1])
        f.write(o0)
    rc, doc, _ = val_json(d7)
    check("non-monotonic offsets: exit 1", rc == 1, f"rc={rc}")
    check("non-monotonic offsets: C6 FAIL", bool(fails_of(doc, "C6")))

    # 8. truncated data section (last tensor overruns EOF)
    d8 = os.path.join(tmp, "truncated")
    os.makedirs(d8)
    p1 = os.path.join(d8, "fix-00001-of-00002.gguf")
    write_gguf(p1, MODEL_KV + split_kv(0, 2, 4), BODY_TENSORS)
    write_gguf(os.path.join(d8, "fix-00002-of-00002.gguf"), split_kv(1, 2, 4), PLE_TENSOR)
    os.truncate(p1, os.path.getsize(p1) - 64)
    rc, doc, _ = val_json(d8)
    check("truncated data section: exit 1", rc == 1, f"rc={rc}")
    check("truncated data section: C8 FAIL", bool(fails_of(doc, "C8")))

    # 9. split.count>1 but sibling missing (lone part-1)
    d9 = os.path.join(tmp, "lone_part")
    os.makedirs(d9)
    write_gguf(os.path.join(d9, "fix-00001-of-00002.gguf"), MODEL_KV + split_kv(0, 2, 4),
               BODY_TENSORS)
    rc, doc, _ = val_json(os.path.join(d9, "fix-00001-of-00002.gguf"))
    check("lone part-1 (siblings missing): exit 1", rc == 1, f"rc={rc}")
    check("lone part-1: C4/C5 FAIL", bool(fails_of(doc, "C4")) or bool(fails_of(doc, "C5")))


# --------------------------------------------------------------------------
# Vetter cases
# --------------------------------------------------------------------------
def write_synth_rates(path):
    cols = ["role", "group", "ops", "types", "calls", "calls_per_tok", "call_med_us",
            "call_mean_us", "call_p95_us", "call_min_us", "call_max_us", "mean_ms_tok",
            "tok_med_ms", "tok_p95_ms", "pct_of_device", "mib_tok", "gb_s"]
    rows = [
        ["blk.*.ple_conv1d.weight", "ple", "MUL_MAT", "bf16", 129, 1.0, 640977, 733622,
         1202325, 313887, 2903177, 739.35, 640.977, 1202.3, 78.99, "", ""],
        ["blk.*.ple_conv1d.weight", "ple", "MUL_MAT", "f16", 129, 1.0, 484, 3860, 968,
         239, 428097, 3.89, 0.484, 0.968, 1.76, "", ""],
        ["blk.*.ffn_gate_exps.weight", "experts(iq3/2)", "MUL_MAT_ID", "iq2_xxs,iq2_xs",
         5160, 40.3, 140, 227, 342, 66, 269174, 9.15, 6.669, 10.95, 4.14, "", ""],
        ["blk.*.attn_qkv_gate.weight", "qkv_gate", "MUL_MAT", "q4_K", 3870, 30.2, 135,
         175, 278, 102, 9876, 5.30, 4.532, 6.86, 2.39, 420, 83.1],
        ["blk.*.ffn_gate_inp.weight", "router", "MUL_MAT", "f32", 5160, 40.3, 334, 411,
         680, 90, 196589, 16.57, 15.05, 21.3, 7.49, "", ""],
        ["blk.*.ssm_beta_alpha.weight", "ssm_beta_alpha", "MUL_MAT", "bf16", 3870, 30.2,
         91, 1160, 204, 40, 4040223, 35.07, 3.16, 5.92, 3.75, 4.9, 0.15],
    ]
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)


def vet_json(path, extra):
    rc, out, err = run([VET, path, "--json"] + extra)
    try:
        return rc, json.loads(out), err
    except json.JSONDecodeError:
        return rc, None, err or out


def group_verdict(doc, pattern, type_name):
    for g in (doc or {}).get("groups", []):
        if g["pattern"] == pattern and g["type"].upper() == type_name.upper():
            return g
    return None


def test_vetter(tmp):
    print("== vet_dispatch_coverage.py ==")
    d = os.path.join(tmp, "vet")
    os.makedirs(d)
    rates = os.path.join(d, "agg_SYNTH.csv")
    write_synth_rates(rates)
    # synthetic role-coverage GGUF (single file)
    model = os.path.join(d, "vetfix.gguf")
    tensors = [
        ("token_embd.weight", F32, [8, 8]),
        (PLE, IQ4_NL, [64, 1000]),          # gather role, 36000 B
        ("blk.1.ple_conv1d.weight", BF16, [4, 8192]),   # GAP class
        ("blk.2.ple_conv1d.weight", F16, [4, 8192]),    # FAST twin
        ("blk.3.ffn_gate_exps.weight", IQ2_XXS, [64, 32, 16]),  # mul_mat_id
        ("blk.4.attn_qkv_gate.weight", Q4_K, [64, 128]),
        ("blk.5.ffn_gate_inp.weight", F32, [64, 16]),   # router latency-bound
        ("blk.6.ssm_beta_alpha.weight", BF16, [64, 16]),  # spike-tail risk
        ("blk.7.hc_attn_up.weight", Q4_K, [256, 64]),   # DMMV latency-bound
        ("blk.8.ple_value.weight", BF16, [2048, 2048]),  # bf16-fine control (8 MiB)
        ("blk.9.zz_unmeasured.weight", F32, [8, 8]),     # no rule, no row
    ]
    write_gguf(model, [_kv_str("general.architecture", b"qwen4exp")], tensors)
    rc, doc, err = vet_json(model, ["--rates", rates])
    if not check("vetter runs on synthetic GGUF + synthetic rates", rc == 0 and doc is not None,
                 (err or "")[:200]):
        return
    exp = [
        ("blk.N.ple_conv1d.weight", "BF16", "GAP", "ple_conv1d_bf16_tinyk_gemv_GAP"),
        ("blk.N.ple_conv1d.weight", "F16", "FAST", "ple_conv1d_f16_FAST"),
        ("blk.N.ffn_gate_exps.weight", "IQ2_XXS", "FAST-VERIFIED",
         "experts_iq_mul_mat_id_FAST_VERIFIED"),
        ("blk.N.attn_qkv_gate.weight", "Q4_K", "FAST", "qkv_gate_q4_k_FAST"),
        ("blk.N.ffn_gate_inp.weight", "F32", "LATENCY-BOUND", "router_f32_LATENCY_BOUND"),
        ("blk.N.ssm_beta_alpha.weight", "BF16", "GAP-RISK", "ssm_beta_alpha_bf16_GAP_RISK"),
        ("blk.N.hc_attn_up.weight", "Q4_K", "LATENCY-BOUND", "hc_up_q4_k_dmmv_LATENCY_BOUND"),
        ("blk.N.ple_value.weight", "BF16", "FAST", "ple_value_bf16_FAST"),
        ("blk.N.zz_unmeasured.weight", "F32", "UNMEASURED", None),
        (PLE, "IQ4_NL", "FAST", "gather_iq4_HOST_SIDE_FAST"),
    ]
    for pattern, tname, verdict, rule_id in exp:
        g = group_verdict(doc, pattern, tname)
        ok = g is not None and g["verdict"] == verdict and \
            (rule_id is None or g["rule_id"] == rule_id)
        check(f"verdict {pattern} [{tname}] == {verdict}", ok,
              f"got {g['verdict'] if g else 'MISSING'}/{g.get('rule_id') if g else ''}")
    g = group_verdict(doc, "blk.N.ple_conv1d.weight", "BF16")
    check("GAP row cites measured CSV cross-reference", g and len(g["measured"]) >= 1
          and g["measured"][0]["src"] == "agg_SYNTH.csv")
    g = group_verdict(doc, "blk.N.zz_unmeasured.weight", "F32")
    check("UNMEASURED is first-class (no invented rate; explains absence)",
          g and g["measured"] == [] and any("does not invent" in n or "no production-kernel" in n
                                            for n in g["notes"]))
    g = group_verdict(doc, PLE, "IQ4_NL")
    check("PLE gather annotated (GET_ROWS / lazy CPU_Mapped)",
          g and any("GET_ROWS" in n for n in g["notes"]))
    check("gate status BLOCK when a GAP is present", doc.get("gate_status") == "BLOCK",
          str(doc.get("gate_status")))
    check("verdict counts present", set(doc.get("verdict_counts", {})) >=
          {"FAST", "FAST-VERIFIED", "LATENCY-BOUND", "GAP-RISK", "GAP", "UNMEASURED"})

    # markdown report renders
    md_path = os.path.join(d, "report.md")
    rc, out, err = run([VET, model, "--rates", rates, "--out", md_path])
    md = open(md_path).read() if os.path.exists(md_path) else ""
    check("markdown report written + has rate-matrix table + provenance",
          rc == 0 and "## Role-class rate matrix" in md and "GAP" in md
          and "serialized-drain" in md)

    # rules are DATA: --rules override flips the UNMEASURED row
    rpath = os.path.join(d, "rules.json")
    with open(rpath, "w") as f:
        json.dump([{"id": "custom_zz", "match": {"name": r"zz_unmeasured", "types": ["F32"]},
                    "verdict": "FAST", "evidence": "synthetic override",
                    "source": "test"}], f)
    rc, doc2, err = vet_json(model, ["--rates", rates, "--rules", rpath])
    g2 = group_verdict(doc2, "blk.N.zz_unmeasured.weight", "F32")
    check("--rules override promotes UNMEASURED row (rules are data, not code)",
          rc == 0 and g2 and g2["verdict"] == "FAST" and g2["rule_id"] == "custom_zz",
          err[:200] if err else "")

    # validator also passes the vetting fixture (cross-tool consistency)
    rc, vdoc, _ = val_json(model)
    check("vetting fixture is loader-contract valid too", rc == 0 and vdoc
          and not fails_of(vdoc))


def main():
    tmp = tempfile.mkdtemp(prefix="converter-vetting-tests-")
    print(f"fixtures in {tmp}")
    try:
        test_validator(tmp)
        test_vetter(tmp)
    finally:
        pass  # keep fixtures for inspection
    print(f"\nRESULT: {_n_pass} passed, {_n_fail} failed")
    return 1 if _n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
