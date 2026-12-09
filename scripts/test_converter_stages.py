#!/usr/bin/env python3
"""test_converter_stages.py — real-execution fixture tests for the Phase 2
converter pipeline stages S1/S2/S3 (+ S4 dry-run on emitted fixtures),
extending the scripts/test_converter_vetting.py pattern (generated fixtures,
actual CLI subprocess runs, no mocks).

Run: python3 scripts/test_converter_stages.py [-v]
Exit: 0 = all pass, 1 = >=1 fail.

Coverage:
  S1  mapping validation vs the committed UD ground truth (real data, real CLI)
      + prediction unit checks on the real shard-header dump
      + silent-drop detection (removed HF tensor -> FAIL)
      + unknown-tensor detection (added HF tensor -> FAIL)
      + KV completeness classification (70 UD keys, zero unclassified)
  S2  selection layer: parity + fallback modes, type-file parseability against
      the pin-stamped type table, coverage guard, rule-table verdict queries,
      GAP enforcement (synthetic BF16 ple_conv1d matrix -> exit 1)
  S3  split emitter pair + single modes on synthetic body/PLE GGUFs
  S4  BOTH gates (gguf_validate + vet_dispatch_coverage) run on the S3-emitted
      fixture sets — the dry-run the converter pipeline gets before Phase B
"""
import json
import os
import re
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "converter")
sys.path.insert(0, HERE)

S1 = os.path.join(HERE, "convert_s1_validate.py")
S2 = os.path.join(HERE, "convert_s2_select.py")
S3 = os.path.join(HERE, "emit_split_gguf.py")
VALIDATE = os.path.join(HERE, "gguf_validate.py")
VET = os.path.join(HERE, "vet_dispatch_coverage.py")

with open(os.path.join(HERE, "data", "ggml_type_sizes.json")) as f:
    TYPETAB = {int(k): v for k, v in json.load(f)["types"].items()}
TYPE_NAMES = {te["gguf_name"]: tid for tid, te in TYPETAB.items()}

F32, F16, BF16, Q4_K, Q8_0, IQ2_XXS, IQ4_NL = 0, 1, 30, 12, 8, 16, 20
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


def run(args, timeout=300):
    r = subprocess.run([sys.executable] + args, capture_output=True, text=True,
                       timeout=timeout)
    return r.returncode, r.stdout, r.stderr


# --------------------------------------------------------------------------
# fixture GGUF writer (same byte-layout contract as test_converter_vetting.py)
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
    nt, nv = len(tensors), len(kv_entries)
    infos = []
    for name, tid, dims in tensors:
        nb = name.encode()
        info = struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims))
        info += struct.pack("<" + "Q" * len(dims), *dims)
        info += struct.pack("<I", tid)
        info += struct.pack("<Q", 0)
        infos.append(bytearray(info))
    info_len = sum(len(x) for x in infos)
    info_end = 24 + sum(len(k) for k in kv_entries) + info_len
    data_start = _align32(info_end)
    off = 0
    offsets = []
    for name, tid, dims in tensors:
        offsets.append(off)
        off = _align32(off + _tensor_size(tid, dims))
    for i, (name, tid, dims) in enumerate(tensors):
        nb = name.encode()
        pos = 8 + len(nb) + 4 + 8 * len(dims) + 4
        struct.pack_into("<Q", infos[i], pos, offsets[i])
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<I", version) + struct.pack("<QQ", nt, nv))
        for k in kv_entries:
            f.write(k)
        f.write(b"".join(bytes(x) for x in infos))
        f.write(b"\0" * (data_start - info_end))
        for (name, tid, dims), o in zip(tensors, offsets):
            f.write(b"\xaa" * _tensor_size(tid, dims))
    return path


MODEL_KV = [_kv_str("general.architecture", b"qwen4exp"),
            _kv_str("general.name", b"Fixture-1B"),
            _kv_array_i32("qwen4exp.ple.layers", [1])]

BODY_TENSORS = [("token_embd.weight", F32, [8, 8]),
                ("blk.0.ffn_gate_exps.weight", IQ2_XXS, [32, 32, 16]),
                ("blk.0.attn_q.weight", Q4_K, [64, 64]),
                ("blk.1.ple_conv1d.weight", F16, [4, 8])]
PLE_TENSOR = [(PLE, IQ4_NL, [256, 256])]


# --------------------------------------------------------------------------
# S1 tests
# --------------------------------------------------------------------------
def test_s1(tmp):
    print("== S1: convert_s1_validate.py ==")
    # 1. real-data validation vs UD ground truth (the Phase A deliverable run)
    rc, out, err = run([S1, "--json"])
    try:
        doc = json.loads(out)
    except json.JSONDecodeError:
        doc = None
        print("   stderr:", err[:300])
    ok = check("S1 real-data validation vs UD: exit 0", rc == 0, f"rc={rc}")
    if ok and doc:
        tc = doc["target_comparison"]
        check("S1: 912/912 UD tensors matched", tc["matched"] == 912 == tc["target_total"],
              f"matched={tc['matched']}")
        check("S1: 1466/1466 HF tensors accounted",
              doc["accounting"]["hf_accounted"] == doc["hf_tensors"] == 1466)
        check("S1: zero unaccounted / unsourced / extra / elem-mismatch",
              not doc["accounting"]["unaccounted"] and not tc["target_unsourced"]
              and not tc["predicted_not_in_target"] and not tc["element_mismatches"])
        check("S1: verdict VALID", doc["verdict"] == "VALID")
        kv = doc["kv_completeness"]
        check("S1: UD 70-key KV fully classified (61 converter + 3 split + 6 quantize-tool)",
              kv == {"converter": 61, "split": 3, "quantize-tool": 6, "unclassified": 0}, str(kv))
        check("S1: vision exclusion = 333", doc["accounting"]["excluded"].get(
            "vision-tower (base.py filter_tensors; decision #3 deferral)") == 333)

    # 2. prediction unit checks on the real shard-header dump
    import convert_s1_validate as s1mod
    sh = json.load(open(s1mod.DEF_SHARD_HEADERS))
    mp = json.load(open(s1mod.DEF_MAPPING))
    cfg = json.load(open(s1mod.DEF_CONFIG))
    ud = json.load(open(s1mod.DEF_UD))
    v = s1mod.S1Validator(sh, mp, cfg, ud).run()
    v.apply_merges()
    outs = v.outputs
    spot = {
        "blk.3.attn_q.weight": None,           # full-attention layer 3
        "blk.0.ffn_gate_exps.weight": None,    # expert split (empirical form)
        "blk.0.ffn_up_exps.weight": None,
        "blk.0.attn_qkv_gate.weight": None,    # linear-layer merge
        "blk.0.ssm_beta_alpha.weight": None,   # linear-layer merge
        "blk.0.hc_attn_down_inject.weight": None,
        "blk.40.hc_attn_down_inject.weight": None,   # MTP block merge
        "blk.40.nextn.eh_proj.weight": None,   # MTP fc concat
        "blk.3.indexer.q_proj.weight": None,   # indexer split
        "blk.3.indexer.k_proj.weight": None,
        "blk.0.ssm_a": None,                   # A_log bare name
        "blk.0.ssm_dt.bias": None,             # dt_bias rename + .bias suffix
        "blk.0.ssm_conv1d.weight": None,       # conv1d squeeze
        "token_embd.weight": None,
        "output.weight": None,
        PLE: None,                             # 128-shard concat
    }
    missing = [k for k in spot if k not in outs]
    check("S1 prediction: all spot-role names predicted", not missing, f"missing={missing}")
    if PLE in outs:
        ple_elems = outs[PLE]["elems"]
        check("S1 prediction: PLE table element count == UD [128,160003584]",
              ple_elems == 128 * 160003584, f"elems={ple_elems}")
    if "blk.3.indexer.q_proj.weight" in outs and "blk.3.indexer.k_proj.weight" in outs:
        q = outs["blk.3.indexer.q_proj.weight"]["elems"]
        k = outs["blk.3.indexer.k_proj.weight"]["elems"]
        check("S1 prediction: indexer qk split 512/128 rows of [640,2048]",
              q == 512 * 2048 and k == 128 * 2048, f"q={q} k={k}")
    if "blk.0.ffn_gate_exps.weight" in outs:
        g = outs["blk.0.ffn_gate_exps.weight"]["elems"]
        u = outs["blk.0.ffn_up_exps.weight"]["elems"]
        check("S1 prediction: expert gate/up split halves equal",
              g == u == 256 * 1024 * 2048 // 2, f"g={g} u={u}")

    # 3. silent-drop detection: remove one mapped HF tensor -> target unsourced
    drop_name = "model.language_model.layers.3.self_attn.q_proj.weight"
    sh2 = json.loads(json.dumps(sh))
    assert drop_name in sh2["tensors"]
    del sh2["tensors"][drop_name]
    p = os.path.join(tmp, "shard_headers_drop.json")
    json.dump(sh2, open(p, "w"))
    rc, out, err = run([S1, "--shard-headers", p, "--json"])
    try:
        doc2 = json.loads(out)
    except json.JSONDecodeError:
        doc2 = None
    check("S1 drop detection: removed HF tensor -> exit 1", rc == 1, f"rc={rc}")
    check("S1 drop detection: blk.3.attn_q.weight reported unsourced",
          doc2 and "blk.3.attn_q.weight" in doc2["target_comparison"]["target_unsourced"])

    # 4. unknown-tensor detection: add a bogus HF tensor -> unaccounted FAIL
    sh3 = json.loads(json.dumps(sh))
    sh3["tensors"]["model.language_model.layers.0.bogus_proj.weight"] = \
        {"dtype": "BF16", "shape": [8, 8], "shard": "x", "data_offsets": [0, 8]}
    p3 = os.path.join(tmp, "shard_headers_bogus.json")
    json.dump(sh3, open(p3, "w"))
    rc, out, err = run([S1, "--shard-headers", p3, "--json"])
    try:
        doc3 = json.loads(out)
    except json.JSONDecodeError:
        doc3 = None
    check("S1 unknown detection: bogus HF tensor -> exit 1", rc == 1, f"rc={rc}")
    check("S1 unknown detection: bogus tensor in unaccounted list",
          doc3 and any(u["name"].endswith("bogus_proj.weight")
                       for u in doc3["accounting"]["unaccounted"]))


# --------------------------------------------------------------------------
# S2 tests
# --------------------------------------------------------------------------
def test_s2(tmp):
    print("== S2: convert_s2_select.py ==")
    # parity mode on the UD matrix (real data)
    t1 = os.path.join(tmp, "types_parity.txt")
    m1 = os.path.join(tmp, "manifest_parity.json")
    rc, out, err = run([S2, "--imatrix-mode", "parity", "--out-types", t1,
                        "--out-manifest", m1])
    check("S2 parity: exit 0 (SELECTED)", rc == 0, err[:200])
    man = json.load(open(m1)) if os.path.exists(m1) else {}
    check("S2 parity: verdict SELECTED", man.get("verdict") == "SELECTED")
    # type file parseability: regex compiles + type exists in the pin-stamped table
    lines = [l for l in open(t1).read().splitlines() if l.strip()] if os.path.exists(t1) else []
    bad = []
    for l in lines:
        rx, _, ty = l.rpartition("=")
        try:
            re.compile(rx)
        except re.error as e:
            bad.append((l, f"regex: {e}"))
        if ty.upper() not in TYPE_NAMES:
            bad.append((l, "unknown type"))
    check("S2 parity: every type-file line is a valid anchored regex + known type",
          not bad, str(bad[:3]))
    check("S2 parity: 31 quantizable roles covered, 0 uncovered",
          man.get("coverage", {}).get("quantizable_roles") == 31
          and not man.get("coverage", {}).get("uncovered"))
    vc = man.get("verdict_counts", {})
    check("S2 parity: experts FAST-VERIFIED via rule table",
          vc.get("FAST-VERIFIED", 0) == 3, str(vc))
    check("S2 parity: 3 roles require imatrix (experts gate/up/down)",
          man.get("roles_with_imatrix_requirement") == 3)
    check("S2 parity: no GAP/GAP-RISK selected (gate not blocking)", not man.get("gaps"))
    exp = [r for r in man.get("roles", []) if r["pattern"] == "blk.N.ffn_gate_exps.weight"]
    check("S2 parity: expert role records the UD per-block mix honestly",
          exp and exp[0]["ud_mix"] != {} and len(exp[0]["ud_mix"]) > 1,
          str(exp[0]["ud_mix"]) if exp else "missing")
    check("S2 parity: ple_conv1d selected F16 (never bf16 — GAP rule class)",
          any(r["pattern"] == "blk.N.ple_conv1d.weight" and r["selected_type"] == "F16"
              and r["verdict"] == "FAST" for r in man.get("roles", [])))

    # fallback mode: experts -> Q2_K, no imatrix requirement
    t2 = os.path.join(tmp, "types_fb.txt")
    m2 = os.path.join(tmp, "manifest_fb.json")
    rc, out, err = run([S2, "--imatrix-mode", "fallback", "--out-types", t2,
                        "--out-manifest", m2])
    man2 = json.load(open(m2)) if os.path.exists(m2) else {}
    check("S2 fallback: exit 0", rc == 0, err[:200])
    check("S2 fallback: zero imatrix-required roles",
          man2.get("roles_with_imatrix_requirement") == 0)
    check("S2 fallback: expert roles -> Q2_K",
          all(r["selected_type"] == "Q2_K" for r in man2.get("roles", [])
              if "exps.weight" in r["pattern"] and "shexp" not in r["pattern"]))

    # GAP enforcement: synthetic matrix whose ple_conv1d dominant is BF16
    synth = {"part1": {"tensors": [
        {"name": "blk.1.ple_conv1d.weight", "dims": [4, 8192], "type": BF16},
        {"name": "blk.1.attn_q.weight", "dims": [64, 64], "type": Q4_K},
    ]}, "part2": {"tensors": []}}
    p = os.path.join(tmp, "matrix_gap.json")
    json.dump(synth, open(p, "w"))
    rc, out, err = run([S2, "--matrix-src", p, "--imatrix-mode", "parity",
                        "--out-types", os.path.join(tmp, "types_gap.txt"),
                        "--out-manifest", os.path.join(tmp, "manifest_gap.json")])
    check("S2 GAP enforcement: bf16 ple_conv1d selection -> exit 1", rc == 1, f"rc={rc}")
    mg = json.load(open(os.path.join(tmp, "manifest_gap.json"))) \
        if os.path.exists(os.path.join(tmp, "manifest_gap.json")) else {}
    check("S2 GAP enforcement: GAP recorded in manifest.gaps",
          any(g["pattern"] == "blk.N.ple_conv1d.weight" and g["verdict"] == "GAP"
              for g in mg.get("gaps", [])))
    rc2, _, _ = run([S2, "--matrix-src", p, "--imatrix-mode", "parity", "--allow-gap",
                     "--out-types", os.path.join(tmp, "types_gap2.txt"),
                     "--out-manifest", os.path.join(tmp, "manifest_gap2.json")])
    check("S2 GAP enforcement: --allow-gap downgrades to record-only (exit 0)", rc2 == 0,
          f"rc={rc2}")


# --------------------------------------------------------------------------
# S3 tests (+ S4 dry-run on the emitted fixtures)
# --------------------------------------------------------------------------
def _read_split_kv(path):
    with open(path, "rb") as f:
        f.seek(8)
        nt, nv = struct.unpack("<QQ", f.read(16))
        kv = {}
        for _ in range(nv):
            (kl,) = struct.unpack("<Q", f.read(8))
            k = f.read(kl).decode()
            (t,) = struct.unpack("<I", f.read(4))
            if t == 2:
                kv[k] = (t, struct.unpack("<H", f.read(2))[0])
            elif t == 5:
                kv[k] = (t, struct.unpack("<i", f.read(4))[0])
            elif t == 8:
                (sl,) = struct.unpack("<Q", f.read(8))
                f.read(sl)
            elif t == 9:
                (et,) = struct.unpack("<I", f.read(4))
                (n,) = struct.unpack("<Q", f.read(8))
                for _ in range(n):
                    if et == 8:
                        (sl,) = struct.unpack("<Q", f.read(8))
                        f.read(sl)
                    else:
                        f.read(struct.calcsize("<" + {0: "B", 1: "b", 2: "H", 3: "h",
                                                      4: "I", 5: "i", 6: "f", 7: "?",
                                                      10: "Q", 11: "q", 12: "d"}[et]))
            else:
                f.read(struct.calcsize("<" + {0: "B", 1: "b", 2: "H", 3: "h", 4: "I",
                                              5: "i", 6: "f", 7: "?", 10: "Q", 11: "q",
                                              12: "d"}[t]))
    return nt, nv, kv


def test_s3(tmp):
    print("== S3: emit_split_gguf.py (+ S4 dry-run on emitted fixtures) ==")
    # pair mode: synthetic body (--no-ple form) + PLE-only file
    d = os.path.join(tmp, "s3pair")
    os.makedirs(d)
    body = os.path.join(d, "body.gguf")
    ple = os.path.join(d, "ple.gguf")
    write_gguf(body, MODEL_KV, BODY_TENSORS)
    write_gguf(ple, [_kv_str("general.architecture", b"qwen4exp")], PLE_TENSOR)
    outd = os.path.join(d, "out")
    rc, out, err = run([S3, "--body", body, "--ple", ple, "--prefix", "fix",
                        "--outdir", outd, "--verify"])
    check("S3 pair mode: exit 0 (incl. built-in --verify)", rc == 0, err[-300:])
    p1 = os.path.join(outd, "fix-00001-of-00002.gguf")
    p2 = os.path.join(outd, "fix-00002-of-00002.gguf")
    if check("S3 pair mode: both parts exist", os.path.exists(p1) and os.path.exists(p2)):
        nt1, nv1, kv1 = _read_split_kv(p1)
        nt2, nv2, kv2 = _read_split_kv(p2)
        check("S3: split KV exact types (split.no u16, split.count u16, tensors.count i32)",
              kv1.get("split.no", (0,))[0] == 2 and kv1.get("split.count", (0,))[0] == 2
              and kv1.get("split.tensors.count", (0,))[0] == 5)
        check("S3: split.no values 0/1 + count 2 + tensors.count == body+ple total",
              kv1["split.no"][1] == 0 and kv2["split.no"][1] == 1
              and kv1["split.count"][1] == 2
              and kv1["split.tensors.count"][1] == nt1 + nt2 == 5,
              f"nt1={nt1} nt2={nt2}")
        # part-2 KV = exactly the 3 split keys (UD part-2 mirror)
        check("S3: part-2 carries exactly 3 KV keys (split-only, UD mirror)", nv2 == 3)
        # structural parse of both parts
        import gguf_validate as gv
        for pth, exp_nt in ((p1, nt1), (p2, 1)):
            parsed = gv.parse_gguf(pth)
            offs = [t["off"] for t in parsed["tensors"]]
            check(f"S3: {os.path.basename(pth)} T0.off==0 + monotonic + nt matches",
                  parsed["tensor_count"] == exp_nt and offs[0] == 0 and offs == sorted(offs))
        # PLE isolation: part-2 holds exactly the PLE tensor
        parsed2 = gv.parse_gguf(p2)
        check("S3: part-2 is PLE-only (is_ple_only eligible)",
              [t["name"] for t in parsed2["tensors"]] == [PLE])

    # S4 dry-run: BOTH gates on the emitted set (real CLI runs)
    rc_v, out_v, err_v = run([VALIDATE, outd, "--json"])
    check("S4 dry-run: gguf_validate exit 0 on S3-emitted pair set", rc_v == 0, err_v[-200:])
    if rc_v == 0:
        doc = json.loads(out_v)
        check("S4 dry-run: validator summary valid", doc["summary"]["valid"]
              and doc["summary"]["fail"] == 0, str(doc["summary"]))
    rc_g, out_g, err_g = run([VET, outd, "--json"])
    check("S4 dry-run: vet_dispatch_coverage runs on S3-emitted set", rc_g == 0, err_g[-200:])
    if rc_g == 0:
        gdoc = json.loads(out_g)
        check("S4 dry-run: vetting gate not BLOCK on the fixture",
              gdoc.get("gate_status") in ("PASS", "PASS-CONDITIONAL", "REVIEW"),
              str(gdoc.get("gate_status")))

    # single mode (val_split_ple generalization): PLE in-file -> split
    d2 = os.path.join(tmp, "s3single")
    os.makedirs(d2)
    single = os.path.join(d2, "single.gguf")
    write_gguf(single, MODEL_KV, BODY_TENSORS + PLE_TENSOR)
    outd2 = os.path.join(d2, "out")
    rc, out, err = run([S3, "--src", single, "--prefix", "sfix", "--outdir", outd2,
                        "--verify"])
    check("S3 single mode: exit 0 (incl. built-in --verify)", rc == 0, err[-300:])
    sp1 = os.path.join(outd2, "sfix-00001-of-00002.gguf")
    sp2 = os.path.join(outd2, "sfix-00002-of-00002.gguf")
    if check("S3 single mode: both parts exist", os.path.exists(sp1) and os.path.exists(sp2)):
        nt1, _, kv1 = _read_split_kv(sp1)
        _, _, kv2 = _read_split_kv(sp2)
        check("S3 single mode: tensors.count == source total, part-2 PLE-only",
              kv1["split.tensors.count"][1] == 5 and kv2["split.no"][1] == 1)
        import gguf_validate as gv
        check("S3 single mode: part-2 is PLE-only",
              [t["name"] for t in gv.parse_gguf(sp2)["tensors"]] == [PLE])


def main():
    tmp = tempfile.mkdtemp(prefix="converter-stages-tests-")
    print(f"fixtures in {tmp}")
    test_s1(tmp)
    test_s2(tmp)
    test_s3(tmp)
    print(f"\nRESULT: {_n_pass} passed, {_n_fail} failed")
    return 1 if _n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
