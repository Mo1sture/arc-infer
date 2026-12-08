#!/usr/bin/env python3
"""gguf_validate.py — validate GGUF artifacts (single-file or split set) against
the llama.cpp loader contract. Phase 2 converter gate #1 (docs/CONVERTER.md).

The loader contract encoded here was verified against the PINNED tree on host
gpu-host (~/llama.cpp_mainline, pin b12992-1-g0570c9701, 2026-12-04):
  - src/llama-model-loader.cpp:601-610  split.count read as uint16_t (type-checked);
                                         the file passed to the loader must carry
                                         split.no == 0 ("model must be loaded with
                                         the first split")
  - :614-635  siblings enumerated from the <prefix>-NNNNN-of-NNNNN filename pattern
              using split.count; given-path count must equal split.count
  - :645-648  is_ple_only == exactly one tensor named "per_layer_token_embd.weight"
              (PLE-only shards get shard-order flexibility; extras override)
  - :687-696  every backbone split must carry split.no, type-checked GGUF_TYPE_UINT16,
              value == its filename position (mismatch throws)
  - :720-731  duplicate tensor names across the loaded set throw ("tensor ... is
              duplicated") except PLE-only override extras
  - :740-757  split.tensors.count read as int (GGUF_TYPE_INT32) = TOTAL tensors
              across the set; mismatch throws "corrupted model: %d tensors expected
              but %zu found"
  - ggml/src/ggml.c:1360-1365  row_size = type_size * ne / blck_size
  - GGUF spec: offsets are data-section-relative (T0.off == 0), tensor-info entries
    in file order == offset order (monotonic), data section begins at align32(end
    of tensor-info). Re-verified on the real UD-IQ2_XXS artifact 2026-12-08.

KV type codes (GGUF spec, stable across llama.cpp versions — unlike ggml_type):
  0=u8 1=i8 2=u16 3=i16 4=u32 5=i32 6=f32 7=bool 8=string 9=array 10=u64 11=i64 12=f64

Checks:
  C1  magic "GGUF", version 2..3 per part
  C2  header / KV / tensor-info parse cleanly (structural)
  C3  split.* KV present-with-exact-types when any split key exists:
      split.no=UINT16(2), split.count=UINT16(2), split.tensors.count=INT32(5)
  C4  split-set completeness: all numbered parts present, split.no values are
      {0..count-1} unique, filename position == split.no, filename total == split.count
  C5  split.tensors.count == sum of per-part tensor counts (identical across parts)
  C6  per part: first offset == 0, offsets monotonic non-decreasing
  C7  per part: data-section start (implicit = align32(info_end)) sane; file at
      least as large as the header implies. NOTE: the data-section position is
      implicit in GGUF — header-only validation assumes the spec layout and uses
      align32(info_end) as the offset base for C8 containment.
  C8  per part: tensor data containment — off[i] + row_size[i] <= off[i+1] (and
      <= file_end - data_start for the last tensor), using the pinned type table
      (scripts/data/ggml_type_sizes.json). Types absent from the table => WARN +
      skip (the table is pin-stamped; type IDs drift — never assume).
  C9  per part: no duplicate tensor names
  C10 across the backbone set: no duplicate tensor names
  C11 PLE rules: if KV declares ple layers (any "*.ple.layers" non-empty), the set
      must carry exactly one per_layer_token_embd.weight; a PLE-only part must hold
      exactly that one tensor; PLE present but not isolated in a multi-part set =>
      WARN (loader's PLE-only path will not engage — layout recommendation)
  C12 single-file mode (no split.* keys): INFO notes only

Exit codes: 0 = no FAIL (WARN/INFO allowed), 1 = >=1 FAIL, 2 = usage/IO error.

Usage:
  gguf_validate.py <file-or-dir> [--json] [--type-sizes PATH] [--quiet]

Directory mode: every *-NNNNN-of-NNNNN.gguf group is validated as a split set;
remaining *.gguf files are validated as single-file artifacts.
"""
import argparse
import json
import os
import re
import struct
import sys
from collections import OrderedDict

ALIGN = 32
PLE_NAME = "per_layer_token_embd.weight"
SPLIT_KEYS = ("split.no", "split.count", "split.tensors.count")
# exact GGUF types, verified against pinned loader get_key<uint16_t>/<int32_t>
# instantiations + the real UD-IQ2_XXS parts' KV dump (2026-12-08):
SPLIT_KEY_TYPES = {"split.no": 2, "split.count": 2, "split.tensors.count": 5}
KV_TYPE_NAMES = {0: "UINT8", 1: "INT8", 2: "UINT16", 3: "INT16", 4: "UINT32",
                 5: "INT32", 6: "FLOAT32", 7: "BOOL", 8: "STRING", 9: "ARRAY",
                 10: "UINT64", 11: "INT64", 12: "FLOAT64"}
SIMPLE = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
          10: "Q", 11: "q", 12: "d"}
SPLIT_NAME_RE = re.compile(r"^(?P<prefix>.+)-(?P<idx>\d+)-of-(?P<total>\d+)\.gguf$")
MAX_STR = 16 * 1024 * 1024  # sanity bound on u64 string lengths


class Result:
    __slots__ = ("sev", "cid", "scope", "msg")

    def __init__(self, sev, cid, scope, msg):
        self.sev, self.cid, self.scope, self.msg = sev, cid, scope, msg

    def __repr__(self):
        return f"[{self.sev}] {self.cid} {self.scope}: {self.msg}"


def read_str(f):
    (n,) = struct.unpack("<Q", f.read(8))
    if n > MAX_STR:
        raise ValueError(f"implausible string length {n} at offset {f.tell() - 8}")
    return f.read(n)


def skip_value(f, t):
    if t == 8:
        read_str(f)
    elif t == 9:
        (et,) = struct.unpack("<I", f.read(4))
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            skip_value(f, et)
    else:
        f.read(struct.calcsize("<" + SIMPLE[t]))


def read_value(f, t):
    """Parse a KV value; arrays parsed shallowly (scalars/strings only)."""
    if t == 8:
        return read_str(f).decode("utf-8", "replace")
    if t == 9:
        (et,) = struct.unpack("<I", f.read(4))
        (n,) = struct.unpack("<Q", f.read(8))
        vals = []
        for _ in range(n):
            if et == 8:
                vals.append(read_str(f).decode("utf-8", "replace"))
            elif et in SIMPLE:
                vals.append(struct.unpack("<" + SIMPLE[et],
                                          f.read(struct.calcsize("<" + SIMPLE[et])))[0])
            else:
                skip_value(f, et)  # nested array / unknown: skip
                vals.append(None)
        return vals
    if t in SIMPLE:
        return struct.unpack("<" + SIMPLE[t], f.read(struct.calcsize("<" + SIMPLE[t])))[0]
    raise ValueError(f"unknown KV type {t} at offset {f.tell()}")


def align32(x):
    return (x + ALIGN - 1) & ~(ALIGN - 1)


def load_type_table(path):
    """Load the pin-stamped ggml type table; returns (table_dict_or_None, provenance_str)."""
    try:
        with open(path) as f:
            doc = json.load(f)
        return {int(k): v for k, v in doc["types"].items()}, doc.get("provenance", {})
    except (OSError, ValueError, KeyError) as e:
        return None, {"error": str(e)}


def row_size(te, ne):
    """ggml_row_size (ggml.c:1360): type_size * ne / blck_size, ne block-rounded up."""
    blck, tsz = te["blck_size"], te["type_size"]
    if blck <= 0:
        return None
    return tsz * ((ne + blck - 1) // blck)


def parse_gguf(path):
    """Header-only parse. Returns dict; raises ValueError on structural problems."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"bad magic {magic!r} (expected b'GGUF')")
        (ver,) = struct.unpack("<I", f.read(4))
        (nt, nv) = struct.unpack("<QQ", f.read(16))
        if nt > 10_000_000 or nv > 1_000_000:
            raise ValueError(f"implausible header counts nt={nt} nv={nv}")
        kv = OrderedDict()
        kv_raw_types = {}
        for _ in range(nv):
            k = read_str(f).decode("utf-8", "replace")
            (t,) = struct.unpack("<I", f.read(4))
            v = read_value(f, t)
            kv[k] = (t, v)
            kv_raw_types[k] = t
        tensors = []
        for _ in range(nt):
            name = read_str(f).decode("utf-8", "replace")
            (nd,) = struct.unpack("<I", f.read(4))
            if nd > 8:
                raise ValueError(f"tensor {name}: implausible ndim {nd}")
            dims = list(struct.unpack("<" + "Q" * nd, f.read(8 * nd))) if nd else []
            (tt,) = struct.unpack("<I", f.read(4))
            (off,) = struct.unpack("<Q", f.read(8))
            tensors.append({"name": name, "dims": dims, "type": tt, "off": off})
        info_end = f.tell()
    data_start = align32(info_end)
    return {"path": path, "size": size, "version": ver, "tensor_count": nt,
            "kv_count": nv, "kv": kv, "kv_types": kv_raw_types, "tensors": tensors,
            "info_end": info_end, "data_start": data_start}


def discover_sets(input_path):
    """Resolve a file-or-dir argument into a list of validation sets.
    Each set: {"label": str, "kind": "split"|"single", "parts": [paths], "extras": [paths]}"""
    sets = []
    if os.path.isdir(input_path):
        groups = OrderedDict()
        singles = []
        for fn in sorted(os.listdir(input_path)):
            if not fn.endswith(".gguf"):
                continue
            full = os.path.join(input_path, fn)
            m = SPLIT_NAME_RE.match(fn)
            if m:
                key = (m.group("prefix"), m.group("total"))
                groups.setdefault(key, []).append((int(m.group("idx")), full))
            else:
                singles.append(full)
        for (prefix, total), members in groups.items():
            members.sort()
            sets.append({"label": f"{prefix}-*-of-{total}", "kind": "split",
                         "parts": [p for _, p in members], "extras": []})
        for s in singles:
            sets.append({"label": os.path.basename(s), "kind": "single",
                         "parts": [s], "extras": []})
    else:
        fn = os.path.basename(input_path)
        m = SPLIT_NAME_RE.match(fn)
        if m:
            d = os.path.dirname(os.path.abspath(input_path))
            prefix, total = m.group("prefix"), m.group("total")
            parts, extras = [], []
            for cand in sorted(os.listdir(d)):
                if not cand.endswith(".gguf"):
                    continue
                mm = SPLIT_NAME_RE.match(cand)
                if mm and mm.group("prefix") == prefix and mm.group("total") == total:
                    if int(mm.group("idx")) <= int(total):
                        parts.append((int(mm.group("idx")), os.path.join(d, cand)))
                    else:
                        extras.append(os.path.join(d, cand))
            parts.sort()
            # ensure the entry file itself is in the set
            if input_path not in [p for _, p in parts]:
                parts.append((int(m.group("idx")), os.path.abspath(input_path)))
                parts.sort()
            sets.append({"label": f"{prefix}-*-of-{total}", "kind": "split",
                         "parts": [p for _, p in parts], "extras": extras})
        else:
            sets.append({"label": fn, "kind": "single", "parts": [input_path], "extras": []})
    return sets


def ple_required(parsed):
    """KV declares PLE layers (qwen4exp.ple.layers etc.) and it is non-empty."""
    for k, (t, v) in parsed["kv"].items():
        if k.endswith(".ple.layers") or k.endswith(".ple.ngram_size"):
            if t == 9:  # array
                if len(v) > 0 and any(x not in (0, None) for x in v):
                    return True
            elif isinstance(v, int) and v > 0:
                return True
    return False


def validate_set(sinfo, type_table, type_prov):
    results = []
    label = sinfo["label"]
    parsed = []
    # --- C2: parse every part ---
    for p in sinfo["parts"]:
        try:
            parsed.append(parse_gguf(p))
        except (ValueError, struct.error, OSError) as e:
            results.append(Result("FAIL", "C2", os.path.basename(p), f"parse error: {e}"))
    if not parsed:
        return results
    base = [os.path.basename(p["path"]) for p in parsed]

    # --- C1: magic/version ---
    for p, b in zip(parsed, base):
        if p["version"] == 3:
            results.append(Result("PASS", "C1", b, "magic=GGUF version=3"))
        elif p["version"] == 2:
            results.append(Result("WARN", "C1", b, "version=2 (legacy; loader accepts >=2)"))
        else:
            results.append(Result("FAIL", "C1", b, f"version={p['version']} outside 2..3"))

    # --- determine split mode from KV ---
    split_kv_seen = []
    for p in parsed:
        for k in SPLIT_KEYS:
            if k in p["kv"]:
                split_kv_seen.append((p, k))
    split_mode = bool(split_kv_seen)

    # --- C3: split.* KV types ---
    for p, b in zip(parsed, base):
        present = {k: p["kv"][k][0] for k in SPLIT_KEYS if k in p["kv"]}
        if not present:
            if split_mode:
                results.append(Result("FAIL", "C3", b,
                                      "no split.* keys while other parts carry them "
                                      "(loader requires split.no in every backbone split: "
                                      "'missing key split.no in GGUF split')"))
            else:
                results.append(Result("INFO", "C3", b,
                                      "no split.* keys — single-file artifact "
                                      "(loader will not expand siblings)"))
            continue
        missing = [k for k in SPLIT_KEYS if k not in present]
        if missing:
            results.append(Result("FAIL", "C3", b,
                                  f"incomplete split metadata: missing {missing} "
                                  "(sibling expansion engages only on split.count>1; "
                                  "partial metadata loads the file standalone and sibling "
                                  "tensors go 'not found')"))
        for k, t in sorted(present.items()):
            want = SPLIT_KEY_TYPES[k]
            if t == want:
                results.append(Result("PASS", "C3", b,
                                      f"{k} type={KV_TYPE_NAMES[t]}({t}) value={p['kv'][k][1]}"))
            else:
                results.append(Result("FAIL", "C3", b,
                                      f"{k} type={KV_TYPE_NAMES.get(t, t)}({t}), "
                                      f"expected {KV_TYPE_NAMES[want]}({want}) — loader "
                                      f"type-checks this key (get_key) and throws on mismatch"))

    # --- split-set consistency (C4/C5) ---
    declared_counts = set()
    if split_mode and sinfo["kind"] == "split":
        n_parts = len(parsed)
        split_counts = {}
        split_nos = {}
        tensors_counts = {}
        for p, b in zip(parsed, base):
            for k in SPLIT_KEYS:
                if k not in p["kv"]:
                    continue
                t, v = p["kv"][k]
                if k == "split.count":
                    split_counts[b] = v
                elif k == "split.no":
                    split_nos[b] = v
                elif k == "split.tensors.count":
                    tensors_counts[b] = v
                    declared_counts.add(v)
        # C4: split.count identical + filename total agreement
        uniq_counts = set(split_counts.values())
        if len(uniq_counts) > 1:
            results.append(Result("FAIL", "C4", label,
                                  f"split.count differs across parts: {split_counts}"))
        n_split = next(iter(uniq_counts)) if len(uniq_counts) == 1 else None
        for p, b in zip(parsed, base):
            m = SPLIT_NAME_RE.match(b)
            if m and n_split is not None and int(m.group("total")) != n_split:
                results.append(Result("FAIL", "C4", b,
                                      f"filename declares -of-{m.group('total')} but "
                                      f"split.count={n_split} (sibling enumeration uses "
                                      "split.count + filename prefix; mismatch = files "
                                      "not found at load)"))
        # C4: split.no values == {0..n-1}, unique, filename position == split.no
        if n_split is not None:
            idx_map = {}
            for p, b in zip(parsed, base):
                m = SPLIT_NAME_RE.match(b)
                fidx = int(m.group("idx")) if m else None
                sno = split_nos.get(b)
                idx_map[b] = (fidx, sno)
                if sno is None:
                    if fidx == 1:
                        results.append(Result("WARN", "C4", b,
                                              "split.no absent (loader defaults the FIRST "
                                              "split to 0; proven layouts include it)"))
                    else:
                        results.append(Result("FAIL", "C4", b,
                                              "split.no absent at position != 0 "
                                              "(loader throws 'missing key split.no')"))
                elif fidx is not None and sno != fidx - 1:
                    results.append(Result("FAIL", "C4", b,
                                          f"split.no={sno} but filename position implies "
                                          f"{fidx - 1} (loader throws 'invalid split file "
                                          "idx ... expected')"))
            seen_nos = sorted(v for _, v in idx_map.values() if v is not None)
            expect = list(range(n_split)) if n_split is not None else []
            if seen_nos != expect:
                results.append(Result("FAIL", "C4", label,
                                      f"split.no values {seen_nos} != expected {expect} "
                                      f"(missing/duplicate parts in the set)"))
            else:
                results.append(Result("PASS", "C4", label,
                                      f"split set complete: {n_parts} parts, split.no="
                                      f"{expect}, filenames aligned"))
        # C5: declared total == sum of part tensor counts
        if tensors_counts:
            uniq_decl = set(tensors_counts.values())
            total = sum(p["tensor_count"] for p in parsed)
            if len(uniq_decl) > 1:
                results.append(Result("FAIL", "C5", label,
                                      f"split.tensors.count differs across parts: {tensors_counts}"))
            else:
                dec = next(iter(uniq_decl))
                if dec != total:
                    results.append(Result("FAIL", "C5", label,
                                          f"split.tensors.count={dec} but parts hold "
                                          f"{total} tensors total (loader: 'corrupted model: "
                                          f"%d tensors expected but %zu found')"))
                else:
                    results.append(Result("PASS", "C5", label,
                                          f"split.tensors.count={dec} == sum of parts ({total})"))

    # --- per-part structural checks (C6/C7/C8/C9) ---
    name_owner = {}
    for p, b in zip(parsed, base):
        offs = [t["off"] for t in p["tensors"]]
        if offs and offs[0] != 0:
            results.append(Result("FAIL", "C6", b,
                                  f"first tensor offset={offs[0]} != 0 (offsets are "
                                  "data-section-relative)"))
        elif offs:
            results.append(Result("PASS", "C6", b, f"first offset == 0 ({len(offs)} tensors)"))
        bad = [(i, offs[i - 1], offs[i]) for i in range(1, len(offs)) if offs[i] < offs[i - 1]]
        if bad:
            i, prev, cur = bad[0]
            results.append(Result("FAIL", "C6", b,
                                  f"offsets not monotonic at tensor #{i} "
                                  f"({p['tensors'][i]['name']}): {prev} -> {cur}"))
        elif offs:
            results.append(Result("PASS", "C6", b, "offsets monotonic (file order == offset order)"))
        # C7: data-section base sanity
        if p["size"] < p["data_start"]:
            results.append(Result("FAIL", "C7", b,
                                  f"file smaller than header-implied data-section start "
                                  f"({p['size']} < {p['data_start']})"))
        else:
            results.append(Result("PASS", "C7", b,
                                  f"info_end={p['info_end']} data_start(align32)={p['data_start']} "
                                  f"(padding {p['data_start'] - p['info_end']} B < 32)"))
        # C8: containment (needs the pin-stamped type table)
        if type_table is None:
            results.append(Result("WARN", "C8", b,
                                  "type-size table unavailable — data containment skipped "
                                  "(pass --type-sizes; table is pin-stamped, see provenance)"))
        else:
            unknown_warned = set()
            viol = None
            last_end = 0
            for i, t in enumerate(p["tensors"]):
                te = type_table.get(t["type"])
                ne = 1
                for d in t["dims"]:
                    ne *= d
                if te is None or te.get("removed") or te["blck_size"] <= 0:
                    if t["type"] not in unknown_warned:
                        unknown_warned.add(t["type"])
                        results.append(Result("WARN", "C8", b,
                                              f"type id {t['type']} ({t['name']}) not in type "
                                              "table — size check skipped for it (table is "
                                              "pin-stamped; re-derive from the pinned tree)"))
                    continue
                if te["blck_size"] > 1 and ne % te["blck_size"] != 0:
                    results.append(Result("WARN", "C8", b,
                                          f"{t['name']}: ne={ne} not a multiple of "
                                          f"blck_size={te['blck_size']} (loader asserts block "
                                          "multiples for quantized types)"))
                rs = row_size(te, ne)
                end = t["off"] + rs
                nxt = p["tensors"][i + 1]["off"] if i + 1 < len(p["tensors"]) else \
                    p["size"] - p["data_start"]
                if end > nxt:
                    viol = (t["name"], end, nxt)
                    break
                last_end = max(last_end, end)
            if viol:
                results.append(Result("FAIL", "C8", b,
                                      f"tensor data overruns: {viol[0]} ends at {viol[1]} "
                                      f"but next boundary is {viol[2]} (overlap or truncation)"))
            else:
                results.append(Result("PASS", "C8", b,
                                      f"tensor data contained in data section "
                                      f"(last end {last_end} <= {p['size'] - p['data_start']})"))
        # C9: duplicate names within part
        seen = {}
        for t in p["tensors"]:
            if t["name"] in seen:
                results.append(Result("FAIL", "C9", b,
                                      f"duplicate tensor name '{t['name']}' within part "
                                      "(loader throws 'tensor ... is duplicated')"))
            seen[t["name"]] = True
        # C10: cross-part ownership map
        for t in p["tensors"]:
            name_owner.setdefault(t["name"], []).append(b)
    for name, owners in name_owner.items():
        if len(owners) > 1:
            results.append(Result("FAIL", "C10", label,
                                  f"tensor '{name}' appears in multiple parts {owners} "
                                  "(backbone sets must not duplicate names; only un-numbered "
                                  "PLE-only override extras may)"))

    # --- C11/C12: PLE rules ---
    req = any(ple_required(p) for p in parsed)
    ple_parts = [(b, t["name"]) for p, b in zip(parsed, base) for t in p["tensors"]
                 if t["name"] == PLE_NAME]
    if req:
        if not ple_parts:
            results.append(Result("FAIL", "C11", label,
                                  "KV declares ple layers but NO per_layer_token_embd.weight "
                                  "in the set (qwen4exp creates the PLE tensor unconditionally "
                                  "— load fails 'tensor not found')"))
        elif len(ple_parts) > 1:
            results.append(Result("FAIL", "C11", label,
                                  f"PLE tensor duplicated {len(ple_parts)}x across parts "
                                  f"{[b for b, _ in ple_parts]} (loader: 'tensor ... is "
                                  "duplicated'; PLE override applies only to un-numbered "
                                  "extra shards)"))
        else:
            holder = next(b for p, b in zip(parsed, base)
                          if any(t["name"] == PLE_NAME for t in p["tensors"]))
            hp = next(p for p, b in zip(parsed, base) if b == holder)
            if len(hp["tensors"]) == 1:
                results.append(Result("PASS", "C11", label,
                                      f"PLE isolated: exactly one {PLE_NAME} in PLE-only part "
                                      f"{holder} (is_ple_only path eligible)"))
            elif sinfo["kind"] == "split" and len(parsed) > 1:
                results.append(Result("WARN", "C11", label,
                                      f"PLE present in multi-tensor part {holder} — not "
                                      "isolated; loader's PLE-only path (is_ple_only) will "
                                      "not engage (layout recommendation: dedicated part-2, "
                                      "per proven UD topology)"))
            else:
                results.append(Result("INFO", "C11", holder,
                                      "PLE in-file (single-file topology is placement-neutral "
                                      "— measured 2026-12-08; PLE lands CPU_Mapped lazy either "
                                      "way via TENSOR_READ_LAZY)"))
    else:
        if ple_parts:
            results.append(Result("INFO", "C11", label,
                                  f"{PLE_NAME} present but no ple.layers KV declares it"))
        else:
            results.append(Result("INFO", "C11", label,
                                  "no PLE tensor and no ple.layers KV — non-Qwen4 artifact "
                                  "(PLE rules n/a)"))

    # extras note
    for x in sinfo.get("extras", []):
        results.append(Result("INFO", "C12", os.path.basename(x),
                              "extra shard beyond split.count — loader appends it "
                              "(PLE-only extras override; declared numbering ignored)"))
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description="validate GGUF artifact(s) against the "
                                              "llama.cpp loader contract")
    ap.add_argument("input", help="GGUF file, split-set member file, or directory")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--type-sizes", default=None,
                    help="path to ggml type-size table JSON "
                         "(default: <script_dir>/data/ggml_type_sizes.json)")
    ap.add_argument("--quiet", action="store_true", help="only FAIL/WARN lines + summary")
    args = ap.parse_args(argv)

    tpath = args.type_sizes or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                            "data", "ggml_type_sizes.json")
    type_table, type_prov = load_type_table(tpath)

    if not os.path.exists(args.input):
        print(f"error: no such file or directory: {args.input}", file=sys.stderr)
        return 2
    sets = discover_sets(args.input)
    all_results = []
    set_reports = []
    for s in sets:
        res = validate_set(s, type_table, type_prov)
        set_reports.append((s, res))
        all_results.extend(res)

    n_fail = sum(1 for r in all_results if r.sev == "FAIL")
    n_warn = sum(1 for r in all_results if r.sev == "WARN")
    n_pass = sum(1 for r in all_results if r.sev == "PASS")
    n_info = sum(1 for r in all_results if r.sev == "INFO")

    if args.json:
        out = {"input": os.path.abspath(args.input),
               "type_table": {"path": tpath, "provenance": type_prov},
               "summary": {"pass": n_pass, "warn": n_warn, "fail": n_fail, "info": n_info,
                           "valid": n_fail == 0},
               "sets": [{"label": s["label"], "kind": s["kind"],
                         "parts": [os.path.basename(p) for p in s["parts"]],
                         "results": [{"sev": r.sev, "cid": r.cid, "scope": r.scope,
                                      "msg": r.msg} for r in res]}
                        for s, res in set_reports]}
        print(json.dumps(out, indent=2))
    else:
        for s, res in set_reports:
            print(f"== set: {s['label']} ({s['kind']}, {len(s['parts'])} part(s): "
                  f"{', '.join(os.path.basename(p) for p in s['parts'])}) ==")
            for r in res:
                if args.quiet and r.sev in ("PASS", "INFO"):
                    continue
                print(f"  [{r.sev}] {r.cid} {r.scope}: {r.msg}")
            print()
        print(f"SUMMARY: {n_pass} pass, {n_warn} warn, {n_fail} fail, {n_info} info "
              f"-> {'VALID' if n_fail == 0 else 'INVALID'} (exit {1 if n_fail else 0})")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
