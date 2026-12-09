#!/usr/bin/env python3
"""convert_s2_select.py — Phase 2 converter stage S2: rate-matrix-driven quant
selection (docs/CONVERTER.md §3 S2). Selection is a DATA QUERY against the
vet_dispatch_coverage rule table (memo rec #5 allowlist) — not a habit table.

Inputs
  --matrix-src    UD ground truth JSON (default) | --from-gguf PATH (parse a
                  real GGUF header instead — e.g. the Q8_0 intermediate)
  --imatrix-mode  parity   = UD dominant per-role types (IQ2 family experts;
                            REQUIRES an imatrix at quantize time — the pinned
                            quantize throws without one for IQ1/IQ2/IQ3_XXS
                            targets: llama-quant.cpp tensor_requires_imatrix)
                  fallback = IQ* expert roles -> Q2_K (no imatrix needed;
                            documented delta: family change + UNMEASURED
                            dispatch class until a rate-matrix row exists)

Outputs
  --out-types     llama-quantize --tensor-type-file content (anchored
                  regex=TYPE lines; the tool lowercases patterns and parses
                  types case-insensitively — llama-quant.cpp parse_tensor_type/
                  parse_ggml_type striequals)
  --out-manifest  JSON: per-role decision {pattern, ud_types (full per-block
                  mix — honesty: UD is not uniform), selected_type, verdict,
                  rule_id, imatrix_required, count}, quantize command
                  templates, deltas + notes.

Gate behaviour (memo rec #5): a selected role whose vetting verdict is GAP or
GAP-RISK FAILS selection (exit 1) unless --allow-gap. UNMEASURED is
first-class: recorded as a knowledge gap, never invented away. The
ple_conv1d-never-bf16 GAP rule is enforced through the same table — selecting
BF16 for ple_conv1d trips it.

Coverage guard: every quantizable role in the matrix must match >=1 emitted
override line (simulated first-match-wins); an unmatched quantizable role
would silently fall to the base ftype — that is a FAIL, not a warning.

Skip/quantize classification reflects the pinned tools:
  llama-quant.cpp tensor_allows_quantization: ndims<2, not *weight, *_norm,
    ffn_gate_inp*, per_layer_model_proj*, altup, laurel, engram_gate are skipped
  conversion/base.py _tensor_requires_f32: the Q8_0 intermediate KEEPS F32 for
    1D/norm/router/SSM_CONV1D roles — matching UD's COPY-role formats; the
    type file pins F32/F16/BF16 for the 2D COPY-class roles (ssm_conv1d,
    ple_conv1d, indexer q/k_proj) so formats survive the requantize step.
"""
import argparse
import datetime
import json
import os
import re
import sys
from collections import Counter, OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DATA = os.path.join(HERE, "data", "converter")
DEF_UD = os.path.join(DATA, "ud-reference", "ud_ground_truth.json")
TYPE_TABLE = os.path.join(HERE, "data", "ggml_type_sizes.json")

import vet_dispatch_coverage as vdc  # rule table + role-class helpers (S4 gate #2)

# llama-quant.cpp tensor_requires_imatrix @ 0570c9701 (dst-type based;
# token_embd/output.weight are name-exempt but never target IQ* here)
IMATRIX_TYPES = {"IQ3_XXS", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ1_M", "IQ1_S"}
# fallback substitution for imatrix-requiring expert roles (no-imatrix tier):
FALLBACK_TYPE = "Q2_K"

# Roles the pinned quantize tool SKIPS (left as-is from the intermediate):
# tensor_allows_quantization name rules + 1D. These need no override line.
SKIP_NAME_RES = [
    re.compile(r"_norm\.weight$"),
    re.compile(r"\.ffn_gate_inp(_shexp)?\.weight$"),
    re.compile(r"per_layer_model_proj"),
    re.compile(r"\baltup\b"), re.compile(r"\blaurel\b"),
    re.compile(r"engram_gate\.weight$"),
]


def load_type_table():
    with open(TYPE_TABLE) as f:
        doc = json.load(f)
    by_id = {int(k): v for k, v in doc["types"].items()}
    by_name = {}
    for tid, te in by_id.items():
        by_name[te["gguf_name"].upper()] = (tid, te)
    return by_id, by_name


def normalize(name):
    return vdc.normalize_pattern(name)


def is_skipped(name, dims):
    """Reflect tensor_allows_quantization: True => tool leaves the tensor as-is."""
    if len(dims) < 2:
        return True
    if not name.endswith("weight"):
        return True
    return any(rx.search(name) for rx in SKIP_NAME_RES)


def pattern_to_regex(pattern):
    """'blk.N.ffn_gate_exps.weight' -> anchored layer-generic regex.
    'token_embd.weight' (no .N.) -> exact anchor."""
    parts = pattern.split(".N.")
    if len(parts) == 2:
        return "^" + re.escape(parts[0]) + r"\.\d+\." + re.escape(parts[1]) + "$"
    return "^" + re.escape(pattern) + "$"


def load_matrix(args, type_by_name):
    """Return OrderedDict pattern -> {samples, dims (first), type_hist, count}."""
    if args.from_gguf:
        import gguf_validate as gv
        parsed = gv.parse_gguf(args.from_gguf)
        tensors = [{"name": t["name"], "dims": t["dims"], "type": t["type"]}
                   for t in parsed["tensors"]]
        source = args.from_gguf
    else:
        ud = json.load(open(args.matrix_src))
        tensors = ud["part1"]["tensors"] + ud["part2"]["tensors"]
        source = args.matrix_src
    matrix = OrderedDict()
    for t in tensors:
        pat = normalize(t["name"])
        g = matrix.setdefault(pat, {"pattern": pat, "samples": [], "dims": t["dims"],
                                    "type_hist": Counter(), "count": 0, "types": set()})
        g["count"] += 1
        tid = t["type"]
        tname = type_by_id_name(tid)
        g["type_hist"][tname] += 1
        g["types"].add(tname)
        if len(g["samples"]) < 3:
            g["samples"].append(t["name"])
    return matrix, source


_TYPE_BY_ID = None


def type_by_id_name(tid):
    global _TYPE_BY_ID
    if _TYPE_BY_ID is None:
        by_id, _ = load_type_table()
        _TYPE_BY_ID = by_id
    te = _TYPE_BY_ID.get(tid)
    return te["gguf_name"] if te else f"TYPE_{tid}"


def select_types(matrix, imatrix_mode):
    """Per-role selected type: parity = UD dominant; fallback = IQ* -> Q2_K."""
    sel = OrderedDict()
    for pat, g in matrix.items():
        dominant = g["type_hist"].most_common(1)[0][0]
        chosen = dominant
        flipped = False
        if imatrix_mode == "fallback" and dominant.upper() in IMATRIX_TYPES:
            chosen = FALLBACK_TYPE
            flipped = True
        sel[pat] = {"selected": chosen, "dominant_ud": dominant,
                    "ud_mix": dict(g["type_hist"]), "flipped_to_no_imatrix": flipped}
    return sel


def coverage_check(matrix, sel, type_names):
    """Simulate the tool's first-match-wins over the emitted lines; every
    quantizable role must be covered by >=1 override line."""
    lines = []  # (regex, type, pattern)
    for pat, s in sel.items():
        rx = pattern_to_regex(pat)
        lines.append((rx, s["selected"], pat))
    compiled = [(re.compile(rx), t, p) for rx, t, p in lines]
    uncovered, matched_by = [], {}
    for pat, g in matrix.items():
        if is_skipped(g["samples"][0], g["dims"]):
            continue
        sample = g["samples"][0]
        hit = None
        for cre, t, p in compiled:
            if cre.search(sample):
                hit = (p, t)
                break
        if hit is None:
            uncovered.append((pat, sample))
        else:
            matched_by[pat] = hit
    return uncovered, matched_by, compiled


def vet_query(matrix, sel, matched_by):
    """Data query against vet_dispatch_coverage RULES for every selected role."""
    rows = []
    blocking = []
    for pat, g in matrix.items():
        s = sel[pat]
        if pat not in matched_by:
            continue  # skip role — no selection, no verdict needed
        dims = g["dims"]
        group = {
            "pattern": pat, "type": s["selected"].upper(), "type_id": None,
            "dims": list(dims), "dims_mixed": len(g["type_hist"]) > 1 or g["count"] > 1
            and False,
            "count": g["count"], "parts": {"matrix"},
            "sample_names": g["samples"],
            "shape": vdc.shape_class(g["samples"][0], dims),
            "op_static": vdc.static_op_family(g["samples"][0], dims),
        }
        verdict, rule = vdc.apply_rules(group, vdc.RULES)
        row = {"pattern": pat, "selected_type": s["selected"], "ud_mix": s["ud_mix"],
               "count": g["count"], "dims": dims, "shape": group["shape"],
               "op": group["op_static"], "verdict": verdict,
               "rule_id": rule["id"] if rule else None,
               "imatrix_required": s["selected"].upper() in IMATRIX_TYPES,
               "matched_line": matched_by[pat][0]}
        rows.append(row)
        if verdict in vdc.GATE_BLOCKING:
            blocking.append(row)
    return rows, blocking


def main(argv=None):
    ap = argparse.ArgumentParser(description="S2 rate-matrix-driven quant selection")
    ap.add_argument("--matrix-src", default=DEF_UD)
    ap.add_argument("--from-gguf", default=None,
                    help="parse this GGUF header as the matrix source instead "
                         "(e.g. the Q8_0 intermediate — target types then come "
                         "from the intermediate's own dominant types; prefer "
                         "--coverage-from-gguf for the pipeline use case)")
    ap.add_argument("--coverage-from-gguf", default=None,
                    help="PIPELINE MODE: selection/targets still come from the "
                         "UD matrix, but the coverage guard is checked against "
                         "this real GGUF's tensor list (every quantizable role "
                         "in the real artifact must have an override line; "
                         "role-set deltas vs the matrix are reported)")
    ap.add_argument("--imatrix-mode", choices=("parity", "fallback"), default="parity")
    ap.add_argument("--out-types", default=None)
    ap.add_argument("--out-manifest", default=None)
    ap.add_argument("--allow-gap", action="store_true",
                    help="do not fail on GAP/GAP-RISK verdicts (record only)")
    args = ap.parse_args(argv)

    by_id, by_name = load_type_table()
    matrix, source = load_matrix(args, by_name)
    sel = select_types(matrix, args.imatrix_mode)
    uncovered, matched_by, compiled = coverage_check(matrix, sel, by_name)
    rows, blocking = vet_query(matrix, sel, matched_by)

    # pipeline coverage guard: check the emitted lines against a REAL artifact's
    # tensor list (the Q8_0 intermediate) — selection/targets unchanged
    coverage_actual = None
    if args.coverage_from_gguf:
        amatrix, asource = load_matrix(
            argparse.Namespace(matrix_src=args.matrix_src,
                               from_gguf=args.coverage_from_gguf), by_name)
        a_unc, a_matched, _ = coverage_check(amatrix, sel, by_name)
        # role-set deltas between the selection matrix and the real artifact
        matrix_pats, actual_pats = set(matrix), set(amatrix)
        coverage_actual = {
            "file": asource,
            "tensors": sum(g["count"] for g in amatrix.values()),
            "quantizable_roles": len(a_matched),
            "uncovered": [u[0] for u in a_unc],
            "roles_in_real_not_matrix": sorted(actual_pats - matrix_pats),
            "roles_in_matrix_not_real": sorted(matrix_pats - actual_pats),
        }

    # type names must exist in the pin-stamped table (never invent a type)
    bad_types = sorted({s["selected"] for s in sel.values() if s["selected"].upper()
                        not in by_name})
    fails = []
    if bad_types:
        fails.append(f"selected types absent from the pin-stamped type table: {bad_types}")
    if uncovered:
        fails.append(f"{len(uncovered)} quantizable roles WITHOUT an override line "
                     f"(silent base-ftype delta): {uncovered[:6]}")
    if coverage_actual and coverage_actual["uncovered"]:
        fails.append(f"real-artifact coverage: {len(coverage_actual['uncovered'])} "
                     f"quantizable roles in {coverage_actual['file']} WITHOUT an "
                     f"override line: {coverage_actual['uncovered'][:6]}")
    if blocking and not args.allow_gap:
        fails.append(f"{len(blocking)} role(s) with GAP/GAP-RISK verdict selected: "
                     f"{[(b['pattern'], b['selected_type'], b['verdict']) for b in blocking]}")

    # emit type file: most-specific-first is moot (patterns are role-disjoint);
    # deterministic sorted order for auditability
    lines = sorted({(pattern_to_regex(pat), s["selected"]) for pat, s in sel.items()
                    if pat in matched_by}, key=lambda x: x[0])
    type_file = "".join(f"{rx}={t}\n" for rx, t in lines)

    n_imatrix = sum(1 for r in rows if r["imatrix_required"])
    manifest = {
        "stamp": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tool": "convert_s2_select.py v1.0 (2026-12-09)",
        "matrix_source": source,
        "imatrix_mode": args.imatrix_mode,
        "imatrix_policy": {
            "parity": "UD dominant types (IQ2 family experts) — quantize REQUIRES "
                      "-imatrix (llama-quant.cpp tensor_requires_imatrix throws "
                      "otherwise: 'Missing importance matrix ... result will be garbage')",
            "fallback": f"{sorted(IMATRIX_TYPES)} expert roles -> {FALLBACK_TYPE} "
                        "(no imatrix needed: Q2_K exempt unless ftype Q2_K_S); "
                        "documented delta vs UD parity + UNMEASURED dispatch class "
                        "for Q2_K mul_mat_id until a rate-matrix row exists",
        }[args.imatrix_mode],
        "roles_with_imatrix_requirement": n_imatrix,
        "verdict_counts": dict(Counter(r["verdict"] for r in rows)),
        "roles": rows,
        "gaps": blocking,
        "coverage": {"quantizable_roles": len(matched_by),
                     "uncovered": [u[0] for u in uncovered],
                     "skipped_roles": sorted(p for p, g in matrix.items()
                                             if is_skipped(g["samples"][0], g["dims"]))},
        "coverage_actual": coverage_actual,
        "quantize_command_templates": {
            "body": ("llama-quantize --tensor-type-file {types} --allow-requantize "
                     "[--imatrix {imatrix}] --override-kv general.name=str:Qwen4-35B-A3B "
                     "{body_intermediate} {body_out} {base_ftype} {nthreads}"),
            "ple": ("llama-quantize --tensor-type-file {types} --allow-requantize "
                    "{ple_intermediate} {ple_out} {base_ftype} {nthreads}"),
            "notes": [
                "--allow-requantize: the Q8_0 intermediate is already quantized "
                "(llama-quant.cpp:3693 throws without the flag) — documented "
                "double-quantization delta vs a BF16 intermediate (disk-forced: "
                "BF16 ~113G does not fit; Q8_0 ~38+22G does)",
                "--override-kv general.name=STR:Qwen4-35B-A3B restores UD-parity "
                "naming (converter writes 'Qwen4 35B A3B'); size_label/tags deltas "
                "recorded, cosmetic",
                "base ftype only matters for override MISSES — the coverage guard "
                "above is the real protection",
                "F32/BF16/F16 COPY-class roles (ssm_conv1d/ple_conv1d/indexer) are "
                "pinned by override so formats survive the requantize step "
                "(intermediate already holds them F32 per _tensor_requires_f32; "
                "ple_conv1d F16 observed empirically in body-q8.gguf)",
            ],
        },
        "fails": fails,
        "verdict": "SELECTED" if not fails else "REJECTED",
    }

    if args.out_types:
        open(args.out_types, "w").write(type_file)
    if args.out_manifest:
        json.dump(manifest, open(args.out_manifest, "w"), indent=1)
    if not args.out_types:
        sys.stdout.write(type_file)
    print(json.dumps({"verdict": manifest["verdict"], "fails": fails,
                      "verdict_counts": manifest["verdict_counts"],
                      "roles": len(rows), "imatrix_required_roles": n_imatrix,
                      "types_file": args.out_types, "manifest": args.out_manifest},
                     indent=1), file=sys.stderr)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
