#!/usr/bin/env python3
"""convert_s1_validate.py — Phase 2 converter stage S1: HF ingest + name/hparams/
tokenizer mapping validation (docs/CONVERTER.md §3 S1).

Validates the HF safetensors checkpoint (provenance-stamped shard-header dump)
against a target GGUF set — the committed UD ground truth by default, or a real
emitted/converted set via --gguf-dir — with ZERO silent drops:

  1. every HF tensor is ACCOUNTED for as exactly one disposition:
       mapped        -> predicted GGUF tensor(s) via the pinned tensor map
       kv-const      -> GGUF KV entry (PLE hash constants, int64)
       excluded      -> dropped by the converter's own text-only filter
                        (vision tower — base.py ModelBase.filter_tensors;
                         decision #3 deferral, CONVERTER.md §5 item 6)
       delta-layout  -> re-laid-out in the target, element-conserving and
                        documented (fused ffn_gate_up_exps <-> split
                        ffn_gate/up_exps — UD parity vs converter-native form)
  2. every target tensor traces to >=1 HF source (element-count conservation is
     the anti-silent-drop invariant; every pinned transform is element-preserving)
  3. hparams KV completeness vs the UD part-1 70-key dump (per-key provenance:
     converter / split / quantize-tool) + config.json value cross-checks
  4. tokenizer KV path (custom tiktoken variant -> tokenizer-compat/tokenizer.json
     with ignore_merges -> tokenizer.ggml.pre=qwen4; eos/pad consistency)

The mapping table (data/converter/s1_mapping.json) is GENERATED from the pinned
tree's own gguf-py tables (constants.py + tensor_mapping.py @ b12992-1-g0570c9701,
provenance-stamped) — S1 ports the pinned mapping, it is NOT a from-scratch name
table (parent recon fact #1). Transform rules cite their pinned source:
  - name normalization "language_model." strip:  conversion/base.py:889
  - vision exclusion:                            conversion/base.py filter_tensors
  - dt_bias -> dt_proj.bias rename:              conversion/qwen.py:474 (mixin)
  - A_log value -exp / conv1d squeeze / +1 norms: conversion/qwen.py modify_tensors
  - MTP remaps:                                  conversion/qwen.py _QwenMtpMixin
                                                 + conversion/qwen4exp.py _MTP_EXTRA
  - indexer qk split, PLE shard concat, hash-const KV, shared-input merges
    (attn_qkv_gate, ssm_beta_alpha, hc_*_down_inject), nextn fc concat:
                                                 conversion/qwen4exp.py
Usage:
  convert_s1_validate.py [--shard-headers P] [--mapping P] [--config P] [--ud P]
                         [--gguf-dir DIR] [--json] [--out report.md]
Exit: 0 = zero unaccounted (VALID), 1 = >=1 FAIL, 2 = usage/IO error.
"""
import argparse
import datetime
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "converter")
DEF_SHARD_HEADERS = os.path.join(DATA, "hf-metadata", "shard_headers.json")
DEF_MAPPING = os.path.join(DATA, "s1_mapping.json")
DEF_CONFIG = os.path.join(DATA, "hf-metadata", "config.json")
DEF_UD = os.path.join(DATA, "ud-reference", "ud_ground_truth.json")

MTP_BLOCK = 40          # config num_hidden_layers — MTP block index (UD blk.40)
PLE = "per_layer_token_embd.weight"
HASH_CONST_KV = {
    "ple.ple_embedding.layer_multipliers": "qwen4exp.ple.layer_multipliers",
    "ple.ple_embedding.ngram_heads_offsets": "qwen4exp.ple.head_offsets",
    "ple.ple_embedding.ngram_heads_vocab_sizes": "qwen4exp.ple.head_vocab_sizes",
}
# qwen4exp.py _SHARED_INPUT_MERGES: (merged, (a, b), linear_layers_only)
SHARED_INPUT_MERGES = [
    ("hc_attn_down_inject.weight", ("hc_attn_down.weight", "hc_attn_inject.weight"), False),
    ("hc_ffn_down_inject.weight", ("hc_ffn_down.weight", "hc_ffn_inject.weight"), False),
    ("attn_qkv_gate.weight", ("attn_qkv.weight", "attn_gate.weight"), True),
    ("ssm_beta_alpha.weight", ("ssm_beta.weight", "ssm_alpha.weight"), True),
]
MTP_EXTRA = {"fc_embedding": "nextn_fc_embedding",
             "fc_hidden": "nextn_fc_hidden",
             "hyper_connection_mixer": "nextn_hc_head"}
MTP_REMAP = {"fc": "eh_proj", "pre_fc_norm_embedding": "enorm",
             "pre_fc_norm_hidden": "hnorm", "norm": "shared_head.norm"}


def prod(dims):
    n = 1
    for d in dims:
        n *= d
    return n


class S1Validator:
    def __init__(self, shard_headers, mapping, config, ud):
        self.hf = shard_headers["tensors"]
        self.map = mapping["hf_to_gguf"]
        self.cfg = config
        self.tc = config.get("text_config", config)
        self.ud = ud
        self.layer_types = self.tc.get("layer_types", [])
        # dispositions
        self.unaccounted = []          # (hf_name, dims, why)
        self.excluded = {}             # reason -> count
        self.kv_const = {}             # gguf KV key -> hf name
        self.outputs = {}              # gguf_name -> {"sources": [hf], "elems": int, "note": str}
        self.ple_shards = []           # hf names of PLE shards
        self._fc_buf = {}              # nextn fc pair buffering (qwen4exp modify_tensors)
        self._fc_emitted = False

    # ------------------------------------------------------------------ pass 1
    def run(self):
        for name in sorted(self.hf):
            meta = self.hf[name]
            self._classify(name, meta["shape"], meta.get("dtype", "?"))
        self._assemble_ple()
        self._flush_fc()
        return self

    def _classify(self, name, dims, dtype):
        # (a) vision tower — converter's own text-only exclusion
        stripped = name[len("model."):] if name.startswith("model.") else name
        if (stripped.startswith("visual.") or "visual." in stripped
                or "patch_embed" in stripped or stripped.startswith("merger.")):
            reason = "vision-tower (base.py filter_tensors; decision #3 deferral)"
            self.excluded[reason] = self.excluded.get(reason, 0) + 1
            return
        # (b) PLE hash constants -> KV (qwen4exp.py set_gguf_parameters/_read_hash_constants)
        for suf, kvkey in HASH_CONST_KV.items():
            if name.endswith(suf):
                self.kv_const[kvkey] = name
                return
        # (c) PLE embedding shards -> one concatenated table (qwen4exp.py _place_ple_shard)
        if ".ngram_embedding.shard_" in name:
            self.ple_shards.append(name)
            return
        # (d) name normalization + MTP remap + generic map
        norm = name.replace("language_model.", "")            # base.py:889
        if norm.endswith(".dt_bias"):                          # qwen.py:474 mixin
            norm = norm.rpartition(".dt_bias")[0] + ".dt_proj.bias"
        interim = self._mtp_remap(norm)
        if interim is None:
            interim = norm
        elif interim == norm and not name.startswith("mtp."):
            interim = norm
        self._map_lookup(name, dims, interim)

    def _mtp_remap(self, norm):
        """qwen4exp._MTP_EXTRA (first) + qwen.py _QwenMtpMixin (second).
        Returns the interim model.layers.N.* name, or None if not an mtp tensor."""
        if not norm.startswith("mtp."):
            return None
        parts = norm.split(".", 3)
        if len(parts) >= 3 and parts[1] in MTP_EXTRA:
            rest = ".".join(parts[2:])
            return f"model.layers.{MTP_BLOCK}.{MTP_EXTRA[parts[1]]}.{rest}"
        if len(parts) == 4 and parts[1] == "layers" and parts[2].isdigit():
            return f"model.layers.{MTP_BLOCK + int(parts[2])}.{parts[3]}"
        if len(parts) == 3 and parts[1] in MTP_REMAP:
            return f"model.layers.{MTP_BLOCK}.{MTP_REMAP[parts[1]]}.{parts[2]}"
        return norm  # unrecognized mtp.* — let the map lookup fail loudly

    def _map_lookup(self, hf_name, dims, interim):
        # EMPIRICAL (body-q8.gguf header, 2026-12-09): the pinned converter emits
        # SPLIT ".weight"-suffixed expert tensors for this checkpoint — HF fused
        # gate_up_proj [E,2F,H] -> blk.N.ffn_gate_exps.weight + ffn_up_exps.weight
        # [H,F,E] each; down_proj [E,H,F] -> ffn_down_exps.weight [F,H,E].
        # (Matches UD/GSQ/VAL naming on disk; the fused/split delta class below
        # remains as the safety net for converter-version drift.)
        m = re.search(r"\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)(\.weight)?$", interim)
        if m:
            bid, which = m.group(1), m.group(2)
            if which == "gate_up_proj":
                half = prod(dims) // 2
                self._record(f"blk.{bid}.ffn_gate_exps.weight", hf_name, half,
                             "experts-gate-up-split(half dim1)+transpose")
                self._record(f"blk.{bid}.ffn_up_exps.weight", hf_name, half,
                             "experts-gate-up-split(half dim1)+transpose")
            else:
                self._record(f"blk.{bid}.ffn_down_exps.weight", hf_name, prod(dims),
                             "experts-down-transpose")
            return
        # qwen4exp.py special case: indexer qk split (one projection -> q + k)
        if interim.endswith(".self_attn.indexer.index_qk_proj.weight"):
            m = re.search(r"layers\.(\d+)\.", interim)
            bid = m.group(1) if m else "?"
            n_q = 4 * 128  # indexer_n_heads * indexer_head_dim (qwen4exp.py:201)
            self._record(f"blk.{bid}.indexer.q_proj.weight", hf_name, n_q * dims[1],
                         "indexer-qk-split[:n_q]+transpose")
            self._record(f"blk.{bid}.indexer.k_proj.weight", hf_name,
                         (dims[0] - n_q) * dims[1], "indexer-qk-split[n_q:]+transpose")
            return
        # qwen4exp.py special case: MTP fc pair buffering -> eh_proj concat
        if interim.endswith((".nextn_fc_embedding.weight", ".nextn_fc_hidden.weight")):
            self._fc_buf[interim.rsplit(".", 2)[1]] = (hf_name, dims)
            if len(self._fc_buf) == 2:
                bid = MTP_BLOCK
                self._record(f"blk.{bid}.nextn.eh_proj.weight",
                             [v[0] for v in self._fc_buf.values()],
                             sum(prod(v[1]) for v in self._fc_buf.values()),
                             "mtp-fc-concat(dim=1)+transpose")
                self._fc_buf = {}
            return
        # generic map (suffix-stripped lookup, suffix re-appended — tensor_mapping.get_type_and_name)
        suffix = ""
        base = interim
        for suf in (".weight", ".bias"):
            if base.endswith(suf):
                suffix, base = suf, base[:-len(suf)]
                break
        hit = self.map.get(base)
        if hit is None:
            self.unaccounted.append((hf_name, dims, f"no mapping key (interim={interim!r})"))
            return
        gguf_name = hit["gguf_name"] + suffix
        self._record(gguf_name, hf_name, prod(dims), "map" + ("+suffix" if suffix else ""))

    def _record(self, gguf_name, hf_name, elems, note):
        o = self.outputs.setdefault(gguf_name, {"sources": [], "elems": 0, "notes": []})
        if isinstance(hf_name, list):
            o["sources"].extend(hf_name)
        else:
            o["sources"].append(hf_name)
        o["elems"] += elems
        o["notes"].append(note)

    def _assemble_ple(self):
        if not self.ple_shards:
            return
        elems = sum(prod(self.hf[s]["shape"]) for s in self.ple_shards)
        self._record(PLE, list(self.ple_shards), elems,
                     f"ple-shard-concat({len(self.ple_shards)})+transpose")

    def _flush_fc(self):
        if self._fc_buf:
            self.unaccounted.append(("<buffered>", [], f"MTP fc pair incomplete: {sorted(self._fc_buf)}"))
            self._fc_buf = {}

    # ------------------------------------------------------------------ pass 2
    def apply_merges(self):
        """qwen4exp.py _SHARED_INPUT_MERGES: combine interim tensors into their
        merged targets (element-conserving cat). Runs after all HF tensors are
        mapped; consumed interims are removed from the prediction."""
        for merged_suf, (a_suf, b_suf), linear_only in SHARED_INPUT_MERGES:
            # +1: the MTP block (bid 40) carries the same hyper-connection
            # structure and its merges apply too (linear_only merges self-skip:
            # _is_linear_layer(40) is False — the MTP block is full-attention)
            for bid in range(self._n_layer_names() + 1):
                a_key = f"blk.{bid}.{a_suf}"
                b_key = f"blk.{bid}.{b_suf}"
                if a_key not in self.outputs or b_key not in self.outputs:
                    continue
                if linear_only and not self._is_linear_layer(bid):
                    continue
                a = self.outputs.pop(a_key)
                b = self.outputs.pop(b_key)
                merged = f"blk.{bid}.{merged_suf}"
                self._record(merged, a["sources"] + b["sources"], a["elems"] + b["elems"],
                             f"shared-input-merge({a_suf}+{b_suf})")

    def _find(self, gguf_name):
        return self.outputs.get(gguf_name)

    def _n_layer_names(self):
        return int(self.tc.get("num_hidden_layers", 40))

    def _is_linear_layer(self, bid):
        if bid < len(self.layer_types):
            return self.layer_types[bid] == "linear_attention"
        return False  # MTP block is full-attention (no merges there)


def main(argv=None):
    ap = argparse.ArgumentParser(description="S1 mapping validation (zero silent drops)")
    ap.add_argument("--shard-headers", default=DEF_SHARD_HEADERS)
    ap.add_argument("--mapping", default=DEF_MAPPING)
    ap.add_argument("--config", default=DEF_CONFIG)
    ap.add_argument("--ud", default=DEF_UD)
    ap.add_argument("--gguf-dir", default=None,
                    help="validate against a real emitted/converted split set dir "
                         "(default: committed UD ground truth)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    for p in (args.shard_headers, args.mapping, args.config, args.ud):
        if not os.path.exists(p):
            print(f"error: missing input {p}", file=sys.stderr)
            return 2
    shard_headers = json.load(open(args.shard_headers))
    mapping = json.load(open(args.mapping))
    config = json.load(open(args.config))
    ud = json.load(open(args.ud))

    v = S1Validator(shard_headers, mapping, config, ud).run()
    v.apply_merges()

    # ---- target -------------------------------------------------------------
    if args.gguf_dir:
        sys.path.insert(0, HERE)
        import gguf_validate as gv
        target = []
        for s in gv.discover_sets(args.gguf_dir):
            for p in s["parts"]:
                parsed = gv.parse_gguf(p)
                target.extend({"name": t["name"], "dims": t["dims"]} for t in parsed["tensors"])
        target_label = f"emitted set: {args.gguf_dir}"
    else:
        target = ([dict(t) for t in ud["part1"]["tensors"]] +
                  [dict(t) for t in ud["part2"]["tensors"]])
        target_label = "UD ground truth (ud_ground_truth.json)"
    tgt = {t["name"]: t["dims"] for t in target}

    # ---- comparison ----------------------------------------------------------
    matched, deltas, unsourced, extra, elem_bad = [], [], [], [], []
    suffix_variants = []   # documented delta: target ".weight"-suffixed vs predicted bare
    pred_names = set(v.outputs)
    pred_consumed = set()
    for tname, tdims in tgt.items():
        if tname in pred_names:
            o = v.outputs[tname]
            if o["elems"] != prod(tdims):
                elem_bad.append((tname, o["elems"], prod(tdims)))
            matched.append(tname)
            pred_consumed.add(tname)
            continue
        # documented suffix-variant delta: artifacts on disk (UD/GSQ/VAL) carry
        # ".weight"-suffixed expert names while the pinned tensor map yields
        # bare TENSOR_NAMES forms (llama-arch.cpp tables are bare too; the
        # loader resolves variants — empirical Phase-B output decides which
        # form OUR artifact uses; element counts must agree either way)
        if tname.endswith(".weight"):
            bare = tname[:-len(".weight")]
            if bare in pred_names and bare not in pred_consumed:
                o = v.outputs[bare]
                if o["elems"] == prod(tdims):
                    pred_consumed.add(bare)
                    suffix_variants.append((tname, bare))
                    matched.append(tname)
                    continue
        # documented delta: target split experts <-> predicted fused gate_up
        # (BOTH gate and up split tensors consume the same fused prediction;
        #  element balance is checked across the group after the loop)
        m = re.match(r"blk\.(\d+)\.ffn_(gate|up)_exps\.weight$", tname)
        if m:
            fused = f"blk.{m.group(1)}.ffn_gate_up_exps.weight"
            fused_bare = f"blk.{m.group(1)}.ffn_gate_up_exps"
            for fused in (fused, fused_bare):
                if fused in pred_names:
                    o = v.outputs[fused]
                    pred_consumed.add(fused)
                    deltas.append((tname, fused, o["elems"], prod(tdims),
                                   "split<->fused expert layout (UD parity vs converter-native)"))
                    matched.append(tname)
                    break
            else:
                unsourced.append(tname)
                continue
        else:
            unsourced.append(tname)
            continue
    extra = sorted(p for p in pred_names if p not in pred_consumed and p not in tgt)

    # split-fused delta accounting: each fused tensor may be consumed by TWO
    # target names (gate+up) — recompute element balance for delta groups
    delta_elem_bad = []
    fused_elems = {}
    for tname, fused, felems, tdims_prod, _ in deltas:
        fused_elems.setdefault(fused, [felems, 0, []])
        fused_elems[fused][1] += tdims_prod
        fused_elems[fused][2].append(tname)
    for fused, (felems, tsum, members) in fused_elems.items():
        if felems != tsum:
            delta_elem_bad.append((fused, felems, tsum, members))

    # HF-side accounting completeness (union of source names — no double count)
    n_hf = len(v.hf)
    all_sources = {s for o in v.outputs.values() for s in o["sources"]}
    n_accounted = sum(v.excluded.values()) + len(v.kv_const) + len(all_sources)
    ple_dims = next((t["dims"] for t in ud["part2"]["tensors"] if t["name"] == PLE), None)
    ple_elems = sum(prod(v.hf[s]["shape"]) for s in v.ple_shards)
    ple_ok = ple_dims is None or ple_elems == prod(ple_dims)

    # ---- KV completeness -------------------------------------------------------
    # provenance classes (empirically diffed vs the real body-q8.gguf header,
    # 2026-12-09): converter writes general.*/tokenizer.*/qwen4exp.*; the
    # quantize step adds quantize.imatrix.* + general.{quantized_by,repo_url};
    # S3 (split emitter) adds split.*. general.basename is converter-only extra.
    kv_class = {"converter": [], "split": [], "quantize-tool": [], "unclassified": []}
    for k in ud["part1"]["kv"]:
        if k.startswith("split."):
            kv_class["split"].append(k)
        elif k.startswith("quantize.") or k in ("general.quantized_by", "general.repo_url"):
            kv_class["quantize-tool"].append(k)
        elif k.startswith(("general.", "tokenizer.", "qwen4exp.")):
            kv_class["converter"].append(k)
        else:
            kv_class["unclassified"].append(k)
    tc = v.tc
    cfg_exp = {
        "qwen4exp.block_count": tc.get("num_hidden_layers", 40) + 1,
        "qwen4exp.context_length": tc.get("max_position_embeddings"),
        "qwen4exp.embedding_length": tc.get("hidden_size"),
        "qwen4exp.attention.head_count": tc.get("num_attention_heads"),
        "qwen4exp.expert_count": tc.get("num_experts"),
        "qwen4exp.expert_used_count": tc.get("num_experts_per_tok"),
        "qwen4exp.expert_feed_forward_length": tc.get("moe_intermediate_size"),
    }
    cfg_exp = {k: val for k, val in cfg_exp.items() if val is not None}
    kv_value_mismatch = []
    for k, want in cfg_exp.items():
        ent = ud["part1"]["kv"].get(k)
        if ent and "value" in ent and ent["value"] != want:
            kv_value_mismatch.append((k, want, ent["value"]))

    # ---- tokenizer path ---------------------------------------------------------
    pre_ent = ud["part1"]["kv"].get("tokenizer.ggml.pre", {})
    tok = {
        "custom_path": "tokenizer-compat/tokenizer.json (Qwen4ExpTextModel.set_vocab fallback; "
                       "root has no tokenizer.json — hf-metadata snapshot + host dir confirm)",
        "ggml.pre": pre_ent.get("value"),
        "ggml.pre_expected": "qwen4 (get_vocab_base_pre: tiktoken ignore_merges)",
        "eos_ids": {"ple.eos": ud["part1"]["kv"].get("qwen4exp.ple.eos_token_id", {}).get("value"),
                    "tokenizer.ggml.eos": ud["part1"]["kv"].get("tokenizer.ggml.eos_token_id", {}).get("value"),
                    "config.eos": config.get("eos_token_id")},
        "pad_id": ud["part1"]["kv"].get("tokenizer.ggml.padding_token_id", {}).get("value"),
    }

    # ---- verdict ------------------------------------------------------------------
    fails = []
    if v.unaccounted:
        fails.append(f"{len(v.unaccounted)} HF tensors UNACCOUNTED: "
                     + "; ".join(f"{n} ({w})" for n, _, w in v.unaccounted[:6]))
    if unsourced:
        fails.append(f"{len(unsourced)} target tensors without HF source: {unsourced[:6]}")
    if elem_bad:
        fails.append(f"{len(elem_bad)} element-count mismatches: {elem_bad[:4]}")
    if delta_elem_bad:
        fails.append(f"fused/split delta element imbalance: {delta_elem_bad[:4]}")
    if not ple_ok:
        fails.append(f"PLE concat {ple_elems} != table {prod(ple_dims) if ple_dims else '?'}")
    if kv_class["unclassified"]:
        fails.append(f"unclassified UD KV keys: {kv_class['unclassified']}")
    if kv_value_mismatch:
        fails.append(f"config-vs-UD KV value mismatches: {kv_value_mismatch}")
    if tok["ggml.pre"] != tok["ggml.pre_expected"].split(" ")[0]:
        fails.append(f"tokenizer ggml.pre={tok['ggml.pre']!r} != expected qwen4")
    if n_accounted != n_hf:
        fails.append(f"HF accounting incomplete: {n_accounted} accounted != {n_hf} total "
                     f"(slipped-through tensors — silent-drop class)")

    report = {
        "stamp": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "target": target_label,
        "hf_tensors": n_hf,
        "accounting": {
            "excluded": v.excluded,
            "kv_const": v.kv_const,
            "ple_shards": {"inputs": len(v.ple_shards), "element_conserving": ple_ok},
            "predicted_outputs": len(v.outputs),
            "hf_accounted": n_accounted,
            "unaccounted": [{"name": n, "dims": d, "why": w} for n, d, w in v.unaccounted],
        },
        "target_comparison": {
            "matched": len(matched), "target_total": len(tgt),
            "delta_layout_pairs": len(deltas),
            "delta_example": deltas[0][:2] if deltas else None,
            "suffix_variant_pairs": len(suffix_variants),
            "suffix_variant_example": suffix_variants[0] if suffix_variants else None,
            "target_unsourced": unsourced,
            "predicted_not_in_target": extra,
            "element_mismatches": elem_bad,
        },
        "kv_completeness": {k: len(v_) for k, v_ in kv_class.items()},
        "config_kv_expectations": cfg_exp,
        "config_kv_mismatches": kv_value_mismatch,
        "tokenizer_path": tok,
        "fails": fails,
        "verdict": "VALID" if not fails else "INVALID",
    }

    out = json.dumps(report, indent=1, default=str) if args.json else None
    if args.json:
        text = out
    else:
        L = [f"# S1 mapping validation — {target_label}",
             f"stamp {report['stamp']} · HF {n_hf} · predicted outputs {len(v.outputs)} · "
             f"kv-consts {len(v.kv_const)} · vision-excluded {sum(v.excluded.values())}",
             f"VERDICT: **{report['verdict']}**"]
        if fails:
            L += ["", "## FAILs"] + [f"- {f}" for f in fails]
        L += ["", "## Accounting",
              f"- matched: {len(matched)}/{len(tgt)} target tensors",
              f"- PLE shards: {len(v.ple_shards)} -> 1 table (element-conserving: {ple_ok})",
              f"- layout deltas (documented): {len(deltas)}"
              + (f" e.g. {deltas[0][0]} <-> {deltas[0][1]}" if deltas else ""),
              f"- suffix-variant deltas (documented): {len(suffix_variants)}"
              + (f" e.g. {suffix_variants[0][0]} <-> {suffix_variants[0][1]}" if suffix_variants else ""),
              f"- predicted-not-in-target: {len(extra)}" + (f" e.g. {extra[:3]}" if extra else ""),
              f"- KV: converter {kv_class and len(kv_class['converter'])} / split {len(kv_class['split'])}"
              f" / quantize-tool {len(kv_class['quantize-tool'])} / unclassified {len(kv_class['unclassified'])}",
              f"- tokenizer: ggml.pre={tok['ggml.pre']} (expected qwen4)"]
        text = "\n".join(L)
    if args.out:
        open(args.out, "w").write(text)
        print(f"wrote {args.out}")
    else:
        print(text)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
