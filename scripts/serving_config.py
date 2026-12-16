#!/usr/bin/env python3
"""serving_config.py — serving-config manager for the arc-infer serving layer
(Phase 2 item #3; design of record: docs/SERVING.md).

A serving profile is a declarative YAML document that fully specifies one
llama-server launch for Qwen4-35B-A3B on the B50: model + placement, server
geometry, speculative (MTP) config, the MTP sampling policy, warmup policy,
context tiers (device KV / host-RAM KV / SSD state / expert cache), and the
SYCL env-knob policy (graph capture etc. — consumed from the kernel-fusion
workstream's wiring, docs/KERNEL-FUSION.md §6 path A).

This module is the single source of truth for the serving launch surface:

  validate  strict schema + policy rules  -> list of (severity, rule, message)
  build     profile -> {argv, env, request_policy, warmup, notes, warnings}
  self-check internal unit checks on synthetic profiles (no GPU, no files
            beyond the pinned flag table)

Design rules (docs/SERVING.md §4, §6):
  * every flag the builder emits must exist in scripts/data/pinned_server_args.json
    (extracted from the pinned tree's common/arg.cpp @ b12992-1-g0570c9701 —
    no invented flags; same lint the engine-slice suite uses).
  * model-gated rules carry their citation in the message (the qwen4exp
    cache-reuse gate, the PLE placement convention, ...).
  * deterministic output: the same profile always builds the same argv/env
    (test-asserted), so launch plans are reviewable diffs.
  * the request-policy block encodes the MTP attribution-record contract
    (results/2026-12-08-mtp-attribution/README.md §Implications): sampling is
    pinned (temp 0 / seed 1234), the request body is a stamped experimental
    variable, and a throwaway warmup lead is fired before real traffic.

Off-host by construction: no GPU, no model binaries, no network. The pinned
flag table is the only external data file.

Exit codes: 0 = ok, 1 = validation/build failure, 2 = usage/error.
"""
import argparse
import json
import os
import sys

try:
    import yaml
except ImportError:  # pragma: no cover
    print("FATAL: pyyaml required (python3 -m pip install pyyaml)", file=sys.stderr)
    raise

SCHEMA_VERSION = 1
HERE = os.path.dirname(os.path.abspath(__file__))
PINNED_ARGS = os.path.join(HERE, "data", "pinned_server_args.json")
PROFILES_DIR = os.path.join(HERE, "data", "serving_profiles")

# ---------------------------------------------------------------- constants --
# All sets below are extracted from the pinned tree (host ~/llama.cpp_mainline
# @ b12992-1-g0570c9701, source reads 2026-12-08). Citations in messages.

# common/arg.cpp:281-292 (kv_cache_types) via kv_cache_type_from_str :303-309
KV_TYPES = ["f32", "f16", "bf16", "f8_e4m3", "q8_0", "q4_0", "q4_1",
            "iq4_nl", "q5_0", "q5_1"]

# common/speculative.cpp:73-85 (common_speculative_type_from_name_map)
SPEC_TYPES = ["none", "draft-simple", "draft-eagle3", "draft-mtp",
              "draft-dflash", "draft-dspark", "draft-dflash2", "draft-lilicorr",
              "ngram-simple", "ngram-map-k", "ngram-map-k4v", "ngram-mod",
              "ngram-cache"]

# common/arg.cpp:1746-1758 (-fa on|off|auto)
FA_VALUES = ["on", "off", "auto"]

# speculative type CLASSES (the serving layer splits MTP/draft from ngram —
# batch-first design §1.1/§1.4). The two classes carry DIFFERENT policy:
#   DRAFT types (draft-*) carry the MTP attribution policy — bimodal sampling
#     (temp0/seed1234 pins), the throwaway warmup-lead, --spec-draft-n-max
#     (results/2026-12-08-mtp-attribution/README.md §Implications);
#   NGRAM types (ngram-*) carry the per-instance ngram-map guardrails — the map
#     is per-server-instance state (mixing workload classes cross-contaminates
#     it), so warm-map disclosure / first-request stamping / draft-length
#     guidance apply (results/ngram-product/serving-profile-design.md §4), and
#     the --spec-ngram-mod-* param flags are profile-reachable
#     (common/arg.cpp:4367-4387). --spec-default (common/arg.cpp:4847-4856) is
#     SELF-CONTAINED: it pushes ngram-mod AND sets 24/48/64 in one flag, so the
#     spec_preset sugar single-sources the preset (never restates the triple).
DRAFT_TYPES = {"draft-simple", "draft-eagle3", "draft-mtp", "draft-dflash",
               "draft-dspark", "draft-dflash2", "draft-lilicorr"}
NGRAM_TYPES = {"ngram-simple", "ngram-map-k", "ngram-map-k4v", "ngram-mod",
               "ngram-cache"}

# Measured servable total-KV ceilings per KV tier — the capacity map's frontier
# (docs/BATCH-FIRST-DESIGN-20261216.md §1.3; results/sparse-fa-w4-ext/
# FRONTIER-MAP.md f16 >196,608 <=262,144 / 286,720 INFEASIBLE; results/kv-quant/
# q8_0 measured max 286,720; results/kv-q4/ q4_0 ceiling 393,216 = 1.5x f16).
# ctx_size is the TOTAL (the server splits it across -np slots: per-slot =
# ctx/np, MEASURED), so it already carries the np factor. ctx_size beyond the
# tier's measured ceiling is the honest wall (the spec/long-ctx-budget rule);
# tiers without a measured frontier are not ceiling-checked (honest: unmeasured).
KV_CTX_CEILING = {"f16": 262144, "q8_0": 286720, "q4_0": 393216}

# SYCL env knobs the serving layer is allowed to set. Each carries its pin
# citation; `status` tracks who has validated it for SERVING (the kernel-fusion
# workstream validates bench-path first — docs/KERNEL-FUSION.md §6 path A).
ENV_KNOBS = {
    "GGML_SYCL_ENABLE_GRAPH": {
        "cite": "ggml/src/ggml-sycl/ggml-sycl.cpp:442 (env-gated, compile-time "
                "GGML_SYCL_GRAPH=ON; +10-15% tg128 measured on bench path, "
                "docs/KERNEL-FUSION.md §2 option 3)",
        "values": ["0", "1"],
    },
    "GGML_SYCL_BMG_VRAM_CHECK": {
        "cite": "ggml/src/ggml-sycl/common.cpp:152-186 (BMG VRAM overflow guard; "
                "'1' in every baseline arm log — docs/QWEN4-SEMANTICS.md §7)",
        "values": ["0", "1"],
    },
    "GGML_SYCL_SPARSE_FA": {
        "cite": "W4 sparse-FA MASTER enable; default ON (zero-config) since "
                "PR #90 (results/sparse-fa-w4-master-flip/README.md §1-2; gate "
                "chain: master=FIRING gate fattn-sparse.cpp:472, _T=VARIANT). "
                "Batch-class load-bearing (results/sparse-fa-w4-ext/ campaign "
                "table); GGML_SYCL_SPARSE_FA=0 is the W4-isolate override.",
        "values": ["0", "1"],
    },
    "GGML_MOE_PERSISTENT": {
        "cite": "persistent MoE decode core (GGML_OP_MOE_PERSISTENT); default "
                "OFF — env read at src/llama-context.cpp:347, emission gated at "
                "src/llama-graph.cpp:2464-2490 (decode n_tokens==1). B=1 serving "
                "measured NO-GO (-6.7%, results/persistent-engine-core/); the "
                "B>1 re-evaluation is the batch-first lane's headline cell "
                "(design §1.2, firing-census gated). Ships available, never "
                "defaulted on (docs/PRODUCT-CONSOLIDATION-20261216.md §1).",
        "values": ["0", "1"],
    },
}
ENV_STATUSES = ["pending", "validated", "rejected"]

# qwen4exp model-gate facts (cited in rule messages):
#   LLM_ARCH_QWEN4EXP -> LLAMA_ROPE_TYPE_IMROPE   (src/llama-model.cpp:3983-3989)
#   n_pos_per_embd() = GGML_MROPE_SECTIONS(4) for MROPE/IMROPE
#                                                (src/llama-hparams.cpp:300-303,
#                                                 ggml/include/ggml.h:83)
#   llama_kv_cache::get_can_shift() = false when n_pos_per_embd() > 1
#                                                (src/llama-kv-cache.cpp:1244-1252)
#   llama_memory_hybrid::get_can_shift() delegates to mem_attn
#                                                (src/llama-memory-hybrid.cpp:136-139)
#   qwen4exp always builds llama_memory_hybrid_idx
#                                                (src/models/qwen4exp.cpp:466-470)
#   => llama_memory_can_shift() false => server ignores --cache-reuse with a
#      warning (tools/server/server-context.cpp:4119-4127). Exact common-prefix
#      reuse (cache_prompt) is NOT gated (server-context.cpp:4100-4104).
QWEN4EXP_ARCH = "qwen4exp"
QWEN4EXP_GATE_CITE = (
    "qwen4exp rope is IMROPE (src/llama-model.cpp:3983-3989) -> n_pos_per_embd()"
    "=4 (src/llama-hparams.cpp:300-303) -> llama_kv_cache::get_can_shift()=false "
    "(src/llama-kv-cache.cpp:1244-1252) via llama_memory_hybrid "
    "(src/llama-memory-hybrid.cpp:136-139); the server then ignores --cache-reuse "
    "(tools/server/server-context.cpp:4119-4127). Exact common-prefix reuse "
    "(cache_prompt) is not gated (server-context.cpp:4100-4104)."
)

# ------------------------------------------------------------------ schema ---
# Strict: unknown keys at any level are errors (typo guard). Optional keys are
# listed explicitly; `nullable` marks keys that accept null.

SECTIONS = {
    "model": {
        "required": ["arch", "path", "ngl", "tensor_overrides"],
        "optional": ["family"],
        "nullable": [],
        "types": {"arch": str, "family": str, "path": str, "ngl": int,
                  "tensor_overrides": list},
    },
    "server": {
        "required": ["host", "port", "ctx_size", "n_parallel", "n_batch",
                     "n_ubatch", "fa", "kv_type_k", "kv_type_v", "jinja",
                     "metrics", "slot_save_path", "sampling_pins"],
        "optional": ["ctx_per_slot"],
        "nullable": ["slot_save_path", "ctx_per_slot"],
        "types": {"host": str, "port": int, "ctx_size": int,
                  "n_parallel": int,
                  "n_batch": int, "n_ubatch": int, "fa": str,
                  "kv_type_k": str, "kv_type_v": str, "jinja": bool,
                  "metrics": bool, "slot_save_path": str, "sampling_pins": bool,
                  "ctx_per_slot": int},
    },
    "speculative": {
        # draft_n_max/cache_type_k are DRAFT-class fields (MTP attribution);
        # ngram-class profiles carry n_match/n_min/n_max or spec_preset instead
        # (batch-first design §1.4; serving-profile-design.md §2.1). The
        # validation rules scope each field to its class (spec/draft-*).
        "required": ["enabled", "type"],
        "optional": ["draft_n_max", "cache_type_k", "n_match", "n_min",
                     "n_max", "spec_preset"],
        "nullable": ["draft_n_max", "cache_type_k", "n_match", "n_min",
                     "n_max", "spec_preset"],
        "types": {"enabled": bool, "type": str, "draft_n_max": int,
                  "cache_type_k": str, "n_match": int, "n_min": int,
                  "n_max": int, "spec_preset": str},
    },
    "sampling_policy": {
        "required": ["pin_temperature", "pin_seed", "cache_prompt_default",
                     "n_predict_max", "stamp_fields"],
        "optional": [],
        "nullable": [],
        "types": {"pin_temperature": (int, float), "pin_seed": int,
                  "cache_prompt_default": bool, "n_predict_max": int,
                  "stamp_fields": list},
    },
    "warmup": {
        "required": ["server_warmup", "mtp_lead"],
        "optional": [],
        "nullable": [],
        "types": {"server_warmup": bool, "mtp_lead": dict},
    },
    "context_tiers": {
        "required": ["device_kv", "host_kv", "ssd_state", "expert_cache",
                     "prefix_reuse"],
        "optional": [],
        "nullable": [],
        "types": {"device_kv": dict, "host_kv": dict, "ssd_state": dict,
                  "expert_cache": dict, "prefix_reuse": dict},
    },
    "env": {"required": [], "optional": [], "nullable": [], "types": {},
            "freeform": True},  # dict of knob -> {value, status}
}

TOP_REQUIRED = ["schema_version", "profile", "description", "model", "server",
                "speculative", "sampling_policy", "warmup", "context_tiers",
                "env"]
TOP_OPTIONAL = ["provenance", "notes"]


# ----------------------------------------------------------------- helpers ---

def load_pinned_flags():
    """Load the pinned flag table (flag name -> {file,line}); verify provenance."""
    if not os.path.exists(PINNED_ARGS):
        return None, "pinned flag table missing: %s" % PINNED_ARGS
    with open(PINNED_ARGS) as f:
        tab = json.load(f)
    pin = tab.get("provenance", {}).get("pin", "")
    if not pin.startswith("b12992"):
        return None, "pinned flag table provenance drift: pin=%r" % pin
    return set(tab["flags"].keys()), None


def load_profile(path):
    with open(path) as f:
        prof = yaml.safe_load(f)
    if not isinstance(prof, dict):
        raise ValueError("profile root must be a mapping: %s" % path)
    return prof


def _is_null(v):
    return v is None


def _check_section(prof, name, probs):
    """Schema-check one section. Returns the section dict (possibly {})."""
    spec = SECTIONS[name]
    sec = prof.get(name)
    if sec is None:
        if name in TOP_REQUIRED:
            probs.append(("ERROR", "schema/missing",
                          "missing required section '%s'" % name))
        return {}
    if not isinstance(sec, dict):
        probs.append(("ERROR", "schema/type",
                      "section '%s' must be a mapping" % name))
        return {}
    if spec.get("freeform"):
        return sec
    allowed = set(spec["required"]) | set(spec["optional"])
    for k in sec:
        if k not in allowed:
            probs.append(("ERROR", "schema/unknown-key",
                          "section '%s': unknown key '%s' (strict schema — "
                          "typo guard)" % (name, k)))
    for k in spec["required"]:
        if k not in sec:
            probs.append(("ERROR", "schema/missing-key",
                          "section '%s': missing required key '%s'" % (name, k)))
    for k, t in spec["types"].items():
        if k in sec and sec[k] is not None and not isinstance(sec[k], t):
            # bool is a subclass of int in python — guard ints
            if t is int and isinstance(sec[k], bool):
                probs.append(("ERROR", "schema/type",
                              "section '%s': key '%s' must be int, got bool"
                              % (name, k)))
            elif t is not int and not isinstance(sec[k], t):
                probs.append(("ERROR", "schema/type",
                              "section '%s': key '%s' must be %s, got %r"
                              % (name, k, t, sec[k])))
    return sec


def _check_nested(prof, path, required, types, probs):
    """Check a nested mapping (mtp_lead / tier sub-blocks)."""
    sec = prof
    for p in path:
        if not isinstance(sec, dict) or p not in sec:
            probs.append(("ERROR", "schema/missing-key",
                          "missing '%s'" % ".".join(path)))
            return None
        sec = sec[p]
    if not isinstance(sec, dict):
        probs.append(("ERROR", "schema/type", "'%s' must be a mapping"
                      % ".".join(path)))
        return None
    for k in required:
        if k not in sec:
            probs.append(("ERROR", "schema/missing-key",
                          "'%s': missing required key '%s'"
                          % (".".join(path), k)))
    for k, t in types.items():
        if k in sec and sec[k] is not None and not isinstance(sec[k], t):
            probs.append(("ERROR", "schema/type",
                          "'%s.%s' must be %s, got %r"
                          % (".".join(path), k, t, sec[k])))
    return sec


# --------------------------------------------------------------- validation ---

def validate_profile(prof, pinned_flags=None):
    """Strict schema + policy validation. Returns [(severity, rule, message)].

    severity ERROR = build-blocking; WARN = policy note (non-blocking).
    Rule ids are stable (tests key off them).
    """
    probs = []

    # --- top level ---
    if not isinstance(prof, dict):
        return [("ERROR", "schema/type", "profile root must be a mapping")]
    for k in prof:
        if k not in TOP_REQUIRED and k not in TOP_OPTIONAL:
            probs.append(("ERROR", "schema/unknown-key",
                          "unknown top-level key '%s' (strict schema)" % k))
    for k in TOP_REQUIRED:
        if k not in prof:
            probs.append(("ERROR", "schema/missing",
                          "missing required top-level key '%s'" % k))
    if prof.get("schema_version") != SCHEMA_VERSION:
        probs.append(("ERROR", "schema/version",
                      "schema_version must be %d, got %r"
                      % (SCHEMA_VERSION, prof.get("schema_version"))))

    # --- sections ---
    model = _check_section(prof, "model", probs)
    server = _check_section(prof, "server", probs)
    spec = _check_section(prof, "speculative", probs)
    samp = _check_section(prof, "sampling_policy", probs)
    warm = _check_section(prof, "warmup", probs)
    tiers = _check_section(prof, "context_tiers", probs)
    env = _check_section(prof, "env", probs)

    # --- model rules ---
    if model:
        arch = model.get("arch")
        path_ = model.get("path")
        ngl = model.get("ngl")
        ovr = model.get("tensor_overrides")
        if isinstance(path_, str) and not path_.strip():
            probs.append(("ERROR", "model/path", "model.path must be non-empty"))
        if isinstance(ngl, int) and not isinstance(ngl, bool) and ngl < 0:
            probs.append(("ERROR", "model/ngl", "model.ngl must be >= 0"))
        if isinstance(ovr, list):
            for o in ovr:
                if not isinstance(o, str) or "=" not in o or not o.split("=", 1)[1]:
                    probs.append(("ERROR", "model/override",
                                  "tensor_overrides entry %r not 'pattern=BUFT' "
                                  "(parser: common/arg.cpp:229-261)" % (o,)))
            # PLE serving convention (docs/ENGINE-SLICE.md §3.4): the UD split
            # set's PLE table is placed explicitly when serving.
            if arch == QWEN4EXP_ARCH and isinstance(path_, str) \
                    and "Qwen4" in path_ \
                    and not any(o.startswith("per_layer_token_embd=") for o in ovr):
                probs.append(("WARN", "model/ple-convention",
                              "Qwen4 model without a per_layer_token_embd=* "
                              "override — serving convention is "
                              "'-ot per_layer_token_embd=CPU' "
                              "(docs/ENGINE-SLICE.md §3.4, common/arg.cpp:2740-2744)"))

    # --- server rules ---
    if server:
        port = server.get("port")
        if isinstance(port, int) and not isinstance(port, bool) and not (1 <= port <= 65535):
            probs.append(("ERROR", "server/port", "port %r out of 1-65535" % port))
        ctx = server.get("ctx_size")
        if isinstance(ctx, int) and not isinstance(ctx, bool) and ctx < 512:
            probs.append(("ERROR", "server/ctx", "ctx_size %r < 512 sanity floor" % ctx))
        nb, nUB = server.get("n_batch"), server.get("n_ubatch")
        if isinstance(nb, int) and isinstance(nUB, int) \
                and not isinstance(nb, bool) and not isinstance(nUB, bool):
            if nb < 32 or nUB < 32:
                probs.append(("ERROR", "server/batch-floor",
                              "n_batch/n_ubatch must be >= 32 for BLAS "
                              "(common/common.h:480-481)"))
            if nUB > nb:
                probs.append(("ERROR", "server/batch-order",
                              "n_ubatch (%d) > n_batch (%d) — physical exceeds "
                              "logical" % (nUB, nb)))
        fa = server.get("fa")
        if isinstance(fa, str) and fa not in FA_VALUES:
            probs.append(("ERROR", "server/fa",
                          "-fa %r not in %s (common/arg.cpp:1746-1758)"
                          % (fa, FA_VALUES)))
        for k in ("kv_type_k", "kv_type_v"):
            v = server.get(k)
            if isinstance(v, str) and v not in KV_TYPES:
                probs.append(("ERROR", "server/kv-type",
                              "%s %r not a supported KV cache type %s "
                              "(common/arg.cpp:281-292)" % (k, v, KV_TYPES)))
        # ctx-split-explicit validation (design §1.3 — the highest-value schema
        # addition of the batch family). This tree's server SPLITS --ctx-size
        # across -np slots (per-slot = ctx/np, MEASURED: results/ngram-product/
        # README.md campaign N attempt-1 — the n32 legs at --ctx-size 32768 -np 2
        # 400'd with "exceeds the available context size (16384 tokens)"). A
        # multi-slot profile states ctx_per_slot explicitly and the product is
        # validated here; a profile that leaves the split implicit silently
        # serves ctx/np per slot (the recorded trap class).
        np_ = server.get("n_parallel")
        cps = server.get("ctx_per_slot")
        if isinstance(np_, int) and not isinstance(np_, bool) and np_ > 1:
            if isinstance(cps, int) and not isinstance(cps, bool):
                if isinstance(ctx, int) and not isinstance(ctx, bool) \
                        and ctx != cps * np_:
                    probs.append(("ERROR", "server/ctx-split",
                                  "ctx_size=%r != ctx_per_slot(%r) x n_parallel(%r)"
                                  " = %r — the server splits --ctx-size across -np "
                                  "slots (per-slot = ctx/np, MEASURED; "
                                  "serving-profile-design.md §3.2). The per-slot "
                                  "geometry must be ctx_size / n_parallel."
                                  % (ctx, cps, np_, cps * np_)))
            else:
                probs.append(("WARN", "server/multi-slot",
                              "n_parallel=%d > 1 without an explicit ctx_per_slot — "
                              "the server splits --ctx-size across slots (per-slot "
                              "= ctx_size/%d, MEASURED). State ctx_per_slot "
                              "explicitly so the per-slot geometry is reviewable "
                              "at build time (design §1.3; the batch family's "
                              "profiles all carry it)." % (np_, np_)))
        elif isinstance(np_, int) and not isinstance(np_, bool) and np_ == 1 \
                and isinstance(cps, int) and not isinstance(cps, bool) \
                and isinstance(ctx, int) and not isinstance(ctx, bool) \
                and ctx != cps:
            probs.append(("ERROR", "server/ctx-split",
                          "np=1: ctx_size=%r != ctx_per_slot=%r" % (ctx, cps)))
        # spec/long-ctx-budget (design §5.4 guardrail): ctx beyond the MEASURED
        # servable total-KV frontier for the KV tier is the honest wall. ctx_size
        # is the TOTAL — it already carries the np factor (the server splits it
        # per slot), so the comparison is direct; the citation chain is the
        # capacity map (PRE-REG §9-style arithmetic: design §1.3 grid +
        # results/sparse-fa-w4-ext/FRONTIER-MAP.md + results/kv-quant/ +
        # results/kv-q4/). Tiers without a measured frontier are not checked.
        kt = server.get("kv_type_k")
        if isinstance(kt, str) and kt in KV_CTX_CEILING and isinstance(ctx, int) \
                and not isinstance(ctx, bool) and ctx > KV_CTX_CEILING[kt]:
            probs.append(("ERROR", "spec/long-ctx-budget",
                          "ctx_size=%r exceeds the measured servable total-KV "
                          "frontier for KV tier %s (%s tokens; results/"
                          "sparse-fa-w4-ext/FRONTIER-MAP.md + results/kv-quant/ + "
                          "results/kv-q4/ via design §1.3). ctx_size is the TOTAL "
                          "(np factor included — per-slot = ctx/np). Beyond the "
                          "frontier = the honest wall: the cell is INFEASIBLE "
                          "until a measured load proves otherwise (no "
                          "extrapolation beyond the frontier)."
                          % (ctx, kt, KV_CTX_CEILING[kt])))
        ssp = server.get("slot_save_path")
        if ssp is not None and not isinstance(ssp, str):
            probs.append(("ERROR", "server/slot-save-path",
                          "slot_save_path must be a string or null"))
        elif isinstance(ssp, str) and ssp and not (ssp.startswith("/") or ssp.startswith("~")):
            probs.append(("ERROR", "server/slot-save-path",
                          "slot_save_path %r must be absolute or ~-rooted "
                          "(server requires an existing directory at startup: "
                          "common/arg.cpp:3683-3692)" % ssp))

    # --- speculative rules (CLASS-SCOPED: DRAFT vs NGRAM — batch-first design
    # §1.1/§1.4. The draft class carries the MTP attribution policy; the ngram
    # class carries the per-instance map guardrails + the ngram-mod params.) ---
    mtp_on = bool(spec.get("enabled")) if spec else False
    spec_class = None  # "draft" | "ngram" | None
    if spec:
        st = spec.get("type")
        if mtp_on:
            if not isinstance(st, str) or st not in SPEC_TYPES:
                probs.append(("ERROR", "spec/type",
                              "speculative.type %r not a known speculative type "
                              "%s (common/speculative.cpp:73-85)" % (st, SPEC_TYPES)))
            elif st in DRAFT_TYPES:
                spec_class = "draft"
            elif st in NGRAM_TYPES:
                spec_class = "ngram"
        if mtp_on and spec_class == "draft":
            dn = spec.get("draft_n_max")
            if dn is None or not isinstance(dn, int) or isinstance(dn, bool) or dn < 0:
                probs.append(("ERROR", "spec/draft-n-max",
                              "draft-class speculative requires draft_n_max int >= 0 "
                              "(common/arg.cpp:4223-4231; default 3 "
                              "common/common.h:346)"))
            # MTP sampling policy (attribution record §Implications 1):
            # serving ships MTP with pinned sampling temp0/seed1234.
            if not (isinstance(samp, dict) and samp.get("pin_temperature") is not None
                    and samp.get("pin_seed") is not None):
                probs.append(("ERROR", "spec/sampling-pin",
                              "MTP enabled but sampling_policy pins missing — "
                              "stock MTP is bimodal; serving must pin "
                              "temperature=0/seed=1234 "
                              "(results/2026-12-08-mtp-attribution/README.md "
                              "§Implications 1)"))
            if not (isinstance(warm, dict)
                    and isinstance(warm.get("mtp_lead"), dict)
                    and warm["mtp_lead"].get("enabled")):
                probs.append(("WARN", "spec/warmup-lead",
                              "MTP enabled but the throwaway warmup-lead "
                              "generation is disabled — the within-session "
                              "rising trend (E3) is an unverified mitigation "
                              "lead; keep it enabled for serving "
                              "(results/2026-12-08-mtp-attribution/README.md "
                              "§Implications 1)"))
        if mtp_on and spec_class == "ngram":
            # ngram param/preset rules (serving-profile-design.md §2.3 value-domain):
            preset = spec.get("spec_preset")
            params = {k: spec.get(k) for k in ("n_match", "n_min", "n_max")}
            explicit = sorted(k for k, v in params.items() if v is not None)
            if preset is not None and explicit:
                probs.append(("ERROR", "spec/preset-conflict",
                              "spec_preset=%r AND explicit ngram params %s in one "
                              "profile — single-source the preset (the builder "
                              "emits --spec-default; restating the triple in two "
                              "places is the drift class; "
                              "serving-profile-design.md §2.1/§2.3)"
                              % (preset, explicit)))
            if preset is not None and preset != "default":
                probs.append(("ERROR", "spec/preset-value",
                              "spec_preset %r not 'default' — the only tree preset "
                              "is --spec-default (common/arg.cpp:4847-4856: it "
                              "self-contains ngram-mod + 24/48/64)" % preset))
            bad_params = [k for k, v in params.items()
                          if v is not None and (not isinstance(v, int)
                                                or isinstance(v, bool) or v < 1)]
            if bad_params:
                probs.append(("ERROR", "spec/ngram-params",
                              "ngram params %s must be ints >= 1 (the tree's own "
                              "sanity class; serving-profile-design.md §2.3)"
                              % bad_params))
            else:
                nmi, nma = params["n_min"], params["n_max"]
                if nmi is not None and nma is not None and nmi > nma:
                    probs.append(("ERROR", "spec/ngram-params",
                                  "n_min (%r) > n_max (%r) — the tree's sanity "
                                  "class (serving-profile-design.md §2.3)"
                                  % (nmi, nma)))
                if explicit and st != "ngram-mod":
                    probs.append(("ERROR", "spec/ngram-params",
                                  "explicit ngram params on type %r — the "
                                  "--spec-ngram-mod-* flags belong to ngram-mod "
                                  "(common/arg.cpp:4367-4387); other ngram types "
                                  "run tree defaults" % st))
            # --- ngram guardrail rules (design §5.4; serving-profile-design.md
            # §4 rule table). The ngram map is PER-INSTANCE state: these are the
            # honest-surfacing policy notes every ngram-spec profile carries.
            probs.append(("WARN", "spec/warm-map-disclosure",
                          "ngram-spec profile on a persistent instance: disclose "
                          "the first-request (cold map) vs steady-state (warm map) "
                          "split — the map persists across requests; cold "
                          "first-request is NEGATIVE at every measured size "
                          "(results/ngram-product/README.md campaign L finding 2; "
                          "design §2.3 item 4)"))
            probs.append(("WARN", "spec/json-collapse-note",
                          "JSON-tool-call-heavy endpoint + ngram spec: the collapse "
                          "class is measured (+2.33% neutral, acceptance 0.500; "
                          "results/ngram-product/README.md campaign P3; the "
                          "escape-token class-break #33299 is the follow-up "
                          "lever). Detection heuristic: acceptance < 0.6 OR mean "
                          "draft < 8 tok with no speedup (HEURISTIC label)"))
            probs.append(("WARN", "spec/first-request-stamp",
                          "measurement/harness runs on ngram-spec profiles must "
                          "stamp map state per request (cold rep-1 vs warm rep-2+; "
                          "the request body + map warmth are experimental "
                          "variables — serving-profile-design.md §4)"))
            probs.append(("INFO", "spec/moe-draft-length",
                          "MoE draft-length guidance (dispatch-bound): LONGER "
                          "drafts win — measured n_max 64 (+251.6%) > 48-k4v "
                          "(+177%) > 7 (+62.5%); the def preset (24/48/64) is the "
                          "product preset (results/ngram-product/README.md "
                          "campaign S; serving-profile-design.md §4)"))
        ctk = spec.get("cache_type_k")
        if ctk is not None and (not isinstance(ctk, str) or ctk not in KV_TYPES):
            probs.append(("ERROR", "spec/kv-type",
                          "speculative.cache_type_k %r not in %s "
                          "(common/arg.cpp:4173-4182)" % (ctk, KV_TYPES)))

    # --- sampling policy rules ---
    if samp:
        pins = server.get("sampling_pins") if isinstance(server, dict) else None
        pt, ps = samp.get("pin_temperature"), samp.get("pin_seed")
        if pins and (pt is None or ps is None):
            probs.append(("ERROR", "sampling/pin-required",
                          "server.sampling_pins=true requires "
                          "pin_temperature/pin_seed"))
        if spec_class == "draft" and mtp_on \
                and isinstance(pt, (int, float)) and not isinstance(pt, bool) \
                and pt != 0:
            probs.append(("WARN", "sampling/mtp-temp",
                          "MTP-on profile pins temperature=%r != 0 — measured "
                          "healthy MTP runs are greedy (temp 0); stochastic "
                          "bodies change the economics (E2, attribution record)"
                          % pt))
        if samp.get("cache_prompt_default") is True and spec_class == "draft":
            probs.append(("WARN", "sampling/cache-prompt",
                          "cache_prompt_default=true with MTP on: prefix reuse "
                          "is fine for serving, but determinism/measurement "
                          "runs must send cache_prompt=false per request "
                          "(scripts/eval_harness.py run_greedy; "
                          "docs/ENGINE-SLICE.md §5.1)"))
        ns = samp.get("stamp_fields")
        if isinstance(ns, list):
            need = {"temperature", "seed", "cache_prompt", "n_predict"}
            missing = need - set(ns)
            if missing:
                probs.append(("WARN", "sampling/stamp-fields",
                              "stamp_fields missing %s — the request body is an "
                              "experimental variable; stamp all of it with every "
                              "MTP measurement (attribution record §Implications 4)"
                              % sorted(missing)))

    # --- warmup rules ---
    if warm and isinstance(warm.get("mtp_lead"), dict):
        ml = warm["mtp_lead"]
        npred = ml.get("n_predict")
        if not isinstance(npred, int) or isinstance(npred, bool) or npred < 1:
            probs.append(("ERROR", "warmup/lead",
                          "mtp_lead.n_predict must be an int >= 1"))
        if not isinstance(ml.get("prompt"), str) or not ml.get("prompt"):
            probs.append(("ERROR", "warmup/lead",
                          "mtp_lead.prompt must be a non-empty string"))

    # --- context tier rules ---
    if tiers:
        pr = tiers.get("prefix_reuse")
        if isinstance(pr, dict):
            chunks = pr.get("kv_shift_chunks")
            arch = model.get("arch") if isinstance(model, dict) else None
            if isinstance(chunks, int) and not isinstance(chunks, bool):
                if chunks > 0:
                    if arch == QWEN4EXP_ARCH:
                        probs.append(("ERROR", "tiers/cache-reuse-gate",
                                      "prefix_reuse.kv_shift_chunks=%d > 0 on a "
                                      "%s profile, but KV-shift cache reuse is "
                                      "gated off for this model: %s"
                                      % (chunks, arch, QWEN4EXP_GATE_CITE)))
                    else:
                        probs.append(("WARN", "tiers/cache-reuse-gate",
                                      "kv_shift_chunks=%d on arch %r — verify "
                                      "llama_memory_can_shift() for that arch "
                                      "before relying on it "
                                      "(src/llama-kv-cache.cpp:1244-1252)"
                                      % (chunks, arch)))
                if not pr.get("exact"):
                    probs.append(("WARN", "tiers/prefix-exact",
                                  "prefix_reuse.exact=false — exact common-prefix "
                                  "reuse (cache_prompt) is the only reuse path "
                                  "available on qwen4exp today "
                                  "(server-context.cpp:4100-4104)"))
        ssd = tiers.get("ssd_state")
        ssp = server.get("slot_save_path") if isinstance(server, dict) else None
        if isinstance(ssd, dict) and ssd.get("enabled") and not ssp:
            probs.append(("ERROR", "tiers/ssd-needs-path",
                          "ssd_state.enabled requires server.slot_save_path "
                          "(common/arg.cpp:3683-3692; the slots save/restore "
                          "actions error without it: "
                          "tools/server/server-context.cpp:5854-5856)"))
        if isinstance(ssp, str) and ssp and isinstance(ssd, dict) \
                and not ssd.get("enabled"):
            probs.append(("WARN", "tiers/ssd-inconsistent",
                          "slot_save_path set but ssd_state.enabled=false — "
                          "the save/restore endpoints stay disabled"))
        hk = tiers.get("host_kv")
        if isinstance(hk, dict) and hk.get("enabled"):
            probs.append(("WARN", "tiers/host-kv",
                          "host_kv.enabled -> -nkvo/--no-kv-offload "
                          "(common/arg.cpp:2411-2414): KV lives in host RAM — "
                          "per-token KV reads cross PCIe; only sound for "
                          "contexts that exceed the device at low concurrency "
                          "(docs/SERVING.md §5)"))
        ec = tiers.get("expert_cache")
        if isinstance(ec, dict):
            mib = ec.get("mib")
            cs = ec.get("cpu_share")
            if isinstance(mib, int) and not isinstance(mib, bool) and mib < 0:
                probs.append(("ERROR", "tiers/expert-cache",
                              "expert_cache.mib must be >= 0 "
                              "(common/arg.cpp:2764-2772)"))
            if cs is not None and (not isinstance(cs, (int, float))
                                   or isinstance(cs, bool) or not (0.0 <= cs <= 1.0)):
                probs.append(("ERROR", "tiers/expert-cache",
                              "expert_cache.cpu_share must be in [0,1] "
                              "(common/arg.cpp:2774-2783)"))

    # --- env rules ---
    if isinstance(env, dict):
        for knob, val in env.items():
            if knob not in ENV_KNOBS:
                probs.append(("ERROR", "env/unknown-knob",
                              "env knob %r not in the serving allowlist %s "
                              "(citations in serving_config.py ENV_KNOBS)"
                              % (knob, sorted(ENV_KNOBS))))
                continue
            if not isinstance(val, dict) or "value" not in val or "status" not in val:
                probs.append(("ERROR", "env/shape",
                              "env.%s must be {value, status}" % knob))
                continue
            v, st = val.get("value"), val.get("status")
            if v not in ENV_KNOBS[knob]["values"]:
                probs.append(("ERROR", "env/value",
                              "env.%s value %r not in %s (%s)"
                              % (knob, v, ENV_KNOBS[knob]["values"],
                                 ENV_KNOBS[knob]["cite"])))
            if st not in ENV_STATUSES:
                probs.append(("ERROR", "env/status",
                              "env.%s status %r not in %s" % (knob, st, ENV_STATUSES)))
            elif st == "pending" and v == "1":
                probs.append(("WARN", "env/pending-enable",
                              "env.%s=1 with status=pending — enabling an "
                              "unvalidated knob for serving; %s"
                              % (knob, ENV_KNOBS[knob]["cite"])))

    # --- flag lint (built command must not invent flags) ---
    if pinned_flags is not None and not any(s == "ERROR" for s, _, _ in probs):
        try:
            built = build_profile(prof, pinned_flags=pinned_flags,
                                  validate_first=False)
            for fl in built["argv"]:
                if fl.startswith("--") or (fl.startswith("-") and len(fl) == 2):
                    if fl not in pinned_flags:
                        probs.append(("ERROR", "lint/invented-flag",
                                      "constructed flag %r not in the pinned "
                                      "arg table (no invented flags)" % fl))
        except Exception as e:  # build failure surfaces via its own validation
            probs.append(("ERROR", "lint/build", "build failed during lint: %s" % e))

    return probs


# -------------------------------------------------------------------- build ---

def build_profile(prof, pinned_flags=None, validate_first=True):
    """Profile -> launch plan dict. Deterministic.

    Returns {argv, env, request_policy, warmup, notes, warnings, errors}.
    argv excludes the binary (the launcher prepends $BIN/llama-server) and
    expands ~ in paths (os.path.expanduser) so the plan is host-portable.
    """
    if validate_first:
        probs = validate_profile(prof, pinned_flags)
        errors = [p for p in probs if p[0] == "ERROR"]
        if errors:
            raise ValueError("profile has %d blocking error(s): %s"
                             % (len(errors), errors[0][2]))
    else:
        probs = []

    model = prof["model"]
    server = prof["server"]
    spec = prof["speculative"]
    samp = prof["sampling_policy"]
    warm = prof["warmup"]
    tiers = prof["context_tiers"]

    argv = []

    def add(*items):
        for it in items:
            argv.append(str(it))

    # order mirrors engine_slice.sh build_args (the verified slice command,
    # docs/ENGINE-SLICE.md §4) so slice-parity profiles reproduce it exactly.
    add("-m", os.path.expanduser(model["path"]))
    add("-ngl", model["ngl"])
    add("--ctx-size", server["ctx_size"])
    add("-fa", server["fa"])
    add("--cache-type-k", server["kv_type_k"])
    add("--cache-type-v", server["kv_type_v"])
    add("-np", server["n_parallel"])
    add("-b", server["n_batch"])
    add("-ub", server["n_ubatch"])
    if model.get("tensor_overrides"):
        add("-ot", ",".join(model["tensor_overrides"]))
    if spec.get("enabled"):
        st = spec.get("type")
        preset = spec.get("spec_preset")
        if preset == "default":
            # single-source the def preset: --spec-default is SELF-CONTAINED
            # (common/arg.cpp:4847-4856 pushes ngram-mod AND sets 24/48/64 in
            # one flag) — never restate the triple in two places
            # (serving-profile-design.md §2.1).
            add("--spec-default")
        elif st in NGRAM_TYPES:
            add("--spec-type", st)
            if st == "ngram-mod":
                # the ngram-mod param triple (common/arg.cpp:4367-4387)
                if spec.get("n_match") is not None:
                    add("--spec-ngram-mod-n-match", spec["n_match"])
                if spec.get("n_min") is not None:
                    add("--spec-ngram-mod-n-min", spec["n_min"])
                if spec.get("n_max") is not None:
                    add("--spec-ngram-mod-n-max", spec["n_max"])
            # other ngram types: --spec-type only (their param-flag families are
            # not profile-reachable in this increment — scope rule)
        else:  # draft/MTP class (the MTP-era shape, unchanged)
            add("--spec-type", st)
            if spec.get("draft_n_max") is not None:
                add("--spec-draft-n-max", spec["draft_n_max"])
            if spec.get("cache_type_k"):
                add("--spec-draft-type-k", spec["cache_type_k"])
    if server.get("sampling_pins"):
        add("--temp", samp["pin_temperature"])
        add("--seed", samp["pin_seed"])
    pr = tiers.get("prefix_reuse") or {}
    if isinstance(pr.get("kv_shift_chunks"), int) and pr["kv_shift_chunks"] > 0:
        add("--cache-reuse", pr["kv_shift_chunks"])
    ssp = server.get("slot_save_path")
    if isinstance(ssp, str) and ssp:
        add("--slot-save-path", os.path.expanduser(ssp))
    if (tiers.get("host_kv") or {}).get("enabled"):
        add("--no-kv-offload")
    ec = tiers.get("expert_cache") or {}
    if isinstance(ec.get("mib"), int) and ec["mib"] > 0:
        add("--moe-cache-mib", ec["mib"])
        if ec.get("cpu_share") is not None:
            add("--moe-cache-cpu-share", ec["cpu_share"])
    if server.get("metrics"):
        add("--metrics")
    if server.get("jinja"):
        add("--jinja")
    add("--host", server["host"])
    add("--port", server["port"])

    # --- env policy ---
    env_exports = {}
    for knob in sorted((prof.get("env") or {}).keys()):
        env_exports[knob] = str(prof["env"][knob]["value"])

    # --- request policy (the stamped experimental-variable contract) ---
    mtp_on = bool(spec.get("enabled"))
    spec_type_ = spec.get("type")
    spec_is_draft = mtp_on and spec_type_ in DRAFT_TYPES
    spec_is_ngram = mtp_on and spec_type_ in NGRAM_TYPES
    request_policy = {
        "temperature": samp["pin_temperature"] if mtp_on else None,
        "seed": samp["pin_seed"] if mtp_on else None,
        "cache_prompt_default": bool(samp.get("cache_prompt_default", False)),
        "n_predict_max": samp.get("n_predict_max"),
        "stamp_fields": list(samp.get("stamp_fields") or []),
        "policy_note": (
            "MTP-on: send temperature/seed per the pins (or rely on server "
            "defaults when sampling_pins=true); stamp temperature/seed/"
            "cache_prompt/n_predict with every logged generation — the request "
            "body is an experimental variable "
            "(results/2026-12-08-mtp-attribution/README.md §Implications 4)."
            if spec_is_draft else
            "ngram-spec: the ngram map is PER-INSTANCE state — stamp the "
            "request body AND the map-warmth state (cold rep-1 vs warm rep-2+) "
            "with every logged generation; measurement runs send "
            "cache_prompt=false per request (results/ngram-product/"
            "PRE-REGISTRATION.md §6/§10; design §3.3 KPI discipline)."
            if spec_is_ngram else
            "MTP-off: sampling policy is informational; stamp the request body "
            "anyway for cross-era comparability."),
        "tail_risk": (
            "stock MTP is bimodal: healthy when the GPU context is warm (9/9 "
            "runs 2026-12-08, +18-52% over controls), collapse mode ~0.4x tied "
            "to GPU-state context (post-unbind/bind, post-long-idle); mechanism "
            "UNVERIFIED — avoid first-MTP-after-long-idle, fire the warmup lead, "
            "keep the fused draft-verify kernel on the backlog "
            "(results/2026-12-08-mtp-attribution/README.md).") if spec_is_draft
            else None,
    }

    # --- warmup plan ---
    ml = warm.get("mtp_lead") or {}
    warmup_plan = {
        "server_warmup": bool(warm.get("server_warmup", True)),
        "mtp_lead": {
            "enabled": bool(ml.get("enabled", False)),
            "n_predict": ml.get("n_predict"),
            "prompt": ml.get("prompt"),
            "note": ("throwaway generation fired after /health and before real "
                     "traffic — the within-session rising trend (E3) is a lead, "
                     "not a verified fix" if ml.get("enabled") else None),
        },
    }

    notes = list(prof.get("notes") or [])
    warnings = ["%s: %s" % (r, m) for s, r, m in probs if s == "WARN"]
    errors = ["%s: %s" % (r, m) for s, r, m in probs if s == "ERROR"]

    # --- ctx-split geometry (design §1.3 — the batch family's schema addition) ---
    # The server SPLITS --ctx-size across -np slots (per-slot = ctx/np,
    # MEASURED). Exposed in the plan so the launch arithmetic is reviewable:
    # the per-slot context an operator actually gets at this geometry.
    np_ = server.get("n_parallel")
    ctx_ = server.get("ctx_size")
    ctx_split = {
        "ctx_size": ctx_,
        "n_parallel": np_,
        "ctx_per_slot": server.get("ctx_per_slot"),
        "per_slot_effective": (ctx_ // np_)
        if (isinstance(ctx_, int) and not isinstance(ctx_, bool)
            and isinstance(np_, int) and not isinstance(np_, bool) and np_ > 0)
        else None,
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "profile": prof.get("profile"),
        "argv": argv,
        "env": env_exports,
        "env_status": {k: prof["env"][k].get("status")
                       for k in prof.get("env", {})},
        "ctx_split": ctx_split,
        "request_policy": request_policy,
        "warmup": warmup_plan,
        "notes": notes,
        "warnings": warnings,
        "errors": errors,
    }


def render_plan(plan):
    """Human-readable launch plan (dry-run output)."""
    lines = []
    lines.append("# serving launch plan: profile=%s" % plan["profile"])
    lines.append("# argv (binary prepended by the launcher: $BIN/llama-server):")
    for i in range(0, len(plan["argv"]), 8):
        lines.append("  " + " ".join(plan["argv"][i:i + 8]))
    if plan["env"]:
        lines.append("# env:")
        for k in sorted(plan["env"]):
            lines.append("  %s=%s  (status=%s)"
                         % (k, plan["env"][k],
                            plan["env_status"].get(k, "?")))
    rp = plan["request_policy"]
    lines.append("# request policy:")
    lines.append("  temperature=%s seed=%s cache_prompt_default=%s "
                 "n_predict_max=%s" % (rp["temperature"], rp["seed"],
                                       rp["cache_prompt_default"],
                                       rp["n_predict_max"]))
    lines.append("  stamp_fields=%s" % rp["stamp_fields"])
    w = plan["warmup"]
    lines.append("  warmup: server=%s mtp_lead=%s(n_predict=%s)"
                 % (w["server_warmup"], w["mtp_lead"]["enabled"],
                    w["mtp_lead"]["n_predict"]))
    if rp["tail_risk"]:
        lines.append("  tail_risk: %s" % rp["tail_risk"])
    if plan["warnings"]:
        lines.append("# warnings:")
        lines.extend("  WARN %s" % w for w in plan["warnings"])
    return "\n".join(lines)


# --------------------------------------------------------------- self-check ---

def _synthetic(**over):
    """Minimal valid profile for self-check (slice-parity shaped)."""
    prof = {
        "schema_version": SCHEMA_VERSION,
        "profile": "synthetic",
        "description": "self-check fixture",
        "model": {"arch": QWEN4EXP_ARCH, "path": "~/models/m.gguf", "ngl": 99,
                  "tensor_overrides": ["per_layer_token_embd=CPU"]},
        "server": {"host": "127.0.0.1", "port": 8100, "ctx_size": 8192,
                   "n_parallel": 1, "n_batch": 2048, "n_ubatch": 512,
                   "fa": "on", "kv_type_k": "f16", "kv_type_v": "f16",
                   "jinja": True, "metrics": False, "slot_save_path": None,
                   "sampling_pins": False},
        "speculative": {"enabled": True, "type": "draft-mtp", "draft_n_max": 2,
                        "cache_type_k": None},
        "sampling_policy": {"pin_temperature": 0, "pin_seed": 1234,
                            "cache_prompt_default": False, "n_predict_max": 256,
                            "stamp_fields": ["temperature", "seed",
                                             "cache_prompt", "n_predict"]},
        "warmup": {"server_warmup": True,
                   "mtp_lead": {"enabled": True, "n_predict": 32,
                                "prompt": "Warmup."}},
        "context_tiers": {"device_kv": {"enabled": True},
                          "host_kv": {"enabled": False},
                          "ssd_state": {"enabled": False},
                          "expert_cache": {"mib": 0, "cpu_share": None},
                          "prefix_reuse": {"exact": True, "kv_shift_chunks": 0}},
        "env": {},
    }
    for k, v in over.items():
        prof[k] = v
    return prof


def self_check():
    """Internal unit checks (no GPU, no profile files). Returns [(name, ok, detail)]."""
    results = []

    def ck(name, fn):
        try:
            detail = fn()
            results.append((name, True, detail or ""))
        except AssertionError as e:
            results.append((name, False, str(e)))
        except Exception as e:
            results.append((name, False, "%s: %s" % (type(e).__name__, e)))

    pinned, _ = load_pinned_flags()

    def t_valid():
        probs = validate_profile(_synthetic(), pinned)
        errs = [p for p in probs if p[0] == "ERROR"]
        assert not errs, "valid synthetic profile rejected: %s" % errs
        return "0 errors"
    ck("valid_profile", t_valid)

    def t_unknown_key():
        p = _synthetic()
        p["servr"] = {}  # typo top-level
        rules = {r for s, r, _ in validate_profile(p, pinned) if s == "ERROR"}
        assert "schema/unknown-key" in rules, rules
        p2 = _synthetic()
        p2["server"]["prot"] = 1
        rules2 = {r for s, r, _ in validate_profile(p2, pinned) if s == "ERROR"}
        assert "schema/unknown-key" in rules2, rules2
        return "top-level + section unknown keys caught"
    ck("unknown_key", t_unknown_key)

    def t_missing_section():
        p = _synthetic()
        del p["context_tiers"]
        rules = {r for s, r, _ in validate_profile(p, pinned) if s == "ERROR"}
        assert "schema/missing" in rules, rules
        return "missing section caught"
    ck("missing_section", t_missing_section)

    def t_batch_order():
        p = _synthetic()
        p["server"]["n_ubatch"] = 4096
        rules = {r for s, r, _ in validate_profile(p, pinned) if s == "ERROR"}
        assert "server/batch-order" in rules, rules
        return "ubatch>batch caught"
    ck("batch_order", t_batch_order)

    def t_fa_value():
        p = _synthetic()
        p["server"]["fa"] = "yes"
        rules = {r for s, r, _ in validate_profile(p, pinned) if s == "ERROR"}
        assert "server/fa" in rules, rules
        return "bad -fa caught"
    ck("fa_value", t_fa_value)

    def t_kv_type():
        p = _synthetic()
        p["server"]["kv_type_k"] = "q9_0"
        rules = {r for s, r, _ in validate_profile(p, pinned) if s == "ERROR"}
        assert "server/kv-type" in rules, rules
        return "bad KV type caught"
    ck("kv_type", t_kv_type)

    def t_spec_type():
        p = _synthetic()
        p["speculative"]["type"] = "draft-mtp2"
        rules = {r for s, r, _ in validate_profile(p, pinned) if s == "ERROR"}
        assert "spec/type" in rules, rules
        return "bad speculative type caught"
    ck("spec_type", t_spec_type)

    def t_mtp_pin_required():
        p = _synthetic()
        p["sampling_policy"]["pin_seed"] = None
        rules = {r for s, r, _ in validate_profile(p, pinned) if s == "ERROR"}
        assert "spec/sampling-pin" in rules or "schema/type" in rules, rules
        return "MTP-without-pin caught"
    ck("mtp_pin_required", t_mtp_pin_required)

    def t_cache_reuse_gate():
        # qwen4exp: kv_shift_chunks > 0 must ERROR (can_shift gate)
        p = _synthetic()
        p["context_tiers"]["prefix_reuse"]["kv_shift_chunks"] = 256
        errs = {r for s, r, m in validate_profile(p, pinned)
                if s == "ERROR" and r == "tiers/cache-reuse-gate"}
        assert errs, "qwen4exp cache-reuse gate not enforced"
        # other arch: WARN only
        p2 = _synthetic()
        p2["model"]["arch"] = "llama"
        p2["context_tiers"]["prefix_reuse"]["kv_shift_chunks"] = 256
        warns = {r for s, r, _ in validate_profile(p2, pinned)
                 if s == "WARN" and r == "tiers/cache-reuse-gate"}
        assert warns, "non-qwen4exp cache-reuse not warned"
        return "gate enforced for qwen4exp, warned otherwise"
    ck("cache_reuse_gate", t_cache_reuse_gate)

    def t_ssd_needs_path():
        p = _synthetic()
        p["context_tiers"]["ssd_state"]["enabled"] = True
        rules = {r for s, r, _ in validate_profile(p, pinned) if s == "ERROR"}
        assert "tiers/ssd-needs-path" in rules, rules
        return "ssd-without-path caught"
    ck("ssd_needs_path", t_ssd_needs_path)

    def t_env_rules():
        p = _synthetic()
        p["env"] = {"GGML_SYCL_ENABLE_GRAPH": {"value": "1", "status": "pending"}}
        warns = {r for s, r, _ in validate_profile(p, pinned) if r == "env/pending-enable"}
        assert warns, "pending-enable warn missing"
        p["env"]["GGML_SYCL_NOPE"] = {"value": "1", "status": "pending"}
        rules = {r for s, r, _ in validate_profile(p, pinned) if s == "ERROR"}
        assert "env/unknown-knob" in rules, rules
        p["env"] = {"GGML_SYCL_ENABLE_GRAPH": {"value": "7", "status": "pending"}}
        rules2 = {r for s, r, _ in validate_profile(p, pinned) if s == "ERROR"}
        assert "env/value" in rules2, rules2
        return "env allowlist/value/status enforced"
    ck("env_rules", t_env_rules)

    def t_invented_flag():
        # a flag the builder would emit but the pinned table lacks must ERROR.
        # simulate by linting a hand-built argv against an empty table.
        fake = set()
        probs = validate_profile(_synthetic(), pinned_flags=fake)
        rules = {r for s, r, _ in probs if s == "ERROR" and r == "lint/invented-flag"}
        assert rules, "invented-flag lint did not fire against empty table"
        return "lint fires vs empty table; real table passes clean"
    ck("invented_flag_lint", t_invented_flag)

    def t_build_determinism():
        p = _synthetic()
        b1 = build_profile(p, pinned)
        b2 = build_profile(p, pinned)
        assert b1["argv"] == b2["argv"], "argv not deterministic"
        assert b1["env"] == b2["env"], "env not deterministic"
        assert json.dumps(b1, sort_keys=True) == json.dumps(b2, sort_keys=True)
        return "two builds identical"
    ck("build_determinism", t_build_determinism)

    def t_build_content():
        p = _synthetic()
        p["server"]["sampling_pins"] = True
        p["server"]["metrics"] = True
        p["server"]["slot_save_path"] = "~/x/slots"
        p["context_tiers"]["ssd_state"]["enabled"] = True
        p["env"] = {"GGML_SYCL_ENABLE_GRAPH": {"value": "1", "status": "validated"}}
        b = build_profile(p, pinned)
        a = b["argv"]
        for want in ["-m", "-ngl", "--ctx-size", "-fa", "--cache-type-k",
                     "--cache-type-v", "-np", "-b", "-ub", "-ot", "--spec-type",
                     "--spec-draft-n-max", "--temp", "--seed", "--slot-save-path",
                     "--metrics", "--jinja", "--host", "--port"]:
            assert want in a, "missing %s in built argv" % want
        assert b["env"] == {"GGML_SYCL_ENABLE_GRAPH": "1"}, b["env"]
        assert b["request_policy"]["temperature"] == 0
        assert b["request_policy"]["seed"] == 1234
        assert b["request_policy"]["tail_risk"], "tail-risk note missing"
        assert b["warmup"]["mtp_lead"]["enabled"] is True
        # -ot value joins overrides; ~ expanded in paths
        i = a.index("-ot")
        assert a[i + 1] == "per_layer_token_embd=CPU"
        assert a[a.index("-m") + 1].startswith(os.path.expanduser("~/")), "path not expanded"
        return "argv/env/policy content correct"
    ck("build_content", t_build_content)

    def t_mtp_off():
        p = _synthetic()
        p["speculative"]["enabled"] = False
        b = build_profile(p, pinned)
        a = b["argv"]
        assert "--spec-type" not in a and "--spec-draft-n-max" not in a
        assert b["request_policy"]["tail_risk"] is None
        return "MTP-off drops spec flags + tail-risk note"
    ck("mtp_off", t_mtp_off)

    # --- batch-first additions (design §1.3 ctx-split + §5.4 guardrails) ---

    def t_ctx_split_explicit():
        # mismatch ERRORs; implicit WARNs; consistent is clean (design §1.3)
        p = _synthetic()
        p["server"]["n_parallel"] = 2
        p["server"]["ctx_size"] = 32768
        p["server"]["ctx_per_slot"] = 8192   # 8192*2 = 16384 != 32768
        errs = {r for s, r, _ in validate_profile(p, pinned)
                if s == "ERROR" and r == "server/ctx-split"}
        assert errs, "ctx-split mismatch not caught"
        p2 = _synthetic()
        p2["server"]["n_parallel"] = 2       # no ctx_per_slot -> implicit WARN
        rules2 = {r for s, r, _ in validate_profile(p2, pinned)}
        assert "server/multi-slot" in rules2, rules2
        p3 = _synthetic()
        p3["server"]["n_parallel"] = 2
        p3["server"]["ctx_size"] = 65536
        p3["server"]["ctx_per_slot"] = 32768  # consistent: clean
        probs3 = validate_profile(p3, pinned)
        assert not [x for x in probs3 if x[0] == "ERROR"], probs3
        assert not [x for x in probs3
                    if x[1] in ("server/ctx-split", "server/multi-slot")], probs3
        b3 = build_profile(p3, pinned)
        assert b3["ctx_split"]["per_slot_effective"] == 32768, b3["ctx_split"]
        return "mismatch ERROR / implicit WARN / consistent clean + plan geometry"
    ck("ctx_split_explicit", t_ctx_split_explicit)

    def _ngram_synth(**over):
        p = _synthetic()
        p["speculative"] = {"enabled": True, "type": "ngram-mod",
                            "spec_preset": "default", "cache_type_k": None}
        p["warmup"]["mtp_lead"]["enabled"] = False  # ngram needs no lead (design §1.4)
        p["speculative"].update(over)  # all overrides are spec-block params
        return p

    def t_ngram_spec():
        # valid ngram-def profile: 0 ERRORs, --spec-default emitted, guardrails fire
        p = _ngram_synth()
        probs = validate_profile(p, pinned)
        errs = [x for x in probs if x[0] == "ERROR"]
        assert not errs, errs
        rules = {r for s, r, _ in probs}
        for want in ("spec/warm-map-disclosure", "spec/json-collapse-note",
                     "spec/first-request-stamp", "spec/moe-draft-length"):
            assert want in rules, (want, sorted(rules))
        b = build_profile(p, pinned)
        a = b["argv"]
        assert "--spec-default" in a, a
        assert "--spec-type" not in a and "--spec-draft-n-max" not in a, a
        assert b["request_policy"]["tail_risk"] is None
        # preset + explicit params conflict (single-source rule)
        p2 = _ngram_synth(n_match=24, n_min=48, n_max=64)
        rules2 = {r for s, r, _ in validate_profile(p2, pinned) if s == "ERROR"}
        assert "spec/preset-conflict" in rules2, rules2
        # n_min > n_max (the tree's sanity class)
        p3 = _ngram_synth()
        del p3["speculative"]["spec_preset"]
        p3["speculative"].update({"n_min": 64, "n_max": 48})
        rules3 = {r for s, r, _ in validate_profile(p3, pinned) if s == "ERROR"}
        assert "spec/ngram-params" in rules3, rules3
        # explicit params build the --spec-ngram-mod-* flags (treo shape)
        p4 = _ngram_synth()
        del p4["speculative"]["spec_preset"]
        p4["speculative"].update({"n_match": 48, "n_min": 2, "n_max": 128})
        a4 = build_profile(p4, pinned)["argv"]
        for want in ("--spec-type", "--spec-ngram-mod-n-match",
                     "--spec-ngram-mod-n-min", "--spec-ngram-mod-n-max"):
            assert want in a4, (want, a4)
        return "ngram-def --spec-default + guardrails; params conflict/domain/build"
    ck("ngram_spec", t_ngram_spec)

    def t_long_ctx_budget():
        # measured-frontier ceilings (design §1.3): beyond = ERROR
        p = _synthetic()
        p["server"]["ctx_size"] = 286720      # f16 frontier is 262,144
        rules = {r for s, r, _ in validate_profile(p, pinned) if s == "ERROR"}
        assert "spec/long-ctx-budget" in rules, rules
        p["server"]["kv_type_k"] = "q8_0"     # q8_0 ceiling 286,720 -> clean
        p["server"]["kv_type_v"] = "q8_0"
        probs = validate_profile(p, pinned)
        assert not [x for x in probs
                    if x[1] == "spec/long-ctx-budget"], probs
        p["server"]["kv_type_k"] = "q4_0"     # q4_0 ceiling 393,216
        p["server"]["kv_type_v"] = "q4_0"
        p["server"]["ctx_size"] = 524288      # beyond q4_0 ceiling
        rules2 = {r for s, r, _ in validate_profile(p, pinned) if s == "ERROR"}
        assert "spec/long-ctx-budget" in rules2, rules2
        return "frontier ceilings enforced (f16/q8_0/q4_0)"
    ck("long_ctx_budget", t_long_ctx_budget)

    n_fail = sum(1 for _, ok, _ in results if not ok)
    return results, n_fail


# ---------------------------------------------------------------------- CLI ---

def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "serving-config manager").splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("validate", help="strict schema + policy validation")
    p.add_argument("profile", help="profile YAML path (or a name in the profiles dir)")
    p.add_argument("--json", action="store_true", help="machine-readable output")

    p = sub.add_parser("build", help="construct the launch plan (dry-run)")
    p.add_argument("profile")
    p.add_argument("--json", action="store_true")
    p.add_argument("--nul", action="store_true",
                   help="emit argv NUL-separated (bash mapfile -d '' consumer)")

    p = sub.add_parser("self-check", help="internal unit checks (no GPU)")
    p.add_argument("--json", action="store_true")

    args = ap.parse_args()

    def resolve(name):
        if os.path.exists(name):
            return name
        cand = os.path.join(PROFILES_DIR, name)
        if os.path.exists(cand):
            return cand
        if os.path.exists(cand + ".yaml"):
            return cand + ".yaml"
        return name

    pinned, pin_err = load_pinned_flags()
    if pin_err:
        print("WARN: %s (flag lint skipped)" % pin_err, file=sys.stderr)

    if args.cmd == "self-check":
        results, n_fail = self_check()
        for name, ok, detail in results:
            print("  %s  %s%s" % ("PASS" if ok else "FAIL", name,
                                  ("  — " + detail) if detail else ""))
        print("\nSELF-CHECK: %s (%d/%d)"
              % ("PASS" if not n_fail else "FAIL",
                 len(results) - n_fail, len(results)))
        sys.exit(1 if n_fail else 0)

    path = resolve(args.profile)
    try:
        prof = load_profile(path)
    except Exception as e:
        print("ERROR: cannot load profile %s: %s" % (path, e), file=sys.stderr)
        sys.exit(2)

    if args.cmd == "validate":
        probs = validate_profile(prof, pinned)
        if args.json:
            print(json.dumps({"profile": prof.get("profile"),
                              "problems": [{"severity": s, "rule": r, "message": m}
                                           for s, r, m in probs]}, indent=2))
        else:
            if not probs:
                print("VALID: %s (0 problems)" % prof.get("profile"))
            for s, r, m in probs:
                print("  %s  %s: %s" % (s, r, m))
        n_err = sum(1 for s, _, _ in probs if s == "ERROR")
        sys.exit(1 if n_err else 0)

    if args.cmd == "build":
        try:
            plan = build_profile(prof, pinned)
        except ValueError as e:
            print("BUILD FAIL: %s" % e, file=sys.stderr)
            sys.exit(1)
        if args.nul:
            sys.stdout.write("\0".join(plan["argv"]) + "\0")
            return
        if args.json:
            print(json.dumps(plan, indent=2))
        else:
            print(render_plan(plan))


if __name__ == "__main__":
    main()
