#!/usr/bin/env python3
"""vet_dispatch_coverage.py — dispatch-coverage vetting gate for GGUF artifacts.

Implements memo recommendation #5 (docs/QUANT-CO-DESIGN.md): every new format /
artifact ships a dispatch-coverage row in the production-kernel-rate-matrix format
(shape-class-aware) BEFORE adoption — the generalized VAL lesson: format support
!= format speed.

Input : a GGUF (or split set) + production-kernel-rate matrix data (the optime
        agg_*.csv tables from results/2026-12-08-tier-envelope/pathology-
        investigation/optime/).
Output: markdown rate-matrix-style report — one row per tensor role class
        (type x shape-class x op-family) with verdict + evidence source, or
        --json for machines.

Verdicts (closed set):
  FAST           measured healthy in production kernel timing (memo §5 row)
  FAST-VERIFIED  measured healthy AND cross-checked (e.g. byte-proportional ratio)
  LATENCY-BOUND  measured slow-by-latency/call-count, NOT a dispatch gap —
                 fusion target (flagged SLOW-LATENCY, per memo §5 reading)
  GAP-RISK       measured mechanism + partial measurement says a dispatch gap is
                 likely for this class (e.g. bf16 tiny-K GEMV) — investigate
  GAP            measured pathology (e.g. ple_conv1d bf16 1319x)
  UNMEASURED     FIRST-CLASS verdict: no production-kernel measurement/rule covers
                 this role class. The tool NEVER invents rates; promotion to a
                 verdict requires a RULE (data below, or --rules JSON) citing a
                 measurement. UNMEASURED rows that DO have a rate-matrix CSV row
                 cite it as "measured, not promoted" so reviewers see the gap
                 between knowledge and allowlist.

Rules are DATA (ordered list, first match wins; override with --rules FILE.json).
Rate CSVs feed: (a) production op-family cross-reference, (b) measured-values
citation column, (c) UNMEASURED annotation — never verdicts by themselves.

Bias notes carried into every report (optime/FINDINGS.md "Method + caveats"):
serialized-drain timing adds a ~20-80 us/op common-mode floor; ratios robust,
absolutes inflate ~1.2-2x; 2026-12-08 host-state anomaly depresses absolutes 2-4x.

Usage:
  vet_dispatch_coverage.py <file-or-dir> [--rates A.csv B.csv ...] [--rules R.json]
                           [--out report.md] [--json]
"""
import argparse
import csv
import json
import os
import re
import sys
from collections import OrderedDict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_validate as gv  # noqa: E402  (GGUF parsing + set discovery)

PLE_NAME = gv.PLE_NAME
TOOL_VERSION = "vet_dispatch_coverage.py v1.1 (2026-12-12)"

# ---------------------------------------------------------------------------
# Rate-matrix provenance (the dataset backing the default rules). Recorded so
# every emitted report carries the campaign stamp, not just numbers.
# ---------------------------------------------------------------------------
RATE_PROVENANCE = {
    "dataset": "GGML_SYCL_OPTIME per-op device timing, tg128 (-p 0 -n 128 -r 1 -ngl 99 -fa 1)",
    "campaign": "results/2026-12-08-tier-envelope/pathology-investigation/optime/ "
                "(agg_matrix.txt, agg_{UD,VAL}.{txt,csv}, FINDINGS.md)",
    "stack_stamp": "host gpu-host (Arc Pro B50, xe driver, oneAPI 2026.1, "
                   "compute-runtime 26.40.40196.15, Level Zero 1.34.0, llama.cpp "
                   "b12992-1-g0570c9701, kernel 7.0.0-44-generic)",
    "models": {"UD": "Qwen4-35B-A3B-UD-IQ2_XXS part-1 (prod 30-36 t/s, healthy control)",
               "VAL": "Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3 (prod 1.8-3.0 t/s, pathology vehicle)"},
    "bias": "serialized-drain timing adds ~20-80 us/op common-mode floor; ratios "
            "robust, absolutes inflate ~1.2-2x; 2026-12-08 host-state anomaly "
            "(806 MHz vCPU cap + PLE mmap refaults) depressed absolutes 2-4x — "
            "same-window ratios are the valid comparisons (FINDINGS.md).",
}

DEFAULT_RATES_GLOB = os.path.join(
    "..", "results", "2026-12-08-tier-envelope", "pathology-investigation", "optime")
DEFAULT_RATE_FILES = ["agg_UD.csv", "agg_VAL.csv"]

# ---------------------------------------------------------------------------
# RULE TABLE (data — memo rec #5 allowlist source; first match wins).
# match fields are all optional and AND-combined:
#   name : regex against the NORMALIZED role pattern (layer index -> ".N.",
#          e.g. "blk.N.ple_conv1d.weight"); matched with re.search
#   types: list of canonical gguf_name type IDs (case-insensitive)
#   op   : static op-family (gemv | mul_mat_id | conv | gather | vector)
#   shape: shape class (see shape_class())
# verdict/evidence/source are REQUIRED for a promoting rule; note is optional.
# New measurements => add a rule (or ship --rules my_rules.json), not code.
# ---------------------------------------------------------------------------
RULES = [
    {
        "id": "ple_conv1d_bf16_tinyk_gemv_GAP",
        "match": {"name": r"ple_conv1d\.weight$", "types": ["BF16"], "shape": "gemv_tiny_k"},
        "verdict": "GAP",
        "evidence": "blk.1.ple_conv1d.weight [4,1,8192] bf16 GEMV: 637 ms/tok median "
                    "(n=129, every call >=314 ms) = 83.9% of VAL device time; 1319x the "
                    "f16 twin (0.48 ms). Mechanism: ggml-sycl GEMV fast-path chain "
                    "(mul_mat_vec_p021/nc/batched, ggml-sycl.cpp:5256-5271) gated on "
                    "src0->type == F16; non-contiguous bf16 falls to generic per-element "
                    "path (637 ms ~ 8192 x 78 us).",
        "source": "optime/FINDINGS.md VERDICT; VAL-DECODE-PATHOLOGY.md Round 5; "
                  "QUANT-CO-DESIGN.md §3/§5; recast CONFIRMED 7.0x (Round 6)",
    },
    {
        "id": "ple_conv1d_f16_FAST",
        "match": {"name": r"ple_conv1d\.weight$", "types": ["F16"], "shape": "gemv_tiny_k"},
        "verdict": "FAST",
        "evidence": "f16 twin of the identical [4,1,8192] GEMV shape: 483 us median "
                    "(UD optime row; steady-state 0.24-0.48 ms/tok). The GAP is the "
                    "bf16 dispatch, not the shape.",
        "source": "optime/agg_UD.csv row blk.*.ple_conv1d.weight (f16); FINDINGS.md",
    },
    {
        "id": "bf16_tinyk_gemv_GAP_RISK",
        "match": {"types": ["BF16"], "shape": "gemv_tiny_k"},
        "verdict": "GAP-RISK",
        "evidence": "Same shape class as the measured ple_conv1d GAP (tiny-K GEMV, "
                    "K<=16 & N>=1024); the fast-path gate is TYPE-based (F16-only), so "
                    "the mechanism generalizes — but only ple_conv1d's shape was "
                    "measured. bf16 is NOT universally slow: ple_value [2048,2048] bf16 "
                    "= 117-141 us (healthy control). Unmeasured shapes in this class "
                    "are risk-flagged, not convicted.",
        "source": "FINDINGS.md mechanism + ple_value control row; QUANT-CO-DESIGN.md §5",
    },
    {
        "id": "ssm_beta_alpha_bf16_GAP_RISK",
        "match": {"name": r"ssm_beta_alpha\.weight$", "types": ["BF16"]},
        "verdict": "GAP-RISK",
        "evidence": "spike-tail cost: mean 35.1 vs median-token 3.2 ms/tok (VAL bf16, "
                    "30.2 calls/tok); 19 calls >1 ms. Second bf16-related pathology "
                    "(q8_0->bf16 via to_fp16 DMMV), ~4% of VAL — follow-up class, not "
                    "the main event.",
        "source": "FINDINGS.md secondary findings #1; QUANT-CO-DESIGN.md §5 row "
                  "ssm_beta_alpha",
    },
    {
        "id": "experts_iq_mul_mat_id_FAST_VERIFIED",
        "match": {"name": r"ffn_(gate|up|down)_exps\.weight$", "op": "mul_mat_id",
                  "types": ["IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S"]},
        "verdict": "FAST-VERIFIED",
        "evidence": "iq2 mul_mat_id experts 15.5 ms/tok (UD) vs iq3 19.0 (VAL) = 1.23x "
                    "= byte-traffic delta, 19-24 GB/s implied, 2.5% of device time — "
                    "HEALTHY. The ranked suspect #1 was REFUTED by direct per-op "
                    "measurement; verdict cross-verified by the byte-proportionality "
                    "of the UD/VAL ratio.",
        "source": "FINDINGS.md expert-refutation; QUANT-CO-DESIGN.md §3/§5; "
                  "VAL-DECODE-PATHOLOGY.md Round 5",
    },
    {
        "id": "qkv_gate_q4_k_FAST",
        "match": {"name": r"attn_qkv_gate\.weight$", "types": ["Q4_K"]},
        "verdict": "FAST",
        "evidence": "q4_K qkv_gate [2048,12288] x30.2 calls/tok: 83.1 GB/s (UD) / 70.5 "
                    "(VAL); identical-role control passes within 1.1x across models "
                    "(4.5 vs 5.0 ms/tok) — measurement variance only.",
        "source": "QUANT-CO-DESIGN.md §5 row qkv_gate; optime/agg_{UD,VAL}.csv",
    },
    {
        "id": "output_vocab_gemv_FAST",
        "match": {"name": r"^output\.weight$", "types": ["Q5_K", "Q6_K"]},
        "verdict": "FAST",
        "evidence": "vocab GEMV output.weight [2048,248320]: 150.1 GB/s (q5_K UD) / "
                    "148.3 (q6_K VAL) — 'healthy' both, 1.7-2.0 ms/tok.",
        "source": "QUANT-CO-DESIGN.md §5 row output.weight; optime/agg_{UD,VAL}.csv",
    },
    {
        "id": "ple_value_bf16_FAST",
        "match": {"name": r"ple_value\.weight$", "types": ["BF16"], "shape": "gemv_large"},
        "verdict": "FAST",
        "evidence": "bf16 fine at [2048,2048]: 141 us UD / 117 us VAL median (0.14 / "
                    "0.117 ms/tok). Control proving the bf16 GAP is shape-class-specific, "
                    "not format-wide.",
        "source": "QUANT-CO-DESIGN.md §5 row ple_value; FINDINGS.md ple evidence",
    },
    {
        "id": "router_f32_LATENCY_BOUND",
        "match": {"name": r"ffn_gate_inp(_shexp)?\.weight$", "types": ["F32"]},
        "verdict": "LATENCY-BOUND",
        "evidence": "router f32 small GEMVs (~5 GB/s effective, 40.3+40.3 calls/tok, "
                    "15.9-22.0 ms/tok combined): the largest steady NON-pathology cost "
                    "in BOTH models — latency/call-count bound (100-350 us per call), "
                    "fusion target. Flagged SLOW-LATENCY, NOT GAP (memo §5 reading).",
        "source": "QUANT-CO-DESIGN.md §5 row router + §5 reading; FINDINGS.md "
                  "secondary findings #2",
    },
    {
        "id": "hc_up_q4_k_dmmv_LATENCY_BOUND",
        "match": {"name": r"hc_(attn|ffn)_up\.weight$", "types": ["Q4_K"]},
        "verdict": "LATENCY-BOUND",
        "evidence": "hc_up q4_K via quantize_row_q8_1 DMMV subpath (UD): 9.1-10.5 "
                    "ms/tok, ~10 GB/s, 80.6 calls/tok vs q8_0-plain 5.4-6.2 ms/tok / "
                    "31.8 GB/s at similar shapes — the DMMV subpath is NOT paying off "
                    "(inversion flagged 'investigate'); latency/call-count bound class.",
        "source": "QUANT-CO-DESIGN.md §5 row hc_up; FINDINGS.md secondary #4; "
                  "VAL-DECODE-PATHOLOGY.md Round 3 diff",
    },
    # -----------------------------------------------------------------------
    # 2026-12-12 optime-discovery lane: rules from the new per-op rows
    # (results/optime-discovery/, P1 window 2026-12-12T16:21-16:23Z, build-sycl
    # f38354fdd13ecff1, pre-probe DEGRADED 8.9-10.8s / post MARGINAL 6.9s,
    # sibling_active=no). GB/s = EXACT GGUF bytes (dims x type-table bpp) x
    # calls/tok over the per-token median — the 2026-12-08 group-budget GB/s
    # under-reported (attn_q old 19.47 vs exact-byte 144.8). Per-call medians
    # carry the serialized-drain floor (~20-80 us common-mode).
    # -----------------------------------------------------------------------
    {
        "id": "attn_qkv_q6_k_FAST",
        "match": {"name": r"attn_(q|k|v|output)\.weight$", "types": ["Q6_K"]},
        "verdict": "FAST",
        "evidence": "UD q6_K attn projections, exact-byte rates (pass-1, 2026-12-12): "
                    "attn_q [2048x8192] 144.8 GB/s (96 us/call x 10.08), attn_output "
                    "[4096x2048] 115.2 GB/s (59 us), attn_k [2048x512] 32.5 GB/s "
                    "(26 us), attn_v [2048x512] 29.6 GB/s (27 us) — the small-N k/v "
                    "sit at the drain floor (healthy, floor-bound); no dispatch gap.",
        "source": "results/optime-discovery/ raw/agg_UD_pass1_s0.csv (P1 window); "
                  "scripts/data/ggml_type_sizes.json exact bytes",
    },
    {
        "id": "ssm_out_q6_k_FAST",
        "match": {"name": r"ssm_out\.weight$", "types": ["Q6_K"]},
        "verdict": "FAST",
        "evidence": "UD ssm_out q6_K [4096x2048] x 30.23 calls/tok: 115.4 GB/s exact "
                    "bytes (60 us/call, 1.802 ms/tok) — healthy GEMV rate, no gap.",
        "source": "results/optime-discovery/ raw/agg_UD_pass1_s0.csv (P1 window)",
    },
    {
        "id": "ssm_beta_alpha_q8_LATENCY_BOUND",
        "match": {"name": r"ssm_beta_alpha\.weight$", "types": ["Q8_0"]},
        "verdict": "LATENCY-BOUND",
        "evidence": "UD ssm_beta_alpha q8_0 [2048x64] small-N: 5.9 GB/s exact bytes "
                    "(24 us/call x 30.23 = 0.719 ms/tok) — call-count/latency bound; "
                    "the 2026-12-08 bf16 spike-tail class is q8_0 in UD now, and the "
                    "q8_0 form is latency-bound rather than spike-tailed.",
        "source": "results/optime-discovery/ raw/agg_UD_pass1_s0.csv (P1 window); "
                  "FINDINGS.md secondary #1 (bf16 era)",
    },
    {
        "id": "shexp_q8_FAST",
        "match": {"name": r"ffn_(gate|down)_shexp\.weight$", "types": ["Q8_0"]},
        "verdict": "FAST",
        "evidence": "UD shared-expert q8_0 GEMVs, exact-byte rates: ffn_down_shexp "
                    "[512x2048] 36.7 GB/s (30 us/call), ffn_gate_shexp [2048x512] "
                    "29.3 GB/s (38 us) x 40.31 calls/tok each — per-call at the drain "
                    "floor, healthy; no dispatch gap. (ffn_up_shexp Q8_0: not "
                    "independently dispatched in the production graph — fused path; "
                    "see record.)",
        "source": "results/optime-discovery/ raw/agg_UD_pass1_s0.csv (P1 window)",
    },
    {
        "id": "hc_inject_q8_FAST",
        "match": {"name": r"hc_(attn|ffn)_down_inject\.weight$", "types": ["Q8_0"]},
        "verdict": "FAST",
        "evidence": "UD hc down-inject q8_0 [8192x260] x 40.31 calls/tok: 59.5 / "
                    "60.4 GB/s exact bytes (38 us/call, 1.53/1.51 ms/tok) — healthy.",
        "source": "results/optime-discovery/ raw/agg_UD_pass1_s0.csv (P1 window)",
    },
    {
        "id": "indexer_bf16_smalln_LATENCY_BOUND",
        "match": {"name": r"indexer\.(q|k)_proj\.weight$", "types": ["BF16"]},
        "verdict": "LATENCY-BOUND",
        "evidence": "UD indexer bf16 projections: q_proj [2048x512] 43.4 GB/s "
                    "(48 us/call) vs k_proj [2048x128] 11.0 GB/s (48 us) — FLAT "
                    "per-call latency across N=128->512 = pure latency/call-count "
                    "bound, NOT a format gap (bf16 is healthy at large shape: "
                    "ple_key [2048x8192] = 173.8 GB/s).",
        "source": "results/optime-discovery/ raw/agg_UD_pass1_s0.csv (P1 window)",
    },
    {
        "id": "ple_key_bf16_FAST",
        "match": {"name": r"ple_key\.weight$", "types": ["BF16"]},
        "verdict": "FAST",
        "evidence": "UD ple_key bf16 [2048x8192] x 1.01 calls/tok: 173.8 GB/s exact "
                    "bytes (195 us/call) — bf16 healthy at large shape, consistent "
                    "with the ple_value [2048,2048] bf16 control (the GAP class is "
                    "the tiny-K [4,1,8192] shape, not bf16).",
        "source": "results/optime-discovery/ raw/agg_UD_pass1_s0.csv (P1 window); "
                  "FINDINGS.md ple evidence",
    },
    {
        "id": "output_hc_q8_FAST",
        "match": {"name": r"^output_hc_(up|down)\.weight$", "types": ["Q8_0"]},
        "verdict": "FAST",
        "evidence": "Final hyper-connection q8_0 projections: output_hc_up [256x8192] "
                    "66.2 GB/s (34 us), output_hc_down [8192x256] 60.8 GB/s (37 us), "
                    "1.01 calls/tok each, 0.034/0.037 ms/tok totals — healthy, "
                    "trivial cost.",
        "source": "results/optime-discovery/ raw/agg_UD_pass1_s0.csv (P1 window)",
    },
    {
        "id": "gather_iq4_HOST_SIDE_FAST",
        "match": {"name": r"^(token_embd|per_layer_token_embd)\.weight$",
                  "types": ["IQ4_NL"]},
        "verdict": "FAST",
        "evidence": "Embedding/PLE gather roles are HOST-side row gathers outside "
                    "SYCL dispatch scope: the production decode graph head is "
                    "REPEAT(model.input_embed) f32 (no SYCL GET_ROWS node references "
                    "token_embd/per_layer_token_embd — pass-1 log 2026-12-12); "
                    "kernel-lab 2026-12-07 measured the PLE host-lazy gather at "
                    "~1152 B/token (negligible traffic). No dispatch gap; the SYCL "
                    "floor does not apply.",
        "source": "results/optime-discovery/ (graph-head observation, pass-1); "
                  "kernel-lab 2026-12-07 (host gather)",
    },
    # -----------------------------------------------------------------------
    # 2026-12-12 optime-discovery lane, part 2: MTP-head (blk.40 + nextn,
    # --spec-type draft-mtp server run, MTP window DEGRADED/MARGINAL 9.0-11.2s,
    # sibling_active=no) + s1-attributed + norm host-side classes. Per-call
    # medians are the robust metric for the MTP graph (batched draft-verify +
    # prefill; token-split falls back). Exact-byte GB/s convention as above.
    # -----------------------------------------------------------------------
    {
        "id": "mtp_attn_q4_k_FAST",
        "match": {"name": r"attn_(q|k|v|output)\.weight$", "types": ["Q4_K"]},
        "verdict": "FAST",
        "evidence": "MTP-head (blk.40) q4_K attn projections, draft-mtp server run "
                    "(2026-12-12, n=156 steps): attn_q [2048x8192] 115 us/call "
                    "(82.1 GB/s exact), attn_output [4096x2048] 88 us (53.6), "
                    "attn_k [2048x512] 44 us (13.4, floor-bound), attn_v 53 us "
                    "(11.1, floor-bound) — healthy, no dispatch gap.",
        "source": "results/optime-discovery/ raw/agg_MTP.csv (MTP window)",
    },
    {
        "id": "mtp_experts_q4_k_FAST",
        "match": {"name": r"ffn_(gate|up|down)_exps\.weight$", "types": ["Q4_K"]},
        "verdict": "FAST",
        "evidence": "MTP-head q4_K routed experts (top-8 of 256, MUL_MAT_ID), "
                    "draft-mtp run: gate [2048x512x256] 110 us/call (43.0 GB/s "
                    "top-8 bytes), up 86 us (52.3), down [512x2048x256] 78 us "
                    "(57.7) — healthy.",
        "source": "results/optime-discovery/ raw/agg_MTP.csv (MTP window)",
    },
    {
        "id": "mtp_shexp_q4_k_FAST",
        "match": {"name": r"ffn_(gate|down)_shexp\.weight$", "types": ["Q4_K"]},
        "verdict": "FAST",
        "evidence": "MTP-head q4_K shared experts: gate [2048x512] 65 us/call "
                    "(9.1 GB/s, small-N floor-bound), down [512x2048] 63 us "
                    "(75.0 GB/s) — healthy. (up_shexp Q4_K: not independently "
                    "dispatched — see ffn_up_shexp rule.)",
        "source": "results/optime-discovery/ raw/agg_MTP.csv (MTP window)",
    },
    {
        "id": "mtp_hc_inject_q4_k_FAST",
        "match": {"name": r"hc_(attn|ffn)_down_inject\.weight$", "types": ["Q4_K"]},
        "verdict": "FAST",
        "evidence": "MTP-head q4_K hc down-inject [8192x260]: attn 61 us/call "
                    "(154.8 GB/s exact), ffn 61 us (154.8) — healthy.",
        "source": "results/optime-discovery/ raw/agg_MTP.csv (MTP window)",
    },
    {
        "id": "nextn_q4_k_FAST",
        "match": {"name": r"nextn\.(eh_proj|hc_head_up|hc_head_down)\.weight$",
                  "types": ["Q4_K"]},
        "verdict": "FAST",
        "evidence": "MTP-head nextn projections, draft-mtp run: eh_proj "
                    "[4096x2048] 104 us/call (362.7 GB/s exact — large-K GEMV at "
                    "efficiency), hc_head_up [256x8192] 54 us (175.0), hc_head_down "
                    "[8192x256] 76 us (124.2) — healthy; n=156/103 steps.",
        "source": "results/optime-discovery/ raw/agg_MTP.csv (MTP window)",
    },
    {
        "id": "norm_f32_HOST_SIDE_FAST",
        "match": {"name": r"(attn_(q|k)_norm|hc_(attn|ffn)_norm|indexer\.(q|k)_norm|"
                          r"ple_norm_(conv|key|query)|ssm_norm|output_hc_norm|"
                          r"nextn\.(enorm|hnorm|hc_head_norm))\.weight$|ssm_a$"},
        "verdict": "FAST",
        "evidence": "F32 norm/bias weights (0.1-32 KB) are applied via CPU-assigned "
                    "small MULs OUTSIDE the SYCL graph: the weight tensors never "
                    "appear as a src of any SYCL node in the plain decode graph "
                    "(pass-3 log, 0 hits; build_norm = weightless ggml_rms_norm + "
                    "weight mul, scheduler keeps the small f32 weights host-side). "
                    "The SYCL-visible part is the weightless RMS_NORM (floor-bound, "
                    "~44-73 us first-call / steady floor). Exception measured: "
                    "ssm_a runs as a SYCL MUL (28 us/call, floor-bound) in the MTP "
                    "server graph. No device dispatch gap for the weight itself.",
        "source": "results/optime-discovery/ (pass-3 + MTP logs, s2-s9 src census); "
                  "llama-graph.h build_norm (rms_norm + weight mul)",
    },
    {
        "id": "ssm_conv1d_f32_SSM_CONV_FAST",
        "match": {"name": r"ssm_conv1d\.weight$", "types": ["F32"]},
        "verdict": "FAST",
        "evidence": "ssm_conv1d F32 [4x8192] dispatches inside the fused SSM_CONV "
                    "op (s1-attributed, pass-3): 20 us/call median x 30.23 calls/tok "
                    "= 0.641 ms/tok — at the drain floor, healthy. The GEMV-class "
                    "dispatch for this type/shape remains unmeasured separately "
                    "(the tiny-K bf16 GAP class is ple_conv1d's, not this one's).",
        "source": "results/optime-discovery/ raw/agg_UD2.csv (s1 row, P3 window)",
    },
    {
        "id": "ssm_dt_bias_f32_FAST",
        "match": {"name": r"ssm_dt\.bias$", "types": ["F32"]},
        "verdict": "FAST",
        "evidence": "ssm_dt.bias F32 [32] dispatches as a SYCL ADD (s1-attributed, "
                    "pass-3): 19 us/call median x 30.23 = 0.601 ms/tok — at the "
                    "drain floor, healthy; the only norm/bias weight that reaches "
                    "the SYCL graph as a src in the plain decode graph.",
        "source": "results/optime-discovery/ raw/agg_UD2.csv (s1 row, P3 window)",
    },
    {
        "id": "ffn_up_shexp_NOT_INDEPENDENTLY_DISPATCHED",
        "match": {"name": r"ffn_up_shexp\.weight$", "types": ["Q8_0", "Q4_K"]},
        "verdict": "FAST",
        "evidence": "ffn_up_shexp is NEVER referenced as a src of any SYCL node in "
                    "either graph (plain pass-3: 0 hits; draft-mtp: 0 hits) — the "
                    "shared-expert up path is fused into the shexp FFN chain "
                    "(build_ffn LLM_FFN_PAR; gate_shexp + down_shexp dispatch "
                    "standalone and measure healthy 29.3/36.7 GB/s Q8_0, 9.1/75.0 "
                    "Q4_K). No standalone GEMV dispatch, no gap.",
        "source": "results/optime-discovery/ (src census, both logs); "
                  "qwen4exp.cpp build_ffn shared-expert path",
    },
]

# Annotations (data): extra context attached to role rows regardless of verdict.
ANNOTATIONS = [
    {"match": {"name": r"(token_embd|per_layer_token_embd)\.weight$"},
     "note": "GET_ROWS gather role (embedding / PLE table), not a matmul dispatch. "
             "PLE tensor is TENSOR_READ_LAZY -> CPU_Mapped in ANY topology (host-lazy "
             "row gathers ~1152 B/token, kernel-lab 2026-12-07 — negligible traffic)."},
    {"match": {"name": r"ssm_conv1d\.weight$"},
     "note": "GDN conv weight [4,8192] f32 — same shape class as the ple_conv1d GAP "
             "class, but production dispatches it inside the fused SSM_CONV op "
             "(optime node_35, f32, 53 us median — healthy), not as a GEMV. GEMV-class "
             "dispatch for this type/shape is unmeasured."},
    {"match": {"name": r"^blk\.N\.nextn\."},
     "note": "MTP head block — idle in the production census (stock MTP measured "
             "net-negative 12.7 vs 28.8 t/s; fused draft-verify is a Phase 2 engine "
             "kernel item, 4.3-4.7x/token amortization measured in kernel-lab)."},
    {"match": {"name": r"^blk\.40\."},
     "note": "blk.40 = 41st block = idle MTP head block in UD (block_count=41, "
             "nextn_predict_layers=1); absent from steady-state production timing."},
    # 2026-12-12 optime-discovery re-stamps (P1 window, build-sycl f38354fdd13ecff1)
    {"match": {"name": r"hc_(attn|ffn)_up\.weight$"},
     "note": "2026-12-12 re-stamp (optime-discovery, P1 DEGRADED/MARGINAL window): "
             "hc q4_K now 1.815/1.819 ms/tok (26.2/26.1 GB/s exact bytes, 45 us/call "
             "x 80.6) vs the 2026-12-08 anomaly-era 9.1-10.5 ms/tok — the DMMV "
             "inversion vs q8_0-plain narrowed to ~1.1-1.4x; LATENCY-BOUND class "
             "holds (per-call latency/call-count bound)."},
    {"match": {"name": r"ffn_gate_inp(_shexp)?\.weight$"},
     "note": "2026-12-12: the MAIN router now dispatches as ROUTER_FUSED (engine "
             "fused-router op) — per-block hc_mixed rows ~77 us/call x 40.3 = "
             "~3.1 ms/tok combined, no standalone ffn_gate_inp F32 GEMV in the "
             "production graph; the shexp router STILL dispatches standalone "
             "(37 us/call x 40.3 = 1.43 ms/tok). The LATENCY-BOUND class reading "
             "is mitigated by fusion for the main router."},
    {"match": {"name": r"ffn_(gate|up|down)_exps\.weight$"},
     "note": "2026-12-12 re-stamp (host recovered vs the 2026-12-08 anomaly): "
             "expert group gate 2.91 / up 2.52 / down 2.92 ms/tok (old 6.67/4.36/"
             "4.42); type sets iq2_s/iq2_xs/iq2_xxs (gate/up) + iq2_s/iq2_xs/"
             "iq3_xxs (down); byte-proportional, FAST-VERIFIED class unchanged."},
]

VERDICT_ORDER = ["GAP", "GAP-RISK", "LATENCY-BOUND", "FAST", "FAST-VERIFIED", "UNMEASURED"]
GATE_BLOCKING = ("GAP", "GAP-RISK")


# ---------------------------------------------------------------------------
# Role-class inference (static, from GGUF tensor metadata alone)
# ---------------------------------------------------------------------------
def normalize_pattern(name):
    return re.sub(r"\.\d+\.", ".N.", name)


def shape_class(name, dims):
    nd = len(dims)
    if name in (PLE_NAME, "token_embd.weight"):
        return "gather"
    if nd == 0:
        return "scalar"
    if nd == 1:
        return "vector_1d"
    if nd == 2:
        K, N = dims[0], dims[1]  # GGUF weights store [in, out]; GEMV contracts over K
        if N >= 100000:
            return "gemv_vocab"
        if K <= 16 and N >= 1024:
            return "gemv_tiny_k"   # the ple_conv1d [4,1,8192] GAP class
        if N <= 512:
            return "gemv_small_n"
        if K <= 512:
            return "gemv_small_k"
        return "gemv_large"
    if nd == 3:
        # llama.cpp expert layout [K, N, E] (gate/up [2048,512,256], down [512,2048,256])
        if dims[2] >= 16:
            return "moe_expert"
        return "gemm3d"
    return f"nd{nd}"


def static_op_family(name, dims):
    if name in (PLE_NAME, "token_embd.weight"):
        return "gather"
    nd = len(dims)
    if nd == 0 or nd == 1:
        return "vector"   # norm/bias parameters; rank-1 GEMV uses noted per-role
    if nd == 3 and dims[2] >= 16:
        return "mul_mat_id"
    if "conv1d" in name:
        return "conv"     # production dispatch: GEMV (ple_conv1d) or fused SSM_CONV
    return "gemv"         # DMMV vs fast-path GEMV is a backend dispatch detail


# ---------------------------------------------------------------------------
# Rate-matrix CSV loading + cross-reference
# ---------------------------------------------------------------------------
def _glob_to_regex(glob):
    """CSV role globs use '*' for layer indices (blk.*.x); real tensor names have
    digits (blk.3.x). Map '*' -> digits-or-dotted-number; everything else literal."""
    return re.compile(re.escape(glob).replace(r"\*", r"(?:\d+|\.\d+)"))


def load_rate_matrix(paths):
    rows = []
    for p in paths:
        model = os.path.basename(p)
        m = re.match(r"agg_([A-Za-z0-9]+)\.csv$", model)
        label = m.group(1).upper() if m else model
        with open(p, newline="") as f:
            for row in csv.DictReader(f):
                row["_src"] = os.path.basename(p)
                row["_model"] = label
                row["_types"] = {t.strip().lower() for t in row.get("types", "").split(",")
                                 if t.strip()}
                rows.append(row)
    return rows


def find_measured_rows(sample_names, type_name, rows):
    """CSV cross-reference: rows whose role glob matches a real tensor name and
    whose types column contains the group's type (case-insensitive)."""
    hits = []
    for r in rows:
        gre = _glob_to_regex(r["role"])
        if not any(gre.fullmatch(sn) for sn in sample_names):
            continue
        if type_name and r["_types"] and type_name.lower() not in r["_types"]:
            continue
        hits.append(r)
    return hits


def apply_rules(group, rules):
    """First matching rule wins. Returns (verdict, rule_or_None)."""
    for rule in rules:
        m = rule.get("match", {})
        if "name" in m and not re.search(m["name"], group["pattern"]):
            continue
        if "types" in m and group["type"].upper() not in [t.upper() for t in m["types"]]:
            continue
        if "op" in m and group["op_static"] != m["op"]:
            continue
        if "shape" in m and group["shape"] != m["shape"]:
            continue
        return rule["verdict"], rule
    return "UNMEASURED", None


def annotations_for(group):
    notes = []
    for a in ANNOTATIONS:
        rx = a["match"]["name"]
        # match against the normalized pattern AND real sample names (sample names
        # keep layer indices, e.g. blk.40.* — the MTP head block)
        if any(re.search(rx, s) for s in [group["pattern"]] + group["sample_names"]):
            notes.append(a["note"])
    return notes


def fmt_num(x):
    try:
        return f"{float(x):.4g}"
    except (TypeError, ValueError):
        return "-"


def build_groups(parsed_parts):
    """Group tensors into role classes keyed by (normalized pattern, type id)."""
    groups = OrderedDict()
    for p in parsed_parts:
        for t in p["tensors"]:
            pat = normalize_pattern(t["name"])
            key = (pat, t["type"])
            g = groups.setdefault(key, {
                "pattern": pat, "type_id": t["type"],
                "dims_variants": OrderedDict(), "count": 0, "parts": set(),
                "sample_names": [],
            })
            g["count"] += 1
            g["parts"].add(os.path.basename(p["path"]))
            g["dims_variants"][tuple(t["dims"])] = g["dims_variants"].get(tuple(t["dims"]), 0) + 1
            if len(g["sample_names"]) < 2:
                g["sample_names"].append(t["name"])
    out = []
    type_table, _ = gv.load_type_table(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                    "data", "ggml_type_sizes.json"))
    for g in groups.values():
        dims0 = next(iter(g["dims_variants"]))
        tid = g["type_id"]
        te = (type_table or {}).get(tid)
        tname = te["gguf_name"] if te else f"TYPE_{tid}"
        g["type"] = tname
        g["dims"] = list(dims0)
        g["dims_mixed"] = len(g["dims_variants"]) > 1
        # shape/op from a representative REAL name (keeps name-based rules like
        # ple_value working; patterns preserve the meaningful suffix anyway)
        g["shape"] = shape_class(g["sample_names"][0], dims0)
        g["op_static"] = static_op_family(g["sample_names"][0], dims0)
        out.append(g)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="dispatch-coverage vetting gate for GGUF "
                                              "artifacts (memo rec #5)")
    ap.add_argument("input", help="GGUF file, split-set member file, or directory")
    ap.add_argument("--rates", nargs="*", default=None,
                    help="rate-matrix CSVs (default: repo optime/agg_UD.csv + agg_VAL.csv)")
    ap.add_argument("--rules", default=None,
                    help="JSON rule-table override (list of rule dicts; see RULES)")
    ap.add_argument("--out", default=None, help="write markdown report to this path")
    ap.add_argument("--json", action="store_true", help="emit machine-readable JSON instead")
    args = ap.parse_args(argv)

    rules = RULES
    if args.rules:
        with open(args.rules) as f:
            rules = json.load(f)

    rate_paths = args.rates
    if not rate_paths:
        rate_paths = [os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   DEFAULT_RATES_GLOB, fn) for fn in DEFAULT_RATE_FILES]
        rate_paths = [p for p in rate_paths if os.path.exists(p)]
    rate_rows = load_rate_matrix(rate_paths) if rate_paths else []

    if not os.path.exists(args.input):
        print(f"error: no such file or directory: {args.input}", file=sys.stderr)
        return 2
    sets = gv.discover_sets(args.input)
    parsed_all = []
    for s in sets:
        for p in s["parts"]:
            try:
                parsed_all.append(gv.parse_gguf(p))
            except (ValueError, OSError) as e:
                print(f"error: cannot parse {p}: {e}", file=sys.stderr)
                return 2

    groups = build_groups(parsed_all)
    verdict_counts = {v: 0 for v in VERDICT_ORDER}
    tensor_counts = {v: 0 for v in VERDICT_ORDER}
    report_groups = []
    for g in groups:
        verdict, rule = apply_rules(g, rules)
        measured = find_measured_rows(g["sample_names"], g["type"], rate_rows)
        notes = annotations_for(g)
        if verdict == "UNMEASURED":
            if measured:
                cites = "; ".join(f"{r['_model']} {r['role']} {r['ops']} "
                                  f"{r['types']}: {fmt_num(r['tok_med_ms'])} ms/tok"
                                  f"{(' / ' + fmt_num(r['gb_s']) + ' GB/s') if r.get('gb_s') else ''}"
                                  for r in measured[:2])
                notes.append(f"rate-matrix row EXISTS but no promoting rule — measured "
                             f"not promoted (cite-before-adopt, rec #5): {cites}")
            else:
                notes.append("no production-kernel measurement and no rule for this role "
                             "class — UNMEASURED is first-class; the tool does not invent "
                             "rates")
        prod_ops = sorted({r["ops"] for r in measured if r.get("ops")})
        entry = dict(g)
        entry["parts"] = sorted(entry["parts"])
        entry.pop("dims_variants", None)  # internal (tuple keys — not JSON-safe)
        entry.update({
            "verdict": verdict,
            "rule_id": rule["id"] if rule else None,
            "evidence": rule["evidence"] if rule else "",
            "source": rule["source"] if rule else "",
            "measured": [{"model": r["_model"], "role": r["role"], "ops": r["ops"],
                          "types": r["types"], "calls_per_tok": fmt_num(r["calls_per_tok"]),
                          "tok_med_ms": fmt_num(r["tok_med_ms"]),
                          "mean_ms_tok": fmt_num(r["mean_ms_tok"]),
                          "gb_s": fmt_num(r["gb_s"]) if r.get("gb_s") else "-",
                          "src": r["_src"]} for r in measured],
            "prod_ops": prod_ops,
            "notes": notes,
        })
        report_groups.append(entry)
        verdict_counts[verdict] += 1
        tensor_counts[verdict] += g["count"]

    gate = "PASS"
    if any(verdict_counts[v] for v in GATE_BLOCKING):
        gate = "BLOCK" if verdict_counts["GAP"] else "REVIEW"
    elif verdict_counts["UNMEASURED"]:
        gate = "PASS-CONDITIONAL"

    import datetime
    import platform
    stamp = {
        "generated": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": platform.node(),
        "tool": TOOL_VERSION,
        "inputs": [{"path": os.path.abspath(p["path"]), "size_B": p["size"],
                    "version": p["version"], "tensors": p["tensor_count"],
                    "kv": p["kv_count"]} for p in parsed_all],
        "rate_sources": [{"path": p, "rows": sum(1 for r in rate_rows if r["_src"] == os.path.basename(p))}
                         for p in rate_paths],
        "rate_provenance": RATE_PROVENANCE,
    }

    if args.json:
        print(json.dumps({"stamp": stamp, "gate_status": gate,
                          "verdict_counts": verdict_counts, "tensor_counts": tensor_counts,
                          "groups": report_groups}, indent=2, default=str))
        return 0

    # ---- markdown report ----
    L = []
    L.append(f"# Dispatch-coverage vetting report — {os.path.basename(sets[0]['label'])}")
    L.append("")
    L.append(f"Generated: {stamp['generated']} · host {stamp['host']} · {TOOL_VERSION}")
    L.append(f"Gate (memo rec #5): **{gate}** — "
             + {"BLOCK": "measured dispatch GAP present; do not adopt without a fix/recast",
                "REVIEW": "GAP-RISK class present; investigate before adoption",
                "PASS-CONDITIONAL": "no measured dispatch gaps; UNMEASURED role classes "
                                    "need a rate-matrix row before adoption as NEW formats "
                                    "(existing artifacts serve under the stock stopgap policy)",
                "PASS": "fully covered, no gaps"}[gate])
    L.append("")
    L.append("## Inputs")
    for inp in stamp["inputs"]:
        L.append(f"- `{inp['path']}` ({inp['size_B']:,} B, GGUF v{inp['version']}, "
                 f"{inp['tensors']} tensors, {inp['kv']} KV)")
    L.append("")
    L.append("## Verdict summary")
    L.append("")
    L.append("| verdict | role classes | tensors |")
    L.append("|---|---|---|")
    for v in VERDICT_ORDER:
        if verdict_counts[v] or v in ("GAP", "GAP-RISK"):
            L.append(f"| {v} | {verdict_counts[v]} | {tensor_counts[v]} |")
    L.append(f"| **total** | **{len(report_groups)}** | **{sum(g['count'] for g in report_groups)}** |")
    L.append("")
    L.append("## Role-class rate matrix")
    L.append("")
    L.append("One row per (role pattern x type). `measured` cites the production-kernel-rate "
             "matrix (optime campaign) where a row exists — citation, not verdict derivation. "
             "Verdicts come from the rule table only.")
    L.append("")
    L.append("| role pattern | n | type | shape-class | op (static) | prod op | verdict | "
             "measured ms/tok · GB/s | rule |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    sev_rank = {v: i for i, v in enumerate(VERDICT_ORDER)}
    for g in sorted(report_groups, key=lambda x: (sev_rank[x["verdict"]], -x["count"], x["pattern"])):
        meas = "; ".join(f"{m['model']} {m['tok_med_ms']} ms/tok"
                         + (f" · {m['gb_s']} GB/s" if m["gb_s"] != "-" else "")
                         + f" · {m['calls_per_tok']} c/tok" for m in g["measured"][:2]) or "-"
        dims = "x".join(str(d) for d in g["dims"]) + (" (mixed)" if g["dims_mixed"] else "")
        L.append(f"| `{g['pattern']}` | {g['count']} | {g['type']} [{dims}] | {g['shape']} | "
                 f"{g['op_static']} | {','.join(g['prod_ops']) or '-'} | **{g['verdict']}** | "
                 f"{meas} | {g['rule_id'] or '-'} |")
    L.append("")
    L.append("## Evidence & annotations")
    for g in sorted(report_groups, key=lambda x: (sev_rank[x["verdict"]], x["pattern"])):
        if g["verdict"] != "UNMEASURED" or g["notes"]:
            L.append(f"### `{g['pattern']}` [{g['type']}] — {g['verdict']}"
                     + (f" (rule `{g['rule_id']}`)" if g["rule_id"] else ""))
            if g["evidence"]:
                L.append(f"- evidence: {g['evidence']}")
            if g["source"]:
                L.append(f"- source: {g['source']}")
            for n in g["notes"]:
                L.append(f"- note: {n}")
    L.append("")
    L.append("## Rate-matrix provenance & method")
    L.append(f"- dataset: {RATE_PROVENANCE['dataset']}")
    L.append(f"- campaign: {RATE_PROVENANCE['campaign']}")
    L.append(f"- stack stamp: {RATE_PROVENANCE['stack_stamp']}")
    L.append(f"- bias: {RATE_PROVENANCE['bias']}")
    L.append("- UNMEASURED is a first-class verdict: promotion requires a rule citing a "
             "measurement (rule table is data — extend via code PR or --rules JSON).")
    L.append("- 'format support != format speed': dispatch coverage is shape-class-aware "
             "and per-role (memo §5 reading).")
    L.append("")
    md = "\n".join(L)
    if args.out:
        with open(args.out, "w") as f:
            f.write(md)
        print(f"wrote {args.out}")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
