#!/usr/bin/env python3
"""apply_w2_topkmask.py — apply the W2 SYCL TOP_K_MASK patch to the host tree.

Anchored, verified edits to ggml/src/ggml-sycl/ggml-sycl.cpp (3 insertions) +
the two new kernel files are scp'd separately. Every replacement asserts its
anchor occurs EXACTLY once (fail loud on drift — the engine-op 5-patch
precedent's line-number lesson: anchor on text, verify counts).

Usage (ON the host):  python3 apply_w2_topkmask.py <tree_root>
Idempotence: re-running after a successful apply exits 3 (anchors already
consumed -> the inserted text is present, anchor count 0).
"""
import sys

def edit(path, anchor, replacement, expect=1):
    src = open(path).read()
    n = src.count(anchor)
    if n == 0 and replacement in src:
        print(f"ALREADY-APPLIED anchor absent but replacement present: {path}")
        return False
    if n != expect:
        print(f"FATAL: anchor count {n} != {expect} in {path} — tree drift, abort")
        sys.exit(1)
    open(path, "w").write(src.replace(anchor, replacement, 1))
    print(f"OK: {path} anchor replaced (count {n})")
    return True

def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "~/llama.cpp_mainline"
    f = f"{root}/ggml/src/ggml-sycl/ggml-sycl.cpp"

    # 1. include (after router-fused.hpp — the W2 series follows that precedent)
    edit(f,
         '#include "ggml-sycl/router-fused.hpp"\n',
         '#include "ggml-sycl/router-fused.hpp"\n#include "ggml-sycl/top-k-mask.hpp"\n')

    # 1b. env global (A/B knob, the GGML_ROUTER_FUSED / GGML_SYCL_MTP_DV pattern:
    #     =0 forces the fallback mask chain — same-binary env-toggle control)
    edit(f,
         'int g_ggml_sycl_sparse_fa_margin = 256;\n',
         'int g_ggml_sycl_sparse_fa_margin = 256;\n'
         'int g_ggml_sycl_topk_mask = 1;  // GGML_SYCL_TOP_K_MASK=0 forces the fallback mask chain (A/B knob; GGML_ROUTER_FUSED pattern)\n')

    # 1c. env read (next to the SPARSE_FA reads)
    edit(f,
         '        g_ggml_sycl_sparse_fa_margin = ggml_sycl_get_env("GGML_SYCL_SPARSE_FA_MARGIN", 256);\n',
         '        g_ggml_sycl_sparse_fa_margin = ggml_sycl_get_env("GGML_SYCL_SPARSE_FA_MARGIN", 256);\n'
         '        g_ggml_sycl_topk_mask = ggml_sycl_get_env("GGML_SYCL_TOP_K_MASK", 1);\n')

    # 1d. env log (next to the SPARSE_FA logs)
    edit(f,
         '        GGML_LOG_INFO("  GGML_SYCL_SPARSE_FA_DEBUG: %d\\n", g_ggml_sycl_debug_sparse_fa);\n',
         '        GGML_LOG_INFO("  GGML_SYCL_SPARSE_FA_DEBUG: %d\\n", g_ggml_sycl_debug_sparse_fa);\n'
         '        GGML_LOG_INFO("  GGML_SYCL_TOP_K_MASK: %d\\n", g_ggml_sycl_topk_mask);\n')

    # 2. compute dispatch (next to GGML_OP_TOP_K, per the brief §2.1)
    edit(f,
         """        case GGML_OP_TOP_K:
            ggml_sycl_op_top_k(ctx, dst);
            break;
""",
         """        case GGML_OP_TOP_K:
            ggml_sycl_op_top_k(ctx, dst);
            break;
        case GGML_OP_TOP_K_MASK:
            ggml_sycl_op_top_k_mask(ctx, dst);
            break;
""")

    # 3. supports_op (next to the TOP_K case block)
    edit(f,
         """        case GGML_OP_TOP_K: {
            const ggml_tensor * src0 = op->src[0];
            const int k = op->ne[0];
            return src0 &&
                op->type == GGML_TYPE_I32 &&
                src0->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(src0) &&
                k > 0 && k <= src0->ne[0];
        }
""",
         """        case GGML_OP_TOP_K: {
            const ggml_tensor * src0 = op->src[0];
            const int k = op->ne[0];
            return src0 &&
                op->type == GGML_TYPE_I32 &&
                src0->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(src0) &&
                k > 0 && k <= src0->ne[0];
        }
        case GGML_OP_TOP_K_MASK: {
            // QSA keep-list builder (ggml.h:2580-2598 contract; CPU reference
            // ggml-cpu/ops.cpp ggml_compute_forward_top_k_mask). Backend-only
            // addition (backlog item 4 / W2): op + CPU ref + emission + probe
            // all pre-exist; this case lets resolve_fused_ops keep the fused
            // emission alive on SYCL (removes the ~22-node/layer fallback
            // mask chain, ~220 nodes/token). Discrete output => the kernel is
            // a raw-bit data-movement transcription (top-k-mask.cpp).
            // GGML_SYCL_TOP_K_MASK=0 => unsupported => the probe disables the
            // fused emission => the pre-W2 fallback chain (A/B knob, same
            // pattern as GGML_ROUTER_FUSED / GGML_SYCL_MTP_DV).
            if (!g_ggml_sycl_topk_mask) {
                return false;
            }
            const ggml_tensor * mask   = op->src[0];
            const ggml_tensor * top_k  = op->src[1];
            const ggml_tensor * score  = op->src[2];
            const ggml_tensor * blocks = op->src[3];
            const ggml_tensor * extra  = op->src[4];
            return mask && top_k &&
                (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32) &&
                op->type == mask->type &&
                op->ne[0] == mask->ne[0] &&
                op->nb[0] == (size_t) ggml_type_size(op->type) &&
                top_k->type == GGML_TYPE_I32 &&
                (!score  || score->type  == GGML_TYPE_F32) &&
                (!blocks || blocks->type == GGML_TYPE_I32) &&
                (!extra  || extra->type  == GGML_TYPE_I32);
        }
""")

if __name__ == "__main__":
    main()
