#ifndef GGML_SYCL_TOP_K_MASK_HPP
#define GGML_SYCL_TOP_K_MASK_HPP

#include "common.hpp"

// QSA keep-list builder op (GGML_OP_TOP_K_MASK, backlog item 4 / W2): device
// replacement for the ~22-node/layer fallback mask chain in the qwen4exp
// indexer path (src/models/qwen4exp.cpp fused branch). Semantics = the CPU
// reference ggml_compute_forward_top_k_mask EXACTLY (ggml-cpu/ops.cpp); the
// output is discrete (mask-value bits / -inf bits), so the kernel is a raw-bit
// data-movement transcription and bit-exact parity with the CPU golden is the
// gate (no fp tolerance class — engine-op §B.ii-5 does not apply).
//
// Two ordered launches (fill -inf, then scatter keeps) on the compute stream;
// USM-only pointers; WG-padded nd_range with gid guards (LZ uniform-WG class).
void ggml_sycl_op_top_k_mask(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

#endif  // GGML_SYCL_TOP_K_MASK_HPP