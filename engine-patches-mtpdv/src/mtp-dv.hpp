// mtp-dv.hpp — MTP fused draft-verify kernel (production) declarations
// (Phase 2 kernel backlog item 3, WI-2; design: docs/MTP-DRAFT-VERIFY.md /
// results/mtp-draft-verify-design/README.md §3.2 — backend-internal kernel
// selection inside ggml_sycl_mul_mat_id, NO new GGML_OP).
#pragma once

#include "ggml.h"

struct ggml_backend_sycl_context;

// Fused batched expert-read for the B>1 verify batch: eligibility-gated,
// returns true when the node was handled (zero host syncs — ids consumed on
// device). Falls through (returns false) on any unexpected shape — the stock
// grouped/per-expert paths remain as fallbacks (risk R3 mitigation).
bool ggml_sycl_mtp_dv_fused(ggml_backend_sycl_context & ctx,
                            const ggml_tensor * src0, const ggml_tensor * src1,
                            const ggml_tensor * ids, ggml_tensor * dst);