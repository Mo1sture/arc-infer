# arc-infer

A Battlemage XMX-native LLM inference engine for Intel Arc Pro B-series GPUs, targeting
the **Arc Pro B50** (16 GB, 70 W). Goal: ninfer-class specialization for Qwen models —
MTP speculative decoding, aggressive quantization, OpenAI-compatible serving — rebuilt
from the ground up around Intel's Xe2 matrix hardware (XMX/DPAS) to maximize
**performance per watt**, not ported from CUDA.

Status: **Phase 0 — research complete, engine not yet started.** See
[docs/RESEARCH.md](docs/RESEARCH.md) for the landscape and
[docs/PLAN.md](docs/PLAN.md) for the phased work plan.

## Target hardware

| Spec | Arc Pro B50 |
|---|---|
| Architecture | Intel Xe2 (Battlemage, BMG-G21), TSMC N5 |
| Compute | 16 Xe cores, 128 XMX engines, 170 peak INT8 TOPS, 10.65 TFLOPS FP32 |
| Memory | 16 GB GDDR6, 128-bit, 224 GB/s, ECC |
| Power | 70 W TBP, no power connector (slot-powered), 2-slot low profile |
| Host | PCIe 5.0 x8 |

## Why this exists

On NVIDIA, ninfer demonstrated that a single-model-specialized engine (MTP drafting,
custom quantization, CUDA-graph decode, prefix caching) beats general stacks by a wide
margin per watt. On Intel Arc the closest equivalents today are: vLLM-XPU / OpenVINO
(general serving stacks), llama.cpp SYCL (general engine with XMX kernels), and
arcint (llama.cpp + Intel kernel patches for B60/B70). Nothing yet combines
ninfer-style Qwen specialization with a Battlemage-XMX-native kernel and runtime path
on the 70 W B50. That is the gap this project targets.

## Repository conventions

- `master` is the mainline; work lands via feature branches and PRs.
- Every commit is pushed to the Gitea remote (`http://gitea-host:3000/admin/arc-infer`).
- Research claims in docs carry numbered citations resolved in
  [docs/RESEARCH.md](docs/RESEARCH.md) §Sources.
- Planned license: Apache-2.0 (matching the ninfer ecosystem it interoperates with).
