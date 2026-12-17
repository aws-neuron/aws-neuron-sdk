---
myst:
  html_meta:
    description: "Index of per-kernel design references for vLLM Omni Neuron — what each vendored NKI kernel does, why it is shaped the way it is, and what to reconsider when adapting the pattern to another model."
    keywords: "NKI, kernel, reference implementation, vendored, Trainium, attention, ring attention, adaptive layer norm, AdaLN, QKV projection, qkv_cte, MXFP8, FGCC, all-gather, reduce-scatter, sequence parallelism, Wan2.2, MiniMax-H3, diffusion, paged attention, KV cache, block table, FlashAttention-2, LingBot-World, AR diffusion"
    content_type: "index"
    date-modified: "2026-12-01"
---

# Kernel implementations

Some of the performance in this plugin comes from NKI kernels that are vendored into the repository
and modified for a specific model, rather than imported unchanged from the NKI Library. The pages in
this section document those kernels: what each one computes, the design decisions behind its shape,
its calling interface, and what changes when you map the same pattern onto a different model.

## Kernel reference pages

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Const-max ring attention
:link: ring-attention-const-max
:link-type: doc

Ring attention with a constant softmax max. Replaces softmax's online row-max with a provable per-row bound, which frees the score matmul to stay K-stationary so the ring's K/V rotation overlaps attention compute.
:::

:::{grid-item-card} Fused adaptive LayerNorm and FP8 quantization
:link: adaln-quant
:link-type: doc

Fused adaptive LayerNorm. Collapses a gated residual add, a (Layer|RMS|no-)norm, a per-hidden affine/AdaLN modulation, and optional per-row FP8 quantization into one launch, hoisting the loop-invariant modulation broadcast out of the token loop.
:::

:::{grid-item-card} QKV projection with QK Distributed RMSNorm and RoPE fusion
:link: qkv-cte
:link-type: doc

MXFP8 QKV projection kernel with an across-heads (Distributed) RMSNorm and in-kernel all-reduce, a bundled rotate-half RoPE, plus PSUM I-group tiling and graduated weight prefetch.
:::

:::{grid-item-card} Paged FA2 cache attention
:link: paged-fa2-cache-attention
:link-type: doc

Exact FlashAttention-2 over a paged KV cache for chunk-causal DiTs (LingBot-World). Reads the history through a per-head block table with an on-chip sink + window mask, all-gathers the chunk's K/V over CP inside the history pass, and writes the commit into the pool in place, block by block, so one graph serves every chunk; runs on Trainium 2 and Trainium 3 at LNC 1 and LNC 2.
:::

:::{grid-item-card} FGCC all-gather and reduce-scatter projections
:link: fgcc
:link-type: doc

Fine-grained collective compute for sequence-parallel projections on Trainium2. Chunks the all-gather before an all-gather + matmul or SwiGLU projection, and the reduce-scatter after a matmul + reduce-scatter projection, and issues them from inside the kernel so each chunk moves behind the matmuls, starting on the rank's own rows.
:::

::::

Wan2.2 vendors other kernels — the MLP variants and the distributed VAE
components — that are not documented here yet.

## Where the vendored kernels live

Each model keeps its own copy under `vllm_omni_neuron/kernels/<model>/`: `wan2_2/`,
`minimax_h3/`, `flux/`, `flux3_action/`, `lingbot_world/`, `hunyuan_video_1_5/` and `ltx2/`. A
kernel that several models use is cloned into each folder that needs it. For example, the
const-max ring and fused AdaLN kernels each exist five times. An edit to one model's copy cannot
change another model's numerics. Each page links to the copy of the model that it describes,
and to the Wan2.2 copy for a shared kernel. The
[kernels README](https://github.com/aws-neuron/vllm-omni-neuron/blob/main/vllm_omni_neuron/kernels/README.md)
gives the layout rules and how to re-vendor a copy.

## When a kernel belongs here

These pages are for kernels you are expected to **read and adapt**. If you only want to call an
operation as it ships, the NKI Library's API reference is the right place, and adapting a vendored
copy is the wrong move — you would be forking away from upstream fixes for no benefit.

A page in this section exists because the kernel embodies a design decision worth reusing. It is
written to be useful even if you never run the kernel itself.

## Related information

- [Context parallelism](../../design/context_parallelism.md) — the parallelism strategy the attention kernel
  implements
- [Design: Engine, Worker, and Model Integration](../../design/vllm_omni_neuron_overview.md) — where kernels
  sit in the runtime
- [Onboard a model to vLLM-Omni Neuron](../onboarding-models.md) — the model-development
  workflow these kernels plug into

:::{toctree}
:maxdepth: 1
:hidden:

Const-max ring attention <ring-attention-const-max>
Fused adaptive LayerNorm and FP8 quantization <adaln-quant>
QKV projection with QK Distributed RMSNorm and RoPE fusion <qkv-cte>
Paged FA2 cache attention <paged-fa2-cache-attention>
FGCC all-gather and reduce-scatter projections <fgcc>
:::
