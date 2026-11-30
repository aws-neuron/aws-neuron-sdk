---
myst:
  html_meta:
    description: "Model recipe for deploying the Llama 3 family (1B, 8B, 70B) with vLLM Neuron, including supported checkpoints, feature support, static FP8 and EAGLE3 support, accuracy results, and a link to the end-to-end deployment tutorial for Llama 3.3 70B on Trn2/Trn3."
    keywords: "vLLM, Neuron, Llama 3, Llama-3.2-1B, Llama-3.1-8B, Llama-3.3-70B, FP8, ModelOpt, EAGLE3, speculative decoding, model recipe, model card, LLM serving, Trn2, Trn3, Trainium"
    date-modified: "2026-11-19"
---

# Llama 3 Model Recipe

<!-- Content type: model-card -->
<!-- Jira: NDOC-184 -->

## Introduction

[Llama 3](https://huggingface.co/collections/meta-llama/llama-3) is a family of
open-weight, decoder-only text language models from Meta, instruction-tuned for
chat and general task-following. This recipe covers three sizes across the Llama
3.1 / 3.2 / 3.3 releases — a 1B, an 8B, and a 70B — which share the same
architecture and serving path and differ only in scale and the parallelism
degree used to serve them.

Llama 3 is supported for inference serving with
[vLLM](https://github.com/vllm-project/vllm) using the Neuron SDK on AWS
Trainium2 (`trn2`) and Trainium3 (`trn3`) hardware.

**Compatible model checkpoints:**

| Model | HuggingFace | Hardware | Quantization |
|-------|-------------|----------|--------------|
| Llama 3.2 1B Instruct | [meta-llama/Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) | Trn2, Trn3 | BF16, FP8 (static) |
| Llama 3.1 8B Instruct | [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | Trn2, Trn3 | BF16, FP8 (static) |
| Llama 3.3 70B Instruct | [meta-llama/Llama-3.3-70B-Instruct](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct) | Trn2, Trn3 | BF16, FP8 (static) |

> The three sizes are byte-identical in serving path; only the tensor-parallel
> degree changes. All three run in BF16 out of the box, and all three accept a
> static FP8 checkpoint (see below). There is **no quantization difference
> between Trn2 and Trn3** — both run the same static FP8 checkpoints.

### Quantization

Llama 3 supports **tensor-wide (per-tensor) static FP8** checkpoints in the
[NVIDIA ModelOpt](https://github.com/NVIDIA/TensorRT-Model-Optimizer) format,
for example
[nvidia/Llama-3.3-70B-Instruct-FP8](https://huggingface.co/nvidia/Llama-3.3-70B-Instruct-FP8).
The checkpoint carries per-tensor static weight, activation, and KV-cache scales
in its `quantization_config` (`quant_method: "modelopt"`, `quant_algo: "FP8"`).
The Neuron backend detects the format and loads the FP8 weights automatically —
you do **not** set vLLM's `--quantization` flag. See the
[FP8 static weight quantization](../guides/features-guide.md#fp8-static-weight-quantization)
section of the features guide for details.

Both Trn2 and Trn3 run the same static FP8 checkpoints. Internally, Trn3 routes
FP8 matmuls through STATIC_MX kernels for a prefill speedup, but the checkpoint
and the way you launch the server are identical on both platforms.

### Speculative decoding

Llama 3 supports **EAGLE3** speculative decoding. Pair a target checkpoint with
a matching EAGLE3 draft, for example
[RedHatAI/Llama-3.3-70B-Instruct-speculator.eagle3](https://huggingface.co/RedHatAI/Llama-3.3-70B-Instruct-speculator.eagle3)
as the draft for `meta-llama/Llama-3.3-70B-Instruct`. Under greedy sampling
EAGLE3 is a lossless acceleration — the target model's output is unchanged. See
the [EAGLE3 speculative decoding tutorial](../tutorials/tutorial-eagle3-speculative-decoding-llama-3-1.md)
for an end-to-end walkthrough and acceptance-rate tuning.

## Features

Per-model feature availability for Llama 3. See the
[features guide](../guides/features-guide.md) for configuration details.

| Category | Feature | Status | Runner |
|---|---|---|---|
| **Inputs** | Text | ✅ | MRv2 |
| **Quantization** | BF16 weights | ✅ | MRv2 |
| | FP8 static (per-tensor, ModelOpt) | ✅ | MRv2 |
| | KV cache FP8 | ✅ | MRv2 |
| **Parallelism** | Tensor parallelism (TP) | ✅ | MRv2 |
| | Data parallelism (DP) | ✅ (see [Known issues](#known-issues)) | MRv2 |
| | Expert parallelism (EP) | N/A | n/a |
| | Pipeline parallelism (PP) | ❌ | n/a |
| **Performance** | Continuous batching | ✅ | MRv2 |
| | Segmented prefill | ✅ | MRv2 |
| | Prefix caching (APC) | ✅ | MRv2 |
| | Speculative decoding (EAGLE3) | ✅ | MRv2 |
| | Speculative decoding (DFlash) | ✅ | MRv2 |
| | Disaggregated inference (1P1D / xPyD) | ✅ | MRv2 |
| | On-device sampling (greedy, top-k, top-p) | ✅ | MRv2 |
| | Async scheduling | ✅ | MRv2 |
| **Serving** | Structured outputs / tool calling | ✅ | MRv2 (MRv1 with speculative decoding). Jump-forward and speculative decoding need `--no-async-scheduling` |
| | Multi-LoRA (BF16) | ✅ (70B at LNC 2, see [Known issues](#known-issues)) | MRv2 |
| **Compilation** | torch.compile (XLA backend) | ✅ | MRv2 |
| | CPU mode (testing) | ✅ | MRv2 (MRv1 with `enforce_eager`) |

**Status legend:**

- ✅ Supported: integrated and tested for Llama 3
- ❌ Not supported: may be considered for future releases
- N/A Not applicable to this (dense) architecture

**Runner** is the model runner that the plugin selects by default: Model Runner
V2 (MRv2) or Model Runner V1 (MRv1).

The [deployment tutorial](../tutorials/tutorial-llama3-70b.md) walks through
deploying Llama 3.3 70B in static FP8 on a single Trn2 or Trn3 instance with
tensor parallelism.

Attention and MLP data parallelism select MRv1. See
[Model Runner V2](../guides/features-guide.md#model-runner-v2) for details.

DFlash is not validated with FP8 KV caches, including the packed layout of the
deployment tutorial. DFlash with data parallelism, decode-context parallelism
or KV transfer selects MRv1.

## Known issues

- **Data parallelism (DP) throughput does not scale as expected**, due to a vLLM
  DP load-balancing issue. **Mitigation:** run multiple DP1 servers (e.g. 4× DP1
  in place of one DP4) and let a higher-level router balance requests across them.
- **Llama 3.3 70B FP8 on Trn3 does not compile below TP64 at LNC 1.** On Trn3,
  FP8 uses the STATIC_MX kernels. At LNC 1 the decode MLP kernel does not fit in
  the on-chip memory of one core at TP16 or TP32. The compile stops with
  `NCC_INKI016 Kernel validation exception: Stack out of memory`.
  **Mitigation:** set `--additional-config '{"logical_nc_config": 2}'`, or use
  TP64. See [logical_nc_config](../design/vllm/additional-config.md#logical_nc_config).
- **Multi-LoRA on Llama 3.1 70B does not compile at LNC 1.** At LNC 1, the LoRA
  prefill MLP kernel does not fit in the on-chip memory for a hidden size of
  8192. The compile stops with an `NCC_EGCA111` error. **Mitigation:** set
  `--additional-config '{"logical_nc_config": 2}'`. See
  [Multi-LoRA](../guides/features-guide.md#multi-lora).

## Accuracy Evaluation

Accuracy measured on real hardware against the Neuron 2.32 release build
(plugin sha `f9548908`). GSM8K scores use `flexible-extract` (n=100).

| Model | Precision | GSM8K |
|-------|-----------|:-----:|
| Llama 3.3 70B | BF16 | 0.95 |
| Llama 3.3 70B | Static FP8 | 0.95 |

FP8 is within measurement noise of BF16 on GSM8K at 70B — there is no
meaningful accuracy cost from quantization at this scale.

**Reproduce:** Serve the checkpoint following the
[tutorial](../tutorials/tutorial-llama3-70b.md), then run the evaluation harness
against the running server over its OpenAI-compatible endpoint. See the
[accuracy debugging guide](../model-dev/accuracy-debugging-guide.md) for the
evaluation workflow.

## Tutorials

- [Tutorial: Deploy Llama 3.3 70B (FP8) with vLLM Neuron](../tutorials/tutorial-llama3-70b.md)
  — End-to-end single-instance deployment recipe for Llama 3.3 70B in static FP8.
- [EAGLE3 speculative decoding tutorial](../tutorials/tutorial-eagle3-speculative-decoding-llama-3-1.md)
  — Add an EAGLE3 draft model for higher decode throughput.
