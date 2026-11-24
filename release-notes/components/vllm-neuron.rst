.. meta::
    :description: Release notes for vLLM Neuron — high-performance LLM inference serving on AWS Trainium.
    :keywords: vllm neuron, vllm, inference, serving, release notes, aws neuron sdk
    :date-modified: 2026-11-17

.. _vllm-neuron_rn:

vLLM Neuron Release Notes
==========================

**Latest version (in 2.34.0)**: 0.32.0.1.3.0

vLLM Neuron is an open-source vLLM plugin for high-performance LLM inference
serving on AWS Trainium. For an introduction, see
:doc:`/vllm-neuron/docs/index`.

For the complete release notes for each version, see the `vLLM Neuron releases on GitHub <https://github.com/vllm-project/vllm-neuron/releases>`_.

.. _vllm-neuron-2-34-0-rn:

vLLM Neuron [0.32.0.1.3.0] (Neuron 2.34.0 Release)
--------------------------------------------------

Date of Release: 11/30/2026

vLLM Neuron 0.32.0.1.3.0 is generally available (GA) and is no longer in Beta
(:ref:`announce-vllm-neuron-ga`).
This version ships with vLLM 0.32.0. It adds
:doc:`multi-LoRA serving </vllm-neuron/docs/guides/features-guide>`,
:doc:`structured outputs with async scheduling </vllm-neuron/docs/design/vllm/structured-outputs-and-tool-calling>`,
CPU KV cache offloading, and
:doc:`KV-cache-aware routing with llm-d </vllm-neuron/docs/tutorials/tutorial-llmd-production-serving>`.
:doc:`Model Runner V2 </vllm-neuron/docs/guides/features-guide>` is now the
default for GPT-OSS, EAGLE3 and DFlash speculative decoding, Qwen3-VL, and
Qwen3-ASR. GPT-OSS-120B adds
:doc:`decode megakernel variants </vllm-neuron/docs/design/vllm/gpt-oss-gk-decode>`
for 512 and 1024 concurrent decode sequences on Trn3.
:doc:`Encoder-disaggregated inference </vllm-neuron/docs/tutorials/tutorial-epd-1e-1pd-xeypd>`
for Qwen3-VL adds a topology with separate vision encoder, prefill, and decode
servers.

LNC 1 is now the default logical NeuronCore configuration. To use LNC 2, set
``NEURON_LOGICAL_NC_CONFIG=2`` or the ``logical_nc_config`` option in
:doc:`--additional-config </vllm-neuron/docs/design/vllm/additional-config>`.

Neuron 2.34 is the last release that includes ``libtorch-neuronx-lite``.
vLLM Neuron is moving to ``torch-neuronx``, the
:ref:`native PyTorch backend <torch-neuron-home>`, which replaces it
(:ref:`announce-eos-libtorch-neuronx-lite`).

For the full list of changes, see the `vLLM Neuron releases on GitHub <https://github.com/vllm-project/vllm-neuron/releases>`_.

.. _vllm-neuron-2-33-0-rn:

vLLM Neuron [0.29.0.1.2.0] (Neuron 2.33.0 Release)
--------------------------------------------------

vLLM Neuron 0.29.0.1.2.0 (Beta) moves to native PyTorch ``torch.compile`` as
the default compilation path and improves inference performance: GPT-OSS-120B
serves up to 2.5x more throughput than Neuron 2.32, and Qwen3-VL-32B up to 38%
more, with faster server startup. Model Runner V2 is now the default
for supported dense models. It adds Qwen3-32B dense model support and
Qwen3-ASR-1.7B for speech-to-text. This version ships with vLLM 0.29.0, and adds PyTorch 2.13,
Python 3.14, and Ubuntu 26.04 support.

For the full list of changes, see the `vLLM Neuron releases on GitHub <https://github.com/vllm-project/vllm-neuron/releases>`_.

.. _vllm-neuron-2-32-0-rn:

vLLM Neuron [0.24.0.1.1.0] (Neuron 2.32.0 Release)
--------------------------------------------------

Neuron 2.32.0 is the first Neuron SDK release to include vLLM Neuron (Beta), shipping 0.24.0.1.1.0 with
vLLM 0.24.0. For the release notes, see the
`0.24.0.1.1.0 release on GitHub <https://github.com/vllm-project/vllm-neuron/releases/tag/v0.24.0.1.1.0>`_.

.. _vllm-neuron-0-21-0-1-0-0-rn:

vLLM Neuron [0.21.0.1.0.0] (Beta, July 20, 2026)
------------------------------------------------

vLLM Neuron Beta (0.21.0.1.0.0) was released standalone on July 20, 2026, for Neuron SDK 2.31.0 and vLLM 0.21.0,
as an enhanced vLLM plugin for serving models on Trn2 and Trn3 that implements models directly within the
plugin, with no dependency on NxD Inference. Starting with this release, vLLM Neuron versions follow the
pattern ``<vLLM version>.<plugin version>`` (0.21.0.1.0.0 = vLLM 0.21.0, plugin 1.0.0); earlier releases
(0.1.0 through 0.5.3) were the NxD Inference-based plugin.

See :ref:`vLLM Neuron Beta now available <whats-new-2026-07-20-vllm-neuron-beta>` and the
`0.21.0.1.0.0 release on GitHub <https://github.com/vllm-project/vllm-neuron/releases/tag/v0.21.0.1.0.0>`_.
