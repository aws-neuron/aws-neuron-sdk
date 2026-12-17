.. meta::
   :description: Reference list of the models that SGLang-Neuron serves on AWS Trainium. LLMs on Trn3 (trn3.48xlarge and Trn3 UltraServer) and diffusion models on Trn2 (trn2.48xlarge).
   :keywords: SGLang, SGLang-Neuron, supported models, Kimi-K3, GLM-5.2, Qwen3.5, Qwen3, GPT-OSS-120B, GLM-4, DeepSeek-V2-Lite, FLUX.1-dev, Wan2.2, MiniMax-H3, LingBot-World-V2, AWS Neuron, Trn3, Trn2
   :date-modified: 2026-12-11

.. _sglang-neuron-supported-models-ref:

Reference: SGLang-Neuron supported models
=========================================

.. note::

   SGLang-Neuron is in public preview. Features, APIs, and supported models can change in later releases.

Applies to
----------

SGLang-Neuron 0.2.0 in the container image ``public.ecr.aws/neuron/pytorch-inference-sglang-neuron:0.2.0-neuronx-py314-sdk2.34.1-ubuntu26.04``.

Overview
--------

This page lists the models that SGLang-Neuron serves. The plug-in refuses to launch a model architecture that is not in its model catalog.

- The LLMs run on trn3.48xlarge instances. Kimi-K3 needs a Trn3 UltraServer, with at least two trn3.48xlarge instances connected by a switch. The LLMs are served text only.
- Starting with SGLang-Neuron 0.2.0, Qwen3-0.6B, Qwen3-8B, GLM-4-9B, Qwen3-30B-A3B, and GPT-OSS-120B also run on Trn3 Gen2 instances with an aarch64 host CPU (``trn3en.24xlarge``). Trn3 Gen2 has fewer Trainium3 chips per server, so medium and large models can need more than one node. Kimi-K3, GLM-5.2, Qwen3.5-397B-A17B, and DeepSeek-V2-Lite run on trn3.48xlarge only.
- The diffusion models run on trn2.48xlarge instances through SGLang Diffusion.

Abbreviations in the tables: TP is tensor parallelism, EP is expert parallelism, CP is context parallelism, DP is data parallelism, PP is pipeline parallelism, DCP is decode context parallelism, and CFG is classifier-free guidance parallelism. *Aggregated* means one server does both prefill and decode. *Disaggregated* means a prefill server and a decode server on different nodes.

Large language models
---------------------

.. list-table::
   :header-rows: 1
   :widths: 20 15 45 20

   * - Model
     - Instances
     - Layouts
     - Example folder
   * - Kimi-K3
     - Three trn3.48xlarge (decode nodes in a Trn3 UltraServer)
     - Disaggregated only. A prefill server of PP8 x TP16 x DCP16 on one node, and a decode server over two nodes (8 DP-attention groups of attention TP32, EP256, DCP32) with DSPARK speculative decoding. MXFP4 experts and an FP8 KV cache. Context of up to 1M tokens. Checkpoint ``moonshotai/Kimi-K3``.
     - ``kimi_k3``
   * - GLM-5.2 (MXFP4)
     - Two trn3.48xlarge
     - Disaggregated only. A prefill server of 4 pipeline stages at TP32 or 16 stages at TP8, and a decode server that runs a giga kernel at TP128 with 32 slots of 128K or 1M positions. Asynchronous multi-token prediction (MTP) speculative decoding. Requires the Neuron SDK 2.34.1 package versions. Runs on trn3.48xlarge (x86_64 host) only.
     - ``glm52``
   * - Qwen3.5-397B-A17B
     - One or two trn3.48xlarge
     - Aggregated and disaggregated (one prefill server and one decode server). TP128 as eight DP-attention replicas of attention TP16, with EP128. A whole-model megakernel with MXFP8 experts, from the FP8 checkpoint. Greedy sampling only. Context of up to 256K tokens.
     - ``qwen35``
   * - GPT-OSS-120B
     - One or two trn3.48xlarge. Also Trn3 Gen2 (``trn3en.24xlarge``, aarch64 host)
     - Aggregated (TP8 x EP8) and disaggregated. MXFP4 experts and an FP8 KV cache. The disaggregated decode uses DP attention or the giga kernel.
     - ``gpt_oss_120b``
   * - Qwen3-8B
     - One or two trn3.48xlarge. Also Trn3 Gen2 (``trn3en.24xlarge``, aarch64 host)
     - Aggregated (TP4 or TP8) and disaggregated (TP4).
     - ``qwen3_8b``
   * - Qwen3-0.6B
     - One or two trn3.48xlarge. Also Trn3 Gen2 (``trn3en.24xlarge``, aarch64 host)
     - Aggregated and disaggregated. TP4.
     - ``qwen3_0p6b``
   * - Qwen3-30B-A3B
     - One or two trn3.48xlarge. Also Trn3 Gen2 (``trn3en.24xlarge``, aarch64 host)
     - Aggregated and disaggregated. TP4 with EP4.
     - None
   * - GLM-4-9B
     - One or two trn3.48xlarge. Also Trn3 Gen2 (``trn3en.24xlarge``, aarch64 host)
     - Aggregated and disaggregated. TP4. Checkpoint ``zai-org/GLM-4-9B-0414``.
     - ``glm4_9b``
   * - DeepSeek-V2-Lite
     - One or two trn3.48xlarge
     - Aggregated and disaggregated. TP4. Multi-head latent attention (MLA) over a paged MLA KV cache.
     - ``deepseek_v2_lite``

Diffusion models
----------------

All diffusion models run on one trn2.48xlarge instance.


.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - Model
     - Task
     - Layout
   * - FLUX.1-dev
     - Text to image
     - TP8 x CP8 on 64 logical NeuronCores.
   * - FLUX.3-Action
     - Robot actions for the DROID checkpoints
     - ``sd`` and ``gd`` at TP4 or TP4 x CP2, and ``base`` at TP4 x CFG2, on 4 or 8 NeuronCores. BF16.
   * - MiniMax-H3
     - Text and keyframes to video and audio
     - TP8 x CP8 on 64 logical NeuronCores.
   * - Wan2.2 A14B
     - Text to video and image to video
     - TP4 x CP8 x CFG2 on 64 logical NeuronCores. BF16. Example folder ``wan22``.
   * - LingBot-World-V2
     - Real-time image to world
     - The diffusion transformer at TP8 x CP8 on 64 NeuronCores (LNC=1), and the text encoder (UMT5) and the VAE on 16 more NeuronCores. BF16.

Related reference
-----------------

- :ref:`SGLang-Neuron feature compatibility <sglang-neuron-feature-compatibility-ref>`
- :ref:`SGLang-Neuron configuration reference <sglang-neuron-configuration-ref>`
- :ref:`SGLang-Neuron release notes <sglang_rn>`
- `Model recipes in the sglang-neuron repository <https://github.com/sgl-project/sglang-neuron/tree/main/docs/model-recipes>`__
- `Examples in the sglang-neuron repository <https://github.com/sgl-project/sglang-neuron/tree/main/examples>`__
