.. meta::
    :description: Release notes for vLLM Omni Neuron — diffusion-based image and video generation on AWS Trainium with vLLM Omni.
    :keywords: vllm omni neuron, vllm omni, diffusion, video generation, image generation, release notes, aws neuron sdk
    :date-modified: 2026-11-17

.. _vllm-omni-neuron_rn:

vLLM Omni Neuron Release Notes
===============================

**Latest version (in 2.34.0)**: 0.32.0.0.3.0 (Beta)

The vLLM Omni Neuron plugin is the recommended serving solution for diffusion and
multimodal generation models on AWS Trainium. It extends vLLM Omni with a Neuron
backend, providing the same vLLM Omni APIs and configuration you are already familiar
with. For an introduction, see :doc:`/vllm-omni-neuron/docs/index`.

For the supported models, features, and optimized NKI kernels, see the
`vLLM Omni Neuron README on GitHub <https://github.com/aws-neuron/vllm-omni-neuron#readme>`_.
For the release notes, see the `vLLM Omni Neuron releases on GitHub <https://github.com/aws-neuron/vllm-omni-neuron/releases>`_.

.. _vllm-omni-neuron-2-34-0-rn:

vLLM Omni Neuron [0.32.0.0.3.0] (Neuron 2.34.0 Release)
-------------------------------------------------------

Date of Release: 11/30/2026

This release adds five models:
:doc:`MiniMax-H3 </vllm-omni-neuron/docs/models/minimax-h3>`
and :doc:`LTX-2.3 </vllm-omni-neuron/docs/models/ltx2-22b>` for offline video+audio generation;
:doc:`LingBot-World-V2 </vllm-omni-neuron/docs/models/lingbot-world-v2>` for
:doc:`real-time interactive world rendering </vllm-omni-neuron/docs/tutorials/tutorial-lingbot-world-v2>`;
:doc:`FLUX.3 Action </vllm-omni-neuron/docs/models/flux3-action>` for
:doc:`robot action prediction </vllm-omni-neuron/docs/tutorials/tutorial-flux3-action>` with future-frame video prediction;
and :doc:`HunyuanVideo-1.5 </vllm-omni-neuron/docs/models/hunyuanvideo-1-5>` for offline video-only generation.
Wan2.2 now generates :doc:`1080p video </vllm-omni-neuron/docs/models/wan22-t2v-14b>`.
vLLM Omni Neuron 0.32.0.0.3.0 (Beta) upgrades to vLLM and vLLM Omni 0.32.0.

The :doc:`Wan2.2 T2V </vllm-omni-neuron/docs/models/wan22-t2v-14b>` latency is further improved by 26%
by optimizing ring attention to keep keys and values on chip, :doc:`image-to-video </vllm-omni-neuron/docs/models/wan22-i2v-14b>`
VAE encoding to process only each core's own tiles, and the :doc:`QKV kernel </vllm-omni-neuron/docs/model-dev/kernels/qkv-cte>`
to fuse the projection with Q/K normalization and RoPE.
This release also adds performance features that benefit most diffusion architectures: VAE patch parallelism,
:doc:`shared DiT compilation artifacts </vllm-omni-neuron/docs/guides/features-guide>`, and fused AdaLN block normalization.

For the full list of changes, including tutorials, bug fixes and known issues, please see the
`vLLM Omni Neuron releases on GitHub <https://github.com/aws-neuron/vllm-omni-neuron/releases>`_.

.. _vllm-omni-neuron-2-33-0-rn:

vLLM Omni Neuron [0.29.0.0.2.0] (Neuron 2.33.0 Release)
-------------------------------------------------------

vLLM Omni Neuron 0.29.0.0.2.0 (Beta) moves to native PyTorch ``torch.compile``
and improves Wan2.2 text-to-video and image-to-video generation performance on
Trn2 and Trn3. This version ships with vLLM Omni 0.29.0rc1.

For the full list of changes, see the `vLLM Omni Neuron releases on GitHub <https://github.com/aws-neuron/vllm-omni-neuron/releases>`_.

.. _vllm-omni-neuron-0-24-0-0-1-0-rn:

vLLM Omni Neuron [0.24.0.0.1.0] (Beta, September 30, 2026)
-----------------------------------------------------------

The initial Beta release of vLLM Omni Neuron supports Wan2.2 T2V-A14B (text to video) and
Wan2.2 I2V-A14B (image to video) on Trn2 and Trn3. It provides offline ``Omni.generate`` and the
OpenAI-compatible ``/v1/videos`` endpoint; Neuron-optimized NKI kernels for fused QKV projection,
const-max and ring attention, fused adaptive LayerNorm with FP8 quantization, and MLP; tensor,
context, Megatron sequence, classifier-free guidance, and VAE patch parallelism; and Cache-DiT
diffusion caching for faster Wan2.2-T2V generation.

For details, see the :doc:`model recipes </vllm-omni-neuron/docs/models/index>`, the
:doc:`deployment tutorial </vllm-omni-neuron/docs/tutorials/tutorial-wan22-14b>`, and the
`v0.24.0.0.1.0 release notes on GitHub <https://github.com/aws-neuron/vllm-omni-neuron/releases/tag/v0.24.0.0.1.0>`_.
