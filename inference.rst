.. meta::
   :description: Task-oriented entry point for inference on AWS Neuron — serve models with the vLLM Neuron and vLLM Omni Neuron plugins, the SGLang-Neuron plug-in, or native PyTorch.
   :keywords: AWS Neuron, Trainium, Inferentia, inference, vLLM, vLLM Neuron, SGLang, SGLang-Neuron, native PyTorch, LLM serving, NKI
   :date-modified: 2026-11-16

.. _inference-home:
.. _neuron-inference-overview:

=======================
Inference on AWS Neuron
=======================

AWS Neuron runs inference on AWS Trainium and Inferentia for large language models (LLMs),
image and video generation, and custom model architectures. This page helps you pick a
serving path — the vLLM Neuron plugin, vLLM Omni Neuron, SGLang-Neuron, or native PyTorch. Neuron supports
both low-latency online serving and high-throughput batch inference.

.. admonition:: Does this page fit your task?
   :class: tip

   **Use this page if** you are choosing how to serve a model on AWS Trainium or Inferentia and
   want the right path without knowing which library implements it.
   **Scenario:** you have a trained model (an open-weight LLM, a fine-tuned checkpoint, or a
   diffusion model) and want to deploy it for online or offline inference on Neuron.
   **Not this page if** you are training a model — see :ref:`training-home` instead.

vLLM Neuron
===========

The :ref:`vLLM Neuron plugin <vllm-neuron-home>` is the recommended path for serving
LLMs such as Llama 3.3 70B and gpt-oss on Neuron. It offers continuous
batching, prefix caching, speculative decoding, and quantization, and exposes both offline
batch inference and OpenAI-compatible online serving. Start from the
:doc:`online </vllm-neuron/docs/getting-started/quickstart-online-serving>` or
:doc:`offline </vllm-neuron/docs/getting-started/quickstart-offline-serving>` serving
quickstart, then follow a :doc:`model recipe </vllm-neuron/docs/model-recipes/index>`.
Setup, CLI flags, and feature configuration live on the vLLM Neuron landing page rather
than here.

vLLM Omni Neuron (Beta — diffusion and multimodal)
==================================================

For diffusion and multimodal generation models such as video generation, use the
:doc:`vLLM Omni Neuron plugin </vllm-omni-neuron/docs/index>`. It is an out-of-tree Neuron
backend for `vLLM Omni <https://github.com/vllm-project/vllm-omni>`_ that reuses vLLM Omni's
upstream serving components and adds Neuron-specific execution, caching, and sharding. See the
:doc:`model recipes </vllm-omni-neuron/docs/models/index>` for supported models and configurations.
To get started with Wan2.2, follow the
:doc:`online </vllm-omni-neuron/docs/getting-started/quickstart-online-serving-wan22>` or
:doc:`offline </vllm-omni-neuron/docs/getting-started/quickstart-offline-serving-wan22>`
serving quickstart. vLLM Omni Neuron is also published as a Neuron Deep Learning Container; see
the :doc:`vLLM Omni Neuron setup guide </vllm-omni-neuron/docs/getting-started/setup-guide>`.

SGLang-Neuron (Public Preview)
==============================

If your serving stack uses `SGLang <https://github.com/sgl-project/sglang>`_, use the
:ref:`SGLang-Neuron plug-in <sglang-neuron-home>`. It serves LLMs such as GPT-OSS-120B,
Kimi-K3, and Qwen3 on Trn3 instances, and diffusion models such as Wan2.2 on Trn2 instances
through SGLang Diffusion. You run it from the SGLang-Neuron container image. Start from the
:ref:`SGLang-Neuron quickstart <sglang-neuron-quickstart>`.

Native PyTorch
==============

All inference on Trainium runs on native PyTorch (TorchNeuron) underneath, and you can build on
it directly — running native PyTorch models with ``torch.compile``, developing a custom
inference framework, or adapting another model-serving framework for Trainium. A serving plugin
is the recommended path when it fits your model, but it is not required. See
:ref:`Native PyTorch inference on Neuron <inference-native-pytorch>` for how inference works on
Trainium and whether to use the ``torch-neuronx`` or ``libtorch-neuronx-lite`` package. If your
workflow is built around the Hugging Face ecosystem, you can also serve Neuron-compiled models
with `Optimum Neuron <https://huggingface.co/docs/optimum-neuron/index>`_, maintained by Hugging
Face.

Custom models and performance optimization
==========================================

To bring up a custom diffusion or multimodal generation model on Trn2/Trn3, the vLLM Omni
Neuron plugin (Beta) ships Neuron-optimized NKI kernels and reference implementations you can
adapt. See its :doc:`model onboarding guide </vllm-omni-neuron/docs/model-dev/onboarding-models>`.

To implement a custom model directly on native PyTorch, or to build a custom inference stack,
see :ref:`Native PyTorch inference on Neuron <inference-native-pytorch>`.

.. note:: Where NKI fits in inference

   The serving backends use :doc:`NKI </nki/index>` kernels internally — the
   :doc:`NKI Library </nki/library/index>` ships tuned attention, MoE, and quantization
   kernels for supported architectures.
   Write a custom NKI kernel when you need to close a remaining performance gap.

Learn the concepts
==================

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card::
      :link: /vllm-neuron/index
      :link-type: doc
      :class-card: sd-border-2

      **vLLM Neuron plugin**
      :bdg-info:`overview`
      ^^^
      The recommended path for serving LLMs on Neuron, with continuous batching, speculative decoding,
      quantization, and OpenAI-compatible online serving.

   .. grid-item-card::
      :link: /vllm-omni-neuron/docs/index
      :link-type: doc
      :class-card: sd-border-2

      **vLLM Omni Neuron plugin**
      :bdg-info:`overview`
      ^^^
      Serve diffusion and multimodal generation models on Neuron with vLLM Omni Neuron (Beta).

   .. grid-item-card::
      :link: sglang-neuron-overview
      :link-type: ref
      :class-card: sd-border-2

      **SGLang-Neuron plug-in**
      :bdg-info:`overview`
      ^^^
      Serve models with SGLang on Trainium from the SGLang-Neuron container image (Public Preview).

   .. grid-item-card::
      :link: inference-native-pytorch
      :link-type: ref
      :class-card: sd-border-2

      **Native PyTorch inference**
      :bdg-info:`overview`
      ^^^
      Run inference with native PyTorch on Trainium, and build a custom inference stack with
      the ``torch-neuronx`` or ``libtorch-neuronx-lite`` package.

Start serving
=============

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card::
      :link: /vllm-neuron/docs/getting-started/quickstart-online-serving
      :link-type: doc
      :class-card: sd-border-2

      **Online serving quickstart**
      :bdg-primary:`quickstart`
      ^^^
      Stand up an OpenAI-compatible vLLM Neuron server and send your first request.

   .. grid-item-card::
      :link: /vllm-neuron/docs/getting-started/quickstart-offline-serving
      :link-type: doc
      :class-card: sd-border-2

      **Offline serving quickstart**
      :bdg-primary:`quickstart`
      ^^^
      Run offline batch inference with vLLM Neuron for high-throughput workloads.

   .. grid-item-card::
      :link: /vllm-neuron/docs/model-recipes/llama-3
      :link-type: doc
      :class-card: sd-border-2

      **Llama 3 recipe**
      :bdg-primary:`how-to`
      :bdg-primary:`tutorial`
      ^^^
      End-to-end recipe for serving Llama 3 on Neuron with vLLM Neuron.

   .. grid-item-card::
      :link: /vllm-neuron/docs/tutorials/tutorial-eagle3-speculative-decoding-llama-3-1
      :link-type: doc
      :class-card: sd-border-2

      **EAGLE3 speculative decoding**
      :bdg-primary:`tutorial`
      ^^^
      Accelerate Llama 3.1 serving with EAGLE3 speculative decoding on Trn2/Trn3.

Archived inference frameworks
=============================

NxD Inference and NxD Core are archived and :ref:`no longer supported on Trn2 and Trn3
<announce-no-support-nxdi-nxd-core-inference-trn>`. See the
:ref:`archived documentation <inference-legacy-home>`.

Related
=======

- :ref:`vLLM Neuron <vllm-neuron-home>`: setup, feature guides, model recipes, and tutorials for
  serving LLMs on Neuron.
- :ref:`Training on Neuron <training-home>` — the task-oriented entry point for training
  models on Neuron.
