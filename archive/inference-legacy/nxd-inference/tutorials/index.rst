.. meta::
    :robots: noindex, nofollow
    :description: Comprehensive tutorials for NeuronX Distributed (NxD) Inference on AWS Neuron hardware, covering various LLM deployments and optimizations.
    :date-modified: 12/02/2025

.. _nxdi-tutorials-index:

NxD Inference Tutorials
========================

Welcome to the NeuronX Distributed (NxD) Inference tutorials collection. These step-by-step guides help you deploy and optimize large language models (LLMs) on AWS Neuron hardware. Learn how to run various models like Llama3, GPT, and more with different optimization techniques including speculative decoding, tensor parallelism, and disaggregated inference.

.. toctree::
    :maxdepth: 1
    :hidden:
    :caption: Tutorials

    Disaggregated Inference (1P1D) </archive/inference-legacy/nxd-inference/tutorials/disaggregated-inference-tutorial-1p1d>
    Disaggregated Inference </archive/inference-legacy/nxd-inference/tutorials/disaggregated-inference-tutorial>
    Flux Inference </archive/inference-legacy/nxd-inference/tutorials/flux-inference-tutorial>
    Flux Inpainting </archive/inference-legacy/nxd-inference/tutorials/flux-inpainting-inference-tutorial>
    Benchmark using Performance CLI </archive/inference-legacy/nxd-inference/tutorials/generating-results-with-performance-cli>
    GPT-OSS 120B </archive/inference-legacy/nxd-inference/tutorials/trn3-gpt-oss-120b-tutorial>
    Llama3.1 405B on Trn2 </archive/inference-legacy/nxd-inference/tutorials/trn2-llama3.1-405b-tutorial>
    Llama3.1 405B with Speculative Decoding </archive/inference-legacy/nxd-inference/tutorials/trn2-llama3.1-405b-speculative-tutorial>
    Llama3.1 70B Instruct Accuracy Evaluation </archive/inference-legacy/nxd-inference/tutorials/trn1-llama3.1-70b-instruct-accuracy-eval-tutorial>
    Llama3.1 8B with Multi-LoRA </archive/inference-legacy/nxd-inference/tutorials/trn2-llama3.1-8b-multi-lora-tutorial>
    Llama3.3 70B FP8 </archive/inference-legacy/nxd-inference/tutorials/trn2-llama3.3-70b-fp8>
    Llama3.3 70B with APC </archive/inference-legacy/nxd-inference/tutorials/trn2-llama3.3-70b-apc-tutorial>
    Llama3.3 70B with Data Parallelism </archive/inference-legacy/nxd-inference/tutorials/trn2-llama3.3-70b-dp-tutorial>
    Llama3.3 70B with Speculative Decoding </archive/inference-legacy/nxd-inference/tutorials/trn2-llama3.3-70b-tutorial>
    Llama4 </archive/inference-legacy/nxd-inference/tutorials/llama4-tutorial>
    Llama4 Legacy </archive/inference-legacy/nxd-inference/tutorials/llama4-tutorial-v0>
    Pixtral </archive/inference-legacy/nxd-inference/tutorials/pixtral-tutorial>
    Qwen3 MoE 235B </archive/inference-legacy/nxd-inference/tutorials/qwen3-moe-tutorial>
    Qwen2 VL 7B </archive/inference-legacy/nxd-inference/tutorials/qwen2-vl-tutorial>
    Speculative Decoding </archive/inference-legacy/nxd-inference/tutorials/sd-inference-tutorial>
    Qwen3-VL 8B </archive/inference-legacy/nxd-inference/tutorials/qwen3-vl-tutorial>

Llama
-----

.. grid:: 2
    :gutter: 3

    .. grid-item-card:: Llama3.1 405B on Trn2
        :link: /archive/inference-legacy/nxd-inference/tutorials/trn2-llama3.1-405b-tutorial
        :link-type: doc
        :class-card: sd-rounded-3

        Learn how to deploy Llama3.1 405B on a single Trn2 instance using NxD Inference with vLLM and explore performance optimization techniques.

    .. grid-item-card:: Llama3.1 405B with Speculative Decoding
        :link: /archive/inference-legacy/nxd-inference/tutorials/trn2-llama3.1-405b-speculative-tutorial
        :link-type: doc
        :class-card: sd-rounded-3

        Optimize Llama3.1 405B inference on Trn2 using vanilla fused speculative decoding techniques for improved performance.

    .. grid-item-card:: Llama3.1 70B Instruct Accuracy Evaluation
        :link: /archive/inference-legacy/nxd-inference/tutorials/trn1-llama3.1-70b-instruct-accuracy-eval-tutorial
        :link-type: doc
        :class-card: sd-rounded-3

        Evaluate the accuracy of Llama3.1 70B Instruct model on Trn1 hardware and learn how to measure model performance.

    .. grid-item-card:: Llama3.1 8B with Multi-LoRA
        :link: /archive/inference-legacy/nxd-inference/tutorials/trn2-llama3.1-8b-multi-lora-tutorial
        :link-type: doc
        :class-card: sd-rounded-3

        Learn how to use multiple LoRA adapters with Llama3.1 8B on Trn2 for efficient fine-tuning and domain-specific inference.

    .. grid-item-card:: Llama3.3 70B with Speculative Decoding
        :link: /archive/inference-legacy/nxd-inference/tutorials/trn2-llama3.3-70b-tutorial
        :link-type: doc
        :class-card: sd-rounded-3

        Deploy Llama3.3 70B on Trn2 instances and learn how to optimize performance with tensor parallelism and other NxD Inference features.

    .. grid-item-card:: Llama3.3 70B with Data Parallelism
        :link: /archive/inference-legacy/nxd-inference/tutorials/trn2-llama3.3-70b-dp-tutorial
        :link-type: doc
        :class-card: sd-rounded-3

        Explore data parallelism techniques for Llama3.3 70B on Trn2 to increase throughput for high-volume inference workloads.

    .. grid-item-card:: Llama3.3 70B with APC
        :link: /archive/inference-legacy/nxd-inference/tutorials/trn2-llama3.3-70b-apc-tutorial
        :link-type: doc
        :class-card: sd-rounded-3

        Deploy Llama3.3 70B on Trn2 with Automatic Prefix Caching (APC) to improve inference performance for repetitive patterns.

    .. grid-item-card:: Llama3.3 70B FP8 on Trainium2
        :link: /archive/inference-legacy/nxd-inference/tutorials/trn2-llama3.3-70b-fp8
        :link-type: doc
        :class-card: sd-rounded-3

        Deploy Llama3.3 70B FP8 quantized model on Trainium2.

    .. grid-item-card:: Llama4
        :link: /archive/inference-legacy/nxd-inference/tutorials/llama4-tutorial
        :link-type: doc
        :class-card: sd-rounded-3

        Deploy and optimize Llama4 models on AWS Neuron hardware using NxD Inference with various performance tuning options.

Qwen
----

.. grid:: 2
    :gutter: 3

    .. grid-item-card:: Qwen3 MoE 235B
        :link: /archive/inference-legacy/nxd-inference/tutorials/qwen3-moe-tutorial
        :link-type: doc
        :class-card: sd-rounded-3

        Learn how to deploy `Qwen/Qwen3-235B-A22B <https://huggingface.co/Qwen/Qwen3-235B-A22B>`__ with NxD Inference with various performance tuning options.

    .. grid-item-card:: Qwen3 VL 8B
        :link: /archive/inference-legacy/nxd-inference/tutorials/qwen3-vl-tutorial
        :link-type: doc
        :class-card: sd-rounded-3

        Learn how to deploy `Qwen/Qwen3-VL-8B-Thinking <https://huggingface.co/Qwen/Qwen3-VL-8B-Thinking>`__ on a single `trn2.48xlarge` instance.

    .. grid-item-card:: Qwen2 VL 7B
        :link: /archive/inference-legacy/nxd-inference/tutorials/qwen2-vl-tutorial
        :link-type: doc
        :class-card: sd-rounded-3

        Learn how to deploy `Qwen/Qwen2-VL-7B-Instruct <https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct>`__ with NxD Inference with various performance tuning options.

    .. grid-item-card:: Speculative Decoding (Qwen3-32B) on Trainium2
        :link: /archive/inference-legacy/nxd-inference/tutorials/sd-inference-tutorial
        :link-type: doc
        :class-card: sd-rounded-3

        Implement speculative decoding techniques with Qwen3-32B on Trn2 instances to accelerate LLM inference with NxD Inference.

GPT
---

.. grid:: 2
    :gutter: 3

    .. grid-item-card:: GPT-OSS 120B on Trainium3
        :link: /archive/inference-legacy/nxd-inference/tutorials/trn3-gpt-oss-120b-tutorial
        :link-type: doc
        :class-card: sd-rounded-3

        Deploy open-source GPT models on Trainium3 hardware using NxD Inference and explore Trn3-specific optimizations.

Flux
----

.. grid:: 2
    :gutter: 3

    .. grid-item-card:: Flux Inference
        :link: /archive/inference-legacy/nxd-inference/tutorials/flux-inference-tutorial
        :link-type: doc
        :class-card: sd-rounded-3

        Learn how to use Flux for efficient inference with NxD, enabling dynamic batch processing and optimized resource utilization.

    .. grid-item-card:: Flux Inpainting
        :link: /archive/inference-legacy/nxd-inference/tutorials/flux-inpainting-inference-tutorial
        :link-type: doc
        :class-card: sd-rounded-3

        Learn how to use the Flux-Fill model for efficient inference with NxD, enabling image inpainting/outpainting.

Pixtral
-------

.. grid:: 2
    :gutter: 3

    .. grid-item-card:: Pixtral Large Instruct
        :link: /archive/inference-legacy/nxd-inference/tutorials/pixtral-tutorial
        :link-type: doc
        :class-card: sd-rounded-3

        Learn how to deploy `mistralai/Pixtral-Large-Instruct-2411 <https://huggingface.co/mistralai/Pixtral-Large-Instruct-2411>`__ on a single `trn2.48xlarge` instance.

Techniques and tools
--------------------

.. grid:: 2
    :gutter: 3

    .. grid-item-card:: Disaggregated Inference
        :link: /archive/inference-legacy/nxd-inference/tutorials/disaggregated-inference-tutorial
        :link-type: doc
        :class-card: sd-rounded-3

        Implement disaggregated inference to distribute model components across multiple instances for large-scale LLM deployment.

    .. grid-item-card:: Disaggregated Inference (1P1D)
        :link: /archive/inference-legacy/nxd-inference/tutorials/disaggregated-inference-tutorial-1p1d
        :link-type: doc
        :class-card: sd-rounded-3

        Learn about the 1P1D (1 Prefill, 1 Decode) pattern for disaggregated inference to optimize latency and throughput.

    .. grid-item-card:: Benchmark using Performance CLI
        :link: /archive/inference-legacy/nxd-inference/tutorials/generating-results-with-performance-cli
        :link-type: doc
        :class-card: sd-rounded-3

        Use the Performance CLI tool to benchmark and generate performance results for NxD Inference deployments.
