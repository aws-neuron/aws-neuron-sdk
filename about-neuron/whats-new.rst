.. _main_whats-new:

.. meta::
    :description: Blog posts for the latest features and updates for the AWS Neuron SDK
    :date-modified: 2026-12-17

What's New in the AWS Neuron SDK
================================

*Explore detailed posts about the latest releases, updates, and upcoming changes to the AWS Neuron SDK.*

.. grid:: 1
    :gutter: 2

    .. grid-item-card::
        :link: /release-notes/index
        :link-type: doc
        :class-card: sd-border-2

        **Neuron Release Notes**
        ^^^
        **Latest release**: 2.34.1 (12/17/2026)

----

.. _whats-new-2026-12-15-v2_34_1:

Neuron Release 2.34.1: support for Trn3 Gen2 instances with Arm-based (aarch64) hosts
-------------------------------------------------------------------------------------

**Posted on**: December 17, 2026

Today we are releasing Neuron 2.34.1. This release adds support for Arm-based (aarch64) host CPUs, starting with Amazon EC2 Trn3 Gen2 instances (``trn3en.24xlarge``). These instances have Trainium3 chips and an AWS Graviton host CPU. Neuron components now ship aarch64 builds, and container images use one release tag for both x86_64 and aarch64 hosts. Support in this release is functional, and some limits apply. See :ref:`aarch64-support`. 

What's in this release
^^^^^^^^^^^^^^^^^^^^^^^

* **Neuron on aarch64 hosts** – Adds functional support for Trn3 Gen2 instances with an aarch64 host CPU. Debian packages use the ``arm64`` architecture suffix, Python wheels use the ``linux_aarch64`` platform tag, and container images use a multi-architecture release tag. See :ref:`aarch64-support` and :ref:`aarch64-known-limits-ref`.

* **SGLang-Neuron 0.2.0 (Public Preview)** – Supports Trn3 Gen2 UltraServers with an aarch64 host CPU, including prefill-decode disaggregation across nodes. LingBot-World-V2, MiniMax-H3, and Wan2.2 now run on Trn3, and FP8 DiT inference makes Wan2.2 480p text-to-video 22% faster than BF16 on Trn3. Real-time 480p serving of LingBot-World-V2 on Trn3 costs 20% less, and new NKI kernels reduce MiniMax-H3 text-to-video-and-audio latency on Trn3 by 14%. One multi-architecture image tag works on aarch64 and x86_64 hosts. See :ref:`sglang-2-34-1-rn`.

* **NKI 0.8.1** – A patch release. The new opt-in ``CompileConfig(direct_loop_branches=True)`` option removes the branch blocks around eligible rolled loops. The scheduling APIs can swap the lifetimes of SBUF buffers pinned to the same ``address`` and can reorder more instructions, and the experimental memory-clobber check for ``Allocation.LINEAR`` rejects fewer valid kernels. See :ref:`nki-2-34-1-rn`.

For the full release notes, see :ref:`neuron-2-34-1-whatsnew`.

----

.. _whats-new-2026-11-30-v2_34:

Neuron Release 2.34.0: generally available LLM serving with vLLM Neuron, MXFP8 training on Trn3, and dynamic control flow in NKI kernels
-------------------------------------------------------------------------------------------------------------------------------------------------

**Posted on**: November 30, 2026

Today we are releasing Neuron 2.34.0. :ref:`vLLM Neuron <announce-vllm-neuron-ga>` is now generally available for large language model (LLM) inference, and adds serving for multiple low-rank adaptation (LoRA) adapters and key-value (KV) cache-aware routing with llm-d. :ref:`vLLM Omni Neuron <vllm-omni-neuron-2-34-0-rn>` adds models for video generation, including real-time video and video with audio, and for robot policies.

This release adds training in the microscaling 8-bit floating-point (MXFP8) format on Amazon EC2 Trn3 instances with :ref:`TorchTitan Neuron <torchtitan-neuron-2-34-0-rn>`. Since Neuron 2.33.0, :ref:`TorchNeuron <torchneuron-2-34-0-rn>` runs more of the standard PyTorch API, and runs grouped matrix multiplications and FlexAttention faster. On Trn2, the TorchTitan Neuron mixture-of-experts (MoE) recipes for Qwen3-30B-A3B, DeepSeek-V3-16B, and GPT-OSS-20B train at about 1.3 times the model FLOPs utilization (MFU) of the Neuron 2.33.0 recipes, and reach their first iteration in about 60 percent less time on a cold start. MoE models now train without recompiling when token counts change from step to step, and TorchTitan Neuron runs the upstream TorchTitan MoE code with no model changes.

The :ref:`Neuron Kernel Interface (NKI) 0.8.0 <nki-2-34-0-rn>` adds dynamic control flow: kernels decide at runtime which branch to take and how long to loop, based on values they compute on the device. A kernel can also run on Neuron hardware from plain Python with NumPy inputs, without PyTorch or JAX. In :ref:`Neuron Explorer <dev-tools-2-34-0-rn>`, the new Unified Trace Viewer, in Developer Preview, shows system, device, and framework hierarchy events on one timeline, so you can trace a performance problem from the framework to the hardware. :ref:`Neuron Agentic Development <agentic-development-2-34-0-rn>` adds an agent that tunes a served model to a latency and throughput target on one AWS Trainium instance, from parallelism planning to kernel work. :ref:`Neuron Observer <observer-2-34-0-rn>` adds recommendations for recovering from the device health issues it detects.

What's in this release
^^^^^^^^^^^^^^^^^^^^^^^

* **vLLM Neuron (Generally Available)** – Ships with vLLM 0.32.0 and adds multi-LoRA serving, CPU KV cache offloading, and KV-cache-aware routing with llm-d. Model Runner V2 is now the default for more models, including GPT-OSS, Qwen3-VL, and Qwen3-ASR, and Qwen3-VL can run its vision encoder, prefill, and decode on separate servers. See :ref:`vllm-neuron-2-34-0-rn`.

* **TorchAO Neuron (Beta)** – The first release of TorchAO Neuron adds MXFP8 quantization and MXFP8 matrix multiplication operators for Trn3, which run on NKI kernels by default, in eager mode and with ``torch.compile``. TorchTitan Neuron uses them for distributed MXFP8 training of dense and MoE large language models. See :ref:`torchao-neuron-2-34-0-rn`.

* **TorchTitan Neuron** – Adds MXFP8 training recipes on Trn3 for Llama 3 and Qwen3 dense models and for four MoE models, including Qwen3-235B, on the NKI Library MXFP8 MoE kernels. Other new MoE recipes, for Qwen3-30B-A3B, DeepSeek-V3-16B, and GPT-OSS-20B, run the upstream TorchTitan MoE and attention code on PyTorch's grouped matrix multiplication. See :ref:`torchtitan-neuron-2-34-0-rn`.

* **TorchNeuron** – On Trn2, MoE training with the TorchTitan Neuron recipes for Qwen3-30B-A3B, DeepSeek-V3-16B, and GPT-OSS-20B reaches about 1.3 times the model FLOPs utilization (MFU) of the Neuron 2.33.0 recipes, and gets to its first iteration in about 60 percent less time on a cold start. FlexAttention with document masks, sliding windows, and attention sinks runs faster on NKI attention kernels, and more of the standard PyTorch API runs on Trainium, including the ``torch.accelerator`` memory functions, variable-length attention, and 8-bit floating-point (FP8) matrix multiplications, with MXFP8 on Trn3. See :ref:`torchneuron-2-34-0-rn`.

* **NKI 0.8.0** – Adds dynamic control flow: kernels decide at runtime which branch to take and how long to loop, based on values they compute on the device, with arithmetic and comparisons on device scalars and access patterns that read their stride or count at runtime. Kernels also run on Neuron hardware from plain Python with NumPy inputs, without PyTorch or JAX, and multi-rank CPU simulation, NKI memory allocation, and NKI instruction scheduling are available as experimental features. See :ref:`nki-2-34-0-rn`.

* **NKI Library** – Adds eight new experimental kernels, including AdaLN-Quant for diffusion transformer blocks, Grid Sample, a GLM sparse-attention indexer that selects the top-k keys for each query, and MoE training kernels that run the forward and backward passes over the packed rows of one or more experts. The query-key-value (QKV) projection, multilayer perceptron (MLP), output projection, and fused attention block kernels add multi-LoRA adapters with per-token adapter routing at any batch size, and the MXFP8 matrix multiplication kernel adds tuned configurations for Qwen3 and Llama 3 8B shapes. See :ref:`nki-lib-2-34-0-rn`.

* **Graph Compiler** – A new option runs selected activation functions on the GPSIMD engine on Trn2 and Trn3 for higher numerical accuracy at the cost of higher latency, and 32-bit floating-point (FP32) matrix multiplications that request the highest precision stay in FP32 when you compile with automatic casting. Large models compile faster because several compiler passes are faster and dependency graph construction runs in parallel. See :ref:`compiler-2-34-0-rn`.

* **Runtime and Driver** – On Trn2 and Trn3, a new API runs fused multiply-add on the device without loading a Neuron Executable File Format (NEFF) file, new variants of the tensor cast, compute, and fused multiply-add APIs reuse a compute context that you build once, and ``nrtpy`` adds tensor cast and compute from Python. Models can use input and output tensors on any high-bandwidth memory (HBM) that the NeuronCore's direct memory access (DMA) engines can reach, and the driver adds Secure Mode, which limits each Neuron device's access to host memory to a reserved region. See :ref:`runtime-2-34-0-rn`.

* **Neuron Explorer** – The new Unified Trace Viewer, in Developer Preview, shows system, device, and hierarchy events on one clock-synchronized timeline, and the new Dependency Chain Viewer shows the full chain of predecessors and successors of a device instruction. New Vector Engine utilization metrics show when the Vector Engine is busy but doing little work per cycle, and memory bandwidth utilization is now reported as Hardware Bandwidth Utilization (HBU), which counts all DMA traffic to and from HBM, and Model Bandwidth Utilization (MBU), which counts only the traffic the model needs. See :ref:`dev-tools-2-34-0-rn`.

* **Neuron Observer** – Recommends recovery actions for detected device health issues, from monitoring to a reset or an instance termination, with steps to investigate the failure, through the Observer API and command line interface (CLI). See :ref:`observer-2-34-0-rn`.

* **Neuron Agentic Development** – Automates serving performance tuning with the new ``neuron-framework-optimization`` skill and agent, which tune a served model to meet a latency and throughput target on one Trainium instance by running parallelism planning, profiling, configuration sweeps, and kernel work in order, eliminating the need to run each performance skill and check its results yourself. The vLLM Neuron autoport skill now ports models for disaggregated inference and as speculative-decoding targets, and the Parallelism Planner plans single-node disaggregated serving and expert parallelism. See :ref:`agentic-development-2-34-0-rn`.

* **vLLM Omni Neuron** – Ships with vLLM 0.32.0 and vLLM Omni 0.32.0, and adds five models: MiniMax-H3 and LTX-2.3 for offline video generation with audio, LingBot-World-V2 for real-time interactive world rendering, FLUX.3 Action for robot action prediction, and HunyuanVideo-1.5. The Wan2.2 text-to-video latency is further improved by 26%. Performance features that benefit most diffusion architectures include VAE patch parallelism, shared DiT compilation artifacts, and fused AdaLN block normalization. See :ref:`vllm-omni-neuron-2-34-0-rn`.

* **JAX NeuronX** – Adds support for JAX 0.11.2. See :ref:`jax-2-34-0-rn`.

* **DLAMIs and DLCs** – Neuron Deep Learning AMIs (DLAMIs) and Deep Learning Containers (DLCs) now include vLLM 0.32.0, vLLM Omni 0.32.0, JAX 0.11.2, and ``torch-neuronx`` 2.14.3.1 with TorchTitan. See :ref:`dlami-2-34-0-rn` and :ref:`containers-2-34-0-rn`.

Software lifecycle updates
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* NeuronX Distributed (NxD) Inference and NxD Core inference APIs – No longer supported on Trn2 and Trn3, starting with this release. Migrate inference to vLLM Neuron, and model build and trace code to ``torch.compile`` with TorchNeuron (:ref:`announce-eos-nxdi-nxd-core-inference`).
* PyTorch/XLA inference – No longer supported on Trn2 and Trn3, starting with this release. Use TorchNeuron (:ref:`announce-eos-torch-xla-inference-trn`).
* PyTorch/XLA path in vLLM Neuron – No longer supported on Trn2 and Trn3, starting with this release. Use the native PyTorch path, which is the default (:ref:`announce-eos-vllm-neuron-torch-xla`).
* vLLM Neuron – The default logical NeuronCore (LNC) configuration is now LNC 1. To use LNC 2, set ``NEURON_LOGICAL_NC_CONFIG=2`` or the ``logical_nc_config`` option (:ref:`vllm-neuron-2-34-0-rn`).
* ``libtorch-neuronx-lite`` – Neuron 2.34 is the last release that includes it. Migrate to ``torch-neuronx`` (:ref:`announce-eos-libtorch-neuronx-lite`).
* TorchNeuron – Eager scatter, gather, and indexing calls, fused AdamW, and ``torch._grouped_mm`` now use dynamic NKI kernels. To restore the 2.33.0 behavior, set ``TORCH_NEURONX_USE_DYNAMIC_NKI_KERNELS=0`` before Python starts (:ref:`torchneuron-2-34-0-rn`).
* TorchNeuron – An operation that is stuck for more than 600 seconds now raises ``RuntimeError``. If a rank can wait longer for a peer, raise ``TORCH_NEURONX_STALL_TIMEOUT``, or set it to ``0`` to turn the timeout off (:ref:`torchneuron-2-34-0-rn`).
* NKI – The custom NKI language and ``nl.dynamic_range`` are removed, and ``NKI_COMPILER_FRONTEND=custom`` now raises an error. Move ``nl.dynamic_range`` loops to ``nl.fori_loop`` and ``nl.while_loop`` (:ref:`nki-2-34-0-rn`).
* NKI – The LNC functions in ``nki.isa`` and the ``VirtualRegister`` APIs now raise a ``DeprecationWarning``. Use the same functions in ``nki.lnc``, and ``nki.isa.scalar_load`` and ``nki.isa.scalar_store`` with ``NkiScalar`` (:ref:`nki-2-34-0-rn`).
* NKI and Neuron Compiler – ``neuronx-cc`` no longer includes the ``neuronxcc.nki`` namespace, so code that imports ``neuronxcc.nki`` or a module under it fails with an import error. Import from the standalone ``nki`` package (:ref:`announce-removal-neuronxcc-nki-2-34`).
* NKI Library – Several MXFP8 matrix multiplication, MXFP8 MLP, MXFP8 MoE, quantization, Conv3D, and multi-head latent attention (MLA) sparse attention kernels change their signatures or configuration objects. Update the calls (:ref:`nki-lib-2-34-0-rn`).
* Neuron Compiler – The switch to native ``int64`` execution by default, which Neuron 2.33.0 postponed to this release, is not in this release. ``--native-int64`` still defaults to ``disabled``, so ``int64`` operations are downcast to ``int32`` unless you set ``--native-int64=enabled`` (:ref:`compiler-2-34-0-rn`).
* Neuron Runtime – Host-initiated collective operations now return an error when host collectives are not set up. Call ``nrt_cc_create_stream()`` before you load a NEFF that contains collective operations (:ref:`runtime-2-34-0-rn`).
* Neuron Driver – The ``ham_throttle/throttle`` sysfs node now reports the sources of throttling and prints its timestamps in hexadecimal. Update tools that parse these nodes (:ref:`runtime-2-34-0-rn`).
* Neuron Explorer – MBU in the ``mbu_estimated_percent`` field now counts only model traffic, and the metric previously reported as MBU is now HBU. Update tools that read the ``Summary`` table (:ref:`dev-tools-2-34-0-rn`).
* Neuron Explorer – The full-profile JSON output (``--output-format json``) is no longer maintained. Use the Parquet output, which is the default (:ref:`announce-no-maintain-explorer-json`).
* Neuron Explorer – Neuron 2.34 is the last release with the Visual Studio Code extension and the AI Recommendation Viewer. Starting with Neuron 2.35, use the Neuron Explorer web UI (:ref:`announce-intent-eos-explorer-vscode-ai-recommendation`).
* Neuron Explorer – Neuron 2.34 is the last release with **Export to CSV** in the Device Trace Viewer. Starting with Neuron 2.35, use the Parquet output (:ref:`announce-intent-eos-explorer-csv-export`).
* Neuron Explorer – A future release replaces the System Trace Viewer, the Device Trace Viewer, and the Hierarchy Viewer with the Unified Trace Viewer, which shows the same data on one timeline (:ref:`announce-intent-explorer-utv-default-timeline`).

Software dependency changes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Update your environment before you upgrade to Neuron 2.34.0.

* vLLM 0.32 – The vLLM Neuron plugin (``vllm-neuron`` 0.32.0.1.3.0) and the vLLM Omni Neuron plugin (``vllm-omni-neuron`` 0.32.0.0.3.0) are upgraded to vLLM 0.32.0. Migrate to vLLM 0.32.0.
* JAX 0.11.2 – JAX NeuronX supports JAX 0.11.2, which requires ``libneuronxla`` 3.x. JAX versions older than 0.10.0 are no longer supported. Use JAX 0.10.0 or later.
* PyTorch 2.13 and 2.14 – TorchNeuron (``torch-neuronx`` 2.13.3.1 and 2.14.3.1) supports PyTorch 2.13 and 2.14 on Python 3.12, 3.13, and 3.14, and its wheels install on Ubuntu 22.04, 24.04, and 26.04. TorchAO Neuron 0.18.0+neuron.1 runs with ``torch-neuronx`` 2.14.3.1 on Trn3.
* Neuron Runtime 2.36 – On Trn2 and Trn3, the Neuron Compiler of this release no longer orders DMA transposes against every collective operation, and NEFFs compiled this way need the Neuron Runtime of this release or later. Upgrade the runtime with the compiler (:ref:`compiler-2-34-0-rn`).

For details, see the :ref:`Neuron 2.34.0 release notes <neuron-2-34-0-whatsnew>`.

----

.. _whats-new-2026-11-12-sglang-plugin-preview:

SGLang-Neuron plug-in now available in public preview
-----------------------------------------------------

**Posted on**: November 12, 2026

We are releasing **SGLang-Neuron** as a public preview. The plug-in brings the SGLang serving stack to AWS Trainium as a native PyTorch plug-in on TorchNeuron. Large language models run on Trn3 instances on one fully asynchronous runtime with prefill-decode disaggregation. Multimodal diffusion models run on Trn2 instances through SGLang Diffusion. Supported models include GPT-OSS-120B, Kimi-K3, GLM-5.2, Qwen3, FLUX.1-dev, and Wan2.2 A14B.

For the highlights, supported models, dependencies, and container image, see the :ref:`SGLang-Neuron release notes <sglang-public-preview-release>`.

----

.. _whats-new-2026-10-19-v2_33:

Neuron Release 2.33.0: native PyTorch on AWS Trainium, node and device health monitoring, and NKI kernel metaprogramming in standard Python
-------------------------------------------------------------------------------------------------------------------------------------------------

**Posted on**: October 19, 2026

Today we are releasing Neuron 2.33.0. This release introduces :ref:`TorchNeuron <torch-neuron-home>`, the native PyTorch backend for AWS Trainium, now in public beta. The model code, libraries, and tools you already use run on Amazon EC2 Trn2 and Trn3 instances, in eager mode or with ``torch.compile``. :ref:`Neuron Observer <observer-2-33-0-rn>`, also now in public beta, detects issues in under a second and identifies the affected node or device.

In :ref:`Neuron Kernel Interface (NKI) 0.7.0 <nki-2-33-0-rn>`, kernel metaprogramming uses standard Python. The :ref:`NKI Library <nki-lib-2-33-0-rn>` adds 25 new experimental kernels for DeepSeek-V3.2, Qwen3.5, and Kimi Delta Attention. :ref:`vLLM Neuron <whats-new-2026-07-20-vllm-neuron-beta>`, launched in July 2026, is upgraded to vLLM 0.29.0 and uses native PyTorch compilation by default. :ref:`vLLM Omni Neuron <whats-new-vllm-omni-neuron-beta>`, launched in September 2026, is part of a Neuron release for the first time.

What's in this release
^^^^^^^^^^^^^^^^^^^^^^^

* **TorchNeuron (Public Beta)** – Registers Trainium through PrivateUse1, PyTorch's extension point for custom hardware, so the standard PyTorch APIs work as written on the ``neuron`` device. Both PyTorch execution modes run natively: eager for research and debugging, and ``torch.compile`` for production performance. The libraries you already use also run on Trainium, including TorchTitan, the Hugging Face libraries, and vLLM Neuron. Write custom kernels with NKI, and view ``torch.profiler`` traces in Neuron Explorer. See :ref:`TorchNeuron: Native PyTorch on AWS Neuron <torch-neuron-home>`.

* **Neuron Observer (Public Beta)** – Monitors Trainium health from a single host to a cluster with a per-node daemon, the ``nobs`` command line client, and an on-demand health check. Collect metrics in Prometheus, Amazon CloudWatch, or Amazon Managed Service for Prometheus, and deploy the daemon on Amazon Elastic Kubernetes Service with a Helm chart. See :ref:`observer-2-33-0-rn`.

* **NKI 0.7.0** – Specializes kernels by tracing them with Python, so generators, class inheritance, and the rest of the language work in kernel metaprogramming. Tiled and blocked layouts address tensors by tile coordinate, and the CPU simulator runs fixed-size collective kernels across multiple ranks without Neuron hardware. See :ref:`nki-2-33-0-rn`.

* **NKI Library** – Adds 25 new experimental kernels, including DeepSeek-V3.2 decode and prefill, Gated DeltaNet for Qwen3.5, Kimi Delta Attention, and a FlashAttention-2 forward kernel on Trn3. Each new kernel ships with a PyTorch reference implementation, and a new ``models/`` folder holds kernels tuned for Gemma4 and GPT-OSS. See :ref:`nki-lib-2-33-0-rn`.

* **Graph Compiler** – Reduces compile time for ``torch.compile`` models with heterogeneous architectures, such as vision-language, encoder-decoder, and mixture-of-experts models, with no code or flag changes. Rewritten backend analyses speed up large-graph compilation. On Trn3 under LNC=2 sharding, MXFP8 models keep quantized weights and MX matrix-multiplication outputs in on-chip memory, which lowers latency. See :ref:`compiler-2-33-0-rn`.

* **Runtime and Driver** – New tensor cast and compute APIs run data-type conversion on the Neuron device, and element-wise addition, minimum, and maximum on Trn2 and Trn3. Large NEFFs load up to 6.7 times faster. Host-to-device and device-to-host transfers appear in profiles, variable-size all-to-all collectives span both racks of a Trn3 UltraServer, and the driver reports per-NeuronCore throttle levels. See :ref:`runtime-2-33-0-rn`.

* **Neuron Explorer** – New HBM and PyTorch Allocator tabs in the Memory Viewer show device memory and PyTorch allocator timelines for system profiles. With a memory snapshot, the Memory Viewer attributes allocations to the Python source lines that made them, which helps debug out-of-memory errors in eager mode. Profiles also add host-to-device and device-to-host transfer tracks, each linked to the framework operation that triggered it, plus NKI call stacks and user-defined NKI regions. See :ref:`dev-tools-2-33-0-rn`.

* **Neuron Agentic Development** – The new ``neuron-parallelism-planner`` skill plans parallelism and batch size for large language model inference against latency targets, before you run on hardware. New skills also find the operator that limits a configuration, and localize bottlenecks in prefill and decode profiles captured from a running vLLM Neuron server. See :ref:`agentic-development-2-33-0-rn`.

* **vLLM Neuron** – Moves to native PyTorch ``torch.compile`` as the default compilation path and improves inference performance: GPT-OSS-120B serves up to 2.5x more throughput than Neuron 2.32, and Qwen3-VL-32B up to 38% more, with faster server startup. Model Runner V2 is now the default for supported dense models. Adds Qwen3-32B dense model support and Qwen3-ASR-1.7B for speech-to-text. See :ref:`vllm-neuron-2-33-0-rn`.

* **vLLM Omni Neuron** – Moves to native PyTorch ``torch.compile`` and improves Wan2.2 text-to-video and image-to-video generation performance on Trn2 and Trn3. See :ref:`vllm-omni-neuron-2-33-0-rn`.

* **JAX NeuronX** – Updated for Neuron 2.33.0, with continued support for JAX 0.7.0–0.10.0. See :ref:`jax-2-33-0-rn`.

* **DLAMIs and DLCs** – Neuron Deep Learning AMIs (DLAMIs) add Ubuntu 26.04 in addition to Ubuntu 24.04, except the new vLLM Omni DLAMI, which is Ubuntu 24.04 only. Neuron Deep Learning Containers (DLCs) are published on Ubuntu 26.04 only. New torch-neuronx images provide PyTorch 2.14 with TorchTitan, and the DRA driver can add device taints that mark an individual Neuron device unavailable or degraded. See :ref:`dlami-2-33-0-rn` and :ref:`containers-2-33-0-rn`.

Software lifecycle updates
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* NeuronX Distributed (NxD) Inference and NxD Core inference APIs – Support on Trn2 and Trn3 ends in Neuron 2.34. Migrate inference to vLLM Neuron, and model build and trace code to ``torch.compile`` with TorchNeuron (:ref:`announce-eos-nxdi-nxd-core-inference`).
* PyTorch/XLA inference – Support on Trn2 and Trn3 ends in Neuron 2.34. Use TorchNeuron (:ref:`announce-eos-torch-xla-inference-trn`).
* PyTorch/XLA path in vLLM Neuron – Support on Trn2 and Trn3 ends in Neuron 2.34. Use the native PyTorch path, which is the default (:ref:`announce-eos-vllm-neuron-torch-xla`).
* PyTorch NeuronX – ``torch-neuronx`` for PyTorch 2.13 and 2.14 is TorchNeuron, and PyTorch 2.9 is the last version on PyTorch/XLA. Migrate PyTorch/XLA training code to TorchNeuron (:ref:`announce-transition-pytorch-trainium`).
* NKI – The next Neuron release removes ``NKI_COMPILER_FRONTEND=custom``, which selects the previous specialization (:ref:`announce-nki-specialization-change`).
* NKI – Move kernels that use ``nl.dynamic_range`` or ``while`` loops with a virtual register to ``nl.fori_loop`` and ``nl.while_loop``. The ``==`` operator on user-defined classes now follows standard Python semantics (:ref:`nki-migrate-0-6-to-0-7`).
* NKI and Neuron Compiler – Each NKI kernel's Logical NeuronCore (LNC) degree must match the compiler's ``--lnc`` setting, or compilation fails with ``NCC_EVRF066``. Set ``NEURON_LOGICAL_NC_CONFIG`` to the required degree (:ref:`compiler-2-33-0-rn`).
* NKI – A future release changes the default kernel LNC degree from 1 to 2 on Trn2 and later, and ``rank_id`` returns an ``NkiScalar``. To keep the current LNC behavior, set ``NEURON_LOGICAL_NC_CONFIG=1`` (:ref:`nki-2-33-0-rn`).
* Neuron Compiler – Integer narrowing conversions, such as ``int32`` to ``int8``, now wrap around instead of saturating, matching PyTorch and CPU behavior (:ref:`compiler-2-33-0-rn`).
* Neuron Compiler – The default change to native int64 execution, planned for this release, is postponed to the next release. To keep the current downcast behavior, pin ``--native-int64=disabled --implicit-integer-downcast=all`` (:ref:`compiler-2-33-0-rn`).
* NKI Library – ``matmul_mxfp8`` and ``matmul_mxfp8_backward`` now default to ``float8_e4m3fn``. The change alters numerics without raising an error. To keep the previous numerics, pass ``float8_dtype="float8_e5m2"`` (:ref:`nki-lib-2-33-0-rn`).
* NKI Library – The ``TensorView`` utility is removed. Use the ``nl.NkiTensor`` view methods. Several other kernels change signatures, tensor layouts, or outputs (:ref:`nki-lib-2-33-0-rn`).
* Neuron Driver – The sysfs tree under ``/sys/class/neuron_device/neuronN/`` is reorganized, and most nodes have moved. Update tools that read these paths (:ref:`neuron-sysfs-migration`).
* Neuron Runtime – Elastic Fabric Adapter device memory registration uses dma-buf by default. To keep the previous peer-to-peer path, set ``NEURON_RT_ENABLE_P2P=1`` (:ref:`runtime-2-33-0-rn`).
* Neuron Runtime – A future release rejects models that use vector DMA instructions whose source and destination element sizes differ. Recompile affected models with a newer compiler (:ref:`runtime-2-33-0-rn`).
* Neuron Explorer – Neuron 2.33.0 is the last release to support the full-profile JSON output (``--output-format json``). Migrate to the Parquet output (:ref:`announce-intent-eos-explorer-json`).
* ``neuron-ls`` – Neuron 2.34 replaces the current JSON output (``--json-output``) with an updated format that you select with ``--output-format json``. Update scripts that parse the current format (:ref:`announce-intent-eos-neuron-ls-json`).
* ``aws-neuronx-gpsimd-customop-lib`` – Now in maintenance mode, with critical security and bug fixes only. Use NKI for custom operators (:ref:`announce-maintenance-gpsimd-customop-lib-2-33`).
* Neuron DLCs – Images are published on Ubuntu 26.04 only. For an Ubuntu 24.04 DLC, use an image from Neuron 2.32.0 or earlier (:ref:`containers-2-33-0-rn`).

Software dependency changes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Update your environment before you upgrade to Neuron 2.33.0.

* PyTorch 2.13 and 2.14 – TorchNeuron (``torch-neuronx`` 2.13.3.0 and 2.14.3.0) supports PyTorch 2.13 and 2.14 on Python 3.12, 3.13, and 3.14.
* vLLM 0.24 – The vLLM Neuron plugin (``vllm-neuron`` 0.29.0.1.2.0) is updated to vLLM 0.29.0. Migrate to vLLM 0.29.0.
* Amazon Linux 2 – Neuron no longer supports Amazon Linux 2, which reached end of life on June 30, 2026. Migrate to Amazon Linux 2023 (:ref:`announce-no-support-al2-driver`).
* Linux kernel 7.0 – The Neuron Driver supports Linux kernel 7.0, the default kernel in Ubuntu 26.04 (:ref:`neuron-runtime-compatibility`).
* Neuron Driver 2.31 – The new runtime tensor cast and compute APIs, asynchronous tensor I/O, and host-to-device and device-to-host transfer profiling require Neuron Driver 2.31 or later. Upgrade the driver with the runtime.

For details, see the :ref:`Neuron 2.33.0 release notes <neuron-2-33-0-whatsnew>`.

----

.. _whats-new-vllm-omni-neuron-beta:

vLLM Omni Neuron Beta now available
-----------------------------------

**Posted on**: September 30, 2026

We are releasing **vLLM Omni Neuron Beta**, a plugin for running diffusion and
multimodal generation models on Trn2 and Trn3. This release supports
**WAN 2.2-T2V-A14B** for text-to-video generation and **WAN 2.2-I2V-A14B** for
image-to-video generation.

For the complete list of features, see the
`vLLM Omni Neuron release notes on GitHub <https://github.com/aws-neuron/vllm-omni-neuron/releases>`_.
For full documentation, see :doc:`vLLM Omni Neuron documentation </vllm-omni-neuron/docs/index>`.

.. _whats-new-2026-08-13-v2_32:

Neuron Release 2.32.0: new kernels for MoE training and sparse attention, variable-length collectives, and expanded NKI programming
-----------------------------------------------------------------------------------------------------------------------------------

**Posted on**: August 17, 2026

Today we are releasing Neuron 2.32.0. This release includes updates across the stack:
:ref:`NKI 0.6.0 <nki-2-32-0-rn>` — on-device top-K reduction, variable-length collectives for ragged per-rank data, and data-dependent runtime loops;
:ref:`13 new NKI Library kernels <nki-lib-2-32-0-rn>` for DeepSeek-V3.2 sparse-MLA context encoding and MXFP8 Mixture-of-Experts training;
explicit native 64-bit integer control in the :ref:`Neuron Compiler <compiler-2-32-0-rn>`;
uneven per-rank data distribution via variable-size collectives in the :ref:`Runtime <runtime-2-32-0-rn>` on Trn2 and Trn3;
and a new :ref:`Neuron Agentic Development <agentic-development-2-32-0-rn>` skill that ports HuggingFace models to the vLLM Neuron backend. This release also upgrades :ref:`vLLM Neuron <whats-new-2026-07-20-vllm-neuron-beta>`, launched in July 2026, to vLLM 0.24.0.

What's in this release
^^^^^^^^^^^^^^^^^^^^^^^

* **NKI 0.6.0** — Adds a GpSimd Engine top-K instruction via ``nisa.topk``, variable-length collectives for ragged per-rank data via ``all_gather_v``, and new runtime-loop constructs (``fori_loop``/``while_loop``) for data-dependent iteration that replace ``nl.dynamic_range``. Relaxes DMA transpose constraints. See :ref:`nki-2-32-0-rn`.

* **NKI Library** — Adds 12 new experimental kernels and 1 new core kernel, including the split DeepSeek-V3.2 sparse-MLA context path, MXFP8 flash-decode attention, MXFP8 blockwise-MoE forward paired with an MXFP8 matmul backward for training, a fused GPT-OSS sliding-window-attention block, and a GpSIMD top-K. Adds PyTorch reference implementations for 22 more kernels. See :ref:`nki-lib-2-32-0-rn`.

* **Graph Compiler** — Adds explicit control over 64-bit integer compilation via ``--native-int64`` and ``--implicit-integer-downcast``, expands complex64 coverage to 30 operations, and rewrites one-hot embedding lookups into gather operations, reducing compile time up to 64% and NEFF size up to 96% for affected patterns. Adds MXFP8 factorized scale layout and reduced weight-load frequency on Trn3. See :ref:`compiler-2-32-0-rn`.

* **Runtime & Driver** — Adds variable-size collectives (``AllGatherV``, ``ReduceScatterV``, ``AllToAllV``) for workloads with uneven per-rank data on Trn2 and Trn3, one-rank-per-die ring and barrier support on the Trn3 Gen2 UltraServer topology, and the Mesh collective algorithm in multi-stream mode. Raises the maximum NCCL communicators per NEFF from 12 to 16. See :ref:`runtime-2-32-0-rn`.

* **Neuron Agentic Development** — A new ``neuron-framework-autoport-vllm-neuron`` skill ports HuggingFace models to the vLLM Neuron backend end to end, and the model-equivalence skill now validates vLLM Neuron ports. Updated for NKI 0.6.0. See :ref:`agentic-development-2-32-0-rn`.

* **Neuron Explorer** — Adds per-core host CPU utilization to the System Trace Viewer, CSV export of the current timeline selection from the Device Trace Viewer, a Tensor Engine throttling explainer with an automatic small-DMA-transfer warning, and profile folders and deletion in the Profile Manager. The ``neuron-explorer capture`` CLI replaces ``neuron-profile capture``. See :ref:`dev-tools-2-32-0-rn`.

* **vLLM Neuron** — Adds disaggregated vision-encoder processing with device-to-device NIXL transfer, context parallelism for long-context serving, and embedding-model serving via the ``/v1/embeddings`` endpoint. Throughput improves by up to 50% for GPT-OSS and up to 25% for Qwen3-VL-32B compared to the previous release. For model development, it adds an accuracy debugger tool for logit validation, tensor capture, and KV-cache analysis. Upgraded to vLLM 0.24.0 (``vllm-neuron 0.24.0.1.1.0``) and integrated into the 2.32.0 DLAMIs and DLCs. See the `vLLM Neuron v0.24.0.1.1.0 release notes <https://github.com/vllm-project/vllm-neuron/releases/tag/v0.24.0.1.1.0>`_.

* **DLAMIs & Containers** — All packages upgraded to Neuron SDK 2.32.0, with JAX 0.10.0 and vLLM 0.24.0. See :ref:`dlami-2-32-0-rn` and :ref:`containers-2-32-0-rn`.


Software lifecycle updates
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* NxD Inference (NxDI) — now in maintenance mode; no new feature releases are planned. Migrate to vLLM Neuron (:ref:`announce-nxdi-maintenance-support-2-31`)
* NxD Inference and NxD Core — no longer included in Neuron DLAMIs; the PyTorch 2.9 single-framework DLAMI, the vLLM 0.16 single-framework DLAMI, and the PyTorch 2.9 Torch NeuronX/NxD Core and NxD Inference virtual environments are no longer published. Use a 2.31.0 or earlier DLAMI if required (:ref:`dlami-2-32-0-rn`)
* NxD Inference and NxD Core — no longer included in Neuron DLCs; the ``pytorch-inference-neuronx`` DLC and the legacy vLLM 0.16 ``pytorch-inference-vllm-neuronx`` DLC are no longer published. Use a 2.31.0 or earlier image if required (:ref:`containers-2-32-0-rn`)
* NKI — ``nl.dynamic_range`` for-loops and dynamic ``while`` loops are deprecated and will be removed in a future release; migrate to ``fori_loop`` and ``while_loop`` (:ref:`nki-2-32-0-rn`)
* Neuron Compiler — in the next SDK release the defaults change to ``--native-int64=enabled`` and ``--implicit-integer-downcast=none``, enabling native int64 execution and hard-erroring on unsupported ops; pin ``--native-int64=disabled --implicit-integer-downcast=all`` to keep the current downcast behavior (:ref:`compiler-2-32-0-rn`)


Software dependency changes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

This release includes multiple software dependency changes. Update your environment before upgrading to Neuron 2.32.0.

* NumPy 2.1 — no longer supported; use NumPy 2.2 or 2.3. NumPy 2.1 reaches upstream end of life on August 19, 2026.
* vLLM 0.21 — the vLLM Neuron plugin is updated to vLLM 0.24.0. Migrate to vLLM 0.24.0.
* JAX — Neuron now supports JAX 0.10.0. Migrate your code from older versions of JAX to v0.10.0 to use its features on Neuron hardware.

Read the :doc:`Neuron 2.32.0 component release notes </release-notes/components/index>` for full details.

----

.. _whats-new-2026-07-20-vllm-neuron-beta:

vLLM Neuron Beta now available
-------------------------------

**Posted on**: July 20, 2026

We are releasing **vLLM Neuron Beta (v0.21.0.1.0.0)** — an enhanced vLLM plugin for
serving models on Trn2 and Trn3. vLLM Neuron implements models directly within the
plugin with no dependency on NxD Inference.

vLLM Neuron highlights
^^^^^^^^^^^^^^^^^^^^^^^

* Supported models: GPT-OSS 20B/120B (text) and Qwen3-VL (multimodal) on Trn2 and Trn3
* Disaggregated inference with prefill/decode separation (1P1D, xPyD)
* Segmented prefill for long-context serving (tested up to 128K sequence length)
* EAGLE3 speculative decoding
* Structured outputs with on-device enforcement and tool calling
* Multimodal inference (image + text) with vision encoder parallelism
* Wide expert parallelism (Wide-EP) for MoE models
* MXFP4 weight quantization (Trn3)
* Full compatibility with vLLM production metrics and profiler API
* CPU compilation and NKI CPU simulator support without Neuron hardware
* Transformers V5 support

For the complete list of features, see the
`vLLM Neuron release notes on GitHub <https://github.com/vllm-project/vllm-neuron/releases>`_.
For full documentation, see :doc:`/vllm-neuron/docs/index`.

----

.. _whats-new-2026-07-07-v2_31:

Neuron Release 2.31.0: NKI 0.5.0 tensor indirection, 14 new NKI Library kernels, and updates to Neuron Explorer
-------------------------------------------------------------------------------------------------------------------

**Posted on**: July 7, 2026

Today we are releasing Neuron 2.31.0. This release includes updates across the stack:
:ref:`NKI 0.5.0 <nki-2-31-0-rn>` — new MX FP8 scale dtype support, fewer instructions for indexed access patterns via :ref:`tensor indirection <arch-trn3-indirect-access>`, and zero-cost tensor layout transformations via new :ref:`NkiTensor view APIs <tensor-values>`;
:ref:`14 new NKI Library kernels <nki-lib-2-31-0-rn>` for MoE training and DeepSeek MLA workloads;
:ref:`improved performance <compiler-2-31-0-rn>` on Trn2 and Trn3 via a redesigned code generation backend in the Neuron Compiler;
simplified Runtime configuration by eliminating the need to manually set scratchpad page sizes via :ref:`contiguous shared scratchpad support <contiguous-scratchpad>`;
enhanced workload debugging in :ref:`Neuron Explorer <dev-tools-2-31-0-rn>` via System Trace Viewer source code linking and updated default grouping;
and the :ref:`UltraServer Operator <neuron-ultraserver-operator>` — a Kubernetes operator for automated UltraServer discovery, workload allocation, and resource claim generation on Amazon EKS — now in public beta.

What's in this release
^^^^^^^^^^^^^^^^^^^^^^^

* **NKI 0.5.0** — Introduces MX FP8 scale dtype support, tensor indirection (gather/scatter) on compute operations, and new NkiTensor view APIs for zero-cost tensor layout transformations. Also adds expanded ``nc_matmul`` output capacity and IDE type stub support. See :ref:`nki-2-31-0-rn`.

* **NKI Library** — Adds 14 new experimental kernels covering deformable attention, MoE training collectives, indexed gather/scatter, DeepSeek MLA projection, and ring attention. Existing kernels gain a unified precision selector, FP8-packed KV paths, and PyTorch reference implementations. See :ref:`nki-lib-2-31-0-rn`.

* **Graph Compiler** — A redesigned code generation backend is now the default on Trn2 and Trn3, with improved instruction scheduling and memory prefetch for better runtime performance. Adds support for StableHLO composite operations including attention kernels. See :ref:`compiler-2-31-0-rn`.

* **Runtime & Driver** — Simplified device configuration with contiguous shared scratchpad support, improved collective communication with tensor list support and coalesced collective APIs, and enhanced debugging with out-of-bounds fault source reporting. The Driver adds live per-die power utilization monitoring, and Collectives adds multi-node ring communication on Trn2 and Trn3. See :ref:`runtime-2-31-0-rn`.

* **Neuron Agentic Development** — Updated NKI agentic skills for compatibility with NKI 0.5.0. See :ref:`agentic-development-2-31-0-rn`.

* **Neuron Explorer** — The System Trace Viewer adds source code linking and updated default grouping, and ``torch.compile`` and eager mode profiling are now supported. New supporting documentation includes a UI overview tour, environment variables reference, troubleshooting guide, glossary, and profile schema reference. See :ref:`dev-tools-2-31-0-rn`.

* **UltraServer Operator** (Public Beta) — Automates UltraServer discovery, workload allocation, and resource claim generation for Trainium UltraServer workloads on Amazon EKS, eliminating the need for manual init containers, node label matching, and post-launch validation. See :ref:`neuron-ultraserver-operator`.

* **DLAMIs & Containers** — All packages upgraded to Neuron SDK 2.31.0. See :ref:`dlami-2-31-0-rn` and :ref:`containers-2-31-0-rn`.


Software lifecycle updates
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* ``pytorch-training-neuronx`` DLC — no longer published; use a 2.30.0 or earlier image if required (:ref:`announce-no-longer-publish-pytorch-training-dlc`)
* NeuronX Distributed Training (NxDT) — no longer included in Neuron DLAMIs; use a 2.30.0 or earlier DLAMI if required (:ref:`announce-no-longer-include-nxdt-dlami`)
* Implicit async execution mode — removed; ``NEURON_RT_ASYNC_EXEC_MAX_INFLIGHT_REQUESTS`` no longer enables async execution. Migrate to the explicit async execution APIs (:ref:`announce-no-support-implicit-async-mode`)
* Neuron Driver 2.29 — requires Neuron Runtime Library 2.33 or later; upgrade both together (:ref:`runtime-2-31-0-rn`)
* NKI Library — ``kv_parallel_segmented_prefill`` renamed to ``attention_kv_parallel_segmented_cte``; update import paths and the function name (:ref:`announce-nki-library-kernel-rename-segmented-cte`)
* NKI — SPMD launch grid requirement for LNC2 kernels is deprecated and will be removed in a future release (:ref:`announce-intent-eos-nki-spmd-launch-grid`)

Read the :doc:`Neuron 2.31.0 component release notes </release-notes/components/index>` for full details.


----

.. _whats-new-2026-05-21-v2_30:

Neuron Release 2.30.0: NKI 0.4.0, 22 new NKI Library kernels, and Neuron Agentic Development
---------------------------------------------------------------------------------------------

**Posted on**: May 21, 2026

Today we are releasing Neuron 2.30.0. NKI 0.4.0 introduces new hardware capabilities for Trn3 and the NKI Library adds 22 new kernels spanning context parallelism, MXFP8 training, and state-space models. `Neuron Agentic Development <https://aws.amazon.com/about-aws/whats-new/2026/04/announcing-neuron-agentic-development/>`_, launched as a beta in April 2026, adds new model porting and numerical validation skills and is now included in all DLAMIs and DLCs by default. This release also introduces the `Neuron DRA Driver <https://aws.amazon.com/blogs/containers/simplify-ai-infrastructure-for-aws-trainium-and-elastic-fabric-adapter-with-kubernetes-dynamic-resource-allocation/>`_ for Kubernetes Dynamic Resource Allocation, enabling topology-aware scheduling of Trainium accelerators and EFA interfaces.

What's in this release
^^^^^^^^^^^^^^^^^^^^^^^

* **NKI 0.4.0** — New ``activate2`` Scalar Engine instruction for Trn3, OCP FP8 input support for matmul, absolute-value reductions on the Vector Engine, bytes-aware tile-size constants, and improved CPU simulator accuracy. See :ref:`nki-2-30-0-rn`.

* **NKI Library** — 3 new core kernels (segmented attention, KV-parallel prefill, FP8 quantize) and 19 new experimental kernels covering context parallelism, MXFP8 training, state-space models, fused optimizers, and MoE dispatch. PyTorch reference implementations added for 29 kernels. See :ref:`nki-lib-2-30-0-rn`.

* **Graph Compiler** — Significant compile-time improvements through rewritten memory liveness analysis. Max computation tile size doubled to 1024. Coalesced reduce-scatter now optimized as a single unit for distributed training. See :ref:`compiler-2-30-0-rn`.

* **Runtime & Driver** — Zero-copy host-device transfers enabled by default, new async event APIs for framework integration, and Trn3 Gen2 UltraServer ring topology support in Collectives. See :ref:`runtime-2-30-0-rn`.

* **Neuron Explorer** — Region Highlighter for targeted profile analysis, PCIe transfer visualization in the System Trace Viewer, and Dependency Chain Viewer for system profiles. See :ref:`dev-tools-2-30-0-rn`.

* **Neuron Agentic Development** — `Launched as a beta in April 2026 <https://aws.amazon.com/about-aws/whats-new/2026/04/announcing-neuron-agentic-development/>`_, Neuron Agentic Development adds two new skills in this release: ``neuron-framework-autoport`` ports HuggingFace models to NxD Inference end to end, and ``neuron-framework-equivalence`` validates numerical equivalence of ported models. Both included in all DLAMIs/DLCs by default. See :ref:`agentic-development-2-30-0-rn`.

* **DLAMIs & Containers** — All images now based on Ubuntu 24.04. See :ref:`dlami-2-30-0-rn` and :ref:`containers-2-30-0-rn`.


Software lifecycle updates
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* Neuron Profiler and Neuron Profiler 2.0 — migrate to :doc:`Neuron Explorer </tools/neuron-explorer/index>`
* Ubuntu 22.04 base Neuron AMI — no longer published
* NxDT and NxD Core training APIs — maintenance mode (security fixes only)
* Implicit async execution mode — deprecation warning emitted
* Inf1 VIRTUAL tensor type — removed
* ``neuronxcc.nki.*`` namespace — now fails compilation (use ``nki.*``)

Read the :doc:`Neuron 2.30.0 component release notes </release-notes/prev/2.30.0>` for full details.

----

.. _whats-new-2026-04-30-neuron-agentic-development:

Neuron Agentic Development: AI coding agents and skills to develop on Neuron
-----------------------------------------------------------------------------

**Posted on**: April 30, 2026

Today we are releasing Neuron Agentic Development, an open-source suite of AI capabilities starting with agents and skills that author, debug, profile, and analyze Neuron Kernel Interface (NKI) kernels for AWS Trainium and AWS Inferentia. The agents and skills run inside agentic coding environments such as Claude Code and Kiro, letting you drive kernel development with natural language or reference implementations in PyTorch or NumPy.

This first release focuses on the NKI kernel development lifecycle and includes:

* **Kernel authoring**: Translate PyTorch, NumPy, or natural-language specifications into NKI kernel code.
* **Compilation debugging**: Compile on-device, interpret compiler errors, and iteratively apply fixes.
* **Profile capture and querying**: Capture NEFF and NTFF execution profiles and query engine utilization and execution behavior in the agent conversation.
* **Profile analysis**: Detect intermediate-data spilling and redundant TensorEngine transposes, and attribute them to known inefficiency patterns.
* **Documentation lookup**: Route questions to the right NKI API references, tutorials, and compiler error-code pages from within the agent.

Skills chain automatically, so a single prompt such as "profile my kernel and tell me what's slow" can trigger the full capture, metric-extraction, and analysis sequence. You can also call individual skills directly for targeted tasks.

Writing and documentation skills work in any supported IDE without hardware. Debugging, profiling, and analysis skills require access to Trainium or Inferentia hardware because they compile and execute on the NeuronCores.

For an overview of capabilities, supported IDEs, and prerequisites, see :ref:`neuron-agentic-development`. For installation, the current catalog of agents and skills, and contribution guidance, visit the `Neuron Agentic Development repository on GitHub <https://github.com/aws-neuron/neuron-agentic-development>`_.

----

.. _whats-new-2026-04-02-v2_29:

AWS Neuron SDK 2.29.0: NKI Exits Beta, CPU Simulator, and Expanded NKI Library
-------------------------------------------------------------------------------

**Posted on**: April 09, 2026

Today we are releasing AWS Neuron SDK 2.29.0. This release brings NKI 0.3.0 out of Beta into Stable, featuring the new NKI Standard Library and an experimental CPU Simulator for local kernel development without Trainium hardware. The NKI Library adds 7 new experimental kernels including Conv1D, a Transformer TKG megakernel, and fused communication-compute primitives, along with improvements to existing attention, MLP, and MoE kernels. NxD Inference delivers performance gains for Qwen2 VL, Qwen3 VL, and Flux.1 models. Neuron Runtime introduces new APIs for collective stream management and network proxy tuning. Neuron Explorer is now out of Beta and Stable, with full Device widget support in the System Trace Viewer and availability on the VS Code Extension Marketplace. The Neuron Driver adds support for new Trn3 Gen2 Ultraserver configurations.


Neuron Kernel Interface (NKI)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

AWS Neuron SDK 2.29.0 introduces NKI 0.3.0, the latest update to the Neuron Kernel Interface. NKI 0.3.0 is now out of Beta and Stable. It features the NKI Standard Library (``nki-stdlib``), which provides developer-visible code for all NKI APIs and native language objects (such as ``NkiTensor``). This release provides new exposed Trainium capabilities and features in the NKI API and introduces ``nki.language`` APIs.

**NKI CPU Simulator (Experimental)**: NKI 0.3.0 includes a CPU Simulator, which executes NKI kernels entirely on CPU and allows for a fast development cycle on inexpensive CPUs and compute instances to validate kernel correctness, using standard Python step-by-step debugging tools and instrumentation to print results for every line of kernel code. Activate it with ``NKI_SIMULATOR=1`` or use ``nki.simulate(kernel)``.

**New Language APIs (Experimental)**: Introduced ``nki.language`` high-level convenience wrappers including ``nl.load``, ``nl.store``, ``nl.copy``, ``nl.matmul``, ``nl.transpose``, and ``nl.softmax``. 

**New ISA and Hardware Features**: Added the ability to set DMA priority of DMA operations and collectives operations for Trn3 (NeuronCore-v4). A dedicated ``nki.isa.exponential`` instruction is optimized for vectorising exponents (``exp``) with VectorE. Matmul accumulation control is added via the ``accumulate`` parameter on ``nc_matmul`` and ``nc_matmul_mx``. Variable-length all-to-all collectives are now available via ``nki.collectives.all_to_all_v``.

**Breaking Changes**: NKI 0.3.0 includes several API breaking changes that improve correctness and consistency. All kernels must be updated to NKI 0.3.0; mixing with NKI 0.2.0 kernels in the same model is not supported. For the full list of changes and migration examples, see the :ref:`NKI 0.3.0 Update Guide <nki-0-3-0-update-guide>`.

For more details, see :ref:`nki-2-29-0-rn`.


NKI Library
^^^^^^^^^^^

**New Experimental Kernels (7 added)**: Conv1D provides 1D convolution with stride, padding, dilation, bias, activation fusion, and LNC sharding. Transformer TKG is a multi-layer transformer forward pass megakernel for token generation. Fine-Grained All-Gather and FGCC (All-Gather + Matmul) enable ring-based communication with compute overlap on Trn2. SBUF-to-SBUF All-Gather provides two variants for small and large tensors. Top-K Reduce supports MoE output gathering with LNC sharding. Dynamic Elementwise Add handles runtime-variable M-dimension tiling. The ``find_nonzero_indices`` subkernel is promoted from experimental to core.

**Key Improvements to Existing Kernels**: Attention CTE increases max batch size from 32 to 512 and max sequence length from 36,864 to 131,072 with sequence packing support. Attention Block TKG adds fused QK-norm before RoPE and KVDP attention sharding. MLP adds BufferManager support and MXFP4/MXFP8 quantization paths. MoE TKG introduces a dynamic all-expert algorithm with ``block_size``. QKV adds flexible weight layout support. PyTorch reference implementations are added for 22 kernels.

**Breaking Changes**: Multiple kernel signatures have changed with new parameters inserted mid-signature; callers using positional arguments must switch to keyword arguments. ``SbufManager`` is renamed to ``BufferManager``. MoE TKG replaces boolean sharding flags with ``LNCShardingStrategy`` enum. For the full list of breaking changes, see :ref:`nki-lib-2-29-0-rn`.

For more details, see :ref:`nki-lib-2-29-0-rn`.


Inference Updates
^^^^^^^^^^^^^^^^^

**NxD Inference 0.9.17155**: Qwen2 VL gains vision data parallelism with 7% QPS improvement for image-heavy workloads. Qwen3 VL adds text-model sequence parallelism with 2.2x QPS throughput improvement. Flux.1 adds CFG parallelism with 19% end-to-end latency improvement and 23% instance throughput improvement.

**vLLM Neuron Plugin 0.5.0**: Updated alongside NxD Inference with model performance improvements.

**Hardware Support Change**: NxD Inference no longer supports Trn1/Inf2. Only Trn2 and newer hardware is supported. Pin to Neuron SDK 2.28 for Trn1/Inf2 support.

For more details, see :ref:`nxd-inference-2-29-0-rn`.


Runtime and Driver
^^^^^^^^^^^^^^^^^^

**Neuron Runtime Library 2.31**: New ``nrt_cc_create_stream`` API creates a collective stream to be used by host-initiated collectives, replacing the previous environment variable approach. New ``nrt_get_attached_efa_bdf`` API returns the BDF string of the EFA device for optimal network interface selection. New environment variables ``NEURON_RT_ONE_THREAD_PER_CORE`` (up to 2x improvement in collective communication latency) and ``NEURON_RT_RANKS_PER_NETWORK_PROXY`` provide fine-grained control over network proxy threading. RDMA support extends to Trn3. Collectives XU gains profiling support, context caching with up to 90% performance improvement, and removal of the 512 queue set instance limit. The async API version is bumped from 2.x to 3.0; applications using the async API must be recompiled.

**Neuron Driver 2.27**: Adds support for new Trn3 Gen2 Ultraserver configurations: US3 (2-node), US4 (4-node), US16 (4-node), and US18 (4-node). Top-level DMA reset support is added during TPB reset on Trn3 and later platforms.

**Neuron Collectives 2.31**: EFA device processing is restructured to per-stream granularity for improved stability. Fixed incorrect interface selection in multi-ultraserver collectives and crash on channel initialization failures.

For more details, see :ref:`runtime-2-29-0-rn`.


Neuron Explorer
^^^^^^^^^^^^^^^

Neuron Explorer is now out of Beta and Stable. The System Trace Viewer now supports the full suite of Device widgets, enabling multi-device profile analysis across all linked Device Profiles within a single System Profile. The Summary Viewer includes system-level profile data for both system and device profiles. New System Timeline HBM Usage shows device HBM usage with memory allocation breakdown by category. Box Selection Summary enables viewing aggregated device profile information for a selected region in the trace viewer. Neuron Explorer for VS Code is now available on the Visual Studio Code Extension Marketplace and Open VSX, enabling simpler installation and automatic updates.

For more details, see :ref:`dev-tools-2-29-0-rn`.


PyTorch Framework
^^^^^^^^^^^^^^^^^

PyTorch 2.7 and 2.8 have reached end of support starting with this release. Use PyTorch 2.9 on Ubuntu 24.04. Starting with PyTorch 2.10 support (planned for a future Neuron release), AWS Neuron will transition from PyTorch/XLA to native PyTorch support via TorchNeuron.

For more details, see :ref:`pytorch-2-29-0-rn`.


End of Support and Migration Notices
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Effective this release:**

* PyTorch 2.7 and 2.8 have reached end of support. Pin to Neuron SDK 2.28 if required.
* NeuronX Distributed Training (NxDT) and NxD Core training APIs reach end of support; DLCs and DLAMI virtual environments pinned to SDK 2.28.0.
* ``neuron-profile analyze`` subcommand is no longer supported. Migrate to Neuron Explorer.
* Ubuntu 22.04 Multi-Framework DLAMI is no longer published. Use Ubuntu 24.04.

**Hardware support:**

* NxD Inference no longer supports Trn1/Inf2. Pin to Neuron SDK 2.28 for continued support.

**NKI namespace migration:**

* Removal of ``neuronxcc.nki.*`` namespace postponed to a future release. Both ``neuronxcc.nki.*`` and ``nki.*`` namespaces continue to work. Migration to ``nki.*`` is encouraged.

**Effective with PyTorch 2.10 support:**

* PyTorch/XLA will be replaced by TorchNeuron.

* Read the :doc:`Neuron 2.29.0 component release notes </release-notes/prev/2.29.0>` for specific Neuron component improvements and details.

----

.. _whats-new-2026-03-13-v2_28_1:

AWS Neuron SDK 2.28.1 Patch Available
--------------------------------------

**Posted on**: March 13, 2026

AWS Neuron provides a patch version, 2.28.1, to address a Neuron Driver compatibility issue with Linux kernel 6.18. 

.. _whats-new-2026-02-26-v2_28:

AWS Neuron SDK 2.28.0: Enhanced Profiling, Vision Language Models, and Expanded NKI Capabilities
--------------------------------------------------------------------------------------------------

**Posted on**: February 26, 2026

Today we are releasing AWS Neuron SDK 2.28.0. This release enhances Neuron Explorer with system profiling and Tensor Viewer for comprehensive performance analysis. NxD Inference adds support for Qwen2/Qwen3 VL vision language models, Flux.1 inpainting capabilities, and Eagle3 speculative decoding. The NKI Library expands with 9 new kernels including RoPE, MoE operations, and experimental kernels for attention and cross entropy. NKI 0.2.0 introduces LNC multi-core support with intra-LNC collectives and new APIs. Kubernetes users gain Neuron DRA Driver support for advanced resource allocation.


Developer Tools and Profiling
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Neuron Explorer Enhancements** - Added system profiling support with drill-down navigation to device profiles. New Tensor Viewer helps identify memory bottlenecks by displaying tensor names, shapes, sizes, and memory usage. Profile Manager now supports tag-based organization and search. A migration guide from Neuron Profiler/Profiler 2.0 is now available.

**nccom-test Improvements** - Enhanced data integrity checks use pseudo-random data patterns for better corruption detection. Added support for ``alltoallv`` collective operation for benchmarking variable-sized all-to-all communication patterns.

For more details, see :ref:`dev-tools-2-28-0-rn`.

Inference Updates
^^^^^^^^^^^^^^^^^

**NxD Inference 0.8.16251** - Added support for vision language models including Qwen2 VL (Qwen2-VL-7B-Instruct) and Qwen3 VL (Qwen3-VL-8B-Thinking) for processing text and image inputs (Beta). Pixtral model support improved with batch size 32 and sequence length 10240 on Trn2 with vLLM V1. Flux.1 model gains new functionality for in-paint, out-paint, canny edge detection, and depth-based image generation (Beta).

**vLLM Neuron Plugin 0.4.1** - Multi-LoRA serving enhancements enable streaming LoRA adapters via vLLM's ``load_adapter`` API with dynamic runtime loading. Users can now run the base model alone when multi-LoRA serving is enabled. Added Eagle3 speculative decoding support for Llama 3.1 8B. Updated to support vLLM v0.13.0 and PyTorch 2.9.

For more details, see :ref:`nxd-inference-2-28-0-rn`.

NKI Library
^^^^^^^^^^^

**9 New Kernels** - The NKI Library expands from 7 to 16 documented kernel APIs. New core kernels include RoPE (Rotary Position Embedding), Router Top-K (expert selection for MoE), MoE CTE (Context Encoding), MoE TKG (Token Generation), and Cumsum. New experimental kernels include Attention Block TKG (fused attention for token generation), Cross Entropy (forward and backward passes), Depthwise Conv1D, and Blockwise MM Backward (for MoE training).

**Enhanced Quantization Support** - Existing kernels receive FP8 and MX quantization support across QKV, MLP, and Output Projection kernels. QKV kernel adds fused FP8 KV cache quantization and block-based KV cache layout. MLP kernel adds gate/up projection clamping and fp16 support for TKG mode. Attention CTE kernel adds strided Q slicing for context parallelism.

**Improved Utilities** - TensorView gains ``rearrange`` method for dimension reordering and ``has_dynamic_access`` for runtime-dependent addressing checks. SbufManager provides hierarchical tree-formatted allocation logging with new query methods for SBUF utilization. New utilities include ``rmsnorm_mx_quantize_tkg``, ``interleave_copy``, ``LncSubscriptable``, and ``TreeLogger``.

For more details, see :ref:`nki-lib-2-28-0-rn`.

Neuron Kernel Interface (NKI)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**NKI 0.2.0** - This release includes LNC multi-core support for LNC=2, enabling kernels to leverage multiple NeuronCores within a logical NeuronCore. The compiler now tracks ``shared_hbm`` tensors and canonicalizes LNC kernel outputs. Users can declare tensors private to a single NeuronCore using ``private_hbm`` memory type.

**New nki.collectives Module** - Enables collective communication across multiple NeuronCores with operations including ``all_reduce``, ``all_gather``, ``reduce_scatter``, ``all_to_all``, ``collective_permute`` variants, and ``rank_id``.

**New APIs and Features** - New ``nki.isa`` APIs include ``nonzero_with_count`` for sparse computation and ``exponential`` for element-wise operations. New ``float8_e4m3fn`` dtype supports FP8 workloads. Language features include ``no_reorder`` blocks for instruction ordering control, ``__call__`` special method support, ``tensor.view`` method for reshaping, and shared constants as string arguments.

**API Improvements** - ``dma_transpose`` now supports indirect addressing, ``dma_copy`` adds the ``unique_indices`` parameter, and ``register_alloc`` accepts optional tensor arguments for pre-filling. The compiler no longer truncates diagnostic output.

For more details, see :ref:`nki-2-28-0-rn`.

Kubernetes Support
^^^^^^^^^^^^^^^^^^

**Neuron DRA Driver** - Introduced Neuron Dynamic Resource Allocation (DRA) Driver enabling advanced resource allocation using the Kubernetes DRA API for flexible and efficient Neuron device management. The DRA API provides topology-aware scheduling, atomic resource allocation, and per-workload configuration. Neuron Helm Charts now include DRA Driver support.

For more details, see :ref:`containers-2-28-0-rn`.

PyTorch Framework (torch-neuronx)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Transition to Native PyTorch Support** - Starting with PyTorch 2.10 support (planned for a future Neuron release), AWS Neuron will transition from PyTorch/XLA to native PyTorch support via TorchNeuron. PyTorch 2.9 is the last version using PyTorch/XLA. Users will need to update their scripts when upgrading to PyTorch 2.10 or later. See :ref:`TorchNeuron overview <about-pytorch-neuron>` for migration guidance.

For more details, see :ref:`pytorch-2-28-0-rn`.

* Read the :doc:`Neuron 2.28.1 component release notes </release-notes/prev/2.28.1>` for specific Neuron component improvements and details.

.. _whats-new-2025-12-19-v2_27:

AWS Neuron SDK 2.27.0: Trainium3 Support, Enhanced NKI, and Unified Profiling with Neuron Explorer
---------------------------------------------------------------------------------------------------

**Posted on**: December 19, 2025

Today we are releasing AWS Neuron SDK 2.27.0. This release adds support for Trainium3 (``Trn3``) instances. Enhanced NKI with new NKI Compiler introduces the ``nki.*`` namespace with updated APIs and language constructs. The NKI Library provides pre-optimized kernels for common model operations including attention, MLP, and normalization. Neuron Explorer delivers a unified profiling suite with AI-driven optimization recommendations. vLLM V1 integration is now available through the vLLM Neuron Plugin. Deep Learning Containers and AMIs are updated with vLLM V1, PyTorch 2.9, JAX 0.7, Ubuntu 24.04, and Python 3.12.

In addition to this release, we are introducing new capabilities and features in private beta access (see Private Beta Access section). We are also announcing our transition to PyTorch native support starting with PyTorch 2.10 in Neuron 2.28, plans to simplify NxDI in upcoming releases, and other important updates.

Neuron Kernel Interface (NKI)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**NKI Compiler** - The new ``nki.*`` namespace replaces the legacy ``neuronxcc.nki.*`` namespace. Top-level kernel functions now require the ``@nki.jit`` annotation. Neuron 2.27 supports both namespaces side by side; the legacy namespace will be removed in Neuron 2.28. A kernel migration guide is available in the documentation.

For more details, see :ref:`neuron-2-27-0-nki`.

NKI Library
^^^^^^^^^^^

The NKI Library provides pre-optimized kernels: Attention CTE, Attention TKG, MLP, Output Projection CTE, Output Projection TKG, QKV, and RMSNorm-Quant. Kernels are accessible via the ``nkilib.*`` namespace in neuronx-cc or from the GitHub repository.

For more details, see :ref:`neuron-2-27-0-nkilib`.

Developer Tools
^^^^^^^^^^^^^^^

**Neuron Explorer** - A suite of tools designed to support ML engineers throughout their development journey on AWS Trainium. This release features improved performance and user experience for device profiling, with four core viewers to provide insights into model performance:

* **Hierarchy Viewer**: Visualizes model structure and component interactions
* **AI Recommendation Viewer**: Delivers AI-driven optimization recommendations
* **Source Code Viewer**: Links profiling data directly to source code
* **Summary Viewer**: Displays high-level performance metrics

Neuron Explorer is available through UI, CLI, and VSCode IDE integration. Existing NTFF files are compatible but require reprocessing for new features.

New tutorials cover profiling NKI kernels, multi-node training jobs, and vLLM inference workloads. The ``nccom-test`` tool now includes fine-grained collective communication support.

For more details, see :ref:`neuron-2-27-0-tools`.

Inference Updates
^^^^^^^^^^^^^^^^^

**vLLM V1** - The vLLM Neuron Plugin enables vLLM V1 integration for inference workloads. vLLM V0 support ends in Neuron 2.28.

**NxD Inference** - Model support expands with beta releases of Qwen3 MoE (Qwen3-235B-A22B) for multilingual text and Pixtral (Pixtral-Large-Instruct-2411) for image understanding. Both models use HuggingFace checkpoints and are supported on ``Trn2`` and ``Trn3`` instances.

For more details, see :ref:`neuron-2-27-0-nxd-inference`.

Neuron Graph Compiler
^^^^^^^^^^^^^^^^^^^^^

Default accuracy settings are now optimized for precision. The ``--auto-cast`` flag defaults to ``none`` (previously ``matmul``), and ``--enable-mixed-precision-accumulation`` is enabled by default. FP32 models may see performance impacts; restore previous behavior with ``--auto-cast=matmult`` and ``--disable-mixed-precision-accumulation``. Python 3.10 or higher is now required.

For more details, see :ref:`neuron-2-27-0-compiler`.

Runtime Improvements
^^^^^^^^^^^^^^^^^^^^

**Neuron Runtime Library 2.29** adds support for Trainium3 (``Trn3``) instances and delivers performance improvements for Collectives Engine overhead, NeuronCore branch overhead, NEFF program startup, and all-gather latency.

For more details, see :ref:`neuron-2-27-0-runtime`.

Deep Learning AMIs and Containers
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Platform Updates** - All DLCs are updated to Ubuntu 24.04 and Python 3.12. DLAMIs add Ubuntu 24.04 support for base, single framework, and multi-framework configurations.

**Framework Updates**:

* vLLM V1 single framework DLAMI and multi-framework virtual environments
* PyTorch 2.9 single framework DLAMIs and multi-framework virtual environments (Amazon Linux 2023, Ubuntu 22.04, Ubuntu 24.04)
* JAX 0.7 single framework DLAMI and multi-framework virtual environments

**New Container** - The ``pytorch-inference-vllm-neuronx`` 0.11.0 DLC provides a complete vLLM inference environment with PyTorch 2.8 and all dependencies.

For more details, see :ref:`neuron-2-27-0-dlami` and :ref:`neuron-2-27-0-dlc`.


End of Support and Migration Notices
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Effective this release:**

* :ref:`announcement-python-3-9-eol`
* :ref:`announcement-end-of-support-pytorch-2-6`
* :ref:`announce-no-support-tensorflow2-10`
* :ref:`announce-eos-inf1-virtual-environments`
* :ref:`announcement-end-of-support-parallel-model-trace`
* :ref:`announce-eos-tensorboard-tools`

**Effective Neuron 2.28:**

* :ref:`announcement-end-of-support-neuronxcc-nki`
* :ref:`announcement-nki-library-namespace-changes`
* :ref:`announcement-nki-library-kernel-migration`
* :ref:`announcement-end-of-support-vllm-v0`

**Effective with PyTorch 2.10 support:**

* :ref:`announce-transition-pytorch-trainium`
* :ref:`announcement-end-of-support-nxdt-nxd-core`

**Future Releases:**

* :ref:`announce-nxdi-changes`
* :ref:`announce-eos-dlami-ubuntu-22-04`
* :ref:`announce-eos-pytorch-profling-api`
* :ref:`announce-eos-neuron-profiler`

Detailed Release Notes
^^^^^^^^^^^^^^^^^^^^^^^

* Read the :doc:`Neuron 2.27.0 component release notes </release-notes/prev/2.27.0/index>` for specific Neuron component improvements and details.

----

.. _whats-new-2025-12-02-riv:

AWS Neuron Expands with Trainium3, Native PyTorch, Faster NKI, and Open Source at re:Invent 2025
------------------------------------------------------------------------------------------------

**Posted on**: 12/02/2025

.. image:: /images/NeuronStandalone_white_small.png
   :alt: AWS Neuron Logo
   :align: right
   :width: 120px

At re:Invent 2025, AWS Neuron introduces support for `Trainium3 UltraServer <https://aws.amazon.com/ai/machine-learning/trainium/>`__ with expanded open source components and enhanced developer experience. These updates enable standard frameworks to run unchanged on Trainium, removing barriers for researchers to experiment and innovate. For developers requiring deeper control, the enhanced Neuron Kernel Interface (NKI) provides direct access to hardware-level optimizations, enabling customers to scale AI workloads with improved performance.

**Expanded capabilities and enhancements include**:

* :doc:`Trainium3 UltraServer support </platforms/arch/neuron-hardware/trn3-arch>`: Enabling customers to scale AI workloads with improved performance
* :doc:`Native PyTorch support </torch/about-pytorch-neuron>`: Standard PyTorch runs unchanged on Trainium without platform-specific modifications
* :doc:`Enhanced Neuron Kernel Interface (NKI) </nki/get-started/about/index>` with open source :doc:`NKI Compiler </nki/deep-dives/nki-compiler>`: Improved programming capabilities with direct access to Trainium hardware instructions and fine-grained optimization control, compiler built on MLIR
* :doc:`NKI Library </nki/library/index>`: Open source collection of optimized, ready-to-use kernels for common ML operations
* :doc:`Neuron Explorer </tools/neuron-explorer/index>`: Tools suite to support developers and performance engineers in their performance optimization journey from framework operations to hardware instructions
* :doc:`Neuron DRA for Kubernetes </deploy/eks/dra>`: Kubernetes-native resource management eliminating custom scheduler extensions
* :doc:`Expanded open source components </about-neuron/oss/index>`: Open sourcing more components including Native PyTorch, NKI Library, and more released under Apache 2.0


AI development requires rapid experimentation, hardware optimization, and production scale workloads. These updates enable researchers to experiment with novel architectures using familiar workflows, ML developers to build AI applications using standard frameworks, and performance engineers to optimize workloads using low-level hardware optimization.

Native PyTorch Support
^^^^^^^^^^^^^^^^^^^^^^

**Private Preview**

AWS Neuron now natively supports PyTorch through TorchNeuron, an open source native PyTorch backend for Trainium. TorchNeuron integrates with PyTorch through the PrivateUse1 device backend mechanism, registering Trainium as a native device alongside other backends and allowing researchers and ML developers to run their code without modifications.

TorchNeuron provides eager mode execution for interactive development and debugging, native distributed APIs including FSDP and DTensor for distributed training, and torch.compile support for optimization. TorchNeuron enables compatibility with minimal code changes with ecosystem tools like TorchTitan and HuggingFace Transformers.

Use TorchNeuron to run your PyTorch research and training workloads on Trainium without platform-specific code changes.

**Learn more**: :doc:`documentation </torch/about-pytorch-neuron>`, and `TorchNeuron GitHub repository <https://github.com/aws-neuron/torch-neuronx>`__.

**Access**: Contact your AWS account team for access.


Enhanced NKI
^^^^^^^^^^^^

**Public Preview**

The enhanced Neuron Kernel Interface (NKI) provides developers with complete hardware control through advanced APIs for fine-grained scheduling and allocation. The enhanced NKI enables instruction-level programming, memory allocation control, and execution scheduling with direct access to the Trainium ISA. 

NKI integrates with PyTorch and JAX, enabling developers to use custom kernels within their training workflows.

Use Enhanced NKI to innovate and build optimized kernels on Trainium.

**Learn more**: :doc:`NKI home page </nki/index>` and :doc:`NKI Language Guide </nki/get-started/nki-language-guide>`.

NKI Library
^^^^^^^^^^^

**Public Preview**

The NKI Library provides an open source collection of optimized, ready-to-use kernels for common ML operations. The library includes kernels for dense transformer operations, MoE-specific operations, and attention mechanisms, all with complete source code, documentation, and benchmarks.

Use NKI Library kernels directly in your models to improve performance, or explore the implementations as reference for best practices of performance optimizations on Trainium.

**Learn more**: `GitHub repository <https://github.com/aws-neuron/nki-library>`__ and :doc:`API documentation </nki/library/api/index>`.


Neuron Explorer
^^^^^^^^^^^^^^^

**Public Preview**

Neuron Explorer is a tools suite that supports developers and performance engineers in their performance optimization journey. It provides capabilities to inspect and optimize code from framework operations down to hardware instructions with hierarchical profiling, source code linking, IDE integration, and AI-powered recommendations for optimization insights.

Use Neuron Explorer to understand and optimize your model performance on Trainium, from high-level framework operations to low-level hardware execution.

**Learn more**: :doc:`Neuron Explorer documentation </tools/neuron-explorer/index>`.


Kubernetes-Native Resource Management with Neuron DRA
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Private Preview**

Neuron Dynamic Resource Allocation (DRA) provides Kubernetes-native resource management for Trainium, eliminating custom scheduler extensions. DRA enables topology-aware scheduling using the default Kubernetes scheduler, atomic UltraServer allocation, and flexible per-workload configuration.

Neuron DRA supports EKS, SageMaker HyperPod, and UltraServer configurations. The driver is open source with container images in AWS ECR public gallery.

Use Neuron DRA to simplify Kubernetes resource management for your Trainium workloads with native scheduling and topology-aware allocation.

**Learn more**: :doc:`Neuron DRA documentation </deploy/eks/dra>`.

**Access**: Contact your AWS account team to participate in the Private Preview.


Resources and Additional Information
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For more information visit the `AWS Trainium official page <https://aws.amazon.com/ai/machine-learning/trainium/>`__, the :doc:`AWS Neuron Documentation </index>`, and :doc:`the AWS Neuron GitHub repositories </about-neuron/oss/index>`.



