.. meta::
    :description: Complete release notes for Neuron Agentic Development across all AWS Neuron SDK versions.
    :keywords: neuron agentic development, agentic development, AI agents, AI skills, NKI, Kiro, Claude Code, release notes, aws neuron sdk
    :date-modified: 2026-11-20

.. _agentic-development_rn:

Component Release Notes for Neuron Agentic Development
=======================================================

**Latest version (in 2.34.0)**: 1.5

The release notes for Neuron Agentic Development, the open-source suite of AI
agents and skills that author, debug, profile, and analyze NKI kernels, port
Hugging Face models to vLLM Neuron, validate numerical equivalence of
ported models, and plan and analyze LLM inference performance on AWS Trainium from inside agentic IDEs such as Claude Code
and Kiro. Read these notes for the changes, improvements, and bug fixes in
each AWS Neuron SDK release. For an introduction to the feature, see
:ref:`neuron-agentic-development`.

Source, installation instructions, and the current catalog of agents and
skills are maintained in the open-source repository:
`aws-neuron/neuron-agentic-development on GitHub
<https://github.com/aws-neuron/neuron-agentic-development>`_.

----

.. _agentic-development-2-34-0-rn:

Neuron Agentic Development (Neuron 2.34.0 Release)
--------------------------------------------------

Date of Release: 11/30/2026

Improvements
~~~~~~~~~~~~

* **Attribution line for agent-created files.** The agents that write new NKI kernels, port
  models to vLLM Neuron, or optimize models now mark the new source files that they create.
  Each new file gets the line ``# Created by Neuron Agentic Development (NAD)``. When you tell
  one of these agents to run ``git commit``, the agent adds the trailer
  ``Co-Authored-By: Neuron Agentic Development (NAD) <neuron-agent@amazon.com>``.

* **Autoport vLLM Neuron now ports for Disaggregated Inference.** The
  :ref:`neuron-framework-autoport-vllm-neuron` skill treats Disaggregated Inference (DI) as a
  port deliverable: every supported port ships DI launch scripts, a DI logit test that reuses
  the port's own reference and tolerances, and DI entries in its CI manifest. Both topologies
  are covered — colocated (prefill and decode engines on one Trn2 instance) and multi-node
  (one API head and headless peers). A feasibility check rules an architecture in or out from
  its KV layout before any DI artifact is generated, so state that cannot ride the KV transfer
  is reported as unsupported instead of failing on device.

* **Autoport vLLM Neuron now ports speculative-decoding targets.** Every port also serves as a
  speculative-decoding target. The skill selects native MTP when the checkpoint ships the
  weights for it, EAGLE3 with a published draft head when one fits the target, and otherwise
  validates EAGLE3 with a synthetic head and reports the port as target-side ready. The target
  surface lands with the model, and on-device gates check that enabling speculation does not
  recompile, that target logits still match the port's reference, and that greedy output is
  identical to a non-speculative control.

* **Model Equivalence vLLM Neuron adapter updated to vLLM 0.32.** The
  :ref:`neuron-framework-equivalence` vLLM Neuron adapter is pinned to vLLM 0.32.0 and the
  matching vLLM Neuron plugin, and exits early with an actionable message if either is off
  that line. ``NEURON_LOGICAL_NC_CONFIG`` now defaults to ``1`` under this pin, so LNC=2
  targets must set it explicitly and keep every LNC option in ``NEURON_CC_FLAGS`` and
  ``neuron_config.compiler_args`` consistent with it. Tensor capture moves to the current
  ``ModelCapture`` API, automatic prefix caching is off by default so greedy comparisons do not
  depend on cache state, and hardware results now record the Neuron devices and reservation the
  run used, making the grant-to-run binding auditable.

* **Parallelism Planner plans disaggregated serving and expert parallelism.** The
  :ref:`neuron-parallelism-planner` skill plans single-node disaggregated inference — separate
  prefill and decode servers — in addition to colocated serving, selected by the run-spec's
  ``serving`` field, and plans expert parallelism for MoE models. The
  :ref:`neuron-hardware-entitlement` skill adds an ``--ep`` option so operator floors can be
  computed for an expert-parallel config.

* **Profiling and Profile Analysis cover disaggregated workloads.** The
  :ref:`neuron-framework-profiling-vllm-neuron` and
  :ref:`neuron-framework-profile-analysis-vllm-neuron` skills capture and attribute profiles
  from a disaggregated deployment, so a prefill server and a decode server can each be measured
  and localized on its own.

* **NKI 0.8.0 skill support.** The NKI agentic skills are updated for compatibility with NKI 0.8.0.

New skills
~~~~~~~~~~

* **neuron-framework-optimization** — Drives a served model to a joint latency and throughput
  SLA on one Trainium instance. Takes a model and a target and runs the specialist performance
  skills in a fixed order — parallelism planning, hardware entitlement, profiling, profile
  analysis, configuration sweep, and kernel work — behind two decision gates: one that
  reconciles the SLA into a single serving config before anything is measured, and one that
  verifies every delegated claim against a primary artifact. Reports a verdict in which each
  number resolves to an artifact on disk.
  (`Source <https://github.com/aws-neuron/neuron-agentic-development/tree/main/skills/neuron-framework-optimization>`__)

New agents
~~~~~~~~~~

* **neuron-framework-optimization-agent** — Runs an optimization campaign end to end: classifies
  the ask, reconciles it into a config, delegates each stage to the owning agent, and refuses a
  verdict that is not backed by a measurement.

New and updated documentation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Added :ref:`Framework Optimization developer guide <neuron-framework-optimization>` — deep dive
  on the scope boundary, the two decision gates, the stage machine, the evidence rules, and the
  verdict vocabulary.
* Added :ref:`Framework Optimization tutorial <framework-optimization-tutorial>` — step-by-step
  walkthrough of driving a served model to a joint latency and throughput target on one Trn2
  instance.
* Updated :ref:`Autoport vLLM Neuron developer guide <neuron-framework-autoport-vllm-neuron>` and
  :ref:`tutorial <autoport-vllm-neuron-tutorial>` with the Disaggregated Inference and
  speculative-decoding target deliverables.
* Updated :ref:`Equivalence developer guide <neuron-framework-equivalence>` and
  :ref:`tutorial <equivalence-tutorial>` for the vLLM 0.32 pin and the LNC default change.
* Updated :ref:`Parallelism Planner developer guide <neuron-parallelism-planner>` and
  :ref:`tutorial <parallelism-planner-tutorial>` for single-node disaggregated planning and
  expert parallelism, and the
  :ref:`Hardware Entitlement developer guide <neuron-hardware-entitlement>` for ``--ep``.
* Updated the :ref:`Profiling <neuron-framework-profiling-vllm-neuron>` and
  :ref:`Profile Analysis <neuron-framework-profile-analysis-vllm-neuron>` developer guides and
  tutorials for disaggregated captures.

Known issues
~~~~~~~~~~~~

* **The MXFP8 MoE tuning skill's standalone kernel search fails**: With Neuron 2.34, the
  ``neuron-nki-mxfp8-moe-config-tuning`` skill's standalone kernel search fails on every candidate
  config with ``AttributeError: module 'nkilib.experimental.moe_mxfp8.bwd.config' has no attribute
  '_default_matmul_config'``, even though ``kct.py doctor`` passes. The skill's MoE plugin calls a
  helper that NKI Library 2.34 removed. The dense ``neuron-nki-mxfp8-matmul-config-tuning`` skill
  is not affected. To work around it, apply the change in
  :ref:`the MXFP8 auto-tuning tutorial's Common issues <torchtitan-neuron-tutorial-mxfp8-autotuning-common-issues>` to the skill's
  ``scripts/plugins/moe_mxfp8.py``, or ask the agent to apply it. This issue will be addressed in a
  future Neuron Agentic Development release.

----

.. _agentic-development-2-33-0-rn:

Neuron Agentic Development (Neuron 2.33.0 Release)
--------------------------------------------------

Improvements
~~~~~~~~~~~~

* **NKI 0.7.0 skill support.** The NKI agentic skills are updated for compatibility with NKI 0.7.0.

New skills
~~~~~~~~~~

* **neuron-parallelism-planner** — Plans tensor, context, and data parallelism (and expert
  parallelism for MoE models) and batch size for transformer LLM inference on Trainium
  before you run on hardware. Takes a run-spec (the model's HuggingFace ``config.json``,
  hardware constants, and decode ITL and prefill TTFT SLAs), validates its analytic
  entitlement model against a meta-device FLOP-counter oracle, sweeps every config and
  context bucket, and selects the config with the highest per-node throughput that meets
  both SLAs. Reports predicted ITL, TTFT, throughput, per-device HBM, and the binding
  constraint, and models KV-cache replication, FP8 weights and KV cache, and speculative
  decoding. Supports decoder-only softmax-attention transformers (MHA, GQA, MQA, MLA, and
  mixed sliding-window and global attention) with dense or MoE FFNs. Linear-attention,
  recurrent (for example, Gated DeltaNet), and state-space layers are not supported. Sweeps
  tensor, context, and data parallelism, and full expert parallelism for MoE models;
  pipeline parallelism is not supported. Plans single-node, colocated serving only.
  (`Source <https://github.com/aws-neuron/neuron-agentic-development/tree/main/skills/neuron-parallelism-planner>`__)

* **neuron-hardware-entitlement** — Computes per-operator compute and HBM floors for one
  chosen parallelism config and identifies which operator binds on the tensor engine,
  weight reads, or KV-cache reads. Rolls operator floors into serialized attention, FFN, and
  lm_head component floors that reconcile exactly with the Parallelism Planner, evaluates a
  config across a whole bucket regime, and attributes a deployed graph's resident HBM back to
  operator floors to rank overages. Shares the Parallelism Planner's run-spec, engine, and
  oracle, and supports the same architectures.
  (`Source <https://github.com/aws-neuron/neuron-agentic-development/tree/main/skills/neuron-hardware-entitlement>`__)

* **neuron-framework-profiling-vllm-neuron** — Captures device and system profiles from a
  running vLLM Neuron server on Trainium, isolating the prefill pass and steady-state decode
  into separate traces so each can be attributed on its own. Arms the profiler on a scheduler
  event rather than a timer, falls back to a decode-only server when a timed trigger cannot
  fire, manages the server lifecycle so a capture does not orphan device-holding workers, and
  records a run specification and manifest that make the capture reproducible.
  (`Source <https://github.com/aws-neuron/neuron-agentic-development/tree/main/skills/neuron-framework-profiling-vllm-neuron>`__)

* **neuron-framework-profile-analysis-vllm-neuron** — Turns a capture into a bottleneck
  localization. Ingests the device and system traces into queryable parquet, establishes the
  session workload and step time from the live dispatch records, computes memory and compute
  roofline floors from the capture's own device constants, partitions each step at its
  collectives, and rolls instructions up to model components so attention, MLP, and lm_head
  time and HBM traffic are separable. Pairs with ``neuron-hardware-entitlement`` to
  cross-validate a profiled step against an analytical floor.
  (`Source <https://github.com/aws-neuron/neuron-agentic-development/tree/main/skills/neuron-framework-profile-analysis-vllm-neuron>`__)

New agents
~~~~~~~~~~

* **neuron-parallelism-planner-agent** — Reconciles a joint latency and throughput SLA into a
  single-node ``DP × TP`` config, reports the full TP sweep and the binding constraint, and
  hands off to the profiling skills for on-hardware validation.

* **neuron-hardware-entitlement-agent** — Computes per-operator floors for a config handed off
  from the planner, flags likely collective-bound configs, and routes optimization effort to
  the operator with the most headroom.

New and updated documentation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Added :ref:`Parallelism Planner developer guide <neuron-parallelism-planner>` — deep dive on
  the run-spec, the component cost model, KV-cache replication, oracle validation, and serving
  objectives.
* Added :ref:`Hardware Entitlement developer guide <neuron-hardware-entitlement>` — deep dive
  on operator floors, component serialization, reconciliation, and actual-versus-floor HBM
  attribution.
* Added :ref:`Parallelism Planner tutorial <parallelism-planner-tutorial>` — step-by-step
  walkthrough of planning a serving config for Granite-4.1-8B on trn2.
* Added :ref:`Hardware Entitlement tutorial <hardware-entitlement-tutorial>` — step-by-step
  walkthrough of finding the binding operator for the planner's recommended config.
* Added :ref:`Profiling vLLM Neuron developer guide <neuron-framework-profiling-vllm-neuron>`
  — deep dive on phase isolation, the server lifecycle, and the capture input and output
  contract.
* Added :ref:`Profile Analysis developer guide <neuron-framework-profile-analysis-vllm-neuron>`
  — deep dive on ingestion, session workload timing, roofline floors, collective
  partitioning, and component attribution.
* Added :ref:`Profiling vLLM Neuron tutorial <profiling-vllm-neuron-tutorial>` — step-by-step
  walkthrough of capturing separate prefill and decode profiles.
* Added :ref:`Profile Analysis tutorial <profile-analysis-vllm-neuron-tutorial>` —
  step-by-step walkthrough of analyzing a capture and confirming the result is sound.

----

.. _agentic-development-2-32-0-rn:

Neuron Agentic Development (Neuron 2.32.0 Release)
--------------------------------------------------

Improvements
~~~~~~~~~~~~

* **New Autoport skill for vLLM Neuron.** The new ``neuron-framework-autoport-vllm-neuron``
  skill ports GPU-compliant transformer models to the vLLM Neuron backend on AWS Trainium.
  The agent researches the model architecture, sizes tensor and expert parallelism,
  generates the model implementation, registers it in the vLLM model registry, and
  validates accuracy — so you can bring a model to vLLM Neuron serving without writing the
  port by hand. See the
  :ref:`Autoport vLLM Neuron deep dive <neuron-framework-autoport-vllm-neuron>`.

* **Model Equivalence now validates vLLM Neuron ports.** The
  :ref:`neuron-framework-equivalence` skill adds a vLLM Neuron adapter so you can verify
  numerical equivalence for ports that target the vLLM Neuron backend, not just NxD
  Inference. Select it with ``target_stack: vllm_neuron``, or let the skill auto-detect it
  from the modeling file's imports. See the
  :ref:`vLLM Neuron section of the Equivalence deep dive <equiv-vllm-neuron>`.

* **NKI 0.6.0 skill support.** The NKI agentic skills are updated for compatibility with
  NKI 0.6.0. This includes migration guidance for the deprecated ``nl.dynamic_range`` and
  ``while reg:`` loop constructs — the agent can walk you through converting them to the
  new :func:`~nki.language.fori_loop` and :func:`~nki.language.while_loop` APIs.

New and updated documentation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Added :ref:`Autoport vLLM Neuron deep dive <neuron-framework-autoport-vllm-neuron>` —
  how the skill ports models to the vLLM Neuron backend and validates the result.
* Added :ref:`Autoport vLLM Neuron tutorial <autoport-vllm-neuron-tutorial>` — end-to-end
  walkthrough of porting a model to vLLM Neuron and serving it.
* Updated the :ref:`Equivalence developer guide <neuron-framework-equivalence>` with a
  vLLM Neuron adapter section.
* Updated the :ref:`Equivalence tutorial <equivalence-tutorial>` with a step for validating
  a vLLM Neuron port.

----

.. _agentic-development-2-31-0-rn:

Neuron Agentic Development (Neuron 2.31.0 Release)
--------------------------------------------------

Improvements
~~~~~~~~~~~~

* **NKI 0.5.0 skill support.** The NKI agentic skills are updated for compatibility with NKI 0.5.0.

----

.. _agentic-development-2-30-0-rn:

Neuron Agentic Development (Neuron 2.30.0 Release)
--------------------------------------------------

New skills
~~~~~~~~~~

* **neuron-framework-autoport** — Ports HuggingFace transformer models to NxD Inference
  with full compilation and accuracy validation. The agent handles architecture analysis,
  implementation, compilation, inference testing, and greedy-token-match validation
  end to end.
  (`Source <https://github.com/aws-neuron/neuron-agentic-development/tree/main/skills/neuron-framework-autoport>`__)

* **neuron-framework-equivalence** — Validates numerical equivalence between a HuggingFace
  reference model and its NxD Inference port. Uses progressive 3-tensor R-ratio analysis,
  component-level testing, fault localization, and end-to-end accuracy verification.
  (`Source <https://github.com/aws-neuron/neuron-agentic-development/tree/main/skills/neuron-framework-equivalence>`__)

New and updated documentation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Added :ref:`Getting Started guide <neuron-agentic-development-getting-started>` covering
  installation, environment setup, and first agent invocation.
* Added :doc:`Autoport developer guide </archive/neuron-agentic-development/neuron-framework-autoport>` — deep dive on how the
  Autoport skill works internally, including workflow stages, parameters, and environment setup.
* Added :ref:`Equivalence developer guide <neuron-framework-equivalence>` — deep dive on
  the Equivalence skill's 8-stage validation workflow and R-ratio methodology.
* Added :doc:`Autoport tutorial </archive/neuron-agentic-development/autoport-tutorial>` — step-by-step walkthrough of porting
  a HuggingFace model using the Autoport agent.
* Added :ref:`Equivalence tutorial <equivalence-tutorial>` — step-by-step walkthrough of
  validating a ported model using the Equivalence agent.

----
