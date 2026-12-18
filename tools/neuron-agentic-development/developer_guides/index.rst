.. meta::
   :description: Developer guides for Neuron Agentic Development skills. Deep dives on model porting, equivalence validation, profiling, performance planning, and NKI kernel workflows.
   :keywords: Neuron Agentic Development, developer guides, autoport, equivalence, profiling, profile analysis, parallelism planner, hardware entitlement, framework optimization, deep dive
   :date-modified: 2026-10-21

.. _neuron-agentic-dev-guides:

===========================================
Neuron Agentic Development developer guides
===========================================

These guides explain how Neuron Agentic Development skills work internally. Read them
to understand the architecture, decision logic, and validation strategies that the
agents use.

.. note::

   The NxD Inference variant of the Autoport skill (``neuron-framework-autoport``) is
   archived. Neuron 2.33.0 is the last release that supports NxD Inference on Trn2 and
   Trn3. See :doc:`/archive/neuron-agentic-development/neuron-framework-autoport`.

.. toctree::
   :maxdepth: 1
   :hidden:

   Autoport vLLM Neuron Deep Dive </tools/neuron-agentic-development/developer_guides/neuron-framework-autoport-vllm-neuron>
   Equivalence Validation Deep Dive </tools/neuron-agentic-development/developer_guides/neuron-framework-equivalence>
   Profiling vLLM Neuron Deep Dive </tools/neuron-agentic-development/developer_guides/neuron-framework-profiling-vllm-neuron>
   Profile Analysis vLLM Neuron Deep Dive </tools/neuron-agentic-development/developer_guides/neuron-framework-profile-analysis-vllm-neuron>
   Parallelism Planner Deep Dive </tools/neuron-agentic-development/developer_guides/neuron-parallelism-planner>
   Hardware Entitlement Deep Dive </tools/neuron-agentic-development/developer_guides/neuron-hardware-entitlement>
   Model Optimization Deep Dive </tools/neuron-agentic-development/developer_guides/neuron-framework-optimization>

.. grid:: 1
   :gutter: 3

   .. grid-item-card::
      :link: /tools/neuron-agentic-development/developer_guides/neuron-framework-autoport-vllm-neuron
      :link-type: doc
      :class-card: sd-border-2

      **Deep dive: Port GPU-compatible models to vLLM Neuron with the Autoport skill**
      :bdg-info:`deep dive`
      ^^^
      How the Autoport vLLM Neuron skill researches model architectures, generates
      vLLM Neuron implementations for Trn2 and Trn3, registers them, and
      validates logits and equivalence against the GPU-compatible reference implementation.

   .. grid-item-card::
      :link: /tools/neuron-agentic-development/developer_guides/neuron-framework-equivalence
      :link-type: doc
      :class-card: sd-border-2

      **Deep dive: Validate model ports with the Equivalence skill**
      :bdg-info:`deep dive`
      ^^^
      How the Equivalence skill compares numerical output between a reference model and its
      vLLM Neuron port, with a legacy section for NxD Inference ports.

   .. grid-item-card::
      :link: /tools/neuron-agentic-development/developer_guides/neuron-framework-profiling-vllm-neuron
      :link-type: doc
      :class-card: sd-border-2

      **Deep dive: Capture device and system profiles from a vLLM Neuron server with the Profiling skill**
      :bdg-info:`deep dive`
      ^^^
      How the Profiling skill isolates the prefill and decode phases into separate device
      traces, manages the server lifecycle so a capture does not orphan device-holding
      workers, and records a reproducible input and output contract for the analysis skill.

   .. grid-item-card::
      :link: /tools/neuron-agentic-development/developer_guides/neuron-framework-profile-analysis-vllm-neuron
      :link-type: doc
      :class-card: sd-border-2

      **Deep dive: Localize performance bottlenecks with the Profile Analysis skill**
      :bdg-info:`deep dive`
      ^^^
      How the Profile Analysis skill reads a capture's system and device traces together:
      session workload timing, roofline bounds, a collective breakdown, and a per-component
      attribution, and which of those outputs are measured rather than approximate.

   .. grid-item-card::
      :link: /tools/neuron-agentic-development/developer_guides/neuron-parallelism-planner
      :link-type: doc
      :class-card: sd-border-2

      **Deep dive: Plan inference parallelism with the Parallelism Planner skill**
      :bdg-info:`deep dive`
      ^^^
      How the Parallelism Planner skill turns a model config and hardware constants into a
      TP, CP, and DP recommendation using an analytic entitlement model, before you run on
      hardware.

   .. grid-item-card::
      :link: /tools/neuron-agentic-development/developer_guides/neuron-hardware-entitlement
      :link-type: doc
      :class-card: sd-border-2

      **Deep dive: Find the binding operator with the Hardware Entitlement skill**
      :bdg-info:`deep dive`
      ^^^
      How the Hardware Entitlement skill computes per-operator compute and HBM floors for a
      chosen config, and attributes a deployed graph's resident HBM back to those floors.

   .. grid-item-card::
      :link: /tools/neuron-agentic-development/developer_guides/neuron-framework-optimization
      :link-type: doc
      :class-card: sd-border-2

      **Deep dive: Optimize a model to meet its SLA with the Framework Optimization skill**
      :bdg-info:`deep dive`
      ^^^
      How the Framework Optimization skill reconciles a latency and throughput target into one
      single-node serving config, enforces the stage order behind two decision gates, and
      decides what counts as a measurement before a verdict is allowed.
