.. meta::
   :description: Tutorials for Neuron Agentic Development. Step by step guides for using agents and skills on real tasks.
   :keywords: Neuron Agentic Development, tutorials, autoport, equivalence, profiling, profile analysis, parallelism planner, hardware entitlement, framework optimization, NKI, model porting, model validation
   :date-modified: 2026-10-21

.. _neuron-agentic-dev-tutorials:

====================================
Neuron Agentic Development tutorials
====================================

Step by step guides for using Neuron Agentic Development agents and skills on real tasks.

.. note::

   The NxD Inference autoport tutorial is archived. Neuron 2.33.0 is the last release that
   supports NxD Inference on Trn2 and Trn3. See
   :doc:`/archive/neuron-agentic-development/autoport-tutorial`.

.. toctree::
   :maxdepth: 1
   :hidden:

   Port a model to vLLM Neuron </tools/neuron-agentic-development/tutorials/autoport-vllm-neuron-tutorial>
   Validate a port with Equivalence </tools/neuron-agentic-development/tutorials/equivalence-tutorial>
   Capture profiles with Profiling </tools/neuron-agentic-development/tutorials/profiling-vllm-neuron-tutorial>
   Analyze a profile with Profile Analysis </tools/neuron-agentic-development/tutorials/profile-analysis-vllm-neuron-tutorial>
   Plan a serving config with the Parallelism Planner </tools/neuron-agentic-development/tutorials/parallelism-planner-tutorial>
   Find the binding operator with Hardware Entitlement </tools/neuron-agentic-development/tutorials/hardware-entitlement-tutorial>
   Optimize a model to meet a performance SLA </tools/neuron-agentic-development/tutorials/framework-optimization-tutorial>

.. grid:: 1
   :gutter: 3

   .. grid-item-card::
      :link: /tools/neuron-agentic-development/tutorials/autoport-vllm-neuron-tutorial
      :link-type: doc
      :class-card: sd-border-2

      **Tutorial: Port a GPU-compatible model to vLLM Neuron using the Autoport skill**
      :bdg-primary:`tutorial`
      ^^^
      Walk through porting a GPU-compatible model to vLLM Neuron on Trn2
      using the Autoport vLLM Neuron agent. Covers invocation, what happens at each
      phase, validation, and serving the result.

   .. grid-item-card::
      :link: /tools/neuron-agentic-development/tutorials/equivalence-tutorial
      :link-type: doc
      :class-card: sd-border-2

      **Tutorial: Validate a model port using the Equivalence skill**
      :bdg-primary:`tutorial`
      ^^^
      Walk through validating a ported model against its reference using the Equivalence
      agent. Covers R-ratio testing, fault localization, and end-to-end accuracy
      verification for a vLLM Neuron port.

   .. grid-item-card::
      :link: /tools/neuron-agentic-development/tutorials/profiling-vllm-neuron-tutorial
      :link-type: doc
      :class-card: sd-border-2

      **Tutorial: Capture prefill and decode profiles using the Profiling skill**
      :bdg-primary:`tutorial`
      ^^^
      Capture two device profiles of a vLLM Neuron model on Trainium, one containing only
      prefill and one containing only steady-state decode, and confirm from the manifest
      that each trace is real before handing it to the analysis skill.

   .. grid-item-card::
      :link: /tools/neuron-agentic-development/tutorials/profile-analysis-vllm-neuron-tutorial
      :link-type: doc
      :class-card: sd-border-2

      **Tutorial: Analyze a vLLM Neuron profile using the Profile Analysis skill**
      :bdg-primary:`tutorial`
      ^^^
      Work interactively with the analysis agent to find where the time goes: which graphs
      ran, a step's roofline floors, its binding engine, its collective share, and which
      model component is responsible, with five checks that catch a plausible but wrong
      answer.

   .. grid-item-card::
      :link: /tools/neuron-agentic-development/tutorials/parallelism-planner-tutorial
      :link-type: doc
      :class-card: sd-border-2

      **Tutorial: Plan a serving config using the Parallelism Planner skill**
      :bdg-primary:`tutorial`
      ^^^
      Walk through choosing a parallelism config for Granite-4.1-8B on trn2 using the
      Parallelism Planner agent. Covers writing a run-spec, oracle validation, reading the
      sweep, and inspecting a single operating point.

   .. grid-item-card::
      :link: /tools/neuron-agentic-development/tutorials/hardware-entitlement-tutorial
      :link-type: doc
      :class-card: sd-border-2

      **Tutorial: Find the binding operator using the Hardware Entitlement skill**
      :bdg-primary:`tutorial`
      ^^^
      Walk through computing per-operator floors for the planner's recommended config using
      the Hardware Entitlement agent. Covers decode and prefill floors, how the binding moves
      with batch and context, and actual-versus-floor HBM attribution.

   .. grid-item-card::
      :link: /tools/neuron-agentic-development/tutorials/framework-optimization-tutorial
      :link-type: doc
      :class-card: sd-border-2

      **Tutorial: Optimize a model to meet a latency and throughput SLA using the Framework Optimization skill**
      :bdg-primary:`tutorial`
      ^^^
      Drive a served model to a joint latency and throughput target on one trn2 instance.
      Covers reconciling the SLA into a single serving config, the feasibility and capture
      gates, the config sweep that usually pays most, and reading the final verdict.
