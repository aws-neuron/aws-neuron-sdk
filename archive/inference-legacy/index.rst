.. _inference-legacy-home:

Legacy inference frameworks (archived)
======================================

.. meta::
   :robots: noindex, nofollow
   :description: Archived NxD Inference and NxD Core inference documentation. End of support on Trn2 and Trn3 starting with Neuron 2.34; use vLLM Neuron for new work.
   :keywords: AWS Neuron, NxD Inference, NxDI, NxD Core, Trn1, Inf2, diffusion, Flux, vLLM Neuron, inference
   :date-modified: 2026-12-15

.. warning::

   This section is archived. Starting with Neuron 2.34, Neuron no longer supports NxD Inference
   and the NxD Core inference APIs on Trn2 and Trn3. On Inf2 and Trn1, they stay in maintenance
   mode with critical bug fixes and security patches only. The content is preserved for reference
   and may not match current Neuron releases. To serve models on Trn2 and Trn3, migrate to :ref:`vLLM Neuron <vllm-neuron-home>`. See :doc:`Migrating from NxD Inference to vLLM Neuron </vllm-neuron/docs/getting-started/migration-nxdi-to-vllm-neuron>`.

This section is the home for the legacy NxD Inference (NxDI) and inference-context NxD Core
documentation on the AWS Neuron SDK. It applies to developers who are still running NxDI-based
inference on Trn1/Inf2 instances or building custom serving on the NxD Inference API, while
vLLM Neuron becomes the recommended path.

The content here is archived. It is kept together as a single reference section for customers
who still run NxD Inference on Inf2 and Trn1.

Applies to
----------

This section is applicable to:

- Inference on Trn1 and Inf2 using NxD Inference (NxDI).
- Custom serving built on the NxD Inference API, such as diffusion and Flux models.
- Inference-context NxD Core primitives used by NxDI.

What lives here
---------------

- **NxD Inference (NxDI)** — the legacy inference library: setup, model support,
  developer guides, tutorials, and API references.
- **NxD Core (inference context)** — the inference-context core primitives, developer guides,
  and tutorials that NxDI builds on.

Where to go for new work
------------------------

For new inference projects, start from the recommended path rather than this section:

- The :ref:`vLLM Neuron plugin <vllm-neuron-home>` is the recommended top-level inference
  section.
- The task-oriented :ref:`Inference on Neuron <inference-home>` overview shows where each
  serving path fits, including when NxD Inference remains the right choice.

Related reference
-----------------

- :ref:`Inference on Neuron <inference-home>` — the task-oriented entry point for choosing an
  inference path on Neuron.
- :ref:`vLLM Neuron plugin <vllm-neuron-home>` — the recommended inference section for new work.

.. toctree::
   :maxdepth: 1
   :caption: Legacy inference frameworks
   :hidden:

   NxD Inference <nxd-inference/index>
   NxD Core (inference) <nxd-core/index>
