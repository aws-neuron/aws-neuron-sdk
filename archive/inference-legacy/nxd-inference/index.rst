.. meta::
   :robots: noindex, nofollow
   :description: NxD Inference (NeuronX Distributed Inference) is an ML inference library included with the Neuron SDK that simplifies deploying deep learning models on AWS Inferentia and Trainium instances.
   :keywords: NxD Inference, NeuronX Distributed Inference, AWS Neuron SDK, Deep Learning Inference, LLM Deployment, Model Optimization, Tensor Parallelism, Sequence Parallelism, vLLM Integration, Speculative Decoding, Continuous Batching 
   :date-modified: 12/02/2025

.. _nxdi-index:

NxD Inference
=============

.. warning::

   This section is archived. Neuron no longer supports NxD Inference and the inference-context
   NxD Core APIs on Trn2 and Trn3 starting with Neuron 2.34. On Inf2 and Trn1 they stay in
   maintenance mode. The content is preserved for reference and may not match current Neuron
   releases. For new work, use :ref:`vLLM Neuron <vllm-neuron-home>`; see :ref:`inference-legacy-home` for details.

This section holds the archived NxD Inference (NeuronX Distributed Inference) documentation. NxD Inference is a library
for deploying models on Inf2 and Trn1 instances. The pages are kept for customers who still run it on those instances.

To serve models on Trn2 and Trn3, use :ref:`vLLM Neuron <vllm-neuron-home>`. To move an existing NxD Inference
deployment, see :doc:`Migrating from NxD Inference to vLLM Neuron </vllm-neuron/docs/getting-started/migration-nxdi-to-vllm-neuron>`.

.. toctree::
    :maxdepth: 1
    :hidden:

    Overview </archive/inference-legacy/nxd-inference/overview-index>
    Setup </archive/inference-legacy/nxd-inference/nxdi-setup>
    vLLM </archive/inference-legacy/nxd-inference/vllm/index>
    Tutorials  </archive/inference-legacy/nxd-inference/tutorials/index>
    Developer Guides  </archive/inference-legacy/nxd-inference/developer_guides/index>
    API Reference Guide </archive/inference-legacy/nxd-inference/api-guides/index>
    App Notes  </archive/inference-legacy/nxd-inference/app-notes/index>
    Release Notes </release-notes/components/nxd-inference>
    Misc  </archive/inference-legacy/nxd-inference/misc/index>

Archived pages
--------------

* :doc:`Overview </archive/inference-legacy/nxd-inference/overview-index>`: architecture and key features.
* :doc:`Setup </archive/inference-legacy/nxd-inference/nxdi-setup>`: DLAMI, Docker, and manual installation.
* :doc:`Models </archive/inference-legacy/nxd-inference/models/index>`: model-specific guides, such as Llama 3, DBRX, and Mixtral.
* :doc:`vLLM </archive/inference-legacy/nxd-inference/vllm/index>`: the vLLM integration for NxD Inference.
* :doc:`Tutorials </archive/inference-legacy/nxd-inference/tutorials/index>`: model deployment walkthroughs.
* :doc:`Developer Guides </archive/inference-legacy/nxd-inference/developer_guides/index>`: model onboarding, features, and benchmarking.
* :doc:`API Reference </archive/inference-legacy/nxd-inference/api-guides/index>`: NxD Inference APIs.
* :doc:`App Notes </archive/inference-legacy/nxd-inference/app-notes/index>`: parallelism strategies and other advanced topics.
* :doc:`Misc </archive/inference-legacy/nxd-inference/misc/index>`: troubleshooting and other resources.
* :doc:`Release Notes </release-notes/components/nxd-inference>`: NxD Inference release notes.
