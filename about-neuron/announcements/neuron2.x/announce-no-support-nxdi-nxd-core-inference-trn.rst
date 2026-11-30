.. post:: November 17, 2026
    :language: en
    :tags: announce-no-support-nxdi-nxd-core-inference-trn

.. _announce-no-support-nxdi-nxd-core-inference-trn:

Neuron no longer supports NxD Inference and NxD Core inference APIs on Trn2 and Trn3 starting with Neuron 2.34
--------------------------------------------------------------------------------------------------------------

.. meta::
   :description: Starting with Neuron 2.34, Neuron no longer supports NxD Inference and NxD Core inference APIs on Trn2 and Trn3. Migrate to vLLM Neuron and TorchNeuron.
   :keywords: NxD Inference, NxD Core, NeuronX Distributed, end of support, vLLM Neuron, TorchNeuron, Trn2, Trn3, Neuron 2.34
   :date-modified: 2026-11-17

Starting with :ref:`Neuron Release 2.34.0 <whats-new-2026-11-30-v2_34>`, Neuron no longer supports the NeuronX Distributed (NxD) Inference library
and the NxD Core inference APIs on Trn2 and Trn3 instances. Neuron provides no further releases,
bug fixes, or security patches for these libraries on Trn2 and Trn3. Neuron announced this change
in Neuron 2.33 (:ref:`announce-eos-nxdi-nxd-core-inference`).

To serve models on Trn2 and Trn3, migrate to :ref:`vLLM Neuron <vllm-neuron-home>`. For the steps,
see :doc:`Migrating from NxD Inference to vLLM Neuron </vllm-neuron/docs/getting-started/migration-nxdi-to-vllm-neuron>`.
To migrate model build and trace code, use ``torch.compile(backend="neuron")`` with
:ref:`TorchNeuron <torch-neuron-home>`.

On Inf2 and Trn1 instances, NxD Inference and the NxD Core inference APIs stay in maintenance
mode, with critical bug fixes and security patches only.
