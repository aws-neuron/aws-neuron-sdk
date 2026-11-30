.. post:: November 30, 2026
    :language: en
    :tags: announce-eos-libtorch-neuronx-lite

.. _announce-eos-libtorch-neuronx-lite:

Announcing end of support for libtorch-neuronx-lite starting in Neuron 2.35
---------------------------------------------------------------------------

:ref:`Neuron Release 2.34 <neuron-2-34-0-whatsnew>` is the last release that includes ``libtorch-neuronx-lite``. Starting with Neuron Release 2.35, Neuron will no longer release ``libtorch-neuronx-lite``.

``torch-neuronx`` is the native PyTorch backend for AWS Trainium (TorchNeuron), released in :ref:`Neuron Release 2.33 <whats-new-2026-10-19-v2_33>`. The `vLLM Neuron plugin <https://github.com/vllm-project/vllm-neuron>`_ is moving to ``torch-neuronx``, so it no longer needs ``libtorch-neuronx-lite``.

Current users of ``libtorch-neuronx-lite`` should migrate to ``torch-neuronx``. For details, see `TorchNeuron: Native PyTorch on AWS Neuron <https://awsdocs-neuron.readthedocs-hosted.com/en/latest/torch/index.html>`_.
