.. post:: November 17, 2026
    :language: en
    :tags: announce-no-support-torch-xla-inference-trn

.. _announce-no-support-torch-xla-inference-trn:

Neuron no longer supports PyTorch/XLA inference on Trn2 and Trn3 starting with Neuron 2.34
------------------------------------------------------------------------------------------

.. meta::
   :description: Starting with Neuron 2.34, Neuron no longer supports PyTorch/XLA inference on Trn2 and Trn3. Use TorchNeuron or vLLM Neuron.
   :keywords: PyTorch/XLA, inference, end of support, TorchNeuron, vLLM Neuron, Trn2, Trn3, Neuron 2.34
   :date-modified: 2026-11-17

Starting with :ref:`Neuron Release 2.34.0 <whats-new-2026-11-30-v2_34>`, Neuron no longer supports PyTorch/XLA for inference workloads on Trn2 and
Trn3 instances. Neuron announced this change in Neuron 2.33
(:ref:`announce-eos-torch-xla-inference-trn`). Neuron 2.30 ended PyTorch/XLA support for training
(:ref:`announce-no-support-pytorch-xla-training`).

To run inference on Trn2 and Trn3, use :ref:`TorchNeuron <torch-neuron-home>`, the native PyTorch
backend, in eager mode or with ``torch.compile(backend="neuron")``. To serve large language
models, use :ref:`vLLM Neuron <vllm-neuron-home>`, which runs on TorchNeuron.
