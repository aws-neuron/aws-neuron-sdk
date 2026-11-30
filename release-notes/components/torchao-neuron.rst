.. meta::
    :description: Release notes for TorchAO Neuron — the Neuron fork of torchao, with a fused MXFP8 linear for low-precision training on AWS Trainium.
    :keywords: torchao neuron, torchao-neuron, torchao, MXFP8, low-precision training, release notes, aws neuron sdk
    :date-modified: 2026-11-13

.. _torchao-neuron_rn:

TorchAO Neuron Release Notes
============================

**Latest version (in 2.34.0)**: 0.18.0+neuron.1 (Beta)

TorchAO Neuron is the Neuron fork of `pytorch/ao <https://github.com/pytorch/ao>`_. It adds MXFP8 quantization and
matrix multiplication support for PyTorch workloads running on AWS Trainium3 (trn3). TorchTitan Neuron provides
end-to-end MXFP8 training examples using TorchAO Neuron. For an overview, see :ref:`about-torchao-neuron`. To install
it, see :ref:`torchao-neuron-setup`. If you run into problems, see :ref:`torchao-neuron-troubleshooting`.

.. _torchao-neuron-2-34-0-rn:

TorchAO Neuron [0.18.0+neuron.1] (Neuron 2.34.0 Release)
--------------------------------------------------------

Date of Release: 11/30/2026

The first release of TorchAO Neuron (Beta) provides the following features:

- MXFP8 quantization custom operators
- MXFP8 matrix multiply custom operators for prequantized and high precision inputs
- Operator lowerings for both NKI kernels (default) and neuronx-cc custom MLIR ops. For the NKI kernel design, see
  :ref:`nki-deep-dive-mxfp-matmul-kernel`.
- Support for PyTorch eager and ``torch.compile`` modes
- Support for distributed MXFP8 training of dense and MoE LLMs with TorchTitan Neuron. To try it, see
  :ref:`torchtitan-neuron-tutorial-mxfp8` and :ref:`torchtitan-neuron-tutorial-mxfp8-autotuning`.

Supported PyTorch and Python versions
--------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 20 20 20

   * - ``torch-neuronx`` package family
     - PyTorch version
     - Python versions
     - Supported Instances
   * - 2.14.3.1
     - 2.14.0
     - 3.12, 3.13, and 3.14
     - Trn3
