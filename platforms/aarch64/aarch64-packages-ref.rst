.. meta::
   :description: Reference for AWS Neuron aarch64 packages and container images on Trn3 Gen2, including arm64 Debian package names, linux_aarch64 wheel tags, and multi-architecture image tags.
   :keywords: AWS Neuron, aarch64, arm64, linux_aarch64, wheels, Debian packages, multi-arch container images, DLC
   :date-modified: 2026-12-17

.. _aarch64-packages-ref:

Reference: Neuron packages and container images for aarch64
===========================================================

This topic lists the Neuron SDK packages and container images that are available for aarch64 hosts. Use this page to find package names, wheel tags, and container image tags for Trn3 Gen2.

Applies to
----------

- Trn3 Gen2 instances (``trn3en.24xlarge``)
- Neuron 2.34.1 and later

Overview
--------

Each Neuron package is built separately for aarch64 and x86_64. Install the build that matches your host CPU. Package managers select the correct build when you install from the Neuron repositories.

Usage
-----

Use this reference when you install Neuron packages by name, pin package versions, or pull container images on an aarch64 host.

Package naming
--------------

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - Package type
     - aarch64 identifier
     - Example
   * - Debian package
     - ``arm64`` architecture suffix
     - ``aws-neuronx-tools_<version>_arm64.deb``
   * - Python wheel
     - ``linux_aarch64`` platform tag
     - ``<package>-<version>-cp312-cp312-linux_aarch64.whl``

Pin package versions
--------------------

Some packages have the same version on both architectures, so one exact pin works on aarch64 and x86_64. Others have a build counter that differs between architectures.

- ``torch-neuronx``: The aarch64 and x86_64 wheels come from the same source commit, but the last number in the version is a build counter. It differs between architectures and between Python versions. For example, in Neuron 2.34.1, ``torch_neuronx-2.14.3.1.16493+0992ca3`` is the aarch64 ``cp312`` wheel, and ``torch_neuronx-2.14.3.1.63830+0992ca3`` is the x86_64 ``cp312`` wheel from the same commit. An exact pin copied from an x86_64 host fails on aarch64. Pin the release line instead, which works on both architectures:

  .. code-block:: bash

     # PyTorch 2.14
     $ pip install "torch-neuronx==2.14.3.*"
     # PyTorch 2.13
     $ pip install "torch-neuronx==2.13.3.*"

- ``jax-neuronx``, ``libneuronxla``, and ``torchao-neuron``: The version is the same on both architectures, so one exact pin works on both.
- ``torch-xla`` and ``libtorch-neuronx-lite``: Neuron 2.34.1 provides aarch64 wheels for versions 2.11 and 2.13 only. Version 2.12 is available on x86_64 only. 
  - For TorchAO, do not install the upstream ``torchao`` package in the same environment as ``torchao-neuron``.

Container images
----------------

Neuron container images use one release tag for both architectures. The tag points to a multi-architecture image index. When you pull the tag, the container runtime selects the image for your host CPU. This applies to the Neuron Deep Learning Containers (DLCs), Neuron Observer, SGLang-Neuron, and Node PreCheck images.

.. list-table::
   :header-rows: 1
   :widths: 25 40 35

   * - Image
     - Repository
     - Notes
   * - Neuron Observer
     - ``public.ecr.aws/neuron/neuron-observer``
     - Tag ``0.3.1`` and ``latest`` point to the same multi-architecture index (``linux/amd64`` and ``linux/arm64``). Only these multi-architecture tags are public. The same image, tag, and Helm chart work on both architectures. Versions 0.3.0 and earlier are ``amd64`` only
   * - SGLang-Neuron
     - ``public.ecr.aws/neuron/pytorch-inference-sglang-neuron``
     - One multi-architecture tag for SGLang-Neuron 0.2.0. The aarch64 collective limits on :ref:`aarch64-known-limits-ref` also apply to SGLang-Neuron
   * - Neuron DLCs
     - ``public.ecr.aws/neuron/pytorch-inference-vllm-neuronx``, ``public.ecr.aws/neuron/pytorch-inference-vllm-omni-neuronx``, ``public.ecr.aws/neuron/pytorch-inference-sglang-neuron``, ``public.ecr.aws/neuron/torch-neuronx``, and ``public.ecr.aws/neuron/jax-training-neuronx``
     - For the release tags, see `Neuron Deep Learning Containers`_

.. _aarch64-neuron-dlc-images:

Neuron Deep Learning Containers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The following Neuron 2.34.1 DLCs are based on Ubuntu 26.04 and support both ``linux/arm64`` and ``linux/amd64``. Pull each image using its shared release tag.

.. list-table::
   :header-rows: 1

   * - DLC
     - Amazon ECR Public repository
     - Release tag
   * - vLLM Neuron inference
     - ``public.ecr.aws/neuron/pytorch-inference-vllm-neuronx``
     - ``0.32.0.1.4.0-neuronx-py314-sdk2.34.1-ubuntu26.04``
   * - vLLM Omni Neuron inference
     - ``public.ecr.aws/neuron/pytorch-inference-vllm-omni-neuronx``
     - ``0.32.0.0.4.0-neuronx-py313-sdk2.34.1-ubuntu26.04``
   * - SGLang-Neuron inference
     - ``public.ecr.aws/neuron/pytorch-inference-sglang-neuron``
     - ``0.2.0-neuronx-py314-sdk2.34.1-ubuntu26.04``
   * - TorchNeuron training
     - ``public.ecr.aws/neuron/torch-neuronx``
     - ``2.14.3.1-neuronx-py314-sdk2.34.1-ubuntu26.04``
   * - JAX training
     - ``public.ecr.aws/neuron/jax-training-neuronx``
     - ``0.11.2-neuronx-py314-sdk2.34.1-ubuntu26.04``

See :ref:`setup-aarch64-dlc` for a pull and run example.

Related reference
-----------------

- :ref:`aarch64-platform-spec-ref` - Supported configurations for Trn3 Gen2.
- :ref:`aarch64-known-limits-ref` - Limits in this release.

Learn more
----------

- :ref:`setup-aarch64-how-to` - Install Neuron on an aarch64 host.
- :ref:`aarch64-tshoot` - Fix wrong-architecture package problems.
