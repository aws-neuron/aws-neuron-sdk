.. meta::
   :description: Platform configuration specification for AWS Neuron on Trn3 Gen2 (trn3en.24xlarge) with an aarch64 host CPU, including server layout, supported operating systems, and software versions.
   :keywords: AWS Neuron, aarch64, Trn3 Gen2, trn3en.24xlarge, platform specification, supported OS, Python versions
   :date-modified: 2026-12-22

.. _aarch64-platform-spec-ref:

Reference: Trn3 Gen2 aarch64 platform specification
===================================================

This topic gives the configuration specification for the Neuron SDK on Trn3 Gen2 instances with an aarch64 host CPU. Use this page to look up the hardware layout, the supported operating systems, and the supported software versions.

Applies to
----------

- Trn3 Gen2 instances (``trn3en.24xlarge``)
- Neuron 2.34.1 and later

Overview
--------

For the full UltraServer topology and interconnect details, see :ref:`aws-trn3-arch`. This page lists only the values that you need to configure an aarch64 host.

Usage
-----

Use this reference to check that your instance, operating system, and Python version are supported before you install Neuron.

Hardware
--------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Item
     - Value
   * - Instance type
     - ``trn3en.24xlarge``
   * - Host CPU architecture
     - aarch64 (Arm)
   * - Host CPU
     - AWS Graviton
   * - Trainium3 chips per server
     - 4
   * - Servers per UltraServer
     - 36 (2 racks of 18)
   * - Trainium3 chips per UltraServer
     - 144

Operating systems and AMIs
--------------------------

.. TODO: Kernel and GLIBC values come from the Trn2 and Trn3 rows of
   neuron-runtime/compatibility.rst (x86_64). GLIBC is the same on both
   architectures for each distribution release. Confirm that these kernels
   were tested on trn3en.24xlarge (aarch64) before release.

.. list-table::
   :header-rows: 1
   :widths: 30 25 25 20

   * - Operating system
     - Kernel
     - GLIBC
     - DLAMI available
   * - Amazon Linux 2023
     - 6.1, 6.12, or 6.18
     - 2.34
     - Yes: Base and JAX. See :ref:`neuron-dlami-arm64`
   * - Ubuntu 24.04
     - 6.8
     - 2.39
     - Yes: all Arm64 DLAMIs. See :ref:`neuron-dlami-arm64`
   * - Ubuntu 26.04
     - 7.0
     - 2.43
     - Yes: all Arm64 DLAMIs except vLLM Omni Neuron. See :ref:`neuron-dlami-arm64`

.. note::

   Ubuntu 22.04 is not tested as a host operating system on Trn3 Gen2. TorchNeuron is tested in Ubuntu 22.04 containers on Amazon Linux 2023 hosts, and the ``torch-neuronx`` aarch64 wheels are built on Ubuntu 22.04. Neuron does not publish an Ubuntu 22.04 DLAMI or container image. To set up your own container, see :ref:`setup-aarch64-ubuntu2204-container`.

Software versions
-----------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Item
     - Value
   * - Neuron SDK
     - 2.34.1
   * - Python
     - 3.11, 3.12, 3.13, and 3.14. Python 3.10 is not available on aarch64, because ``neuronx-cc`` has no ``cp310`` aarch64 wheel. ``torch-neuronx`` has wheels for Python 3.12, 3.13, and 3.14 only, on both aarch64 and x86_64
   * - EFA
     - EFA installer 1.52.0 or later. With 1.51.0 or earlier, point-to-point transfers between instances fail. See :ref:`aarch64-known-limits-ref`

Related reference
-----------------

- :ref:`aarch64-packages-ref` - Package names and container tags for aarch64.
- :ref:`neuron-runtime-compatibility` - Neuron Runtime and Driver tested configurations.
- :ref:`aarch64-known-limits-ref` - Limits in this release.

Learn more
----------

- :ref:`aws-trn3-arch` - Trn3 UltraServer architecture.
- :ref:`aarch64-overview` - Overview of aarch64 support.
