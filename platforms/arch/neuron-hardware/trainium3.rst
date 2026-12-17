.. meta::
    :description: "Neuron Trainium3 (Trn3) architecture overview."
    :date-modified: 2026-12-11

.. _trainium3-arch:

Trainium3 Architecture
=======================

Trainium3 is the fourth-generation purpose-built Machine Learning chip from AWS. A Trainium3 device contains eight NeuronCore-v4 cores. Similar to Trainium2, AWS Neuron adds support for Logical NeuronCore Configuration (LNC), which lets you combine the compute and memory resources of multiple physical NeuronCores into a single logical NeuronCore. The following diagram shows the architecture overview of a Trainium3 chip.

.. image:: /images/architecture/trn3/neuroncore-v4-overview.png
    :align: center

NeuronCore-v4
--------------

Each Trainium3 chip consists of the following components:

.. list-table::
    :widths: auto
    :header-rows: 0
    :stub-columns: 1
    :align: left

    *   - Compute
        - Eight NeuronCore-v4 cores that collectively deliver:

          * 2,517 MXFP8/MXFP4 TFLOPS
          * 671 BF16/FP16/TF32 TFLOPS
          * 2,517 FP16/BF16/TF32 sparse TFLOPS
          * 183 FP32 TFLOPS

    *   - Device memory
        - 144 GiB of device memory, with 4.9 TB/sec of bandwidth.

    *   - Data movement
        - 4.9 TB/sec of DMA bandwidth, with inline computation.

    *   - NeuronLink
        - NeuronLink-v4 for device-to-device interconnect provides 2.56 TB/sec bandwidth per device. It enables efficient scale-out training, as well as memory pooling between the different Trainium3 devices.

    *   - Programmability
        - Trainium3 supports dynamic shapes and control flow, via ISA extensions of NeuronCore-v4. Trainium3 also allows for user-programmable rounding mode (Round Nearest Even or Stochastic Rounding), and custom operators via the deeply embedded GPSIMD engines.

    *   - Collective communication
        - 16 CC-Cores orchestrate collective communication among Trainium3 devices, both within a server and across servers.

Trainium3 performance improvements
-----------------------------------

The following set of tables offer a comparison between Trainium2 and Trainium3 chips.

Compute
"""""""

.. list-table::
    :widths: auto
    :header-rows: 1
    :stub-columns: 1
    :align: left

    *   -
        - Trainium2
        - Trainium3
        - Improvement factor

    *   - MXFP4 (TFLOPS)
        - Not applicable
        - 2517
        - -
    *   - FP8 (Trainium2) / MXFP8 (Trainium3) (TFLOPS)
        - 1299 (FP8)
        - 2517 (MXFP8)
        - 2x
    *   - BF16/FP16/TF32 (TFLOPS)
        - 667
        - 671
        - 1x
    *   - FP32 (TFLOPS)
        - 181
        - 183
        - 1x

.. note::

    Trainium2 supports FP8 in double performance mode. Trainium3 also supports FP8 in double performance mode, and adds the MXFP8 and MXFP4 data types, which run in quad performance mode. The 8-bit row compares the fastest 8-bit format on each chip: FP8 on Trainium2 and MXFP8 on Trainium3. MXFP8 is an OCP (Open Compute Project) microscaling format. It applies a scale factor to each small block of values, which gives better numerical accuracy than standard FP8. For details, see :ref:`NeuronCore-v4 architecture <neuroncores-v4-arch>`.

Memory
""""""

.. list-table::
    :widths: auto
    :header-rows: 1
    :stub-columns: 1
    :align: left

    *   -
        - Trainium2
        - Trainium3
        - Improvement factor

    *   - HBM Capacity (GiB)
        - 96
        - 144
        - 1.5x
    *   - HBM Bandwidth (TB/sec)
        - 2.9
        - 4.9
        - 1.7x
    *   - SBUF Capacity (MiB)
        - 224
        - 256
        - 1.14x

Interconnect
""""""""""""

.. list-table::
    :widths: auto
    :header-rows: 1
    :stub-columns: 1
    :align: left

    *   -
        - Trainium2
        - Trainium3
        - Improvement factor

    *   - Inter-chip Interconnect (GB/sec/chip)
        - 1280
        - 2560
        - 2x

Data movement
"""""""""""""

.. list-table::
    :widths: auto
    :header-rows: 1
    :stub-columns: 1
    :align: left

    *   -
        - Trainium2
        - Trainium3
        - Improvement factor

    *   - DMA Bandwidth (TB/sec)
        - 3.5
        - 4.9
        - 1.4x

Trainium3SR chip
-----------------

Trainium3SR is an SRAM-based AWS chip that is optimized for the decode phase of LLM serving. For the Trainium3SR chip specifications and the Trn3SR UltraServer that uses it, see :ref:`Trn3SR architecture <aws-trn3sr-arch>`.

Additional resources
----------------------

For a detailed description of NeuronCore-v4 hardware engines, instances powered by AWS Trainium3, and Logical NeuronCore configuration, see the following resources:

* :ref:`NeuronCore-v4 architecture <neuroncores-v4-arch>`
* :ref:`Trn3 architecture <aws-trn3-arch>`
* :ref:`Trn3SR architecture <aws-trn3sr-arch>`
* :ref:`NKI documentation <neuron-nki>`
* :ref:`Logical NeuronCore configuration <logical-neuroncore-config>`

