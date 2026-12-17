.. meta::
   :description: Architecture of the AWS Trn3SR UltraServer and the SRAM-based Trainium3SR chip for LLM decode, including the compute tray, all-to-all NeuronSwitch connectivity, chip specifications, and UltraServer specifications for AWS Neuron.
   :keywords: Trn3SR, Trainium3SR, UltraServer, SRAM, decode, KV cache, NeuronSwitch-v1, AWS Neuron, architecture
   :date-modified: 2026-12-15

.. _aws-trn3sr-arch:

################################
Amazon EC2 Trn3SR Architecture
################################

The Trn3SR UltraServer is a Trainium3-based instance optimized for large language model (LLM) decode. A Trn3SR UltraServer contains 128 Trainium3SR chips, which use an SRAM-based chip architecture tailored for memory-bandwidth-bound LLM decode workloads. Trn3SR UltraServers have more than 50 times the memory bandwidth of Trn3 UltraServers.

Trn3SR is built on the proven Trn3 system design. It reuses the Trn3 rack, including the host CPUs, power delivery, backplane, and air cooling technologies. This reuse lets AWS roll out Trn3SR quickly, in large volumes, around the world.

==================
Trn3SR UltraServer
==================

For cost-effective LLM serving, Trn3SR is paired with Trn3, which runs the prefill phase.

The following diagram shows one Trn3SR compute tray and the logical layout of a Trn3SR UltraServer.

.. image:: /images/architecture/trn3/trn3sr-rack.svg
    :align: center
    :alt: Trn3SR compute tray and UltraServer. The tray has eight Trainium3SR chips, each linked to every other chip in a mesh, a shared DRAM pool, and a Nitro v7 EFA interface. The UltraServer has two servers of eight compute trays each, two host CPUs, and four NeuronSwitch-v1 trays that connect the compute trays with scale-up links.

Compute tray
------------

Each Trn3SR compute tray contains the following components:

* **Eight Trainium3SR chips.** The chips in a tray connect to each other in a mesh with high-bandwidth, low-latency links. Together, the chips in a tray have 32 GiB of SRAM.
* **Shared DRAM pool.** The chips access the pool with direct memory access (DMA). Prefill servers, such as Trn3, can send the KV cache for the next batch of user requests directly into this pool. The Trainium3SR chips prefetch the KV cache for the next user from the DRAM pool into SRAM. Prefetch hides the overhead of switching from one user to the next.
* **Nitro v7 EFA.** The tray uses EFA to exchange data over the network, such as KV cache from prefill servers and model activations across pipeline-parallel stages.

UltraServer
-----------

A Trn3SR UltraServer has two servers with eight compute trays each, and four NeuronSwitch-v1 trays. The NeuronSwitch fabric connects all of the compute trays in the UltraServer all-to-all. UltraServers connect to each other over EFA. Each compute tray has 1.6 Tb/sec of EFA networking bandwidth in each direction.

.. _trainium3sr-arch:

=================
Trainium3SR chip
=================

Trainium3SR is a purpose-built AI chip from AWS that is optimized for the decode phase of LLM serving. A Trainium3SR chip has 4 GiB of on-chip SRAM as its primary device memory. The chip keeps model weights and KV cache in SRAM, which gives it much more memory bandwidth than a chip that uses HBM.

For the HBM-based Trainium3 chip, see :ref:`Trainium3 architecture <trainium3-arch>`.

.. list-table::
    :widths: auto
    :header-rows: 0
    :stub-columns: 1
    :align: left

    *   - Compute
        - 1.4 PFLOPS (MXFP8/MXFP4)
    *   - On-chip SRAM
        - 4 GiB, with 320 TB/sec of bandwidth
    *   - Data types
        - BF16, FP8, MXFP8, MXFP4, NVFP4, NVINT4
    *   - Host interface
        - PCIe Gen6 x8

Trainium3 and Trainium3SR comparison
------------------------------------

.. list-table::
    :widths: auto
    :header-rows: 1
    :stub-columns: 1
    :align: left

    *   -
        - Trainium3
        - Trainium3SR
    *   - Recommended workloads
        - Training, prefill, and decode
        - Decode
    *   - Device memory
        - 144 GiB HBM
        - 4 GiB on-chip SRAM
    *   - Device memory bandwidth (TB/sec)
        - 4.9
        - 320
    *   - Peak compute
        - 2,517 MXFP8/MXFP4 TFLOPS
        - 1,400 MXFP8/MXFP4 TFLOPS

====================================
Trn3SR UltraServer specifications
====================================

The following table shows the specifications of a Trn3SR UltraServer.

.. list-table::
   :header-rows: 2
   :stub-columns: 1
   :widths: 30 20

   * -
     - Trn3SR UltraServer
   * - Configuration
     -
   * - # of Trainium3SR chips
     - 128
   * - # of servers
     - 2
   * - Trainium3SR chips per server
     - 64
   * - Host CPU
     - Intel® Xeon® 6
   * - MXFP8/MXFP4 PFLOPS
     - 180
   * - On-chip SRAM (GiB)
     - 512
   * - SRAM bandwidth (PB/sec)
     - 41
   * - EFA bandwidth, per direction (Tbps)
     - 25.6

====================
Related resources
====================

* :ref:`Trn3 architecture <aws-trn3-arch>` - Trn3 Gen1 and Gen2 UltraServers.
* :ref:`Trainium3 architecture <trainium3-arch>` - The HBM-based Trainium3 chip.
