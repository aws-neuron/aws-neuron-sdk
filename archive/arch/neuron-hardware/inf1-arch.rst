.. meta::
   :robots: noindex, nofollow
   :description: Archived architecture overview of the Amazon EC2 Inf1 instance, a retired Neuron platform.
   :keywords: Inf1, Inferentia, EC2 Inf1, archived, retired
   :date-modified: 2026-11-16

.. _aws-inf1-arch:

Amazon EC2 Inf1 Architecture
==============================

.. warning::

   This content is archived and no longer actively maintained. It applies to Inf1
   (NeuronCore-v1), which is a retired platform. For current Neuron hardware, see
   :ref:`Trn2 architecture <aws-trn2-arch>`, :ref:`Trn3 architecture <aws-trn3-arch>`, and
   :ref:`NeuronCore-v4 <neuroncores-v4-arch>`.

On this page, we provide an architectural overview of the Amazon EC2 Inf1
instance and the corresponding :ref:`Inferentia <inferentia-arch>` NeuronChips that power
them (:ref:`Inferentia <inferentia-arch>` chips from here on).

.. contents:: Table of Contents
   :local:
   :depth: 2

.. _inf1-arch:

Inf1 Architecture
-----------------

The EC2 Inf1 instance is powered by 16 :ref:`Inferentia <inferentia-arch>` chips, allowing
customers to choose between four instance sizes:

.. list-table::
    :widths: auto
    :header-rows: 1
    :stub-columns: 1    
    :align: left
    

    *   - Instance size
        - # of Inferentia chips
        - vCPUs
        - Host Memory (GiB)
        - FP16/BF16 TFLOPS
        - INT8 TOPS
        - Device Memory (GiB)
        - Device Memory bandwidth (GiB/sec)
        - NeuronLink-v1 chip-to-chip bandwidth (GiB/sec/chip)
        - EFA bandwidth (Gbps)

    *   - Inf1.xlarge
        - 1
        - 4
        - 8
        - 64
        - 128
        - 8
        - 50
        - N/A
        - up-to 25


    *   - Inf1.2xlarge
        - 1
        - 8
        - 16
        - 64
        - 128
        - 8
        - 50
        - N/A
        - up-to 25

    *   - Inf1.6xlarge
        - 4
        - 24
        - 48
        - 256
        - 512
        - 32
        - 200
        - 32
        - 25

    *   - Inf1.24xlarge
        - 16
        - 96
        - 192
        - 1024
        - 2048
        - 128
        - 800
        - 32
        - 100



Inf1 offers a direct chip-to-chip interconnect called NeuronLink-v1,
which enables co-optimizing latency and throughput via the :ref:`Neuron Core Pipeline <neuroncore-pipeline>` technology. 

.. image:: /images/inf1-server-arch.png

