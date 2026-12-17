.. _neuron_hw_glossary:

Neuron Glossary
===============

.. contents:: Table of contents
   :local:
   :depth: 2


Terms
-----

Neuron Devices (Accelerated Machine Learning chips)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :widths: auto
   :header-rows: 1
   :align: left
      

   * - Term
     - Description

   * - .. glossary::
          Inferentia
     - AWS first generation accelerated machine learning chip supporting inference only

   * - .. glossary::
          Trainium/Inferentia2
     - AWS second generation accelerated machine learning chip supporting training and inference

   * - .. glossary::
          Trainium2
     - AWS third generation accelerated machine learning chip supporting training and inference

   * - .. glossary::
          Trainium3
     - AWS fourth generation accelerated machine learning chip supporting training and inference

   * - .. glossary::
          Neuron Device
     - Accelerated machine learning chip (e.g. Inferentia or Trainium)

Neuron powered Instances
^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :widths: auto
   :header-rows: 1
   :align: left
      

   * - Term
     - Description


   * - .. glossary::
          Inf1
     - Inferentia powered accelerated compute EC2 instance

   * - .. glossary::
          Trn1
     - Trainium powered accelerated compute EC2 instance

   * - .. glossary::
          Inf2
     - Inferentia2 powered accelerated compute EC2 instance

   * - .. glossary::
          Trn2
     - Trainium2 powered accelerated compute EC2 instance

   * - .. glossary::
          Trn3
     - Trainium3 powered accelerated compute EC2 instance

   * - .. glossary::
          Trn3 Gen2
     - The Trn3 UltraServer configuration that has 36 servers with 4 Trainium3 chips each, for a total of 144 Trainium3 chips. Trn3 Gen2 instances (``trn3en.24xlarge``) have an Arm-based (aarch64) host CPU. See :ref:`Trn3 architecture <aws-trn3-arch>`.

   * - .. glossary::
          AWS Graviton
     - AWS-designed processors that use the Arm (aarch64) architecture. See `AWS Graviton processors <https://aws.amazon.com/ec2/graviton/>`_.


NeuronCore terms
^^^^^^^^^^^^^^^^


.. list-table::
   :widths: auto
   :header-rows: 1
   :align: left
      

   * - Term
     - Description


   * - .. glossary::
          NeuronCore
     - The machine learning compute cores within Inferentia/Trainium

   * - .. glossary::
          NeuronCore-v1
     - Neuron Core within Inferentia

   * - .. glossary::
          NeuronCore-v2
     - Neuron Core within Trainium1/Inferentia2

   * - .. glossary::
          NeuronCore-v3
     - Neuron Core within Trainium2

   * - .. glossary::
          NeuronCore-v4
     - Neuron Core within Trainium3

   * - .. glossary::
          Tensor Engine
     - 2D systolic array (within the NeuronCore), used for matrix computations

   * - .. glossary::
          Scalar Engine
     - A scalar-engine within each NeuronCore, which can accelerate element-wise operations (e.g. GELU, ReLU, reciprocal, etc)

   * - .. glossary::
          Vector Engine
     - A vector-engine with each NeuronCore, which can accelerate spatial operations (e.g. layerNorm, TopK, pooling, etc)

   * - .. glossary::
          GPSIMD Engine
     - Embedded General Purpose SIMD cores, within each NeuronCore, to accelerate custom-operators

   * - .. glossary::
          Sync Engine
     - The SP engine, which is integrated inside NeuronCore. Used for synchronization and DMA triggering.

   * - .. glossary::
          Collective Communication Engine
     - Dedicated engine for collective communication, allows for overlapping computation and communication

   * - .. glossary::
          High Bandwidth Memory
     - `High Bandwidth Memory <https://en.wikipedia.org/wiki/High_Bandwidth_Memory>`_, used as device memory for NeuronCore-v2 and beyond.
   
   * - .. glossary::
          State Buffer
     - The main software-managed on-chip memory in NeuronCore-v1 and beyond.

   * - .. glossary::
          Partial Sum Buffer
     - A second software-managed on-chip memory in NeuronCore-v1 and beyond, with near-memory accumulation support for TensorE output data.
    
   * - .. glossary::
          NeuronLink
     - Interconnect between NeuronCores

   * - .. glossary::
          NeuronLink-v1
     - Interconnect between NeuronCores in Inferentia device

   * - .. glossary::
          NeuronLink-v2
     - Interconnect between NeuronCores in Trainium1/Inferentia2 device

   * - .. glossary::
          NeuronLink-v3
     - Interconnect between NeuronCores in Trainium2 device

   * - .. glossary::
          NeuronLink-v4
     - Interconnect between NeuronCores in Trainium3 device

Neuron SDK terms
^^^^^^^^^^^^^^^^


.. list-table::
   :widths: auto
   :header-rows: 1
   :align: left
      

   * - Term
     - Description


   * - .. glossary::
          Neuron Kernel Interface
     - A bare-metal language and compiler for directly programming Neuron devices available on AWS Trainium/Inferentia2 and beyond devices.


Abbreviations
-------------

.. list-table::
   :widths: auto
   :header-rows: 1
   :align: left
      

   * - Abbreviation
     - Description

   * - .. glossary::
          NxD Core
     - NeuronX Distributed Core Library (maintenance mode)

   * - .. glossary::
          NxD Training
     - NeuronX Distributed Training Library (maintenance mode)

   * - .. glossary::
          NxD Inference
     - NeuronX Distributed Inference Library (maintenance mode)

   * - .. glossary::
          NC
     - Neuron Core

   * - NeuronCore
     - Neuron Core

   * - .. glossary::
          ND
     - Neuron Device

   * - .. glossary::
          NeuronDevice
     - Neuron Device

   * - .. glossary::
          TensorE
     - Tensor Engine

   * - .. glossary::
          ScalarE
     - Scalar Engine

   * - .. glossary::
          VectorE
     - Vector Engine

   * - .. glossary::
          GpSimdE
     - GpSimd Engine

   * - .. glossary::
          CCE
     - Collective Communication Engine

   * - .. glossary::
          HBM
     - High Bandwidth Memory

   * - .. glossary::
          SBUF
     - State Buffer 

   * - .. glossary::
          PSUM
     - Partial Sum Buffer

   * - .. glossary::
          FP32
     - Float32

   * - .. glossary::
          TF32
     - TensorFloat32

   * - .. glossary::
          FP16
     - Float16

   * - .. glossary::
          BF16
     - Bfloat16

   * - .. glossary::
          cFP8
     - Configurable Float8

   * - .. glossary::
          RNE
     - Round Nearest Even

   * - .. glossary::
          SR
     - Stochastic Rounding

   * - .. glossary::
          NKI
     - Neuron Kernel Interface

   * - .. glossary::
          CustomOps
     - Custom Operators

   * - .. glossary::
          RT
     - Neuron Runtime

   * - .. glossary::
          DP
     - Data Parallel

   * - .. glossary::
          DPr
     - Data Parallel degree

   * - .. glossary::
          TP
     - Tensor Parallel

   * - .. glossary::
          TPr
     - Tensor Parallel degree

   * - .. glossary::
          PP
     - Pipeline Parallel

   * - .. glossary::
          PPr
     - Pipeline Parallel degree
