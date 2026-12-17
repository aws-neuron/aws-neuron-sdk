.. _neuron-runtime-about:

.. meta::
   :description: Learn about the AWS NeuronX Runtime, its features, and capabilities.
   :date-modified: 2026-10-14

About the NeuronX Runtime
==========================

This section provides information about the AWS Neuron Runtime, its features, and capabilities. Learn about core dumps, debugging techniques, and other important aspects of the Neuron Runtime.

What is the NeuronX Runtime?
--------------------------------

The NeuronX Runtime consists of a kernel driver and C/C++ libraries which provides APIs to access Inferentia and Trainium Neuron devices. The Neuron ML frameworks plugins for TensorFlow, PyTorch and Apache MXNet use the Neuron runtime to load and run models on the NeuronCores. Neuron runtime loads compiled deep learning models, also referred to as Neuron Executable File Format (NEFF) to the Neuron devices and is optimized for high-throughput and low-latency.

What are Neuron Collectives?
-----------------------------

Neuron Collectives are distributed communication primitives that coordinate data exchange among multiple NeuronCores in distributed machine learning workloads. Each rank represents a physical or logical NeuronCore that participates in collective operations such as AllGather, AllReduce, ReduceScatter, and AllToAll.

These operations enable efficient gradient aggregation during distributed training and parameter sharing during distributed inference. Collectives operate at two levels: intra-node communication uses high-bandwidth NeuronLink interconnects between chips within a node, while inter-node communication leverages EFA (Elastic Fabric Adapter) networks to coordinate across multiple physical nodes. The runtime automatically selects optimal algorithms based on message size, cluster topology, and latency requirements.

Neuron Runtime Collectives
---------------------------

.. grid:: 1
   :gutter: 2

   .. grid-item-card::
      :link: collectives
      :link-type: doc
      :class-card: sd-border-2

      **About Neuron Runtime Collectives**
      :bdg-info:`overview`
      ^^^
      Learn about "Collectives", distributed communication primitives that enable efficient data exchange between NeuronCores.
   


Neuron Runtime core dumps
--------------------------

.. grid:: 1
   :gutter: 2

   .. grid-item-card::
      :link: runtime-core-dump-quickstart
      :link-type: ref
      :class-card: sd-border-2

      **Quickstart: Generating a Neuron runtime core dump**
      :bdg-primary:`quickstart`
      ^^^
      Generate your first core dump by running a NKI kernel that faults, then find the dump on disk. To interpret the contents, see the :ref:`core dump deep dive <runtime-core-dump-deep-dive>`.

.. toctree::
   :maxdepth: 1
   :hidden:

   Quickstart: Generating a core dump <core-dump>
