.. meta::
   :description: Neuron features for Trainium (Trn2, Trn3) and Inferentia2 instances, including data types, logical NeuronCore configuration, the persistent compile cache, batching, and rounding modes.
   :keywords: Neuron features, data types, LNC, persistent cache, batching, rounding modes, Trn2, Trn3, AWS Neuron
   :date-modified: 2026-11-16

.. _neuron-features-index:

Neuron Features
===============

Neuron features provide insights into Neuron capabilities that enable high-performance and improve usability of developing and deploying deep learning acceleration on Trainium (Trn2, Trn3, and Trn1) and Inferentia2 instances.

.. note::

   NeuronCore Pipeline was an Inf1-only feature. It is retired, and its documentation is archived. See :ref:`archive-inf1-architecture`.

.. grid:: 2
      :gutter: 2

      .. grid-item-card:: Data types
            :link: data-types
            :link-type: doc
            :class-body: sphinx-design-class-title-small

            Supported numerical data types including FP32, FP16, BF16, and INT8 for efficient model execution.

      .. grid-item-card:: Logical NeuronCore configuration
            :link: logical-neuroncore-config
            :link-type: doc
            :class-body: sphinx-design-class-title-small

            Configuration options for grouping and managing NeuronCores as logical units for workload distribution.

      .. grid-item-card:: Neuron persistent cache
            :link: neuron-caching
            :link-type: doc
            :class-body: sphinx-design-class-title-small

            Persistent caching system for compiled models to reduce compilation time across sessions.

      .. grid-item-card:: NeuronCore batching
            :link: neuroncore-batching
            :link-type: doc
            :class-body: sphinx-design-class-title-small

            Batching strategies to maximize throughput by processing multiple inputs simultaneously on NeuronCores.

      .. grid-item-card:: Rounding modes
            :link: rounding-modes
            :link-type: doc
            :class-body: sphinx-design-class-title-small

            Configurable numerical rounding modes for controlling precision and accuracy in computations. 

.. toctree::
    :maxdepth: 1
    :hidden:

    Data types <data-types>
    Logical NeuronCore configuration <logical-neuroncore-config>
    Neuron persistent cache <neuron-caching>
    NeuronCore batching <neuroncore-batching>
    Rounding modes <rounding-modes>



    
