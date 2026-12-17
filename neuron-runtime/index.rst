.. meta::
   :description: The AWS Neuron Runtime loads and runs compiled NEFF models on Inferentia and Trainium NeuronCores. Find runtime guides, configuration, API reference, and collectives documentation.
   :date-modified: 2026-10-13

.. _neuron_runtime:

NeuronX Runtime
================

The NeuronX Runtime is a high-performance execution engine that enables deep learning models to run on AWS Inferentia and Trainium accelerators. It consists of a kernel driver and C/C++ libraries that provide low-level APIs for accessing Neuron devices, managing model execution, and coordinating collective communications across NeuronCores.

The Neuron Runtime serves as the foundation for all ML framework integrations (TensorFlow, PyTorch, JAX, and Apache MXNet), loading compiled models in Neuron Executable File Format (NEFF) and orchestrating their execution on Neuron hardware. It is optimized for high-throughput and low-latency inference and training workloads, with features including:

* **Efficient model execution**: Loads and executes NEFF files on NeuronCores with optimized memory management
* **Multi-model support**: Manages multiple models across multiple NeuronCores with flexible allocation strategies
* **Collective communications**: Provides high-performance collective operations for distributed training and inference
* **Device management**: Handles NeuronCore allocation, device discovery, and resource management
* **Debugging support**: Offers core dump generation, debug streams, and detailed logging for troubleshooting
* **Configuration flexibility**: Extensive environment variables for fine-tuning runtime behavior

The Neuron Runtime is typically used transparently through ML framework plugins, but also provides direct C/C++ APIs for developers building custom frameworks or requiring low-level device control. 

.. toctree::
    :maxdepth: 2
    :hidden:

    Overview </neuron-runtime/about/index>
    Deep Dives </neuron-runtime/explore/index>
    How-To Guides </neuron-runtime/guides/index>
    API Reference </neuron-runtime/api/index>
    nrtpy (Neuron Runtime Python) </neuron-runtime/nrtpy/index>
    NRT Debug Stream </neuron-runtime/api/debug-stream-api>
    Compatibility </neuron-runtime/compatibility>
    Troubleshooting on Inf2 and Trn1 </neuron-runtime/nrt-troubleshoot>
    Release Notes </release-notes/components/runtime>
    FAQ </neuron-runtime/faq>

Get Started
------------

.. grid:: 2
    :gutter: 2

    .. grid-item-card::
        :link: neuron-runtime-about
        :link-type: ref
        :class-card: sd-border-2

        **About the NeuronX Runtime**
        ^^^
        Learn about the AWS Neuron Runtime, its features, and capabilities for accessing Inferentia and Trainium Neuron devices.

    .. grid-item-card::
        :link: runtime-core-dump-quickstart
        :link-type: ref
        :class-card: sd-border-2

        **Quickstart: Generating a core dump**
        :bdg-primary:`quickstart`
        ^^^
        Generate your first Neuron runtime core dump in about 15 minutes, using a NKI kernel that faults on purpose.

How-to guides
-------------

.. grid:: 2
    :gutter: 2

    .. grid-item-card::
        :link: nrt-api-guide
        :link-type: ref
        :class-card: sd-border-2

        **Runtime developer guide**
        :bdg-primary:`how-to`
        ^^^
        Build a C/C++ application against ``libnrt`` directly. Covers runtime architecture, driver and library installation, NEFF loading, tensor staging, execution, and the collective communication library.

    .. grid-item-card::
        :link: nrt-migrate-to-explicit-async
        :link-type: ref
        :class-card: sd-border-2

        **Migrate to the explicit async APIs**
        :bdg-primary:`how-to`
        ^^^
        Move a C/C++ application off the legacy ``NEURON_RT_ASYNC_EXEC_MAX_INFLIGHT_REQUESTS`` implicit async mode and onto the ``nrta_*`` explicit async APIs for fine-grained scheduling and completion tracking.

    .. grid-item-card::
        :link: nrt-configuration
        :link-type: ref
        :class-card: sd-border-2

        **Runtime configuration guide**
        :bdg-primary:`how-to`
        ^^^
        Configure the Neuron Runtime through environment variables. Covers NeuronCore visibility and allocation, execution timeouts, logging verbosity, and other runtime knobs.

    .. grid-item-card::
        :link: neuron-runtime-guides
        :link-type: ref
        :class-card: sd-border-2

        **All how-to guides**
        ^^^
        Browse the full set of Neuron Runtime how-to guides for developers working directly with ``libnrt``.

Reference
------------

.. grid:: 2
    :gutter: 2

    .. grid-item-card::
        :link: /neuron-runtime/api/index
        :link-type: doc
        :class-card: sd-border-2

        **Runtime API Reference Documentation**
        ^^^
        Documentation of the APIs in the public headers for the Neuron Runtime.

    .. grid-item-card::
        :link: nrt-env-var-reference
        :link-type: ref
        :class-card: sd-border-2

        **Environment variable reference**
        :bdg-info:`reference`
        ^^^
        Complete, categorized reference for the runtime environment variables that configure core allocation, collectives, memory, logging, profiling, and debugging.

    .. grid-item-card::
        :link: nrt-troubleshooting
        :link-type: ref
        :class-card: sd-border-2

        **Troubleshooting on Inf2 and Trn1**
        :bdg-info:`troubleshooting`
        ^^^
        Solutions for common issues encountered when using the Neuron Runtime on Inferentia and Trainium instances.

    .. grid-item-card::
        :link: neuron-runtime-faq
        :link-type: ref
        :class-card: sd-border-2

        **Frequently Asked Questions**
        :bdg-info:`troubleshooting`
        ^^^
        Answers to common questions about the Neuron Runtime, including compatibility, configuration, and usage.

Learn More
------------

.. grid:: 1
    :gutter: 2

    .. grid-item-card::
        :link: neuron-runtime-explore-home
        :link-type: ref
        :class-card: sd-border-2

        **Explore the Neuron Runtime**
        ^^^
        Deep dives into the Neuron Runtime, including NEFF files, compute-communication overlap, device memory, and core dumps.

Collectives
------------

.. grid:: 1
    :gutter: 2

    .. grid-item-card::
        :link: /neuron-runtime/about/collectives
        :link-type: doc
        :class-card: sd-border-2

        **About Collectives**
        :bdg-info:`overview`
        ^^^
        Learn about Neuron Runtime collectives.

.. grid:: 2
    :gutter: 2

    .. grid-item-card::
        :link: /neuron-runtime/explore/internode-collective-comm
        :link-type: doc
        :class-card: sd-border-2

        **Deep Dive: Inter-node Collective Communication**
        :bdg-info:`deep dive`
        ^^^
        Explore and understand techniques for communication across nodes in the Neuron Runtime.

    .. grid-item-card::
        :link: /neuron-runtime/explore/intranode-collective-comm
        :link-type: doc
        :class-card: sd-border-2

        **Deep dive: Intra-node Collective Communication**
        :bdg-info:`deep dive`
        ^^^
        Explore and understand techniques for communication within nodes in the Neuron Runtime.

Release Notes
--------------

.. grid:: 1
    :gutter: 2

    .. grid-item-card::
        :link: /release-notes/components/runtime
        :link-type: doc
        :class-card: sd-border-2

        **Runtime Release Notes**
        ^^^
        Latest updates, improvements, and bug fixes for the Neuron Runtime library, driver, and collectives.

