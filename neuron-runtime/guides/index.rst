.. meta::
   :description: Neuron Runtime how-to guides covering the libnrt developer workflow, async API migration, and runtime configuration on AWS Trainium and Inferentia.
   :date-modified: 2026-11-16
   :keywords: Neuron, Neuron Runtime, libnrt, NRT, async APIs, runtime configuration

.. _neuron-runtime-guides:

=================================
Neuron Runtime How-To Guides
=================================

Task-focused guides for developers working directly with the Neuron Runtime
(``libnrt``). Use these when you are building a custom framework on top of
the runtime, migrating an existing C/C++ application to the explicit async
APIs, or tuning runtime behavior through environment variables. If you are
using Neuron through PyTorch, JAX, or TensorFlow, the framework handles most
of the runtime interaction for you — see the :ref:`neuron_runtime` overview
for where these guides fit in the larger runtime surface area.

.. toctree::
    :maxdepth: 1
    :hidden:

    Developer guide <nrt-developer-guide>
    Migrate to the explicit async APIs <how-to-migrate-async-apis>
    Configuration guide <configuration-guide>
    Enable Secure Mode <secure-mode>

.. grid:: 2
    :gutter: 2

    .. grid-item-card::
        :link: nrt-api-guide
        :link-type: ref
        :class-card: sd-border-2

        **Runtime developer guide**
        :bdg-primary:`how-to`
        ^^^
        Build a C/C++ application against ``libnrt`` directly. Covers the
        runtime architecture, driver and library installation, NEFF loading,
        tensor staging, execution, and the collective communication library
        used for distributed workloads.

    .. grid-item-card::
        :link: nrt-migrate-to-explicit-async
        :link-type: ref
        :class-card: sd-border-2

        **Migrate to the Explicit Async APIs**
        :bdg-primary:`how-to`
        ^^^
        Move a C/C++ application off the legacy
        ``NEURON_RT_ASYNC_EXEC_MAX_INFLIGHT_REQUESTS`` implicit async mode
        and onto the ``nrta_*`` explicit async APIs. Covers scheduling with
        sequence numbers, polling and event-based completion tracking,
        per-request error handling, and queue backpressure.

    .. grid-item-card::
        :link: nrt-configuration
        :link-type: ref
        :class-card: sd-border-2

        **Runtime Configuration Guide**
        :bdg-primary:`how-to`
        ^^^
        Configure the Neuron Runtime through environment variables. Covers
        NeuronCore visibility and allocation, execution timeouts, logging
        verbosity, core dump behavior, and other runtime knobs you set
        before launching your application.

    .. grid-item-card::
        :link: nrt-secure-mode
        :link-type: ref
        :class-card: sd-border-2

        **Enable Neuron Secure Mode**
        :bdg-primary:`how-to`
        ^^^
        Restrict each Neuron device on Trn2 and Trn3 to a reserved region
        of host memory. Covers the ``reserve_mem`` kernel reservation, the
        ``NEURON_RT_SECURE_MODE`` environment variable, disabling Secure
        Mode, and its security limits.

Related topics
--------------

* :ref:`neuron-runtime` — Neuron Runtime overview and landing page
* :ref:`nrt-env-var-reference` — complete reference for all runtime environment variables, grouped by use class
* :ref:`neuron-runtime-explore-home` — deep dives into runtime internals
  (NEFF files, device memory, collectives, core dumps)
* :doc:`/neuron-runtime/api/index` — Neuron Runtime API reference
* :ref:`nrt-troubleshooting` — troubleshooting runtime issues on Inf2 and Trn1
