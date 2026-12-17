.. meta::
   :description: Overview of AWS Neuron SDK support for Arm-based (aarch64) host CPUs on Trn3 Gen2 (trn3en.24xlarge) instances, starting with Neuron 2.34.1.
   :keywords: AWS Neuron, aarch64, Arm, AWS Graviton, Trn3 Gen2, trn3en.24xlarge, Trainium3, functional support
   :date-modified: 2026-12-17

.. _aarch64-overview:

What is Neuron support for aarch64 hosts?
=========================================

This topic describes Neuron SDK support for Arm-based (aarch64) host CPUs, and how it applies to Trn3 Gen2 instances. Neuron 2.34.1 is the first release that supports an aarch64 host. Training and inference workloads run on the Trainium3 chips, and the Neuron software on the host runs on the aarch64 CPU.

Applies to
----------

- Trn3 Gen2 instances (``trn3en.24xlarge``) and Trn3 Gen2 UltraServers
- Training and inference workloads
- Neuron 2.34.1 and later

Why aarch64 support exists
--------------------------

A Trn3 Gen2 server has two kinds of processors. The Trainium3 chips are the accelerators that run your models. An AWS Graviton processor is the host CPU, which runs the operating system and the Neuron software on the host. AWS Graviton processors use the Arm (aarch64) architecture.

Software that runs on the host, such as the Neuron driver, runtime, compiler, and framework plugins, must be built for the host CPU architecture. An x86_64 binary does not run on an aarch64 CPU. For this reason, Neuron provides aarch64 builds of its components.

What works in this release
--------------------------

Neuron 2.34.1 provides functional support on aarch64 hosts:

- The Neuron components run correctly on Trn3 Gen2 instances.
- Collective communication operations are functional, but they do not use optimized algorithms yet.
- Neuron 2.34.1 does not have a performance target for aarch64.

Some limits apply. See :ref:`aarch64-known-limits-ref`.

How the aarch64 and x86_64 releases relate
------------------------------------------

The aarch64 and x86_64 builds of a Neuron release come from the same source code. Each package is published once for each architecture:

- Python wheels use the ``linux_aarch64`` platform tag. ``pip`` installs the wheel that matches the host.
- Debian packages use the ``arm64`` architecture suffix.
- Container images use one release tag for both architectures. The container runtime pulls the image that matches the host.

For package names and tags, see :ref:`aarch64-packages-ref`.

Related concepts
----------------

- :ref:`Trn3 architecture <aws-trn3-arch>` - Trn3 Gen1 and Gen2 UltraServer topology and specifications.
- :ref:`aarch64-platform-spec-ref` - Supported configurations for Trn3 Gen2.

Further reading
---------------

- :ref:`setup-aarch64-how-to` - Install Neuron on an aarch64 host.
- :ref:`aarch64-known-limits-ref` - Limits in this release.
