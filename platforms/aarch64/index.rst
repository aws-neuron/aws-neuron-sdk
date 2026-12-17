.. meta::
   :description: Run the AWS Neuron SDK on Trn3 Gen2 (trn3en.24xlarge) instances with an Arm-based (aarch64) host CPU. Overview, platform specification, packages, known limits, and troubleshooting.
   :keywords: AWS Neuron, aarch64, Arm, arm64, Trn3 Gen2, trn3en.24xlarge, Trainium3, Neuron 2.34.1
   :date-modified: 2026-12-17

.. _aarch64-support:

Neuron on aarch64 (Arm) hosts
=============================

Starting with Neuron 2.34.1, the Neuron SDK supports Arm-based (aarch64) host CPUs. The first supported instances are Trn3 Gen2 (``trn3en.24xlarge``). A Trn3 Gen2 instance has two kinds of processors: Trainium3 chips, which run your models; and an AWS Graviton processor, which is the aarch64 host CPU.

The Graviton CPU runs the operating system, your ML framework, the Neuron compiler, and the Neuron driver and runtime, which load compiled models onto the Trainium3 chips and move data between host memory and the chips. All of this host software must be built for the CPU that it runs on, and an x86_64 build does not run on Graviton. For this reason, Neuron provides aarch64 builds of its components.

This section tells you what works on aarch64, which packages to install, and which limits apply in this release.

.. note::
   Support in Neuron 2.34.1 is functional. Neuron components run correctly on aarch64 hosts, but this release does not include aarch64-specific performance optimizations.

.. grid:: 2
   :gutter: 2

   .. grid-item-card::
      :link: aarch64-overview
      :link-type: ref
      :class-card: sd-border-2

      **Overview**
      :bdg-info:`overview`
      ^^^
      Learn what aarch64 support is, what works, and how the aarch64 and x86 releases relate.

   .. grid-item-card::
      :link: setup-aarch64-how-to
      :link-type: ref
      :class-card: sd-border-2

      **Set up Neuron on an aarch64 host**
      :bdg-primary:`how-to`
      ^^^
      Install the Neuron driver, runtime, tools, and a framework on a Trn3 Gen2 instance.

   .. grid-item-card::
      :link: aarch64-platform-spec-ref
      :link-type: ref
      :class-card: sd-border-2

      **Platform specification**
      :bdg-info:`reference`
      ^^^
      Look up the server, UltraServer, operating system, and software versions for Trn3 Gen2.

   .. grid-item-card::
      :link: aarch64-packages-ref
      :link-type: ref
      :class-card: sd-border-2

      **Packages and container images**
      :bdg-info:`reference`
      ^^^
      Find the aarch64 package names, wheel tags, and multi-architecture container image tags.

   .. grid-item-card::
      :link: aarch64-known-limits-ref
      :link-type: ref
      :class-card: sd-border-2

      **Known limits**
      :bdg-info:`reference`
      ^^^
      Read the limits that apply to aarch64 support in this release, with workarounds.

   .. grid-item-card::
      :link: aarch64-tshoot
      :link-type: ref
      :class-card: sd-border-2

      **Troubleshooting**
      :bdg-info:`troubleshooting`
      ^^^
      Diagnose and fix common problems on aarch64 hosts.

   .. grid-item-card::
      :link: neuron_release_notes
      :link-type: ref
      :class-card: sd-border-2

      **Release notes**
      ^^^
      Read what changed in each Neuron release.

.. toctree::
   :maxdepth: 1
   :hidden:

   Overview <aarch64-overview>
   Platform specification <aarch64-platform-spec-ref>
   Packages and container images <aarch64-packages-ref>
   Known limits <aarch64-known-limits-ref>
   Troubleshooting <aarch64-tshoot>
