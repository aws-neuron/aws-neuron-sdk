.. meta::
   :description: JAX support on AWS Neuron SDK - JAX NeuronX for training and inference on Trn1, Trn2, and Inf2 instances with native JAX device integration.
   :keywords: JAX, jax-neuronx, libneuronxla, AWS Neuron, Trainium, Inferentia, PJRT, machine learning
   :date-modified: 01/22/2026

.. _jax-neuron-main:

JAX Support on Neuron
=====================

JAX running on Neuron unlocks high-performance and cost-effective deep learning acceleration on AWS Trainium-based and AWS Inferentia-based Amazon EC2 instances.

The JAX NeuronX plugin is a set of modularized JAX plugin packages that integrate AWS Trainium and Inferentia machine learning accelerators into JAX as pluggable devices using the PJRT (Plugin Runtime) mechanism. This enables native JAX device support for Neuron accelerators with minimal code changes.

JAX NeuronX includes the following key components:

* **libneuronxla**: Neuron's integration into JAX's runtime PJRT, built using the PJRT C-API plugin mechanism. Installing this package enables using Trainium and Inferentia natively as JAX devices.
* **jax-neuronx**: A package containing Neuron-specific JAX features, such as the Neuron NKI JAX interface. It also serves as a meta-package for providing a tested combination of ``jax-neuronx``, ``jax``, ``jaxlib``, ``libneuronxla``, and ``neuronx-cc`` packages.

Key capabilities of JAX NeuronX include:

* **Native JAX device integration**: Seamless integration with JAX through the PJRT C-API plugin mechanism
* **Flexible installation**: Choose between a production-ready meta-package or custom package combinations
* **NKI support**: Access to Neuron Kernel Interface (NKI) through the JAX interface for custom kernel development
* **Broad compatibility**: Support for multiple JAX and jaxlib versions through the PJRT C-API mechanism
* **Training and inference**: Full support for both training and inference workloads on Trainium and Inferentia instances

Get Started
------------

.. grid:: 2
    :gutter: 2

    .. grid-item-card::
        :link: jax-setup
        :link-type: ref
        :class-card: sd-border-2

        **Setup Guide**
        ^^^
        Install JAX NeuronX on Trn1, Trn2, and Inf2 instances using a DLAMI, Deep Learning Container, or a manual pip install.

    .. grid-item-card::
        :link: /nki/index
        :link-type: doc
        :class-card: sd-border-2

        **Neuron Kernel Interface (NKI)**
        ^^^
        Learn about NKI for custom kernel development with JAX.

.. admonition:: Beta Release
   :class: note

   JAX NeuronX is currently in beta. Some JAX functionality may not be fully supported. We welcome your feedback and contributions.

.. toctree::
   :maxdepth: 1
   :hidden:

   /setup/jax/jax-neuronx-known-issues
   /jax/api-reference-guide/index
   Release Notes </release-notes/components/jax>

Reference
----------

.. grid:: 2
    :gutter: 2

    .. grid-item-card::
        :link: jax-neuronx-api-reference-guide
        :link-type: ref
        :class-card: sd-border-2

        **API Reference Guide**
        ^^^
        Comprehensive API reference for JAX NeuronX features and environment variables.

    .. grid-item-card::
        :link: /setup/jax/jax-neuronx-known-issues
        :link-type: doc
        :class-card: sd-border-2

        **Known Issues**
        :bdg-info:`troubleshooting`
        ^^^
        Review known issues and limitations in the current JAX NeuronX release.

Release Notes
--------------

.. grid:: 2
    :gutter: 2

    .. grid-item-card::
        :link: /release-notes/components/jax
        :link-type: doc
        :class-card: sd-border-2

        **JAX NeuronX Component Release Notes**
        ^^^
        Review the JAX NeuronX release notes for all versions of the Neuron SDK.
