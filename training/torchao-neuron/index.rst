.. meta::
   :description: TorchAO Neuron. Landing page for MXFP8 training on Trainium with torchao-neuron and TorchTitan Neuron.
   :keywords: TorchAO, torchao-neuron, MXFP8, TorchTitan, TorchNeuron, AWS Neuron, Trainium, low-precision training, quantization
   :date-modified: 2026-11-06
   :content-type-template: _content-types/lvl2-and-below-navigation-page.rst

.. _torchao-neuron-landing:

==========================
TorchAO Neuron
==========================

.. admonition:: Beta Release
   :class: note

   TorchAO Neuron is in beta. It is supported on Trn3 instances.
   We welcome your feedback.


torchao is the PyTorch-native library for low-precision training and
inference. TorchAO Neuron is the Neuron fork of torchao. It adds a fused MXFP8
linear for Trainium that **TorchTitan Neuron** uses for MXFP8 training on top
of **TorchNeuron**, the native PyTorch backend.

This section covers what TorchAO Neuron adds on Trainium, how to install it,
and how to diagnose MXFP8 training problems. The MXFP8 training tutorials live
with the other TorchTitan Neuron tutorials.

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card::
      :link: /training/torchao-neuron/about-torchao-neuron
      :link-type: doc
      :class-card: sd-border-2

      **About TorchAO Neuron**
      :bdg-info:`overview`
      ^^^
      The fused MXFP8 linear, quantization schemes, kernel options, and how
      TorchTitan Neuron uses it.

   .. grid-item-card::
      :link: /training/torchao-neuron/get-started/index
      :link-type: doc
      :class-card: sd-border-2

      **Get started**
      :bdg-primary:`quickstart`
      ^^^
      Install TorchAO Neuron.

   .. grid-item-card::
      :link: /training/torchtitan/tutorials/index
      :link-type: doc
      :class-card: sd-border-2

      **MXFP8 training tutorials**
      :bdg-primary:`tutorial`
      ^^^
      MXFP8 training with TorchTitan Neuron, in the TorchTitan Neuron
      tutorials.

   .. grid-item-card::
      :link: /training/torchao-neuron/troubleshooting
      :link-type: doc
      :class-card: sd-border-2

      **Troubleshooting**
      :bdg-info:`troubleshooting`
      ^^^
      Common errors and symptoms in MXFP8 training runs.

.. toctree::
   :maxdepth: 1
   :hidden:

   About TorchAO Neuron <about-torchao-neuron>
   Get started <get-started/index>
   Troubleshooting <troubleshooting>
