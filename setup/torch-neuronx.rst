.. _setup-torch-neuronx:

.. meta::
   :description: Install PyTorch NeuronX (torch-neuronx) on AWS Trainium and Inferentia instances using DLAMI, DLC, or manual pip installation
   :keywords: pytorch, neuron, torch-neuronx, installation, setup, trainium, inferentia, trn1, trn2, trn3, inf2, DLAMI, pip
   :date-modified: 2026-03-30

PyTorch Neuron (``torch-neuronx``) Setup 
========================================

Install PyTorch with Neuron support for training and inference on Inf2, Trn1, Trn2, and Trn3 instances. Choose from a pre-configured DLAMI, a Docker container, or a manual pip installation.

For the full setup guide with all options, see :doc:`Install PyTorch for Neuron </setup/pytorch/index>`.

.. grid:: 1
   :gutter: 3

   .. grid-item-card::
      :link: /setup/pytorch/dlami
      :link-type: doc
      :class-card: sd-border-2

      **🚀 DLAMI Installation**
      :bdg-primary:`how-to`
      ^^^
      Pre-configured environment with all dependencies. Recommended for most users.

   .. grid-item-card::
      :link: /setup/multiframework-dlami
      :link-type: doc
      :class-card: sd-border-2

      **🚀 Multi-Framework DLAMI**
      :bdg-primary:`quickstart`
      ^^^
      Pre-configured AMI with PyTorch, JAX, and vLLM virtual environments ready to use.

   .. grid-item-card::
      :link: /setup/pytorch/dlc
      :link-type: doc
      :class-card: sd-border-2

      **� Deep Learning Container**
      :bdg-primary:`how-to`
      ^^^
      Pre-configured Docker images from AWS ECR for containerized deployments.

   .. grid-item-card::
      :link: /setup/pytorch/manual
      :link-type: doc
      :class-card: sd-border-2

      **🔧 Manual Installation**
      :bdg-primary:`how-to`
      ^^^
      Install on bare OS AMIs or existing systems with full control over dependencies.
