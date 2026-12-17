.. meta::
   :description: Tutorials for deploying AWS Neuron workloads in containers with Docker and Kubernetes, including environment setup, container builds, and OCI hooks.
   :keywords: Neuron containers, Docker, tutorials, OCI hook, container build, Trainium, Inferentia, deployment
   :date-modified: 04/20/2026

.. _deploy-tutorials:

Container tutorials
====================

Step-by-step tutorials for building and running Neuron containers. These guides cover Docker environment setup, container builds, OCI hook configuration, and framework-specific inference and training examples.

General container tutorials
----------------------------

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card::
      :link: /deploy/tutorials/docker-env-setup
      :link-type: doc
      :class-card: sd-border-2

      **Docker environment setup**
      :bdg-primary:`tutorial`
      ^^^
      Configure Docker on Amazon Linux 2023 to expose Inferentia and Trainium devices to containers.

   .. grid-item-card::
      :link: /deploy/tutorials/build-run-container
      :link-type: doc
      :class-card: sd-border-2

      **Build and run Neuron containers**
      :bdg-primary:`tutorial`
      ^^^
      Build Docker images with Neuron support and run containerized applications on Trn1 and Trn2 instances.

   .. grid-item-card::
      :link: /deploy/tutorials/oci-hook
      :link-type: doc
      :class-card: sd-border-2

      **Docker Neuron OCI hook setup**
      :bdg-primary:`tutorial`
      ^^^
      Install and configure the Neuron OCI hook to expose all Neuron devices to containers using an environment variable.

Training tutorials
-------------------

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card::
      :link: /deploy/tutorials/training/tutorial-training
      :link-type: doc
      :class-card: sd-border-2

      **Training container tutorial**
      :bdg-primary:`tutorial`
      ^^^
      Run training in a Neuron container with a pre-built DLC image on Trainium.

   .. grid-item-card::
      :link: /deploy/eks/training
      :link-type: doc
      :class-card: sd-border-2

      **Deploy MLP training on Kubernetes**
      :bdg-primary:`how-to`
      ^^^
      Deploy an MLP training job on an EKS cluster with Trainium.

.. toctree::
   :maxdepth: 1
   :hidden:

   Docker Environment Setup </deploy/tutorials/docker-env-setup>
   Build and Run Containers </deploy/tutorials/build-run-container>
   OCI Hook Setup </deploy/tutorials/oci-hook>
   Training Tutorials </deploy/tutorials/training/index>
