.. meta::
   :description: Example Dockerfiles for building Neuron containers for inference and training workloads on Trainium and Inferentia.
   :keywords: Dockerfile, Neuron, Docker, containers, inference, training, examples, Trainium, Inferentia
   :date-modified: 12/09/2026

.. _deploy-docker-examples:

Docker examples
================

This section provides example Dockerfiles and supporting code for building Neuron containers. Use these as starting points for your own container builds, or reference them when customizing a Deep Learning Container.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card::
      :link: /deploy/docker-examples/inference/Dockerfile-libmode
      :link-type: doc
      :class-card: sd-border-2

      **Inference Dockerfiles**
      :bdg-primary:`how-to`
      ^^^
      Dockerfiles for building inference containers, including an application container Dockerfile and TorchServe examples.

   .. grid-item-card::
      :link: /deploy/docker-examples/training/Dockerfile-trainium-dlc
      :link-type: doc
      :class-card: sd-border-2

      **Training Dockerfiles**
      :bdg-primary:`how-to`
      ^^^
      Dockerfiles for building training containers on Trainium, including a complete MLP training example.

   .. grid-item-card::
      :class-card: sd-border-2

      **Device plugin Dockerfile**
      ^^^
      The ``Dockerfile.device-plugin`` in this directory shows how to build the Neuron device plugin container for Kubernetes.

Related resources
-----------------

- :doc:`/deploy/environments/docker-setup` — Set up Docker on EC2 for Neuron
- :doc:`/deploy/environments/customize-dlc` — Customize a pre-built Deep Learning Container
- :doc:`/deploy/environments/dlc-images` — Find pre-built DLC images in ECR

.. toctree::
   :maxdepth: 1
   :hidden:

   Libmode Dockerfile </deploy/docker-examples/inference/Dockerfile-libmode>
   TorchServe Config </deploy/docker-examples/inference/config-properties>
   Libmode Entrypoint </deploy/docker-examples/inference/dockerd-libmode-entrypoint>
   TorchServe Neuron </deploy/docker-examples/inference/torchserve-neuron>
   Training DLC Dockerfile </deploy/docker-examples/training/Dockerfile-trainium-dlc>
   MLP Training Example </deploy/docker-examples/training/mlp>
