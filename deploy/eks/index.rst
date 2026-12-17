.. meta::
   :description: Deploy Neuron workloads on Amazon EKS with device plugins, Helm charts, Dynamic Resource Allocation, and topology-aware scheduling.
   :keywords: EKS, Kubernetes, Neuron, device plugin, DRA, Helm, scheduling, inference, training, Trainium, Inferentia
   :date-modified: 2026-12-17

.. _deploy-eks:
.. _eks_flow:

Amazon EKS
==========

Deploy containerized Neuron workloads on Amazon Elastic Kubernetes Service. EKS provides managed Kubernetes with Neuron device plugins, topology-aware scheduling, health monitoring, and Dynamic Resource Allocation for Trainium and Inferentia instances.

Get started
-----------

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card::
      :link: /deploy/eks/setup
      :link-type: doc
      :class-card: sd-border-2

      **Set up EKS for Neuron**
      :bdg-primary:`tutorial`
      ^^^
      Create an EKS cluster with Neuron nodes, install the device plugin, configure the scheduler extension, and verify resource allocation.

   .. grid-item-card::
      :link: /deploy/eks/helm-chart
      :link-type: doc
      :class-card: sd-border-2

      **Neuron Helm chart**
      :bdg-primary:`how-to`
      ^^^
      Install device plugins, scheduler extensions, node problem detector, and DRA driver with a single Helm command.

Run workloads
--------------

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card::
      :link: /deploy/eks/inference
      :link-type: doc
      :class-card: sd-border-2

      **Run inference on EKS**
      :bdg-primary:`tutorial`
      ^^^
      Deploy an inference container to an EKS cluster with a Kubernetes manifest.

   .. grid-item-card::
      :link: /deploy/eks/training
      :link-type: doc
      :class-card: sd-border-2

      **Run training on EKS**
      :bdg-primary:`tutorial`
      ^^^
      Deploy a simple training job to an EKS cluster with Trainium instances.

Advanced topics
----------------

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card::
      :link: /deploy/eks/dra
      :link-type: doc
      :class-card: sd-border-2

      **Dynamic Resource Allocation (DRA)**
      :bdg-info:`overview`
      ^^^
      Use Kubernetes DRA for attribute-based device selection and topology-aware allocation on K8s 1.34+.

   .. grid-item-card::
      :link: /deploy/eks/neuron-device-taints-guide
      :link-type: doc
      :class-card: sd-border-2

      **Isolate faulty devices with device taints**
      :bdg-primary:`how-to`
      ^^^
      Use Neuron device taints to isolate a faulty device or node so the scheduler keeps new work off it while healthy devices keep serving. Built on the Neuron DRA driver.

   .. grid-item-card::
      :link: /deploy/eks/ultraserver-operator
      :link-type: doc
      :class-card: sd-border-2

      **Neuron UltraServer Operator (Beta)**
      :bdg-info:`overview`
      ^^^
      Topology-aware provisioning and lifecycle management of Neuron UltraServer workloads on EKS, built on the Neuron DRA driver.

   .. grid-item-card::
      :link: /deploy/eks/ultraserver
      :link-type: doc
      :class-card: sd-border-2

      **Schedule MPI jobs on UltraServers**
      :bdg-primary:`how-to`
      ^^^
      Run MPI jobs across Trn2 and Trn3 UltraServer nodes in EKS for multi-node inference and training.

   .. grid-item-card::
      :link: /deploy/eks/prerequisites
      :link-type: doc
      :class-card: sd-border-2

      **EKS prerequisites**
      :bdg-primary:`how-to`
      ^^^
      Detailed prerequisites for setting up an EKS cluster with Neuron support.

.. toctree::
   :maxdepth: 1
   :hidden:

   Set up EKS for Neuron </deploy/eks/setup>
   Neuron Helm Chart </deploy/eks/helm-chart>
   Inference on EKS </deploy/eks/inference>
   Training on EKS </deploy/eks/training>
   Dynamic Resource Allocation </deploy/eks/dra>
   Device Taints </deploy/eks/neuron-device-taints-guide>
   Neuron UltraServer Operator </deploy/eks/ultraserver-operator>
   UltraServer MPI Jobs </deploy/eks/ultraserver>
   EKS Prerequisites </deploy/eks/prerequisites>
