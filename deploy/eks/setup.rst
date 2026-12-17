.. _tutorial-k8s-env-setup-for-neuron:

Kubernetes environment setup for Neuron
=======================================

Introduction
------------

You can run Neuron workloads on Kubernetes with Inf2, Trn1, Trn2, and Trn3 instances. This tutorial shows how to deploy the Neuron device plugin DaemonSet and how to allocate NeuronCores or Neuron devices to application pods.

To install the device plugin and the other Neuron components with one command, see :ref:`Neuron Helm chart <k8s-neuron-helm-chart>`. For attribute-based device selection and topology-aware allocation on Kubernetes 1.34 and later, see :ref:`neuron-dra`.

.. dropdown:: Prerequisite
      :class-title: sphinx-design-class-title-small
      :class-body: sphinx-design-class-body-small
      :animate: fade-in

      Before deploying Neuron components, create an EKS cluster and add Neuron-enabled nodes. For the full, step-by-step cluster and node group setup, see :ref:`k8s-prerequisite`.

.. dropdown:: Deploy Neuron Device Plugin
      :class-title: sphinx-design-class-title-small
      :class-body: sphinx-design-class-body-small
      :animate: fade-in

      .. include:: /deploy/includes/k8s-neuron-device-plugin.rst

.. dropdown:: Deploy Neuron Scheduler Extension
      :class-title: sphinx-design-class-title-small
      :class-body: sphinx-design-class-body-small
      :animate: fade-in

      The Neuron scheduler extension provides topology-aware scheduling for workloads that request more than one Neuron core or device. For deployment steps and troubleshooting, see :ref:`neuron-scheduler-extension`.
