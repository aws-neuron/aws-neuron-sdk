.. _neuron-tools-tutorials:

Neuron developer tools tutorials
================================

.. toctree::
    :hidden:
    :maxdepth: 1

    performance-profiling-vllm
    tutorial-neuron-monitor-mnist

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card::
      :link: /tools/tutorials/performance-profiling-vllm
      :link-type: doc
      :class-card: sd-border-2

      **Profiling a vLLM Inference Workload**
      :bdg-primary:`tutorial`
      ^^^
      Learn how to capture and analyze device-level and system-level profiles for vLLM inference workloads on AWS Trainium. 

   .. grid-item-card::
      :link: /nki/guides/use-neuron-explorer
      :link-type: doc
      :class-card: sd-border-2

      **Profiling a NKI Kernel**
      :bdg-primary:`how-to`
      ^^^
      Learn how to profile a NKI kernel with Neuron Explorer.

   .. grid-item-card::
      :link: tutorial-neuron-monitor-mnist
      :link-type: doc
      :class-card: sd-border-2

      **Track System Resource Utilization during Training with Neuron Monitor**
      :bdg-primary:`tutorial`
      ^^^
      Learn how to monitor resource utilization using neuron-monitor, Prometheus and Grafana while running a multi-layer perceptron MNIST model on Trainium using PyTorch Neuron.
