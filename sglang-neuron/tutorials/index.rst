.. meta::
   :description: SGLang-Neuron tutorials. Serve GPT-OSS-120B with prefill-decode disaggregation and Kimi-K3 multi-turn chat on Trainium3, and generate video with Wan2.2 on Trainium2.
   :keywords: SGLang, SGLang-Neuron, tutorials, GPT-OSS-120B, Kimi-K3, Wan2.2, disaggregated serving, AWS Neuron, Trn3, Trn2
   :date-modified: 2026-11-16

.. _sglang-neuron-tutorials:

SGLang-Neuron tutorials
=======================

.. note::

   SGLang-Neuron is in public preview. Features, APIs, and supported models can change in later releases.

These tutorials show complete SGLang-Neuron deployments in the container image. Each tutorial uses the example scripts in the image at ``/opt/sglang-neuron/examples/<folder>/``. Before you start a tutorial, do the :ref:`SGLang-Neuron quickstart <sglang-neuron-quickstart>`.

.. list-table::
   :header-rows: 1
   :widths: 40 20 40

   * - Tutorial
     - Instances
     - What you do
   * - :ref:`Serve GPT-OSS-120B with prefill-decode disaggregation <sglang-neuron-gpt-oss-disaggregated-tutorial>`
     - Two trn3.48xlarge
     - Start a prefill server, a decode server, and a balancer on two nodes. Check the answers and the accuracy.
   * - :ref:`Serve a multi-turn chat with Kimi-K3 <sglang-neuron-kimi-k3-multi-turn-tutorial>`
     - Three trn3.48xlarge. The two decode nodes are in one Trn3 UltraServer.
     - Serve Kimi-K3 with DSPARK speculative decoding, and send a conversation of more than one turn through the chat front.
   * - :ref:`Generate a video from text with Wan2.2 <sglang-neuron-wan22-text-to-video-tutorial>`
     - One trn2.48xlarge
     - Generate a 480p video from a text prompt with SGLang Diffusion.

Related information
-------------------

- :ref:`SGLang-Neuron home <sglang-neuron-home>`
- :ref:`SGLang-Neuron supported models <sglang-neuron-supported-models-ref>`
- :ref:`SGLang-Neuron troubleshooting <sglang-neuron-tshoot>`

.. toctree::
   :hidden:
   :maxdepth: 1

   tutorial-disaggregated-gpt-oss
   tutorial-multi-turn-kimi-k3
   tutorial-text-to-video-wan22
