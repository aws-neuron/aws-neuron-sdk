.. meta::
   :description: TorchTitan training tutorials on AWS Neuron. End-to-end walk-throughs for basic training, SimpleFSDP with Llama and DeepSeek, GPT-OSS, pipeline parallelism, MXFP8 with prequantized weights, MXFP8 kernel auto-tuning, and expert parallelism with Qwen3-235B.
   :keywords: TorchTitan, TorchNeuron, AWS Neuron, Trainium, tutorial, Llama, DeepSeek, GPT-OSS, Qwen3, FSDP, SimpleFSDP, pipeline parallelism, MXFP8, TorchAO, auto-tuning, expert parallelism
   :date-modified: 2026-11-24

.. _torchtitan-neuron-tutorials:

================================
TorchTitan training tutorials
================================

End-to-end walk-throughs for common TorchTitan pre-training workloads on
AWS Trainium.

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card::
      :link: /training/torchtitan/tutorials/tutorial-basic-training
      :link-type: doc
      :class-card: sd-border-2

      **Basic training**
      :bdg-primary:`tutorial`
      ^^^
      A first, complete TorchTitan training run on Trainium.

   .. grid-item-card::
      :link: /training/torchtitan/tutorials/tutorial-simple-fsdp-training
      :link-type: doc
      :class-card: sd-border-2

      **SimpleFSDP training with Llama and DeepSeek**
      :bdg-primary:`tutorial`
      ^^^
      Compiler-based sharding for two real model families.

   .. grid-item-card::
      :link: /training/torchtitan/tutorials/tutorial-gpt-oss-training
      :link-type: doc
      :class-card: sd-border-2

      **GPT-OSS training**
      :bdg-primary:`tutorial`
      ^^^
      End-to-end GPT-OSS training with TorchTitan on Trainium.

   .. grid-item-card::
      :link: /training/torchtitan/tutorials/tutorial-mxfp8-training
      :link-type: doc
      :class-card: sd-border-2

      **MXFP8 training with prequantized weights**
      :bdg-primary:`tutorial`
      ^^^
      Qwen3 in MXFP8 with TorchAO Neuron on Trainium3.

   .. grid-item-card::
      :link: /training/torchtitan/tutorials/tutorial-mxfp8-autotuning
      :link-type: doc
      :class-card: sd-border-2

      **Auto-tune MXFP8 kernel configs**
      :bdg-primary:`tutorial`
      ^^^
      Tune the MXFP8 matmul and MoE kernels for your run on Trainium3 with an agent skill, and train with the result.

   .. grid-item-card::
      :link: /training/torchtitan/tutorials/tutorial-pipeline-parallel-training
      :link-type: doc
      :class-card: sd-border-2

      **Pipeline-parallel training**
      :bdg-primary:`tutorial`
      ^^^
      Split Llama 3 into pipeline stages across Trainium nodes.

   .. grid-item-card::
      :link: /training/torchtitan/tutorials/tutorial-expert-parallelism-training
      :link-type: doc
      :class-card: sd-border-2

      **Expert parallelism training**
      :bdg-primary:`tutorial`
      ^^^
      Qwen3-235B with expert parallelism on a four-node Trn3 UltraServer.

.. toctree::
   :maxdepth: 1
   :hidden:

   Basic training <tutorial-basic-training>
   SimpleFSDP training with Llama and DeepSeek <tutorial-simple-fsdp-training>
   GPT-OSS training <tutorial-gpt-oss-training>
   MXFP8 training with prequantized weights <tutorial-mxfp8-training>
   Auto-tune MXFP8 kernel configs <tutorial-mxfp8-autotuning>
   Pipeline-parallel training <tutorial-pipeline-parallel-training>
   Expert parallelism training <tutorial-expert-parallelism-training>
