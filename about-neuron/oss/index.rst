.. meta::
   :description: Public GitHub repositories for AWS Neuron open source components, including TorchNeuron, TorchTitan Neuron, TorchAO Neuron, vLLM Neuron, vLLM Omni Neuron, the NKI Library, NKI samples, and Neuron agentic development, with contribution guidelines.
   :keywords: AWS Neuron, open source, GitHub, contribute, TorchNeuron, torch-neuronx, TorchTitan Neuron, torchtitan-neuron, TorchAO Neuron, torchao-neuron, vLLM Neuron, vLLM Omni Neuron, NKI Library, NKI samples, agentic development, Apache 2.0
   :content-type: reference
   :date-modified: 2026-10-19

.. _neuron-oss:

.. toctree::
   :maxdepth: 1
   :hidden:
   
   Contributing guidelines FAQ </about-neuron/oss/contributing-faq>

Neuron Open Source Repositories and Contribution
===================================================

AWS Neuron provides open source code and samples for some of its components, libraries, and tools. The public repositories below are open to contributions. See each repository for its license.

Neuron Open Source GitHub Repositories
---------------------------------------

.. grid:: 1
   :gutter: 3

   .. grid-item-card::
      :class-body: sphinx-design-class-title-small
      :class-card: sd-border-2
 
      **TorchNeuron PyTorch Extension Open Source**
      ^^^
      Source code for the Neuron Native PyTorch extension and the TorchNeuron library that implements it for AWS Trainium.

      * Neuron GitHub source repository: https://github.com/aws-neuron/torch-neuronx

   .. grid-item-card::
      :class-body: sphinx-design-class-title-small
      :class-card: sd-border-2

      **TorchTitan Neuron Open Source**
      ^^^
      Source code for TorchTitan Neuron, the Neuron fork of PyTorch TorchTitan that adds AWS Trainium support through TorchNeuron.

      * Neuron GitHub source repository: https://github.com/aws-neuron/torchtitan-neuron
      * **Note**: Released under the PyTorch TorchTitan BSD 3-Clause license (`LICENSE <https://github.com/aws-neuron/torchtitan-neuron/blob/release_2.33.0/LICENSE>`__).

   .. grid-item-card::
      :class-body: sphinx-design-class-title-small
      :class-card: sd-border-2

      **TorchAO Neuron Open Source**
      ^^^
      Source code for TorchAO Neuron, the Neuron fork of TorchAO that adds Trainium support for MXFP8 quantization and matrix multiplication.

      * Neuron GitHub source repository: https://github.com/aws-neuron/torchao-neuron
      * **Note**: Released under the BSD 3-Clause license (`LICENSE <https://github.com/aws-neuron/torchao-neuron/blob/release_2.34.0/LICENSE>`__).

   .. grid-item-card::
      :class-body: sphinx-design-class-title-small
      :class-card: sd-border-2

      **Neuron Agentic Development Open Source**
      ^^^
      AI agents, skills, and agent-ready code samples for authoring, debugging, profiling, and analyzing NKI kernels inside agentic IDEs such as Claude Code and Kiro. See :ref:`neuron-agentic-development` for the full feature overview.

      * Neuron GitHub source repository: https://github.com/aws-neuron/neuron-agentic-development

   .. grid-item-card::
      :class-body: sphinx-design-class-title-small
      :class-card: sd-border-2
 
      **Neuron Kernel Library Open Source**
      ^^^
      Source code and specifications for the pre-built kernels that ship with the NKI Library.

      * Neuron GitHub source repository: https://github.com/aws-neuron/nki-library
  
   .. grid-item-card::
      :class-body: sphinx-design-class-title-small
      :class-card: sd-border-2
 
      **vLLM for Neuron Open Source**
      ^^^
      Source code for the vLLM integrations with Neuron, supporting AWS Trainium (Trn2 and Trn3).

      * Neuron GitHub source repository: https://github.com/vllm-project/vllm-neuron
      * **Note**: Released under vLLM project license (`LICENSE <https://github.com/vllm-project/vllm-neuron/blob/main/LICENSE>`__). 

   .. grid-item-card::
      :class-body: sphinx-design-class-title-small
      :class-card: sd-border-2
 
      **vLLM Omni for Neuron Open Source**
      ^^^
      Source code for the vLLM Omni Neuron plugin, which runs diffusion and omni (text, image, video, audio) models on AWS Trainium (Trn2 and Trn3).

      * Neuron GitHub source repository: https://github.com/aws-neuron/vllm-omni-neuron
  
   .. grid-item-card::
      :class-body: sphinx-design-class-title-small
      :class-card: sd-border-2
 
      **NKI Samples**
      ^^^
      Full code examples that support NKI kernel development.

      * Neuron GitHub source repository: https://github.com/aws-neuron/nki-samples

How to Contribute to Neuron Open Source
----------------------------------------

Before opening a pull request:

1. Follow the repository's contribution guidelines to choose a branch to work from.
2. Check open and recently merged pull requests and existing GitHub issues to see whether someone has already addressed the problem.
3. Open a GitHub issue in the repository to discuss any significant work.

To send us a pull request:

1. Fork the repository.
2. Modify the source; please focus on the specific change you are contributing. If you also reformat all the code, it will be hard for us to focus on your change.
3. Ensure local tests pass.
4. Commit to your fork using clear commit messages.
5. Send us a pull request, answering any default questions in the pull request interface.
6. Pay attention to any automated CI failures reported in the pull request, and stay involved in the conversation.

GitHub provides documentation on `forking a repository <https://help.github.com/articles/fork-a-repo/>`_ and `creating a pull request <https://help.github.com/articles/creating-a-pull-request/>`_.

For the specific details on licenses and contributing to each OSS repo, review the ``CONTRIBUTING.md`` pages linked below:

* Contribute to TorchNeuron: https://github.com/aws-neuron/torch-neuronx/blob/main/CONTRIBUTING.md
* Contribute to TorchTitan Neuron: https://github.com/aws-neuron/torchtitan-neuron/blob/main/CONTRIBUTING.md
* Contribute to Neuron Agentic Development: https://github.com/aws-neuron/neuron-agentic-development/blob/main/CONTRIBUTING.md
* Contribute to the NKI Library: https://github.com/aws-neuron/nki-library/blob/main/CONTRIBUTING.md
* Contribute to vLLM Neuron: https://github.com/vllm-project/vllm-neuron/blob/HEAD/CONTRIBUTING.md
* Contribute to vLLM Omni Neuron: https://github.com/aws-neuron/vllm-omni-neuron/blob/main/CONTRIBUTING.md
  

