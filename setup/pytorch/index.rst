.. meta::
   :description: Install TorchNeuron, the native PyTorch backend for AWS Trainium, on Trn2 and Trn3 instances
   :keywords: pytorch, torchneuron, torch-neuronx, neuron, installation, trn2, trn3
   :framework: pytorch
   :instance-types: trn2, trn3
   :content-type: framework-setup-hub
   :date-modified: 2026-12-17

.. _pytorch-setup:

Install PyTorch for Neuron
===========================

Install TorchNeuron, the native PyTorch backend for AWS Trainium, for training and inference on Trn2 and Trn3 instances.

**Supported Instances**: Trn2, Trn3

**PyTorch Version**: 2.13 or 2.14 (``torch-neuronx`` 2.13.3.0 or 2.14.3.1)

.. note::

   Trn3 Gen2 instances (``trn3en.24xlarge``) have Trainium3 chips and an AWS Graviton (aarch64) host CPU. To set up Neuron on these instances, see :ref:`setup-aarch64-how-to`.

Choose installation method
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Method
     - Best for
     - Considerations
   * - :doc:`DLAMI <dlami>`
     - Getting started quickly, prototyping, single-user development
     - Pre-configured with tested dependency versions; launch a new AMI to update
   * - :doc:`DLC <dlc>`
     - Production deployments, CI/CD pipelines, multi-tenant environments
     - Requires Docker and Neuron driver on host; portable across EC2, ECS, EKS
   * - :doc:`Manual <manual>`
     - Custom OS images, shared clusters, integrating into existing environments
     - Full control over versions and dependencies; requires manual dependency management

.. grid:: 1 1 3 3
   :gutter: 3

   .. grid-item-card::
      :link: dlami
      :link-type: doc
      :class-card: sd-border-2

      **🚀 AWS Deep Learning AMI**
      :bdg-primary:`how-to`
      ^^^
      **Recommended for most users**
      
      Pre-configured environment with all dependencies
      
      ✅ All dependencies included
      
      ✅ Tested configurations
      
      ✅ Multiple Python versions
      
      ⏱️ **Setup time**: ~5 minutes

   .. grid-item-card::
      :link: dlc
      :link-type: doc
      :class-card: sd-border-2

      **🐳 Deep Learning Container**
      :bdg-primary:`how-to`
      ^^^
      **For containerized deployments**
      
      Pre-configured Docker images from AWS ECR
      
      ✅ Docker-based isolation
      
      ✅ Training and inference images
      
      ✅ vLLM-ready images available
      
      ⏱️ **Setup time**: ~10 minutes

   .. grid-item-card::
      :link: manual
      :link-type: doc
      :class-card: sd-border-2

      **🔧 Manual Installation**
      :bdg-primary:`how-to`
      ^^^
      **For custom environments**
      
      Install on existing systems or custom setups
      
      ✅ Existing system integration
      
      ✅ Custom Python versions
      
      ✅ Full control over dependencies
      
      ⏱️ **Setup time**: ~15 minutes

Prerequisites
-------------

Before installing, ensure you have:

.. list-table::
   :header-rows: 1
   :widths: 30 70
   
   * - Requirement
     - Details
   * - Instance Type
     - Trn2 or Trn3 instance
   * - Operating System
     - Ubuntu 26.04, Ubuntu 24.04, or Amazon Linux 2023. For the tested Linux kernel and
       GLIBC versions, see :ref:`neuron-runtime-compatibility`.
   * - Python Version
     - Python 3.12, 3.13, or 3.14
   * - AWS Account
     - With EC2 launch permissions
   * - SSH Access
     - Key pair for instance connection

What You'll Get
---------------

After installation, you'll have:

- **PyTorch 2.13 or 2.14** with the TorchNeuron native backend
- **torch-neuronx** package (TorchNeuron) for Neuron-specific operations
- **neuronx-cc** compiler for model optimization
- **Neuron Runtime** for model execution
- **Neuron Tools** for profiling and debugging

Version Information
-------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70
   
   * - Component
     - Version
   * - PyTorch
     - 2.13.0 or 2.14.0
   * - torch-neuronx
     - 2.13.3.0 or 2.14.3.1
   * - neuronx-cc
     - 2.28.0+
   * - Python
     - 3.12, 3.13, 3.14

Next Steps
----------

After installation:

1. **Verify Installation**: Run verification commands in the installation guide
2. **Try a Tutorial**: 
   
   * **Build your first model**: :doc:`TorchNeuron quickstart </torch/get-started/quickstart-build-first-model>`
   * **Inference**: :doc:`vLLM Neuron online serving quickstart </vllm-neuron/docs/getting-started/quickstart-online-serving>`

3. **Read the TorchNeuron documentation**: :doc:`/torch/index`
4. **Explore tutorials**: :doc:`/torch/tutorials/index`

Update an existing installation
--------------------------------

Already have PyTorch Neuron installed and need to update to a newer PyTorch version or Neuron SDK release? Select the guide that matches your installation method.

.. grid:: 1 1 3 3
   :gutter: 3

   .. grid-item-card::
      :link: update-dlami
      :link-type: doc
      :class-card: sd-border-2

      **🔄 Update DLAMI**
      :bdg-primary:`how-to`
      ^^^
      Update PyTorch and drivers on an existing Deep Learning AMI

   .. grid-item-card::
      :link: update-dlc
      :link-type: doc
      :class-card: sd-border-2

      **🔄 Update DLC**
      :bdg-primary:`how-to`
      ^^^
      Pull the latest container image and update the host driver

   .. grid-item-card::
      :link: update-manual
      :link-type: doc
      :class-card: sd-border-2

      **🔄 Update manual install**
      :bdg-primary:`how-to`
      ^^^
      Update PyTorch packages and drivers on a manual installation

.. toctree::
   :hidden:
   :maxdepth: 1
   
   New DLAMI <dlami>
   Update Existing DLAMI <update-dlami>
   New DLC <dlc>
   Update Existing DLC <update-dlc>
   New Manual Configuration <manual>
   Update Manual Configuration <update-manual>
