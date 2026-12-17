.. meta::
   :description: Neuron Deep Learning AMIs (DLAMIs) are pre-configured Amazon Machine Images with the Neuron SDK for easy deployment on AWS Inferentia and Trainium instances.
   :keywords: Neuron DLAMI, Deep Learning AMI, AWS Neuron SDK, Inferentia, Trainium, PyTorch, JAX, TensorFlow, vLLM, SSM Parameters
   :date-modified: 2026-12-17

.. _neuron-dlami-overview:
.. _setup-ubuntu22-multi-framework-dlami:
.. _setup-ubuntu24-multi-framework-dlami:

Neuron DLAMI User Guide
=======================

This guide helps you select, configure, and deploy AWS Neuron Deep Learning AMIs (DLAMIs) for running machine learning workloads on AWS Inferentia and Trainium instances. Learn about the different DLAMI types available, pre-installed virtual environments for popular ML frameworks like PyTorch and JAX, and how to automate DLAMI deployment.

.. contents:: Table of Contents
   :local:
   :depth: 2

What are Neuron DLAMIs?
------------------------

Neuron Deep Learning AMIs (DLAMIs) are pre-configured Amazon Machine Images that provide the easiest way to get started with the AWS Neuron SDK. Each DLAMI comes with Neuron drivers, frameworks, and libraries pre-installed, enabling you to quickly launch and run deep learning workloads on AWS Inferentia and Trainium instances without manual setup.

Neuron currently supports three types of DLAMIs to meet different deployment needs:

* **Multi-Framework DLAMIs**: Support multiple ML frameworks (PyTorch, JAX, vLLM) with separate virtual environments for each
* **Single Framework DLAMIs**: Optimized for a specific framework version with focused virtual environments
* **Base DLAMIs**: Include only Neuron drivers, EFA, and tools - ideal for containerized applications and custom builds

All Neuron DLAMIs support automated discovery through AWS Systems Manager (SSM) parameters, making them easy to integrate into cloud automation workflows and infrastructure-as-code deployments.

.. note::
  Starting with version 2.26.1, Neuron DLAMIs no longer support ``Inf1`` instance types due to an incompatibility with the Neuron driver.  
  If you'd like to run ``Inf1`` workloads, use previous DLAMIs released up to SDK version 2.26.

.. note::
  Starting with Neuron 2.34.0, the vLLM and vLLM Omni virtual environments no longer include libraries for other accelerators.
  See :ref:`neuron-dlami-other-accelerator-libraries`.

.. _neuron-dlami-arm64:

Arm64 DLAMIs for Trn3 Gen2
--------------------------

Use an Arm64 Neuron DLAMI from SDK 2.34.1 to launch a Trn3 Gen2 instance (``trn3en.24xlarge``). Choose a DLAMI based on your operating system and workload.

.. list-table::
    :header-rows: 1

    * - DLAMI
      - Operating systems
      - SSM flavor
    * - Base
      - Amazon Linux 2023, Ubuntu 24.04, Ubuntu 26.04
      - ``base``
    * - Multi-Framework
      - Ubuntu 24.04, Ubuntu 26.04
      - ``multi-framework``
    * - JAX 0.11.2
      - Amazon Linux 2023, Ubuntu 24.04, Ubuntu 26.04
      - ``jax-0.11.2``
    * - TorchNeuron 2.14.3.1
      - Ubuntu 24.04, Ubuntu 26.04
      - ``torch-neuronx-2.14.3.1``
    * - vLLM Neuron 0.32.0.1.4.0
      - Ubuntu 24.04, Ubuntu 26.04
      - ``pytorch-inference-vllm-0.32.0.1.4.0``
    * - vLLM Omni Neuron 0.32.0.0.4.0
      - Ubuntu 24.04
      - ``pytorch-inference-vllm-omni-0.32.0.0.4.0``

Use ``/aws/service/neuron/dlami/arm64/<flavor>/<os>/latest/image_id`` to find the latest Arm64 AMI for a flavor. Replace ``<flavor>`` with a value in the table and ``<os>`` with ``amazon-linux-2023``, ``ubuntu-24.04``, or ``ubuntu-26.04`` as supported for that flavor. Set ``AWS_REGION`` to the Region where you plan to launch your instance.

.. code-block:: bash

    aws ssm get-parameter \
      --region "$AWS_REGION" \
      --name /aws/service/neuron/dlami/arm64/multi-framework/ubuntu-24.04/latest/image_id \
      --query 'Parameter.Value' \
      --output text

To find Arm64 AMIs for SDK 2.34.1 specifically, filter the public AMI catalog by architecture and SDK version.

.. code-block:: bash

    aws ec2 describe-images \
      --region "$AWS_REGION" \
      --owners amazon \
      --filters 'Name=architecture,Values=arm64' \
                'Name=name,Values=Deep Learning ARM64 *Neuron* SDK 2.34.1 *' \
                'Name=state,Values=available' 'Name=is-public,Values=true' \
      --query 'Images[].{Name:Name,ImageId:ImageId}' \
      --output table

----

Neuron Multi Framework DLAMI
----------------------------

Neuron Multi-Framework DLAMIs provide the most comprehensive environment, supporting multiple ML frameworks and libraries in isolated virtual environments. Each DLAMI is pre-installed with Neuron drivers and supports all current Neuron instance types (Inf2, Trn1, Trn1n, Trn2, Trn3). This is the recommended option for teams working with multiple frameworks or exploring different ML libraries.

.. note::
  Starting with version 2.27.1, AL2023 DLAMIs no longer support ``PyTorch 2.9+`` due to an incompatibility issue with the default GLIB.c installed on AL2023.
  PyTorch requires GLIB.c 2.35+ and upgrading the version within AL2023 can break other system dependencies. This is the error message:
  
  ``ImportError: /lib64/libm.so.6: version `GLIBC_2.35' not found``

  Since vLLM depends on PyTorch, the vLLM environment is also not available on AL2023 DLAMIs.
  
  For a workaround, use the latest Ubuntu-based AMIs instead.


Multi Framework DLAMIs supported
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
    :widths: auto
    :header-rows: 1
    :align: left
    :class: table-smaller-font-size

    * - Operating System
      - Neuron Instances Supported 
      - DLAMI Name

    * - Ubuntu 24.04
      - Inf2, Trn1, Trn1n, Trn2, Trn3
      - Deep Learning AMI Neuron (Ubuntu 24.04)

    * - Ubuntu 26.04
      - Inf2, Trn1, Trn1n, Trn2, Trn3
      - Deep Learning AMI Neuron (Ubuntu 26.04)

.. _neuron-dlami-multifw-venvs:


Virtual Environments pre-installed
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
    :widths: auto
    :header-rows: 1
    :align: left
    :class: table-smaller-font-size

    * - Neuron Framework/Libraries supported
      - Virtual Environment

    * - JAX 0.11.2 NeuronX (Ubuntu 24.04, 26.04)
      - /opt/aws_neuronx_venv_jax_0_11_2

    * - vLLM 0.32.0, vllm-neuron 0.32.0.1.4.0 (Ubuntu 24.04, 26.04)
      - /opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_4_0

    * - vLLM Omni 0.32.0, vllm-omni-neuron 0.32.0.0.4.0 (Ubuntu 24.04)
      - /opt/aws_neuronx_venv_pytorch_inference_vllm_omni_0_32_0_0_4_0

    * - PyTorch 2.14.0, torch-neuronx 2.14.3.1 (Ubuntu 24.04, 26.04)
      - /opt/aws_neuronx_venv_torch_neuronx_2_14_3_1


.. note::
   The vLLM Omni virtual environment is available only on Ubuntu 24.04, and vLLM Omni has no Ubuntu 26.04 single-framework DLAMI. Ubuntu 26.04 uses Python 3.14 as its default system Python, and the upstream vLLM Omni project (distinct from the vLLM Omni Neuron plugin) does not yet support Python 3.14.


You can easily get started with the multi-framework DLAMI through AWS console by following this :doc:`setup guide </setup/multiframework-dlami>`. If you are looking to 
use the Neuron DLAMI in your cloud automation flows, Neuron also supports :ref:`SSM parameters <ssm-parameter-neuron-dlami>` to easily retrieve the latest DLAMI id.

----

Neuron Single Framework DLAMI
-----------------------------

Neuron Single Framework DLAMIs are optimized for specific framework versions, providing a streamlined environment when you know exactly which framework you'll be using. Each DLAMI is pre-installed with Neuron drivers and supports all Neuron instance types. These DLAMIs are ideal for production deployments where you want a focused, framework-specific environment. 


Single Framework DLAMIs supported
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. list-table::
    :widths: auto
    :header-rows: 1
    :align: left
    :class: table-smaller-font-size

    * - Framework
      - Operating System 
      - Neuron Instances Supported
      - DLAMI Name

    * - JAX 0.11.2
      - Amazon Linux 2023
      - Inf2, Trn1, Trn1n, Trn2, Trn3
      - Deep Learning AMI Neuron JAX 0.11.2 (Amazon Linux 2023)

    * - JAX 0.11.2
      - Ubuntu 24.04
      - Inf2, Trn1, Trn1n, Trn2, Trn3
      - Deep Learning AMI Neuron JAX 0.11.2 (Ubuntu 24.04)

    * - JAX 0.11.2
      - Ubuntu 26.04
      - Inf2, Trn1, Trn1n, Trn2, Trn3
      - Deep Learning AMI Neuron JAX 0.11.2 (Ubuntu 26.04)

    * - vLLM 0.32.0.1.4.0
      - Ubuntu 24.04
      - Trn2, Trn3
      - Deep Learning AMI Neuron PyTorch Inference vLLM 0.32.0.1.4.0 (Ubuntu 24.04)

    * - vLLM 0.32.0.1.4.0
      - Ubuntu 26.04
      - Trn2, Trn3
      - Deep Learning AMI Neuron PyTorch Inference vLLM 0.32.0.1.4.0 (Ubuntu 26.04)

    * - vLLM Omni 0.32.0.0.4.0
      - Ubuntu 24.04
      - Trn2, Trn3
      - Deep Learning AMI Neuron PyTorch Inference vLLM Omni 0.32.0.0.4.0 (Ubuntu 24.04)

    * - torch-neuronx 2.14.3.1
      - Ubuntu 24.04
      - Trn2, Trn3
      - Deep Learning AMI Neuron torch-neuronx 2.14.3.1 (Ubuntu 24.04)

    * - torch-neuronx 2.14.3.1
      - Ubuntu 26.04
      - Trn2, Trn3
      - Deep Learning AMI Neuron torch-neuronx 2.14.3.1 (Ubuntu 26.04)


Virtual Environments pre-installed
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
    :widths: auto
    :header-rows: 1
    :align: left
    :class: table-smaller-font-size

    * - DLAMI Name
      - Neuron Libraries supported
      - Virtual Environment
  
    * - Deep Learning AMI Neuron JAX 0.11.2 (Ubuntu 24.04, Ubuntu 26.04, Amazon Linux 2023)
      - JAX NeuronX 0.11.2
      - /opt/aws_neuronx_venv_jax_0_11_2

    * - Deep Learning AMI Neuron PyTorch Inference vLLM 0.32.0.1.4.0 (Ubuntu 24.04, Ubuntu 26.04)
      - vLLM 0.32.0, vllm-neuron 0.32.0.1.4.0
      - /opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_4_0

    * - Deep Learning AMI Neuron PyTorch Inference vLLM Omni 0.32.0.0.4.0 (Ubuntu 24.04)
      - vLLM Omni 0.32.0, vllm-omni-neuron 0.32.0.0.4.0
      - /opt/aws_neuronx_venv_pytorch_inference_vllm_omni_0_32_0_0_4_0

    * - Deep Learning AMI Neuron torch-neuronx 2.14.3.1 (Ubuntu 24.04, Ubuntu 26.04)
      - PyTorch 2.14.0, torch-neuronx 2.14.3.1, TorchTitan
      - /opt/aws_neuronx_venv_torch_neuronx_2_14_3_1


Get started with the single framework DLAMI through AWS console by following one of the corresponding setup guides. If you want to
use the Neuron DLAMI in your cloud automation flows, Neuron also supports :ref:`SSM parameters <ssm-parameter-neuron-dlami>` to retrieve the latest DLAMI id.

----

Neuron Base DLAMI
-----------------

Neuron Base DLAMIs provide a minimal foundation with only the essential components: Neuron driver, EFA (Elastic Fabric Adapter), and Neuron tools. These DLAMIs are designed for advanced users who want to build custom environments, create containerized applications, or have specific framework version requirements not covered by the pre-configured DLAMIs.


Base DLAMIs supported
^^^^^^^^^^^^^^^^^^^^^

.. list-table::
    :widths: auto
    :header-rows: 1
    :align: left
    :class: table-smaller-font-size

    * - Operating System
      - Neuron Instances Supported 
      - DLAMI Name

    * - Amazon Linux 2023
      - Inf2, Trn1, Trn1n, Trn2, Trn3 
      - Deep Learning Base Neuron AMI (Amazon Linux 2023)

    * - Ubuntu 24.04
      - Inf2, Trn1, Trn1n, Trn2, Trn3
      - Deep Learning Base Neuron AMI (Ubuntu 24.04)

    * - Ubuntu 26.04
      - Inf2, Trn1, Trn1n, Trn2, Trn3
      - Deep Learning Base Neuron AMI (Ubuntu 26.04)


.. important::
   Ubuntu 22.04 has reached end-of-support on Neuron. Neuron no longer provides Ubuntu 22.04 DLAMIs or container images. New deployments should use Ubuntu 24.04. See :ref:`announce-eos-ubuntu-22-04-dlami-dlc`.


----

.. _neuron-dlami-other-accelerator-libraries:

Libraries for other accelerators
--------------------------------

Starting with Neuron 2.34.0, the vLLM and vLLM Omni virtual environments in the single-framework and multi-framework DLAMIs no longer include libraries for other accelerators. Neuron doesn't use these libraries, so removing them doesn't affect Neuron workloads. They were dependencies of the default builds of upstream packages.

The implementation code of every package is unchanged. The changes are limited to which build of each package is installed, the build options, and the NIXL packaging.

Inference virtual environments
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
    :widths: auto
    :header-rows: 1
    :align: left
    :class: table-smaller-font-size

    * - Package
      - What the vLLM and vLLM Omni virtual environments include
    * - PyTorch
      - The CPU builds of ``torch``, ``torchvision``, ``torchaudio``, and ``torchcodec`` that PyTorch publishes, instead of the default builds from PyPI. Neuron support comes from ``libtorch-neuronx-lite`` and the ``vllm-neuron`` and ``vllm-omni-neuron`` plugins.
    * - vLLM
      - vLLM built from its upstream release without kernels for other accelerators. Packages needed only by those kernels are not installed.
    * - NIXL
      - A wheel with only the LIBFABRIC plugin, which transfers the KV cache over EFA for disaggregated inference. It is built from the upstream NIXL release with packaging changes, and installed as the ``nixl`` package. The NIXL implementation code is unchanged.
    * - ``triton`` and ``fa3-fwd``
      - ``triton`` is not installed. The vLLM Omni virtual environments also don't install ``fa3-fwd``. Neuron does not use either package.
    * - ``numba``
      - The upstream package without two header files for its target for other accelerators.

Because ``triton`` and ``fa3-fwd`` are not installed, ``pip check`` reports these missing dependencies. These messages are expected:

* ``xgrammar`` requires ``triton``, in vLLM and vLLM Omni.
* ``openai-whisper`` requires ``triton``, in vLLM Omni.
* ``vllm-omni`` requires ``fa3-fwd``, in vLLM Omni.

Training virtual environment
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The torch-neuronx virtual environment installs the CPU build of ``torch`` that PyTorch publishes. Neuron support comes from ``torch-neuronx``.

Other changes
^^^^^^^^^^^^^

* The two ``numba`` header files for its target for other accelerators are removed in every virtual environment.
* Ubuntu DLAMIs no longer install an operating system profiling package for other accelerators.

Installing the original packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If your workload needs the original packages, install them in the virtual environment from their usual sources, such as PyPI. Installing them can replace the package versions that Neuron tested with the DLAMI, so test your workload after you install them.

.. _ssm-parameter-neuron-dlami:

----

Using SSM Parameters for Cloud Automation
------------------------------------------

Neuron DLAMIs support AWS Systems Manager (SSM) parameters for automated DLAMI discovery and deployment. This enables you to always use the latest Neuron SDK release in your infrastructure-as-code templates, CI/CD pipelines, and auto-scaling configurations without hardcoding AMI IDs.

SSM parameters provide several key benefits:

* **Always up-to-date**: Automatically reference the latest DLAMI with the newest Neuron SDK release
* **Infrastructure-as-code friendly**: Use in CloudFormation, Terraform, and other IaC tools
* **Auto Scaling integration**: Update Auto Scaling groups without modifying launch templates
* **Multi-region support**: Available across all AWS regions where Neuron instances are supported

Currently, SSM parameters support finding the latest DLAMI ID for each DLAMI type. Support for finding specific Neuron SDK version DLAMIs will be added in future releases.


Finding specific DLAMI image id with the latest neuron release
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ 

You can find the DLAMI that supports latest Neuron SDK by using the SSM get-parameter. 


.. code-block::

    aws ssm get-parameter \
    --region us-east-1 \
    --name <dlami-ssm-parameter-prefix>/latest/image_id \
    --query "Parameter.Value" \
    --output text


The SSM parameter prefix for each currently supported DLAMI can be seen below. To discover SSM parameters for older or end-of-life DLAMIs, you can filter by framework, version, or operating system using the path structure ``/aws/service/neuron/dlami/<framework>-<framework-version>/<os>``:

.. code-block::

      # List all Neuron DLAMI SSM parameters
      aws ssm get-parameters-by-path --region us-east-1 --path /aws/service/neuron --recursive

      # Filter by framework (e.g., all JAX 0.11.2 DLAMIs)
      aws ssm get-parameters-by-path --region us-east-1 --path /aws/service/neuron/dlami/jax-0.11.2 --recursive

      # Filter by framework and OS
      aws ssm get-parameters-by-path --region us-east-1 --path /aws/service/neuron/dlami/jax-0.11.2/ubuntu-24.04 --recursive


SSM Parameter Prefix
""""""""""""""""""""
.. list-table::
    :widths: 20 39 
    :header-rows: 1
    :align: left
    :class: table-smaller-font-size

    * - AMI Name
      - SSM parameter Prefix

    * - Deep Learning AMI Neuron (Ubuntu 24.04)
      - /aws/service/neuron/dlami/multi-framework/ubuntu-24.04

    * - Deep Learning AMI Neuron (Ubuntu 26.04)
      - /aws/service/neuron/dlami/multi-framework/ubuntu-26.04

    * - Deep Learning AMI Neuron JAX 0.11.2 (Amazon Linux 2023)
      - /aws/service/neuron/dlami/jax-0.11.2/amazon-linux-2023

    * - Deep Learning AMI Neuron JAX 0.11.2 (Ubuntu 24.04)
      - /aws/service/neuron/dlami/jax-0.11.2/ubuntu-24.04

    * - Deep Learning AMI Neuron JAX 0.11.2 (Ubuntu 26.04)
      - /aws/service/neuron/dlami/jax-0.11.2/ubuntu-26.04

    * - Deep Learning AMI Neuron PyTorch Inference vLLM 0.32.0.1.4.0 (Ubuntu 24.04)
      - /aws/service/neuron/dlami/pytorch-inference-vllm-0.32.0.1.4.0/ubuntu-24.04

    * - Deep Learning AMI Neuron PyTorch Inference vLLM 0.32.0.1.4.0 (Ubuntu 26.04)
      - /aws/service/neuron/dlami/pytorch-inference-vllm-0.32.0.1.4.0/ubuntu-26.04

    * - Deep Learning AMI Neuron PyTorch Inference vLLM Omni 0.32.0.0.4.0 (Ubuntu 24.04)
      - /aws/service/neuron/dlami/pytorch-inference-vllm-omni-0.32.0.0.4.0/ubuntu-24.04

    * - Deep Learning AMI Neuron torch-neuronx 2.14.3.1 (Ubuntu 24.04)
      - /aws/service/neuron/dlami/torch-neuronx-2.14.3.1/ubuntu-24.04

    * - Deep Learning AMI Neuron torch-neuronx 2.14.3.1 (Ubuntu 26.04)
      - /aws/service/neuron/dlami/torch-neuronx-2.14.3.1/ubuntu-26.04

    * - Deep Learning Base Neuron AMI (Amazon Linux 2023)
      - /aws/service/neuron/dlami/base/amazon-linux-2023

    * - Deep Learning Base Neuron AMI (Ubuntu 24.04)
      - /aws/service/neuron/dlami/base/ubuntu-24.04

    * - Deep Learning Base Neuron AMI (Ubuntu 26.04)
      - /aws/service/neuron/dlami/base/ubuntu-26.04


For example to find the latest DLAMI id for Multi-Framework DLAMI (Ubuntu 24.04) you can use the following:

.. code-block::

    aws ssm get-parameter \
    --region us-east-1 \
    --name /aws/service/neuron/dlami/multi-framework/ubuntu-24.04/latest/image_id \
    --query "Parameter.Value" \
    --output text


You can find all available parameters supported in Neuron DLAMis via CLI

.. code-block::
    
    aws ssm get-parameters-by-path \
    --region us-east-1 \
    --path /aws/service/neuron \
    --recursive


You can also view the SSM parameters supported in Neuron through AWS parameter store by selecting the "Neuron" service.



Use SSM Parameter to launch instance directly via CLI
"""""""""""""""""""""""""""""""""""""""""""""""""""""

You can use the AWS CLI to resolve the latest DLAMI ID and launch an instance in a single command. This is particularly useful for scripting and automation workflows.

The following command launches a Trn2 instance using the vLLM 0.32.0.1.4.0 single-framework DLAMI.


.. code-block::

    aws ec2 run-instances \
    --region us-east-1 \
    --image-id resolve:ssm:/aws/service/neuron/dlami/pytorch-inference-vllm-0.32.0.1.4.0/ubuntu-24.04/latest/image_id \
    --count 1 \
    --instance-type trn2.48xlarge \
    --key-name <my-key-pair> \
    --security-groups <my-security-group>



Use SSM alias in EC2 launch templates
"""""""""""""""""""""""""""""""""""""

SSM Parameters can be used directly in EC2 launch templates, enabling your Auto Scaling groups to automatically use the latest AMI IDs without requiring updates to launch templates or creating new versions each time an AMI ID changes. This significantly simplifies AMI lifecycle management in production environments.

For more information, see: https://docs.aws.amazon.com/autoscaling/ec2/userguide/using-systems-manager-parameters.html


Finding a DLAMI for a specific Neuron SDK version
""""""""""""""""""""""""""""""""""""""""""""""""""

Each Neuron DLAMI includes the SDK version in its description. To find DLAMIs associated with a specific Neuron SDK release, use the ``describe-images`` command with a description filter:

.. code-block::

    aws ec2 describe-images \
      --owners amazon \
      --filters "Name=name,Values=Deep Learning *Neuron*" \
                "Name=description,Values=*Neuron SDK 2.34.1*" \
      --query 'Images[].{Name:Name, ImageId:ImageId}' \
      --output table \
      --region us-east-1

Replace ``2.34.1`` with the desired SDK version. This is useful for finding DLAMIs from previous releases when a specific DLAMI type is no longer published in newer releases.

Starting with Neuron 2.34.1, the results include both x86_64 and Arm64 DLAMIs. To list only one architecture, add ``"Name=architecture,Values=x86_64"`` (or ``arm64``) to the ``--filters``.

The SDK version also appears in each DLAMI's name (format: ``<DLAMI name> (<OS>) SDK <version> <build-date>``), so you can filter on ``Name=name`` instead if you prefer:

.. code-block::

    aws ec2 describe-images \
      --owners amazon \
      --filters "Name=name,Values=Deep Learning *Neuron* SDK 2.34.1 *" \
      --query 'Images[].{Name:Name, ImageId:ImageId}' \
      --output table \
      --region us-east-1

----

Other Resources
---------------

Learn more about AWS Deep Learning AMIs and Systems Manager:

* `AWS Deep Learning AMI Developer Guide <https://docs.aws.amazon.com/dlami/latest/devguide/what-is-dlami.html>`_
* `AWS DLAMI Release Notes <https://docs.aws.amazon.com/dlami/latest/devguide/appendix-ami-release-notes.html>`_
* `AWS Systems Manager Parameter Store <https://docs.aws.amazon.com/systems-manager/latest/userguide/systems-manager-parameter-store.html>`_
* :doc:`Neuron DLAMI Release Notes </release-notes/components/dlamis>`
