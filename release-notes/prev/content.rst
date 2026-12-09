.. meta::
   :description: Packages, libraries, and artifacts (with versions) shipped in previous AWS Neuron 2.x SDK releases for Trainium and Inferentia instances.
   :date-modified: 2026-12-01
   :keywords: AWS Neuron, previous releases, release artifacts, packages, versions, Trainium, Inferentia

.. _pre-release-content:

Previous release artifacts (Neuron 2.x)
=======================================

.. contents:: Table of contents
   :local:
   :depth: 1


This page contains component and library package versions for prior releases.

* **Current release**: :doc:`Neuron 2.34.0 </release-notes/2.34.0>`
* **Previous release**: :doc:`Neuron 2.33.1 </release-notes/prev/2.33.1>`

.. _neuron-2.33.1-artifacts:

Neuron 2.33.1 (11/10/2026)
---------------------------

Trn1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.33.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.35.49.0
   Driver                              aws-neuronx-dkms-2.31.8.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.25.12.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-14.09.x
   OCI                                 aws-neuronx-oci-hook-2.19.74.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.35.33.0
   System Tools                        aws-neuronx-tools-2.33.38.0
   Jax                                 jax_neuronx-0.10.0.1.0.15472
   Framework                           libneuronxla-3.0.12293.0
   Neuron Agentic Development          neuron_agentic_development-1.4
   Compiler                            neuronx-cc-2.28.7631.0
   NKI                                 nki-0.7.0
   nrtpy                               nrtpy-2.35.33
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.15.32035
   PyTorch                             torch-xla-2.11.0
   PyTorch                             torch-xla-2.12.0
   PyTorch                             torch-xla-2.13.0

Trn1 supported Python versions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: text

   List of packages in Neuron 2.33.1:

   Package                                        Supported Python Versions
   jax_neuronx-0.10.0.1.0.15472                      3.11, 3.12, 3.13, 3.14
   libneuronxla-3.0.12293.0                          3.11, 3.12, 3.13, 3.14
   neuron_agentic_development-1.4                    3.11, 3.12, 3.13, 3.14
   neuronx-cc-2.28.7631.0                            3.11, 3.12, 3.13, 3.14
   nki-0.7.0                                         3.11, 3.12, 3.13, 3.14
   nrtpy-2.35.33                                     3.11, 3.12, 3.13, 3.14
   torch-neuronx-2.9.0.2.15.32035                    3.11, 3.12, 3.13
   torch-xla-2.11.0                                  3.11, 3.12, 3.13, 3.14
   torch-xla-2.12.0                                  3.11, 3.12, 3.13, 3.14
   torch-xla-2.13.0                                  3.11, 3.12, 3.13, 3.14

Trn2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.33.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.35.49.0
   Driver                              aws-neuronx-dkms-2.31.8.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-14.09.x
   OCI                                 aws-neuronx-oci-hook-2.19.74.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.35.33.0
   System Tools                        aws-neuronx-tools-2.33.38.0
   Jax                                 jax_neuronx-0.10.0.1.0.15472
   Framework                           libneuronxla-3.0.12293.0
   PyTorch                             libtorch_neuronx_lite-2.11.0.1.0.4089
   PyTorch                             libtorch_neuronx_lite-2.12.0.1.0.4089
   PyTorch                             libtorch_neuronx_lite-2.13.0.1.0.4089
   Neuron Agentic Development          neuron_agentic_development-1.4
   Compiler                            neuronx-cc-2.28.7631.0
   NKI                                 nki-0.7.0
   nrtpy                               nrtpy-2.35.33
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.15.32035
   Torch Neuron (native PyTorch)       torch-neuronx-2.13.3.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.14.3.0
   PyTorch                             torch-xla-2.11.0
   PyTorch                             torch-xla-2.12.0
   PyTorch                             torch-xla-2.13.0
   PyTorch                             torchtitan-0.2.2+neuron.1
   vllm-neuron                         vllm-neuron-0.29.0.1.2.0
   vllm-omni-neuron                    vllm-omni-neuron-0.29.0.0.2.0

Trn2 supported Python versions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: text

   List of packages in Neuron 2.33.1:

   Package                                        Supported Python Versions
   jax_neuronx-0.10.0.1.0.15472                      3.11, 3.12, 3.13, 3.14
   libneuronxla-3.0.12293.0                          3.11, 3.12, 3.13, 3.14
   libtorch_neuronx_lite-2.11.0.1.0.4089             3.11, 3.12, 3.13, 3.14
   libtorch_neuronx_lite-2.12.0.1.0.4089             3.11, 3.12, 3.13, 3.14
   libtorch_neuronx_lite-2.13.0.1.0.4089             3.11, 3.12, 3.13, 3.14
   neuron_agentic_development-1.4                    3.11, 3.12, 3.13, 3.14
   neuronx-cc-2.28.7631.0                            3.11, 3.12, 3.13, 3.14
   nki-0.7.0                                         3.11, 3.12, 3.13, 3.14
   nrtpy-2.35.33                                     3.11, 3.12, 3.13, 3.14
   torch-neuronx-2.9.0.2.15.32035                    3.11, 3.12, 3.13
   torch-neuronx-2.13.3.0                            3.12, 3.13, 3.14
   torch-neuronx-2.14.3.0                            3.12, 3.13, 3.14
   torch-xla-2.11.0                                  3.11, 3.12, 3.13, 3.14
   torch-xla-2.12.0                                  3.11, 3.12, 3.13, 3.14
   torch-xla-2.13.0                                  3.11, 3.12, 3.13, 3.14
   torchtitan-0.2.2+neuron.1                         3.12, 3.13, 3.14
   vllm-neuron-0.29.0.1.2.0                          3.11, 3.12, 3.13, 3.14
   vllm-omni-neuron-0.29.0.0.2.0                     3.11, 3.12, 3.13, 3.14

Trn3 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.33.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.35.49.0
   Driver                              aws-neuronx-dkms-2.31.8.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-14.09.x
   OCI                                 aws-neuronx-oci-hook-2.19.74.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.35.33.0
   System Tools                        aws-neuronx-tools-2.33.38.0
   Jax                                 jax_neuronx-0.10.0.1.0.15472
   Framework                           libneuronxla-3.0.12293.0
   PyTorch                             libtorch_neuronx_lite-2.11.0.1.0.4089
   PyTorch                             libtorch_neuronx_lite-2.12.0.1.0.4089
   PyTorch                             libtorch_neuronx_lite-2.13.0.1.0.4089
   Neuron Agentic Development          neuron_agentic_development-1.4
   Compiler                            neuronx-cc-2.28.7631.0
   NKI                                 nki-0.7.0
   nrtpy                               nrtpy-2.35.33
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.15.32035
   Torch Neuron (native PyTorch)       torch-neuronx-2.13.3.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.14.3.0
   PyTorch                             torch-xla-2.11.0
   PyTorch                             torch-xla-2.12.0
   PyTorch                             torch-xla-2.13.0
   PyTorch                             torchtitan-0.2.2+neuron.1
   vllm-neuron                         vllm-neuron-0.29.0.1.2.0
   vllm-omni-neuron                    vllm-omni-neuron-0.29.0.0.2.0

Trn3 supported Python versions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: text

   List of packages in Neuron 2.33.1:

   Package                                        Supported Python Versions
   jax_neuronx-0.10.0.1.0.15472                      3.11, 3.12, 3.13, 3.14
   libneuronxla-3.0.12293.0                          3.11, 3.12, 3.13, 3.14
   libtorch_neuronx_lite-2.11.0.1.0.4089             3.11, 3.12, 3.13, 3.14
   libtorch_neuronx_lite-2.12.0.1.0.4089             3.11, 3.12, 3.13, 3.14
   libtorch_neuronx_lite-2.13.0.1.0.4089             3.11, 3.12, 3.13, 3.14
   neuron_agentic_development-1.4                    3.11, 3.12, 3.13, 3.14
   neuronx-cc-2.28.7631.0                            3.11, 3.12, 3.13, 3.14
   nki-0.7.0                                         3.11, 3.12, 3.13, 3.14
   nrtpy-2.35.33                                     3.11, 3.12, 3.13, 3.14
   torch-neuronx-2.9.0.2.15.32035                    3.11, 3.12, 3.13
   torch-neuronx-2.13.3.0                            3.12, 3.13, 3.14
   torch-neuronx-2.14.3.0                            3.12, 3.13, 3.14
   torch-xla-2.11.0                                  3.11, 3.12, 3.13, 3.14
   torch-xla-2.12.0                                  3.11, 3.12, 3.13, 3.14
   torch-xla-2.13.0                                  3.11, 3.12, 3.13, 3.14
   torchtitan-0.2.2+neuron.1                         3.12, 3.13, 3.14
   vllm-neuron-0.29.0.1.2.0                          3.11, 3.12, 3.13, 3.14
   vllm-omni-neuron-0.29.0.0.2.0                     3.11, 3.12, 3.13, 3.14

Inf2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.33.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.35.49.0
   Driver                              aws-neuronx-dkms-2.31.8.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.25.12.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-14.09.x
   OCI                                 aws-neuronx-oci-hook-2.19.74.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.35.33.0
   System Tools                        aws-neuronx-tools-2.33.38.0
   Jax                                 jax_neuronx-0.10.0.1.0.15472
   Framework                           libneuronxla-3.0.12293.0
   Neuron Agentic Development          neuron_agentic_development-1.4
   Compiler                            neuronx-cc-2.28.7631.0
   NKI                                 nki-0.7.0
   nrtpy                               nrtpy-2.35.33
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.15.32035
   PyTorch                             torch-xla-2.11.0
   PyTorch                             torch-xla-2.12.0
   PyTorch                             torch-xla-2.13.0

Inf2 supported Python versions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: text

   List of packages in Neuron 2.33.1:

   Package                                        Supported Python Versions
   jax_neuronx-0.10.0.1.0.15472                      3.11, 3.12, 3.13, 3.14
   libneuronxla-3.0.12293.0                          3.11, 3.12, 3.13, 3.14
   neuron_agentic_development-1.4                    3.11, 3.12, 3.13, 3.14
   neuronx-cc-2.28.7631.0                            3.11, 3.12, 3.13, 3.14
   nki-0.7.0                                         3.11, 3.12, 3.13, 3.14
   nrtpy-2.35.33                                     3.11, 3.12, 3.13, 3.14
   torch-neuronx-2.9.0.2.15.32035                    3.11, 3.12, 3.13
   torch-xla-2.11.0                                  3.11, 3.12, 3.13, 3.14
   torch-xla-2.12.0                                  3.11, 3.12, 3.13, 3.14
   torch-xla-2.13.0                                  3.11, 3.12, 3.13, 3.14

Supported NumPy versions
^^^^^^^^^^^^^^^^^^^^^^^^

Neuron currently supports NumPy versions 2.X. Neuron continues to support NumPy versions >= 1.21.6, as well.

Supported vLLM versions
^^^^^^^^^^^^^^^^^^^^^^^

Neuron currently supports vLLM version 0.29.0. Both vLLM Neuron (``vllm-neuron`` 0.29.0.1.2.0) and vLLM Omni Neuron (``vllm-omni-neuron`` 0.29.0.0.2.0) are built on vLLM 0.29.0.

Supported Hugging Face Transformers versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

+----------------------------------+----------------------------------+
| Package                          | Supported Hugging Face           |
|                                  | Transformers versions            |
+==================================+==================================+
| torch-neuronx                    | >= 4.52                          |
+----------------------------------+----------------------------------+
| vllm                             | >= 4.56.0, < 5                   |
+----------------------------------+----------------------------------+

Supported Protobuf versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^

+----------------------------------+----------------------------------+
| Package                          | Supported Protobuf versions      |
+==================================+==================================+
| neuronx-cc                       | > 3                              |
+----------------------------------+----------------------------------+
| torch-neuronx                    | >= 3.20                          |
+----------------------------------+----------------------------------+
| jax-neuronx                      | >= 3.20                          |
+----------------------------------+----------------------------------+

.. _neuron-2.33.0-artifacts:

Neuron 2.33.0 (10/19/2026)
---------------------------

Trn1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.33.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.35.43.0
   Driver                              aws-neuronx-dkms-2.31.7.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.25.12.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-14.09.x
   OCI                                 aws-neuronx-oci-hook-2.19.65.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.35.30.0
   System Tools                        aws-neuronx-tools-2.33.38.0
   Jax                                 jax_neuronx-0.10.0.1.0.14198
   Framework                           libneuronxla-3.0.10135.0
   Neuron Agentic Development          neuron_agentic_development-1.4
   Compiler                            neuronx-cc-2.28.7631.0
   NKI                                 nki-0.7.0
   nrtpy                               nrtpy-2.35.30
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.15.32035
   PyTorch                             torch-xla-2.11.0
   PyTorch                             torch-xla-2.12.0
   PyTorch                             torch-xla-2.13.0

Trn1 supported Python versions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: text

   List of packages in Neuron 2.33.0:

   Package                                        Supported Python Versions
   jax_neuronx-0.10.0.1.0.14198                      3.11, 3.12, 3.13, 3.14
   libneuronxla-3.0.10135.0                          3.11, 3.12, 3.13, 3.14
   neuron_agentic_development-1.4                    3.11, 3.12, 3.13, 3.14
   neuronx-cc-2.28.7631.0                            3.11, 3.12, 3.13, 3.14
   nki-0.7.0                                         3.11, 3.12, 3.13, 3.14
   nrtpy-2.35.30                                     3.11, 3.12, 3.13, 3.14
   torch-neuronx-2.9.0.2.15.32035                    3.11, 3.12, 3.13
   torch-xla-2.11.0                                  3.11, 3.12, 3.13, 3.14
   torch-xla-2.12.0                                  3.11, 3.12, 3.13, 3.14
   torch-xla-2.13.0                                  3.11, 3.12, 3.13, 3.14

Trn2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.33.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.35.43.0
   Driver                              aws-neuronx-dkms-2.31.7.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-14.09.x
   OCI                                 aws-neuronx-oci-hook-2.19.65.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.35.30.0
   System Tools                        aws-neuronx-tools-2.33.38.0
   Jax                                 jax_neuronx-0.10.0.1.0.14198
   Framework                           libneuronxla-3.0.10135.0
   PyTorch                             libtorch_neuronx_lite-2.11.0.1.0.3112
   PyTorch                             libtorch_neuronx_lite-2.12.0.1.0.3112
   PyTorch                             libtorch_neuronx_lite-2.13.0.1.0.3112
   Neuron Agentic Development          neuron_agentic_development-1.4
   Compiler                            neuronx-cc-2.28.7631.0
   NKI                                 nki-0.7.0
   nrtpy                               nrtpy-2.35.30
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.15.32035
   Torch Neuron (native PyTorch)       torch-neuronx-2.13.3.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.14.3.0
   PyTorch                             torch-xla-2.11.0
   PyTorch                             torch-xla-2.12.0
   PyTorch                             torch-xla-2.13.0
   PyTorch                             torchtitan-0.2.2+neuron.1
   vllm-neuron                         vllm-neuron-0.29.0.1.2.0
   vllm-omni-neuron                    vllm-omni-neuron-0.29.0.0.2.0

Trn2 supported Python versions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: text

   List of packages in Neuron 2.33.0:

   Package                                        Supported Python Versions
   jax_neuronx-0.10.0.1.0.14198                      3.11, 3.12, 3.13, 3.14
   libneuronxla-3.0.10135.0                          3.11, 3.12, 3.13, 3.14
   libtorch_neuronx_lite-2.11.0.1.0.3112             3.11, 3.12, 3.13, 3.14
   libtorch_neuronx_lite-2.12.0.1.0.3112             3.11, 3.12, 3.13, 3.14
   libtorch_neuronx_lite-2.13.0.1.0.3112             3.11, 3.12, 3.13, 3.14
   neuron_agentic_development-1.4                    3.11, 3.12, 3.13, 3.14
   neuronx-cc-2.28.7631.0                            3.11, 3.12, 3.13, 3.14
   nki-0.7.0                                         3.11, 3.12, 3.13, 3.14
   nrtpy-2.35.30                                     3.11, 3.12, 3.13, 3.14
   torch-neuronx-2.9.0.2.15.32035                    3.11, 3.12, 3.13
   torch-neuronx-2.13.3.0                            3.12, 3.13, 3.14
   torch-neuronx-2.14.3.0                            3.12, 3.13, 3.14
   torch-xla-2.11.0                                  3.11, 3.12, 3.13, 3.14
   torch-xla-2.12.0                                  3.11, 3.12, 3.13, 3.14
   torch-xla-2.13.0                                  3.11, 3.12, 3.13, 3.14
   torchtitan-0.2.2+neuron.1                         3.12, 3.13, 3.14
   vllm-neuron-0.29.0.1.2.0                          3.11, 3.12, 3.13, 3.14
   vllm-omni-neuron-0.29.0.0.2.0                     3.11, 3.12, 3.13, 3.14

Trn3 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.33.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.35.43.0
   Driver                              aws-neuronx-dkms-2.31.7.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-14.09.x
   OCI                                 aws-neuronx-oci-hook-2.19.65.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.35.30.0
   System Tools                        aws-neuronx-tools-2.33.38.0
   Jax                                 jax_neuronx-0.10.0.1.0.14198
   Framework                           libneuronxla-3.0.10135.0
   PyTorch                             libtorch_neuronx_lite-2.11.0.1.0.3112
   PyTorch                             libtorch_neuronx_lite-2.12.0.1.0.3112
   PyTorch                             libtorch_neuronx_lite-2.13.0.1.0.3112
   Neuron Agentic Development          neuron_agentic_development-1.4
   Compiler                            neuronx-cc-2.28.7631.0
   NKI                                 nki-0.7.0
   nrtpy                               nrtpy-2.35.30
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.15.32035
   Torch Neuron (native PyTorch)       torch-neuronx-2.13.3.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.14.3.0
   PyTorch                             torch-xla-2.11.0
   PyTorch                             torch-xla-2.12.0
   PyTorch                             torch-xla-2.13.0
   PyTorch                             torchtitan-0.2.2+neuron.1
   vllm-neuron                         vllm-neuron-0.29.0.1.2.0
   vllm-omni-neuron                    vllm-omni-neuron-0.29.0.0.2.0

Trn3 supported Python versions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: text

   List of packages in Neuron 2.33.0:

   Package                                        Supported Python Versions
   jax_neuronx-0.10.0.1.0.14198                      3.11, 3.12, 3.13, 3.14
   libneuronxla-3.0.10135.0                          3.11, 3.12, 3.13, 3.14
   libtorch_neuronx_lite-2.11.0.1.0.3112             3.11, 3.12, 3.13, 3.14
   libtorch_neuronx_lite-2.12.0.1.0.3112             3.11, 3.12, 3.13, 3.14
   libtorch_neuronx_lite-2.13.0.1.0.3112             3.11, 3.12, 3.13, 3.14
   neuron_agentic_development-1.4                    3.11, 3.12, 3.13, 3.14
   neuronx-cc-2.28.7631.0                            3.11, 3.12, 3.13, 3.14
   nki-0.7.0                                         3.11, 3.12, 3.13, 3.14
   nrtpy-2.35.30                                     3.11, 3.12, 3.13, 3.14
   torch-neuronx-2.9.0.2.15.32035                    3.11, 3.12, 3.13
   torch-neuronx-2.13.3.0                            3.12, 3.13, 3.14
   torch-neuronx-2.14.3.0                            3.12, 3.13, 3.14
   torch-xla-2.11.0                                  3.11, 3.12, 3.13, 3.14
   torch-xla-2.12.0                                  3.11, 3.12, 3.13, 3.14
   torch-xla-2.13.0                                  3.11, 3.12, 3.13, 3.14
   torchtitan-0.2.2+neuron.1                         3.12, 3.13, 3.14
   vllm-neuron-0.29.0.1.2.0                          3.11, 3.12, 3.13, 3.14
   vllm-omni-neuron-0.29.0.0.2.0                     3.11, 3.12, 3.13, 3.14

Inf2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.33.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.35.43.0
   Driver                              aws-neuronx-dkms-2.31.7.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.25.12.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-14.09.x
   OCI                                 aws-neuronx-oci-hook-2.19.65.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.35.30.0
   System Tools                        aws-neuronx-tools-2.33.38.0
   Jax                                 jax_neuronx-0.10.0.1.0.14198
   Framework                           libneuronxla-3.0.10135.0
   Neuron Agentic Development          neuron_agentic_development-1.4
   Compiler                            neuronx-cc-2.28.7631.0
   NKI                                 nki-0.7.0
   nrtpy                               nrtpy-2.35.30
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.15.32035
   PyTorch                             torch-xla-2.11.0
   PyTorch                             torch-xla-2.12.0
   PyTorch                             torch-xla-2.13.0

Inf2 supported Python versions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: text

   List of packages in Neuron 2.33.0:

   Package                                        Supported Python Versions
   jax_neuronx-0.10.0.1.0.14198                      3.11, 3.12, 3.13, 3.14
   libneuronxla-3.0.10135.0                          3.11, 3.12, 3.13, 3.14
   neuron_agentic_development-1.4                    3.11, 3.12, 3.13, 3.14
   neuronx-cc-2.28.7631.0                            3.11, 3.12, 3.13, 3.14
   nki-0.7.0                                         3.11, 3.12, 3.13, 3.14
   nrtpy-2.35.30                                     3.11, 3.12, 3.13, 3.14
   torch-neuronx-2.9.0.2.15.32035                    3.11, 3.12, 3.13
   torch-xla-2.11.0                                  3.11, 3.12, 3.13, 3.14
   torch-xla-2.12.0                                  3.11, 3.12, 3.13, 3.14
   torch-xla-2.13.0                                  3.11, 3.12, 3.13, 3.14

Supported NumPy versions
^^^^^^^^^^^^^^^^^^^^^^^^

Neuron currently supports NumPy versions 2.X. Neuron continues to support NumPy versions >= 1.21.6, as well.

Supported vLLM versions
^^^^^^^^^^^^^^^^^^^^^^^

Neuron currently supports vLLM version 0.29.0. Both vLLM Neuron (``vllm-neuron`` 0.29.0.1.2.0) and vLLM Omni Neuron (``vllm-omni-neuron`` 0.29.0.0.2.0) are built on vLLM 0.29.0.

Supported Hugging Face Transformers versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

+----------------------------------+----------------------------------+
| Package                          | Supported Hugging Face           |
|                                  | Transformers versions            |
+==================================+==================================+
| torch-neuronx                    | >= 4.52                          |
+----------------------------------+----------------------------------+
| vllm                             | >= 4.56.0, < 5                   |
+----------------------------------+----------------------------------+

Supported Protobuf versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^

+----------------------------------+----------------------------------+
| Package                          | Supported Protobuf versions      |
+==================================+==================================+
| neuronx-cc                       | > 3                              |
+----------------------------------+----------------------------------+
| torch-neuronx                    | >= 3.20                          |
+----------------------------------+----------------------------------+
| jax-neuronx                      | >= 3.20                          |
+----------------------------------+----------------------------------+

.. _neuron-2.32.0-artifacts:

Neuron 2.32.0 — vLLM Neuron Beta (08/13/2026)
----------------------------------------------

Trn2/Trn3 packages
^^^^^^^^^^^^^^^^^^

Base packages are the same as Neuron 2.32.0. Additional packages compatible with Neuron 2.32.0:

.. code-block:: text

   Component                           Package
   vllm-neuron                         vllm_neuron-0.24.0.1.1.0+e8242a9-py3-none-any.whl

Neuron 2.32.0 (08/17/2026)
---------------------------

Trn1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.32.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.34.10.0
   Driver                              aws-neuronx-dkms-2.30.2.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.24.1.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-14.09.x
   OCI                                 aws-neuronx-oci-hook-2.18.25.0
   Runtime Library                     aws-neuronx-runtime-lib-2.34.10.0
   System Tools                        aws-neuronx-tools-2.32.28.0
   Jax                                 jax_neuronx-0.10.0.1.0.11459
   Framework                           libneuronxla-3.0.5356.0
   Neuron Agentic Development          neuron_agentic_development-1.3
   Compiler                            neuronx-cc-2.27.5334.0
   NKI                                 nki-0.6.0
   nrtpy                               nrtpy-2.34.10
   TensorBoard                         tensorboard-plugin-neuronx-2.0.918.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.15.32035
   PyTorch                             torch-xla-2.11.0
   PyTorch                             torch-xla-2.12.0

Trn2/Trn3 packages
^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.32.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.34.10.0
   Driver                              aws-neuronx-dkms-2.30.2.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-14.09.x
   OCI                                 aws-neuronx-oci-hook-2.18.25.0
   Runtime Library                     aws-neuronx-runtime-lib-2.34.10.0
   System Tools                        aws-neuronx-tools-2.32.28.0
   Jax                                 jax_neuronx-0.10.0.1.0.11459
   Framework                           libneuronxla-3.0.5356.0
   PyTorch                             libtorch_neuronx_lite-2.11.0.1.0.1284
   PyTorch                             libtorch_neuronx_lite-2.12.0.1.0.1284
   Neuron Agentic Development          neuron_agentic_development-1.3
   Compiler                            neuronx-cc-2.27.5334.0
   NKI                                 nki-0.6.0
   nrtpy                               nrtpy-2.34.10
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.15.32035
   PyTorch                             torch-xla-2.11.0
   PyTorch                             torch-xla-2.12.0
   vllm-neuron                         vllm-neuron-0.24.0.1.1.0


Inf2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.32.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.34.10.0
   Driver                              aws-neuronx-dkms-2.30.2.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.24.1.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-14.09.x
   OCI                                 aws-neuronx-oci-hook-2.18.25.0
   Runtime Library                     aws-neuronx-runtime-lib-2.34.10.0
   System Tools                        aws-neuronx-tools-2.32.28.0
   Jax                                 jax_neuronx-0.10.0.1.0.11459
   Framework                           libneuronxla-3.0.5356.0
   Neuron Agentic Development          neuron_agentic_development-1.3
   Compiler                            neuronx-cc-2.27.5334.0
   NKI                                 nki-0.6.0
   nrtpy                               nrtpy-2.34.10
   TensorBoard                         tensorboard-plugin-neuronx-2.0.918.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.15.32035
   PyTorch                             torch-xla-2.11.0
   PyTorch                             torch-xla-2.12.0

Inf1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.32.0:

   Component                           Package
   OCI                                 aws-neuronx-oci-hook-2.18.25.0
   System Tools                        aws-neuronx-tools-2.32.28.0
   MXNet                               mx_neuron-1.8.0.2.4.147.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.24.0.0
   Perf Tools                          neuronperf-1.8.93.0
   PyTorch                             torch-neuron-1.13.1.2.11.13.0

Supported Python Versions for Inf1 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.32.0:

   Package                                        Supported Python Versions
   mx_neuron-1.8.0.2.4.147.0                         3.9, 3.10
   mxnet_neuron-1.5.1.1.10.0.0                       3.9, 3.10
   neuron-cc-1.24.0.0                                3.9, 3.10
   neuronperf-1.8.93.0                               3.9, 3.10
   torch-neuron-1.13.1.2.11.13.0                     3.9, 3.10

Supported Python Versions for Inf2/Trn1/Trn2/Trn3 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.32.0:

   Package                                        Supported Python Versions
   jax_neuronx-0.10.0.1.0.11459                      3.11, 3.12, 3.13
   libneuronxla-3.0.5356.0                           3.11, 3.12, 3.13
   neuron_agentic_development-1.3                    3.11, 3.12, 3.13
   neuronx-cc-2.27.5334.0                            3.11, 3.12, 3.13
   nki-0.6.0                                         3.11, 3.12, 3.13
   nrtpy-2.34.10                                     3.11, 3.12, 3.13
   torch-neuronx-2.9.0.2.15.32035                    3.11, 3.12, 3.13
   torch-xla-2.11.0                                  3.11, 3.12, 3.13
   torch-xla-2.12.0                                  3.11, 3.12, 3.13

Supported NumPy Versions
^^^^^^^^^^^^^^^^^^^^^^^^

Neuron currently supports NumPy versions 2.X. Neuron continues to support NumPy versions >= 1.21.6, as well.

Supported vLLM Versions
^^^^^^^^^^^^^^^^^^^^^^^

Neuron currently supports vLLM version 0.16.0.

Supported Hugging Face Transformers Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Hugging Face           |
|                                  | Transformers Versions            |
+==================================+==================================+
| torch-neuronx                    | >= 4.52                          |
+----------------------------------+----------------------------------+
| neuronx-distributed-inference    | == 4.57.*                        |
+----------------------------------+----------------------------------+
| vllm                             | >= 4.56.0, < 5                   |
+----------------------------------+----------------------------------+

Supported Protobuf Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Protobuf versions      |
+==================================+==================================+
| neuronx-cc                       | > 3                              |
+----------------------------------+----------------------------------+
| torch-neuronx                    | >= 3.20                          |
+----------------------------------+----------------------------------+
| jax-neuronx                      | >= 3.20                          |
+----------------------------------+----------------------------------+
| torch-neuron                     | < 3.20                           |
+----------------------------------+----------------------------------+
| neuronx-distributed              | >= 3.20                          |
+----------------------------------+----------------------------------+
| tensorflow-neuronx               | < 3.20                           |
+----------------------------------+----------------------------------+
| tensorflow-neuron                | < 3.20                           |
+----------------------------------+----------------------------------+


.. _neuron-2.31.1-artifacts:

Neuron 2.31.1 (08/12/2026)
---------------------------

Trn1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.31.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.33.10.0
   Driver                              aws-neuronx-dkms-2.29.0.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.23.11.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-14.09.x
   OCI                                 aws-neuronx-oci-hook-2.17.30.0
   Runtime Library                     aws-neuronx-runtime-lib-2.33.10.0
   System Tools                        aws-neuronx-tools-2.31.15.0
   Jax                                 jax_neuronx-0.10.0.1.0.10466
   Framework                           libneuronxla-2.2.17544.0
   Framework                           libneuronxla-3.0.3854.0
   Neuron Agentic Development          neuron_agentic_development-1.2
   Compiler                            neuronx-cc-2.26.6360.0
   Neuron Distributed                  neuronx_distributed-0.19.28492
   Neuron Distributed Inference        neuronx_distributed_inference-0.10.18399
   NKI                                 nki-0.5.0
   TensorBoard                         tensorboard-plugin-neuronx-2.0.918.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.15.32035
   PyTorch                             torch-xla-2.10.0
   PyTorch                             torch-xla-2.11.0
   PyTorch                             torch-xla-2.12.0

Trn2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.31.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.33.10.0
   Driver                              aws-neuronx-dkms-2.29.0.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-14.09.x
   OCI                                 aws-neuronx-oci-hook-2.17.30.0
   Runtime Library                     aws-neuronx-runtime-lib-2.33.10.0
   System Tools                        aws-neuronx-tools-2.31.15.0
   Jax                                 jax_neuronx-0.10.0.1.0.10466
   PyTorch                             libtorch_neuronx_lite-2.10.0.1.0.696
   PyTorch                             libtorch_neuronx_lite-2.11.0.1.0.696
   PyTorch                             libtorch_neuronx_lite-2.12.0.1.0.696
   Neuron Agentic Development          neuron_agentic_development-1.2
   Compiler                            neuronx-cc-2.26.6360.0
   Neuron Distributed                  neuronx_distributed-0.19.28492
   Neuron Distributed Inference        neuronx_distributed_inference-0.10.18399
   NKI                                 nki-0.5.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.15.32035
   PyTorch                             torch-xla-2.10.0
   PyTorch                             torch-xla-2.11.0
   PyTorch                             torch-xla-2.12.0
   vllm-neuron                         vllm-neuron-0.21.0.1.0.0


Inf2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.31.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.33.10.0
   Driver                              aws-neuronx-dkms-2.29.0.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.23.11.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-14.09.x
   OCI                                 aws-neuronx-oci-hook-2.17.30.0
   Runtime Library                     aws-neuronx-runtime-lib-2.33.10.0
   System Tools                        aws-neuronx-tools-2.31.15.0
   Jax                                 jax_neuronx-0.10.0.1.0.10466
   Framework                           libneuronxla-2.2.17544.0
   Framework                           libneuronxla-3.0.3854.0
   Neuron Agentic Development          neuron_agentic_development-1.2
   Compiler                            neuronx-cc-2.26.6360.0
   Neuron Distributed                  neuronx_distributed-0.19.28492
   Neuron Distributed Inference        neuronx_distributed_inference-0.10.18399
   NKI                                 nki-0.5.0
   TensorBoard                         tensorboard-plugin-neuronx-2.0.918.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.15.32035
   PyTorch                             torch-xla-2.10.0
   PyTorch                             torch-xla-2.11.0
   PyTorch                             torch-xla-2.12.0

Inf1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.31.1:

   Component                           Package
   OCI                                 aws-neuronx-oci-hook-2.17.30.0
   System Tools                        aws-neuronx-tools-2.31.15.0
   MXNet                               mx_neuron-1.8.0.2.4.147.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.24.0.0
   Perf Tools                          neuronperf-1.8.93.0
   PyTorch                             torch-neuron-1.13.1.2.11.13.0

Supported Python Versions for Inf1 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.31.1:

   Package                                        Supported Python Versions
   mx_neuron-1.8.0.2.4.147.0                         3.9, 3.10
   mxnet_neuron-1.5.1.1.10.0.0                       3.9, 3.10
   neuron-cc-1.24.0.0                                3.9, 3.10
   neuronperf-1.8.93.0                               3.9, 3.10
   torch-neuron-1.13.1.2.11.13.0                     3.9, 3.10

Supported Python Versions for Inf2/Trn1/Trn2 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.31.1:

   Package                                        Supported Python Versions
   jax_neuronx-0.10.0.1.0.10466                      3.11, 3.12, 3.13
   libneuronxla-2.2.17544.0                          3.11, 3.12, 3.13
   libneuronxla-3.0.3854.0                           3.11, 3.12, 3.13
   neuron_agentic_development-1.2                    3.11, 3.12, 3.13
   neuronx-cc-2.26.6360.0                            3.11, 3.12, 3.13
   neuronx_distributed-0.19.28492                    3.11, 3.12, 3.13
   neuronx_distributed_inference-0.10.18399          3.11, 3.12, 3.13
   nki-0.5.0                                         3.11, 3.12, 3.13
   torch-neuronx-2.9.0.2.15.32035                    3.11, 3.12, 3.13
   torch-xla-2.10.0                                  3.11, 3.12, 3.13
   torch-xla-2.11.0                                  3.11, 3.12, 3.13
   torch-xla-2.12.0                                  3.11, 3.12, 3.13

Supported NumPy Versions
^^^^^^^^^^^^^^^^^^^^^^^^

Neuron currently supports NumPy versions 2.X. Neuron continues to support NumPy versions >= 1.21.6, as well.

Supported vLLM Versions
^^^^^^^^^^^^^^^^^^^^^^^

Neuron currently supports vLLM version 0.16.0.

Supported Hugging Face Transformers Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Hugging Face           |
|                                  | Transformers Versions            |
+==================================+==================================+
| torch-neuronx                    | >= 4.52                          |
+----------------------------------+----------------------------------+
| neuronx-distributed-inference    | == 4.57.*                        |
+----------------------------------+----------------------------------+
| vllm                             | >= 4.56.0, < 5                   |
+----------------------------------+----------------------------------+

Supported Protobuf Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Protobuf versions      |
+==================================+==================================+
| neuronx-cc                       | > 3                              |
+----------------------------------+----------------------------------+
| torch-neuronx                    | >= 3.20                          |
+----------------------------------+----------------------------------+
| jax-neuronx                      | >= 3.20                          |
+----------------------------------+----------------------------------+
| torch-neuron                     | < 3.20                           |
+----------------------------------+----------------------------------+
| neuronx-distributed              | >= 3.20                          |
+----------------------------------+----------------------------------+
| tensorflow-neuronx               | < 3.20                           |
+----------------------------------+----------------------------------+
| tensorflow-neuron                | < 3.20                           |
+----------------------------------+----------------------------------+


.. _neuron-2.30.0-artifacts:

Neuron 2.30.0 (05/21/2026)
---------------------------


Trn1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.30.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.32.28.0
   Driver                              aws-neuronx-dkms-2.28.0.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.23.11.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-14.09.x
   OCI                                 aws-neuronx-oci-hook-2.16.36.0
   Runtime Library                     aws-neuronx-runtime-lib-2.32.31.0
   System Tools                        aws-neuronx-tools-2.30.10.0
   Jax                                 jax_neuronx-0.10.0.1.0.9913
   Framework                           libneuronxla-2.2.16974.0
   Framework                           libneuronxla-3.0.2891.0
   Neuron Agentic Development          neuron_agentic_development-1.1
   Compiler                            neuronx-cc-2.25.3371.0
   Neuron Distributed                  neuronx_distributed-0.19.28093
   Neuron Distributed Inference        neuronx_distributed_inference-0.10.17970
   NKI                                 nki-0.4.0
   TensorBoard                         tensorboard-plugin-neuronx-2.0.918.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.14.27725
   PyTorch                             torch-xla-2.10.0

Trn2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.30.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.32.28.0
   Driver                              aws-neuronx-dkms-2.28.0.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-14.09.x
   OCI                                 aws-neuronx-oci-hook-2.16.36.0
   Runtime Library                     aws-neuronx-runtime-lib-2.32.31.0
   System Tools                        aws-neuronx-tools-2.30.10.0
   Jax                                 jax_neuronx-0.10.0.1.0.9913
   PyTorch                             libtorch_neuronx_lite-2.10.0.1.0.239
   Neuron Agentic Development          neuron_agentic_development-1.1
   Compiler                            neuronx-cc-2.25.3371.0
   Neuron Distributed                  neuronx_distributed-0.19.28093
   Neuron Distributed Inference        neuronx_distributed_inference-0.10.17970
   NKI                                 nki-0.4.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.14.27725
   PyTorch                             torch-xla-2.10.0


Inf2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.30.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.32.28.0
   Driver                              aws-neuronx-dkms-2.28.0.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.23.11.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-14.09.x
   OCI                                 aws-neuronx-oci-hook-2.16.36.0
   Runtime Library                     aws-neuronx-runtime-lib-2.32.31.0
   System Tools                        aws-neuronx-tools-2.30.10.0
   Jax                                 jax_neuronx-0.10.0.1.0.9913
   Framework                           libneuronxla-2.2.16974.0
   Framework                           libneuronxla-3.0.2891.0
   Neuron Agentic Development          neuron_agentic_development-1.1
   Compiler                            neuronx-cc-2.25.3371.0
   Neuron Distributed                  neuronx_distributed-0.19.28093
   Neuron Distributed Inference        neuronx_distributed_inference-0.10.17970
   NKI                                 nki-0.4.0
   TensorBoard                         tensorboard-plugin-neuronx-2.0.918.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.14.27725
   PyTorch                             torch-xla-2.10.0

Inf1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.30.0:

   Component                           Package
   OCI                                 aws-neuronx-oci-hook-2.16.36.0
   System Tools                        aws-neuronx-tools-2.30.10.0
   MXNet                               mx_neuron-1.8.0.2.4.147.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.24.0.0
   Perf Tools                          neuronperf-1.8.93.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   PyTorch                             torch-neuron-1.13.1.2.11.13.0

Supported Python Versions for Inf1 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.30.0:

   Package                                        Supported Python Versions
   mx_neuron-1.8.0.2.4.147.0                         3.9, 3.10
   mxnet_neuron-1.5.1.1.10.0.0                       3.9, 3.10
   neuron-cc-1.24.0.0                                3.9, 3.10
   neuronperf-1.8.93.0                               3.9, 3.10
   tensorflow-neuronx-2.10.1.2.1.0                   3.10, 3.11, 3.12
   tensorflow-neuronx-2.8.4.2.1.0                    3.10, 3.11, 3.12
   tensorflow-neuronx-2.9.3.2.1.0                    3.10, 3.11, 3.12
   torch-neuron-1.13.1.2.11.13.0                     3.9, 3.10

Supported Python Versions for Inf2/Trn1/Trn2 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.30.0:

   Package                                        Supported Python Versions
   jax_neuronx-0.10.0.1.0.9913                       3.11, 3.12, 3.13
   libneuronxla-2.2.16974.0                          3.11, 3.12, 3.13
   libneuronxla-3.0.2891.0                           3.11, 3.12, 3.13
   neuron_agentic_development-1.1                    3.11, 3.12, 3.13
   neuronx-cc-2.25.3371.0                            3.11, 3.12, 3.13
   neuronx_distributed-0.19.28093                    3.11, 3.12, 3.13
   neuronx_distributed_inference-0.10.17970          3.11, 3.12, 3.13
   nki-0.4.0                                         3.11, 3.12, 3.13
   torch-neuronx-2.9.0.2.14.27725                    3.11, 3.12, 3.13
   torch-xla-2.10.0                                  3.11, 3.12

Supported NumPy Versions
^^^^^^^^^^^^^^^^^^^^^^^^

Neuron currently supports NumPy versions 2.X. Neuron continues to support NumPy versions >= 1.21.6, as well.

Supported vLLM Versions
^^^^^^^^^^^^^^^^^^^^^^^

Neuron currently supports vLLM version 0.16.0.

Supported Hugging Face Transformers Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Hugging Face           |
|                                  | Transformers Versions            |
+==================================+==================================+
| torch-neuronx                    | >= 4.52                          |
+----------------------------------+----------------------------------+
| neuronx-distributed-inference    | >= 4.57                          |
+----------------------------------+----------------------------------+
| vllm                             | >= 4.56.0, < 5                   |
+----------------------------------+----------------------------------+

Supported Protobuf Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Protobuf versions      |
+==================================+==================================+
| neuronx-cc                       | > 3                              |
+----------------------------------+----------------------------------+
| torch-neuronx                    | >= 3.20                          |
+----------------------------------+----------------------------------+
| jax-neuronx                      | >= 3.20                          |
+----------------------------------+----------------------------------+
| torch-neuron                     | < 3.20                           |
+----------------------------------+----------------------------------+
| neuronx-distributed              | >= 3.20                          |
+----------------------------------+----------------------------------+
| tensorflow-neuronx               | < 3.20                           |
+----------------------------------+----------------------------------+
| tensorflow-neuron                | < 3.20                           |
+----------------------------------+----------------------------------+


.. _neuron-2.29.1-artifacts:

Neuron 2.29.1 (04/29/2026)
---------------------------


Trn1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.29.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.31.24.0
   Driver                              aws-neuronx-dkms-2.27.4.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.21.2.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-14.09.x
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.29.147.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.29.147.0
   OCI                                 aws-neuronx-oci-hook-2.15.13.0
   Runtime Library                     aws-neuronx-runtime-lib-2.31.24.0
   System Tools                        aws-neuronx-tools-2.29.22.0
   Jax                                 jax_neuronx-0.7.0.1.0.8181
   Framework                           libneuronxla-2.2.16408.0
   Neuron Agentic Development          neuron_agentic_development-1.0
   Compiler                            neuronx-cc-2.24.8799.0
   Compiler                            neuronx-cc-stubs-2.24.8799.0
   Neuron Distributed                  neuronx_distributed-0.18.27753
   Neuron Distributed Inference        neuronx_distributed_inference-0.9.17334
   NKI                                 nki-0.3.0
   TensorBoard                         tensorboard-plugin-neuronx-2.0.918.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.13.26312

Trn2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.29.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.31.24.0
   Driver                              aws-neuronx-dkms-2.27.4.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-14.09.x
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.29.147.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.29.147.0
   OCI                                 aws-neuronx-oci-hook-2.15.13.0
   Runtime Library                     aws-neuronx-runtime-lib-2.31.24.0
   System Tools                        aws-neuronx-tools-2.29.22.0
   Jax                                 jax_neuronx-0.7.0.1.0.8181
   Neuron Agentic Development          neuron_agentic_development-1.0
   Compiler                            neuronx-cc-2.24.8799.0
   Compiler                            neuronx-cc-stubs-2.24.8799.0
   Neuron Distributed                  neuronx_distributed-0.18.27753
   Neuron Distributed Inference        neuronx_distributed_inference-0.9.17334
   NKI                                 nki-0.3.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.13.26312


Inf2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.29.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.31.24.0
   Driver                              aws-neuronx-dkms-2.27.4.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.21.2.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-14.09.x
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.29.147.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.29.147.0
   OCI                                 aws-neuronx-oci-hook-2.15.13.0
   Runtime Library                     aws-neuronx-runtime-lib-2.31.24.0
   System Tools                        aws-neuronx-tools-2.29.22.0
   Jax                                 jax_neuronx-0.7.0.1.0.8181
   Framework                           libneuronxla-2.2.16408.0
   Neuron Agentic Development          neuron_agentic_development-1.0
   Compiler                            neuronx-cc-2.24.8799.0
   Compiler                            neuronx-cc-stubs-2.24.8799.0
   Neuron Distributed                  neuronx_distributed-0.18.27753
   Neuron Distributed Inference        neuronx_distributed_inference-0.9.17334
   NKI                                 nki-0.3.0
   TensorBoard                         tensorboard-plugin-neuronx-2.0.918.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.13.26312

Inf1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.29.1:

   Component                           Package
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.29.147.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.29.147.0
   OCI                                 aws-neuronx-oci-hook-2.15.13.0
   System Tools                        aws-neuronx-tools-2.29.22.0
   MXNet                               mx_neuron-1.8.0.2.4.147.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.24.0.0
   Perf Tools                          neuronperf-1.8.93.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   PyTorch                             torch-neuron-1.13.1.2.11.13.0

Supported Python Versions for Inf1 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.29.1:

   Package                                        Supported Python Versions
   mx_neuron-1.8.0.2.4.147.0                         3.9, 3.10
   mxnet_neuron-1.5.1.1.10.0.0                       3.9, 3.10
   neuron-cc-1.24.0.0                                3.9, 3.10
   neuronperf-1.8.93.0                               3.9, 3.10
   tensorflow-neuronx-2.10.1.2.1.0                   3.10, 3.11, 3.12
   tensorflow-neuronx-2.8.4.2.1.0                    3.10, 3.11, 3.12
   tensorflow-neuronx-2.9.3.2.1.0                    3.10, 3.11, 3.12
   torch-neuron-1.13.1.2.11.13.0                     3.9, 3.10

Supported Python Versions for Inf2/Trn1/Trn2 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.29.1:

   Package                                        Supported Python Versions
   jax_neuronx-0.7.0.1.0.8181                        3.10, 3.11, 3.12
   libneuronxla-2.2.16408.0                          3.10, 3.11, 3.12
   neuron_agentic_development-1.0                    3.10, 3.11, 3.12
   neuronx-cc-2.24.8799.0                            3.10, 3.11, 3.12
   neuronx-cc-stubs-2.24.8799.0                      3.10, 3.11, 3.12
   neuronx_distributed-0.18.27753                    3.10, 3.11, 3.12
   neuronx_distributed_inference-0.9.17334           3.10, 3.11, 3.12
   nki-0.3.0                                         3.10, 3.11, 3.12
   torch-neuronx-2.9.0.2.13.26312                    3.10, 3.11, 3.12

Supported NumPy Versions
^^^^^^^^^^^^^^^^^^^^^^^^

Neuron currently supports NumPy versions 2.X. Neuron continues to support NumPy versions >= 1.21.6, as well.

Supported vLLM Versions
^^^^^^^^^^^^^^^^^^^^^^^

Neuron currently supports vLLM version 0.16.0.

Supported Hugging Face Transformers Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Hugging Face           |
|                                  | Transformers Versions            |
+==================================+==================================+
| torch-neuronx                    | >= 4.52                          |
+----------------------------------+----------------------------------+
| neuronx-distributed-inference    | >= 4.57                          |
+----------------------------------+----------------------------------+
| vllm                             | >= 4.56.0, < 5                   |
+----------------------------------+----------------------------------+

Supported Protobuf Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Protobuf versions      |
+==================================+==================================+
| neuronx-cc                       | > 3                              |
+----------------------------------+----------------------------------+
| torch-neuronx                    | >= 3.20                          |
+----------------------------------+----------------------------------+
| jax-neuronx                      | >= 3.20                          |
+----------------------------------+----------------------------------+
| torch-neuron                     | < 3.20                           |
+----------------------------------+----------------------------------+
| neuronx-distributed              | >= 3.20                          |
+----------------------------------+----------------------------------+
| tensorflow-neuronx               | < 3.20                           |
+----------------------------------+----------------------------------+
| tensorflow-neuron                | < 3.20                           |
+----------------------------------+----------------------------------+


.. _neuron-2.29.0-artifacts:

Neuron 2.29.0 (04/09/2026)
---------------------------


Trn1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.29.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.31.24.0
   Driver                              aws-neuronx-dkms-2.27.4.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.21.2.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-14.09.x
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.29.147.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.29.147.0
   OCI                                 aws-neuronx-oci-hook-2.15.13.0
   Runtime Library                     aws-neuronx-runtime-lib-2.31.24.0
   System Tools                        aws-neuronx-tools-2.29.18.0
   Jax                                 jax_neuronx-0.7.0.1.0.8181
   Framework                           libneuronxla-2.2.16408.0
   Compiler                            neuronx-cc-2.24.5133.0
   Compiler                            neuronx-cc-stubs-2.24.5133.0
   Neuron Distributed                  neuronx_distributed-0.18.27753
   Neuron Distributed Inference        neuronx_distributed_inference-0.9.17334
   NKI                                 nki-0.3.0
   TensorBoard                         tensorboard-plugin-neuronx-2.0.918.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.13.24727

Trn2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.29.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.31.24.0
   Driver                              aws-neuronx-dkms-2.27.4.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-14.09.x
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.29.147.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.29.147.0
   OCI                                 aws-neuronx-oci-hook-2.15.13.0
   Runtime Library                     aws-neuronx-runtime-lib-2.31.24.0
   System Tools                        aws-neuronx-tools-2.29.18.0
   Jax                                 jax_neuronx-0.7.0.1.0.8181
   Compiler                            neuronx-cc-2.24.5133.0
   Compiler                            neuronx-cc-stubs-2.24.5133.0
   Neuron Distributed                  neuronx_distributed-0.18.27753
   Neuron Distributed Inference        neuronx_distributed_inference-0.9.17334
   NKI                                 nki-0.3.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.13.24727


Inf2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.29.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.31.24.0
   Driver                              aws-neuronx-dkms-2.27.4.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.21.2.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-14.09.x
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.29.147.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.29.147.0
   OCI                                 aws-neuronx-oci-hook-2.15.13.0
   Runtime Library                     aws-neuronx-runtime-lib-2.31.24.0
   System Tools                        aws-neuronx-tools-2.29.18.0
   Jax                                 jax_neuronx-0.7.0.1.0.8181
   Framework                           libneuronxla-2.2.16408.0
   Compiler                            neuronx-cc-2.24.5133.0
   Compiler                            neuronx-cc-stubs-2.24.5133.0
   Neuron Distributed                  neuronx_distributed-0.18.27753
   Neuron Distributed Inference        neuronx_distributed_inference-0.9.17334
   NKI                                 nki-0.3.0
   TensorBoard                         tensorboard-plugin-neuronx-2.0.918.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.13.24727

Inf1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.29.0:

   Component                           Package
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.29.147.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.29.147.0
   OCI                                 aws-neuronx-oci-hook-2.15.13.0
   System Tools                        aws-neuronx-tools-2.29.18.0
   MXNet                               mx_neuron-1.8.0.2.4.147.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.24.0.0
   Perf Tools                          neuronperf-1.8.93.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   PyTorch                             torch-neuron-1.13.1.2.11.13.0

Supported Python Versions for Inf1 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.29.0:

   Package                                        Supported Python Versions
   mx_neuron-1.8.0.2.4.147.0                         3.9, 3.10
   mxnet_neuron-1.5.1.1.10.0.0                       3.9, 3.10
   neuron-cc-1.24.0.0                                3.9, 3.10
   neuronperf-1.8.93.0                               3.9, 3.10
   tensorflow-neuronx-2.10.1.2.1.0                   3.10, 3.11, 3.12
   tensorflow-neuronx-2.8.4.2.1.0                    3.10, 3.11, 3.12
   tensorflow-neuronx-2.9.3.2.1.0                    3.10, 3.11, 3.12
   torch-neuron-1.13.1.2.11.13.0                     3.9, 3.10

Supported Python Versions for Inf2/Trn1/Trn2 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.29.0:

   Package                                        Supported Python Versions
   jax_neuronx-0.7.0.1.0.8181                        3.10, 3.11, 3.12
   libneuronxla-2.2.16408.0                          3.10, 3.11, 3.12
   neuronx-cc-2.24.5133.0                            3.10, 3.11, 3.12
   neuronx-cc-stubs-2.24.5133.0                      3.10, 3.11, 3.12
   neuronx_distributed-0.18.27753                    3.10, 3.11, 3.12
   neuronx_distributed_inference-0.9.17334           3.10, 3.11, 3.12
   nki-0.3.0                                         3.10, 3.11, 3.12
   torch-neuronx-2.9.0.2.13.24727                    3.10, 3.11, 3.12

Supported NumPy Versions
^^^^^^^^^^^^^^^^^^^^^^^^

Neuron currently supports NumPy versions 2.X. Neuron continues to support NumPy versions >= 1.21.6, as well.

Supported vLLM Versions
^^^^^^^^^^^^^^^^^^^^^^^

Neuron currently supports vLLM version 0.16.0.

Supported Hugging Face Transformers Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Hugging Face           |
|                                  | Transformers Versions            |
+==================================+==================================+
| torch-neuronx                    | >= 4.52                          |
+----------------------------------+----------------------------------+
| neuronx-distributed-inference    | >= 4.57                          |
+----------------------------------+----------------------------------+
| vllm                             | >= 4.56.0, < 5                   |
+----------------------------------+----------------------------------+

Supported Protobuf Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Protobuf versions      |
+==================================+==================================+
| neuronx-cc                       | > 3                              |
+----------------------------------+----------------------------------+
| torch-neuronx                    | >= 3.20                          |
+----------------------------------+----------------------------------+
| jax-neuronx                      | >= 3.20                          |
+----------------------------------+----------------------------------+
| torch-neuron                     | < 3.20                           |
+----------------------------------+----------------------------------+
| neuronx-distributed              | >= 3.20                          |
+----------------------------------+----------------------------------+
| tensorflow-neuronx               | < 3.20                           |
+----------------------------------+----------------------------------+
| tensorflow-neuron                | < 3.20                           |
+----------------------------------+----------------------------------+

.. _neuron-2.28.1-artifacts:

Neuron 2.28.1 (03/13/2026)
---------------------------

Trn1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.28.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.30.59.0
   Driver                              aws-neuronx-dkms-2.26.10.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.20.7.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.20.1.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.29.71.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.29.71.0
   OCI                                 aws-neuronx-oci-hook-2.14.102.0
   Runtime Library                     aws-neuronx-runtime-lib-2.30.51.0
   System Tools                        aws-neuronx-tools-2.28.23.0
   Jax                                 jax_neuronx-0.7.0.1.0.7584
   Framework                           libneuronxla-2.2.15515.0
   Compiler                            neuronx-cc-2.23.6484.0
   Compiler                            neuronx-cc-stubs-2.23.6484.0
   Neuron Distributed                  neuronx_distributed-0.17.26814
   Neuron Distributed Training         neuronx_distributed_training-1.7.0
   Neuron Distributed Inference        neuronx_distributed_inference-0.8.16251
   NKI                                 nki-0.2.0
   TensorBoard                         tensorboard-plugin-neuronx-2.0.918.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.12.22436
   Torch Neuron (native PyTorch)       torch-neuronx-2.7.0.2.12.22436
   Torch Neuron (native PyTorch)       torch-neuronx-2.8.0.2.12.22436

Trn2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.28.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.30.59.0
   Driver                              aws-neuronx-dkms-2.26.10.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.20.7.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.20.1.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.29.71.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.29.71.0
   OCI                                 aws-neuronx-oci-hook-2.14.102.0
   Runtime Library                     aws-neuronx-runtime-lib-2.30.51.0
   System Tools                        aws-neuronx-tools-2.28.23.0
   Compiler                            neuronx-cc-2.23.6484.0
   Compiler                            neuronx-cc-stubs-2.23.6484.0
   Neuron Distributed                  neuronx_distributed-0.17.26814
   Neuron Distributed Training         neuronx_distributed_training-1.7.0
   Neuron Distributed Inference        neuronx_distributed_inference-0.8.16251
   NKI                                 nki-0.2.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.12.22436
   Torch Neuron (native PyTorch)       torch-neuronx-2.7.0.2.12.22436
   Torch Neuron (native PyTorch)       torch-neuronx-2.8.0.2.12.22436


Inf2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.28.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.30.59.0
   Driver                              aws-neuronx-dkms-2.26.10.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.20.7.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.20.1.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.29.71.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.29.71.0
   OCI                                 aws-neuronx-oci-hook-2.14.102.0
   Runtime Library                     aws-neuronx-runtime-lib-2.30.51.0
   System Tools                        aws-neuronx-tools-2.28.23.0
   Jax                                 jax_neuronx-0.7.0.1.0.7584
   Framework                           libneuronxla-2.2.15515.0
   Compiler                            neuronx-cc-2.23.6484.0
   Compiler                            neuronx-cc-stubs-2.23.6484.0
   Neuron Distributed                  neuronx_distributed-0.17.26814
   Neuron Distributed Inference        neuronx_distributed_inference-0.8.16251
   NKI                                 nki-0.2.0
   TensorBoard                         tensorboard-plugin-neuronx-2.0.918.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.12.22436
   Torch Neuron (native PyTorch)       torch-neuronx-2.7.0.2.12.22436
   Torch Neuron (native PyTorch)       torch-neuronx-2.8.0.2.12.22436

Inf1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.28.1:

   Component                           Package
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.29.71.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.29.71.0
   OCI                                 aws-neuronx-oci-hook-2.14.102.0
   System Tools                        aws-neuronx-tools-2.28.23.0
   MXNet                               mx_neuron-1.8.0.2.4.147.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.24.0.0
   Perf Tools                          neuronperf-1.8.93.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuron-2.10.1.2.12.2.0
   PyTorch                             torch-neuron-1.13.1.2.11.13.0

Supported Python Versions for Inf1 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.28.1:

   Package                                        Supported Python Versions
   mx_neuron-1.8.0.2.4.147.0                         3.9, 3.10
   mxnet_neuron-1.5.1.1.10.0.0                       3.9, 3.10
   neuron-cc-1.24.0.0                                3.9, 3.10
   neuronperf-1.8.93.0                               3.9, 3.10
   tensorflow-neuron-2.10.1.2.12.2.0                 3.9, 3.10
   torch-neuron-1.13.1.2.11.13.0                     3.9, 3.10

Supported Python Versions for Inf2/Trn1/Trn2 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.28.1:

   Package                                        Supported Python Versions
   jax_neuronx-0.7.0.1.0.7584                        3.10, 3.11, 3.12
   libneuronxla-2.2.15515.0                          3.10, 3.11, 3.12
   neuronx-cc-2.23.6484.0                            3.10, 3.11, 3.12
   neuronx-cc-stubs-2.23.6484.0                      3.10, 3.11, 3.12
   neuronx_distributed-0.17.26814                    3.10, 3.11, 3.12
   neuronx_distributed_inference-0.8.16251           3.10, 3.11, 3.12
   nki-0.2.0                                         3.10, 3.11, 3.12
   tensorflow-neuronx-2.10.1.2.1.0                   3.10, 3.11, 3.12
   torch-neuronx-2.9.0.2.12.22436                    3.10, 3.11, 3.12
   torch-neuronx-2.7.0.2.12.22436                    3.10, 3.11
   torch-neuronx-2.8.0.2.12.22436                    3.10, 3.11, 3.12

Supported NumPy Versions
^^^^^^^^^^^^^^^^^^^^^^^^

Neuron currently supports NumPy versions 2.X. Neuron continues to support NumPy versions >= 1.21.6, as well.

Supported vLLM Versions
^^^^^^^^^^^^^^^^^^^^^^^

Neuron currently supports vLLM version 0.13.0.

Supported Hugging Face Transformers Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Hugging Face           |
|                                  | Transformers Versions            |
+==================================+==================================+
| torch-neuronx                    | >= 4.52                          |
+----------------------------------+----------------------------------+
| neuronx-distributed-inference    | >= 4.57                          |
+----------------------------------+----------------------------------+
| vllm                             | >= 4.56.0, < 5                   |
+----------------------------------+----------------------------------+

Supported Protobuf Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Protobuf versions      |
+==================================+==================================+
| neuronx-cc                       | > 3                              |
+----------------------------------+----------------------------------+
| torch-neuronx                    | >= 3.20                          |
+----------------------------------+----------------------------------+
| torch-neuron                     | < 3.20                           |
+----------------------------------+----------------------------------+
| neuronx-distributed              | >= 3.20                          |
+----------------------------------+----------------------------------+
| tensorflow-neuronx               | < 3.20                           |
+----------------------------------+----------------------------------+
| tensorflow-neuron                | < 3.20                           |
+----------------------------------+----------------------------------+

.. _neuron-2.28.0-artifacts:

Neuron 2.28.0 (02/26/2026)
---------------------------

Trn1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.28.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.30.59.0
   Driver                              aws-neuronx-dkms-2.26.5.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.20.4.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.20.1.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.29.71.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.29.71.0
   OCI                                 aws-neuronx-oci-hook-2.14.102.0
   Runtime Library                     aws-neuronx-runtime-lib-2.30.51.0
   System Tools                        aws-neuronx-tools-2.28.23.0
   Jax                                 jax_neuronx-0.7.0.1.0.7584
   Framework                           libneuronxla-2.2.15515.0
   Compiler                            neuronx-cc-2.23.6484.0
   Compiler                            neuronx-cc-stubs-2.23.6484.0
   Neuron Distributed                  neuronx_distributed-0.17.26814
   Neuron Distributed Training         neuronx_distributed_training-1.7.0
   Neuron Distributed Inference        neuronx_distributed_inference-0.8.16251
   NKI                                 nki-0.2.0
   TensorBoard                         tensorboard-plugin-neuronx-2.0.918.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.12.22436
   Torch Neuron (native PyTorch)       torch-neuronx-2.7.0.2.12.22436
   Torch Neuron (native PyTorch)       torch-neuronx-2.8.0.2.12.22436

Trn2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.28.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.30.59.0
   Driver                              aws-neuronx-dkms-2.26.5.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.20.4.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.20.1.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.29.71.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.29.71.0
   OCI                                 aws-neuronx-oci-hook-2.14.102.0
   Runtime Library                     aws-neuronx-runtime-lib-2.30.51.0
   System Tools                        aws-neuronx-tools-2.28.23.0
   Compiler                            neuronx-cc-2.23.6484.0
   Compiler                            neuronx-cc-stubs-2.23.6484.0
   Neuron Distributed                  neuronx_distributed-0.17.26814
   Neuron Distributed Training         neuronx_distributed_training-1.7.0
   Neuron Distributed Inference        neuronx_distributed_inference-0.8.16251
   NKI                                 nki-0.2.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.12.22436
   Torch Neuron (native PyTorch)       torch-neuronx-2.7.0.2.12.22436
   Torch Neuron (native PyTorch)       torch-neuronx-2.8.0.2.12.22436


Inf2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.28.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.30.59.0
   Driver                              aws-neuronx-dkms-2.26.5.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.20.4.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.20.1.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.29.71.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.29.71.0
   OCI                                 aws-neuronx-oci-hook-2.14.102.0
   Runtime Library                     aws-neuronx-runtime-lib-2.30.51.0
   System Tools                        aws-neuronx-tools-2.28.23.0
   Jax                                 jax_neuronx-0.7.0.1.0.7584
   Framework                           libneuronxla-2.2.15515.0
   Compiler                            neuronx-cc-2.23.6484.0
   Compiler                            neuronx-cc-stubs-2.23.6484.0
   Neuron Distributed                  neuronx_distributed-0.17.26814
   Neuron Distributed Inference        neuronx_distributed_inference-0.8.16251
   NKI                                 nki-0.2.0
   TensorBoard                         tensorboard-plugin-neuronx-2.0.918.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.12.22436
   Torch Neuron (native PyTorch)       torch-neuronx-2.7.0.2.12.22436
   Torch Neuron (native PyTorch)       torch-neuronx-2.8.0.2.12.22436

Inf1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.28.0:

   Component                           Package
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.29.71.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.29.71.0
   OCI                                 aws-neuronx-oci-hook-2.14.102.0
   System Tools                        aws-neuronx-tools-2.28.23.0
   MXNet                               mx_neuron-1.8.0.2.4.147.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.24.0.0
   Perf Tools                          neuronperf-1.8.93.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuron-2.10.1.2.12.2.0
   PyTorch                             torch-neuron-1.13.1.2.11.13.0

Supported Python Versions for Inf1 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.28.0:

   Package                                        Supported Python Versions
   mx_neuron-1.8.0.2.4.147.0                         3.9, 3.10
   mxnet_neuron-1.5.1.1.10.0.0                       3.9, 3.10
   neuron-cc-1.24.0.0                                3.9, 3.10
   neuronperf-1.8.93.0                               3.9, 3.10
   tensorflow-neuron-2.10.1.2.12.2.0                 3.9, 3.10
   torch-neuron-1.13.1.2.11.13.0                     3.9, 3.10

Supported Python Versions for Inf2/Trn1/Trn2 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.28.0:

   Package                                        Supported Python Versions
   jax_neuronx-0.7.0.1.0.7584                        3.10, 3.11, 3.12
   libneuronxla-2.2.15515.0                          3.10, 3.11, 3.12
   neuronx-cc-2.23.6484.0                            3.10, 3.11, 3.12
   neuronx-cc-stubs-2.23.6484.0                      3.10, 3.11, 3.12
   neuronx_distributed-0.17.26814                    3.10, 3.11, 3.12
   neuronx_distributed_inference-0.8.16251           3.10, 3.11, 3.12
   nki-0.2.0                                         3.10, 3.11, 3.12
   tensorflow-neuronx-2.10.1.2.1.0                   3.10, 3.11, 3.12
   torch-neuronx-2.9.0.2.12.22436                    3.10, 3.11, 3.12
   torch-neuronx-2.7.0.2.12.22436                    3.10, 3.11
   torch-neuronx-2.8.0.2.12.22436                    3.10, 3.11, 3.12

Supported NumPy Versions
^^^^^^^^^^^^^^^^^^^^^^^^

Neuron currently supports NumPy versions 2.X. Neuron continues to support NumPy versions >= 1.21.6, as well.

Supported vLLM Versions
^^^^^^^^^^^^^^^^^^^^^^^

Neuron currently supports vLLM version 0.13.0.

Supported Hugging Face Transformers Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Hugging Face           |
|                                  | Transformers Versions            |
+==================================+==================================+
| torch-neuronx                    | >= 4.52                          |
+----------------------------------+----------------------------------+
| neuronx-distributed-inference    | >= 4.57                          |
+----------------------------------+----------------------------------+
| vllm                             | >= 4.56.0, < 5                   |
+----------------------------------+----------------------------------+

Supported Protobuf Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Protobuf versions      |
+==================================+==================================+
| neuronx-cc                       | > 3                              |
+----------------------------------+----------------------------------+
| torch-neuronx                    | >= 3.20                          |
+----------------------------------+----------------------------------+
| torch-neuron                     | < 3.20                           |
+----------------------------------+----------------------------------+
| neuronx-distributed              | >= 3.20                          |
+----------------------------------+----------------------------------+
| tensorflow-neuronx               | < 3.20                           |
+----------------------------------+----------------------------------+
| tensorflow-neuron                | < 3.20                           |
+----------------------------------+----------------------------------+

.. _neuron-2.27.1-artifacts:

Neuron 2.27.1 (01/14/2026)
---------------------------

Trn1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.27.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.29.41.0
   Driver                              aws-neuronx-dkms-2.25.4.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.19.2.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.19.1.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.29.16.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.29.16.0
   OCI                                 aws-neuronx-oci-hook-2.13.52.0
   Runtime Library                     aws-neuronx-runtime-lib-2.29.40.0
   System Tools                        aws-neuronx-tools-2.27.33.0
   Jax                                 jax_neuronx-0.7.0.1.0.7377
   Framework                           libneuronxla-2.2.14584.0
   Compiler                            neuronx-cc-2.22.12471.0
   Compiler                            neuronx-cc-stubs-2.22.12471.0
   Neuron Distributed                  neuronx_distributed-0.16.25997
   Neuron Distributed Training         neuronx_distributed_training-1.7.0
   Neuron Distributed Inference        neuronx_distributed_inference-0.7.15063
   NKI                                 nki-0.1.0
   TensorBoard                         tensorboard-plugin-neuronx-2.0.918.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.11.19912
   Torch Neuron (native PyTorch)       torch-neuronx-2.7.0.2.11.19912
   Torch Neuron (native PyTorch)       torch-neuronx-2.8.0.2.11.19912

Trn2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.27.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.29.41.0
   Driver                              aws-neuronx-dkms-2.25.4.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.19.2.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.19.1.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.29.16.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.29.16.0
   OCI                                 aws-neuronx-oci-hook-2.13.52.0
   Runtime Library                     aws-neuronx-runtime-lib-2.29.40.0
   System Tools                        aws-neuronx-tools-2.27.33.0
   Compiler                            neuronx-cc-2.22.12471.0
   Compiler                            neuronx-cc-stubs-2.22.12471.0
   Neuron Distributed                  neuronx_distributed-0.16.25997
   Neuron Distributed Training         neuronx_distributed_training-1.7.0
   Neuron Distributed Inference        neuronx_distributed_inference-0.7.15063
   NKI                                 nki-0.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.11.19912
   Torch Neuron (native PyTorch)       torch-neuronx-2.7.0.2.11.19912
   Torch Neuron (native PyTorch)       torch-neuronx-2.8.0.2.11.19912


Inf2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.27.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.29.41.0
   Driver                              aws-neuronx-dkms-2.25.4.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.19.2.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.19.1.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.29.16.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.29.16.0
   OCI                                 aws-neuronx-oci-hook-2.13.52.0
   Runtime Library                     aws-neuronx-runtime-lib-2.29.40.0
   System Tools                        aws-neuronx-tools-2.27.33.0
   Jax                                 jax_neuronx-0.7.0.1.0.7377
   Framework                           libneuronxla-2.2.14584.0
   Compiler                            neuronx-cc-2.22.12471.0
   Compiler                            neuronx-cc-stubs-2.22.12471.0
   Neuron Distributed                  neuronx_distributed-0.16.25997
   Neuron Distributed Inference        neuronx_distributed_inference-0.7.15063
   NKI                                 nki-0.1.0
   TensorBoard                         tensorboard-plugin-neuronx-2.0.918.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.11.19912
   Torch Neuron (native PyTorch)       torch-neuronx-2.7.0.2.11.19912
   Torch Neuron (native PyTorch)       torch-neuronx-2.8.0.2.11.19912

Inf1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.27.1:

   Component                           Package
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.29.16.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.29.16.0
   OCI                                 aws-neuronx-oci-hook-2.13.52.0
   System Tools                        aws-neuronx-tools-2.27.33.0
   MXNet                               mx_neuron-1.8.0.2.4.147.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.24.0.0
   Perf Tools                          neuronperf-1.8.93.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuron-2.10.1.2.12.2.0
   PyTorch                             torch-neuron-1.13.1.2.11.13.0

Supported Python Versions for Inf1 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.27.1:

   Package                                        Supported Python Versions
   mx_neuron-1.8.0.2.4.147.0                         3.9, 3.10
   mxnet_neuron-1.5.1.1.10.0.0                       3.9, 3.10
   neuron-cc-1.24.0.0                                3.9, 3.10
   neuronperf-1.8.93.0                               3.9, 3.10
   tensorflow-neuron-2.10.1.2.12.2.0                 3.9, 3.10
   torch-neuron-1.13.1.2.11.13.0                     3.9, 3.10

Supported Python Versions for Inf2/Trn1/Trn2 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.27.1:

   Package                                        Supported Python Versions
   jax_neuronx-0.7.0.1.0.7377                        3.10, 3.11, 3.12
   libneuronxla-2.2.14584.0                          3.10, 3.11, 3.12
   neuronx-cc-2.22.12471.0                           3.10, 3.11, 3.12
   neuronx-cc-stubs-2.22.12471.0                     3.10, 3.11, 3.12
   neuronx_distributed-0.16.25997                    3.10, 3.11, 3.12
   neuronx_distributed_inference-0.7.15063           3.10, 3.11, 3.12
   nki-0.1.0                                         3.10, 3.11, 3.12
   tensorflow-neuronx-2.10.1.2.1.0                   3.10, 3.11, 3.12
   torch-neuronx-2.9.0.2.11.19912                    3.10, 3.11, 3.12
   torch-neuronx-2.7.0.2.11.19912                    3.10, 3.11
   torch-neuronx-2.8.0.2.11.19912                    3.10, 3.11, 3.12

Supported NumPy Versions
^^^^^^^^^^^^^^^^^^^^^^^^
Neuron currently supports NumPy versions 2.X. Neuron continues to support NumPy versions >= 1.21.6, as well.

Supported Hugging Face Transformers Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Hugging Face           |
|                                  | Transformers Versions            |
+==================================+==================================+
| torch-neuronx                    | < 4.35 and >=4.37.2              |
+----------------------------------+----------------------------------+
| neuronx-distributed - Llama      | 4.31                             |
| model class                      |                                  |
+----------------------------------+----------------------------------+
| neuronx-distributed - GPT NeoX   | 4.26                             |
| model class                      |                                  |
+----------------------------------+----------------------------------+
| neuronx-distributed - Bert model | 4.26                             |
| class                            |                                  |
+----------------------------------+----------------------------------+

Supported Protobuf Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Protobuf versions      |
+==================================+==================================+
| neuronx-cc                       | > 3                              |
+----------------------------------+----------------------------------+
| torch-neuronx                    | >= 3.20                          |
+----------------------------------+----------------------------------+
| torch-neuron                     | < 3.20                           |
+----------------------------------+----------------------------------+
| neuronx-distributed              | >= 3.20                          |
+----------------------------------+----------------------------------+
| tensorflow-neuronx               | < 3.20                           |
+----------------------------------+----------------------------------+
| tensorflow-neuron                | < 3.20                           |
+----------------------------------+----------------------------------+

.. _neuron-2.27.0-artifacts:

Neuron 2.27.0 (12/19/2025)
---------------------------

Trn1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.27.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.29.41.0
   Driver                              aws-neuronx-dkms-2.25.4.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.19.2.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.19.1.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.29.16.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.29.16.0
   OCI                                 aws-neuronx-oci-hook-2.13.52.0
   Runtime Library                     aws-neuronx-runtime-lib-2.29.40.0
   System Tools                        aws-neuronx-tools-2.27.33.0
   Jax                                 jax_neuronx-0.7.0.1.0.7377
   Framework                           libneuronxla-2.2.14584.0
   Compiler                            neuronx-cc-2.22.12471.0
   Compiler                            neuronx-cc-stubs-2.22.12471.0
   Neuron Distributed                  neuronx_distributed-0.16.25997
   Neuron Distributed Training         neuronx_distributed_training-1.7.0
   Neuron Distributed Inference        neuronx_distributed_inference-0.7.14366
   NKI                                 nki-0.1.0
   TensorBoard                         tensorboard-plugin-neuronx-2.0.918.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.11.19912
   Torch Neuron (native PyTorch)       torch-neuronx-2.7.0.2.11.19912
   Torch Neuron (native PyTorch)       torch-neuronx-2.8.0.2.11.19912

Trn2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.27.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.29.41.0
   Driver                              aws-neuronx-dkms-2.25.4.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.19.2.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.19.1.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.29.16.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.29.16.0
   OCI                                 aws-neuronx-oci-hook-2.13.52.0
   Runtime Library                     aws-neuronx-runtime-lib-2.29.40.0
   System Tools                        aws-neuronx-tools-2.27.33.0
   Compiler                            neuronx-cc-2.22.12471.0
   Compiler                            neuronx-cc-stubs-2.22.12471.0
   Neuron Distributed                  neuronx_distributed-0.16.25997
   Neuron Distributed Training         neuronx_distributed_training-1.7.0
   Neuron Distributed Inference        neuronx_distributed_inference-0.7.14366
   NKI                                 nki-0.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.11.19912
   Torch Neuron (native PyTorch)       torch-neuronx-2.7.0.2.11.19912
   Torch Neuron (native PyTorch)       torch-neuronx-2.8.0.2.11.19912


Inf2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.27.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.29.41.0
   Driver                              aws-neuronx-dkms-2.25.4.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.19.2.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.19.1.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.29.16.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.29.16.0
   OCI                                 aws-neuronx-oci-hook-2.13.52.0
   Runtime Library                     aws-neuronx-runtime-lib-2.29.40.0
   System Tools                        aws-neuronx-tools-2.27.33.0
   Jax                                 jax_neuronx-0.7.0.1.0.7377
   Framework                           libneuronxla-2.2.14584.0
   Compiler                            neuronx-cc-2.22.12471.0
   Compiler                            neuronx-cc-stubs-2.22.12471.0
   Neuron Distributed                  neuronx_distributed-0.16.25997
   Neuron Distributed Inference        neuronx_distributed_inference-0.7.14366
   NKI                                 nki-0.1.0
   TensorBoard                         tensorboard-plugin-neuronx-2.0.918.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.9.0.2.11.19912
   Torch Neuron (native PyTorch)       torch-neuronx-2.7.0.2.11.19912
   Torch Neuron (native PyTorch)       torch-neuronx-2.8.0.2.11.19912

Inf1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.27.0:

   Component                           Package
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.29.16.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.29.16.0
   OCI                                 aws-neuronx-oci-hook-2.13.52.0
   System Tools                        aws-neuronx-tools-2.27.33.0
   MXNet                               mx_neuron-1.8.0.2.4.147.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.24.0.0
   Perf Tools                          neuronperf-1.8.93.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuron-2.10.1.2.12.2.0
   PyTorch                             torch-neuron-1.13.1.2.11.13.0

Supported Python Versions for Inf1 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.27.0:

   Package                                        Supported Python Versions
   mx_neuron-1.8.0.2.4.147.0                         3.9, 3.10
   mxnet_neuron-1.5.1.1.10.0.0                       3.9, 3.10
   neuron-cc-1.24.0.0                                3.9, 3.10
   neuronperf-1.8.93.0                               3.9, 3.10
   tensorflow-neuron-2.10.1.2.12.2.0                 3.9, 3.10
   torch-neuron-1.13.1.2.11.13.0                     3.9, 3.10

Supported Python Versions for Inf2/Trn1/Trn2 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.27.0:

   Package                                        Supported Python Versions
   jax_neuronx-0.7.0.1.0.7377                        3.10, 3.11, 3.12
   libneuronxla-2.2.14584.0                          3.10, 3.11, 3.12
   neuronx-cc-2.22.12471.0                           3.10, 3.11, 3.12
   neuronx-cc-stubs-2.22.12471.0                     3.10, 3.11, 3.12
   neuronx_distributed-0.16.25997                    3.10, 3.11, 3.12
   neuronx_distributed_inference-0.7.14366           3.10, 3.11, 3.12
   nki-0.1.0                                         3.10, 3.11, 3.12
   tensorflow-neuronx-2.10.1.2.1.0                   3.10, 3.11, 3.12
   torch-neuronx-2.9.0.2.11.19912                    3.10, 3.11, 3.12
   torch-neuronx-2.7.0.2.11.19912                    3.10, 3.11
   torch-neuronx-2.8.0.2.11.19912                    3.10, 3.11, 3.12

Supported NumPy Versions
^^^^^^^^^^^^^^^^^^^^^^^^
Neuron currently supports NumPy versions 2.X. Neuron continues to support NumPy versions >= 1.21.6, as well.

Supported Hugging Face Transformers Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Hugging Face           |
|                                  | Transformers Versions            |
+==================================+==================================+
| torch-neuronx                    | < 4.35 and >=4.37.2              |
+----------------------------------+----------------------------------+
| neuronx-distributed - Llama      | 4.31                             |
| model class                      |                                  |
+----------------------------------+----------------------------------+
| neuronx-distributed - GPT NeoX   | 4.26                             |
| model class                      |                                  |
+----------------------------------+----------------------------------+
| neuronx-distributed - Bert model | 4.26                             |
| class                            |                                  |
+----------------------------------+----------------------------------+

Supported Protobuf Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Protobuf versions      |
+==================================+==================================+
| neuronx-cc                       | > 3                              |
+----------------------------------+----------------------------------+
| torch-neuronx                    | >= 3.20                          |
+----------------------------------+----------------------------------+
| torch-neuron                     | < 3.20                           |
+----------------------------------+----------------------------------+
| neuronx-distributed              | >= 3.20                          |
+----------------------------------+----------------------------------+
| tensorflow-neuronx               | < 3.20                           |
+----------------------------------+----------------------------------+
| tensorflow-neuron                | < 3.20                           |
+----------------------------------+----------------------------------+

.. _neuron-2.26.1-artifacts:

Neuron 2.26.1 (10/29/2025)
---------------------------

Trn1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.26.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.28.27.0
   Driver                              aws-neuronx-dkms-2.24.7.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.18.0.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.18.0.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.28.4.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.28.4.0
   OCI                                 aws-neuronx-oci-hook-2.12.36.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.28.23.0
   System Tools                        aws-neuronx-tools-2.26.14.0
   Jax                                 jax_neuronx-0.6.2.1.0.6446
   Framework                           libneuronxla-2.2.12677.0
   Compiler                            neuronx-cc-2.21.33363.0
   Compiler                            neuronx-cc-stubs-2.21.33363.0
   Neuron Distributed                  neuronx_distributed-0.15.22404
   Neuron Distributed Training         neuronx_distributed_training-1.6.0
   Neuron Distributed Inference        neuronx_distributed_inference-0.6.10598
   TensorBoard                         tensorboard-plugin-neuronx-2.0.837.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.6.0.2.10.16998
   Torch Neuron (native PyTorch)       torch-neuronx-2.7.0.2.10.16998
   Torch Neuron (native PyTorch)       torch-neuronx-2.8.0.2.10.16998
   Transformers Neuron                 transformers-neuronx-0.13.1315

Trn2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.26.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.28.27.0
   Driver                              aws-neuronx-dkms-2.24.7.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.18.0.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.18.0.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.28.4.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.28.4.0
   OCI                                 aws-neuronx-oci-hook-2.12.36.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.28.23.0
   System Tools                        aws-neuronx-tools-2.26.14.0
   Compiler                            neuronx-cc-2.21.33363.0
   Compiler                            neuronx-cc-stubs-2.21.33363.0
   Neuron Distributed                  neuronx_distributed-0.15.22404
   Neuron Distributed Training         neuronx_distributed_training-1.6.0
   Neuron Distributed Inference        neuronx_distributed_inference-0.6.10598
   Torch Neuron (native PyTorch)       torch-neuronx-2.6.0.2.10.16998
   Torch Neuron (native PyTorch)       torch-neuronx-2.7.0.2.10.16998
   Torch Neuron (native PyTorch)       torch-neuronx-2.8.0.2.10.16998


Inf2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.26.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.28.27.0
   Driver                              aws-neuronx-dkms-2.24.7.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.18.0.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.18.0.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.28.4.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.28.4.0
   OCI                                 aws-neuronx-oci-hook-2.12.36.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.28.23.0
   System Tools                        aws-neuronx-tools-2.26.14.0
   Jax                                 jax_neuronx-0.6.2.1.0.6446
   Framework                           libneuronxla-2.2.12677.0
   Compiler                            neuronx-cc-2.21.33363.0
   Compiler                            neuronx-cc-stubs-2.21.33363.0
   Neuron Distributed                  neuronx_distributed-0.15.22404
   Neuron Distributed Inference        neuronx_distributed_inference-0.6.10598
   TensorBoard                         tensorboard-plugin-neuronx-2.0.837.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.6.0.2.10.16998
   Torch Neuron (native PyTorch)       torch-neuronx-2.7.0.2.10.16998
   Torch Neuron (native PyTorch)       torch-neuronx-2.8.0.2.10.16998
   Transformers Neuron                 transformers-neuronx-0.13.1315

Inf1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.26.1:

   Component                           Package
   Driver                              aws-neuronx-dkms-2.24.7.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.28.4.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.28.4.0
   OCI                                 aws-neuronx-oci-hook-2.12.36.0
   System Tools                        aws-neuronx-tools-2.26.14.0
   MXNet                               mx_neuron-1.8.0.2.4.147.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.24.0.0
   Perf Tools                          neuronperf-1.8.93.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuron-2.10.1.2.12.2.0
   PyTorch                             torch-neuron-1.13.1.2.11.13.0

Supported Python Versions for Inf1 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.26.1:

   Package                                        Supported Python Versions
   mx_neuron-1.8.0.2.4.147.0                         3.9, 3.10
   mxnet_neuron-1.5.1.1.10.0.0                       3.9, 3.10
   neuron-cc-1.24.0.0                                3.9, 3.10
   neuronperf-1.8.93.0                               3.9, 3.10
   tensorflow-neuron-2.10.1.2.12.2.0                 3.9, 3.10
   torch-neuron-1.13.1.2.11.13.0                     3.9, 3.10

Supported Python Versions for Inf2/Trn1/Trn2 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.26.1:

   Package                                        Supported Python Versions
   aws-neuronx-runtime-discovery-2.9                 3.9, 3.10, 3.11
   jax_neuronx-0.6.2.1.0.6446                        3.9
   libneuronxla-2.2.12677.0                          3.9, 3.10, 3.11
   neuronx-cc-2.21.33363.0                           3.9, 3.10, 3.11
   neuronx-cc-stubs-2.21.33363.0                     3.9, 3.10
   neuronx_distributed-0.15.22404                    3.9, 3.10, 3.11
   neuronx_distributed_inference-0.6.10598           3.9, 3.10, 3.11
   tensorflow-neuronx-2.10.1.2.1.0                   3.9, 3.10
   torch-neuronx-2.6.0.2.10.16998                    3.9, 3.10, 3.11
   torch-neuronx-2.7.0.2.10.16998                    3.9, 3.10, 3.11
   torch-neuronx-2.8.0.2.10.16998                    3.10, 3.11
   transformers-neuronx-0.13.1315                    3.9, 3.10, 3.11

Supported NumPy Versions
^^^^^^^^^^^^^^^^^^^^^^^^
Neuron supports versions >= 1.21.6 and <= 1.22.2

Supported Hugging Face Transformers Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Hugging Face           |
|                                  | Transformers Versions            |
+==================================+==================================+
| torch-neuronx                    | < 4.35 and >=4.37.2              |
+----------------------------------+----------------------------------+
| neuronx-distributed - Llama      | 4.31                             |
| model class                      |                                  |
+----------------------------------+----------------------------------+
| neuronx-distributed - GPT NeoX   | 4.26                             |
| model class                      |                                  |
+----------------------------------+----------------------------------+
| neuronx-distributed - Bert model | 4.26                             |
| class                            |                                  |
+----------------------------------+----------------------------------+

Supported Protobuf Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Protobuf versions      |
+==================================+==================================+
| neuronx-cc                       | > 3                              |
+----------------------------------+----------------------------------+
| torch-neuronx                    | >= 3.20                          |
+----------------------------------+----------------------------------+
| torch-neuron                     | < 3.20                           |
+----------------------------------+----------------------------------+
| neuronx-distributed              | >= 3.20                          |
+----------------------------------+----------------------------------+
| tensorflow-neuronx               | < 3.20                           |
+----------------------------------+----------------------------------+
| tensorflow-neuron                | < 3.20                           |
+----------------------------------+----------------------------------+

.. _neuron-2.25.0-artifacts:

Neuron 2.25.0 (07/31/2025)
---------------------------

Trn1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.25.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.27.34.0
   Driver                              aws-neuronx-dkms-2.23.9.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.17.1.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.17.0.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.27.7.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.27.7.0
   OCI                                 aws-neuronx-oci-hook-2.11.42.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.27.23.0
   System Tools                        aws-neuronx-tools-2.25.145.0
   Jax                                 jax_neuronx-0.6.1.1.0.3499
   Framework                           libneuronxla-2.2.8201.0
   Compiler                            neuronx-cc-2.20.9961.0
   Compiler                            neuronx-cc-stubs-2.20.9961.0
   Neuron Distributed                  neuronx_distributed-0.14.18461
   Neuron Distributed Training         neuronx_distributed_training-1.5.0
   Neuron Distributed Inference        neuronx_distributed_inference-0.5.9230
   TensorBoard                         tensorboard-plugin-neuronx-2.0.813.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.6.0.2.9.9357
   Torch Neuron (native PyTorch)       torch-neuronx-2.7.0.2.9.9357
   Transformers Neuron                 transformers-neuronx-0.13.1216

Trn2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.25.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.27.34.0
   Driver                              aws-neuronx-dkms-2.23.9.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.17.1.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.17.0.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.27.7.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.27.7.0
   OCI                                 aws-neuronx-oci-hook-2.11.42.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.27.23.0
   System Tools                        aws-neuronx-tools-2.25.145.0
   Compiler                            neuronx-cc-2.20.9961.0
   Compiler                            neuronx-cc-stubs-2.20.9961.0
   Neuron Distributed                  neuronx_distributed-0.14.18461
   Neuron Distributed Training         neuronx_distributed_training-1.5.0
   Neuron Distributed Inference        neuronx_distributed_inference-0.5.9230
   Torch Neuron (native PyTorch)       torch-neuronx-2.6.0.2.9.9357
   Torch Neuron (native PyTorch)       torch-neuronx-2.7.0.2.9.9357


Inf2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.25.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.27.34.0
   Driver                              aws-neuronx-dkms-2.23.9.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.17.1.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.17.0.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.27.7.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.27.7.0
   OCI                                 aws-neuronx-oci-hook-2.11.42.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.27.23.0
   System Tools                        aws-neuronx-tools-2.25.145.0
   Jax                                 jax_neuronx-0.6.1.1.0.3499
   Framework                           libneuronxla-2.2.8201.0
   Compiler                            neuronx-cc-2.20.9961.0
   Compiler                            neuronx-cc-stubs-2.20.9961.0
   Neuron Distributed                  neuronx_distributed-0.14.18461
   Neuron Distributed Inference        neuronx_distributed_inference-0.5.9230
   TensorBoard                         tensorboard-plugin-neuronx-2.0.813.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.6.0.2.9.9357
   Torch Neuron (native PyTorch)       torch-neuronx-2.7.0.2.9.9357
   Transformers Neuron                 transformers-neuronx-0.13.1216

Inf1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.25.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.27.34.0
   Driver                              aws-neuronx-dkms-2.23.9.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.27.7.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.27.7.0
   OCI                                 aws-neuronx-oci-hook-2.11.42.0
   System Tools                        aws-neuronx-tools-2.25.145.0
   MXNet                               mx_neuron-1.8.0.2.4.147.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.24.0.0
   Perf Tools                          neuronperf-1.8.93.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuron-2.10.1.2.12.2.0
   PyTorch                             torch-neuron-1.13.1.2.11.13.0

Supported Python Versions for Inf1 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.25.0:

   Package                                        Supported Python Versions
   mx_neuron-1.8.0.2.4.147.0                         3.9, 3.10
   mxnet_neuron-1.5.1.1.10.0.0                       3.9, 3.10
   neuron-cc-1.24.0.0                                3.9, 3.10
   neuronperf-1.8.93.0                               3.9, 3.10
   tensorflow-neuron-2.10.1.2.12.2.0                 3.9, 3.10
   torch-neuron-1.13.1.2.11.13.0                     3.9, 3.10

Supported Python Versions for Inf2/Trn1/Trn2 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.25.0:

   Package                                        Supported Python Versions
   aws-neuronx-runtime-discovery-2.9                 3.9, 3.10, 3.11
   jax_neuronx-0.6.1.1.0.3499                        3.9
   libneuronxla-2.2.8201.0                           3.9, 3.10, 3.11
   neuronx-cc-2.20.9961.0                            3.9, 3.10, 3.11
   neuronx-cc-stubs-2.20.9961.0                      3.9, 3.10
   neuronx_distributed-0.14.18461                    3.9, 3.10, 3.11
   neuronx_distributed_inference-0.5.9230            3.9, 3.10, 3.11
   tensorflow-neuronx-2.10.1.2.1.0                   3.9, 3.10
   torch-neuronx-2.6.0.2.9.9357                      3.9, 3.10, 3.11
   torch-neuronx-2.7.0.2.9.9357                      3.9, 3.10, 3.11
   transformers-neuronx-0.13.1216                    3.9, 3.10, 3.11

Supported NumPy Versions
^^^^^^^^^^^^^^^^^^^^^^^^
Neuron supports versions >= 1.21.6 and <= 1.22.2

Supported Hugging Face Transformers Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Hugging Face           |
|                                  | Transformers Versions            |
+==================================+==================================+
| torch-neuronx                    | < 4.35 and >=4.37.2              |
+----------------------------------+----------------------------------+
| transformers-neuronx             | >= 4.36.0                        |
+----------------------------------+----------------------------------+
| neuronx-distributed - Llama      | 4.31                             |
| model class                      |                                  |
+----------------------------------+----------------------------------+
| neuronx-distributed - GPT NeoX   | 4.26                             |
| model class                      |                                  |
+----------------------------------+----------------------------------+
| neuronx-distributed - Bert model | 4.26                             |
| class                            |                                  |
+----------------------------------+----------------------------------+

Supported Protobuf Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Protobuf versions      |
+==================================+==================================+
| neuronx-cc                       | > 3                              |
+----------------------------------+----------------------------------+
| torch-neuronx                    | >= 3.20                          |
+----------------------------------+----------------------------------+
| torch-neuron                     | < 3.20                           |
+----------------------------------+----------------------------------+
| transformers-neuronx             | >= 3.20                          |
+----------------------------------+----------------------------------+
| neuronx-distributed              | >= 3.20                          |
+----------------------------------+----------------------------------+
| tensorflow-neuronx               | < 3.20                           |
+----------------------------------+----------------------------------+
| tensorflow-neuron                | < 3.20                           |
+----------------------------------+----------------------------------+

.. _neuron-2.24.0-artifacts:

Neuron 2.24.0 (06/24/2025)
---------------------------

Trn1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.24.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.26.43.0
   Driver                              aws-neuronx-dkms-2.22.2.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.16.2.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.16.1.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.26.7.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.26.7.0
   OCI                                 aws-neuronx-oci-hook-2.10.56.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.26.42.0
   System Tools                        aws-neuronx-tools-2.24.54.0
   Jax                                 jax_neuronx-0.6.0.1.0.1296
   Framework                           libneuronxla-2.2.4410.0
   Compiler                            neuronx-cc-2.19.8089.0
   Compiler                            neuronx-cc-stubs-2.19.8089.0
   Neuron Distributed                  neuronx_distributed-0.13.14393
   Neuron Distributed Training         neuronx_distributed_training-1.4.0
   Neuron Distributed Inference        neuronx_distributed_inference-0.4.7422
   TensorBoard                         tensorboard-plugin-neuronx-2.0.760.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.5.1.2.8.6734
   Torch Neuron (native PyTorch)       torch-neuronx-2.6.0.2.8.6734
   Torch Neuron (native PyTorch)       torch-neuronx-2.7.0.2.8.6734
   PyTorch                             torch_xla-2.1.6
   Transformers Neuron                 transformers-neuronx-0.13.985

Trn2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.24.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.26.43.0
   Driver                              aws-neuronx-dkms-2.22.2.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.16.2.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.16.1.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.26.7.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.26.7.0
   OCI                                 aws-neuronx-oci-hook-2.10.56.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.26.42.0
   System Tools                        aws-neuronx-tools-2.24.54.0
   Compiler                            neuronx-cc-2.19.8089.0
   Compiler                            neuronx-cc-stubs-2.19.8089.0
   Neuron Distributed                  neuronx_distributed-0.13.14393
   Neuron Distributed Training         neuronx_distributed_training-1.4.0
   Neuron Distributed Inference        neuronx_distributed_inference-0.4.7422
   Torch Neuron (native PyTorch)       torch-neuronx-2.5.1.2.8.6734
   Torch Neuron (native PyTorch)       torch-neuronx-2.6.0.2.8.6734
   Torch Neuron (native PyTorch)       torch-neuronx-2.7.0.2.8.6734
   PyTorch                             torch_xla-2.1.6


Inf2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.24.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.26.43.0
   Driver                              aws-neuronx-dkms-2.22.2.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.16.2.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.16.1.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.26.7.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.26.7.0
   OCI                                 aws-neuronx-oci-hook-2.10.56.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.26.42.0
   System Tools                        aws-neuronx-tools-2.24.54.0
   Jax                                 jax_neuronx-0.6.0.1.0.1296
   Framework                           libneuronxla-2.2.4410.0
   Compiler                            neuronx-cc-2.19.8089.0
   Compiler                            neuronx-cc-stubs-2.19.8089.0
   Neuron Distributed                  neuronx_distributed-0.13.14393
   Neuron Distributed Inference        neuronx_distributed_inference-0.4.7422
   TensorBoard                         tensorboard-plugin-neuronx-2.0.760.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.5.1.2.8.6734
   Torch Neuron (native PyTorch)       torch-neuronx-2.6.0.2.8.6734
   Torch Neuron (native PyTorch)       torch-neuronx-2.7.0.2.8.6734
   PyTorch                             torch_xla-2.1.6
   Transformers Neuron                 transformers-neuronx-0.13.985

Inf1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.24.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.26.43.0
   Driver                              aws-neuronx-dkms-2.22.2.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.26.7.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.26.7.0
   OCI                                 aws-neuronx-oci-hook-2.10.56.0
   System Tools                        aws-neuronx-tools-2.24.54.0
   MXNet                               mx_neuron-1.8.0.2.4.147.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.24.0.0
   Perf Tools                          neuronperf-1.8.93.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuron-2.10.1.2.12.2.0
   PyTorch                             torch-neuron-1.13.1.2.11.13.0

Supported Python Versions for Inf1 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.24.0:

   Package                                        Supported Python Versions
   mx_neuron-1.8.0.2.4.147.0                         3.9, 3.10
   mxnet_neuron-1.5.1.1.10.0.0                       3.9, 3.10
   neuron-cc-1.24.0.0                                3.9, 3.10
   neuronperf-1.8.93.0                               3.9, 3.10
   tensorflow-neuron-2.10.1.2.12.2.0                 3.9, 3.10
   torch-neuron-1.13.1.2.11.13.0                     3.9, 3.10

Supported Python Versions for Inf2/Trn1/Trn2 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.24.0:

   Package                                        Supported Python Versions
   aws-neuronx-runtime-discovery-2.9                 3.9, 3.10, 3.11
   jax_neuronx-0.6.0.1.0.1296                        3.9
   libneuronxla-2.2.4410.0                           3.9, 3.10, 3.11
   neuronx-cc-2.19.8089.0                            3.9, 3.10, 3.11
   neuronx-cc-stubs-2.19.8089.0                      3.9, 3.10
   neuronx_distributed-0.13.14393                    3.9, 3.10, 3.11
   neuronx_distributed_inference-0.4.7422            3.9, 3.10, 3.11
   tensorflow-neuronx-2.10.1.2.1.0                   3.9, 3.10
   torch-neuronx-2.5.1.2.8.6734                      3.9, 3.10, 3.11
   torch-neuronx-2.6.0.2.8.6734                      3.9, 3.10, 3.11
   torch-neuronx-2.7.0.2.8.6734                      3.9, 3.10, 3.11
   torch_xla-2.1.6                                   3.9, 3.10, 3.11
   transformers-neuronx-0.13.985                     3.9, 3.10, 3.11

Supported NumPy Versions
^^^^^^^^^^^^^^^^^^^^^^^^
Neuron supports versions >= 1.21.6 and <= 1.22.2

Supported Hugging Face Transformers Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Hugging Face           |
|                                  | Transformers Versions            |
+==================================+==================================+
| torch-neuronx                    | < 4.35 and >=4.37.2              |
+----------------------------------+----------------------------------+
| transformers-neuronx             | >= 4.36.0                        |
+----------------------------------+----------------------------------+
| neuronx-distributed - Llama      | 4.31                             |
| model class                      |                                  |
+----------------------------------+----------------------------------+
| neuronx-distributed - GPT NeoX   | 4.26                             |
| model class                      |                                  |
+----------------------------------+----------------------------------+
| neuronx-distributed - Bert model | 4.26                             |
| class                            |                                  |
+----------------------------------+----------------------------------+

Supported Protobuf Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Protobuf versions      |
+==================================+==================================+
| neuronx-cc                       | > 3                              |
+----------------------------------+----------------------------------+
| torch-neuronx                    | >= 3.20                          |
+----------------------------------+----------------------------------+
| torch-neuron                     | < 3.20                           |
+----------------------------------+----------------------------------+
| transformers-neuronx             | >= 3.20                          |
+----------------------------------+----------------------------------+
| neuronx-distributed              | >= 3.20                          |
+----------------------------------+----------------------------------+
| tensorflow-neuronx               | < 3.20                           |
+----------------------------------+----------------------------------+
| tensorflow-neuron                | < 3.20                           |
+----------------------------------+----------------------------------+

.. _neuron-2.23.0-artifacts:

Neuron 2.23.0 (05/20/2025)
---------------------------

Trn1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.23.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.25.65.0
   Driver                              aws-neuronx-dkms-2.21.37.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.15.12.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.15.1.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.25.24.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.25.24.0
   OCI                                 aws-neuronx-oci-hook-2.9.88.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.25.57.0
   System Tools                        aws-neuronx-tools-2.23.9.0
   Jax                                 jax_neuronx-0.5.3.1.0.719
   Framework                           libneuronxla-2.2.3493.0
   Compiler                            neuronx-cc-2.18.121.0
   Compiler                            neuronx-cc-stubs-2.18.121.0
   Neuron Distributed                  neuronx_distributed-0.12.12111
   Neuron Distributed Training         neuronx_distributed_training-1.3.0
   Neuron Distributed Inference        neuronx_distributed_inference-0.3.5591
   TensorBoard                         tensorboard-plugin-neuronx-2.0.670.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.5.1.2.7.5413
   Torch Neuron (native PyTorch)       torch-neuronx-2.6.0.2.7.5413
   PyTorch                             torch_xla-2.1.6
   Transformers Neuron                 transformers-neuronx-0.13.798

Trn2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.23.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.25.65.0
   Driver                              aws-neuronx-dkms-2.21.37.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.15.12.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.15.1.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.25.24.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.25.24.0
   OCI                                 aws-neuronx-oci-hook-2.9.88.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.25.57.0
   System Tools                        aws-neuronx-tools-2.23.9.0
   Compiler                            neuronx-cc-2.18.121.0
   Compiler                            neuronx-cc-stubs-2.18.121.0
   Neuron Distributed                  neuronx_distributed-0.12.12111
   Neuron Distributed Inference        neuronx_distributed_inference-0.3.5591
   Torch Neuron (native PyTorch)       torch-neuronx-2.5.1.2.7.5413
   Torch Neuron (native PyTorch)       torch-neuronx-2.6.0.2.7.5413
   PyTorch                             torch_xla-2.1.6


Inf2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.23.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.25.65.0
   Driver                              aws-neuronx-dkms-2.21.37.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.15.12.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.15.1.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.25.24.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.25.24.0
   OCI                                 aws-neuronx-oci-hook-2.9.88.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.25.57.0
   System Tools                        aws-neuronx-tools-2.23.9.0
   Jax                                 jax_neuronx-0.5.3.1.0.719
   Framework                           libneuronxla-2.2.3493.0
   Compiler                            neuronx-cc-2.18.121.0
   Compiler                            neuronx-cc-stubs-2.18.121.0
   Neuron Distributed                  neuronx_distributed-0.12.12111
   Neuron Distributed Inference        neuronx_distributed_inference-0.3.5591
   TensorBoard                         tensorboard-plugin-neuronx-2.0.670.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.5.1.2.7.5413
   Torch Neuron (native PyTorch)       torch-neuronx-2.6.0.2.7.5413
   PyTorch                             torch_xla-2.1.6
   Transformers Neuron                 transformers-neuronx-0.13.798

Inf1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.23.0:

   Component                           Package
   Driver                              aws-neuronx-dkms-2.21.37.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.25.24.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.25.24.0
   OCI                                 aws-neuronx-oci-hook-2.9.88.0
   System Tools                        aws-neuronx-tools-2.23.9.0
   Compiler                            dmlc_nnvm-1.19.6.0
   Compiler                            dmlc_topi-1.19.6.0
   Compiler                            dmlc_tvm-1.19.6.0
   Compiler                            inferentia_hwm-1.17.6.0
   MXNet                               mx_neuron-1.8.0.2.4.147.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.24.0.0
   Perf Tools                          neuronperf-1.8.93.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuron-2.10.1.2.12.2.0
   PyTorch                             torch-neuron-1.13.1.2.11.13.0

Supported Python Versions for Inf1 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.23.0:

   Package                                        Supported Python Versions
   dmlc_nnvm-1.19.6.0                                3.9, 3.10
   dmlc_topi-1.19.6.0                                3.9, 3.10
   dmlc_tvm-1.19.6.0                                 3.9, 3.10
   inferentia_hwm-1.17.6.0                           3.9, 3.10
   mx_neuron-1.8.0.2.4.147.0                         3.9, 3.10
   mxnet_neuron-1.5.1.1.10.0.0                       3.9, 3.10
   neuron-cc-1.24.0.0                                3.9, 3.10
   neuronperf-1.8.93.0                               3.9, 3.10
   tensorflow-neuron-2.10.1.2.12.2.0                 3.9, 3.10
   torch-neuron-1.13.1.2.11.13.0                     3.9, 3.10

Supported Python Versions for Inf2/Trn1/Trn2 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.23.0:

   Package                                        Supported Python Versions
   aws-neuronx-runtime-discovery-2.9                 3.9, 3.10, 3.11
   jax_neuronx-0.5.3.1.0.719                         3.9
   libneuronxla-2.2.3493.0                           3.9, 3.10, 3.11
   neuronx-cc-2.18.121.0                             3.9, 3.10, 3.11
   neuronx-cc-stubs-2.18.121.0                       3.9, 3.10
   neuronx_distributed-0.12.12111                    3.9, 3.10, 3.11
   neuronx_distributed_inference-0.3.5591            3.9, 3.10, 3.11
   tensorflow-neuronx-2.10.1.2.1.0                   3.9, 3.10
   torch-neuronx-2.5.1.2.7.5413                      3.9, 3.10, 3.11
   torch-neuronx-2.6.0.2.7.5413                      3.9, 3.10, 3.11
   torch_xla-2.1.6                                   3.9, 3.10, 3.11
   transformers-neuronx-0.13.798                     3.9, 3.10, 3.11

Supported NumPy Versions
^^^^^^^^^^^^^^^^^^^^^^^^
Neuron supports versions >= 1.21.6 and <= 1.22.2

Supported Hugging Face Transformers Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Hugging Face           |
|                                  | Transformers Versions            |
+==================================+==================================+
| torch-neuronx                    | < 4.35 and >=4.37.2              |
+----------------------------------+----------------------------------+
| transformers-neuronx             | >= 4.36.0                        |
+----------------------------------+----------------------------------+
| neuronx-distributed - Llama      | 4.31                             |
| model class                      |                                  |
+----------------------------------+----------------------------------+
| neuronx-distributed - GPT NeoX   | 4.26                             |
| model class                      |                                  |
+----------------------------------+----------------------------------+
| neuronx-distributed - Bert model | 4.26                             |
| class                            |                                  |
+----------------------------------+----------------------------------+

Supported Protobuf Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Protobuf versions      |
+==================================+==================================+
| neuronx-cc                       | > 3                              |
+----------------------------------+----------------------------------+
| torch-neuronx                    | >= 3.20                          |
+----------------------------------+----------------------------------+
| torch-neuron                     | < 3.20                           |
+----------------------------------+----------------------------------+
| transformers-neuronx             | >= 3.20                          |
+----------------------------------+----------------------------------+
| neuronx-distributed              | >= 3.20                          |
+----------------------------------+----------------------------------+
| tensorflow-neuronx               | < 3.20                           |
+----------------------------------+----------------------------------+
| tensorflow-neuron                | < 3.20                           |
+----------------------------------+----------------------------------+

.. _neuron-2.22.0-artifacts:

Neuron 2.22.0 (04/03/2025)
---------------------------

Trn1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.22.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.24.59.0
   Driver                              aws-neuronx-dkms-2.20.28.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.14.12.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.14.6.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.24.23.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.24.23.0
   OCI                                 aws-neuronx-oci-hook-2.7.5.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.24.53.0
   System Tools                        aws-neuronx-tools-2.22.61.0
   Jax                                 jax_neuronx-0.1.3
   Framework                           libneuronxla-2.2.1630.0
   Framework                           libneuronxla-0.5.3396
   Compiler                            neuronx-cc-2.17.194.0
   Compiler                            neuronx-cc-stubs-2.17.194.0
   Neuron Distributed                  neuronx_distributed-0.11.0
   Neuron Distributed Training         neuronx_distributed_training-1.2.0
   TensorBoard                         tensorboard-plugin-neuronx-2.6.117.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.5.1.2.6.0
   PyTorch                             torch_xla-2.1.6
   Transformers Neuron                 transformers-neuronx-0.13.470

Trn2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.22.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.24.59.0
   Driver                              aws-neuronx-dkms-2.20.28.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.14.12.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.14.6.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.24.23.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.24.23.0
   OCI                                 aws-neuronx-oci-hook-2.7.5.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.24.53.0
   System Tools                        aws-neuronx-tools-2.22.61.0
   Compiler                            neuronx-cc-2.17.194.0
   Compiler                            neuronx-cc-stubs-2.17.194.0
   Neuron Distributed                  neuronx_distributed-0.11.0
   Neuron Distributed Inference        neuronx_distributed_inference-0.2.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.5.1.2.6.0
   PyTorch                             torch_xla-2.1.6


Inf2 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.22.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.24.59.0
   Driver                              aws-neuronx-dkms-2.20.28.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.14.12.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.14.6.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.24.23.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.24.23.0
   OCI                                 aws-neuronx-oci-hook-2.7.5.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.24.53.0
   System Tools                        aws-neuronx-tools-2.22.61.0
   Jax                                 jax_neuronx-0.1.3
   Framework                           libneuronxla-2.2.1630.0
   Framework                           libneuronxla-0.5.3396
   Compiler                            neuronx-cc-2.17.194.0
   Compiler                            neuronx-cc-stubs-2.17.194.0
   Neuron Distributed                  neuronx_distributed-0.11.0
   Neuron Distributed Inference        neuronx_distributed_inference-0.2.0
   TensorBoard                         tensorboard-plugin-neuronx-2.6.117.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.5.1.2.6.0
   PyTorch                             torch_xla-2.1.6
   Transformers Neuron                 transformers-neuronx-0.13.470

Inf1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.22.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.24.59.0
   Driver                              aws-neuronx-dkms-2.20.28.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.24.23.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.24.23.0
   OCI                                 aws-neuronx-oci-hook-2.7.5.0
   Runtime Library                     aws-neuronx-runtime-lib-2.24.53.0
   System Tools                        aws-neuronx-tools-2.22.61.0
   Compiler                            dmlc_nnvm-1.19.6.0
   Compiler                            dmlc_topi-1.19.6.0
   Compiler                            dmlc_tvm-1.19.6.0
   Compiler                            inferentia_hwm-1.17.6.0
   MXNet                               mx_neuron-1.8.0.2.4.147.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.24.0.0
   Perf Tools                          neuronperf-1.8.93.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuron-2.10.1.2.12.2.0
   TensorFlow                          tensorflow-neuron-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuron-2.9.3.2.12.2.0
   PyTorch                             torch-neuron-1.13.1.2.11.13.0

Supported Python Versions for Inf1 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.22.0:

   Package                                        Supported Python Versions
   dmlc_nnvm-1.19.6.0                                3.9, 3.10
   dmlc_topi-1.19.6.0                                3.9, 3.10
   dmlc_tvm-1.19.6.0                                 3.9, 3.10
   inferentia_hwm-1.17.6.0                           3.9, 3.10
   mx_neuron-1.8.0.2.4.147.0                         3.9, 3.10
   mxnet_neuron-1.5.1.1.10.0.0                       3.9, 3.10
   neuron-cc-1.24.0.0                                3.9, 3.10
   neuronperf-1.8.93.0                               3.9, 3.10
   tensorflow-neuron-2.10.1.2.12.2.0                 3.9, 3.10
   tensorflow-neuron-2.8.4.2.12.2.0                  3.9, 3.10
   tensorflow-neuron-2.9.3.2.12.2.0                  3.9, 3.10
   torch-neuron-1.13.1.2.11.13.0                     3.9, 3.10

Supported Python Versions for Inf2/Trn1/Trn2 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.22.0:

   Package                                        Supported Python Versions
   aws-neuronx-runtime-discovery-2.9                 3.9, 3.10, 3.11
   jax_neuronx-0.1.3                                 3.9
   libneuronxla-2.2.1630.0                           3.9, 3.10, 3.11
   libneuronxla-0.5.3396                             3.9, 3.10
   neuronx-cc-2.17.194.0                             3.9, 3.10, 3.11
   neuronx-cc-stubs-2.17.194.0                       3.9, 3.10
   neuronx_distributed-0.11.0                        3.9, 3.10, 3.11
   neuronx_distributed_inference-0.2.0               3.9, 3.10, 3.11
   tensorflow-neuronx-2.10.1.2.1.0                   3.9, 3.10
   tensorflow-neuronx-2.8.4.2.1.0                    3.9, 3.10
   tensorflow-neuronx-2.9.3.2.1.0                    3.9, 3.10
   torch-neuronx-2.5.1.2.6.0                         3.9, 3.10, 3.11
   torch_xla-2.1.6                                   3.9, 3.10, 3.11
   transformers-neuronx-0.13.470                     3.9, 3.10, 3.11

Supported NumPy Versions
^^^^^^^^^^^^^^^^^^^^^^^^
Neuron supports versions >= 1.21.6 and <= 1.22.2

Supported Hugging Face Transformers Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Hugging Face           |
|                                  | Transformers Versions            |
+==================================+==================================+
| torch-neuronx                    | < 4.35 and >=4.37.2              |
+----------------------------------+----------------------------------+
| transformers-neuronx             | >= 4.36.0                        |
+----------------------------------+----------------------------------+
| neuronx-distributed - Llama      | 4.31                             |
| model class                      |                                  |
+----------------------------------+----------------------------------+
| neuronx-distributed - GPT NeoX   | 4.26                             |
| model class                      |                                  |
+----------------------------------+----------------------------------+
| neuronx-distributed - Bert model | 4.26                             |
| class                            |                                  |
+----------------------------------+----------------------------------+
| nemo-megatron                    | 4.31.0                           |
+----------------------------------+----------------------------------+

Supported Protobuf Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Protobuf versions      |
+==================================+==================================+
| neuronx-cc                       | > 3                              |
+----------------------------------+----------------------------------+
| torch-neuronx                    | >= 3.20                          |
+----------------------------------+----------------------------------+
| torch-neuron                     | < 3.20                           |
+----------------------------------+----------------------------------+
| transformers-neuronx             | >= 3.20                          |
+----------------------------------+----------------------------------+
| neuronx-distributed              | >= 3.20                          |
+----------------------------------+----------------------------------+
| tensorflow-neuronx               | < 3.20                           |
+----------------------------------+----------------------------------+
| tensorflow-neuron                | < 3.20                           |
+----------------------------------+----------------------------------+

.. _neuron-2.21.0-artifacts:

Neuron 2.21.0 (10/25/2024)
---------------------------

Trn1 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.21.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.23.133.0
   Driver                              aws-neuronx-dkms-2.19.64.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.13.16.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.13.2.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.23.30.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.23.30.0
   OCI                                 aws-neuronx-oci-hook-2.6.36.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.23.110.0
   System Tools                        aws-neuronx-tools-2.20.204.0
   Jax                                 jax_neuronx-0.1.2
   Framework                           libneuronxla-2.1.681.0
   Framework                           libneuronxla-0.5.3388
   Compiler                            neuronx-cc-2.16.345.0
   Compiler                            neuronx-cc-stubs-2.16.345.0
   Neuron Distributed                  neuronx_distributed-0.10.0
   Neuron Distributed Training         neuronx_distributed_training-1.1.0
   TensorBoard                         tensorboard-plugin-neuronx-2.6.52.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.17.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.1.2.2.4.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.5.1.2.4.0
   PyTorch                             torch_xla-1.13.1+torchneurong
   PyTorch                             torch_xla-2.1.6
   Transformers Neuron                 transformers-neuronx-0.13.322

Trn2 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.21.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.23.133.0
   Driver                              aws-neuronx-dkms-2.19.64.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.13.16.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.13.2.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.23.30.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.23.30.0
   OCI                                 aws-neuronx-oci-hook-2.6.36.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.23.110.0
   System Tools                        aws-neuronx-tools-2.20.204.0
   Compiler                            neuronx-cc-2.16.345.0
   Compiler                            neuronx-cc-stubs-2.16.345.0
   Neuron Distributed                  neuronx_distributed-0.10.0
   Neuron Distributed Inference        neuronx_distributed_inference-0.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.1.2.2.4.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.5.1.2.4.0
   PyTorch                             torch_xla-2.1.6


Inf2 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.21.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.23.133.0
   Driver                              aws-neuronx-dkms-2.19.64.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.13.16.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.13.2.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.23.30.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.23.30.0
   OCI                                 aws-neuronx-oci-hook-2.6.36.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.23.110.0
   System Tools                        aws-neuronx-tools-2.20.204.0
   Jax                                 jax_neuronx-0.1.2
   Framework                           libneuronxla-2.1.681.0
   Framework                           libneuronxla-0.5.3388
   Compiler                            neuronx-cc-2.16.345.0
   Compiler                            neuronx-cc-stubs-2.16.345.0
   Neuron Distributed                  neuronx_distributed-0.10.0
   Neuron Distributed Inference        neuronx_distributed_inference-0.1.0
   TensorBoard                         tensorboard-plugin-neuronx-2.6.52.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.17.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.1.2.2.4.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.5.1.2.4.0
   PyTorch                             torch_xla-1.13.1+torchneurong
   PyTorch                             torch_xla-2.1.6
   Transformers Neuron                 transformers-neuronx-0.13.322

Inf1 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.21.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.12.35.0
   Driver                              aws-neuronx-dkms-2.19.64.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.23.30.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.23.30.0
   OCI                                 aws-neuronx-oci-hook-2.6.36.0
   Runtime Library                     aws-neuronx-runtime-lib-2.12.23.0
   System Tools                        aws-neuronx-tools-2.20.204.0
   Compiler                            dmlc_nnvm-1.19.6.0
   Compiler                            dmlc_topi-1.19.6.0
   Compiler                            dmlc_tvm-1.19.6.0
   Compiler                            inferentia_hwm-1.17.6.0
   MXNet                               mx_neuron-1.8.0.2.4.147.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.24.0.0
   Perf Tools                          neuronperf-1.8.93.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuron-2.10.1.2.12.2.0
   TensorFlow                          tensorflow-neuron-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuron-2.9.3.2.12.2.0
   PyTorch                             torch-neuron-1.10.2.2.11.13.0
   PyTorch                             torch-neuron-1.11.0.2.11.13.0
   PyTorch                             torch-neuron-1.12.1.2.11.13.0
   PyTorch                             torch-neuron-1.13.1.2.11.13.0

Supported Python Versions for Inf1 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.21.0:

   Package                                        Supported Python Versions
   dmlc_nnvm-1.19.6.0                                3.8, 3.9, 3.10
   dmlc_topi-1.19.6.0                                3.8, 3.9, 3.10
   dmlc_tvm-1.19.6.0                                 3.8, 3.9, 3.10
   inferentia_hwm-1.17.6.0                           3.8, 3.9, 3.10
   mx_neuron-1.8.0.2.4.147.0                         3.8, 3.9, 3.10
   mxnet_neuron-1.5.1.1.10.0.0                       3.8, 3.9, 3.10
   neuron-cc-1.24.0.0                                3.8, 3.9, 3.10
   neuronperf-1.8.93.0                               3.8, 3.9, 3.10
   tensorflow-neuron-2.10.1.2.12.2.0                 3.8, 3.9, 3.10
   tensorflow-neuron-2.8.4.2.12.2.0                  3.8, 3.9, 3.10
   tensorflow-neuron-2.9.3.2.12.2.0                  3.8, 3.9, 3.10
   torch-neuron-1.10.2.2.11.13.0                     3.8, 3.9, 3.10
   torch-neuron-1.11.0.2.11.13.0                     3.8, 3.9, 3.10
   torch-neuron-1.12.1.2.11.13.0                     3.8, 3.9, 3.10
   torch-neuron-1.13.1.2.11.13.0                     3.8, 3.9, 3.10

Supported Python Versions for Inf2/Trn1/Trn2 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.21.0:

   Package                                        Supported Python Versions
   aws-neuronx-runtime-discovery-2.9                 3.8, 3.9, 3.10, 3.11
   jax_neuronx-0.1.2                                 3.9
   libneuronxla-2.1.681.0                            3.8, 3.9, 3.10, 3.11
   libneuronxla-0.5.3388                             3.8, 3.9, 3.10
   neuronx-cc-2.16.345.0                             3.8, 3.9, 3.10, 3.11
   neuronx-cc-stubs-2.16.345.0                       3.8, 3.9, 3.10
   neuronx_distributed-0.10.0                        3.8, 3.9, 3.10, 3.11
   neuronx_distributed_inference-0.1.0               3.8, 3.9, 3.10, 3.11
   tensorflow-neuronx-2.10.1.2.1.0                   3.8, 3.9, 3.10
   tensorflow-neuronx-2.8.4.2.1.0                    3.8, 3.9, 3.10
   tensorflow-neuronx-2.9.3.2.1.0                    3.8, 3.9, 3.10
   torch-neuronx-1.13.1.1.17.0                       3.8, 3.9, 3.10, 3.11
   torch-neuronx-2.1.2.2.4.0                         3.8, 3.9, 3.10, 3.11
   torch-neuronx-2.5.1.2.4.0                         3.8, 3.9, 3.10, 3.11
   torch_xla-1.13.1+torchneurong                     3.8, 3.9, 3.10, 3.11
   torch_xla-2.1.6                                   3.8, 3.9, 3.10, 3.11
   transformers-neuronx-0.13.322                     3.8, 3.9, 3.10, 3.11

Supported NumPy Versions
^^^^^^^^^^^^^^^^^^^^^^^^
Neuron supports versions >= 1.21.6 and <= 1.22.2

Supported Hugging Face Transformers Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Hugging Face           |
|                                  | Transformers Versions            |
+==================================+==================================+
| torch-neuronx                    | < 4.35 and >=4.37.2              |
+----------------------------------+----------------------------------+
| transformers-neuronx             | >= 4.36.0                        |
+----------------------------------+----------------------------------+
| neuronx-distributed - Llama      | 4.31                             |
| model class                      |                                  |
+----------------------------------+----------------------------------+
| neuronx-distributed - GPT NeoX   | 4.26                             |
| model class                      |                                  |
+----------------------------------+----------------------------------+
| neuronx-distributed - Bert model | 4.26                             |
| class                            |                                  |
+----------------------------------+----------------------------------+
| nemo-megatron                    | 4.31.0                           |
+----------------------------------+----------------------------------+

Supported Protobuf Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Protobuf versions      |
+==================================+==================================+
| neuronx-cc                       | > 3                              |
+----------------------------------+----------------------------------+
| torch-neuronx                    | >= 3.20                          |
+----------------------------------+----------------------------------+
| torch-neuron                     | < 3.20                           |
+----------------------------------+----------------------------------+
| transformers-neuronx             | >= 3.20                          |
+----------------------------------+----------------------------------+
| neuronx-distributed              | >= 3.20                          |
+----------------------------------+----------------------------------+
| tensorflow-neuronx               | < 3.20                           |
+----------------------------------+----------------------------------+
| tensorflow-neuron                | < 3.20                           |
+----------------------------------+----------------------------------+




.. _neuron-2.20.2.beta-artifacts:

Neuron 2.20.2 (11/20/2024)
---------------------------

Trn1 packages
^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.20.2:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.22.33.0
   Driver                              aws-neuronx-dkms-2.18.20.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.12.2.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.12.1.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.22.20.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.22.20.0
   OCI                                 aws-neuronx-oci-hook-2.5.8.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.22.19.0
   System Tools                        aws-neuronx-tools-2.19.0.0
   Jax                                 jax_neuronx-0.1.1
   Framework                           libneuronxla-2.0.5347.0
   Framework                           libneuronxla-0.5.3278
   Compiler                            neuronx-cc-2.15.143.0
   Compiler                            neuronx-cc-stubs-2.15.143.0
   Neuron Distributed                  neuronx_distributed-0.9.0
   Neuron Distributed Training         neuronx_distributed_training-1.0.1
   TensorBoard                         tensorboard-plugin-neuronx-2.6.63.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.16.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.1.2.2.3.2
   PyTorch                             torch_xla-1.13.1+torchneurong
   PyTorch                             torch_xla-2.1.5
   Transformers Neuron                 transformers-neuronx-0.12.313

Inf2 packages
^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.20.2:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.22.33.0
   Driver                              aws-neuronx-dkms-2.18.20.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.12.2.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.12.1.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.22.20.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.22.20.0
   OCI                                 aws-neuronx-oci-hook-2.5.8.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.22.19.0
   System Tools                        aws-neuronx-tools-2.19.0.0
   Jax                                 jax_neuronx-0.1.1
   Framework                           libneuronxla-2.0.5347.0
   Framework                           libneuronxla-0.5.3278
   Compiler                            neuronx-cc-2.15.143.0
   Compiler                            neuronx-cc-stubs-2.15.143.0
   Neuron Distributed                  neuronx_distributed-0.9.0
   TensorBoard                         tensorboard-plugin-neuronx-2.6.63.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.16.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.1.2.2.3.2
   PyTorch                             torch_xla-1.13.1+torchneurong
   PyTorch                             torch_xla-2.1.5
   Transformers Neuron                 transformers-neuronx-0.12.313

Inf1 packages
^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.20.2:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.12.35.0
   Driver                              aws-neuronx-dkms-2.18.20.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.22.20.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.22.20.0
   OCI                                 aws-neuronx-oci-hook-2.5.8.0
   Runtime Library                     aws-neuronx-runtime-lib-2.12.23.0
   System Tools                        aws-neuronx-tools-2.19.0.0
   Compiler                            dmlc_nnvm-1.19.6.0
   Compiler                            dmlc_topi-1.19.6.0
   Compiler                            dmlc_tvm-1.19.6.0
   Compiler                            inferentia_hwm-1.17.6.0
   MXNet                               mx_neuron-1.8.0.2.4.147.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.24.0.0
   Perf Tools                          neuronperf-1.8.93.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuron-2.10.1.2.12.2.0
   TensorFlow                          tensorflow-neuron-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuron-2.9.3.2.12.2.0
   PyTorch                             torch-neuron-1.10.2.2.11.13.0
   PyTorch                             torch-neuron-1.11.0.2.11.13.0
   PyTorch                             torch-neuron-1.12.1.2.11.13.0
   PyTorch                             torch-neuron-1.13.1.2.11.13.0
   PyTorch                             torch-neuron-1.9.1.2.11.13.0

Supported Python Versions for Inf1 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.20.2:

   Package                                        Supported Python Versions
   dmlc_nnvm-1.19.6.0                                3.8, 3.9, 3.10
   dmlc_topi-1.19.6.0                                3.8, 3.9, 3.10
   dmlc_tvm-1.19.6.0                                 3.8, 3.9, 3.10
   inferentia_hwm-1.17.6.0                           3.8, 3.9, 3.10
   mx_neuron-1.8.0.2.4.147.0                         3.8, 3.9, 3.10
   mxnet_neuron-1.5.1.1.10.0.0                       3.8, 3.9, 3.10
   neuron-cc-1.24.0.0                                3.8, 3.9, 3.10
   neuronperf-1.8.93.0                               3.8, 3.9, 3.10
   tensorflow-neuron-2.10.1.2.12.2.0                 3.8, 3.9, 3.10
   tensorflow-neuron-2.8.4.2.12.2.0                  3.8, 3.9, 3.10
   tensorflow-neuron-2.9.3.2.12.2.0                  3.8, 3.9, 3.10
   torch-neuron-1.10.2.2.11.13.0                     3.8, 3.9, 3.10
   torch-neuron-1.11.0.2.11.13.0                     3.8, 3.9, 3.10
   torch-neuron-1.12.1.2.11.13.0                     3.8, 3.9, 3.10
   torch-neuron-1.13.1.2.11.13.0                     3.8, 3.9, 3.10
   torch-neuron-1.9.1.2.11.13.0                      3.8, 3.9, 3.10

Supported Python Versions for Inf2/Trn1 packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.20.2:

   Package                                        Supported Python Versions
   aws-neuronx-runtime-discovery-2.9                 3.8, 3.9, 3.10, 3.11
   jax_neuronx-0.1.1                                 3.9
   libneuronxla-2.0.5347.0                           3.8, 3.9, 3.10, 3.11
   libneuronxla-0.5.3278                             3.8, 3.9, 3.10
   neuronx-cc-2.15.143.0                             3.8, 3.9, 3.10, 3.11
   neuronx-cc-stubs-2.15.143.0                       3.8, 3.9, 3.10
   neuronx_distributed-0.9.0                         3.8, 3.9, 3.10, 3.11
   tensorflow-neuronx-2.10.1.2.1.0                   3.8, 3.9, 3.10
   tensorflow-neuronx-2.8.4.2.1.0                    3.8, 3.9, 3.10
   tensorflow-neuronx-2.9.3.2.1.0                    3.8, 3.9, 3.10
   torch-neuronx-1.13.1.1.16.0                       3.8, 3.9, 3.10, 3.11
   torch-neuronx-2.1.2.2.3.2                         3.8, 3.9, 3.10, 3.11
   torch_xla-1.13.1+torchneurong                     3.8, 3.9, 3.10, 3.11
   torch_xla-2.1.5                                   3.8, 3.9, 3.10, 3.11
   transformers-neuronx-0.12.313                     3.8, 3.9, 3.10, 3.11

Supported NumPy Versions
^^^^^^^^^^^^^^^^^^^^^^^^
Neuron supports versions >= 1.21.6 and <= 1.22.2

Supported Hugging Face Transformers Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Hugging Face           |
|                                  | Transformers Versions            |
+==================================+==================================+
| torch-neuronx                    | < 4.35 and >=4.37.2              |
+----------------------------------+----------------------------------+
| transformers-neuronx             | >= 4.36.0                        |
+----------------------------------+----------------------------------+
| neuronx-distributed - Llama      | 4.31                             |
| model class                      |                                  |
+----------------------------------+----------------------------------+
| neuronx-distributed - GPT NeoX   | 4.26                             |
| model class                      |                                  |
+----------------------------------+----------------------------------+
| neuronx-distributed - Bert model | 4.26                             |
| class                            |                                  |
+----------------------------------+----------------------------------+
| nemo-megatron                    | 4.31.0                           |
+----------------------------------+----------------------------------+

Supported Protobuf Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^
+----------------------------------+----------------------------------+
| Package                          | Supported Protobuf versions      |
+==================================+==================================+
| neuronx-cc                       | > 3                              |
+----------------------------------+----------------------------------+
| torch-neuronx                    | >= 3.20                          |
+----------------------------------+----------------------------------+
| torch-neuron                     | < 3.20                           |
+----------------------------------+----------------------------------+
| transformers-neuronx             | >= 3.20                          |
+----------------------------------+----------------------------------+
| neuronx-distributed              | >= 3.20                          |
+----------------------------------+----------------------------------+
| tensorflow-neuronx               | < 3.20                           |
+----------------------------------+----------------------------------+
| tensorflow-neuron                | < 3.20                           |
+----------------------------------+----------------------------------+

Supported Linux Kernel Versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Neuron Driver (``aws-neuronx-dkms``) supports Linux kernel versions >= 5.10



Neuron 2.20.1 (10/25/2024)
---------------------------

Trn1 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.20.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.22.26.0
   Driver                              aws-neuronx-dkms-2.18.12.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.12.2.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.12.1.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.22.4.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.22.4.0
   OCI                                 aws-neuronx-oci-hook-2.5.3.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.22.14.0
   System Tools                        aws-neuronx-tools-2.19.0.0
   Jax                                 jax_neuronx-0.1.1
   Framework                           libneuronxla-2.0.4986.0
   Framework                           libneuronxla-0.5.2978
   Compiler                            neuronx-cc-2.15.141.0
   Compiler                            neuronx-cc-stubs-2.15.141.0
   Neuron Distributed                  neuronx_distributed-0.9.0
   Neuron Distributed Training         neuronx_distributed_training-1.0.0
   TensorBoard                         tensorboard-plugin-neuronx-2.6.63.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.16.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.1.2.2.3.1
   PyTorch                             torch_xla-1.13.1+torchneurong
   PyTorch                             torch_xla-2.1.4
   Transformers Neuron                 transformers-neuronx-0.12.313

Inf2 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.20.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.22.26.0
   Driver                              aws-neuronx-dkms-2.18.12.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.12.2.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.12.1.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.22.4.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.22.4.0
   OCI                                 aws-neuronx-oci-hook-2.5.3.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.22.14.0
   System Tools                        aws-neuronx-tools-2.19.0.0
   Jax                                 jax_neuronx-0.1.1
   Framework                           libneuronxla-2.0.4986.0
   Framework                           libneuronxla-0.5.2978
   Compiler                            neuronx-cc-2.15.141.0
   Compiler                            neuronx-cc-stubs-2.15.141.0
   Neuron Distributed                  neuronx_distributed-0.9.0
   TensorBoard                         tensorboard-plugin-neuronx-2.6.63.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.16.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.1.2.2.3.1
   PyTorch                             torch_xla-1.13.1+torchneurong
   PyTorch                             torch_xla-2.1.4
   Transformers Neuron                 transformers-neuronx-0.12.313

Inf1 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.20.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.12.35.0
   Driver                              aws-neuronx-dkms-2.18.12.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.22.4.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.22.4.0
   OCI                                 aws-neuronx-oci-hook-2.5.3.0
   Runtime Library                     aws-neuronx-runtime-lib-2.12.23.0
   System Tools                        aws-neuronx-tools-2.19.0.0
   Compiler                            dmlc_nnvm-1.19.6.0
   Compiler                            dmlc_topi-1.19.6.0
   Compiler                            dmlc_tvm-1.19.6.0
   Compiler                            inferentia_hwm-1.17.6.0
   MXNet                               mx_neuron-1.8.0.2.4.147.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.24.0.0
   Perf Tools                          neuronperf-1.8.93.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuron-2.10.1.2.12.2.0
   TensorFlow                          tensorflow-neuron-2.8.4.2.12.2.0
   TensorFlow                          tensorflow-neuron-2.9.3.2.12.2.0
   PyTorch                             torch-neuron-1.10.2.2.11.7.0
   PyTorch                             torch-neuron-1.11.0.2.11.7.0
   PyTorch                             torch-neuron-1.12.1.2.11.7.0
   PyTorch                             torch-neuron-1.13.1.2.11.7.0
   PyTorch                             torch-neuron-1.9.1.2.11.7.0

Neuron 2.20.0 (09/16/2024)
---------------------------

Trn1 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.20.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.22.26.0
   Driver                              aws-neuronx-dkms-2.18.12.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.12.2.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.12.1.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.22.4.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.22.4.0
   OCI                                 aws-neuronx-oci-hook-2.5.3.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.22.14.0
   System Tools                        aws-neuronx-tools-2.19.0.0
   Jax                                 jax_neuronx-0.1.1
   Framework                           libneuronxla-2.0.4115.0
   Framework                           libneuronxla-0.5.2978
   Compiler                            neuronx-cc-2.15.128.0
   Compiler                            neuronx-cc-stubs-2.15.128.0
   Neuron Distributed                  neuronx_distributed-0.9.0
   Neuron Distributed Training         neuronx_distributed_training-1.0.0
   TensorBoard                         tensorboard-plugin-neuronx-2.6.63.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.0.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.0.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.0.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.16.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.1.2.2.3.0
   PyTorch                             torch_xla-1.13.1+torchneurong
   PyTorch                             torch_xla-2.1.4
   Transformers Neuron                 transformers-neuronx-0.12.313

Inf2 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.20.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.22.26.0
   Driver                              aws-neuronx-dkms-2.18.12.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.12.2.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.12.1.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.22.4.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.22.4.0
   OCI                                 aws-neuronx-oci-hook-2.5.3.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.22.14.0
   System Tools                        aws-neuronx-tools-2.19.0.0
   Jax                                 jax_neuronx-0.1.1
   Framework                           libneuronxla-2.0.4115.0
   Framework                           libneuronxla-0.5.2978
   Compiler                            neuronx-cc-2.15.128.0
   Compiler                            neuronx-cc-stubs-2.15.128.0
   Neuron Distributed                  neuronx_distributed-0.9.0
   TensorBoard                         tensorboard-plugin-neuronx-2.6.63.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.0.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.0.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.0.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.16.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.1.2.2.3.0
   PyTorch                             torch_xla-1.13.1+torchneurong
   PyTorch                             torch_xla-2.1.4
   Transformers Neuron                 transformers-neuronx-0.12.313

Inf1 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.20.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.12.35.0
   Driver                              aws-neuronx-dkms-2.18.12.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.22.4.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.22.4.0
   OCI                                 aws-neuronx-oci-hook-2.5.3.0
   Runtime Library                     aws-neuronx-runtime-lib-2.12.23.0
   System Tools                        aws-neuronx-tools-2.19.0.0
   Compiler                            dmlc_nnvm-1.19.6.0
   Compiler                            dmlc_topi-1.19.6.0
   Compiler                            dmlc_tvm-1.19.6.0
   Compiler                            inferentia_hwm-1.17.6.0
   MXNet                               mx_neuron-1.8.0.2.4.147.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.24.0.0
   Perf Tools                          neuronperf-1.8.93.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.12.0.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.12.0.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.12.0.0
   TensorFlow                          tensorflow-neuron-2.10.1.2.12.0.0
   TensorFlow                          tensorflow-neuron-2.8.4.2.12.0.0
   TensorFlow                          tensorflow-neuron-2.9.3.2.12.0.0
   PyTorch                             torch-neuron-1.10.2.2.11.7.0
   PyTorch                             torch-neuron-1.11.0.2.11.7.0
   PyTorch                             torch-neuron-1.12.1.2.11.7.0
   PyTorch                             torch-neuron-1.13.1.2.11.7.0
   PyTorch                             torch-neuron-1.9.1.2.11.7.0

Neuron 2.19.1 (07/19/2024)
---------------------------

Trn1 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.19.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.21.46.0
   Driver                              aws-neuronx-dkms-2.17.17.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.11.4.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.11.3.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.21.14.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.21.14.0
   OCI                                 aws-neuronx-oci-hook-2.4.4.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.21.41.0
   System Tools                        aws-neuronx-tools-2.18.3.0
   Framework                           libneuronxla-2.0.2335
   Framework                           libneuronxla-0.5.1795
   Compiler                            neuronx-cc-2.14.227.0
   Neuron Distributed                  neuronx_distributed-0.8.0
   TensorBoard                         tensorboard-plugin-neuronx-2.6.63.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.11.4.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.11.4.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.11.4.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.15.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.1.2.2.2.0
   PyTorch                             torch_xla-1.13.1+torchneuronf
   PyTorch                             torch_xla-2.1.3
   Transformers Neuron                 transformers-neuronx-0.11.351

Inf2 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.19.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.21.46.0
   Driver                              aws-neuronx-dkms-2.17.17.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.11.4.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.11.3.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.21.14.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.21.14.0
   OCI                                 aws-neuronx-oci-hook-2.4.4.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.21.41.0
   System Tools                        aws-neuronx-tools-2.18.3.0
   Framework                           libneuronxla-2.0.2335
   Framework                           libneuronxla-0.5.1795
   Compiler                            neuronx-cc-2.14.227.0
   Neuron Distributed                  neuronx_distributed-0.8.0
   TensorBoard                         tensorboard-plugin-neuronx-2.6.63.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.11.4.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.11.4.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.11.4.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.15.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.1.2.2.2.0
   PyTorch                             torch_xla-1.13.1+torchneuronf
   PyTorch                             torch_xla-2.1.3
   Transformers Neuron                 transformers-neuronx-0.11.351

Inf1 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.19.1:

   Component                           Package
   Driver                              aws-neuronx-dkms-2.17.17.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.21.14.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.21.14.0
   OCI                                 aws-neuronx-oci-hook-2.4.4.0
   System Tools                        aws-neuronx-tools-2.18.3.0
   Compiler                            dmlc_nnvm-1.19.1.0
   Compiler                            dmlc_topi-1.19.1.0
   Compiler                            dmlc_tvm-1.19.1.0
   Compiler                            inferentia_hwm-1.17.1.0
   MXNet                               mx_neuron-1.8.0.2.4.147.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.23.5.0
   Perf Tools                          neuronperf-1.8.93.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.11.4.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.11.4.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.11.4.0
   TensorFlow                          tensorflow-neuron-2.10.1.2.11.4.0
   TensorFlow                          tensorflow-neuron-2.7.4.2.11.4.0
   TensorFlow                          tensorflow-neuron-2.8.4.2.11.4.0
   TensorFlow                          tensorflow-neuron-2.9.3.2.11.4.0
   PyTorch                             torch-neuron-1.10.2.2.10.12.0
   PyTorch                             torch-neuron-1.11.0.2.10.12.0
   PyTorch                             torch-neuron-1.12.1.2.10.12.0
   PyTorch                             torch-neuron-1.13.1.2.10.12.0
   PyTorch                             torch-neuron-1.9.1.2.10.12.0

Neuron 2.19.0 (07/03/2024)
---------------------------

Trn1 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.19.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.21.46.0
   Driver                              aws-neuronx-dkms-2.17.17.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.11.4.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.11.3.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.21.14.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.21.14.0
   OCI                                 aws-neuronx-oci-hook-2.4.4.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.21.41.0
   System Tools                        aws-neuronx-tools-2.18.3.0
   Framework                           libneuronxla-2.0.2335
   Framework                           libneuronxla-0.5.1795
   Compiler                            neuronx-cc-2.14.213.0
   Neuron Distributed                  neuronx_distributed-0.8.0
   TensorBoard                         tensorboard-plugin-neuronx-2.6.63.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.11.4.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.11.4.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.11.4.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.15.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.1.2.2.2.0
   PyTorch                             torch_xla-1.13.1+torchneuronf
   PyTorch                             torch_xla-2.1.3
   Transformers Neuron                 transformers-neuronx-0.11.351

Inf2 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.19.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.21.46.0
   Driver                              aws-neuronx-dkms-2.17.17.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.11.4.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.11.3.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.21.14.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.21.14.0
   OCI                                 aws-neuronx-oci-hook-2.4.4.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.21.41.0
   System Tools                        aws-neuronx-tools-2.18.3.0
   Framework                           libneuronxla-2.0.2335
   Framework                           libneuronxla-0.5.1795
   Compiler                            neuronx-cc-2.14.213.0
   Neuron Distributed                  neuronx_distributed-0.8.0
   TensorBoard                         tensorboard-plugin-neuronx-2.6.63.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.11.4.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.11.4.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.11.4.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.15.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.1.2.2.2.0
   PyTorch                             torch_xla-1.13.1+torchneuronf
   PyTorch                             torch_xla-2.1.3
   Transformers Neuron                 transformers-neuronx-0.11.351

Inf1 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.19.0:

   Component                           Package
   Driver                              aws-neuronx-dkms-2.17.17.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.21.14.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.21.14.0
   OCI                                 aws-neuronx-oci-hook-2.4.4.0
   System Tools                        aws-neuronx-tools-2.18.3.0
   Compiler                            dmlc_nnvm-1.19.1.0
   Compiler                            dmlc_topi-1.19.1.0
   Compiler                            dmlc_tvm-1.19.1.0
   Compiler                            inferentia_hwm-1.17.1.0
   MXNet                               mx_neuron-1.8.0.2.4.147.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.23.5.0
   Perf Tools                          neuronperf-1.8.93.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.11.4.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.11.4.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.11.4.0
   TensorFlow                          tensorflow-neuron-2.10.1.2.11.4.0
   TensorFlow                          tensorflow-neuron-2.7.4.2.11.4.0
   TensorFlow                          tensorflow-neuron-2.8.4.2.11.4.0
   TensorFlow                          tensorflow-neuron-2.9.3.2.11.4.0
   PyTorch                             torch-neuron-1.10.2.2.10.12.0
   PyTorch                             torch-neuron-1.11.0.2.10.12.0
   PyTorch                             torch-neuron-1.12.1.2.10.12.0
   PyTorch                             torch-neuron-1.13.1.2.10.12.0
   PyTorch                             torch-neuron-1.9.1.2.10.12.0

Neuron 2.18.2 (04/25/2024)
---------------------------

Trn1 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.18.2:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.20.22.0
   Driver                              aws-neuronx-dkms-2.16.7.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.9.1.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.9.0.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.20.13.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.20.13.0
   OCI                                 aws-neuronx-oci-hook-2.3.0.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.20.22.0
   System Tools                        aws-neuronx-tools-2.17.1.0
   Framework                           libneuronxla-2.0.965
   Framework                           libneuronxla-0.5.971
   Compiler                            neuronx-cc-2.13.72.0
   Neuron Distributed                  neuronx_distributed-0.7.0
   TensorBoard                         tensorboard-plugin-neuronx-2.6.7.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.10.19.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.7.4.2.10.19.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.10.19.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.10.19.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.7.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.14.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.1.2.2.1.0
   PyTorch                             torch_xla-1.13.1+torchneurone
   PyTorch                             torch_xla-2.1.2
   Transformers Neuron                 transformers-neuronx-0.10.0.360

Inf2 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.18.2:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.20.22.0
   Driver                              aws-neuronx-dkms-2.16.7.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.9.1.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.9.0.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.20.13.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.20.13.0
   OCI                                 aws-neuronx-oci-hook-2.3.0.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.20.22.0
   System Tools                        aws-neuronx-tools-2.17.1.0
   Framework                           libneuronxla-2.0.965
   Framework                           libneuronxla-0.5.971
   Compiler                            neuronx-cc-2.13.72.0
   Neuron Distributed                  neuronx_distributed-0.7.0
   TensorBoard                         tensorboard-plugin-neuronx-2.6.7.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.10.19.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.7.4.2.10.19.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.10.19.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.10.19.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.14.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.1.2.2.1.0
   PyTorch                             torch_xla-1.13.1+torchneurone
   PyTorch                             torch_xla-2.1.2
   Transformers Neuron                 transformers-neuronx-0.10.0.360

Inf1 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.18.2:

   Component                           Package
   Driver                              aws-neuronx-dkms-2.16.7.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.20.13.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.20.13.0
   OCI                                 aws-neuronx-oci-hook-2.3.0.0
   System Tools                        aws-neuronx-tools-2.17.1.0
   Compiler                            dmlc_nnvm-1.19.0.0
   Compiler                            dmlc_topi-1.19.0.0
   Compiler                            dmlc_tvm-1.19.0.0
   Compiler                            inferentia_hwm-1.17.0.0
   MXNet                               mx_neuron-1.8.0.2.4.50.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.22.0.0
   Perf Tools                          neuronperf-1.8.55.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.10.19.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.7.4.2.10.19.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.10.19.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.10.19.0
   TensorFlow                          tensorflow-neuron-2.10.1.2.10.19.0
   TensorFlow                          tensorflow-neuron-2.7.4.2.10.19.0
   TensorFlow                          tensorflow-neuron-2.8.4.2.10.19.0
   TensorFlow                          tensorflow-neuron-2.9.3.2.10.19.0
   PyTorch                             torch-neuron-1.10.2.2.9.74.0
   PyTorch                             torch-neuron-1.11.0.2.9.74.0
   PyTorch                             torch-neuron-1.12.1.2.9.74.0
   PyTorch                             torch-neuron-1.13.1.2.9.74.0
   PyTorch                             torch-neuron-1.9.1.2.9.74.0


Neuron 2.18.1 (04/10/2024)
---------------------------

Trn1 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.18.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.20.22.0
   Driver                              aws-neuronx-dkms-2.16.7.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.9.1.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.9.0.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.20.13.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.20.13.0
   OCI                                 aws-neuronx-oci-hook-2.3.0.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.20.22.0
   System Tools                        aws-neuronx-tools-2.17.1.0
   Framework                           libneuronxla-2.0.965
   Framework                           libneuronxla-0.5.971
   Compiler                            neuronx-cc-2.13.68.0
   Neuron Distributed                  neuronx_distributed-0.7.0
   TensorBoard                         tensorboard-plugin-neuronx-2.6.7.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.10.19.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.7.4.2.10.19.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.10.19.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.10.19.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.7.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.14.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.1.2.2.1.0
   PyTorch                             torch_xla-1.13.1+torchneurone
   PyTorch                             torch_xla-2.1.2
   Transformers Neuron                 transformers-neuronx-0.10.0.360

Inf2 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.18.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.20.22.0
   Driver                              aws-neuronx-dkms-2.16.7.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.9.1.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.9.0.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.20.13.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.20.13.0
   OCI                                 aws-neuronx-oci-hook-2.3.0.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.20.22.0
   System Tools                        aws-neuronx-tools-2.17.1.0
   Framework                           libneuronxla-2.0.965
   Framework                           libneuronxla-0.5.971
   Compiler                            neuronx-cc-2.13.68.0
   Neuron Distributed                  neuronx_distributed-0.7.0
   TensorBoard                         tensorboard-plugin-neuronx-2.6.7.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.10.19.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.7.4.2.10.19.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.10.19.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.10.19.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.14.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.1.2.2.1.0
   PyTorch                             torch_xla-1.13.1+torchneurone
   PyTorch                             torch_xla-2.1.2
   Transformers Neuron                 transformers-neuronx-0.10.0.360

Inf1 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.18.1:

   Component                           Package
   Driver                              aws-neuronx-dkms-2.16.7.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.20.13.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.20.13.0
   OCI                                 aws-neuronx-oci-hook-2.3.0.0
   System Tools                        aws-neuronx-tools-2.17.1.0
   Compiler                            dmlc_nnvm-1.19.0.0
   Compiler                            dmlc_topi-1.19.0.0
   Compiler                            dmlc_tvm-1.19.0.0
   Compiler                            inferentia_hwm-1.17.0.0
   MXNet                               mx_neuron-1.8.0.2.4.50.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.22.0.0
   Perf Tools                          neuronperf-1.8.55.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.10.19.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.7.4.2.10.19.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.10.19.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.10.19.0
   TensorFlow                          tensorflow-neuron-2.10.1.2.10.19.0
   TensorFlow                          tensorflow-neuron-2.7.4.2.10.19.0
   TensorFlow                          tensorflow-neuron-2.8.4.2.10.19.0
   TensorFlow                          tensorflow-neuron-2.9.3.2.10.19.0
   PyTorch                             torch-neuron-1.10.2.2.9.74.0
   PyTorch                             torch-neuron-1.11.0.2.9.74.0
   PyTorch                             torch-neuron-1.12.1.2.9.74.0
   PyTorch                             torch-neuron-1.13.1.2.9.74.0
   PyTorch                             torch-neuron-1.9.1.2.9.74.0

Neuron 2.18.0 (04/01/2024)
---------------------------

Trn1 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.18.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.20.22.0
   Driver                              aws-neuronx-dkms-2.16.7.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.9.1.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.9.0.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.20.13.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.20.13.0
   OCI                                 aws-neuronx-oci-hook-2.3.0.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.20.22.0
   System Tools                        aws-neuronx-tools-2.17.1.0
   Framework                           libneuronxla-2.0.965
   Framework                           libneuronxla-0.5.971
   Compiler                            neuronx-cc-2.13.66.0
   Neuron Distributed                  neuronx_distributed-0.7.0
   TensorBoard                         tensorboard-plugin-neuronx-2.6.7.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.10.19.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.7.4.2.10.19.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.10.19.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.10.19.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.7.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.14.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.1.2.2.1.0
   PyTorch                             torch_xla-1.13.1+torchneurone
   PyTorch                             torch_xla-2.1.2
   Transformers Neuron                 transformers-neuronx-0.10.0.21

Inf2 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.18.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.20.22.0
   Driver                              aws-neuronx-dkms-2.16.7.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.9.1.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.9.0.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.20.13.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.20.13.0
   OCI                                 aws-neuronx-oci-hook-2.3.0.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.20.22.0
   System Tools                        aws-neuronx-tools-2.17.1.0
   Framework                           libneuronxla-2.0.965
   Framework                           libneuronxla-0.5.971
   Compiler                            neuronx-cc-2.13.66.0
   Neuron Distributed                  neuronx_distributed-0.7.0
   TensorBoard                         tensorboard-plugin-neuronx-2.6.7.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.10.19.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.7.4.2.10.19.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.10.19.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.10.19.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.14.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.1.2.2.1.0
   PyTorch                             torch_xla-1.13.1+torchneurone
   PyTorch                             torch_xla-2.1.2
   Transformers Neuron                 transformers-neuronx-0.10.0.21

Inf1 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.18.0:

   Component                           Package
   Driver                              aws-neuronx-dkms-2.16.7.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.20.13.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.20.13.0
   OCI                                 aws-neuronx-oci-hook-2.3.0.0
   System Tools                        aws-neuronx-tools-2.17.1.0
   Compiler                            dmlc_nnvm-1.19.0.0
   Compiler                            dmlc_topi-1.19.0.0
   Compiler                            dmlc_tvm-1.19.0.0
   Compiler                            inferentia_hwm-1.17.0.0
   MXNet                               mx_neuron-1.8.0.2.4.50.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.22.0.0
   Perf Tools                          neuronperf-1.8.55.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.10.19.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.7.4.2.10.19.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.10.19.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.10.19.0
   TensorFlow                          tensorflow-neuron-2.10.1.2.10.19.0
   TensorFlow                          tensorflow-neuron-2.7.4.2.10.19.0
   TensorFlow                          tensorflow-neuron-2.8.4.2.10.19.0
   TensorFlow                          tensorflow-neuron-2.9.3.2.10.19.0
   PyTorch                             torch-neuron-1.10.2.2.9.74.0
   PyTorch                             torch-neuron-1.11.0.2.9.74.0
   PyTorch                             torch-neuron-1.12.1.2.9.74.0
   PyTorch                             torch-neuron-1.13.1.2.9.74.0
   PyTorch                             torch-neuron-1.9.1.2.9.74.0


Neuron 2.17.0 (02/13/2024)
---------------------------

Trn1 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.17.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.20.11.0
   Driver                              aws-neuronx-dkms-2.15.9.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.9.1.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.9.0.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.19.16.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.19.16.0
   OCI                                 aws-neuronx-oci-hook-2.2.45.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.20.11.0
   System Tools                        aws-neuronx-tools-2.17.0.0
   Framework                           libneuronxla-2.0.755
   Framework                           libneuronxla-0.5.809
   Compiler                            neuronx-cc-2.12.68.0
   Neuron Distributed                  neuronx_distributed-0.6.0
   Compiler                            neuronx_hwm-2.12.0.0
   TensorBoard                         tensorboard-plugin-neuronx-2.6.1.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.10.8.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.7.4.2.10.8.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.10.8.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.10.8.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.7.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.13.1
   Torch Neuron (native PyTorch)       torch-neuronx-2.0.0.2.0.1b0
   Torch Neuron (native PyTorch)       torch-neuronx-2.1.1.2.0.1b0
   PyTorch                             torch_xla-1.13.1+torchneurond
   PyTorch                             torch_xla-2.1.1
   Transformers Neuron                 transformers-neuronx-0.9.474

Inf2 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.17.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.20.11.0
   Driver                              aws-neuronx-dkms-2.15.9.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.9.1.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.9.0.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.19.16.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.19.16.0
   OCI                                 aws-neuronx-oci-hook-2.2.45.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.20.11.0
   System Tools                        aws-neuronx-tools-2.17.0.0
   Framework                           libneuronxla-2.0.755
   Framework                           libneuronxla-0.5.809
   Compiler                            neuronx-cc-2.12.68.0
   Neuron Distributed                  neuronx_distributed-0.6.0
   Compiler                            neuronx_hwm-2.12.0.0
   TensorBoard                         tensorboard-plugin-neuronx-2.6.1.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.10.8.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.7.4.2.10.8.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.10.8.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.10.8.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.13.1
   Torch Neuron (native PyTorch)       torch-neuronx-2.0.0.2.0.1b0
   Torch Neuron (native PyTorch)       torch-neuronx-2.1.1.2.0.1b0
   PyTorch                             torch_xla-1.13.1+torchneurond
   PyTorch                             torch_xla-2.1.1
   Transformers Neuron                 transformers-neuronx-0.9.474

Inf1 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.17.0:

   Component                           Package
   Driver                              aws-neuronx-dkms-2.15.9.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.19.16.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.19.16.0
   OCI                                 aws-neuronx-oci-hook-2.2.45.0
   System Tools                        aws-neuronx-tools-2.17.0.0
   Compiler                            dmlc_nnvm-1.18.2.0
   Compiler                            dmlc_topi-1.18.2.0
   Compiler                            dmlc_tvm-1.18.2.0
   Compiler                            inferentia_hwm-1.16.2.0
   MXNet                               mx_neuron-1.8.0.2.4.40.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.21.0.0
   Perf Tools                          neuronperf-1.8.15.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.10.8.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.7.4.2.10.8.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.10.8.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.10.8.0
   TensorFlow                          tensorflow-neuron-2.10.1.2.10.8.0
   TensorFlow                          tensorflow-neuron-2.7.4.2.10.8.0
   TensorFlow                          tensorflow-neuron-2.8.4.2.10.8.0
   TensorFlow                          tensorflow-neuron-2.9.3.2.10.8.0
   PyTorch                             torch-neuron-1.10.2.2.9.17.0
   PyTorch                             torch-neuron-1.11.0.2.9.17.0
   PyTorch                             torch-neuron-1.12.1.2.9.17.0
   PyTorch                             torch-neuron-1.13.1.2.9.17.0
   PyTorch                             torch-neuron-1.9.1.2.9.17.0


Neuron 2.16.1 (01/18/2024)
---------------------------

Trn1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.16.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.19.7.0
   Driver                              aws-neuronx-dkms-2.15.9.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.9.1.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.9.0.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.19.16.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.19.16.0
   OCI                                 aws-neuronx-oci-hook-2.2.45.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.19.5.0
   System Tools                        aws-neuronx-tools-2.16.1.0
   Framework                           libneuronxla-2.0.498
   Framework                           libneuronxla-0.5.669
   Compiler                            neuronx-cc-2.12.68.0
   Neuron Distributed                  neuronx_distributed-0.6.0
   Compiler                            neuronx_hwm-2.12.0.0
   TensorBoard                         tensorboard-plugin-neuronx-2.6.1.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.10.8.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.7.4.2.10.8.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.10.8.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.10.8.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.7.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.13.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.0.0.2.0.1b0
   Torch Neuron (native PyTorch)       torch-neuronx-2.1.1.2.0.0b0
   PyTorch                             torch_xla-1.13.1+torchneurond
   PyTorch                             torch_xla-2.1.1
   Transformers Neuron                 transformers-neuronx-0.9.474

Inf2 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.16.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.19.7.0
   Driver                              aws-neuronx-dkms-2.15.9.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.9.1.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.9.0.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.19.16.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.19.16.0
   OCI                                 aws-neuronx-oci-hook-2.2.45.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.19.5.0
   System Tools                        aws-neuronx-tools-2.16.1.0
   Framework                           libneuronxla-2.0.498
   Framework                           libneuronxla-0.5.669
   Compiler                            neuronx-cc-2.12.68.0
   Neuron Distributed                  neuronx_distributed-0.6.0
   Compiler                            neuronx_hwm-2.12.0.0
   TensorBoard                         tensorboard-plugin-neuronx-2.6.1.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.10.8.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.7.4.2.10.8.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.10.8.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.10.8.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.13.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.0.0.2.0.1b0
   Torch Neuron (native PyTorch)       torch-neuronx-2.1.1.2.0.0b0
   PyTorch                             torch_xla-1.13.1+torchneurond
   PyTorch                             torch_xla-2.1.1
   Transformers Neuron                 transformers-neuronx-0.9.474

Inf1 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.16.1:

   Component                           Package
   Driver                              aws-neuronx-dkms-2.15.9.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.19.16.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.19.16.0
   OCI                                 aws-neuronx-oci-hook-2.2.45.0
   System Tools                        aws-neuronx-tools-2.16.1.0
   Compiler                            dmlc_nnvm-1.18.2.0
   Compiler                            dmlc_topi-1.18.2.0
   Compiler                            dmlc_tvm-1.18.2.0
   Compiler                            inferentia_hwm-1.16.2.0
   MXNet                               mx_neuron-1.8.0.2.4.40.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.21.0.0
   Perf Tools                          neuronperf-1.8.15.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.10.8.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.7.4.2.10.8.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.10.8.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.10.8.0
   TensorFlow                          tensorflow-neuron-2.10.1.2.10.8.0
   TensorFlow                          tensorflow-neuron-2.7.4.2.10.8.0
   TensorFlow                          tensorflow-neuron-2.8.4.2.10.8.0
   TensorFlow                          tensorflow-neuron-2.9.3.2.10.8.0
   PyTorch                             torch-neuron-1.10.2.2.9.17.0
   PyTorch                             torch-neuron-1.11.0.2.9.17.0
   PyTorch                             torch-neuron-1.12.1.2.9.17.0
   PyTorch                             torch-neuron-1.13.1.2.9.17.0
   PyTorch                             torch-neuron-1.9.1.2.9.17.0


Neuron 2.16.0 (12/21/2023)
---------------------------

Trn1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.16.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.19.7.0
   Driver                              aws-neuronx-dkms-2.15.9.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.9.1.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.9.0.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.19.16.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.19.16.0
   OCI                                 aws-neuronx-oci-hook-2.2.45.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.19.5.0
   System Tools                        aws-neuronx-tools-2.16.1.0
   Framework                           libneuronxla-2.0.498
   Framework                           libneuronxla-0.5.669
   Compiler                            neuronx-cc-2.12.54.0
   Neuron Distributed                  neuronx_distributed-0.6.0
   Compiler                            neuronx_hwm-2.12.0.0
   TensorBoard                         tensorboard-plugin-neuronx-2.6.1.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.10.8.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.7.4.2.10.8.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.10.8.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.10.8.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.7.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.13.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.0.0.2.0.1b0
   Torch Neuron (native PyTorch)       torch-neuronx-2.1.1.2.0.0b0
   PyTorch                             torch_xla-1.13.1+torchneurond
   PyTorch                             torch_xla-2.1.1
   Transformers Neuron                 transformers-neuronx-0.9.474

Inf2 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.16.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.19.7.0
   Driver                              aws-neuronx-dkms-2.15.9.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.9.1.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.9.0.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.19.16.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.19.16.0
   OCI                                 aws-neuronx-oci-hook-2.2.45.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.19.5.0
   System Tools                        aws-neuronx-tools-2.16.1.0
   Framework                           libneuronxla-2.0.498
   Framework                           libneuronxla-0.5.669
   Compiler                            neuronx-cc-2.12.54.0
   Neuron Distributed                  neuronx_distributed-0.6.0
   Compiler                            neuronx_hwm-2.12.0.0
   TensorBoard                         tensorboard-plugin-neuronx-2.6.1.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.10.8.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.7.4.2.10.8.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.10.8.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.10.8.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.13.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.0.0.2.0.1b0
   Torch Neuron (native PyTorch)       torch-neuronx-2.1.1.2.0.0b0
   PyTorch                             torch_xla-1.13.1+torchneurond
   PyTorch                             torch_xla-2.1.1
   Transformers Neuron                 transformers-neuronx-0.9.474

Inf1 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.16.0:

   Component                           Package
   Driver                              aws-neuronx-dkms-2.15.9.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.19.16.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.19.16.0
   OCI                                 aws-neuronx-oci-hook-2.2.45.0
   System Tools                        aws-neuronx-tools-2.16.1.0
   Compiler                            dmlc_nnvm-1.18.2.0
   Compiler                            dmlc_topi-1.18.2.0
   Compiler                            dmlc_tvm-1.18.2.0
   Compiler                            inferentia_hwm-1.16.2.0
   MXNet                               mx_neuron-1.8.0.2.4.40.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.21.0.0
   Perf Tools                          neuronperf-1.8.15.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.10.8.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.7.4.2.10.8.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.10.8.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.10.8.0
   TensorFlow                          tensorflow-neuron-2.10.1.2.10.8.0
   TensorFlow                          tensorflow-neuron-2.7.4.2.10.8.0
   TensorFlow                          tensorflow-neuron-2.8.4.2.10.8.0
   TensorFlow                          tensorflow-neuron-2.9.3.2.10.8.0
   PyTorch                             torch-neuron-1.10.2.2.9.17.0
   PyTorch                             torch-neuron-1.11.0.2.9.17.0
   PyTorch                             torch-neuron-1.12.1.2.9.17.0
   PyTorch                             torch-neuron-1.13.1.2.9.17.0
   PyTorch                             torch-neuron-1.9.1.2.9.17.0



Neuron 2.15.2 (11/17/2023)
--------------------------------------

Trn1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.15.2:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.18.19.0
   Driver                              aws-neuronx-dkms-2.14.5.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.8.1.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.8.0.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.18.3.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.18.3.0
   OCI                                 aws-neuronx-oci-hook-2.2.27.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.18.15.0
   System Tools                        aws-neuronx-tools-2.15.4.0
   Framework                           libneuronxla-1.0.680
   Framework                           libneuronxla-0.5.570
   Compiler                            neuronx-cc-2.11.0.35
   Neuron Distributed                  neuronx_distributed-0.5.0
   Compiler                            neuronx_hwm-2.11.0.2
   TensorBoard                         tensorboard-plugin-neuronx-2.5.43.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.10.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.7.4.2.10.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.10.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.10.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.7.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.12.1
   Torch Neuron (native PyTorch)       torch-neuronx-2.0.0.2.0.1b0
   PyTorch                             torch_xla-1.13.1+torchneuronc
   PyTorch                             torch_xla-2.0.0+torchneuron0
   Transformers Neuron                 transformers-neuronx-0.8.268

Inf2 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.15.2:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.18.19.0
   Driver                              aws-neuronx-dkms-2.14.5.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.8.1.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.8.0.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.18.3.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.18.3.0
   OCI                                 aws-neuronx-oci-hook-2.2.27.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.18.15.0
   System Tools                        aws-neuronx-tools-2.15.4.0
   Framework                           libneuronxla-1.0.680
   Framework                           libneuronxla-0.5.570
   Compiler                            neuronx-cc-2.11.0.35
   Neuron Distributed                  neuronx_distributed-0.5.0
   Compiler                            neuronx_hwm-2.11.0.2
   TensorBoard                         tensorboard-plugin-neuronx-2.5.43.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.10.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.7.4.2.10.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.10.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.10.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.12.1
   Torch Neuron (native PyTorch)       torch-neuronx-2.0.0.2.0.1b0
   PyTorch                             torch_xla-1.13.1+torchneuronc
   PyTorch                             torch_xla-2.0.0+torchneuron0
   Transformers Neuron                 transformers-neuronx-0.8.268

Inf1 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.15.2:

   Component                           Package
   Driver                              aws-neuronx-dkms-2.14.5.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.18.3.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.18.3.0
   OCI                                 aws-neuronx-oci-hook-2.2.27.0
   System Tools                        aws-neuronx-tools-2.15.4.0
   Compiler                            dmlc_nnvm-1.18.1.0
   Compiler                            dmlc_topi-1.18.1.0
   Compiler                            dmlc_tvm-1.18.1.0
   Compiler                            inferentia_hwm-1.16.1.0
   MXNet                               mx_neuron-1.8.0.2.4.25.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.20.3.0
   Perf Tools                          neuronperf-1.8.9.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.10.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.7.4.2.10.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.10.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.10.2.0
   TensorFlow                          tensorflow-neuron-2.10.1.2.10.2.0
   TensorFlow                          tensorflow-neuron-2.7.4.2.10.2.0
   TensorFlow                          tensorflow-neuron-2.8.4.2.10.2.0
   TensorFlow                          tensorflow-neuron-2.9.3.2.10.2.0
   PyTorch                             torch-neuron-1.10.2.2.9.6.0
   PyTorch                             torch-neuron-1.11.0.2.9.6.0
   PyTorch                             torch-neuron-1.12.1.2.9.6.0
   PyTorch                             torch-neuron-1.13.1.2.9.6.0
   PyTorch                             torch-neuron-1.9.1.2.9.6.0
   Runtime Library                     libnrt.so (Version 2.18.15)


Neuron 2.15.1 (11/09/2023)
--------------------------------------

Trn1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.15.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.18.19.0
   Driver                              aws-neuronx-dkms-2.14.5.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.8.1.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.8.0.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.18.3.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.18.3.0
   OCI                                 aws-neuronx-oci-hook-2.2.27.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.18.15.0
   System Tools                        aws-neuronx-tools-2.15.4.0
   Framework                           libneuronxla-1.0.680
   Framework                           libneuronxla-0.5.570
   Compiler                            neuronx-cc-2.11.0.34
   Neuron Distributed                  neuronx_distributed-0.5.0
   Compiler                            neuronx_hwm-2.11.0.2
   TensorBoard                         tensorboard-plugin-neuronx-2.5.43.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.10.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.7.4.2.10.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.10.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.10.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.7.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.12.1
   Torch Neuron (native PyTorch)       torch-neuronx-2.0.0.2.0.1b0
   PyTorch                             torch_xla-1.13.1+torchneuronc
   PyTorch                             torch_xla-2.0.0+torchneuron0
   Transformers Neuron                 transformers-neuronx-0.8.268

Inf2 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.15.1:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.18.19.0
   Driver                              aws-neuronx-dkms-2.14.5.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.8.1.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.8.0.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.18.3.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.18.3.0
   OCI                                 aws-neuronx-oci-hook-2.2.27.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.18.15.0
   System Tools                        aws-neuronx-tools-2.15.4.0
   Framework                           libneuronxla-1.0.680
   Framework                           libneuronxla-0.5.570
   Compiler                            neuronx-cc-2.11.0.34
   Neuron Distributed                  neuronx_distributed-0.5.0
   Compiler                            neuronx_hwm-2.11.0.2
   TensorBoard                         tensorboard-plugin-neuronx-2.5.43.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.10.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.7.4.2.10.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.10.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.10.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.12.1
   Torch Neuron (native PyTorch)       torch-neuronx-2.0.0.2.0.1b0
   PyTorch                             torch_xla-1.13.1+torchneuronc
   PyTorch                             torch_xla-2.0.0+torchneuron0
   Transformers Neuron                 transformers-neuronx-0.8.268

Inf1 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.15.1:

   Component                           Package
   Driver                              aws-neuronx-dkms-2.14.5.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.18.3.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.18.3.0
   OCI                                 aws-neuronx-oci-hook-2.2.27.0
   System Tools                        aws-neuronx-tools-2.15.4.0
   Compiler                            dmlc_nnvm-1.18.1.0
   Compiler                            dmlc_topi-1.18.1.0
   Compiler                            dmlc_tvm-1.18.1.0
   Compiler                            inferentia_hwm-1.16.1.0
   MXNet                               mx_neuron-1.8.0.2.4.25.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.20.3.0
   Perf Tools                          neuronperf-1.8.9.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.10.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.7.4.2.10.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.10.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.10.2.0
   TensorFlow                          tensorflow-neuron-2.10.1.2.10.2.0
   TensorFlow                          tensorflow-neuron-2.7.4.2.10.2.0
   TensorFlow                          tensorflow-neuron-2.8.4.2.10.2.0
   TensorFlow                          tensorflow-neuron-2.9.3.2.10.2.0
   PyTorch                             torch-neuron-1.10.2.2.9.6.0
   PyTorch                             torch-neuron-1.11.0.2.9.6.0
   PyTorch                             torch-neuron-1.12.1.2.9.6.0
   PyTorch                             torch-neuron-1.13.1.2.9.6.0
   PyTorch                             torch-neuron-1.9.1.2.9.6.0
   Runtime Library                     libnrt.so (Version 2.18.15)


Neuron 2.15.0 (10/26/2023)
--------------------------------------

Trn1 packages
^^^^^^^^^^^^^

.. code-block:: text

   List of packages in Neuron 2.15.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.18.18.0
   Driver                              aws-neuronx-dkms-2.14.5.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.8.1.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.8.0.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.18.3.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.18.3.0
   OCI                                 aws-neuronx-oci-hook-2.2.27.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.18.14.0
   System Tools                        aws-neuronx-tools-2.15.4.0
   Framework                           libneuronxla-1.0.663
   Framework                           libneuronxla-0.5.538
   Compiler                            neuronx-cc-2.11.0.34
   Neuron Distributed                  neuronx_distributed-0.5.0
   Compiler                            neuronx_hwm-2.11.0.2
   TensorBoard                         tensorboard-plugin-neuronx-2.5.43.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.10.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.7.4.2.10.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.10.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.10.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.7.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.12.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.0.0.2.0.0b0
   PyTorch                             torch_xla-1.13.1+torchneuronc
   PyTorch                             torch_xla-2.0.0+torchneuron0
   Transformers Neuron                 transformers-neuronx-0.8.268

Inf2 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.15.0:

   Component                           Package
   Collective Communication Library    aws-neuronx-collectives-2.18.18.0
   Driver                              aws-neuronx-dkms-2.14.5.0
   CustomOps                           aws-neuronx-gpsimd-customop-lib-0.8.1.0
   CustomOps Tools                     aws-neuronx-gpsimd-tools-0.8.0.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.18.3.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.18.3.0
   OCI                                 aws-neuronx-oci-hook-2.2.27.0
   General                             aws-neuronx-runtime-discovery-2.9
   Runtime Library                     aws-neuronx-runtime-lib-2.18.14.0
   System Tools                        aws-neuronx-tools-2.15.4.0
   Framework                           libneuronxla-1.0.663
   Framework                           libneuronxla-0.5.538
   Compiler                            neuronx-cc-2.11.0.34
   Neuron Distributed                  neuronx_distributed-0.5.0
   Compiler                            neuronx_hwm-2.11.0.2
   TensorBoard                         tensorboard-plugin-neuronx-2.5.43.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.10.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.7.4.2.10.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.10.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.10.2.0
   TensorFlow                          tensorflow-neuronx-2.10.1.2.1.0
   TensorFlow                          tensorflow-neuronx-2.8.4.2.1.0
   TensorFlow                          tensorflow-neuronx-2.9.3.2.1.0
   Torch Neuron (native PyTorch)       torch-neuronx-1.13.1.1.12.0
   Torch Neuron (native PyTorch)       torch-neuronx-2.0.0.2.0.0b0
   PyTorch                             torch_xla-1.13.1+torchneuronc
   PyTorch                             torch_xla-2.0.0+torchneuron0
   Transformers Neuron                 transformers-neuronx-0.8.268

Inf1 packages
^^^^^^^^^^^^^
.. code-block:: text

   List of packages in Neuron 2.15.0:

   Component                           Package
   Driver                              aws-neuronx-dkms-2.14.5.0
   Kubernetes Plugin                   aws-neuronx-k8-plugin-2.18.3.0
   Kubernetes Scheduler                aws-neuronx-k8-scheduler-2.18.3.0
   OCI                                 aws-neuronx-oci-hook-2.2.27.0
   System Tools                        aws-neuronx-tools-2.15.4.0
   Compiler                            dmlc_nnvm-1.18.1.0
   Compiler                            dmlc_topi-1.18.1.0
   Compiler                            dmlc_tvm-1.18.1.0
   Compiler                            inferentia_hwm-1.16.1.0
   MXNet                               mx_neuron-1.8.0.2.4.25.0
   MXNet                               mxnet_neuron-1.5.1.1.10.0.0
   Compiler                            neuron-cc-1.20.3.0
   Perf Tools                          neuronperf-1.8.9.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.10.1.2.10.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.7.4.2.10.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.8.4.2.10.2.0
   TensorFlow Model Server             tensorflow-model-server-neuronx-2.9.3.2.10.2.0
   TensorFlow                          tensorflow-neuron-2.10.1.2.10.2.0
   TensorFlow                          tensorflow-neuron-2.7.4.2.10.2.0
   TensorFlow                          tensorflow-neuron-2.8.4.2.10.2.0
   TensorFlow                          tensorflow-neuron-2.9.3.2.10.2.0
   PyTorch                             torch-neuron-1.10.2.2.9.6.0
   PyTorch                             torch-neuron-1.11.0.2.9.6.0
   PyTorch                             torch-neuron-1.12.1.2.9.6.0
   PyTorch                             torch-neuron-1.13.1.2.9.6.0
   PyTorch                             torch-neuron-1.9.1.2.9.6.0
   Runtime Library                     libnrt.so (Version 2.18.14)
