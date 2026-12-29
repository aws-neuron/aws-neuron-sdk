.. meta::
   :description: Install the AWS Neuron SDK driver, runtime, tools, and a framework on a Trn3 Gen2 (trn3en.24xlarge) instance with an aarch64 host CPU.
   :keywords: AWS Neuron, setup, install, aarch64, arm64, Trn3 Gen2, trn3en.24xlarge, DLC
   :date-modified: 2026-12-22

.. _setup-aarch64-how-to:

How to set up Neuron on an aarch64 Trn3 Gen2 instance
=====================================================

Task overview
-------------

Choose a Neuron Deep Learning AMI (DLAMI), run a Neuron Deep Learning Container (DLC), or install the AWS Neuron SDK manually on a Trn3 Gen2 instance (``trn3en.24xlarge``).

Use a Neuron DLAMI
------------------

Choose an Arm64 DLAMI for your operating system and framework from :ref:`neuron-dlami-arm64`. Launch ``trn3en.24xlarge`` with that AMI, connect to the instance, and run ``neuron-ls`` to confirm that Neuron detects the devices. Use the Base DLAMI if you want to run a DLC on a host with the Neuron driver already installed.

.. _setup-aarch64-dlc:

Run a Neuron DLC
----------------

Use a host with the Neuron driver and tools installed. Install and start Docker on the instance. Run ``neuron-ls`` on the host to check that the Neuron driver can see the devices.

Pull the multi-architecture image tag. Docker selects the Arm64 image on Trn3 Gen2. The following example pulls the vLLM Neuron DLC and runs ``neuron-ls`` inside the container with access to one Neuron device.

.. code-block:: bash

   image=public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.4.0-neuronx-py314-sdk2.34.1-ubuntu26.04
   docker pull "$image"
   docker image inspect --format '{{.Os}}/{{.Architecture}}' "$image"
   docker run --rm --device=/dev/neuron0 --entrypoint neuron-ls "$image"

The architecture check prints ``linux/arm64``. Check that ``neuron-ls`` detects a Neuron device in the container. For other images, see :ref:`aarch64-neuron-dlc-images`.

Install the Neuron SDK manually
-------------------------------

The manual installation uses the same Neuron repositories and package names as on x86_64 hosts. On a Trn3 Gen2 instance, ``apt``, ``dnf``, and ``pip`` select the ``arm64`` Debian packages, the ``aarch64`` RPM packages, and the ``linux_aarch64`` wheels for you. Do not add a ``--platform`` option, and do not copy an exact ``torch-neuronx`` version pin from an x86_64 host. See :ref:`aarch64-packages-ref`.

.. TODO: Verify these commands on trn3en.24xlarge after the Neuron 2.34.1 packages
   are published. As of 12/16 the public apt repository lists only amd64, and the
   pip repository has no linux_aarch64 wheels.

Prerequisites
~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Requirement
     - Details
   * - Instance
     - A running ``trn3en.24xlarge`` instance. Use the Arm64 (``arm64``) version of the operating system AMI.
   * - Operating system
     - Ubuntu 24.04, Ubuntu 26.04, or Amazon Linux 2023. TorchNeuron runs on Ubuntu only. See :ref:`aarch64-platform-spec-ref`. To run TorchNeuron in an Ubuntu 22.04 container on an Amazon Linux 2023 host, see :ref:`setup-aarch64-ubuntu2204-container`.
   * - Python
     - Python 3.12, 3.13, or 3.14 for TorchNeuron. Python 3.11, 3.12, 3.13, or 3.14 for JAX NeuronX.
   * - Access
     - ``sudo`` access, and Internet access to the Neuron repositories.

Instructions
~~~~~~~~~~~~

.. tab-set::

   .. tab-item:: Ubuntu 24.04 and 26.04
      :sync: ubuntu

      **1: Configure the Neuron package repository.**

      .. code-block:: bash

         . /etc/os-release
         sudo install -m 0755 -d /etc/apt/keyrings
         wget -qO - https://apt.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB | sudo gpg --batch --yes --dearmor -o /etc/apt/keyrings/neuron.gpg
         sudo tee /etc/apt/sources.list.d/neuron.list > /dev/null <<EOF
         deb [signed-by=/etc/apt/keyrings/neuron.gpg] https://apt.repos.neuron.amazonaws.com ${VERSION_CODENAME} main
         EOF
         sudo apt-get update -y

      **2: Install the Neuron driver, runtime, and tools.**

      .. code-block:: bash

         sudo apt-get install -y linux-headers-$(uname -r) git
         sudo apt-get install -y aws-neuronx-dkms
         sudo apt-get install -y aws-neuronx-collectives aws-neuronx-runtime-lib
         sudo apt-get install -y aws-neuronx-tools
         export PATH=/opt/aws/neuron/bin:$PATH

      **3: Install EFA.** EFA is necessary only for workloads that use more than one instance. Use EFA installer 1.52.0 or later.

      .. code-block:: bash

         curl -O https://efa-installer.amazonaws.com/aws-efa-installer-latest.tar.gz
         tar -xvf aws-efa-installer-latest.tar.gz
         cd aws-efa-installer && sudo bash efa_installer.sh --yes
         cd
         sudo rm -rf aws-efa-installer-latest.tar.gz aws-efa-installer

      **4: Install a framework.**

      .. tab-set::

         .. tab-item:: PyTorch 2.14

            .. code-block:: bash

               sudo apt-get install -y python3.12-venv g++
               python3.12 -m venv ~/aws_neuron_venv_pytorch_2_14
               source ~/aws_neuron_venv_pytorch_2_14/bin/activate
               python -m pip install --upgrade pip
               python -m pip install "torch-neuronx==2.14.3.*" "neuronx-cc==2.*" nki \
                 --extra-index-url https://pip.repos.neuron.amazonaws.com \
                 --extra-index-url https://download.pytorch.org/whl/cpu

            On Ubuntu 26.04, use ``python3.14`` in place of ``python3.12``.

         .. tab-item:: JAX 0.11.2

            .. code-block:: bash

               sudo apt-get install -y python3-venv
               python3 -m venv ~/aws_neuron_venv_jax
               source ~/aws_neuron_venv_jax/bin/activate
               python -m pip install --upgrade pip
               python -m pip install "jax-neuronx[stable]" \
                 --extra-index-url https://pip.repos.neuron.amazonaws.com

            For JAX verification steps, see :ref:`jax-install-aarch64`.

   .. tab-item:: Amazon Linux 2023
      :sync: al2023

      On Amazon Linux 2023, you can install JAX NeuronX. You can't install TorchNeuron directly on Amazon Linux 2023. To run TorchNeuron in an Ubuntu 22.04 container on this host, see :ref:`setup-aarch64-ubuntu2204-container`.

      **1: Configure the Neuron package repository.**

      .. code-block:: bash

         sudo tee /etc/yum.repos.d/neuron.repo > /dev/null <<EOF
         [neuron]
         name=Neuron YUM Repository
         baseurl=https://yum.repos.neuron.amazonaws.com
         enabled=1
         metadata_expire=0
         EOF
         sudo rpm --import https://yum.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB

      **2: Install the Neuron driver, runtime, and tools.**

      .. code-block:: bash

         sudo dnf install -y kernel-devel-$(uname -r) kernel-headers-$(uname -r)
         sudo dnf install -y aws-neuronx-dkms
         sudo dnf install -y aws-neuronx-collectives aws-neuronx-runtime-lib
         sudo dnf install -y aws-neuronx-tools
         export PATH=/opt/aws/neuron/bin:$PATH

      **3: Install EFA.** EFA is necessary only for workloads that use more than one instance. Use EFA installer 1.52.0 or later.

      .. code-block:: bash

         curl -O https://efa-installer.amazonaws.com/aws-efa-installer-latest.tar.gz
         tar -xvf aws-efa-installer-latest.tar.gz
         cd aws-efa-installer && sudo bash efa_installer.sh --yes
         cd
         sudo rm -rf aws-efa-installer-latest.tar.gz aws-efa-installer

      **4: Install JAX NeuronX.**

      .. code-block:: bash

         sudo dnf install -y python3.11
         python3.11 -m venv ~/aws_neuron_venv_jax
         source ~/aws_neuron_venv_jax/bin/activate
         python -m pip install --upgrade pip
         python -m pip install "jax-neuronx[stable]" \
           --extra-index-url https://pip.repos.neuron.amazonaws.com

      For JAX verification steps, see :ref:`jax-install-aarch64`.

.. _setup-aarch64-ubuntu2204-container:

Install TorchNeuron in an Ubuntu 22.04 container
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

TorchNeuron is tested in Ubuntu 22.04 containers on Amazon Linux 2023 hosts. Ubuntu 22.04 is not tested as a host operating system on Trn3 Gen2. Neuron does not publish an Ubuntu 22.04 container image, so use your own Ubuntu 22.04 Arm64 image. In an Ubuntu 22.04 container, you can install TorchNeuron only.

**1: Set up the host.** On the Amazon Linux 2023 host, complete steps 1 to 3 of the Amazon Linux 2023 instructions to install the Neuron driver, runtime, and tools. Install and start Docker. Run ``neuron-ls`` on the host to check that the Neuron driver can see the devices.

**2: Start the container.** Give the container access to the Neuron devices, as in :ref:`setup-aarch64-dlc`. The following example starts an Ubuntu 22.04 container with access to all 4 Neuron devices on the instance. TorchNeuron on one instance needs no other ``docker run`` options.

.. code-block:: bash

   docker run -it --device=/dev/neuron0 --device=/dev/neuron1 --device=/dev/neuron2 --device=/dev/neuron3 ubuntu:22.04

**3: Install the Neuron runtime and tools in the container.** Run the following commands as ``root`` in the container. Don't install ``aws-neuronx-dkms`` in the container. The driver runs on the host. The ``DEBIAN_FRONTEND`` setting stops the ``tzdata`` package from asking for a time zone in step 4.

.. code-block:: bash

   export DEBIAN_FRONTEND=noninteractive
   apt-get update -y
   apt-get install -y wget gnupg software-properties-common
   . /etc/os-release
   install -m 0755 -d /etc/apt/keyrings
   wget -qO - https://apt.repos.neuron.amazonaws.com/GPG-PUB-KEY-AMAZON-AWS-NEURON.PUB | gpg --batch --yes --dearmor -o /etc/apt/keyrings/neuron.gpg
   tee /etc/apt/sources.list.d/neuron.list > /dev/null <<EOF
   deb [signed-by=/etc/apt/keyrings/neuron.gpg] https://apt.repos.neuron.amazonaws.com ${VERSION_CODENAME} main
   EOF
   apt-get update -y
   apt-get install -y aws-neuronx-collectives aws-neuronx-runtime-lib
   apt-get install -y aws-neuronx-tools
   export PATH=/opt/aws/neuron/bin:$PATH

**4: Install Python 3.12, g++ 12, and libarchive.** The default Python on Ubuntu 22.04 is 3.10, and the standard repositories have no ``python3.12-venv`` package. The Neuron compiler needs ``libarchive``. Without it, every compilation fails with the error ``libarchive.so.13: cannot open shared object file``. ``torch.compile`` on CPU tensors needs ``g++`` 12 and ``python3.12-dev``. The default ``g++`` 11 fails the Inductor C++ compile step, and without ``python3.12-dev`` that step fails with ``Python.h: No such file or directory``. See :ref:`aarch64-tshoot`.

.. code-block:: bash

   add-apt-repository -y ppa:deadsnakes/ppa
   apt-get update -y
   apt-get install -y python3.12-venv python3.12-dev g++-12 libarchive-dev
   ln -sf g++-12 /usr/bin/g++
   g++ --version

**5: Install TorchNeuron.**

.. code-block:: bash

   python3.12 -m venv ~/aws_neuron_venv_pytorch_2_14
   source ~/aws_neuron_venv_pytorch_2_14/bin/activate
   python -m pip install --upgrade pip
   python -m pip install "torch-neuronx==2.14.3.*" "neuronx-cc==2.*" nki \
     --extra-index-url https://pip.repos.neuron.amazonaws.com \
     --extra-index-url https://download.pytorch.org/whl/cpu

Confirm your work
~~~~~~~~~~~~~~~~~

To confirm that Neuron detects the Trainium3 devices on the instance, run the following command on the host or in your virtual environment:

.. code-block:: bash

   neuron-ls

The output is similar to the following. The instance ID and UltraServer ID are different on your instance.

.. code-block:: text

   instance-type: trn3en.24xlarge
   instance-id: i-0123456789abcdef0
   ultraserver-id: 1234567890123456789
   ultraserver-mode: unset
   ultraserver-type: Switch
   ultraserver-size: 36
   ultraserver-instance-index: 6
   ultraserver-supported-modes: 3: 2-node-vertical, 4: single-node
   logical-neuroncore-config: 2
   +--------+--------+----------+--------+-----------+--------------+----------+------+
   | NEURON | NEURON | NEURON   | NEURON | CONNECTED | PCI          | CPU      | NUMA |
   | DEVICE | CORES  | CORE IDS | MEMORY | DEVICES   | BDF          | AFFINITY | NODE |
   +--------+--------+----------+--------+-----------+--------------+----------+------+
   | 0      | 4      | 0-3      | 144 GB | 1, 2, 3   | 0000:64:00.0 | 0-95     | 0    |
   | 1      | 4      | 4-7      | 144 GB | 0, 2, 3   | 0000:6a:00.0 | 0-95     | 0    |
   | 2      | 4      | 8-11     | 144 GB | 0, 1, 3   | 0000:68:00.0 | 0-95     | 0    |
   | 3      | 4      | 12-15    | 144 GB | 0, 1, 2   | 0000:66:00.0 | 0-95     | 0    |
   +--------+--------+----------+--------+-----------+--------------+----------+------+

The output lists four Neuron devices, each with four NeuronCores at ``logical-neuroncore-config: 2``.

Common issues
-------------

.. rubric:: A binary fails with ``exec format error``

- **Possible solution:** You installed an x86_64 package. Install the aarch64 build. See :ref:`aarch64-tshoot`.

Related information
-------------------

- :ref:`aarch64-overview` - Overview of aarch64 support.
- :ref:`aarch64-packages-ref` - Package names and container tags for aarch64.
- :ref:`aarch64-known-limits-ref` - Limits in this release.
