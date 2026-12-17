.. meta::
   :description: Troubleshoot AWS Neuron SDK problems on aarch64 (Arm) hosts on Trn3 Gen2, such as wrong-architecture packages, container images, and collective errors.
   :keywords: AWS Neuron, aarch64, arm64, troubleshooting, exec format error, Trn3 Gen2, wheels, container images
   :date-modified: 2026-12-17

.. _aarch64-tshoot:

Troubleshooting: Neuron on aarch64 hosts
========================================

Overview
--------

This topic helps you diagnose and fix common problems when you run the Neuron SDK on Trn3 Gen2 instances with an aarch64 host CPU. Use it when an installation fails, a binary does not start, or a workload gives unexpected results.

Common symptoms and solutions
-----------------------------

- **Symptom: A binary fails with** ``exec format error``.

  **Possible causes:**

  - You installed an x86_64 package on the aarch64 host.
  - You copied a binary or virtual environment from an x86_64 host.

  **Solutions:**

  - Remove the package and install the ``arm64`` or ``linux_aarch64`` build. See :ref:`aarch64-packages-ref`.
  - Create the virtual environment again on the aarch64 host.

- **Symptom:** ``pip`` **reports that a wheel** ``is not a supported wheel on this platform``.

  **Possible cause:** You copied an x86_64 wheel to the aarch64 host. Packages with native code, such as ``nki``, have no pure-Python wheel.

  **Solution:** Install the package from the Neuron pip repository on the aarch64 host, so that ``pip`` selects the ``linux_aarch64`` wheel.

- **Symptom:** ``pip`` **reports that no matching distribution is available.**

  **Possible causes:**

  - Your Python version does not have an aarch64 wheel. Neuron aarch64 wheels support Python 3.11 to 3.14, and ``torch-neuronx`` supports Python 3.12 to 3.14.
  - ``pip`` does not use the Neuron pip repository.
  - You pinned a version from Neuron 2.34.0 or earlier, for example of ``nki``, ``neuronx-cc``, or ``libneuronxla``. Those releases have no aarch64 builds.
  - You pinned an exact ``torch-neuronx`` version from an x86_64 host. The last number in the ``torch-neuronx`` version is a build counter that differs between architectures, so the x86_64 version does not exist for aarch64.
  - You pinned ``nki`` without the Neuron repository, for example ``pip install nki==0.8.0``. PyPI has only placeholder versions of ``nki``, and ``pip`` fails with ``No matching distribution found for nki==0.8.0 (from versions: 0.0.1, 0.1)``.

  **Solutions:**

  - Check that ``uname -m`` shows ``aarch64``, and use a supported Python version. See :ref:`aarch64-platform-spec-ref`.
  - For ``torch-neuronx``, pin the release line instead of an exact version, for example ``torch-neuronx==2.14.3.*`` for PyTorch 2.14 or ``torch-neuronx==2.13.3.*`` for PyTorch 2.13. See :ref:`aarch64-packages-ref`.
  - Install from the Neuron pip repository, with Neuron 2.34.1 or later versions:

    .. code-block:: bash

       $ pip install --extra-index-url https://pip.repos.neuron.amazonaws.com nki

  - If ``pip show nki`` shows version ``0.0.1``, the PyPI placeholder is installed. Remove it, and then install again with the previous command:

    .. code-block:: bash

       $ pip uninstall -y nki

  - To see the versions that ``pip`` can find, run:

    .. code-block:: bash

       $ pip index versions nki --extra-index-url https://pip.repos.neuron.amazonaws.com

- **Symptom: Docker reports** ``no matching manifest for linux/arm64`` **or a container fails to start with** ``exec format error``.

  **Possible causes:**

  - The image tag does not include an Arm64 image.
  - A platform override selected an x86_64 image. Check ``--platform`` and ``DOCKER_DEFAULT_PLATFORM``.

  **Solutions:**

  - Use the shared release tag from :ref:`aarch64-neuron-dlc-images` and pull it on the Arm host without an x86_64 override.
  - To list the platforms in a registry image, run ``docker buildx imagetools inspect "$image"`` with the full image URI in ``image``. To check a local image after pulling it, run ``docker image inspect --format '{{.Os}}/{{.Architecture}}' "$image"``. On Trn3 Gen2, the local result should be ``linux/arm64``.

- **Symptom:** ``torch.compile`` **fails in the Inductor C++ compile step with** ``unrecognized -march=armv9-a``.

  **Possible cause:** PyTorch selects ``-march=armv9-a`` for the Neoverse-V2 host CPU. The default ``g++`` 11 on Ubuntu 22.04 does not support it.

  **Solution:** Install ``g++`` 12 or later and make it the default ``g++``, or use Ubuntu 24.04. The Neuron container images already include ``g++`` 12.

- **Symptom: A forked process hangs on its first CPU operation**, for example a PyTorch ``DataLoader`` worker.

  **Possible cause:** A known problem in the upstream PyTorch aarch64 wheel when a process forks after multi-threaded CPU work. It affects ``multiprocessing_context="fork"``, the default on Python 3.12 and 3.13, when a worker uses more than one CPU thread.

  **Solution:** Use ``multiprocessing_context="spawn"`` or ``"forkserver"``. ``forkserver`` is the default on Python 3.14.

- **Symptom: Point-to-point transfers between instances fail with** ``fi_getinfo failed: No data available``.

  **Possible cause:** EFA installer 1.51.0 or earlier is installed.

  **Solution:** Install EFA installer 1.52.0 or later.

- **Symptom: A collective on a non-default stream fails with** ``nrt_cc_prepare [host CC] Failed to load operation``.

  **Possible cause:** Host collectives are not supported on Trn3 Gen2 in Neuron 2.34.1. ``torch-neuronx`` uses host collectives only for a collective on a non-default stream.

  **Solution:** Run collectives on the default stream.

- **Symptom: A JAX model fails to load with** ``connection not possible`` **or** ``do not form a ring``.

  **Possible cause:** A collective-permute connects NeuronCores that are not directly linked, or does not form a closed ring. The collective-permute can come from ``jax.lax.ppermute`` (for example, for ring attention or pipeline parallelism), or XLA can generate it for tensor parallelism.

  **Solutions:**

  - Keep tensor parallel groups within one chip.
  - Close pipeline-parallel rings: add the send from the last stage back to the first.
  - Use all-gather based attention for larger context-parallel groups.

  See :ref:`aarch64-known-limits-ref`.

Diagnostic steps
----------------

1. Check the host CPU architecture. The output is ``aarch64``.

   .. code-block:: bash

      $ uname -m

2. Check the architecture of installed Neuron Debian packages. The architecture column shows ``arm64``.

   .. code-block:: bash

      $ dpkg -l | grep aws-neuronx

3. Check the architecture of a binary file.

   .. code-block:: bash

      $ file "$(which neuron-ls)"

4. Check the Python and compiler versions. Python is 3.11 to 3.14 (3.12 to 3.14 for ``torch-neuronx``). For ``torch.compile``, ``g++`` is version 12 or later.

   .. code-block:: bash

      $ python3 --version
      $ g++ --version

5. Check the Neuron devices. On ``trn3en.24xlarge``, the output shows 4 Neuron devices.

   .. code-block:: bash

      $ neuron-ls

6. Check that collective communication works. This all-reduce runs across the 16 NeuronCores on the instance at the default LNC=2. If ``neuron-ls`` passes but this command fails, the problem is in the collectives setup rather than in the model. See :ref:`nccom-test`.

   .. code-block:: bash

      $ nccom-test -r 16 -b 8M -e 8M allr

7. Check the installed framework packages.

   .. code-block:: bash

      $ pip show torch torch-neuronx
      $ pip show jax jaxlib jax-neuronx libneuronxla neuronx-cc

8. Check that the framework sees the devices. On ``trn3en.24xlarge`` at LNC=2, TorchNeuron reports platform target ``trn3``, LNC 2, and 16 devices, and JAX reports 16 NeuronCores.

   .. code-block:: bash

      $ python3 -c "import torch, torch_neuronx, torch_neuronx.utils as u; print(torch.__version__, torch_neuronx.__version__, u.get_platform_target(), u.get_lnc_setting(), torch_neuronx.device_count())"
      $ python3 -c "import jax; print(jax.__version__, jax.devices())"

Known issues and workarounds
----------------------------

See :ref:`aarch64-known-limits-ref`.

Related topics
--------------

- :ref:`aarch64-packages-ref` - Package names and container tags for aarch64.
- :ref:`setup-aarch64-how-to` - Install Neuron on an aarch64 host.
