.. meta::
   :description: How to install and configure TorchTitan on AWS Neuron for pre-training on Trainium with TorchNeuron.
   :keywords: TorchTitan, TorchNeuron, AWS Neuron, Trainium, setup, install, configuration
   :date-modified: 2026-10-18

.. _torchtitan-neuron-setup:

===========================================
How to set up TorchTitan Neuron
===========================================

Task overview
-------------

Set up TorchTitan Neuron on a Trainium instance and verify it with a short
training run.

Prerequisites
-------------

- **Trainium instance:** Access to a Trn2 or Trn3 instance. The verification
  command in :ref:`Step 2 <torchtitan-verify-installation>` uses a ``trn2.48xlarge``.

Instructions
------------

**1:** Choose a setup method

Choose one setup method, then continue to :ref:`Step 2 <torchtitan-verify-installation>`.

.. rubric:: Option A: Use a Deep Learning Container (DLC)

Follow :doc:`/setup/pytorch/dlc` to select and start a TorchNeuron training
container. Inside the container, check whether TorchTitan Neuron is installed:

.. code-block:: bash

   python -m pip show torchtitan-neuron

If the package is installed, skip the manual install. If the container includes
a source checkout at ``/workspace/torchtitan_neuron``, run :ref:`Step 2 <torchtitan-verify-installation>`
from that directory. Otherwise, use a source checkout that matches the installed
release.

If the package is missing, choose an image that includes it from the
`training image package list <https://github.com/aws-neuron/deep-learning-containers#torch-neuronx>`__,
or follow **Option C** below in a supported environment.

.. rubric:: Option B: Run directly on a Deep Learning AMI (DLAMI)

Follow :doc:`/setup/pytorch/dlami` to select a single-framework TorchNeuron
DLAMI and activate its environment. Check whether TorchTitan Neuron is installed:

.. code-block:: bash

   python -m pip show torchtitan-neuron

If the package is installed, skip the manual install. To run :ref:`Step 2 <torchtitan-verify-installation>`,
use a source checkout that matches the installed release and contains the launch
script and test assets. Run the verification in the same activated environment.

If the package is missing, follow **Option C** below in the
activated environment.

.. rubric:: Option C: Install from source

Use Neuron SDK 2.33 or later and PyTorch 2.14. Follow
:doc:`/torch/get-started/quickstart-torch-neuron` and confirm its verification
script passes before continuing.

Clone the Neuron fork of TorchTitan and install it, along with its
dependencies, into your Python environment:

.. code-block:: bash

   git clone https://github.com/aws-neuron/torchtitan-neuron.git
   cd torchtitan-neuron
   pip install -r requirements.txt
   pip install -e .

The ``requirements.txt`` install pulls in TorchTitan's dependencies; the
editable install (``-e .``) makes the ``torchtitan`` package importable while
leaving the source tree editable.

.. _torchtitan-verify-installation:

**2:** Verify the installation with a minimal run

From the TorchTitan source directory, run the shipped
``qwen3_8b_tp4_fsdp16_sac`` config for a few steps to confirm the install
trains end-to-end. Override the tokenizer and dataset to the
bundled test tokenizer (``tests/assets/tokenizer``) and the small ``c4_test``
split shipped in the repository, so this step needs no model-asset or dataset
download. ``run_train.sh`` wraps ``torchrun``; select the model and config
through the ``MODULE`` and ``CONFIG`` environment variables, set the NeuronCore
count with ``NGPU``, and shorten the run with ``--training.steps``:

.. code-block:: bash

   NGPU=64 MODULE=torchtitan_neuron.models.qwen3 CONFIG=qwen3_8b_tp4_fsdp16_sac \
   ./run_train.sh --training.steps 10 --metrics.log_freq 1 \
     --dataloader.dataset c4_test --hf_assets_path=./tests/assets/tokenizer

This is the same model and config as the basic training tutorial (see
:doc:`/training/torchtitan/tutorials/tutorial-basic-training`), run for only a
few steps here to confirm the install works. It uses all 64 NeuronCores on a
``trn2.48xlarge`` (TP4 × FSDP16). The tutorial covers training with the real
Qwen3-8B tokenizer and C4 dataset.

Confirm your work
-----------------

To confirm TorchTitan is installed and configured correctly:

- The import ``import torchtitan`` succeeds in Python.
- The verification run from :ref:`Step 2 <torchtitan-verify-installation>` completes the
  requested number of steps.
- Per-step loss lines appear and loss values are finite (not ``NaN``). A healthy
  step line looks like this (values will vary):

  .. code-block:: text

     step: 10  loss:  6.95994  grad_norm: 28.3022  memory:  9.14GiB(38.10%)  tps: 496  tflops: 26.13  mfu: 16.54%

Common issues
-------------

Uh oh! Did you encounter an error or other issue while working through this
task? Here are some commonly encountered issues and how to address them.

.. rubric:: ``import torchtitan`` fails

- **Possible solution:** Confirm that you are running inside the DLC or in the
  activated DLAMI environment. If you installed from source, confirm that
  ``pip install -e .`` completed in your current Python environment.

.. rubric:: A dependency is missing at import time

- **Possible solution:** If you installed from source, re-run
  ``pip install -r requirements.txt`` from the repository root. If you use
  a DLC, start a fresh container from an image that includes TorchTitan
  Neuron. If you use a DLAMI, check that you activated the TorchNeuron
  environment.

.. rubric:: Verification run can't find the Neuron device

- **Possible solution:** Confirm torch-neuronx is installed and
  ``device='neuron'`` resolves in a plain PyTorch script first. If it does not,
  fix the TorchNeuron install before returning here.

Related information
-------------------

- :doc:`/training/torchtitan/about-torchtitan-neuron` — Conceptual overview.
- :doc:`/training/torchtitan/tutorials/tutorial-basic-training` — Your first
  end-to-end training run, which builds on this setup.
- :doc:`/training/torchtitan/tutorials/index` — Training tutorials for the
  supported model families.
- :doc:`/torch/get-started/quickstart-torch-neuron` — Verify the underlying
  TorchNeuron install before running TorchTitan.
