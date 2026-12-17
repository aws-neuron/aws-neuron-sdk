.. meta::
   :description: Set up TorchAO Neuron on Trn3 with a training container or the Neuron pip repository, then verify MXFP8.
   :keywords: TorchAO, torchao-neuron, MXFP8, AWS Neuron, Trainium, setup, install
   :date-modified: 2026-11-06
   :content-type-template: _content-types/procedural-how-to.rst

.. _torchao-neuron-setup:

===========================================
How to set up TorchAO Neuron
===========================================


Task overview
-------------

Set up TorchAO Neuron on a Trn3 instance and verify that the MXFP8 linear
layer runs with TorchNeuron.

Prerequisites
-------------

- **Trainium instance:** Access to a Trn3 instance.
- **TorchTitan Neuron:** If you plan to follow the MXFP8 training tutorials,
  check that your environment includes TorchTitan Neuron. For setup instructions, see
  :doc:`/training/torchtitan/get-started/setup-torchtitan-neuron`.

Instructions
------------

**1:** Choose a setup method

Choose one setup method, then continue to :ref:`Step 2 <torchao-verify-installation>`.

.. rubric:: Option A: Use a Deep Learning Container (DLC)

Follow :doc:`/setup/pytorch/dlc` to select and start a TorchNeuron training
container on your Trn3 instance. Inside the container, check whether TorchAO
Neuron is installed:

.. code-block:: bash

   python -m pip show torchao-neuron

If the package is installed, skip the wheel install and run
:ref:`Step 2 <torchao-verify-installation>` inside the container. Otherwise,
choose an image that includes it from the
`training image package list <https://github.com/aws-neuron/deep-learning-containers#torch-neuronx>`__,
or follow **Option C** below in a supported environment.

.. rubric:: Option B: Run directly on a Deep Learning AMI (DLAMI)

Follow :doc:`/setup/pytorch/dlami` to select a DLAMI with Neuron SDK 2.34 or
later and activate its TorchNeuron environment. Verify that
``torch-neuronx`` 2.14.3.1 or later is available in that environment using
:doc:`/torch/get-started/quickstart-torch-neuron`. Then check whether
TorchAO Neuron is already installed:

.. code-block:: bash

   python -m pip show torchao-neuron

If the package is installed, continue to :ref:`Step 2 <torchao-verify-installation>`
in the activated environment.
Otherwise, run the wheel install command in **Option C** in that same environment.

.. rubric:: Option C: Install from the Neuron pip repository

If you do not already have a compatible environment, use Neuron SDK 2.34 or
later and follow :doc:`/torch/get-started/quickstart-torch-neuron` to install
and verify ``torch-neuronx`` 2.14.3.1 or later.

Install ``torchao-neuron`` in the same Python environment as ``torch-neuronx``:

.. code-block:: bash

   python -m pip install torchao-neuron \
     --extra-index-url https://pip.repos.neuron.amazonaws.com

The wheel installs the ``torchao`` Python package. Do not install the
upstream ``torchao`` wheel into the same environment because both provide
the same package name.


.. _torchao-verify-installation:

**2:** Verify the installation

First confirm the package imports and that the Neuron MXFP8 ops registered.

.. code-block:: bash

   python -c "import torch, torchao; import torchao.prototype.mx_formats.kernels; \
   print(torchao.__version__, hasattr(torch.ops.neuron, 'fused_quantize_mx_scaled_mm_nki'))"

Then run the fused linear once against a bf16 reference. Create
``verify_torchao_neuron.py``:

.. code-block:: python

  import torch
  import torch.nn.functional as F
  from torchao.prototype.moe_training.mxfp8_linear import MXFP8Linear

  torch.manual_seed(0)
  x_cpu = torch.randn(128, 256, dtype=torch.bfloat16)

  linear = MXFP8Linear(256, 512, bias=False).to("neuron", torch.bfloat16)
  w_cpu = linear.weight.detach().cpu()

  x = x_cpu.to("neuron").requires_grad_(True)
  out = linear(x)
  out.sum().backward()

  ref = F.linear(x_cpu.float(), w_cpu.float())
  rel = (torch.linalg.norm(out.cpu().float() - ref) / torch.linalg.norm(ref)).item()
  print(f"shape={tuple(out.shape)} finite={torch.isfinite(out.cpu()).all().item()} rel_error={rel:.4f}")


Run it:

.. code-block:: bash

   python verify_torchao_neuron.py

With expected output:

.. code-block:: bash

  shape=(128, 512) finite=True rel_error=0.0353

As a second option, verify the fused MXFP8 linear, which runs quantization and
the scaled matmul as a single Neuron operation and accepts kernel
configuration arguments. Create ``verify_torchao_neuron_fused.py``:

.. code-block:: python

  import torch
  import torch.nn.functional as F
  from torchao.prototype.mx_formats.neuron_mxfp8 import (
      NeuronLowering,
      NeuronMXFP8BackendOptions,
      NkiKernelOptions,
      QuantScheme,
      neuron_fused_mx_linear,
  )

  torch.manual_seed(0)
  x_cpu = torch.randn(128, 256, dtype=torch.bfloat16)
  w_cpu = torch.randn(512, 256, dtype=torch.bfloat16)

  # Optional. Omit for the defaults: NKI lowering, 1x32, fused backward=False
  opts = NeuronMXFP8BackendOptions(
      lowering=NeuronLowering.NKI,
      nki=NkiKernelOptions(quant_scheme=QuantScheme.ONE_X32, fused_backward=True),
  )

  x = x_cpu.to("neuron").requires_grad_(True)
  w = w_cpu.to("neuron").requires_grad_(True)
  out = neuron_fused_mx_linear(x, w, None, opts)
  out.sum().backward()

  ref = F.linear(x_cpu.float(), w_cpu.float())
  rel = (torch.linalg.norm(out.cpu().float() - ref) / torch.linalg.norm(ref)).item()
  print(f"shape={tuple(out.shape)} finite={torch.isfinite(out.cpu()).all().item()} rel_error={rel:.4f}")

Run it:

.. code-block:: bash

   python verify_torchao_neuron_fused.py


Confirm your work
-----------------

To confirm TorchAO Neuron is installed and configured correctly:

- The one-line import check prints the version and ``True``.
- ``verify_torchao_neuron.py`` prints ``shape=(128, 512) finite=True`` and a
  ``rel_error`` well under ``0.10``


Common issues
-------------

.. rubric:: ``import torchao`` fails

- **Possible solution:** Confirm you are in the same Python environment where
  ``torch-neuronx`` is installed. Run ``python -m pip show torchao-neuron`` to
  check whether the package is installed. If you use a DLC, run the check
  inside the container and confirm that the image tag includes the package.

.. rubric:: The import check prints ``False``

- **Possible solution:** The Neuron MXFP8 ops register only on Trn3.
  Check the instance type; on Trn2 the package imports but MXFP8 is
  unavailable, and TorchTitan Neuron reports
  ``Neuron MXFP8 is only supported on trn3 or later``.


See :doc:`/training/torchao-neuron/troubleshooting` for MXFP8 training
failures.

Related information
-------------------

- :doc:`/training/torchao-neuron/about-torchao-neuron`
- :doc:`/training/torchtitan/get-started/setup-torchtitan-neuron`
- :doc:`/training/torchtitan/tutorials/index`
