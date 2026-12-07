.. _error-code-eocp002:

.. meta::
   :description: AWS Neuron SDK Graph Compiler error code documentation for error EOCP002.

NCC_EOCP002
===========

**Error message**: Tensor ``<ocp_tensor>`` has type ``<ocp_type>``, which ``<arch>`` does not support.

Neuron supports two 8-bit floating-point formats with a 4-bit exponent and a
3-bit mantissa:

* The legacy ``float8e4`` format (``float8_e4m3`` in frameworks).
* The OCP-compliant ``float8_e4m3fn`` format, and its packed form
  ``float8_e4m3fn_x4``.

The two formats encode the same bit patterns as different values. Trn1 and Trn2
support only the legacy format. Trn3 and later can also use the OCP-compliant
format. The compiler raises this error when a module compiled for Trn1 or Trn2
contains a ``float8_e4m3fn`` or ``float8_e4m3fn_x4`` tensor. Previous compiler
versions compiled such modules, and the hardware then read and wrote the
tensor's data in the legacy format, which could produce incorrect values.

This error often comes from:

* A custom kernel, such as an NKI kernel, that declares ``float8_e4m3fn``
  tensors when compiled for Trn2.
* A model input, output or bitcast of type ``float8_e4m3fn`` that is passed
  through to the compiled module unchanged.

To fix this error, do one of the following:

* Compile for Trn3 or later, which supports ``float8_e4m3fn`` and
  ``float8_e4m3fn_x4``.
* On Trn1 or Trn2, use the legacy ``float8_e4m3`` type instead of
  ``float8_e4m3fn`` in the model and in every kernel it calls.
* On Trn1 or Trn2 with an XLA model, pass
  ``--experimental-unsafe-fp8e4m3fn-as-fp8e4m3`` to convert ``float8_e4m3fn``
  values to ``float8_e4m3``. The two formats do not represent the same range of
  values, so the conversion can change some values.

``float8_e4m3fn_x4`` has no packed legacy equivalent, so a tensor of that type
can only be compiled for Trn3 or later.

The error message names the tensor and its type to help you find where the
OCP-compliant type enters the model.

* More information on supported data types: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-features/data-types.html
