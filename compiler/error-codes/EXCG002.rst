.. _error-code-excg002:

.. meta::
   :description: AWS Neuron SDK Graph Compiler error code documentation for error EXCG002.

NCC_EXCG002
===========

**Error message**: Numeric conversion to/from float8_e8m0fnu is not supported on this target.

The compiler reports this error when it verifies the instructions it generated and finds one that converts a ``float8_e8m0fnu`` value to another dtype by value, or another dtype to ``float8_e8m0fnu``. This happens, for example, for a conversion that was fused into another operation, as in a dequantization ``x * scale.to(torch.float32)``, or for one inside a kernel.

This conversion is not supported on Inf2, Trn1, Trn2 or Trn3.

``float8_e8m0fnu`` holds only the biased exponent of a power of two, as in the block scales of MX formats such as MXFP8: code ``e`` stands for ``2^(e - 127)``, and code 255 is NaN. Neuron hardware has no instruction that converts it by value. Earlier compiler versions converted it as an 8-bit integer (0.5 became 0), which gave wrong results, so the compiler now stops instead.

A conversion between ``float8_e8m0fnu`` and ``uint8``, or another 1-byte type, is supported: it copies the bytes, like a bitcast.

In this release, a standalone conversion in the graph can instead stop with an internal error whose message contains the same text. The resolution below applies to it as well.

Resolution
----------

To reinterpret the raw bytes, use ``bitcast_convert_type`` (``stablehlo.bitcast_convert``, or ``tensor.view(torch.uint8)`` in PyTorch). To obtain the e8m0 exponent, or the scale value it stands for, compute it explicitly in the graph. For example, in PyTorch:

.. code-block:: python

   code = scale.view(torch.uint8).to(torch.int32)   # the biased exponent, 0 to 255
   value = (code << 23).view(torch.float32)          # 2^(code - 127) for codes 1 to 254
   value = torch.where(code == 0, 2.0 ** -127, value)
   value = torch.where(code == 255, float("nan"), value)

Codes 0 (``2^-127``, a float32 subnormal) and 255 (NaN) need the two ``torch.where`` lines, because the shift gives 0.0 and infinity for them.

To convert a float to ``float8_e8m0fnu``, compute the exponent byte explicitly and choose the rounding your model needs. For example, ``(x.view(torch.int32) >> 23) & 0xFF`` gives the exponent of ``x`` rounded down to a power of two, for positive normal ``x``. Convert the result to ``uint8`` and reinterpret it with ``view(torch.float8_e8m0fnu)``.
