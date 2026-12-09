.. _error-code-emnk001:

.. meta::
   :description: AWS Neuron SDK Graph Compiler error code documentation for error EMNK001.

NCC_EMNK001
===========

**Error message**: An external kernel is not in the NISA format the compiler requires: ``<details>``

The compiler raises this error when the graph calls an NKI kernel that was captured in a
format the compiler cannot import, such as a COLZ or BIR binary or a kernel with no
``kernel_format``, where the compiler requires the kernel's traced NISA. The details name
the kernel call and what is missing, for example:

.. code-block:: text

    The compiler requires external kernels with kernel_format=nisa, and this COLZ kernel
    has no traced NISA <hash>/nisa/<func_name>.mlir beside its binary or under the
    launch directory; re-trace this kernel as NISA

Common causes
-------------

- The kernel was traced with an NKI version, or with tracing options, that write only the
  COLZ binary and not the NISA trace.
- The kernel's traced NISA file, ``<hash>/nisa/<func_name>.mlir``, was not copied with
  the kernel binary, for example when the model's artifacts were moved to another host.
- The kernel was supplied as a BIR binary, or its custom call has no ``kernel_format``.

Resolution
----------

Re-trace the kernel so that NKI writes its NISA trace, and keep the
``<hash>/nisa/<func_name>.mlir`` file beside the kernel binary, or under the directory
the compiler is launched from, when you move the model's artifacts.
