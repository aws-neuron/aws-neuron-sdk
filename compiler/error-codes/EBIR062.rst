.. _error-code-ebir062:

.. meta::
   :description: AWS Neuron SDK Graph Compiler error code documentation for error EBIR062.

NCC_EBIR062
===========

**Error message**: InstTopk with index_offset_reg_valid=\ ``<valid>`` must have
its source access pattern as argument 0 and ``<expected>`` RegisterAccess
argument(s) right after it, got arguments [``<arguments>``].

A GpSimd TopK instruction has its operands in a layout the compiler cannot
encode. The source tensor must be the instruction's first operand. When the
instruction adds an index offset to every index it returns
(``index_offset_reg_valid=1``), the register that holds the offset must be its
only register operand, right after the source. Without an offset, the
instruction must have no register operand. The message lists the kinds of the
instruction's operands in order.

``nki.isa.topk`` takes no index offset, so a kernel that only calls it should
not see this error.

Resolution
----------

- If you build TopK instructions directly, put the source tensor first. Add
  exactly one index offset register right after it when
  ``index_offset_reg_valid`` is 1, and none when it is 0.
- If the error comes from a kernel that only calls ``nki.isa.topk``, report it
  to the Neuron team with the kernel and the compiler version.
