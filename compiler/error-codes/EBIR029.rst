.. _error-code-ebir029:

.. meta::
   :description: AWS Neuron SDK Graph Compiler error code documentation for error EBIR029.

NCC_EBIR029
===========

**Error message**: The nisa.dma_compute scales a source by <scale>. On trn3 and earlier, a dma_compute with a dynamic access pattern supports only a scale of 1.0.

This error occurs when an ``nisa.dma_compute`` passes a scale other than ``1.0`` in ``scales`` and uses a dynamic access pattern for its destination or its source: a pattern whose count, step, or offset comes from a register at runtime.

On trn3 and earlier, a ``dma_compute`` with only static access patterns has its DMA descriptors written at compile time, and each descriptor can scale its sources. When any access pattern is dynamic, the descriptors have to be generated at runtime instead, and the instruction that generates them has no scale. The compiler stops instead of ignoring the scale.

For example, the following kernel fragment runs into this error, because the window width ``n`` is a runtime value:

.. code-block:: python

   n = nisa.register_alloc()
   nisa.register_load(n, n_sb)
   window = [[F, P], [1, n]]

   # ERROR: a scale of 0.5 with a dynamic access pattern
   nisa.dma_compute(dst=out_sb.ap(window), srcs=[a_sb.ap(window)], reduce_op=nl.add, scales=[0.5])

Resolution
----------

Use one of the following:

- Use static access patterns for the destination and source of this ``nisa.dma_compute``.
- Copy with a scale of ``1.0`` (or no ``scales``), and apply the scale with a compute instruction, such as ``nisa.tensor_scalar``:

  .. code-block:: python

     nisa.dma_compute(dst=out_sb.ap(window), srcs=[a_sb.ap(window)], reduce_op=nl.add)
     nisa.tensor_scalar(dst=out_sb.ap(window), data=out_sb.ap(window), op0=nl.multiply, operand0=0.5)
