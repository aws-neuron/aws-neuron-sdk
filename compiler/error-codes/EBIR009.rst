.. _error-code-ebir009:

.. meta::
   :description: AWS Neuron SDK Graph Compiler error code documentation for error EBIR009.

NCC_EBIR009
===========

**Error message**: The nisa.dma_compute has <num> sources and a dynamic access pattern. On trn3 and earlier, a dma_compute with a dynamic access pattern can read only one source.

This error occurs when an ``nisa.dma_compute`` reads more than one source and uses a dynamic access pattern for its destination or for any of its sources: a pattern whose count, step, or offset comes from a register at runtime.

On trn3 and earlier, a ``dma_compute`` with only static access patterns has its DMA descriptors written at compile time, and each descriptor can combine several sources. When any access pattern is dynamic, the descriptors have to be generated at runtime instead, and the instruction that generates them reads exactly one source. There is no way to express the other sources, so the compiler stops instead of dropping them.

For example, the following kernel fragment runs into this error, because the window width ``n`` is a runtime value:

.. code-block:: python

   n = nisa.register_alloc()
   nisa.register_load(n, n_sb)
   window = [[F, P], [1, n]]

   # ERROR: two sources with a dynamic access pattern
   nisa.dma_compute(dst=out_sb.ap(window), srcs=[a_sb.ap(window), b_sb.ap(window)], reduce_op=nl.add)

Resolution
----------

Use one of the following:

- Use static access patterns for the destination and every source of this ``nisa.dma_compute``.
- Combine the sources with a compute instruction, such as ``nisa.tensor_tensor``, and move the result with ``nisa.dma_copy``:

  .. code-block:: python

     nisa.tensor_tensor(dst=sum_sb.ap(window), data1=a_sb.ap(window), data2=b_sb.ap(window), op=nl.add)
     nisa.dma_copy(dst=out_sb.ap(window), src=sum_sb.ap(window))
