nki.isa
========

.. currentmodule:: nki.isa

The ``nki.isa`` module exposes low-level ISA instructions for compute, data movement, and synchronization.
These APIs map to individual Tensor Engine, Vector Engine, Scalar Engine, and DMA Engine operations,
giving you fine-grained control over the underlying hardware capabilities.

.. _nki-isa:

NKI ISA
--------

.. autosummary::
   :toctree: generated
   :nosignatures:

   nc_matmul
   nc_matmul_mx
   nc_transpose
   activation
   activation_reduce
   activate2
   tensor_reduce
   tensor_partition_reduce
   tensor_tensor
   tensor_tensor_scan
   scalar_tensor_tensor
   tensor_scalar
   tensor_scalar_reduce
   tensor_scalar_cumulative
   tensor_copy
   tensor_copy_predicated
   exponential
   reciprocal
   quantize_mx
   iota
   dropout
   affine_select
   range_select
   select_reduce
   sequence_bounds
   memset
   bn_stats
   bn_aggr
   local_gather
   nc_n_gather
   dma_copy
   dma_transpose
   dma_compute
   max8
   nc_find_index8
   nc_match_replace8
   nc_stream_shuffle
   register_alloc
   register_load
   register_move
   register_store
   scalar_load
   scalar_store
   scalar_alu
   rng
   rand2
   rand_set_state
   rand_get_state
   set_rng_seed
   nonzero_with_count
   topk



LNC compatibility APIs
----------------------

These entry points are deprecated in favor of the :doc:`nki.lnc <nki.lnc>` APIs.
They remain available for existing kernels and emit ``DeprecationWarning`` at
the call site. Migrate to the corresponding ``nki.lnc`` API. The legacy
``pipe_id`` argument to ``nki.isa.sendrecv`` remains ignored; remove it when
migrating to ``nki.lnc.sendrecv``.

.. autosummary::
   :toctree: generated
   :nosignatures:

   core_barrier
   sendrecv
   sendrecv_compute


NKI ISA Config Enums
--------------------
.. autosummary::
   :toctree: generated
   :template: nki-custom-class-attr-only-template.rst
   :nosignatures:

   engine
   dma_engine
   reduce_cmd
   dependency
   dge_mode
   oob_mode
   matmul_perf_mode


Target
-------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   nc_version
   get_nc_version


Constants
---------

.. autosummary::
   :toctree: generated
   :template: nki-custom-class-template.rst
   :nosignatures:

   NkiScalar
   VirtualRegister
   NkiInstruction


Scheduling references
---------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   instruction
