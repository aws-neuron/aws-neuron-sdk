.. meta::
    :description: Release notes for the Neuron Kernel Interface (NKI) component across all Neuron SDK versions
    :keywords: NKI, Neuron Kernel Interface, release notes, nki.language, nki.isa, kernels
    :date-modified: 2026-12-17

.. _nki_rn:

Release Notes for Neuron Component: Neuron Kernel Interface (NKI)
==================================================================

The release notes for the Neuron Kernel Interface (NKI) component. Read them for the details about the changes, improvements, and bug fixes for all release versions of the AWS Neuron SDK.

.. _nki-2-34-1-rn:

Neuron Kernel Interface (NKI) [0.8.1] (Neuron 2.34.1 Release)
----------------------------------------------------------------------------

Date of Release: 12/17/2026

AWS Neuron SDK 2.34.1 introduces NKI 0.8.1, a patch release. A new opt-in compile option removes
the branch blocks around rolled loops. The scheduling APIs can reorder more instructions, and the
memory-clobber check for ``Allocation.LINEAR`` rejects fewer valid kernels.

NKI allocation and scheduling remain experimental and opt-in. Items marked [NKI allocation]
apply only to kernels that set ``allocation=Allocation.LINEAR``. All other items apply to every
kernel. See :ref:`nki-compile-config-availability`.

New Features
~~~~~~~~~~~~

* **Direct loop branches**: :class:`~nki.compiler.CompileConfig` adds ``direct_loop_branches``,
  off by default. With ``direct_loop_branches=True``, an eligible rolled
  :func:`~nki.language.fori_loop` tests its bound in the preceding block and branches directly to
  the code after the loop, which removes two branch blocks.
  :func:`~nki.language.while_loop`, and loops nested inside another compiled loop or a dynamic
  branch, keep their blocks. See :ref:`nki-compile-config-direct-loop-branches`.
* **Reordering buffers that share pinned storage**: ``schedule_before()``, ``schedule_after()`` and
  reorder entries in ``with_schedule()`` can swap the complete lifetimes of SBUF buffers pinned to
  the same ``address``. The compiler checks the final order and rejects one that overwrites a value
  before it is read with ``illegal order``. See
  :doc:`How to use the NKI scheduling APIs </nki/guides/how-to-scheduling-apis>` for the
  conditions.

Improvements
~~~~~~~~~~~~

* Reorder requests can move matmuls that open or close independent PSUM accumulation groups past
  each other. Bank handoffs, read-outs and explicit flags stay in order, and a matmul with a runtime
  accumulation flag keeps its order. On Trn2, a transpose followed by an accumulating matmul across
  a ``no_reorder`` block is still rejected by ``neuronx-cc`` (``NCC_ILMM004``).
* Compiler-placed tensors no longer get ordering dependencies on accesses to user-pinned
  (``address=``) SBUF or private HBM storage, because the allocator keeps them out of those bytes.
  Pinned shared HBM and PSUM keep these dependencies. Reorder requests have fewer false
  dependencies.
* A write through a partition-preserving SBUF reshape keeps its partition bounds, so writes to two
  disjoint partition ranges of one buffer no longer depend on each other.
* Reorder validation is faster on large blocks. A requested order that breaks a dependency still
  fails compilation with ``illegal order``.

Bug Fixes
~~~~~~~~~

* :meth:`~nki.language.NkiTensor.ap` without ``dtype`` validates the pattern with the view's dtype.
  Before, an ``ap()`` on a view such as ``tile.view(nl.uint8)`` of a float32 tile checked the
  partition stride against the float32 row width and rejected a valid byte pattern.
* [NKI allocation] Memory-clobber check: a read of bytes written only through another buffer at
  the same address now warns as an uninitialized read. Before, it failed as a clobber. A
  read whose own value was overwritten still fails.
* [NKI allocation] Memory-clobber check: a buffer in the stride gaps of a nested strided
  access, or in the unused partitions of an MX scale view of :func:`~nki.isa.nc_matmul_mx` or a
  sliced :func:`~nki.isa.quantize_mx`, can share SBUF. Before, the check reported a clobber. A live
  buffer in the padding of a full-width ``quantize_mx`` is still rejected. The check also finds a
  clobber carried across iterations of a rolled loop.
* Index tensors use their 4-byte storage width in address calculations. Before, the dependency
  analysis used 8 bytes, and with ``Allocation.LINEAR`` the clobber check could miss a real
  overwrite or report one at the wrong address.
* :func:`~nki.isa.sequence_bounds` docs: the NumPy reference carries a segment across padding
  elements, as the hardware and :func:`~nki.simulate` do. Before, padding inside a segment started a
  new segment in the reference.

Known Issues
~~~~~~~~~~~~

* Known issues carried forward from NKI 0.8.0 still apply unless noted above.

.. _nki-2-34-0-rn:

Neuron Kernel Interface (NKI) [0.8.0] (Neuron 2.34.0 Release)
----------------------------------------------------------------------------

Date of Release: 11/30/2026

AWS Neuron SDK 2.34.0 introduces NKI 0.8.0. :func:`nki.execute` runs a kernel on Neuron hardware
without a machine learning framework. :func:`nki.multi_rank_simulate` runs a multi-rank kernel in
the CPU simulator. The custom NKI language is removed, so all kernels are specialized by Python
tracing.

This release adds dynamic control flow. :func:`~nki.language.if_else` and
:func:`~nki.language.while_loop` take a condition that the kernel computes on the device.
:func:`~nki.isa.scalar_alu` adds arithmetic and comparisons on device scalars, including
``nl.uint32`` scalars. A dynamic access pattern reads its stride or count at run time.

NKI can now allocate memory and schedule instructions in place of ``neuronx-cc``. Both are
experimental and off by default, and a kernel that does not turn them on compiles as in NKI 0.7.0.
To use NKI allocation, pass ``compile_config=CompileConfig(allocation=Allocation.LINEAR)`` to
``@nki.jit``. To also use NKI scheduling, add ``scheduling=True``. NKI scheduling is at an earlier
stage and does not yet improve performance for every kernel. See
:ref:`nki-compile-config-compile-flow`.

New Features
~~~~~~~~~~~~

* **Standalone execution**: :func:`nki.execute` specializes a kernel into a NEFF and runs it on
  Neuron hardware without a machine learning framework. :func:`nki.multi_rank_execute` does the same
  across ranks: pass ``world_size`` and ``per_rank_inputs``, one ``(args, kwargs)`` pair per rank,
  and get back one result per rank.
  If any rank fails, it raises ``nki.MultiRankExecutionError`` with each failing rank's exception.
* **Multi-rank CPU simulation**: New :func:`nki.multi_rank_simulate` (experimental) runs a kernel
  across ranks in one CPU process, with the same arguments as :func:`nki.multi_rank_execute`.
  :func:`~nki.simulate` now also runs the variable-size and permute collectives, such as
  :func:`~nki.collectives.all_to_all_v` and :func:`~nki.collectives.collective_permute`, at LNC1 and
  LNC2. In 0.7.0 these ran only on hardware.
* **nki.lnc**: New :doc:`nki.lnc </nki/api/nki.lnc>` module with :func:`~nki.lnc.sendrecv`,
  :func:`~nki.lnc.sendrecv_compute` and :func:`~nki.lnc.core_barrier`, for the two physical
  NeuronCores that share an HBM stack. ``sendrecv`` and ``sendrecv_compute`` add ``priority``, from
  0 (highest) to 3, for DMA quality of service on NeuronCore-v4.
* **nl.if_else**: :func:`~nki.language.if_else` runs ``then_fn`` when a scalar condition is nonzero,
  and otherwise runs ``else_fn`` if one is given. The condition can be a 32-bit
  :class:`~nki.isa.NkiScalar`, including a comparison result. A Python ``bool`` or ``int`` condition
  is resolved at compile time.
* **nl.while_loop scalar condition**: :func:`~nki.language.while_loop` accepts an ``nl.int32``
  :class:`~nki.isa.NkiScalar` or a Python ``int`` as ``init``. The body receives a ``NkiScalar`` and
  can return the next condition directly, for example ``r - 1``. In 0.7.0 the condition had to be a
  ``VirtualRegister``.
* **nl.fori_loop unroll**: :func:`~nki.language.fori_loop` adds ``unroll``. ``None`` (default) lets
  the compiler decide, and for now the loop stays rolled as before. ``False`` always keeps a rolled
  loop. ``True`` fully unrolls a loop whose bounds are known at compile time.
* **Scalar arithmetic, unsigned scalars and sequencer binding**: New :func:`~nki.isa.scalar_alu`
  applies ``nl.add``, ``nl.subtract``, ``nl.multiply``, ``nl.divide`` (rounds toward zero),
  ``nl.fmod``, ``nl.maximum``, ``nl.minimum`` and the six comparisons to NkiScalar or ``int``
  operands, and NkiScalar operators call it. A comparison returns an ``nl.int32`` 0 or 1 that works
  in arithmetic, :func:`~nki.isa.scalar_store`, loop bounds and access-pattern offsets. ``nl.int64``
  scalars support add, subtract and multiply. :func:`~nki.isa.scalar_load` accepts ``nl.uint32``
  tiles: unsigned arithmetic wraps modulo ``2**32``, comparisons use unsigned order. An unsigned
  scalar cannot be combined with a signed one, or be a loop bound or an access-pattern offset,
  stride or count. :func:`~nki.isa.scalar_load` and :func:`~nki.isa.scalar_store` add ``engine=``,
  for example ``nisa.engine.sync``, which binds the result to that sequencer (see
  ``NkiScalar.engine``). The :ref:`NKI scalars <nki-scalar>` deep dive shows where each kind of
  scalar can be used.
* **Dynamic access patterns**: An access pattern built with :meth:`~nki.language.NkiTensor.ap` can
  hold a :class:`~nki.isa.NkiScalar` in a ``stride`` or ``count`` slot, which the instruction reads
  at runtime. One compiled kernel can then step through a window whose length or step is known only
  when it runs. Dynamic access patterns work on NeuronCore-v3 and NeuronCore-v4 with 23
  instructions, including :func:`~nki.isa.dma_copy`, :func:`~nki.isa.nc_matmul`,
  :func:`~nki.isa.tensor_tensor`, :func:`~nki.isa.tensor_copy` and :func:`~nki.isa.activation`, and
  GpSimd runs them for six of these. The compiler cannot bounds-check a runtime ``stride`` or
  ``count``, so the kernel must keep each access inside its tensor. See
  :meth:`~nki.language.NkiTensor.ap` for the full list.
* **Multi-row partitions**: :meth:`~nki.language.NkiTensor.ap` adds ``partition_axes``, so the
  partition dimension of an SBUF view can span several pattern rows, for example 4 groups of 16
  partitions with gaps between them. :func:`~nki.isa.dma_copy` accepts such views, and
  :func:`~nki.isa.dma_transpose` accepts one as ``src``, with ``dge_mode=nki.isa.dge_mode.hwdge``.
* **DMA engine mask**: :func:`~nki.isa.dma_copy` adds keyword-only ``dma_engines``, a nonzero 16-bit
  mask of the DMA engines that the copy can use. See the API page for the supported ``dge_mode``
  and NeuronCore versions.
* **Pre-allocation instruction scheduling**: :meth:`~nki.isa.NkiInstruction.schedule_after` and
  :meth:`~nki.isa.NkiInstruction.schedule_before` move an instruction right after or before another
  in program order before tensor allocation, so they can change tensor live ranges. Both take an
  optional ``add_dependency`` argument that also adds a post-allocation scheduling dependency
  between the two instructions. With ``carry_cone=True``, the instructions in between that it
  depends on, or that depend on it, move with it. Both work on instructions in the same block.
* **Instruction references**: New :func:`~nki.isa.instruction` references an instruction by name or
  by tensor debug name. In an :func:`~nki.language.fori_loop` with ``unroll=True``, fixed names get
  loop-index suffixes (``load_0``, ``load_1``, ...), and in a ``range`` or ``nl.affine_range`` loop,
  give each iteration its own name, such as ``f"load_{i}"``. ``iterations=`` selects one of them.
  References work with ``depends_on``, ``schedule_after``, ``schedule_before`` and
  ``Kernel.with_schedule``. ``with_schedule`` also accepts ``(mover, "after" | "before", anchor)``
  reorder entries.
* **Runtime tiled-grid indexing and sharding**: :class:`~nki.language.NkiGrid` indexing accepts a
  runtime key: a :class:`~nki.isa.NkiScalar`, an ``int32`` or ``uint32`` SBUF scalar tile, a
  ``VirtualRegister``, or a ``(K, 1)`` index tensor that selects ``K`` rows from HBM.
  :func:`~nki.language.grid_element_offset` marks a key given in source elements.
  :func:`~nki.language.contiguous_indices` and :func:`~nki.language.interleaved_indices` return the
  coordinates one shard owns, for example from ``nl.program_id``.
* **Stream buffers**: :func:`~nki.language.alloc_stream_buffers` allocates ``num_slots`` SBUF or
  PSUM slots for stepping through one dimension of a tensor or grid. ``buffers[k]`` returns slot ``k
  % num_slots`` as the same kind of view, clamped if the last step is partial. ``k`` is a
  compile-time integer. The compiler enforces the dependencies between uses of one slot.
* **nl.is_finite**: New :func:`~nki.language.is_finite` returns 1 for finite values and 0 for
  infinities and NaN, using the Scalar Engine. ``op=nl.is_finite`` also works in
  :func:`~nki.isa.activation` (constant ``scale=1``, ``bias=0``) and :func:`~nki.isa.activate2`.
* **GpSimd activation on NeuronCore-v3**: :func:`~nki.isa.activation` with
  ``engine=nki.isa.engine.gpsimd``, and :func:`~nki.language.log1p`, now run on NeuronCore-v3
  (Trn2). In 0.7.0 they needed NeuronCore-v4.
* **Exact GpSimd integer reductions**: :func:`~nki.isa.tensor_reduce` adds a keyword-only
  ``engine``. On NeuronCore-v3 and v4, ``engine=nki.isa.engine.gpsimd`` runs ``add``, ``multiply``,
  ``minimum``, ``maximum``, ``abs_min`` and ``abs_max`` on matching ``int32`` or ``uint32`` SBUF tiles
  without a float32 conversion. ``add`` and ``multiply`` wrap modulo ``2**32``. Without ``engine``,
  results do not change. ``engine=nki.isa.engine.vector`` uses float32 math.
* **nki.collectives.self_index_in_replica_group**: New
  :func:`~nki.collectives.self_index_in_replica_group` returns the caller's position within its own
  rank list of a replica group as an :class:`~nki.isa.NkiScalar`.
* **Per-kernel compile flow (experimental)**: :class:`~nki.compiler.CompileConfig` adds
  ``allocation``, ``scheduling`` and ``opt_level``, so one kernel can opt in to a new, experimental
  allocation and scheduling flow. Options for the new flow cover copy and dead-write elimination,
  element widening, buffer splitting, allocation strategy, out-of-memory fallback, engine balancing,
  register-load reuse and scheduling heuristics. A kernel that sets no ``allocation`` compiles as
  before. See :ref:`nki-compile-config-compile-flow`.
* **Prefetch placement hint**: :func:`~nki.language.ndarray` adds ``prefetch=True``, which places an
  SBUF tensor with the DMA prefetch tensors (see ``CompileConfig.prefetch_auto``). It applies to
  SBUF tensors placed by the compiler. ``prefetch_auto``, which acts only with
  ``allocation=Allocation.LINEAR``, can now be combined with ``NKI_PREFETCH_RING_SIZE``, which 0.7.0
  rejected. A new :ref:`NKI Compile Configuration <nki-compile-config>` page explains the compile
  options.

Improvements
~~~~~~~~~~~~

* Earlier and clearer errors: NKI now rejects at trace time many inputs that ``neuronx-cc`` rejected
  later, and names the cause. Examples are an explicit ``engine=`` that the engine cannot run (such
  as a float ``tensor_tensor`` ``max`` on GpSimd, or Vector :func:`~nki.isa.tensor_reduce`
  ``abs_min`` and ``abs_max`` before NeuronCore-v4), GpSimd ``tensor_scalar`` operators the GpSimd
  ISA lacks, bitvec ``tensor_scalar`` with different ``data`` and ``dst`` dtypes, operands above
  rank 4 or rank 3 depending on the instruction, mismatched partition dimensions with a runtime
  count or stride, an invalid :func:`~nki.isa.activation` ``reduce_op`` or ``reduce_res``, and a
  dynamic access pattern below NeuronCore-v3. :func:`~nki.isa.nc_transpose` names an unsupported
  dtype, the register-conversion ``TypeError`` points to :func:`~nki.language.while_loop`, and
  reorder errors name the instructions involved.
* :func:`~nki.simulate` rejects ``tensor_scalar`` and ``tensor_tensor`` forms that the compiler
  rejects, so they no longer pass in simulation and then fail to compile. These are an arithmetic
  ``tensor_scalar`` with a non-float32 tile operand; ``divide``, ``mod`` or ``fmod`` in
  ``tensor_scalar``; a tile operand whose partition count differs from ``dst``; and a
  ``tensor_tensor`` divide of float tiles.
* :func:`~nki.isa.range_select` checks ISA rules during tracing and in :func:`~nki.simulate`, so an
  input that would not compile fails early with a clear message.
* :func:`~nki.isa.memset` warns when it fills a ``float8_e8m0fnu`` tile with a value that type
  cannot encode, such as 0. Before, it silently stored a different value.
* :func:`~nki.isa.exponential` returns an :class:`~nki.isa.NkiInstruction` handle, so it can take
  scheduling dependencies.
* :func:`~nki.simulate` runs scan instructions faster and frees PSUM accumulation history with the
  tensor, which lowers peak memory on large simulations. Tracing no longer keeps dead inputs alive
  after a kernel exits. Tracing time no longer grows with block size on each ``depends_on`` call.
* The default compile cache is now private to each user, at
  ``/var/tmp/nki-intermediate-cache-uid<uid>``, and NKI raises ``UnsafeCacheDirError`` if another
  user can write to it. An explicit ``NKI_COMPILE_CACHE_URL`` is used as given. The trace cache
  checks its default directory the same way and reuses an entry only with the NKI version that
  wrote it.
* Documentation: a new tiled-grid tutorial series (fundamentals, selection, blocks, streaming, and
  an MLP CTE kernel) and a tensor indirection deep dive. Guides and API pages also document Trn2
  SBUF port sharing between the Vector and GpSimd engines, GpSimdE activation cycles, and how each
  math operation lowers.

Deprecated and Removed APIs
~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Custom NKI language and nl.dynamic_range**: Removed after the deprecation in NKI 0.7.0.
  ``NKI_COMPILER_FRONTEND=custom`` now raises an error. Kernels that use ``nl.dynamic_range``
  for-loops or ``while reg:`` must move to :func:`~nki.language.fori_loop` and
  :func:`~nki.language.while_loop`. The known issue for nested ``nl.dynamic_range`` loops no
  longer applies.
* **nki.isa LNC entry points**: ``nki.isa.sendrecv``, ``nki.isa.sendrecv_compute`` and
  ``nki.isa.core_barrier`` are deprecated. When you use them, NKI raises a ``DeprecationWarning``,
  which Python shows only when deprecation warnings are enabled. Use the same functions in
  :doc:`nki.lnc </nki/api/nki.lnc>`. ``nki.isa.sendrecv`` now ignores ``pipe_id`` and pairs calls
  across ranks by program order. ``nki.lnc.sendrecv`` has no ``pipe_id``.
* **VirtualRegister APIs**: ``nisa.register_alloc``, ``register_move``, ``register_load``,
  ``register_store`` and :class:`~nki.isa.VirtualRegister` are deprecated. When you use them, NKI
  raises a ``DeprecationWarning``, which Python shows only when deprecation warnings are enabled.
  Use :func:`~nki.isa.scalar_load` and :func:`~nki.isa.scalar_store` with
  :class:`~nki.isa.NkiScalar`.
* **local_gather without num_valid_indices**: Omitting ``num_valid_indices`` in
  :func:`~nki.isa.local_gather` is deprecated and gives undefined results, and NKI warns. Pass it
  explicitly. In a future release, the default becomes ``dst_free_size / num_elem_per_idx``, and a
  ``num_valid_indices`` above ``index_free_size * 16``, or one whose product with
  ``num_elem_per_idx`` is not the ``dst`` free size, becomes an error. It warns in 0.8.0.
* **Non-Vector engine for bitvec operators**: With a bitvec operator,
  ``engine=nki.isa.engine.gpsimd`` for :func:`~nki.isa.tensor_tensor`, and ``nki.isa.engine.scalar``
  or ``nki.isa.engine.gpsimd`` for :func:`~nki.isa.tensor_scalar`, are deprecated. The instruction
  runs on the Vector Engine, as before, and NKI raises a ``DeprecationWarning``, which Python shows
  only when deprecation warnings are enabled. A future release rejects these engines. Pass
  ``engine=nki.isa.engine.vector`` or remove the ``engine`` argument.

Breaking Changes
~~~~~~~~~~~~~~~~

* **NkiGrid.data for a single tile**: A selection that covers exactly one tile now keeps axes of
  length one, so ``data.shape == element_shape``. For example, a ``(128, 1, 4)`` cell is now
  ``(128, 1, 4)`` instead of ``(128, 4)``. Update code that indexes ``data`` with the old shape.
* :func:`~nki.isa.nc_matmul_mx` and :func:`~nki.isa.quantize_mx` reject an MX scale view whose
  partition extent is shorter than the data needs, during tracing and in :func:`~nki.simulate`.
  Before, such a view compiled. When it was a slice of a larger buffer, the results were correct.
  When the scale buffer itself was too short, quadrants past the first read or wrote the wrong
  scales. To migrate, make the scale view cover at least ``(P//32 - 1)*32 + 4`` partitions, where
  ``P`` is the data tile's partition count. NKI now also rejects a bad scale start position, which
  ``neuronx-cc`` already rejected.
* :func:`~nki.isa.nc_matmul` rejects a dynamic access pattern on ``stationary``. Before, a runtime
  stride on a free dimension of ``stationary`` compiled, and ``dst`` came back with its rows
  reversed.
* :func:`~nki.isa.nc_stream_shuffle` rejects a ``shuffle_mask`` entry that makes a lane read a
  ``src`` partition outside the ``src`` access, an entry outside ``[0, 31]`` other than 255, and a
  mask without 32 entries. Before, such masks compiled, and the compiler could order the shuffle
  wrongly against writes to those partitions. Make ``src`` cover every partition the mask reads.
* Slicing, indexing, reshaping or re-patterning a view from :meth:`~nki.language.NkiTensor.indirect`
  is now rejected. Before, a slice of such a view compiled and gave wrong results, and other
  re-views failed later with unclear errors. Slice the data and index tensors before ``indirect()``
  at a multiple of 32 partitions, or copy the view to a tile first.
* :func:`~nki.language.store` now requires an HBM destination and an SBUF or PSUM value. Calls
  with any other destination or value are rejected.
* :class:`~nki.compiler.CompileConfig` options are now keyword-only. Code that passes them by
  position, for example ``CompileConfig(AddressRotation.AUTO)``, must name each one.
* Tensor indexing rejects index types it does not support. Before, ``None``, floats, strings, lists,
  NumPy integers and other objects were treated as ``...`` and selected whole dimensions. Use
  ``expand_dim()`` instead of ``None``, and ``int(value)`` for a NumPy integer. A second ``...`` in
  one index now raises ``IndexError``.
* For the int32 :func:`~nki.isa.tensor_scalar` multiply or multiply-add form, an explicit Vector or
  Scalar ``engine`` now runs on that engine in float32 math. Before, it ran on GpSimd with integer
  math.
* :func:`~nki.isa.tensor_tensor` on GpSimd rejects packed ``x4`` dtypes during compilation. Before,
  on NeuronCore-v3, such a call compiled, but the hardware computed only the first quarter of the
  packed values. On NeuronCore-v4, ``neuronx-cc`` already rejected it.
* :func:`~nki.isa.tensor_scalar` rejects ``reverse1=True`` without an ``op1``, on every engine.
  Before, such a call compiled on the Vector and GpSimd engines, but the hardware wrote 0 instead of
  the ``op0`` result (:func:`~nki.simulate` ignored ``reverse1``). Remove ``reverse1`` when there is
  no ``op1``.

Bug Fixes
~~~~~~~~~

* :func:`~nki.language.store` accepts a PSUM value and copies it through SBUF. Before, you had to
  copy it to SBUF yourself (a known issue since NKI 0.3.0).
* :func:`~nki.simulate` fixes: SBUF tiles with overlapping explicit addresses now share storage, as
  on hardware. ``nc_matmul_mx`` accepts mixed ``uint8`` and ``float8_e8m0fnu`` scales. ``nl.bypass``
  works as ``tensor_scalar`` ``op0``. Indirect DMAs check indices before adding the shard offset, so
  an out-of-bounds skip no longer corrupts a neighboring row. ``nl.reciprocal`` and
  ``activation(op=nl.reciprocal)`` return the Scalar Engine's fixed values outside
  ``2^-42 <= |x| < 2^42``, as hardware does, and the docs describe that range.
  ``tensor_copy_predicated`` with an integer ``src`` that does not fit ``dst`` keeps the low bits
  instead of failing.
* :func:`~nki.isa.activation` fixes: ``reduce_op=nl.bypass`` traces as an activation without a
  reduction. Before, it raised ``KeyError``. An integer ``bias`` tile compiles. Before, it failed
  verification.
* Indirect access fixes: :meth:`~nki.language.NkiTensor.indirect` defaults ``num_elem`` to one
  partition group of the index. Before, the default failed for an index with more than 16
  partitions. The compiler tracks every element an indirect DMA (``vector_offset``) touches when its
  access pattern has an offset or 3 or 4 dimensions. Before, it could miss some and order other
  instructions wrongly around the DMA.
* :func:`~nki.isa.tensor_scalar` fixes: an int32 add of an integer immediate with
  ``engine=nki.isa.engine.gpsimd`` and no ``op1`` is exact for tiles with at most two free
  dimensions and no tensor indirection. Before, the immediate was converted to float32, so results
  above ``2**24`` in magnitude rounded. A float scalar such as ``0.5`` in the int32 multiply form
  uses float32 math. Before, it failed to compile, and :func:`~nki.simulate` truncated it to an
  integer.
* A runtime index on a view whose stride does not divide the buffer's free size is no longer
  rejected with "stride S doesn't divide free elements F".
* Loop fixes: a generator function passed as a ``fori_loop`` or ``while_loop`` body is rejected.
  Before, it compiled to an empty loop without an error. A :func:`~nki.language.while_loop` with a
  constant initial condition compiles. Before, it failed with "Could not find register", although
  :func:`~nki.simulate` ran it. A second ``while_loop`` that starts from the same value as an
  earlier one runs its body. Before, the first loop left that value at 0 and skipped the second
  body. A kernel that already has one shared constant and first needs another inside a loop, such as
  the identity matrix of a Tensor Engine ``nc_transpose``, compiles. Before, it failed with "operand
  #N does not dominate this use".
* :func:`~nki.isa.tensor_copy` with a runtime ``scalar_offset`` uses the value that was loaded into
  the register. Before, the compiled kernel read the offset again from the SBUF tile it was loaded
  from, so a write to that tile between ``register_load`` and the copy moved where the copy read or
  wrote.
* Tracing and compile cache fixes: kernels traced on several threads at once, or concurrent
  :func:`~nki.simulate` calls, no longer fail with "No active NKI context" or "No backend set". The
  in-process cache for framework kernel calls keys on NumPy scalar values and argument names.
  Before, ``np.float32(2.0)`` could reuse the kernel compiled for ``np.float32(3.0)``, and
  ``kernel(x, scale=2.0)`` the one for ``kernel(x, bias=2.0)``. The disk cache writes each file
  atomically, so hosts that share ``NKI_COMPILE_CACHE_URL`` no longer fail with
  "CacheIntegrityError: Empty NKI kernel artifact". Very large kernels no longer fail with "colz:
  body blob exceeds uint32 offset range".
* NKI kernels called from JAX 0.11 now lower.
* :func:`~nki.language.shared_constant` embeds the right values for arrays and ``.npy`` files
  that are not in native byte order.
* The packed ``x4`` fp8 NumPy dtypes such as ``float8_e4m3fn_x4`` support item assignment,
  ``byteswap()`` and pickling. Before, item assignment raised ``TypeError`` and the other two
  crashed.
* :func:`~nki.language.matmul` works without ``transpose_x=True``. Before, ``nl.matmul(x, y)``
  failed unless ``transpose_x=True`` was set. (Fixed in NKI 0.7.0.)
* :func:`~nki.language.copy` uses a Vector Engine tensor copy. Integer values above ``2**23``
  are copied exactly, and cross-buffer copies such as PSUM to SBUF work. Before, it cast through
  float32 on the Scalar Engine. (Fixed in NKI 0.6.0.)
* Address rotation can be disabled with :class:`nki.compiler.AddressRotation` ``DISABLE``. Before,
  it was always on. (Fixed in NKI 0.7.0.)

Known Issues
~~~~~~~~~~~~

* :func:`~nki.isa.tensor_tensor` with a packed ``x4`` dtype on the Vector Engine compiles on
  NeuronCore-v3, but the hardware computes only the first quarter of the packed values. On
  NeuronCore-v4 it fails in ``neuronx-cc`` (``NCC_IBIR286``).
* :func:`~nki.simulate` computes an ``int32`` :func:`~nki.isa.tensor_tensor` ``divide`` without
  ``engine``, and ``nl.divide`` of ``int32`` tiles, in float32 and rounds to the nearest integer:
  ``7 / 2`` gives ``4``. The device truncates toward zero and gives ``3``. Pass
  ``engine=nki.isa.engine.gpsimd`` to get the device result in simulation.
* Known issues carried forward from NKI 0.7.0 still apply unless noted above.

.. _nki-2-33-0-rn:

Neuron Kernel Interface (NKI) [0.7.0] (Neuron 2.33.0 Release)
----------------------------------------------------------------------------

Date of Release: 10/19/2026

AWS Neuron SDK 2.33.0 introduces NKI 0.7.0. In this release, NKI specializes
kernels by tracing them with Python, so kernel authors can use the full Python
language for meta-programming. This release also adds tiled/blocked
on-chip memory layout APIs and prepare/trigger splits for variable-length
collectives.

New Features
~~~~~~~~~~~~

* **Specialization by Python tracing**: NKI processes a kernel in three stages:
  specialization, compilation, and graph-compiler linking (see the compilation
  model in :ref:`nki-language-guide`). In previous NKI versions, specialization ran as
  dedicated compiler lowering passes over the kernel code, producing the IR to
  be compiled. In NKI 0.7.0, specialization traces the kernel code with Python,
  and the NKI ISA APIs emit the IR to be compiled. Kernels can use all of Python
  for meta-programming, including constructs the previous specialization did not
  support, such as generators and class inheritance. Meta-programming code
  follows standard Python semantics. Kernels using a dynamic loop construct
  should move to :func:`~nki.language.fori_loop` or
  :func:`~nki.language.while_loop`. To continue using kernels without updating,
  set ``NKI_COMPILER_FRONTEND=custom``. To update kernels, see
  :ref:`nki-migrate-0-6-to-0-7`.

* **Tiled and blocked memory layouts**: :func:`~nki.language.tiles` decomposes a
  tensor into a logical grid of fixed-size tiles addressed by tile coordinate,
  and :func:`~nki.language.blocks` groups tiles into a coarser transfer or
  reuse grain above the compute grain. :func:`~nki.language.alloc_tiles` and
  :func:`~nki.language.alloc_blocks` allocate storage organized the same way.
  Creating or indexing a grid view (:class:`~nki.language.NkiTileGrid`,
  :class:`~nki.language.NkiBlockGrid`) allocates no storage and moves no data.

* **nl.log1p**: New :func:`~nki.language.log1p` computes the natural log of
  ``1 + x`` on the GpSimd Engine on NeuronCore-v4+, available as an activation
  function through :func:`~nki.isa.activation` and :func:`~nki.isa.activate2`.
  See the supported activation functions table in
  :doc:`nki.api.shared </nki/api/nki.api.shared>`.

* **Profiler annotation regions**: ``nki.language.profiler_region_open``
  and ``nki.language.profiler_region_close`` mark a named region; every
  instruction between them appears as a named region on the Neuron Explorer
  timeline. The annotation adds only compile-time metadata and has no
  execution-time cost. Regions nest, and leaving one open is a compilation
  error. To see the regions in Neuron Explorer, set ``NKI_DEBUG_INFO=True``
  at compile time. See
  :ref:`Define NKI Regions in Your Kernel <nki-define-regions>`.

* **Collectives**:

  * **Variable-length prepare/trigger split**:
    :func:`~nki.collectives.all_to_all_v` and
    :func:`~nki.collectives.all_gather_v` can be split into a ``prepare`` and a
    ``trigger`` with :func:`~nki.collectives.all_to_all_v_prepare` and
    :func:`~nki.collectives.all_to_all_v_trigger`, or
    :func:`~nki.collectives.all_gather_v_prepare` and
    :func:`~nki.collectives.all_gather_v_trigger`. The ``prepare`` sets up the
    collective's metadata and can be issued before ``srcs`` are filled, so the
    setup runs ahead of the instruction that fills ``srcs`` and overlaps with
    unrelated compute. The
    ``trigger`` runs the phase that reads ``srcs`` and writes ``dsts``, and takes
    only the paired ``prepare`` instruction; each ``prepare`` pairs with exactly
    one ``trigger``, with no other ``prepare`` in between. This helps when the
    per-rank counts are known before the data, as in a mixture-of-experts layer.

  * **ReplicaGroup.from_partition_op**: Build a
    :class:`~nki.collectives.ReplicaGroup` by partitioning ranks
    ``[0, world_size)`` with ``nki.collectives.rg_partition_op``, where
    ranks sharing the same ``op(rank, operand)`` form one rank-list: ``div`` for
    contiguous rank-lists, ``mod`` for strided, ``bitwise_and`` for a bitmask.
    This replaces spelling out the full list of rank-lists.

  * **nki.isa.sendrecv_compute**: :func:`~nki.isa.sendrecv_compute` performs
    point-to-point communication between NeuronCores that reduces the local
    and received tiles into a single result using the DMA engine. The current
    NeuronCore sends its ``src`` to ``send_to_rank``, receives the peer tile
    from ``recv_from_rank``, and writes ``reduce_op(src, peer)`` to ``dst``.
    Available only at LNC degree greater than 1; ``reduce_op`` is ``nl.add``,
    ``nl.maximum``, or ``nl.minimum``.

  * **Multi-rank CPU simulation for fixed-size collectives**:
    :func:`~nki.simulate` runs a kernel's fixed-size
    :func:`~nki.collectives.all_reduce`, :func:`~nki.collectives.all_gather`,
    :func:`~nki.collectives.reduce_scatter`, and
    :func:`~nki.collectives.all_to_all`, along with
    :func:`~nki.collectives.rank_id`, across multiple ranks on CPU, which
    validates a collective kernel's numerics without hardware. Ranks exchange
    data through a communicator: in a ``torch.distributed`` world the simulator
    uses the framework's ranks, and it reduces to a single rank otherwise.
    Supported at LNC1 and LNC2. Variable-length and permute collectives remain
    hardware-only.

* **NKI kernel LNC configuration**: The Logical NeuronCore (LNC) degree for a
  NKI kernel can now be set using the ``NEURON_LOGICAL_NC_CONFIG`` environment
  variable, which is the preferred way to explicitly configure the kernel LNC
  degree. The existing launch-grid bracket syntax, such as ``kernel[1](...)`` or
  ``kernel[2](...)``, remains supported for backward compatibility. If both are
  specified, bracket syntax takes precedence over the environment variable.
  For more information, see :doc:`LNC Overview </nki/get-started/about/lnc>`.

* **nki.isa.topk sorted option**: :func:`~nki.isa.topk` accepts
  ``sorted=True`` to order each 16-partition group's results descending by
  value, keeping ``idx_dst[j]`` the source index of ``val_dst[j]``. The default
  leaves the order unspecified. With ``sorted=True``, ``k`` must be at most
  8192, and ties between equal values may resolve in any order.

* **Scalar values**: New :class:`~nki.isa.NkiScalar` holds one integer
  computed on device, loaded from an ``nl.int32`` or ``nl.int64`` tile with
  :func:`~nki.isa.scalar_load` and written back with :func:`~nki.isa.scalar_store`.
  A scalar can be used as an operand of arithmetic, as the ``scalar_offset`` of
  an access pattern, and, as an ``nl.int32`` scalar, as a bound of
  :func:`~nki.language.fori_loop`. An ``nl.int64`` scalar carries 64-bit range,
  supporting HBM offsets beyond 4 GB, but cannot bound a loop.

* **GpSimd Engine for activation and activate2**: :func:`~nki.isa.activation`
  and :func:`~nki.isa.activate2` accept an ``engine`` argument to run on the
  Scalar Engine, the default, or the GpSimd Engine on NeuronCore-v4+, where a
  limited set of activation functions is available. ``engine.unknown`` is not
  accepted. On the GpSimd Engine, ``data`` and ``dst`` must be in SBUF.

* **Dynamic indexing with runtime offsets**:
  ``NkiTensor.__getitem__``,
  :meth:`~nki.language.NkiTensor.select`, and :func:`~nki.language.ds` accept a
  runtime index: a ``NkiTensor`` 1-element tile, a ``VirtualRegister``, or a
  :class:`~nki.isa.NkiScalar`. A runtime index either selects a single element
  and removes the dimension (via ``NkiTensor.__getitem__`` or
  :meth:`~nki.language.NkiTensor.select`), or serves as the ``start`` of
  ``nl.ds``, which keeps the dimension and slides a fixed-size window. The
  result is an indirect view (see :meth:`~nki.language.NkiTensor.is_indirect`).
  A runtime index cannot target the partition dimension for on-chip tensors,
  and a view accepts one runtime index.

* **New parameters for fused reductions**:
  :func:`~nki.isa.tensor_scalar_reduce` adds ``reduce_res_negate`` to negate the
  reduction result before it is written to ``reduce_res``.
  :func:`~nki.isa.scalar_tensor_tensor` adds an optional Vector Engine reduction
  along the free dimension via ``reduce_cmd``, ``reduce_op`` (``nl.add`` only),
  and ``reduce_res``.

* **empty_like transpose and placement**: :func:`~nki.language.empty_like` adds
  ``transpose_axes`` to prepare an SBUF destination for a later
  :func:`~nki.isa.dma_transpose`, and ``address`` for manual placement with the
  same contract as :func:`~nki.language.ndarray`.

* **DMA batching**: :func:`~nki.isa.dma_copy` now supports a 2D
  ``vector_offset`` (shape ``[P, M]``) on the source tensor, enabling the
  pattern where indices are read in a snake pattern and batched into the free
  dimension of the destination.

Deprecated and Removed APIs
~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Custom Pythonic language**: Now that specialization by Python tracing is the
  default (see New Features), the custom Pythonic language NKI previously
  required is deprecated.
  Use ``NKI_COMPILER_FRONTEND=custom`` to fall back during the deprecation window.

* **Default NKI kernel LNC degree change (future notice)**: Currently, a NKI
  kernel's LNC degree defaults to LNC=1 when it is not explicitly configured
  through ``NEURON_LOGICAL_NC_CONFIG`` or launch-grid bracket syntax. In a
  future release, the default will change to LNC=2 when targeting ``trn2`` or
  later, including in the CPU simulator. Set
  ``NEURON_LOGICAL_NC_CONFIG=1`` to preserve the existing behavior. NKI emits
  a warning if the kernel LNC degree is not explicitly specified.

* **rank_id return type (deprecation notice)**:
  :func:`~nki.collectives.rank_id` and
  :func:`~nki.collectives.collective_permute_implicit_current_processing_rank_id`
  will return an :class:`~nki.isa.NkiScalar` instead of a ``VirtualRegister`` in
  a future release, so that offset arithmetic (e.g. ``rank * chunk_size``)
  works. NKI emits a deprecation warning ahead of the change.

Breaking Changes
~~~~~~~~~~~~~~~~

* **Dynamic loop constructs**: On the default frontend, ``nl.dynamic_range``
  for-loops and the ``while reg:`` form are no longer supported. Use
  :func:`~nki.language.fori_loop` and :func:`~nki.language.while_loop` instead,
  or set ``NKI_COMPILER_FRONTEND=custom`` to continue using kernels without
  updating during the deprecation window.

* **NKI kernel and compiler LNC degrees must match**: The LNC degree configured
  for a NKI kernel must now match the LNC degree used by ``neuronx-cc`` for the
  surrounding compute graph. A mismatch raises the compile-time error
  :doc:`NCC_EVRF066 </compiler/error-codes/EVRF066>`. If encountered, set
  ``NEURON_LOGICAL_NC_CONFIG`` to the desired LNC degree and remove any
  conflicting launch-grid bracket syntax or compiler ``--lnc`` overrides.

* **Object equality on user classes**: ``==`` on instances of user-defined
  classes follows standard Python: two distinct instances are equal only if the
  class defines ``__eq__``. To compare by value, define ``__eq__`` or declare
  the class as a ``dataclasses.dataclass``.

Bug Fixes
~~~~~~~~~

* :func:`~nki.simulate` corrects bitwise partition reductions in
  :func:`~nki.isa.tensor_partition_reduce`: ``bitwise_xor`` was missing its
  simulator reducer, and ``keepdims`` handling for bitwise reductions is fixed,
  so ``bitwise_or``, ``bitwise_and``, and ``bitwise_xor`` match hardware.

Known Issues
~~~~~~~~~~~~

* Known issues carried forward from NKI 0.6.0 still apply unless noted above.
  See the NKI 0.6.0 release notes below.

.. _nki-2-32-0-rn:

Neuron Kernel Interface (NKI) [0.6.0] (Neuron 2.32.0 Release)
----------------------------------------------------------------------------

Date of Release: 08/17/2026

AWS Neuron SDK 2.32.0 introduces NKI 0.6.0. This release adds the :func:`~nki.isa.topk`
GpSimdE instruction and the :func:`~nki.collectives.all_gather_v` variable-length
collective, introduces replacement APIs for loops executed at runtime,
:func:`~nki.language.fori_loop` and :func:`~nki.language.while_loop` loop
constructs, and relaxes several DMA transpose constraints. It also includes several bug fixes.

New Features
~~~~~~~~~~~~

* **nl.fori_loop and nl.while_loop**: :func:`~nki.language.fori_loop` and
  :func:`~nki.language.while_loop` are now available for expressing runtime-bounded and
  condition-driven loops. These are replacing ``for i in nl.dynamic_range(...)`` or ``while reg:``
  loops, which will be removed in a future release.
* **all_gather_v collective**: New :func:`~nki.collectives.all_gather_v` is an all-gather
  collective where each rank contributes a variable-sized input tensor, determined at execution time.
* **nisa.topk**: New :func:`~nki.isa.topk` uses the GpSimd Engine to return the K
  largest values and their indices from a source tile.
* **DmaTranspose relaxations**: :func:`~nki.isa.dma_transpose` now accepts ``src.shape[0]`` in
  {1,2,4,8,16} when using HWDGE (previously required ==16) and ``src.shape[-1] <= 128``
  (previously required ==128).
* **tensor_scalar_reduce with optional reduce_res**: :func:`~nki.isa.tensor_scalar_reduce` now
  accepts ``reduce_res=None`` on non-final iterations of a reduction chain, keeping the result in
  the VectorE accumulator and only spilling to SBUF on the final call.
* **nki.language.copy**: :func:`~nki.language.copy` is a stable API that creates a copy of an
  SBUF or PSUM tile on SBUF, with the same layout as the input. It uses the Vector engine
  (``tensor_copy``), making it bit-accurate when source and destination dtypes match.

Improvements
~~~~~~~~~~~~

* Compute instructions (Vector/Scalar/GpSimd/Tensor engines) now raise a clear verification error
  when an SBUF or PSUM operand exceeds the 128-partition hardware limit.

Deprecated and Removed APIs
~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``nl.dynamic_range`` **for-loops and dynamic** ``while`` **loops**: NKI emits a
  deprecation warning when it encounters ``for i in nl.dynamic_range(...)`` or ``while reg:``
  loops. These constructs are deprecated and will be removed in a future release; migrate to
  :func:`~nki.language.fori_loop` and :func:`~nki.language.while_loop`.

Breaking Changes
~~~~~~~~~~~~~~~~

None.

Bug Fixes
~~~~~~~~~

* ``nki.simulate`` correctness fixes. See :func:`~nki.simulate`.

  * fp32-to-integer casts match hardware (round to nearest, ties to even; saturate to the
    destination range) instead of numpy's default behavior.
  * :func:`~nki.isa.nc_match_replace8` iterates values in reverse to match hardware tie-break
    ordering when the search values contain duplicates.
  * :func:`~nki.isa.nc_find_index8` unmatched slots now return all-ones, matching hardware
    (previously returned 0, a valid index). Duplicate search values now advance through successive
    occurrences, instead of all mapping to the first match.
  * :func:`~nki.isa.activation` with a ``reduce_res`` tile that aliases ``dst`` no longer clobbers
    the reduction result.
  * :func:`~nki.isa.quantize_mx` and :func:`~nki.isa.nc_matmul_mx` handle sliced MX scale
    buffers correctly. Previously a sliced scale view raised a ``ValueError`` in
    :func:`~nki.isa.quantize_mx` and could corrupt scales already written to the shared buffer.
  * :func:`~nki.isa.nc_matmul` with ``matmul_perf_mode.double_row`` is detected correctly in
    simulation; previously the perf mode could be missed, producing an oversized result.
  * :func:`~nki.isa.nc_matmul` accumulation into overlapping PSUM regions (the convolution
    pattern) accumulates correctly; previously each write was treated as a first write, so the
    overlap was not accumulated.
  * :func:`~nki.isa.nc_matmul` warns on PSUM accumulation patterns that produce incorrect
    results on hardware.
  * :func:`~nki.isa.tensor_copy_predicated` and :func:`~nki.isa.select_reduce` now handle
    source, destination, and predicate operands with mismatched ranks but matching
    free-element counts (e.g. a 2D source with a 4D destination/predicate).
  * :func:`~nki.isa.range_select` and :func:`~nki.isa.affine_select` now accept
    a Python ``float`` ``on_false_value`` (e.g. ``float(np.finfo(np.float32).min)``
    used as an fp32 sentinel) without raising a dtype error.

Known Issues
~~~~~~~~~~~~

* :func:`~nki.isa.local_gather`: the value of ``num_elem_per_idx`` (default or explicit) is
  currently ignored unless ``num_valid_indices * num_elem_per_idx == dst.size / dst.shape[0]``.
  Pass both ``num_valid_indices`` and ``num_elem_per_idx`` explicitly, and size ``dst`` such that
  ``num_valid_indices * num_elem_per_idx == dst.size / dst.shape[0]``.

* Known issues carried forward from NKI 0.5.0 still apply unless noted above. See the NKI 0.5.0
  release notes below.

.. _nki-2-31-0-rn:

Neuron Kernel Interface (NKI) [0.5.0] (Neuron 2.31.0 Release)
---------------------------------------------------------------------

Date of Release: 07/07/2026

AWS Neuron SDK 2.31.0 introduces NKI 0.5.0. This release adds the ``float8_e8m0fnu`` MX scale dtype,
introduces tensor indirection (gather/scatter) support for on-chip compute operations, and
expands :class:`~nki.language.NkiTensor` view and query methods.
It also tightens several APIs for correctness and includes simulator and compiler bug fixes.

New Features
~~~~~~~~~~~~

* **float8_e8m0fnu dtype**: Added OCP MX scale format support for :func:`~nki.isa.nc_matmul_mx` /
  :func:`~nki.isa.quantize_mx` scale operands, where previously scale was represented as ``uint8``.
  See :doc:`nki.language.float8_e8m0fnu </nki/api/generated/nki.language.float8_e8m0fnu>`.

* **New NkiTensor view primitives**: Added composable view methods to :class:`~nki.language.NkiTensor`:
  :meth:`~nki.language.NkiTensor.slice`, :meth:`~nki.language.NkiTensor.select`,
  :meth:`~nki.language.NkiTensor.permute`, :meth:`~nki.language.NkiTensor.broadcast`,
  :meth:`~nki.language.NkiTensor.expand_dim`, :meth:`~nki.language.NkiTensor.squeeze_dim`,
  :meth:`~nki.language.NkiTensor.reshape_dim`, :meth:`~nki.language.NkiTensor.flatten_dims`,
  :meth:`~nki.language.NkiTensor.rearrange`, and :meth:`~nki.language.NkiTensor.vector_select`.
  Also adds query methods :meth:`~nki.language.NkiTensor.is_contiguous` and
  :meth:`~nki.language.NkiTensor.is_indirect`. Added documentation and examples for
  pre-existing methods :meth:`~nki.language.NkiTensor.reshape`, :meth:`~nki.language.NkiTensor.view`,
  :meth:`~nki.language.NkiTensor.ap`, and :meth:`~nki.language.NkiTensor.get_pattern`.

* **Tensor indirection on compute APIs**: Tensor indirection (gather/scatter) via :meth:`~nki.language.NkiTensor.indirect` — a new addressing mode
  that uses an index tensor to indirectly select SBUF/PSUM partitions for on-chip compute
  operations on NeuronCore-v4+. The ``dst`` and ``data`` tensors accept ``.indirect()`` views,
  subject to quadrant/partition alignment rules.
  This extends indirect addressing (previously only available on DMA ops via
  ``vector_offset``) to non-DMA ISA operations:
  :func:`~nki.isa.nc_matmul`, :func:`~nki.isa.nc_matmul_mx`, :func:`~nki.isa.tensor_tensor`,
  :func:`~nki.isa.tensor_scalar`, :func:`~nki.isa.tensor_reduce`, :func:`~nki.isa.tensor_copy`,
  :func:`~nki.isa.tensor_copy_predicated`, :func:`~nki.isa.tensor_scalar_reduce`,
  :func:`~nki.isa.tensor_scalar_cumulative`, :func:`~nki.isa.activation`, :func:`~nki.isa.activation_reduce`,
  :func:`~nki.isa.activate2`, and :func:`~nki.isa.exponential`.

* :func:`~nki.isa.nc_matmul` now supports **8192 elements for bfloat16** dst output (previously
  only 4096 fp32 elements were supported). Also updates :func:`~nki.isa.nc_matmul_mx` documentation
  to clarify the correct PSUM limits (full 16384-byte PSUM bank).

* :func:`~nki.isa.dma_transpose` with ``scalar_offset`` now supports ``oob_mode.skip`` for runtime indirect indexing.

* Added :attr:`~nki.language.tile_size.psum_num_banks` to get the number of usable PSUM banks per partition.

* NKI wheel now ships PEP 561 ``.pyi`` type stubs for IDE autocomplete, hover docs, and type checking.
  Non-public modules are hidden from IDE autocomplete. Internal modules renamed with ``_`` prefix
  per PEP 8 conventions (backward-compatibility shims are in place).


Improvements
~~~~~~~~~~~~

* :func:`~nki.isa.quantize_mx` now uses a block scale two times larger than the sample conversion
  algorithm described in the OCP Microscaling specification, mitigating a rounding bias where the
  largest values in a group are clamped down rather than rounded up.
  See :doc:`nki.isa.quantize_mx </nki/api/generated/nki.isa.quantize_mx>`.
* The CPU simulator now emits a warning when :func:`~nki.isa.nc_matmul` with ``accumulate=True``
  is used on uninitialized PSUM (undefined behavior on hardware).
* All :mod:`nki.collectives` APIs now accept an optional ``name`` parameter, like ``nki.isa`` instructions,
  so that ``kernel.with_schedule()`` edges can target collective instructions with the
  :ref:`NKI Scheduling APIs <how-to-scheduling-apis>`.
* :meth:`~nki.language.NkiTensor.reshape` now asserts that the total element count is preserved.
  Invalid reshapes raise a clear error at trace time.
* Neuronx-cc allocator errors are now translated into actionable user-facing messages.
* The experimental :func:`~nki.language.rsqrt` API now provides higher numerical precision using the GpSimd Engine.
  PSUM inputs are no longer supported; use :func:`~nki.isa.activation` directly if you need PSUM input or Scalar Engine throughput.


Deprecated and Removed APIs
~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **SPMD launch grid requirement for LNC2 kernels (deprecation notice)**:
  Launching an LNC2 kernel currently relies on an SPMD launch grid whose dimension matches the LNC degree.
  This requirement will be deprecated in a future release; the behavior does not change in NKI 0.5.0.
  When this change takes effect:

  (1) the SPMD launch grid will no longer be required to launch an LNC2 kernel;
  (2) passing an SPMD dimension that differs from the LNC degree in use will raise a compile-time error; and
  (3) regardless of whether an SPMD dimension is specified, the kernel will always be specialized
      across all physical NeuronCores (PNCs) in the LNC.

  Kernels that continue to pass a matching SPMD grid will keep working for backwards compatibility.
  See :doc:`LNC Overview </nki/get-started/about/lnc>`.


Bug Fixes
~~~~~~~~~

* Simulator fix for :func:`~nki.isa.dma_copy` out-of-bounds error with x4 dtypes and ``oob_mode.skip``.
* Simulator fix for :func:`~nki.isa.nc_matmul` with >2D operands in conv-style kernels.
* Simulator fix for while-loop failing to terminate correctly.
* Simulator fix for gather transpose overwriting valid dst with OOB zeros.


Known Issues
~~~~~~~~~~~~

* :meth:`~nki.language.NkiTensor.reinterpret_cast` + :meth:`~nki.language.NkiTensor.vector_select`: Combined usage is not yet supported.
* Known issues carried forward from NKI 0.4.0 still apply unless noted above. See the NKI 0.4.0 release notes below.

.. _nki-2-30-0-rn:

Neuron Kernel Interface (NKI) [0.4.0] (Neuron 2.30.0 Release)
---------------------------------------------------------------------

Date of Release: 05/21/2026

New Features
~~~~~~~~~~~~

* **nki.language.abs_max and nki.language.abs_min**: New callable APIs for element-wise absolute maximum and absolute minimum. These are ``trn3`` only and run on the Vector Engine. Also usable as ``op0`` with ``nki.isa.tensor_scalar`` and ``nki.isa.tensor_scalar_reduce``. See :doc:`nki.isa.tensor_scalar </nki/api/generated/nki.isa.tensor_scalar>` and :doc:`nki.isa.tensor_scalar_reduce </nki/api/generated/nki.isa.tensor_scalar_reduce>`.

* **nki.isa.activate2**: New ``trn3`` Scalar Engine API that applies an activation function to the result of a two-stage tensor-scalar preprocessing pipeline ``(data op0 imm0) op1 imm1``, with an optional reduction, all in a single instruction. Supports six ``(op0, op1)`` combinations (scale+bias, scale-only, bias-only, etc.) and optional operand reversal for non-commutative operations. Reduces instruction count compared to chaining ``nisa.tensor_scalar`` with ``nisa.activation``. See :doc:`nki.isa.activate2 </nki/api/generated/nki.isa.activate2>`.

* **New opcodes for nki.isa.tensor_scalar and tensor_scalar_reduce**: ``square`` and ``relu`` are now accepted as ``op0`` on ``trn3``. See :doc:`nki.isa.tensor_scalar </nki/api/generated/nki.isa.tensor_scalar>` and :doc:`nki.isa.tensor_scalar_reduce </nki/api/generated/nki.isa.tensor_scalar_reduce>`.

* **New activation and arithmetic opcodes in nki.language**: ``nl.prelu`` (parametric ReLU, used as ``op=nl.prelu`` with ``nki.isa.activate2``) and ``nl.bypass`` (pass-through op for ``nki.isa.activate2``). See the supported activation functions and arithmetic operator tables in :doc:`nki.api.shared </nki/api/nki.api.shared>`.

* **tile_size bytes-aware constants**: New properties on ``nki.language.tile_size`` expose SBUF and PSUM capacity in both elements and bytes:

  * ``tile_size.sbuf_size_bytes`` — total SBUF capacity across all 128 partitions, in bytes
  * ``tile_size.sbuf_fmax`` — per-partition usable SBUF free dimension in FP32 elements
  * ``tile_size.sbuf_fmax_bytes`` — per-partition usable SBUF free dimension in bytes
  * ``tile_size.psum_bank_fmax`` — PSUM bank capacity in FP32 elements
  * ``tile_size.psum_bank_fmax_bytes`` — PSUM bank capacity in bytes

  See :doc:`nki.language.tile_size </nki/api/nki.language.tile_size>`.

* **nki.isa.dma_compute oob_mode parameter**: ``dma_compute`` now accepts an ``oob_mode`` parameter (``oob_mode.error`` or ``oob_mode.skip``) to control handling of out-of-bounds indices in indirect gather/scatter operations with ``vector_offset``, mirroring existing ``dma_copy`` behavior. Validation ensures ``oob_mode.skip`` is used only with indirect indexing. See :doc:`nki.isa.dma_compute </nki/api/generated/nki.isa.dma_compute>`.

* **nc_matmul float8_e4m3fn input dtype**: On ``trn3``, ``nc_matmul`` now accepts ``float8_e4m3fn`` (OCP FP8) as an input dtype, distinct from the legacy ``float8_e4m3``. A new validation prevents mixing legacy ``float8_e4m3`` with OCP ``float8_e4m3fn`` operands in the same matmul. See :doc:`nki.isa.nc_matmul </nki/api/generated/nki.isa.nc_matmul>`.

* **JAX dtype support**: JAX scalar dtype types (``jnp.bfloat16``, ``jnp.float16``, ``jnp.float32``, etc.) are now accepted as kernel arguments and keyword arguments and automatically converted to the equivalent NKI dtype. Unsupported JAX dtypes raise ``TypeError``. See :doc:`NKI data types </nki/api/nki.language>`.

Improvements
~~~~~~~~~~~~

* ``nki.isa.sendrecv`` — Removed the restriction that the ``src`` and ``dst`` partition dimension must be a multiple of 16. Note: ``sendrecv`` is an intra-LNC communication API and is only supported when running on LNC2 (``trn2`` or later). See :doc:`nki.isa.sendrecv </nki/api/generated/nki.isa.sendrecv>`.

* ``nki.isa.dma_transpose`` with indirect indexing — Relaxed the ``src`` innermost dimension constraint from exactly ``128`` to ``<= 128`` when ``src`` uses an indirect access pattern (``vector_offset``). See :doc:`nki.isa.dma_transpose </nki/api/generated/nki.isa.dma_transpose>`.

* **``nki.simulate`` default accuracy improved**: ``NKI_PRECISE_FP=1`` is now the default for CPU simulation. Low-precision dtypes (``bfloat16``, ``float8``) are now modeled accurately instead of being approximated with ``float32``, producing simulator results closer to hardware. Set ``NKI_PRECISE_FP=0`` to restore the previous behavior. See :doc:`nki.simulate </nki/api/generated/nki.simulate>`.

* **``NKI_SIMULATOR=1`` environment variable**: Setting ``NKI_SIMULATOR=1`` now works with ``torch.Tensor`` inputs directly — no manual conversion to NumPy arrays required. See :doc:`nki.simulate </nki/api/generated/nki.simulate>`.

* **Improved error messages for nested NKI calls**: Kernel compilation errors now show the full Python call stack instead of only the innermost frame, making it easier to locate the call site that triggered the error.

Deprecated and Removed APIs
~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``nki.isa.tensor_copy_dynamic_src`` / ``nki.isa.tensor_copy_dynamic_dst`` — Removed. Use ``nisa.tensor_copy()`` with ``.ap()`` and ``scalar_offset`` instead. See :doc:`nki.isa.tensor_copy </nki/api/generated/nki.isa.tensor_copy>`.

* ``nki.language.tile_size.total_available_sbuf_size`` — Deprecated. Despite the name, this attribute returns the usable SBUF free dimension *per partition*, not total SBUF capacity. Use ``tile_size.sbuf_size_bytes`` for total SBUF capacity across all partitions, or ``tile_size.sbuf_fmax_bytes`` for the per-partition size. The deprecated attribute continues to work and returns the same value as before. See :doc:`nki.language.tile_size </nki/api/nki.language.tile_size>`.

Breaking Changes
~~~~~~~~~~~~~~~~

* ``nisa.dma_transpose`` — Now enforces that ``dst.shape`` matches the transposed ``src.shape`` exactly, including rank. Previously, a lower-rank ``dst.shape`` was silently padded to match a higher-rank ``src.shape`` (e.g., a 3D ``dst`` against a 4D ``src``). The compiler now raises an assertion error if the ranks differ. To migrate: either match the ``dst`` rank to the ``src`` rank (e.g., use ``dst.shape=(128, 1, 1, 4096)`` for a 4D ``src``), or use a ``src`` and ``axes`` of the same rank as the intended ``dst`` (e.g., a 3D ``src`` with ``axes=(2, 1, 0)`` instead of a 4D ``src`` with ``axes=(3, 1, 2, 0)``). See :doc:`nki.isa.dma_transpose </nki/api/generated/nki.isa.dma_transpose>`.

* ``neuronxcc.nki.*`` namespace — Usage of the deprecated ``neuronxcc.nki.*`` namespace inside NKI kernels now raises a compilation error instead of a warning. To migrate, follow the :ref:`NKI Beta 2 Migration Guide <nki-migration-guide>`.

Bug Fixes
~~~~~~~~~

* **``nki.simulate`` correctness fixes**: The CPU simulator was corrected in several areas for closer matching to hardware behavior:

  * ``nki.isa.dma_copy`` with ``oob_mode=oob_mode.skip`` no longer casts integer tiles to ``float32`` in the OOB skip path — integer bit patterns are now preserved.
  * ``nki.isa.nc_stream_shuffle`` with ``mask=255`` now preserves existing destination data instead of zeroing it.
  * ``nki.isa.local_gather`` now produces correct results, including when the destination uses a sub-view or ``.ap()`` access pattern.
  * ``nki.isa.nc_matmul`` with 3D+ operand shapes now copies all elements (previously higher dimensions were silently dropped, producing zero-filled results).
  * ``nki.isa.quantize_mx`` with ``float8_e4m3fn_x4`` output now simulates correctly.
  * ``nki.isa.iota`` and ``nki.isa.affine_select`` now handle dynamic register offsets correctly.
  * MX x4 packed dtypes (``float8_e4m3fn_x4``, ``float8_e5m2_x4``) now simulate correctly when targeting ``trn3``.
  * ``nki.isa.dma_compute`` no longer applies a fictional additive scale mode that the hardware does not support.
  * ``nl.logical_and`` in CPU simulation now produces correct results.

  See :doc:`nki.simulate </nki/api/generated/nki.simulate>`.

* Fixed ``NKIObject`` subclasses decorated with ``@dataclass(frozen=True)`` failing to instantiate with ``FrozenInstanceError``. Frozen NKI object subclasses can now be constructed normally.

* Fixed ``nki.jit`` cache misses when ``NKIObject`` subclasses are decorated with ``@dataclass``. ``@dataclass`` removes ``__hash__`` by default, which prevented the cache key from being computed. ``NKIObject`` dataclass subclasses are now handled with a consistent cache key regardless of hashability. See :doc:`nki.jit </nki/api/generated/nki.jit>`.

* Fixed bool output tensors being returned as ``uint8`` from PyTorch Native kernels. Bool dtype is now preserved end-to-end so output tensors are returned as ``torch.bool`` instead of ``torch.uint8``.

* Fixed hardware race conditions in dynamic loop kernels when loop-body memory accesses overlapped with pre-loop accesses. Cross-scope memory dependencies are now tracked correctly across loop boundaries.

* Fixed silent, undefined behavior when writing to the induction variable of an ``nl.dynamic_range`` loop. Writing to the induction variable (e.g., to try to break out of the loop early) had no effect but did not surface any error. Such writes now raise ``AssertionError`` at trace time. Additionally, the induction variable is now a ``VirtualRegister`` (previously a bare scalar), so it can be used as a ``scalar_offset`` in access patterns (e.g., ``nisa.dma_copy`` with a per-iteration dynamic offset) — resolving a 0.3.0 known issue.

* Fixed ``nki.isa.nc_transpose`` silently ignoring the ``engine`` argument. An explicit ``engine=engine.vector`` or ``engine=engine.tensor`` is now honored; ``engine=engine.unknown`` (the default) continues to auto-select based on the destination buffer. See :doc:`nki.isa.nc_transpose </nki/api/generated/nki.isa.nc_transpose>`.

* Fixed ``nki.jit`` kernel cache missing when a kernel is invoked with ``None`` arguments. Previously this triggered unnecessary recompilation on every such call. See :doc:`nki.jit </nki/api/generated/nki.jit>`.

* Fixed ``nl.device_print`` failing verification on 1-D HBM tensors (e.g., after linearization). ``device_print`` now works with any tensor rank. See :doc:`nki.language.device_print </nki/api/generated/nki.language.device_print>`.

Known Issues
~~~~~~~~~~~~

**Control Flow**

* Nested ``nl.dynamic_range`` loops with loop-carried values fail to compile with a "Could not find register" error. Workaround: restructure to avoid nested dynamic loops, or use ``nl.static_range`` / ``nl.affine_range`` for the outer loop when the trip count is known at compile time.

**CPU Simulator**

* The CPU simulator has additional known limitations beyond those listed here. See the :ref:`Simulation Limitations <simulation-limitations>` section of the simulator guide for the full list.

**NKI Language (experimental)**

The ``nki.language`` APIs are convenience wrappers around ``nki.isa`` instructions. They are experimental and have the following known limitations:

* ``nki.language.divide`` is not supported — Division is not available as a hardware instruction. As a workaround, multiply by the reciprocal: ``nl.multiply(x, nl.reciprocal(y))``.

* ``nki.language.fmod`` and ``nki.language.mod`` are not supported — Modulo operations are not available as hardware instructions. These APIs work in simulation but fail when compiled for Trainium hardware.

* ``nki.language.power`` does not support scalar exponents — ``nl.power(tile, scalar)`` is not supported. Use ``nl.power(tile, tile)`` instead, where both operands are tiles.

* Binary operations do not support broadcasting — Operations like ``nl.add(a, b)`` require both operands to have the same shape. Broadcasting (e.g., adding a ``(128, 1)`` tile to a ``(128, 512)`` tile) is not yet supported.

* ``nki.language.random_seed`` requires a tensor, not a scalar — Pass a ``[1, 1]`` tensor on SBUF instead of a Python integer. For example: ``nl.random_seed(nl.full((1, 1), 42, dtype=nl.int32, buffer=nl.sbuf))``.

* ``nki.language.rand`` and ``nki.language.random_seed`` engine behavior — On ``trn3``, ``rand`` uses ``nisa.rand2`` on the Vector Engine. On earlier targets, ``rand`` uses ``nisa.rng`` which may run on a different engine than ``random_seed``, potentially causing ``random_seed`` to have no effect on ``rand`` output.

* ``nki.language.matmul`` without ``transpose_x=True`` is not supported — Calling ``nl.matmul(x, y)`` without setting ``transpose_x=True`` will fail. As a workaround, always use ``nl.matmul(x, y, transpose_x=True)`` and pre-arrange data accordingly.

* ``nki.language.copy`` uses lossy FP32 casting — ``nl.copy`` uses the Scalar Engine which internally casts through ``float32``, which is lossy for integer types with values exceeding ``float32`` precision (e.g., ``int32`` values greater than 2^23). Additionally, cross-buffer copies (e.g., PSUM to SBUF) are not supported.


.. _nki-2-29-0-rn:   

Neuron Kernel Interface (NKI) [0.3.0] (Neuron 2.29.0 Release)
---------------------------------------------------------------------

Date of Release: 04/09/2026

AWS Neuron SDK 2.29.0 introduces NKI 0.3.0, a significant update to the Neuron Kernel Interface for General Availability. NKI 0.3.0 features NKI Standard Library (nki-stdlib), which provides developer-visible code for all NKI APIs and native language objects (e.g., ``NkiTensor``). This release provides new exposed Trainium capabilities and features in the NKI API and introduces ``nki.language`` APIs. NKI 0.3.0 includes a CPU Simulator, which executes NKI kernels entirely on CPU using NumPy — enabling developers to validate kernel logic on laptops and CI environments without Trainium hardware. NKI 0.3.0 also includes the ``nki.typing`` module for declaring expected tensor shapes, a dedicated ``nki.isa.exponential`` instruction optimized for Softmax computation, matmul accumulation control, explicit memory address placement, and variable-length all-to-all collectives via ``nki.collectives.all_to_all_v``. NKI 0.3.0 includes several API breaking changes that improve correctness and consistency along with updated documentation.

For the full list of changes and update examples, see the :ref:`NKI 0.3.0 Update Guide <nki-0-3-0-update-guide>`.

New Features
~~~~~~~~~~~~

* **NKI Standard Library (nki-stdlib)**: NKI 0.3.0 ships with the NKI Standard Library (nki-stdlib), which provides developer-visible code for all NKI APIs and native language objects (e.g., ``NkiTensor``).

* **NKI CPU Simulator** *(Experimental)*: Executes NKI kernels entirely on CPU using NumPy, enabling local development, debugging, and functional correctness testing without Trainium hardware. Set the environment variable ``NKI_SIMULATOR=1`` to run existing kernels without code changes, or wrap the kernel call with ``nki.simulate(kernel)``. See :doc:`nki.simulate API Reference </nki/api/generated/nki.simulate>`.

* **nki.language APIs** *(Experimental)*: Introduces ``nki.language`` APIs as convenience wrappers around ``nki.isa`` APIs, including ``nl.load``, ``nl.store``, ``nl.copy``, ``nl.matmul``, ``nl.transpose``, ``nl.softmax``, and other high-level operations. See :doc:`nki.language API Reference </nki/api/nki.language>`.

* **nki.typing module**: New module for type-annotating kernel tensor parameters. Use ``nt.tensor[shape]`` to declare expected tensor shapes.

* **nki.isa.exponential**: Dedicated exponential instruction with max subtraction, faster than ``nisa.activation(op=nl.exp)`` and useful for Softmax calculation. Trn3 (NeuronCore-v4) only. See :doc:`nki.isa.exponential </nki/api/generated/nki.isa.exponential>`.

* **nki.collectives.all_to_all_v**: Variable-length all-to-all collective. Unlike ``all_to_all``, uses a metadata tensor to specify per-rank send/recv counts. See :doc:`nki.collectives API Reference </nki/api/nki.collectives>`.

* **Matmul accumulation**: ``nc_matmul`` and ``nc_matmul_mx`` now have an ``accumulate`` parameter that controls whether the operation overwrites or accumulates on the destination PSUM tile. The default (``accumulate=None``) auto-detects, matching NKI 0.2.0 behavior. See :doc:`nki.isa.nc_matmul </nki/api/generated/nki.isa.nc_matmul>`.

* **Address placement**: The ``address`` parameter was added to ``nki.language.ndarray`` for explicit memory placement. See :doc:`nki.language.ndarray </nki/api/generated/nki.language.ndarray>`.

Deprecated and Removed APIs
~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``nki.isa.tensor_copy_dynamic_src`` / ``nki.isa.tensor_copy_dynamic_dst`` — Deprecated and scheduled for removal. Use ``nisa.tensor_copy()`` with ``.ap()`` and ``scalar_offset`` instead.

* ``nki.jit(platform_target=...)`` — Deprecated. Set the target platform via the ``NEURON_PLATFORM_TARGET_OVERRIDE`` environment variable instead. This is a breaking change.

* ``nki.jit(mode=...)`` — Deprecated and ignored. The NKI Compiler now auto-detects the framework from kernel arguments. This is a breaking change.

Breaking Changes
~~~~~~~~~~~~~~~~

.. note::

   NKI 0.3.0 requires all NKI kernels in a model to be updated to NKI 0.3.0. Mixing NKI 0.3.0 and NKI 0.2.0 kernels in the same model is not supported. For models that have not yet been updated, continue using Neuron SDK 2.28.

* ``nisa.dma_copy`` — No longer supports reading directly from PSUM. Copy the PSUM tensor to SBUF first using ``nisa.tensor_copy``.

* ``nisa.dma_copy`` — Enforces matching source and destination element types when using ``dge_mode=dge_mode.hwdge``. Use ``.view()`` to reinterpret types.

* ``nisa.dma_copy`` — ``dst_rmw_op`` and ``unique_indices`` parameters removed. Use ``nisa.dma_compute`` instead.

* ``nisa.dma_compute`` — ``scales`` and ``reduce_op`` parameters swapped positions. ``scales`` is now optional. ``unique_indices`` parameter added. Update call sites to use the new parameter order: ``nisa.dma_compute(dst, srcs, reduce_op, scales=None, unique_indices=True)``.

* ``nisa.memset`` — Enforces strict type matching between ``value`` and destination dtype. x4 packed types enforce ``value=0``. Kernels that pass float values to integer-typed tensors (e.g., ``value=2.0`` instead of ``value=2``) will now raise an error at compile time.

* ``nisa.sendrecv`` — ``use_gpsimd_dma`` replaced by ``dma_engine`` enum. Update existing kernels to use the new enum.

* ``nisa.affine_select`` — ``offset`` moved from 3rd positional argument to keyword argument with default ``0``.

* ``nisa.register_move`` — ``imm`` renamed to ``src``, now accepts ``VirtualRegister``. Update keyword argument from ``imm=`` to ``src=``.

* ``nki.collectives.collective_permute_implicit_current_processing_rank_id`` — ``num_channels`` parameter removed. Remove ``num_channels`` from call sites and pass ``channel_ids`` list to ``collective_permute_implicit()`` instead.

* Output tensors must use ``buffer=nl.shared_hbm``. Using ``nl.hbm`` causes compilation failures.

* Raw integer enum constants no longer accepted. Use named enum members.

* String buffer names no longer accepted. Use buffer objects (e.g., ``nl.sbuf``).

* Keyword-only argument separator (``*``) in kernel signatures is not supported.

* ``is`` / ``is not`` operators are not supported. Use ``==`` / ``!=``.

* ``list`` kernel arguments are not supported. Convert to tuples.

For before-and-after code examples, see the :ref:`NKI 0.3.0 Update Guide <nki-0-3-0-update-guide>`.

.. note::

   The previously announced removal of the ``neuronxcc.nki.*`` namespace has been postponed to a future release. Both the ``neuronxcc.nki.*`` and ``nki.*`` namespaces continue to be supported in this release.

Other Changes
~~~~~~~~~~~~~

* ``nki.isa.dma_engine`` alias repurposed as the ``dma_engine`` enum for DMA transfer engine selection.

* ``nki.isa.iota`` — ``offset`` now optional with default ``0``.

* ``nki.isa.core_barrier`` — ``engine`` default changed from ``unknown`` to ``gpsimd`` (no behavioral change).

* ``nki.language.num_programs`` — ``axes`` default changed from ``None`` to ``0``.

* ``nki.language.program_id`` — ``axis`` now defaults to ``0``.

* ``nki.language.ndarray`` — ``buffer`` default changed from ``None`` to ``nl.sbuf``.

* ``nki.language.zeros`` — ``buffer`` default changed from ``None`` to ``nl.sbuf``.

* ``nki.language.sequential_range`` — ``stop`` and ``step`` now have default values (``None`` and ``1``).

Bug Fixes
~~~~~~~~~

* Fixed incorrect axis handling in ``nisa.tensor_reduce``. NKI 0.2.0 incorrectly allowed ``axis=1`` to refer to the last free dimension even for 3D/4D tensors. NKI 0.3.0 corrects this so that axis values correspond to the actual tensor dimensions.

* Fixed ``nisa.range_select`` silently overriding user-specified parameters. The ``on_false_value`` and ``reduce_cmd`` parameters were incorrectly ignored by the compiler — ``on_false_value`` was always set to ``-3.4028235e+38`` and ``reduce_cmd`` was always set to ``reset_reduce``, regardless of the values passed in. NKI 0.3.0 honors the ``reduce_cmd`` parameter and documents the ``FP32_MIN`` hardware constraint for ``on_false_value``.

Known Issues
~~~~~~~~~~~~

**Math Operations**

* ``nki.language.divide`` is not supported — Division is not available as a hardware instruction. As a workaround, multiply by the reciprocal: ``nl.multiply(x, nl.reciprocal(y))``.

* ``nki.language.fmod`` and ``nki.language.mod`` are not supported — Modulo operations are not available as hardware instructions. These APIs work in simulation but will fail when compiled for Trainium hardware.

* ``nki.language.power`` does not support scalar exponents — ``nl.power(tile, scalar)`` is not supported. Use ``nl.power(tile, tile)`` instead, where both operands are tiles.

**Broadcasting**

* Binary operations do not support broadcasting — Operations like ``nl.add(a, b)`` require both operands to have the same shape. Broadcasting (e.g., adding a ``(128, 1)`` tile to a ``(128, 512)`` tile) is not yet supported.

**Random Number Generation**

* ``nki.language.random_seed`` requires a tensor, not a scalar — Pass a ``[1, 1]`` tensor on SBUF instead of a Python integer. For example: ``nl.random_seed(nl.full((1, 1), 42, dtype=nl.int32, buffer=nl.sbuf))``.

* ``nki.language.rand`` and ``nki.language.random_seed`` engine behavior — On NeuronCore-v4+ (Trn3+), ``rand`` uses ``nisa.rand2`` on the Vector Engine. On earlier NeuronCores, ``rand`` uses ``nisa.rng`` which may run on a different engine than ``random_seed``, potentially causing ``random_seed`` to have no effect on ``rand`` output.

**Matrix Operations**

* ``nki.language.matmul`` without ``transpose_x=True`` is not supported — Calling ``nl.matmul(x, y)`` without setting ``transpose_x=True`` will fail. As a workaround, always use ``nl.matmul(x, y, transpose_x=True)`` and pre-arrange data accordingly.

**Data Movement**

* ``nki.language.store`` does not support PSUM tiles directly — Storing a tile that resides in PSUM requires manually copying it to SBUF first using ``nisa.tensor_copy``.

* ``nki.language.copy`` uses lossy FP32 casting — ``nl.copy`` uses the Scalar Engine which internally casts through FP32, which is lossy for integer types with values exceeding FP32 precision (e.g., int32 values > 2^23). Additionally, cross-buffer copies (e.g., PSUM to SBUF) are not supported.

**Control Flow**

* ``nki.language.dynamic_range`` loop variable cannot be used in index arithmetic — The induction variable of a ``dynamic_range`` loop is a scalar, not a register. It cannot be used as a ``scalar_offset`` in access patterns or in arithmetic expressions for computing tile offsets. Use ``nl.affine_range`` or ``nl.static_range`` if you need to compute offsets from the loop variable.

**Multi-Core (LNC2)**

* LNC2 requires identical control flow across cores — When running with Logical NeuronCore 2 (LNC2), the NKI compiler expects each physical NeuronCore to execute identical control flow. Programs with dynamic control flow that differs across cores may deadlock or produce incorrect results. This constraint is not enforced at compile time.

**Caching**

* NKI kernel caching assumes kernels are pure functions of their input arguments. If a kernel's output depends on external state (such as global variables or closures over mutable objects), the cache may return stale results. This is undefined behavior. Always ensure kernel outputs are determined solely by kernel arguments.

**Compiler**

* Address rotation cannot be disabled — Address rotation, a backend compiler optimization that rotates tensor addresses for improved memory utilization, is enabled by default and cannot be opted out of in this release.

**Collectives**

* :func:`nki.collectives.all_to_all_v`: ``has_rdispls=True`` has no effect on NeuronSwitch-based architectures (e.g., Trainium3 UltraServer); the receive layout is the same as ``has_rdispls=False``.


.. _nki-2-28-0-rn:   

Neuron Kernel Interface (NKI) (0.2.0) [2.28] (Neuron 2.28.0 Release)
--------------------------------------------------------------------

Date of Release: 02/26/2026

New Features
~~~~~~~~~~~~

* LNC (Large Neuron Core) multi-core support:

  * **Shared buffers and canonical outputs**: The compiler now tracks
    :doc:`shared_hbm </nki/api/generated/nki.language.shared_hbm>` tensors declared in kernels
    and canonicalizes LNC kernel outputs into a consistent form. This is foundational
    infrastructure for multi-core kernel compilation.
    See :doc:`LNC Overview </nki/get-started/about/lnc>`.

  * **Private HBM tensors**: Users can declare tensors private to a single NeuronCore using the
    :doc:`private_hbm </nki/api/generated/nki.language.private_hbm>` memory type, distinct from
    regular and shared HBM.

  * **Intra-LNC collectives**: New ISA instruction types for multi-core collective operations
    such as cross-core reductions and broadcasts. See full API listing under
    :doc:`nki.collectives </nki/api/nki.collectives>` below.

* New ``nki.isa`` APIs:

  * :doc:`nki.isa.nonzero_with_count </nki/api/generated/nki.isa.nonzero_with_count>` — returns nonzero element indices and their count, useful for sparse computation and dynamic masking
  * ``nki.isa.exponential`` — computes element-wise exponential on tensors. See :doc:`nki.isa.activation </nki/api/generated/nki.isa.activation>`.

* New :doc:`nki.collectives </nki/api/nki.collectives>` module, enabling collective communication across multiple NeuronCores directly from NKI kernels:

  * :doc:`nki.collectives.all_reduce </nki/api/generated/nki.collectives.all_reduce>`
  * :doc:`nki.collectives.all_gather </nki/api/generated/nki.collectives.all_gather>`
  * :doc:`nki.collectives.reduce_scatter </nki/api/generated/nki.collectives.reduce_scatter>`
  * :doc:`nki.collectives.all_to_all </nki/api/generated/nki.collectives.all_to_all>`
  * :doc:`nki.collectives.collective_permute </nki/api/generated/nki.collectives.collective_permute>`
  * :doc:`nki.collectives.collective_permute_implicit </nki/api/generated/nki.collectives.collective_permute_implicit>`
  * :doc:`nki.collectives.collective_permute_implicit_reduce </nki/api/generated/nki.collectives.collective_permute_implicit_reduce>`
  * :doc:`nki.collectives.rank_id </nki/api/generated/nki.collectives.rank_id>`

* New ``dtypes``:

  * :doc:`nki.language.float8_e4m3fn </nki/api/generated/nki.language.float8_e4m3fn>` — for FP8 inference and training workloads

* New NKI language features:

  * ``no_reorder`` blocks — use ``with no_reorder(): ...`` to prevent the compiler from reordering instructions within a block, for kernels where instruction ordering affects correctness
  * ``__call__`` special method support — callable objects (classes with ``__call__``) can now be used as functions within NKI kernels
  * ``tensor.view`` method — tensors now support ``.view()`` for reshaping
  * ``nl.shared_constant`` can now be passed to kernels as string arguments, not just tensor objects

Improvements
~~~~~~~~~~~~

* Updated ``nki.isa`` APIs:

  * :doc:`nki.isa.dma_transpose </nki/api/generated/nki.isa.dma_transpose>` now supports indirect addressing
  * :doc:`nki.isa.dma_copy </nki/api/generated/nki.isa.dma_copy>` now supports ``unique_indices`` parameter
  * :doc:`nki.isa.register_alloc </nki/api/generated/nki.isa.register_alloc>` now accepts an optional tensor argument to pre-fill the allocated register with initial values

* Compiler output improvements:

  * The compiler no longer truncates diagnostic output; users now receive the full set of warnings and errors

Breaking Changes
~~~~~~~~~~~~~~~~

* :doc:`nki.isa.nc_matmul </nki/api/generated/nki.isa.nc_matmul>` parameter ``psumAccumulateFlag`` has been removed. This parameter had no effect on compilation or execution. Simply remove it from your kernel code.

* :doc:`nki.isa.nc_matmul </nki/api/generated/nki.isa.nc_matmul>` parameter ``is_moving_zero`` has been renamed to ``is_moving_onezero`` to match hardware semantics, consistent with the companion ``is_stationary_onezero`` parameter. Kernels that passed ``is_moving_zero`` by name should update to ``is_moving_onezero``.

* ``nki.tensor`` has moved to ``nki.meta.tensor``. Users should update their imports accordingly.

.. note::

   The previously announced removal of the ``neuronxcc.nki.*`` namespace has 
   been postponed from Neuron 2.28 to Neuron 2.29. Both the ``neuronxcc.nki.*`` 
   and ``nki.*`` namespaces continue to be supported in this release. We 
   encourage customers to migrate to the ``nki.*`` namespace using the 
   :ref:`NKI 0.2.0 Migration Guide <nki-migration-guide>`.

Bug Fixes
~~~~~~~~~

* Fixed incorrect default value for ``on_false_value`` in ``nki.isa.range_select``. The default
  was ``0.0`` instead of negative infinity (``-inf``). This caused ``range_select`` to write zeros
  for out-of-range elements instead of the expected negative-infinity sentinel, which could produce
  incorrect results in downstream reductions (e.g., max-pooling or top-k).
  See :doc:`nki.isa.range_select </nki/api/generated/nki.isa.range_select>`.

* Fixed default value parsing for keyword-only arguments in NKI kernels. When a Python function
  used keyword-only arguments with default values (arguments after ``*`` in the signature), the
  NKI compiler did not associate the defaults with their corresponding parameter names.
  This caused keyword-only arguments to appear as required even when they had defaults, leading to
  "missing argument" errors during kernel compilation.

* Fixed wrong default for ``reduce_cmd`` in :doc:`nki.isa.activation </nki/api/generated/nki.isa.activation>`.
  The default was incorrectly set to ``ZeroAccumulate`` instead of ``Idle``, causing the accumulator
  to be zeroed before every activation call even when no reduction was requested.

* Fixed missing ALU operators (``rsqrt``, ``abs``, ``power``) in
  :doc:`nki.isa.tensor_scalar </nki/api/generated/nki.isa.tensor_scalar>` and
  :doc:`nki.isa.tensor_tensor </nki/api/generated/nki.isa.tensor_tensor>`. Passing these operators
  previously raised an "unsupported operator" error.
  See :doc:`NKI Language Guide </nki/get-started/nki-language-guide>`.

* Fixed ``float8_e4m3fn`` to ``float8_e4m3`` conversion for kernel inputs and outputs. When a
  tensor with dtype ``float8_e4m3fn`` was passed to the compiler, the automatic conversion to
  ``float8_e4m3`` could fail with a size-check error. The conversion now validates sizes
  correctly before casting.
  See :doc:`nki.language.float8_e4m3 </nki/api/generated/nki.language.float8_e4m3>`.

* Fixed dynamic for loop incorrectly incrementing the loop induction variable. In loops with a
  runtime-determined trip count (``sequential_range`` with non-constant bounds), the compiler
  generated incorrect increment code, causing the loop counter to never advance and the loop to
  run indefinitely or produce incorrect iteration values.
  See :doc:`nki.language.sequential_range </nki/api/generated/nki.language.sequential_range>`.

* Fixed reshape of ``shared_hbm`` and ``private_hbm`` tensors failing partition size check.
  Reshape only recognized plain ``hbm`` memory as exempt from partition-dimension size validation.
  Tensors allocated in ``shared_hbm`` or ``private_hbm`` (used for cross-kernel and
  kernel-private storage) incorrectly triggered a "partition size mismatch" error when reshaped.
  See :doc:`nki.language.shared_hbm </nki/api/generated/nki.language.shared_hbm>` and
  :doc:`nki.language.private_hbm </nki/api/generated/nki.language.private_hbm>`.

* Fixed bias shape checking in :doc:`nki.isa.activation </nki/api/generated/nki.isa.activation>`.
  The ``bias`` parameter was not validated for shape correctness. A bias tensor with a free
  dimension other than 1 (e.g., shape ``(128, 64)`` instead of ``(128, 1)``) was accepted
  without validation, which could produce incorrect results. The compiler now raises an error if the bias
  free dimension is not 1.

* Fixed incorrect line numbers in stack traces and error reporting. An off-by-one error in the
  line offset calculation caused all reported line numbers to be shifted by one.
  Additionally, error location was sometimes lost when errors propagated across file boundaries.

* Fixed invalid keyword arguments being silently ignored instead of raising an error. When calling
  an NKI API with a misspelled or unsupported keyword argument, the argument was ignored
  without warning.
  The compiler now validates all keyword argument names against the function signature and raises
  an ``unexpected keyword argument`` error for unrecognized names.

* Fixed ``nki.jit`` in auto-detection mode returning an uncalled kernel object instead of
  executing the kernel. When ``nki.jit`` was used without specifying a framework mode (e.g.,
  ``@nki.jit`` with no ``mode`` argument), the auto-detection path constructed the appropriate
  framework-specific kernel object but returned it without calling it. The user received a kernel
  object instead of the computed result, requiring an extra manual invocation.
  See :doc:`nki.jit </nki/api/generated/nki.jit>`.

* Fixed stale kernel object state between trace invocations. When tracing the same kernel
  multiple times (e.g., with different input shapes), compiler state was not fully reset
  between invocations, causing name collisions and incorrect results.
  The trace state is now fully reset before each invocation.

* Improved 'removed during code migration' error messages with clear descriptions of
  unimplemented features. APIs not available in this release (``nki.baremetal``, ``nki.benchmark``,
  ``nki.profile``, ``nki.simulate_kernel``) previously raised a generic
  ``NotImplementedError("removed during code migration")`` message. Each now raises a specific
  message naming the unsupported API. Additionally, calling an ``nki.jit`` kernel with no
  arguments now raises a clear error instead.
  See :ref:`NKI 0.2.0 Migration Guide <nki-migration-guide>`.

* Fixed nested ``nki_jit`` decorators not being allowed. The NKI compiler only recognized
  ``@nki.jit``-decorated functions when they were plain function objects. Nested decorators
  (e.g., ``@my_wrapper @nki.jit``) wrapped the function in a non-function object, causing the
  compiler to skip it. The compiler now correctly unwraps decorator chains to find the underlying
  kernel function. See :doc:`nki.jit </nki/api/generated/nki.jit>`.

Known Issues
~~~~~~~~~~~~

* ``nki.isa.range_select``: The ``on_false_value`` and ``reduce_cmd`` parameters are incorrectly
  ignored by the NKI compiler. The ``on_false_value`` is always set to ``(-3.4028235e+38)``
  and ``reduce_cmd`` is always set to ``reduce_cmd.reset_reduce``, regardless of the values passed in.

.. _nki-2-27-0-rn:

Neuron Kernel Interface (NKI) (0.1.0) [2.27] (Neuron 2.27.0 Release)
--------------------------------------------------------------------

Date: 12/25/2025

Improvements
~~~~~~~~~~~~~~~

* new ``nki.language`` APIs:

  * ``nki.language.device_print``

* new ``nki.isa`` APIs:

  * ``nki.isa.dma_compute``
  * ``nki.isa.nki.isa.quantize_mx``
  * ``nki.isa.nki.isa.nc_matmul``
  * ``nki.isa.nki.isa.nc_n_gather`` [used to be ``nl.gather_flattened`` with free partition limited to 512]
  * ``nki.isa.rand2``
  * ``nki.isa.rand_set_state``
  * ``nki.isa.rand_get_state``
  * ``nki.isa.set_rng_seed``
  * ``nki.isa.rng``

* new ``dtypes``:

  * ``nki.language.float8_e5m2_x4``
  * ``nki.language.float4_e2m1fn_x4``
  * ``nki.language.float8_e4m3fn_x4``

* changes to existing APIs:

  * several ``nki.language`` APIs have been removed in NKI 0.2.0
  * all nki.isa APIs have ``dst`` as an input param
  * all nki.isa APIs removed ``dtype`` and ``mask`` support
  * ``nki.isa.memset`` — removed ``shape`` positional arg , since we have ``dst``
  * ``nki.isa.affine_select`` — instead of ``pred``, we now take ``pattern`` and ``cmp_op`` params
  * ``nki.isa.iota`` — ``expr`` replaced with ``pattern`` and ``offset``
  * ``nki.isa.nc_stream_shuffle`` - ``src`` and ``dst`` order changed

* docs improvements:

  * restructured NKI Documentation to align with workflows
  * added :doc:`Trainium3 Architecture Guide for NKI </nki/guides/architecture/trainium3_arch>`
  * added :doc:`About Neuron Kernel Interface (NKI) </nki/get-started/about/index>`
  * added :doc:`NKI Environment Setup Guide </nki/get-started/setup-env>`
  * added :doc:`Get Started with NKI </nki/get-started/quickstart-implement-run-kernel>`
  * added :doc:`NKI Language Guide </nki/get-started/nki-language-guide>`
  * added :doc:`About the NKI Compiler </nki/deep-dives/nki-compiler>`
  * added :ref:`NKI 0.2.0 Migration Guide <nki-migration-guide>`
  * added :doc:`MXFP Matrix Multiplication with NKI </nki/deep-dives/mxfp-matmul>`
  * updated :doc:`Matrix Multiplication Tutorial </nki/guides/tutorials/matrix_multiplication>`
  * updated :doc:`Profile a NKI Kernel </nki/guides/use-neuron-explorer>`
  * updated :doc:`NKI APIs </nki/api/index>`
  * updated :doc:`NKI Library docs </nki/library/index>`
  * removed NKI Error Guide

Known Issues
~~~~~~~~~~~~

* ``nki.isa.nki.isa.nc_matmul`` - ``is_moving_onezero`` was incorrectly named ``is_moving_zero`` in this release
* NKI ISA semantic checks are not available with NKI 0.2.0, workaround is to reference the API docs
* NKI Collectives are not available with NKI 0.2.0
* ``nki.benchmark`` and ``nki.profile`` are not available with NKI 0.2.0


----

.. _nki-2-26-0-rn:

Neuron Kernel Interface (NKI) (Beta) [2.26] (Neuron 2.26.0 Release)
--------------------------------------------------------------------

Date: 09/18/2025

Improvements
~~~~~~~~~~~~~~~

* new ``nki.language`` APIs:

  * ``nki.language.gelu_apprx_sigmoid`` - Gaussian Error Linear Unit activation function with sigmoid approximation.
  * ``nki.language.tile_size.total_available_sbuf_size`` to get total available SBUF size

* new ``nki.isa`` APIs:

  * ``nki.isa.select_reduce`` - selectively copy elements with max reduction 
  * ``nki.isa.sequence_bounds`` - compute sequence bounds of segment IDs
  * ``nki.isa.dma_transpose`` 

    * ``axes`` param to define 4D transpose for some supported cases
    * ``dge_mode`` to specify Descriptor Generation Engine (DGE).

  * ``nl.gelu_apprx_sigmoid`` op support on ``nki.isa.activation``

* fixes / improvements:

  * ``nki.language.store`` supports PSUM buffer with extra additional copy inserted.

* docs/tutorial improvements:

  * ``nki.isa.dma_transpose`` API doc and example
  * ``nki.simulate_kernel`` example improvement
  * use ``nl.fp32.min`` in tutorial code instead of a magic number

* better error reporting:

  * indirect indexing on transpose
  * mask expressions


----

.. _nki-2-24-0-rn:

Neuron Kernel Interface (NKI) (Beta) [2.24] (Neuron 2.24.0 Release)
--------------------------------------------------------------------

Date: 06/24/2025

Improvements
~~~~~~~~~~~~~~~

* ``sqrt`` valid data range extended for accuracy improvement with wider numerical values support.
* ``nki.language.gather_flattened`` new API
* ``nki.isa.nc_match_replace8`` additional param ``dst_idx`` 
* improved docs/examples on ``nki.isa.nc_match_replace8``, ``nki.isa.nc_stream_shuffle`` 
* improved error messages


----

.. _nki-2-23-0-rn:

Neuron Kernel Interface (NKI) (Beta) [2.23] (Neuron 2.23.0 Release)
--------------------------------------------------------------------

Date: 05/20/2025

Improvements
~~~~~~~~~~~~~~~

* ``nki.isa.range_select`` (for trn2) new instruction
* ``abs``, ``power`` ops supported on to nki.isa tensor instruction
* ``abs`` op supported on ``nki.isa.activation`` instruction
* GpSIMD engine support added to ``add``, ``multiply`` in 32bit integer to nki.isa tensor operations
* ``nki.isa.tensor_copy_predicated`` support for reversing predicate. 
* ``nki.isa.tensor_copy_dynamic_src``, ``tensor_copy_dynamic_dst`` engine selection.
* ``nki.isa.dma_copy`` additional support with ``dge_mode``, ``oob_mode``, and in-place add ``rmw_op``.
* ``+=, -=, /=, *=`` operators now work consistently across loop types, PSUM, and SBUF,  
* fixed simulation for instructions: ``nki.language.rand``, ``random_seed``, ``nki.isa.dropout``
* fixed simulation masking behavior
* Added warning when the block dimension is used for SBUF and PSUM tensors, see: :ref:`NKI Block Dimension Migration Guide <nki_block_dimension_migration_guide>` 


----

.. _nki-2-22-0-rn:

Neuron Kernel Interface (NKI) (Beta) [2.22] (Neuron 2.22.0 Release)
--------------------------------------------------------------------

Date: 04/03/2025

Improvements
~~~~~~~~~~~~~~~

* New modules and APIs:

  * ``nki.profile``
  * ``nki.isa`` new APIs:
    
    * ``tensor_copy_dynamic_dst``
    * ``tensor_copy_predicated``
    * ``max8``, ``nc_find_index8``, ``nc_match_replace8``
    * ``nc_stream_shuffle``
  
  * ``nki.language`` new APIs: ``mod``, ``fmod``, ``reciprocal``, ``broadcast_to``, ``empty_like``

* Improvements:

  * ``nki.isa.nc_matmul`` now supports PE tiling feature 
  * ``nki.isa.activation`` updated to support reduce operation and ``reduce`` commands
  * ``nki.isa.engine`` enum
  * ``engine`` parameter added to more ``nki.isa`` APIs that support engine selection (ie, ``tensor_scalar``, ``tensor_tensor``, ``memset``)
  * Documentation for ``nki.kernels`` have been moved to the GitHub: https://aws-neuron.github.io/nki-samples. 
    The source code can be viewed at https://github.com/aws-neuron/nki-samples.
    
    * These kernels are still shipped as part of Neuron package in ``neuronxcc.nki.kernels`` module

* Documentation updates:

  * Kernels public repository https://aws-neuron.github.io/nki-samples
  * Updated :doc:`profiling guide </nki/guides/use-neuron-explorer>` to use ``nki.profile`` instead of ``nki.benchmark``
  * NKI ISA Activation functions table now have :ref:`valid input data ranges<tbl-act-func>` listed
  * NKI ISA Supported Math operators now have :ref:`supported engine<tbl-aluop>` listed
  * Clarify ``+=`` syntax support/limitation


----

.. _nki-2-21-0-rn:

Neuron Kernel Interface (NKI) (Beta) [2.21] (Neuron 2.21.0 Release)
--------------------------------------------------------------------

Date: 12/16/2024

Improvements
~~~~~~~~~~~~~~~

* New modules and APIs:

  * ``nki.compiler`` module with Allocation Control and Kernel decorators,
    see guide for more info.
  * ``nki.isa``: new APIs (``activation_reduce``, ``tensor_partition_reduce``,
    ``scalar_tensor_tensor``, ``tensor_scalar_reduce``, ``tensor_copy``, 
    ``tensor_copy_dynamic_src``, ``dma_copy``), new activation functions(``identity``, 
    ``silu``, ``silu_dx``), and target query APIs (``nc_version``, ``get_nc_version``).
  * ``nki.language``: new APIs (``shared_identity_matrix``, ``tan``,
    ``silu``, ``silu_dx``, ``left_shift``, ``right_shift``, ``ds``, ``spmd_dim``, ``nc``).
  * New ``datatype <nl_datatypes>``: ``float8_e5m2``
  * New ``kernels`` (``allocated_fused_self_attn_for_SD_small_head_size``,
    ``allocated_fused_rms_norm_qkv``) added, kernels moved to public repository.


* Improvements:

  * Semantic analysis checks for nki.isa APIs to validate supported ops, dtypes, and tile shapes.
  * Standardized naming conventions with keyword arguments for common optional parameters.
  * Transition from function calls to kernel decorators (``jit``, 
    ``benchmark``, ``baremetal``, ``simulate_kernel``).

* Documentation updates:

  * Tutorial for :doc:`SPMD usage with multiple Neuron Cores on Trn2 </nki/guides/tutorials/index>`


----

.. _nki-2-20-1-rn:

Neuron Kernel Interface (NKI) (Beta) (Neuron 2.20.1 Release)
-------------------------------------------------------------

Date: 12/03/2024

Improvements
~~~~~~~~~~~~~~~

* NKI support for Trainium2, including full integration with Neuron Compiler.
  Users can directly shard NKI kernels across multiple Neuron Cores from an SPMD launch grid.
  See :doc:`Trainium2 Architecture Guide </nki/guides/architecture/trainium2_arch>` for the architecture specification.
* New calling convention in NKI kernels, where kernel output tensors are explicitly returned from the kernel instead
  of pass-by-reference. See any :doc:`NKI tutorial </nki/guides/tutorials/index>` for code examples.


----

.. _nki-2-20-0-rn:

Neuron Kernel Interface (NKI) (Beta) [2.20] (Neuron 2.20.0 Release)
--------------------------------------------------------------------

Date: 09/16/2024

Improvements
~~~~~~~~~~~~~~~

* This release includes the beta launch of the Neuron Kernel Interface (NKI) (Beta).
  NKI is a programming interface enabling developers to build optimized compute kernels
  on top of Trainium and Inferentia. NKI empowers developers to enhance deep learning models
  with new capabilities, performance optimizations, and scientific innovation.
  It natively integrates with PyTorch and JAX, providing a Python-based programming environment
  with Triton-like syntax and tile-level semantics offering a familiar programming experience
  for developers. Additionally, to enable bare-metal access precisely programming the instructions
  used by the chip, this release includes a set of NKI APIs (``nki.isa``) that directly emit
  Neuron Instruction Set Architecture (ISA) instructions in NKI kernels.
