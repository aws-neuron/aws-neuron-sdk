# AUTO GENERATED FILE - DO NOT MANUALLY MODIFY.

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import *

from nki.language import NKIObject
from nki.language import equal
from nki.language import maximum

if TYPE_CHECKING:
    from nki.language import NkiTensor

tensor_engine: engine = ...
r"""Tensor engine constant (deprecated: use engine.tensor)"""

vector_engine: engine = ...
r"""Vector engine constant (deprecated: use engine.vector)"""

scalar_engine: engine = ...
r"""Scalar engine constant (deprecated: use engine.scalar)"""

gpsimd_engine: engine = ...
r"""GPSIMD engine constant (deprecated: use engine.gpsimd)"""

unknown_engine: engine = ...
r"""Unknown engine constant (deprecated: use engine.unknown)"""

class engine(Enum):
    r"""Neuron Device engines."""

    tensor = 1
    r"""Tensor Engine"""

    vector = 5
    r"""Vector Engine"""

    scalar = 2
    r"""Scalar Engine"""

    gpsimd = 3
    r"""GpSIMD Engine"""

    dma = 4
    r"""DMA Engine"""

    sync = 6
    r"""Sync Engine"""

    unknown = 0
    r"""Unknown Engine"""

    ...

class reduce_cmd(Enum):
    r"""Engine register reduce commands."""

    idle = 0
    r"""Not using the accumulator registers"""

    reset = 1
    r"""Resets the accumulator registers to its initial state"""

    reduce = 2
    r"""Keeps accumulating over the current value of the accumulator registers"""

    reset_reduce = 3
    r"""Resets the accumulator registers then immediately accumulate the results of the current instruction into the accumulators"""

    load_reduce = 4
    r"""Loads a value into the accumulator registers, then accumulate the results of the current instruction into the accumulators"""

    ...

class dependency(Enum):
    r"""Instruction dependency kind.

    Pass it to :meth:`NkiInstruction.depends_on` or ``Kernel.with_schedule``."""

    runtime = 0
    r"""Runtime dependency enforced with hardware synchronization."""

    schedule = 1
    r"""Compiler scheduling dependency hint with no hardware synchronization."""

    ...

class dge_mode(Enum):
    r"""Descriptor Generation Engine mode."""

    unknown = 0
    r"""Unknown DGE mode, i.e., let compiler decide the DGE mode"""

    swdge = 1
    r"""Software DGE"""

    hwdge = 2
    r"""Hardware DGE"""

    none = 3
    r"""Not using DGE"""

    ...

class oob_mode(Enum):
    r"""Out-of-bounds access mode."""

    error = 0
    r"""Raise a runtime error when an out-of-bounds access is detected."""

    skip = 1
    r"""Silently skip the runtime out-of-bounds access."""

    ...

class matmul_perf_mode(Enum):
    r"""Performance mode for matmul."""

    none = 'none'
    r"""Default mode, no performance optimization"""

    double_row = 'double_row'
    r"""Double FP8 mode, 2x matmul throughput by packing two FP8 weight/ifmap element pairs"""

    ...

class nc_version(Enum):
    r"""NeuronCore version."""

    gen2 = 2
    r"""Trn1/Inf2 target"""

    gen3 = 3
    r"""Trn2 target"""

    gen4 = 4
    r"""Trn3 target"""

    def __ge__(self, other):
        ...

    def __gt__(self, other):
        ...

    def __le__(self, other):
        ...

    def __lt__(self, other):
        ...

    ...

class dma_engine(Enum):
    r"""DMA transfer engine."""

    dma = 1
    r"""Shared DMA with CoreBarrier synchronization (default). Can be triggered from any engine."""

    gpsimd_dma = 2
    r"""GPSIMD's internal DMA engine for low-latency SB-to-SB swaps in LNC=2.
    Implies GPSIMD as the trigger engine."""

    ...

class NkiInstruction(NKIObject):
    r"""Handle or named reference to a NKI instruction.

    Returned by nki.isa operations and ``nisa.instruction()``. Use
    ``.depends_on(*producers, kind=...)`` to add runtime or scheduling-only
    dependencies."""

    def __init__(self, handle):
        ...

    def depends_on(self, *producers: NkiInstruction, kind: dependency | None=None) -> NkiInstruction:
        r"""Run this instruction after each producer.

        ``depends_on()`` creates a post-allocation scheduling dependency. Each
        producer must appear before this instruction in program order. Use
        ``schedule_after()`` or ``schedule_before()`` to create a pre-allocation
        scheduling dependency.

        ``kind=dependency.runtime`` adds a hardware semaphore wait. The producer
        must be in the same control-flow block as this instruction, or in an
        enclosing block.

        ``kind=dependency.schedule`` adds a compiler scheduling constraint
        without hardware synchronization.

        Omitting ``kind`` currently adds a hardware semaphore wait. This form
        is deprecated.

        Returns this instruction."""
        ...

    def schedule_after(self, target: NkiInstruction, *, add_dependency: dependency | None=None, carry_cone: bool=False) -> NkiInstruction:
        r"""Move the ``self`` instruction immediately after the ``target``
        instruction in program order.

        Unlike ``depends_on()``, which creates a post-allocation scheduling
        dependency, ``schedule_after()`` creates a pre-allocation scheduling
        dependency. It changes program order before tensor allocation and can
        affect tensor live ranges and allocation. The ``target`` instruction
        stays in place.

        Example::

            # Before: op_a, op_b
            op_a.schedule_after(op_b)
            # After: op_b, op_a

        By default, no additional post-allocation scheduling dependency is
        added. Set ``add_dependency`` to also make ``self`` depend on ``target``.
        Set ``carry_cone=True`` to also move every instruction between ``self``
        and ``target`` that ``self`` transitively depends on (when moving earlier)
        or that transitively depends on ``self`` (when moving later). Carried
        producers land immediately before ``self`` and carried consumers
        immediately after it, in their current relative order.

        Both instructions must be in the same block. For example, an instruction
        inside a compiled loop or branch cannot move outside that loop or branch.
        An instruction also cannot move across a compiled loop or branch.
        The compiler checks the final instruction order after applying all
        pre-allocation scheduling changes. Compilation fails if the final order
        breaks a data dependency. Add ``schedule_before()`` or
        ``schedule_after()`` calls for any other instructions that must move.

        Returns this instruction."""
        ...

    def schedule_before(self, target: NkiInstruction, *, add_dependency: dependency | None=None, carry_cone: bool=False) -> NkiInstruction:
        r"""Move the ``self`` instruction immediately before the ``target``
        instruction in program order.

        Unlike ``depends_on()``, which creates a post-allocation scheduling
        dependency, ``schedule_before()`` creates a pre-allocation scheduling
        dependency. It changes program order before tensor allocation and can
        affect tensor live ranges and allocation. The ``target`` instruction
        stays in place.

        Example::

            # Before: op_a, op_b
            op_b.schedule_before(op_a)
            # After: op_b, op_a

        By default, no additional post-allocation scheduling dependency is
        added. Set ``add_dependency`` to also make ``target`` depend on ``self``.
        Set ``carry_cone=True`` to also move every instruction between ``self``
        and ``target`` that ``self`` transitively depends on (when moving earlier)
        or that transitively depends on ``self`` (when moving later). Carried
        producers land immediately before ``self`` and carried consumers
        immediately after it, in their current relative order.

        Both instructions must be in the same block. For example, an instruction
        inside a compiled loop or branch cannot move outside that loop or branch.
        An instruction also cannot move across a compiled loop or branch.
        The compiler checks the final instruction order after applying all
        pre-allocation scheduling changes. Compilation fails if the final order
        breaks a data dependency. Add ``schedule_before()`` or
        ``schedule_after()`` calls for any other instructions that must move.

        Returns this instruction."""
        ...

    ...

class NkiScalar(NKIObject):
    r"""NkiScalar is the core scalar type in NKI. It holds one integer, computed on
    device, and can be used as an operand of arithmetic, as the ``scalar_offset``
    of an access pattern, and as a bound of :func:`nki.language.fori_loop`.

    NkiScalars are instantiated from values in a NkiTensor where dtype is either
    ``nl.int32``, ``nl.uint32`` or ``nl.int64``, via :func:`nki.isa.scalar_load`.

    A NkiScalar can be used almost anywhere a Python ``int`` literal is used, and
    the other operand of an arithmetic operator may be a Python ``int`` or another
    NkiScalar **so long as the dtypes match**. Operators call
    :func:`nki.isa.scalar_alu` and return a new NkiScalar.

    **Width is fixed at creation.** A 32-bit scalar is never widened, so
    arithmetic that outgrows 32 bits **wraps** rather than promoting: ``100000 *
    100000`` yields ``1410065408``, and adding 1 to the largest ``nl.int32``
    yields the smallest. Load from an ``nl.int64`` tile when a value needs more
    range.

    **Not every operation exists at both widths.** At 64 bits only addition,
    subtraction and multiplication are available:

    .. list-table::
       :header-rows: 1
       :widths: 34 22 22 22

       * - Operation
         - ``nl.int32``
         - ``nl.uint32``
         - ``nl.int64``
       * - ``+``, ``-`` (binary and unary), ``*``
         - Supported
         - Supported
         - Supported
       * - ``<``, ``<=``, ``>``, ``>=``, ``==``, ``!=``
         - Returns a ``nl.int32`` scalar containing 0 or 1
         - Returns a ``nl.int32`` scalar containing 0 or 1
         - Rejected at compile time
       * - :func:`nki.isa.scalar_alu` with ``nl.divide``, ``nl.fmod``,
           ``nl.maximum`` or ``nl.minimum``
         - Supported
         - Supported
         - Rejected at compile time
       * - Bound of :func:`nki.language.fori_loop`
         - Supported, including an arithmetic expression
         - Not supported
         - Not supported; the trip-count comparison has no 64-bit form
       * - ``scalar_offset`` on an HBM access pattern
         - Supported
         - Not supported
         - Supported, including offsets beyond 4GB
       * - ``scalar_offset`` on an SBUF or PSUM access pattern
         - Supported
         - Not supported
         - Not supported; an on-chip offset must be 32 bits
       * - ``stride`` or ``count`` slot of an access pattern
         - Supported
         - Not supported
         - Not supported; a pattern slot becomes a 32-bit index in the IR

    **A scalar has no Python value.** ``bool(s)``, ``int(s)``, ``float(s)``, using
    a scalar as a Python index (``range(s)``, ``some_list[s]``), and using one in
    an ``if``, ``while``, or ``assert`` condition are all rejected, including
    under :func:`nki.simulate`, because the value is only resolved when the
    kernel runs.
    Indexing a *tensor* with a scalar works through
    :func:`nki.language.ds`: ``t[nl.ds(s, 8)]`` and
    :func:`~nki.language.NkiTensor.select` both take one, as does
    ``scalar_offset``. A slice bound cannot be a scalar, because a slice needs
    both bounds while the kernel is built. :func:`nki.language.fori_loop` takes a
    scalar bound directly. :func:`nki.language.if_else` takes a scalar condition,
    including a comparison result.

    Comparison results are ordinary ``nl.int32`` scalars. They support
    arithmetic, :func:`nki.isa.scalar_store`, loop bounds and access pattern
    offsets.

    Unsigned arithmetic wraps modulo ``2**32`` and comparisons use unsigned
    ordering. Signed and unsigned scalars cannot be combined in one operation.
    A Python integer operand must fit the scalar's dtype. ``nl.uint32`` supports
    every arithmetic and comparison operation listed for ``nl.int32``.
    Unsigned scalars cannot be used as loop bounds, access-pattern offsets,
    strides or counts.

    **Choosing a width for addressing.** ``scalar_offset`` counts elements of the
    access pattern's indirect dimension, not bytes, and neuronx-cc scales that
    count by the dimension's stride when it forms the address, so a 32-bit index
    reaches well past 4GB: rows of 512 ``nl.float32`` values are 2KB apart, so
    ``2**31`` of them span roughly 4TB. An ``nl.int64`` offset is needed when the index
    value itself passes ``2**31`` -- when element-indexing a tensor of more than
    ``2**31`` elements, for instance.

    **Which engines a scalar is available on.** A scalar is either available on all
    engines or bound to a single one. A constant, a loop variable and the result of
    :func:`nki.isa.scalar_load` without ``engine`` are available on all engines.
    An operation with at least one single-engine operand produces a single-engine
    result, mixing two different engines is an error, and a single-engine value
    cannot serve as a loop bound, a loop-carried value, a condition or an access
    pattern's ``scalar_offset``, stride or count.

    A scalar can select a runtime grid coordinate directly or be marked as a
    source-element offset with :func:`nki.language.grid_element_offset`.
    HBM grids accept ``nl.int32`` and ``nl.int64`` scalars; SBUF grids require
    ``nl.int32``. Runtime PSUM grid indexing is not supported.

    Create scalars via :func:`nki.isa.scalar_load`. See :ref:`nki-scalar` for a
    walkthrough with runnable examples."""

    def __init__(self, state, dtype=None, engine=None):
        ...

    @property
    def dtype(self):
        r"""The NKI dtype name, e.g. ``"int32"``."""
        ...

    @property
    def engine(self):
        r"""The sequencer this value is bound to, e.g. ``nisa.engine.sync``, or
        None when available on all engines."""
        ...

    def __add__(self, other):
        ...

    def __radd__(self, other):
        ...

    def __sub__(self, other):
        ...

    def __rsub__(self, other):
        ...

    def __mul__(self, other):
        ...

    def __rmul__(self, other):
        ...

    def __floordiv__(self, other):
        ...

    def __mod__(self, other):
        ...

    def __neg__(self):
        ...

    def __lt__(self, other):
        ...

    def __le__(self, other):
        ...

    def __gt__(self, other):
        ...

    def __ge__(self, other):
        ...

    def __eq__(self, other):
        ...

    def __ne__(self, other):
        ...

    ...

class NkiValidationError(Exception):
    r"""Raised when hardware constraints are violated."""

    ...

class VirtualRegister(NKIObject):
    r"""A virtual register on engine.

    .. warning::

        This class is deprecated, along with ``nisa.register_alloc``,
        ``nisa.register_move``, ``nisa.register_load`` and
        ``nisa.register_store``. Use :func:`nki.isa.scalar_load` and a
        :class:`~nki.isa.NkiScalar`, which supports arithmetic and carries a
        dtype.

    Allocated via ``nisa.register_alloc()`` and manipulated via
    ``nisa.register_move()``, ``nisa.register_load()``, ``nisa.register_store()``.

    Virtual registers represent registers on engine and are used for various APIs
    such as loading and storing constants from tensors, as the return value of
    ``nki.collective`` and ``nki.isa`` APIs, and for dynamic addressing.

    In addition to NKI APIs, virtual registers can represent dynamic bounds for
    :func:`nki.language.fori_loop` and conditions for :func:`nki.language.while_loop`.

    .. note::

        A register's value is not known while the kernel is being compiled, so
        using a register in Python control flow (``if``/``while``) or converting
        it with ``int()`` / ``range()`` will raise ``TypeError``. Use
        :doc:`nl.fori_loop <nki.language.fori_loop>` for counted loops and
        :doc:`nl.while_loop <nki.language.while_loop>` for data-dependent loops.

    .. code-block:: python

        import nki.language as nl
        import nki.isa as nisa

        # Using a register in a dynamic for loop.
        reg = nisa.register_alloc(5)

        def body(_):
            tile = nl.load(input_tensor[0:128, 0:512])
            result = nl.multiply(tile, tile)
            nl.store(out_tensor[0:128, 0:512], result)

        nl.fori_loop(0, reg, body)

    .. code-block:: python

        import nki.language as nl
        import nki.isa as nisa

        # Using a register in a dynamic while loop.
        cond_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=cond_sb, src=...)

        # Load condition into register
        reg = nisa.register_alloc()
        nisa.register_load(reg, cond_sb)

        while reg:
            ...
            nisa.dma_copy(dst=cond_sb, src=...)
            nisa.register_load(reg, cond_sb)"""

    def __init__(self, state=None, frozen=False):
        ...

    ...

def get_nc_sub_version():
    r"""Returns the sub-version integer for the current target context.

    The sub-version distinguishes silicon revisions within the same
    ``nc_version`` generation:

    * ``0`` — first revision (default)
    * ``1`` — second revision"""
    ...

def get_nc_version():
    r"""Returns the nc_version of the current target context."""
    ...

def instruction(name=None, *, input_name=None, output_name=None, iterations=None):
    r"""Reference an instruction by its name or tensor debug names.

    Each supplied name is matched exactly. ``input_name`` selects readers and
    ``output_name`` selects writers. All supplied selectors must match one
    instruction; missing and ambiguous references fail compilation.

    References are resolved after loop unrolling, so ``instruction("load_3")``
    can select an instruction named ``"load"`` in iteration 3. Fixed names gain
    loop index suffixes automatically; explicit formatted names such as
    ``f"load_{i}"`` retain their format. Use the returned handle with
    ``depends_on``, ``schedule_after``, ``schedule_before``, or
    ``nki.Kernel.with_schedule``. For example, after a loop with ``unroll=True``::

        nisa.instruction("load", iterations=[3]).schedule_before(
            nisa.instruction("load", iterations=[0])
        )

    ``iterations`` accepts a list or tuple of integer loop index values,
    ordered outermost to innermost. It appends decimal suffixes to ``name``:
    ``instruction("load", iterations=[i, j])`` is equivalent to
    ``instruction(f"load_{i}_{j}")``. Indices may be compiled loop variables
    that become constant after unrolling. An empty sequence leaves ``name``
    unchanged. Tensor selectors are matched as supplied, without suffixes."""
    ...

def dma_copy(dst: NkiTensor, src: NkiTensor, priority=None, oob_mode=oob_mode.error, dge_mode=dge_mode.unknown, engine=engine.unknown, name=None, *, dma_engines: int | None=None):
    r"""Copy data from ``src`` to ``dst`` using DMA engines.

    This instruction performs data movement between memory locations (SBUF or HBM) using DMA engines.
    The operation copies data from the source tensor to the destination tensor: ``dst = src``.

    ``nisa.dma_copy`` supports different modes of DMA descriptor generation (DGE):

    - ``nisa.dge_mode.none``: Neuron Runtime generates DMA descriptors and stores them into HBM before NEFF execution.
    - ``nisa.dge_mode.swdge``: Gpsimd Engine generates DMA descriptors as part of the ``nisa.dma_copy`` instruction
      during NEFF execution.
    - ``nisa.dge_mode.hwdge``: Sync Engine or Scalar Engine sequencers invoke DGE hardware block to generate DMA
      descriptors as part of the ``nisa.dma_copy`` instruction during NEFF execution.

    See :doc:`Descriptor Generation Engine (DGE) Reference </nki/deep-dives/nki-dge>` and
    :doc:`Introduction to DMA with NKI </nki/get-started/about/nki-dma-overview>` for more discussion.

    When either ``sw_dge`` or ``hw_dge`` mode is used, the ``src`` and ``dst`` tensors can have a dynamic start address
    which depends on a variable that cannot be resolved at compile time. When ``sw_dge`` is selected, ``nisa.dma_copy``
    can also perform a gather or scatter operation, using a list of dynamic indices from SBUF.
    In both of these dynamic modes, out-of-bound address checking is turned on automatically during execution.
    By default a runtime error is raised (``oob_mode=oob_mode.error`` as default setting).
    Developers can disable this error and make the ``nisa.dma_copy`` instruction skip the DMA transfer for a given dynamic
    address or index when it is out of bound using ``oob_mode=oob_mode.skip``.

    **Memory types.**

    Both ``src`` and ``dst`` tiles can be in HBM or SBUF. However, if both tiles are in SBUF, consider using an alternative
    for better performance:

    - :doc:`nisa.tensor_copy <nki.isa.tensor_copy>` for direct copies
    - :doc:`nisa.nc_n_gather <nki.isa.nc_n_gather>` to gather elements within each partition independently
    - :doc:`nisa.local_gather <nki.isa.local_gather>` to gather elements within groups of partitions

    **Data types.**

    Both ``src`` and ``dst`` tiles can be any supported NKI data types (see :ref:`nki-dtype` for more information).

    The DMA engines automatically handle data type conversion when ``src`` and ``dst`` have different data types.
    The conversion is performed through a two-step process: first casting from ``src.dtype`` to float32, then
    from float32 to ``dst.dtype``.
    See :ref:`nki-type-casting` for more information about type casting behavior.

    **Tile size.**

    The total number of data elements in ``src`` must match that of ``dst``.

    **Dynamic access patterns.**

    ``src`` and ``dst`` may each carry a dynamic access pattern built with
    :meth:`nki.language.NkiTensor.ap`, whose ``stride`` and ``count`` slots hold a
    :class:`nki.isa.NkiScalar` read at runtime.

    The innermost (last) dimension is the exception, and both its ``stride`` and its
    ``count`` must be Python ``int`` values. Put the dynamic slots on the partition
    or a middle dimension.

    A copy with a dynamic ``src`` or ``dst`` runs on software DGE. Set
    ``dge_mode`` to ``nki.isa.dge_mode.swdge`` or leave it as
    ``nki.isa.dge_mode.unknown``; ``dma_copy`` rejects
    ``nki.isa.dge_mode.hwdge`` and ``nki.isa.dge_mode.none``.

    **Multi-row partitions.**

    An SBUF ``src`` or ``dst`` can be a view from
    :meth:`ap(partition_axes=...) <nki.language.NkiTensor.ap>` whose partition
    spans several leading AP rows, e.g. 4 groups of 16 partitions with a gap
    between groups. Such a copy requires:

    #. ``dge_mode=nki.isa.dge_mode.hwdge``.
    #. The other operand in HBM or SBUF.
    #. Integer counts and steps on both operands, and no ``vector_offset``.
    #. When the other operand is in HBM, the partition rows listed by descending
       step. An SBUF to SBUF copy accepts any order, which sets the partition
       walk order.
    #. No ``scalar_offset`` on an SBUF operand. Put it on the HBM operand.

    **Multi-row partition example** (4 groups of 16 partitions, 32 apart):

    .. code-block:: python

        import nki
        import nki.isa as nisa
        import nki.language as nl

        @nki.jit
        def dma_copy_partition_axes_kernel(in_tensor):
            # in_tensor has shape (64, F). Load it into 4 groups of 16 partitions,
            # 32 partitions apart: in_tensor[16 * i + j] -> sb[32 * i + j].
            _, F = in_tensor.shape
            sb = nl.ndarray((128, F), dtype=in_tensor.dtype, buffer=nl.sbuf)
            nisa.memset(dst=sb, value=0)
            nisa.dma_copy(
                dst=sb.ap([[32 * F, 4], [F, 16], [1, F]], partition_axes=[0, 1]),
                src=in_tensor.ap([[16 * F, 4], [F, 16], [1, F]]),
                dge_mode=nisa.dge_mode.hwdge,
            )
            out_tensor = nl.ndarray((128, F), dtype=in_tensor.dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out_tensor, src=sb)
            return out_tensor

    **Indirect addressing (gather/scatter).**

    ``nisa.dma_copy`` supports indirect addressing for dynamic row selection at runtime. This enables
    gather (read from dynamic rows) and scatter (write to dynamic rows) patterns. Indirect addressing
    is activated by calling ``.ap()`` on ``src`` or ``dst`` with a ``vector_offset`` or ``scalar_offset``
    parameter.

    There are two types of indirect addressing:

    *Vector indirection* provides per-partition dynamic offsets. Each of the hardware partitions
    gets its own index, enabling gather/scatter where different partitions access different rows.
    Use ``.ap(pattern=..., vector_offset=idx_tensor, indirect_dim=0)`` where ``idx_tensor`` is an
    SBUF tensor of shape ``(P, 1)`` containing one row index per partition.
    The tensor being indexed (the one ``.ap()`` is called on) must be in HBM.

    *Scalar indirection* provides a single dynamic offset applied uniformly to all partitions.
    Use ``.ap(pattern=..., scalar_offset=reg_or_tensor, indirect_dim=N)`` where the offset is
    either a 1x1 SBUF tensor or a ``VirtualRegister`` from ``nisa.register_alloc()``.

    ``vector_offset`` and ``scalar_offset`` are mutually exclusive.

    **DMA Batching (2D vector_offset).**

    The vector_offset tensor can also have shape ``(P, M)`` with ``M > 1``.
    The hardware reads the index tensor in column-major order
    (``indices.T.flatten()``) and writes the resulting rows to ``dst`` in linear
    (row-major) order.

    DMA Batching has the following hardware-imposed restrictions:

    #. The 2D vector_offset must be on ``src`` (gather); a 2D vector_offset on ``dst``
       (multi-column scatter) is not supported.
    #. When ``M > 1``, ``P`` must be exactly 128
    #. Both ``src`` and ``dst`` tensors must be contiguous in memory.

    **Indirect gather example** (``vector_offset`` on ``src``):

    .. code-block:: python

        import nki
        import nki.isa as nisa
        import nki.language as nl

        @nki.jit
        def indirect_gather_kernel(data, indices):
            P, F = indices.shape[0], data.shape[1]
            output = nl.ndarray((P, F), dtype=data.dtype, buffer=nl.shared_hbm)

            idx = nl.ndarray((P, 1), dtype=nl.uint32, buffer=nl.sbuf)
            nisa.dma_copy(dst=idx, src=indices)

            dst = nl.ndarray((P, F), dtype=data.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=dst,
                src=data.ap(
                    pattern=[[F, P], [1, F]],
                    vector_offset=idx,
                    indirect_dim=0,
                ),
            )

            nisa.dma_copy(dst=output, src=dst)
            return output

    **Indirect scatter example** (``vector_offset`` on ``dst``):

    .. code-block:: python

        import nki
        import nki.isa as nisa
        import nki.language as nl

        @nki.jit
        def indirect_scatter_kernel(src_data, indices, output):
            P, F = src_data.shape

            src = nl.ndarray((P, F), dtype=src_data.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=src, src=src_data)

            idx = nl.ndarray((P, 1), dtype=nl.uint32, buffer=nl.sbuf)
            nisa.dma_copy(dst=idx, src=indices)

            nisa.dma_copy(
                dst=output.ap(
                    pattern=[[F, P], [1, F]],
                    vector_offset=idx,
                    indirect_dim=0,
                ),
                src=src,
            )
            return output

    :param dst: the destination tensor to copy data into
    :param src: the source tensor to copy data from
    :param priority: (optional): DMA quality-of-service priority level 0-3 where lower is higher priority (NeuronCore-v4+ only)
    :param dge_mode: (optional) specify which Descriptor Generation Engine (DGE) mode to use for DMA descriptor generation: ``nki.isa.dge_mode.none`` (turn off DGE) or ``nki.isa.dge_mode.swdge`` (software DGE) or ``nki.isa.dge_mode.hwdge`` (hardware DGE)  or ``nki.isa.dge_mode.unknown`` (by default, let compiler select the best DGE mode). Hardware based DGE is only supported for NeuronCore-v3 or newer. See :doc:`Descriptor Generation Engine (DGE) Reference </nki/deep-dives/nki-dge>` and :ref:`Trainium2 arch guide <dge_arch>` for more information.
    :param oob_mode: (optional) Specifies how to handle out-of-bounds (oob) array indices during indirect access operations. Valid modes are:

        - ``oob_mode.error``: (Default) Raises an error when encountering out-of-bounds indices.
        - ``oob_mode.skip``: Silently skips any operations involving out-of-bounds indices.

        For example, when using indirect gather/scatter operations, out-of-bounds indices can occur if the index array contains values that exceed the dimensions of the target array.

    :param engine: (optional) the engine to use for HWDGE descriptor generation: ``nki.isa.engine.sync`` or ``nki.isa.engine.scalar``.
                   Only valid when ``dge_mode=nisa.dge_mode.hwdge``. ``nki.isa.engine.unknown`` by default.
    :param dma_engines: (optional) nonzero 16-bit bitmask
                         selecting which NeuronCore-local DMA engines are
                         eligible for this operation. Bit ``i`` represents DMA
                         engine ``i``. By default, all engines are eligible
                         (no restriction). Supported with:

                         - ``dge_mode=nisa.dge_mode.swdge`` on NeuronCore-v3 and
                           NeuronCore-v4
                         - ``dge_mode=nisa.dge_mode.hwdge`` on NeuronCore-v3

                         Copies with vector indirection always use SWDGE, so
                         they may leave ``dge_mode`` unset. Other copies must
                         set ``dge_mode`` to one of the modes above; the
                         default ``nisa.dge_mode.unknown`` is rejected."""
    ...

def tensor_copy(dst: NkiTensor, src: NkiTensor, engine=engine.unknown, name=None):
    r"""Create a copy of ``src`` tile within NeuronCore on-chip SRAMs using Vector, Scalar or GpSimd Engine.

    The output tile has the same partition axis size and also the same number of elements per partition
    as the input tile ``src``.

    All three compute engines, Vector, Scalar and GpSimd Engine can perform tensor copy. However, their copy behavior
    is slightly different across engines:

    - Scalar Engine on NeuronCore-v2 performs copy by first casting the input tile to FP32 internally and then casting from
      FP32 to ``dst.dtype``. Users should be cautious with assigning this instruction to Scalar Engine when the input data
      type cannot be precisely cast to FP32 (e.g., INT32).
    - Both GpSimd and Vector Engine can operate in two modes: (1) bit-accurate copy when input and output data types are
      the same or (2) intermediate FP32 cast when input and output data types differ, similar to Scalar Engine.

    See :ref:`nki-type-casting` for more information about type casting behavior.

    In addition, since GpSimd Engine cannot access PSUM in NeuronCore, Scalar or Vector Engine must be chosen when the input or
    output tile is in PSUM (see :ref:`arch_sec_neuron_core_engines` for details). By default, this API returns
    a tile in SBUF, unless the returned value is assigned to a pre-declared PSUM tile.

    On NeuronCore v2, ``tensor_copy`` is not supported on the Scalar Engine. Instead, use :doc:`nisa.activation <nki.isa.activation>` with ``op=nl.copy``.

    The ``src`` and ``dst`` tiles can have at most four free dimensions (maximum rank 5,
    including the partition dimension).

    **Tensor indirection.**

    On NeuronCore-v4 and later, both ``dst`` and ``src`` support tensor indirection
    (gather/scatter) by passing a view created with ``.indirect(index)``. When tensor
    indirection is used, pass ``engine=nki.isa.engine.vector`` or
    ``engine=nki.isa.engine.scalar``. Other engines, including the default
    ``nki.isa.engine.unknown``, are rejected.

    When operands are manually allocated, their base partitions must satisfy:

    - the ``index`` of every ``.indirect()`` view starts on a quadrant boundary
      (a multiple of 32);
    - if ``src`` uses ``.indirect()``, ``src`` starts on the same partition as
      its ``index``;
    - if ``dst`` uses ``.indirect()`` and ``src`` is in SBUF, ``dst``'s ``index``
      starts on the same partition as ``src``;
    - if ``dst`` uses ``.indirect()`` and ``src`` is in PSUM and uses
      ``.indirect()``, ``dst``'s ``index`` starts on the same partition as
      ``src``'s ``index``.

    In addition, on the Scalar engine a scattered ``dst`` cannot be in PSUM.

    **Dynamic access patterns.**

    ``src`` and ``dst`` may each carry a dynamic access pattern built with
    :meth:`nki.language.NkiTensor.ap`, whose ``stride`` and ``count`` slots hold a
    :class:`nki.isa.NkiScalar` read at runtime.

    The partition dimension (dim 0) is the exception, and both its ``stride`` and its
    ``count`` must be Python ``int`` values, so put the dynamic slots on a free
    dimension.

    :param dst: a tile with the same content and partition axis size as the ``src`` tile.
    :param src: the source of copy, must be a tile in SBUF or PSUM.
    :param engine: (optional) the engine to use for the operation: `nki.isa.engine.vector`, `nki.isa.engine.scalar`,
                  `nki.isa.engine.gpsimd` or `nki.isa.engine.unknown` (default, compiler selects best engine based on engine workload)."""
    ...

def memset(dst: NkiTensor, value, engine=engine.unknown, name=None):
    r"""Initialize ``dst`` by filling it with a compile-time constant ``value``, using Vector or GpSimd Engine.
    The memset instruction supports all valid NKI dtypes (see :ref:`nki-dtype`).
    ``dst`` can have at most four free dimensions (maximum rank 5, including the
    partition dimension).

    :param dst: destination tile to initialize.
    :param value: the constant value to initialize with
    :param engine: specify which engine to use for memset: ``nki.isa.engine.vector`` or ``nki.isa.engine.gpsimd`` ;
                   ``nki.isa.engine.unknown`` by default, lets compiler select the best engine for the given
                   input tile shape

    .. note::
        For x4 packed types (``float8_e4m3fn_x4``, ``float8_e5m2_x4``,
        ``float4_e2m1fn_x4``), only ``value=0`` is supported.

    .. note::
        ``float8_e8m0fnu`` only encodes powers of two from ``2**-127`` to
        ``2**127`` and NaN. A warning is raised when ``value`` is anything
        else, such as zero, a negative number, infinity, or a non-power of
        two."""
    ...

def tensor_copy_predicated(dst: NkiTensor, src: float | NkiTensor, predicate: NkiTensor, reverse_pred=False, name=None):
    r"""Conditionally copy elements from the ``src`` tile to the ``dst`` tile on SBUF / PSUM
    based on a ``predicate`` using Vector Engine.

    This instruction provides low-level control over conditional data movement on NeuronCores,
    optimized for scenarios where only selective copying of elements is needed. Either ``src`` or
    ``predicate`` may be in PSUM, but not both simultaneously. Both ``src`` and ``predicate`` are permitted to be in SBUF.
    ``reverse_pred`` can only be set to true if ``src`` is a scalar.

    Shape and data type constraints:

    1. ``src`` (if it is a tensor), ``dst``, and ``predicate`` must occupy the same number of partitions and same number of elements per partition.
    2. ``predicate`` must be of type ``uint8``, ``uint16``, or ``uint32``.
    3. ``src`` and ``dst`` must share the same data type.
    4. ``dst``, ``predicate``, and a tensor ``src`` can have at most three free
       dimensions (maximum rank 4, including the partition dimension).
    5. If ``src`` is a scalar, i.e. a Python ``int`` or ``float``, only the *kind*
       must match ``dst``: a Python ``float`` requires a float ``dst`` dtype and a
       Python ``int`` requires an integer ``dst`` dtype. The scalar is materialized
       in ``dst``'s dtype before copying. Integer narrowing retains the low bits,
       for example, copying ``300`` into ``int8`` stores ``44``.

    **Behavior:**

    - Where predicate is True: The corresponding elements from `src` are copied to `dst` tile. If `src` is a scalar, the scalar is copied to the `dst` tile.
    - Where predicate is False: The corresponding values in `dst` tile are unmodified

    **Tensor indirection.**

    On NeuronCore-v4 and later, ``dst`` and ``predicate`` support tensor indirection
    (gather/scatter) by passing a view created with ``.indirect(index)``. ``src`` does
    **not** support tensor indirection. Runs on the Vector engine.

    When operands are manually allocated, their base partitions must satisfy:

    - the ``index`` of every ``.indirect()`` view starts on a quadrant boundary
      (a multiple of 32);
    - if ``predicate`` uses ``.indirect()``, ``predicate`` starts on the same
      partition as its ``index``;
    - if ``dst`` uses ``.indirect()`` and ``predicate`` is in SBUF, ``dst``'s
      ``index`` starts on the same partition as ``predicate``;
    - if ``dst`` uses ``.indirect()`` and ``predicate`` is in PSUM and uses
      ``.indirect()``, ``dst``'s ``index`` starts on the same partition as
      ``predicate``'s ``index``.

    **Dynamic access patterns.**

    ``src``, ``predicate`` and ``dst`` may each carry a dynamic access pattern
    built with :meth:`nki.language.NkiTensor.ap`, whose ``stride`` and ``count``
    slots hold a :class:`nki.isa.NkiScalar` read at runtime.

    The partition dimension (dim 0) is the exception, and both its ``stride`` and its
    ``count`` must be Python ``int`` values, so put the dynamic slots on a free
    dimension.

    :param ``src``: The source tile or number to copy elements from when ``predicate`` is True
    :param ``dst``: The destination tile to copy elements to
    :param ``predicate``: A tile that determines which elements to copy
    :param reverse_pred: A boolean that reverses the effect of ``predicate``. Only available when ``src`` is a scalar."""
    ...

def nc_matmul(dst: NkiTensor, stationary: NkiTensor, moving: NkiTensor, is_stationary_onezero=False, is_moving_onezero=False, is_transpose=False, accumulate=None, tile_position=(), tile_size=(), perf_mode=matmul_perf_mode.none, name=None):
    r"""Compute ``dst = stationary.T @ moving`` matrix multiplication using Tensor Engine.

    The figure below illustrates how to map a matrix multiplication from a mathematical definition
    to ``nisa.nc_matmul`` on Tensor Engine. The stationary tensor is loaded into the systolic array first and
    stays in place, while the moving tensor streams through the array during computation.
    For more detailed discussion of Tensor Engine capabilities, see
    :ref:`Trainium arch guide <arch_guide_tensor_engine>`.

    .. figure:: ../../img/arch_images/matmul.png
      :align: center
      :width: 100%

      MxKxN Matrix Multiplication Visualization.

    **Performance mode.**

    Tensor Engine supports FP8 double performance mode, enabled by setting
    performance mode to ``double_row``.
    See :ref:`Trainium2 arch guide <arch-trn2-double-fp8>`
    for more details.
    ``double_row`` performance mode cannot be combined with Tensor Engine column tiling mode (details below).

    **Tiling mode.**
    NeuronCore Tensor Engine is built upon a systolic array with 128 rows and 128 columns of processing elements (PEs).
    Tensor Engine supports both row and column tiling modes, which allow multiple ``nc_matmul`` instructions with
    a stationary tile size smaller than [128, 128] to run in parallel to improve hardware utilization.
    Row tiling mode slices the 128 PE rows into 2x 64 row
    tiles or 4x 32 row tiles. Column tiling mode slices
    the 128 PE columns in the same fashion. ``tile_size`` is a tuple ``(row_size, column_size)`` that sets the tile
    size. Each of ``row_size`` and ``column_size`` must be 128, 64, or 32. The stationary partition dimension size must
    not exceed ``row_size``, and its free dimension size must not exceed ``column_size``.

    In addition, a given ``nc_matmul`` can also pick the exact row and column tile within the 128x128 systolic
    array, by specifying the starting row and starting column in ``tile_position`` as a
    tuple ``(start_row, start_column)``. Each of ``start_row`` and ``start_column`` must be a multiple of the
    corresponding ``tile_size`` value, and start plus that value must not exceed 128. Place ``stationary`` and
    ``moving`` at SBUF partition ``start_row``, and ``dst`` at PSUM partition ``start_column``.

    .. note::
       Known issue: NKI currently does not use ``tile_size`` to set the tile size. When tiling mode is enabled,
       NKI derives the tile size from the stationary partition and free dimension sizes, each rounded up to 32, 64,
       or 128. Set ``tile_size`` to those rounded values so it matches the tile size actually used. NKI also does
       not yet check that each ``tile_size`` value is 128, 64, or 32, or that start plus that value does not exceed
       128. Whether such a configuration compiles depends on the stationary dimension sizes, which set the actual
       tile size.

    For example, setting ``tile_position`` to (64, 0) and ``tile_size`` to (64, 128) means using the bottom half
    of the systolic array.

    Note, ``tile_position`` and ``tile_size`` must both be set to enable tiling mode. If they are not set,
    the default is to use the full systolic array, which is equivalent to ``tile_position=(0, 0)``
    and ``tile_size=(128, 128)``. The values in ``tile_position`` and ``tile_size`` tuples can be
    integers or affine expressions.

    **Accumulation mode.**

    The ``accumulate`` parameter controls whether the matmul result overwrites or accumulates onto the
    ``dst`` PSUM tile:

    - ``accumulate=False``: **Overwrites** the PSUM destination. The first matmul targeting a PSUM location
      **must** use this overwrite mode to start the accumulation.
    - ``accumulate=True``: **Accumulates** the result to the existing PSUM content. Only valid after the PSUM
      location has been initialized by a matmul with ``accumulate=False``. Using ``accumulate=True``
      on an uninitialized PSUM location is undefined behavior on all targets.
    - ``accumulate=None`` (default): The compiler automatically infers the correct flag — first write
      overwrites, subsequent writes accumulate.

    *Hint*: Use ``accumulate=(i > 0)`` in a loop to explicitly overwrite on the first iteration
    and accumulate on subsequent iterations, or simply omit the parameter to let the compiler handle it.

    .. note::
       On NeuronCore-v3, matmul accumulating into a PSUM location that was value-initialized
       by a non-matmul instruction (e.g., ``memset``, ``tensor_copy``) is not supported and is
       undefined behavior on hardware.

    **Transpose mode.**

    Tensor Engine can transpose a tile in SBUF by loading it as a stationary tile and using an identity matrix
    as the moving tile.
    Turning on transpose mode by setting ``is_transpose=True`` enables bit-accurate
    data transpose, which can transpose tensors with NaN/Inf values properly.
    See :ref:`Trainium2 arch guide <arch-trn2-builtin-transpose>`
    for more details.

    **Memory types.**

    The ``nc_matmul`` instruction *must* read inputs from SBUF and
    write outputs to PSUM. Therefore, the ``stationary`` and ``moving`` must be SBUF tiles, and ``dst`` tile
    must be a PSUM tile.

    **Data types.**

    The input ``stationary`` and ``moving`` tiles can be one of these supported data types:
    ``float8_e4m3/float8_e5m2/bfloat16/float16/tfloat32/float32``. Starting NeuronCore-v4, ``float8_e4m3fn``
    (OCP FP8) is also supported; ``float8_e4m3`` (legacy) and ``float8_e4m3fn`` cannot be mixed in the same matmul.
    The ``stationary`` and ``moving`` tiles can have different data types, with one exception: if one of the input
    tiles is ``tfloat32/float32``, the other tile must also be ``tfloat32/float32``.
    When performance mode is ``double_row``, ``stationary`` and ``moving`` tiles
    must be one of ``float8_e4m3`` or ``float8_e5m2`` (plus ``float8_e4m3fn`` on NeuronCore-v4), but the two input
    tiles can have different float8 formats (except that legacy ``float8_e4m3`` and OCP ``float8_e4m3fn`` cannot
    appear together).

    The accumulation precision internal to Tensor Engine is float32.
    The ``dst`` tile must be a float32 tile in NeuronCore-v3. Starting NeuronCore-v4,
    ``dst`` can either be a float32 or bfloat16 tile.

    **Layout.**

    If performance mode is off, the contraction dimension of the matmul must be along the partition dimension in
    both ``stationary`` and ``moving`` tiles.

    If performance mode is ``double_row``, the contraction dimension of the matmul is split between the partition dimension
    and the first free dimension after the partition dimension in both ``stationary`` and ``moving`` tiles.
    The first free dimension must be 2. For example, to perform a matmul of ``[1, 256]@[256, 3]=[1, 3]``, the stationary
    tile is of shape ``[128, 2, 1]``, while the moving tile is of shape ``[128, 2, 3]``.

    Regardless of performance mode, the free dimension of the ``stationary`` tile matches the partition
    dimension of the output ``dst`` tile in size, while the free dimension of the ``moving`` tile
    matches the free dimension of the ``dst`` tile in size.

    **Tile size.**

    The partition dimension sizes of the ``stationary`` and ``moving`` tiles must be identical. They must not
    exceed 128 when tiling mode is off or ``row_size`` specified in ``tile_size`` when tiling mode is on.
    The free dimension size of ``stationary`` must not exceed 128 when tiling mode is off or ``column_size``
    in ``tile_size`` when tiling mode is on.

    On NeuronCore-v3, the free dimension size of ``moving`` tile must not exceed 512, matching the maximum
    number of float32 elements per PSUM bank. Starting NeuronCore-v4, the free dimension size of ``moving`` tile
    can go up to 4096 for float32 ``dst`` or 8192 for bfloat16 ``dst``, matching the size of 8x PSUM banks
    (the entire PSUM).

    The ``dst``, ``stationary``, and ``moving`` tiles can have at most three free
    dimensions (maximum rank 4, including the partition dimension).

    Explicit tiling is required when the high-level matmul operation exceeds the tile size limits of ``nc_matmul``.

    **Profiler view syntax.**

    Each ``nc_matmul`` call lowers to two ISA instructions in the profiler: a load instruction
    (to load the stationary operand into the Tensor Engine) followed by a multiply instruction.
    Both instructions will appear in profiler output for a single ``nc_matmul`` call.

    The multiply instruction operands are displayed in a compact ISA syntax:

    .. code-block:: text

        src=<dtype>@<address>[<strides>][<num_elem>]
        dst=<dtype>@<address>[<strides>][<num_elem>]
        <M>*<K> acc_flags=<flags> psum_zero=<val>

    Where:

    - ``<dtype>``: data type (e.g., ``bfloat16``, ``fp8e4``, ``fp8e5``)
    - ``<address>``: hex memory address in SBUF (for src) or PSUM (for dst)
    - ``[<strides>]``: element strides per dimension (multi-dimensional)
    - ``[<num_elem>]``: number of elements per dimension (multi-dimensional)
    - ``<M>*<K>``: matmul dimensions (M rows × K contraction)
    - ``acc_flags``: accumulator control flags (e.g., ``2`` = reset accumulator)
    - ``psum_zero``: PSUM zero-initialization control value

    **Tensor indirection.**

    On NeuronCore-v4 and later, ``dst``, ``stationary``, and ``moving`` support tensor
    indirection (gather/scatter) by passing a view created with ``.indirect(index)``.
    When ``is_transpose=True``, ``moving`` cannot use tensor indirection. Tensor
    indirection is incompatible with hardware tiling, so ``tile_position`` must be
    ``(0, 0)`` (or unset) when it is used. The indirect operands must be a Tensor-Engine
    float dtype (``float16``, ``bfloat16``, ``float8_e4m3``, ``float8_e5m2``,
    ``float8_e4m3fn``).

    When operands are manually allocated, their base partitions must satisfy:

    - the ``index`` of every ``.indirect()`` view starts on a quadrant boundary
      (a multiple of 32);
    - if ``stationary`` or ``moving`` uses ``.indirect()``, the operand starts on
      the same partition as its ``index``;
    - if ``dst`` uses ``.indirect()``, ``dst``'s ``index`` starts on the same
      partition as ``stationary``.

    **Dynamic access patterns.**

    ``moving`` and ``dst`` may each carry a dynamic access pattern built with
    :meth:`nki.language.NkiTensor.ap`, whose ``stride`` and ``count`` slots hold a
    :class:`nki.isa.NkiScalar` read at runtime. Every ``stride`` and ``count`` of
    ``stationary`` must be a Python ``int``.

    The partition dimension (dim 0) of ``moving`` and ``dst`` must also be static,
    so put the dynamic slots on a free dimension. A dynamic access pattern is also
    unsupported with ``is_transpose=True`` and with
    ``perf_mode=nki.isa.matmul_perf_mode.double_row``.

    :param dst: the matmul output
    :param stationary: the stationary operand
    :param moving: the moving operand
    :param is_stationary_onezero: hints to the compiler whether the ``stationary`` operand is a tile with ones/zeros only;
                           setting this field explicitly could lead to 2x better performance
                           if ``stationary`` tile is in float32; the field has no impact for non-float32 ``stationary``
    :param is_moving_onezero: hints to the compiler whether the ``moving`` operand is a tile with ones/zeros only;
                           setting this field explicitly could lead to 2x better performance
                           if ``moving`` tile is in float32; the field has no impact for non-float32 ``moving``
    :param is_transpose: controls Tensor Engine transpose mode on/off
    :param accumulate: if True, accumulate the matmul result into the existing ``dst`` PSUM tile content;
                       if False, overwrite the existing content;
                       if None (default), auto-detect based on whether this PSUM location was previously written.
                       Not exposed for ``nc_transpose``.
    :param tile_position: a 2D tuple (start_row, start_column) to control starting row and column in Tensor Engine tiling mode
    :param tile_size: a 2D tuple (row_size, column_size) setting the row and column tile sizes in Tensor Engine tiling mode
    :param perf_mode: controls Tensor Engine FP8 double performance mode on/off: ``matmul_perf_mode.none`` (default) disables double FP8 mode; ``matmul_perf_mode.double_row`` enables double FP8 mode which achieves 2x matmul throughput by packing two FP8 weight/ifmap element pairs and computing two multiplications in parallel per cycle; cannot be combined with column tiling mode. See the :ref:`Trainium2 arch guide <arch-trn2-double-fp8>` for more information.

    Examples:

    .. code-block:: python

        @nki.jit
        def nc_matmul_accumulate_kernel(lhsT, rhs):
            '''Tiled matmul with accumulate=(i > 0).

            Tiles K=512 into 4 tiles of 128, accumulating partial products in PSUM.
            The first iteration overwrites PSUM (accumulate=False via i > 0 == False),
            subsequent iterations accumulate (accumulate=True via i > 0 == True).
            '''
            K, M = lhsT.shape
            K_, N = rhs.shape
            TILE_K = 128

            result = nl.ndarray((M, N), dtype=nl.float32, buffer=nl.shared_hbm)
            res_psum = nl.ndarray((M, N), dtype=nl.float32, buffer=nl.psum)

            for i in nl.static_range(K // TILE_K):
                lhs_sb = nl.ndarray((TILE_K, M), dtype=lhsT.dtype, buffer=nl.sbuf)
                rhs_sb = nl.ndarray((TILE_K, N), dtype=rhs.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=lhs_sb, src=lhsT[i * TILE_K : (i + 1) * TILE_K, :])
                nisa.dma_copy(dst=rhs_sb, src=rhs[i * TILE_K : (i + 1) * TILE_K, :])
                nisa.nc_matmul(
                    dst=res_psum, stationary=lhs_sb, moving=rhs_sb, accumulate=(i > 0)
                )

            res_sb = nl.ndarray((M, N), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=res_sb, src=res_psum)
            nisa.dma_copy(dst=result, src=res_sb)
            return result"""
    ...

def nc_matmul_mx(dst: NkiTensor, stationary: NkiTensor, moving: NkiTensor, stationary_scale: NkiTensor, moving_scale: NkiTensor, tile_position=None, tile_size=None, accumulate=None, name=None):
    r"""Compute matrix multiplication of MXFP8/MXFP4 quantized matrices with integrated dequantization using Tensor Engine.

    .. note::

      Available only on NeuronCore-v4 and newer.

    The NeuronCore-v4 Tensor Engine supports matrix multiplication of MXFP8/MXFP4 quantized matrices as defined in the
    `OCP Microscaling standard <https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf>`__.
    This instruction performs matrix multiplication between quantized ``stationary`` and ``moving`` matrices while
    applying dequantization scales during computation. The micro-scaling group size is 32 elements in groups of
    8 partitions × 4 elements per partition of both ``stationary`` and ``moving`` tensors.
    See :ref:`Trainium3 arch guide <arch-trn3-quad-mxfp>`
    for more detailed discussion.

    **Tiling Mode.**

    NeuronCore Tensor Engine is built upon a systolic array with 128 rows and 128 columns of processing elements (PEs).
    For ``nc_matmul_mx``, Tensor Engine supports only row tiling mode, which allows multiple ``nc_matmul_mx`` instructions with
    a stationary partition dimension size smaller than 128 to run in parallel to improve hardware utilization.
    Row tiling mode slices the 128 PE rows into 2x 64 row tiles or 4x 32 row tiles.

    ``tile_size`` is a tuple ``(row_size, column_size)`` that sets the row tile size. ``row_size`` must be 128, 64,
    or 32, and ``column_size`` must be 128. The stationary partition dimension size must not exceed ``row_size``.

    A given ``nc_matmul_mx`` can pick the exact row tile within the 128x128 systolic array by specifying the starting row
    in ``tile_position`` as a tuple ``(start_row, start_column)``, where ``start_column`` must be 0.
    The ``start_row`` must be a multiple of ``row_size``, and ``start_row + row_size`` must not exceed 128. Place
    ``stationary``, ``moving``, and their scales at SBUF partition ``start_row``.

    .. note::
       Known issue: NKI currently does not use ``row_size`` to set the row tile size. When tiling mode is enabled,
       NKI derives the row tile size from the stationary partition dimension size. Set ``row_size`` to that value so
       it matches the tile size actually used. A row tile smaller than 128 also currently requires a stationary
       free dimension size greater than 64. NKI also does not yet check that ``row_size`` is 128, 64, or 32, or
       that ``start_row + row_size`` does not exceed 128. Whether such a configuration compiles depends on the
       stationary partition dimension size, which sets the actual row tile size.

    For example, setting ``tile_position`` to (64, 0) and ``tile_size`` to (64, 128) means using the bottom half
    of the systolic array.

    Note, ``tile_position`` and ``tile_size`` must both be set to enable tiling mode. If they are not set,
    the default is to use the full systolic array, which is equivalent to ``tile_position=(0, 0)``
    and ``tile_size=(128, 128)``. The values in ``tile_position`` and ``tile_size`` tuples can be
    integers or affine expressions.

    **Memory types.**

    The ``nc_matmul_mx`` instruction must read inputs from SBUF and write outputs to PSUM. Therefore, the
    ``stationary``, ``moving``, ``stationary_scale``, and ``moving_scale`` must be SBUF tiles, and ``dst``
    tile must be a PSUM tile.

    **Data types.**

    The input ``stationary`` and ``moving`` tiles must be float8_e5m2_x4, float8_e4m3fn_x4, or float4_e2m1fn_x4
    (4-packed quantized data types). The ``stationary_scale`` and ``moving_scale`` tiles must be float8_e8m0fnu
    or uint8 (prefer ``float8_e8m0fnu``: OCP MX standard; uint8 accepted for backward compatibility).
    The ``dst`` tile can be float32 or bfloat16.

    **Layout.**

    The contraction dimension of the matrix multiplication is along the partition dimension of ``stationary``
    and ``moving`` tensors and also the x4 dimension within each packed data type element
    (float8_e5m2_x4, float8_e4m3fn_x4, or float4_e2m1fn_x4).

    The free dimension of the ``stationary`` tile matches the partition
    dimension of the output ``dst`` tile in size, while the free dimension of the ``moving`` tile
    matches the free dimension of the ``dst`` tile in size.

    The scale tensors must follow the layout described in
    :doc:`nisa.quantize_mx <nki.isa.quantize_mx>`.

    *Tile size*

    - The partition dimension size of ``stationary`` and ``moving`` must be identical and be either 32, 64, or 128.
    - The free dimension size of ``stationary`` must be even and not exceed 128.
    - The free dimension size of ``moving`` must not exceed 4096 when ``dst`` is in float32 or 8192 when ``dst`` is in
      bfloat16, matching the size of 8x PSUM banks (the entire PSUM).
    - Each scale view must start at offset 0, 4, 8, or 12 within its data's
      starting 32-partition quadrant and span at least ``(P // 32 - 1) * 32 + 4``
      partitions, where ``P`` is the data tile's partition dimension size.
      This covers all four scale rows in the last quadrant used by the data tile.
    - ``dst`` can have at most three free dimensions (maximum rank 4). Each of
      ``stationary``, ``moving``, ``stationary_scale``, and ``moving_scale`` must be
      contiguous in memory (multiple free dimensions are allowed if they collapse to a
      single contiguous run). These ranks include the partition dimension.

    **Profiler view syntax.**

    ``nc_matmul_mx`` uses the same profiler output format as :doc:`nisa.nc_matmul <nki.isa.nc_matmul>`,
    except the source access pattern is interpreted as an MX-quantized tensor:
    ``src=<dtype>@$MX[<data_addr>,<scale_addr>,<start_scale_partition>]@[<step_elem>][<num_elem>]``.

    **Tensor indirection.**

    ``dst`` supports tensor indirection (gather/scatter) independently by passing a
    view created with ``.indirect(index)``. The ``(stationary, stationary_scale)`` and
    ``(moving, moving_scale)`` pairs must agree on tensor indirection: either both
    members of a pair use ``.indirect()`` with the **same** index, or neither does —
    because in MX format the data bytes and scale exponents form a single logical
    tensor. Tensor indirection is incompatible with hardware tiling, so
    ``tile_position`` must be ``(0, 0)`` (or unset) when it is used.
    (``nc_matmul_mx`` itself is only available on NeuronCore-v4 and later.)

    When operands are manually allocated, their base partitions must satisfy:

    - the ``index`` of every ``.indirect()`` view starts on a quadrant boundary
      (a multiple of 32);
    - if ``stationary`` or ``moving`` uses ``.indirect()``, the operand starts on
      the same partition as its ``index``;
    - if ``dst`` uses ``.indirect()``, ``dst``'s ``index`` starts on the same
      partition as ``stationary``.

    :param dst: the matrix multiplication output (PSUM tile)
    :param stationary: the stationary quantized matrix (SBUF tile)
    :param moving: the moving quantized matrix (SBUF tile)
    :param stationary_scale: the dequantization scales for stationary matrix
                             (SBUF tile)
    :param moving_scale: the dequantization scales for moving matrix (SBUF tile)
    :param tile_position: (optional) a 2D tuple (start_row, start_column) to control
                          the starting row in Tensor Engine tiling mode;
                          ``start_column`` must be 0
    :param tile_size: (optional) a 2D tuple (row_size, column_size) setting the row tile
                      size in Tensor Engine tiling mode; ``column_size`` must be
                      128.
    :param accumulate: (optional) if True, accumulate the matmul result into the existing
                       ``dst`` PSUM tile content; if False, overwrite the
                       existing content; if None (default), auto-detect based on
                       whether this PSUM location was previously written"""
    ...

def nc_transpose(dst: NkiTensor, data: NkiTensor, engine=engine.unknown, name=None):
    r"""Perform a 2D transpose between the partition axis and the free axis of input ``data`` using Tensor or Vector Engine.

    If the ``data`` tile has more than one free axis, this API implicitly flattens all free axes into one axis
    and then performs a 2D transpose.

    2D transpose on Tensor Engine is implemented by performing a matrix multiplication between ``data`` as the
    stationary tensor and an identity matrix as the moving tensor. This is equivalent to calling ``nisa.nc_matmul``
    directly with ``is_transpose=True``. See :ref:`architecture guide <arch_sec_tensor_engine_alternative_use>`
    for more information. On NeuronCore-v2, Tensor Engine transpose is not bit-accurate if the input ``data``
    contains NaN/Inf.
    You may consider replacing NaN/Inf with regular floats (float_max/float_min/zeros) in the input matrix.
    Starting NeuronCore-v3, all Tensor Engine transpose is bit-accurate.

    **Memory types.**

    Tensor Engine ``nc_transpose`` must read the input tile from SBUF and write the transposed result to PSUM.
    Vector Engine ``nc_transpose`` can read/write from/to either SBUF or PSUM.

    **Data types.**

    Vector Engine ``nc_transpose`` accepts any valid NKI data type (see :ref:`nki-dtype` for
    more information).
    Tensor Engine ``nc_transpose`` invokes :doc:`nisa.nc_matmul <nki.isa.nc_matmul>` against an
    identity matrix with ``is_transpose=True``, so ``data`` is limited to the data types that
    matmul accepts.
    The output ``dst`` tile must have the same data type as that of ``data``.

    **Layout.**
    The partition dimension of ``data`` tile becomes the free dimension of the ``dst`` tile.
    Similarly, the free dimension of the ``data`` tile becomes the partition dimension of the ``dst`` tile.

    **Tile size.**
    Tensor Engine ``nc_transpose`` can handle an input tile of shape [128, 128] or smaller, while Vector
    Engine can handle shape [32, 32] or smaller.
    Vector Engine supports up to four free dimensions in ``data`` (maximum rank 5, including the partition dimension).
    Tensor Engine supports up to three free dimensions in ``data`` (maximum rank 4).
    ``dst`` supports up to one free dimension (maximum rank 2).

    :param dst: the transpose output
    :param data: the input tile to be transposed
    :param engine: specify which engine to use for transpose: ``nki.isa.engine.tensor`` or ``nki.isa.engine.vector``;
                   by default, the engine follows the ``dst`` buffer, where an SBUF ``dst`` selects the
                   Vector Engine and a PSUM ``dst`` selects the Tensor Engine. A transpose larger than
                   [32, 32] therefore needs a PSUM ``dst``."""
    ...

def dma_transpose(dst: NkiTensor, src: NkiTensor, axes=None, priority=None, dge_mode=dge_mode.unknown, oob_mode=oob_mode.error, name=None):
    r"""Perform a transpose on input ``src`` using DMA Engine.

    The permutation of transpose follow the rules described below:

    1. For 2-d input tile, the permutation will be [1, 0]
    2. For 3-d input tile, the permutation will be [2, 1, 0]
    3. For 4-d input tile, the permutation will be [3, 1, 2, 0]

    **DMA Direct Transpose Constraints**

    The only valid ``dge_mode`` s are ``unknown`` and ``hwdge``. If ``hwdge``, this instruction will be lowered
    to a Hardware DGE transpose. This has additional restrictions:

    1. For 2-d input tiles, ``src.shape[0] == 16``.
       For 3-d/4-d input tiles, ``src.shape[0]`` must be in ``{1, 2, 4, 8, 16}``
       and ``(src.shape[0] * src.shape[-2]) % 16 == 0``.
    2. ``src.shape[-1] <= 128``
    3. ``src.dtype`` is 2 bytes

    **Multi-row partition src**

    An SBUF ``src`` can be a view from
    :meth:`ap(partition_axes=...) <nki.language.NkiTensor.ap>`, e.g. to
    transpose a ``(128, 64)`` tile as 8 blocks of 16 partitions without changing
    its layout. Let ``F`` be the tensor's free size. The first row of its
    pattern must be ``[F, n]`` with ``n`` in ``{2, 4, 8, 16}``: it selects ``n``
    consecutive partitions, the rows of each block. The hwdge restrictions above
    apply with ``src.shape[0] == n``. The other partition rows select which
    blocks to transpose, and may leave gaps between them. This requires
    ``dge_mode=nki.isa.dge_mode.hwdge``, integer counts and steps on both
    operands, no ``scalar_offset`` on either operand, and no ``vector_offset``
    on ``src``. The ``dst`` does not support ``ap(partition_axes=...)``.

    **Multi-row partition src example** (8 blocks of 16 partitions):

    .. code-block:: python

        import nki
        import nki.isa as nisa
        import nki.language as nl

        @nki.jit
        def dma_transpose_partition_axes_kernel(in_tensor):
            # in_tensor has shape (128, 64), so F = 64. Transpose it as 8 blocks of
            # 16 partitions: [64, 16] selects the 16 partitions of a block and
            # [1024, 8] the 8 blocks. dst[c, 16 * i + j] = src[16 * i + j, c].
            src_sb = nl.ndarray((128, 64), dtype=in_tensor.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=src_sb, src=in_tensor)
            dst_sb = nl.ndarray((64, 128), dtype=in_tensor.dtype, buffer=nl.sbuf)
            nisa.dma_transpose(
                dst=dst_sb.ap([[128, 64], [16, 8], [1, 16]]),
                src=src_sb.ap([[64, 16], [1024, 8], [1, 64]], partition_axes=[0, 1]),
                axes=(2, 1, 0),
                dge_mode=nisa.dge_mode.hwdge,
            )
            out_tensor = nl.ndarray((64, 128), dtype=in_tensor.dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out_tensor, src=dst_sb)
            return out_tensor

    **DMA Indirect Transpose Constraints**

    The only valid ``dge_mode`` s are ``unknown`` and ``swdge``. This instruction will be lowered
    to a Software DGE transpose (``dma_gather_transpose``). This has additional restrictions:

    #. When ``src`` is 4D: ``len(src[1])`` or ``len(src[2])`` must be 1
    #. ``src.shape[-1] <= 128``
    #. ``src.dtype`` is 2 bytes
    #. ``src`` tensor must be on HBM
    #. ``indices`` must be 2-d
    #. ``indices.shape[0] * indices.shape[1]`` must be ``>=`` ``src.shape[0]``
    #. ``src.shape[0]`` must be divisible by 16
    #. ``indices.shape[0]`` must be in ``[16, 128]`` and divisible by 16
    #. When ``indices.shape[1] > 1``: ``indices.shape[0]`` must be exactly 128
    #. ``indices.dtype`` is ``np.uint32``
    #. ``indices`` tensor must be on SBUF
    #. TRN2+ only

    Indirect transpose effectively performs the following operation:
    ``flat_indices = indices.T.flatten()[:src.shape[0]]``
    ``gathered = src[flat_indices, :]``
    ``dst = gathered.T``

    **Indirect transpose example with 1D indices** (``indices.shape=[128, 1]``):

    .. code-block:: python

        import nki
        import nki.isa as nisa
        import nki.language as nl

        @nki.jit
        def gather_transpose_kernel(src_hbm, idx_hbm):
            P, F = 128, 128
            output = nl.ndarray((P, F), dtype=src_hbm.dtype, buffer=nl.shared_hbm)

            idx_sb = nl.load(idx_hbm)

            dst_sb = nl.ndarray((P, F), dtype=src_hbm.dtype, buffer=nl.sbuf)
            nisa.memset(dst=dst_sb, value=0)

            src_ap = src_hbm.ap(
                pattern=[[P, F], [1, P]],
                vector_offset=idx_sb,
                indirect_dim=0,
            )
            nisa.dma_transpose(dst=dst_sb, src=src_ap, axes=(1, 0))

            nisa.dma_copy(dst=output, src=dst_sb)
            return output

    **Indirect transpose example with 2D indices** (``indices.shape=[128, N]`` where N > 1):

    .. code-block:: python

        @nki.jit
        def gather_transpose_2d_kernel(src_hbm, idx_hbm):
            '''Gather-transpose with 2D indices [128, N] to handle larger gather sets.

            When indices.shape[1] > 1, indices.shape[0] must be exactly 128.
            Total elements gathered = 128 * N (up to src.shape[0]).

            Hardware uses column-major flattening: flat_indices = indices.T.flatten()
            '''
            N_COLS = 2  # Number of columns in index tensor
            P = 128  # Partition dimension (max 128)
            F = 128 * N_COLS  # Free dimension: 256

            output = nl.ndarray((P, F), dtype=src_hbm.dtype, buffer=nl.shared_hbm)

            idx_sb = nl.load(idx_hbm)

            dst_sb = nl.ndarray((P, F), dtype=src_hbm.dtype, buffer=nl.sbuf)
            nisa.memset(dst=dst_sb, value=0)

            src_ap = src_hbm.ap(
                pattern=[[P, F], [1, P]],
                vector_offset=idx_sb,
                indirect_dim=0,
            )
            nisa.dma_transpose(dst=dst_sb, src=src_ap, axes=(1, 0))

            nisa.dma_copy(dst=output, src=dst_sb)
            return output

    **4D indirect transpose example with 2D indices**:

    .. code-block:: python

        @nki.jit
        def gather_transpose_4d_kernel(src_hbm, idx_hbm):
            '''4D gather-transpose with 2D indices [128, N].

            Pattern: [[d1*d2*d3, F], [d2*d3, d1], [d3, d2], [1, d3]]
            '''
            T, d1, d2, d3 = src_hbm.shape
            _, N = idx_hbm.shape
            F = 128 * N

            idx_sb = nl.load(idx_hbm)

            dst_sb = nl.ndarray((d3, d1, d2, F), dtype=src_hbm.dtype, buffer=nl.sbuf)
            nisa.memset(dst=dst_sb, value=0)

            src_ap = src_hbm.ap(
                pattern=[[d1 * d2 * d3, F], [d2 * d3, d1], [d3, d2], [1, d3]],
                vector_offset=idx_sb,
                indirect_dim=0,
            )

            nisa.dma_transpose(dst=dst_sb, src=src_ap, axes=(3, 1, 2, 0))

            output = nl.ndarray((d3, d1, d2, F), dtype=src_hbm.dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=dst_sb)

            return output

    :param dst: the destination of transpose, must be a tile in SBUF.
    :param src: the source of transpose, must be a tile in HBM or SBUF. ``src.dtype == dst.dtype``
    :param axes: transpose axes where the i-th axis of the transposed tile will correspond to the axes[i] of the source.
                 Supported axes are ``(1, 0)``, ``(2, 1, 0)``, and ``(3, 1, 2, 0)``.
    :param priority: (optional): DMA quality-of-service priority level 0-3 where lower is higher priority (NeuronCore-v4+ only)
    :param dge_mode: (optional) specify which Descriptor Generation Engine (DGE) mode to use for DMA descriptor generation: ``nki.isa.dge_mode.none`` (turn off DGE) or ``nki.isa.dge_mode.swdge`` (software DGE) or ``nki.isa.dge_mode.hwdge`` (hardware DGE)  or ``nki.isa.dge_mode.unknown`` (by default, let compiler select the best DGE mode). Hardware based DGE is only supported for NeuronCore-v3 or newer. See :doc:`Descriptor Generation Engine (DGE) Reference </nki/deep-dives/nki-dge>` and :ref:`Trainium2 arch guide <dge_arch>` for more information.
    :param oob_mode: (optional) Specifies how to handle runtime out-of-bounds (oob) array indices during indirect access operations. Valid modes are:

        - ``oob_mode.error``: (Default) Raises an error when encountering runtime out-of-bounds indices.

        - ``oob_mode.skip``: Silently skips any operations involving out-of-bounds indices. Only valid when ``src`` uses indirect indexing."""
    ...

def tensor_tensor(dst: NkiTensor, data1: NkiTensor, data2: NkiTensor, op, engine=engine.unknown, name=None):
    r"""Perform an element-wise operation of input two tiles using Vector Engine or GpSimd Engine.
    The two tiles must have the same partition axis size and the same number of elements per partition.

    The element-wise operator is specified using the ``op`` field. Valid choices for ``op``:

    1. Any supported *binary* operator that runs on the Vector Engine. (See :ref:`nki-aluop` for details.)
    2. ``nl.power``. (Which runs on the GpSimd engine.)

    For bitvec operators, the input/output data types must be integer types and Vector Engine treats
    all input elements as bit patterns without any data type casting. Bitvec operators run only on
    Vector Engine, so set ``engine`` to ``nki.isa.engine.vector`` or ``nki.isa.engine.unknown``.
    ``nki.isa.engine.gpsimd`` is deprecated for bitvec operators: the instruction runs on Vector
    Engine and NKI gives a ``DeprecationWarning``. A later release will reject it.
    For arithmetic operators, the behavior depends on the data types:

    - **Float types**: The engine casts input data types to float32 and performs the element-wise operation
      in float32 math. The float32 results are cast to ``dst.dtype`` at no additional performance cost.
    - **int32/uint32 types**: When all input/output tiles are int32 or uint32, the operation defaults to
      GpSimd Engine, which uses native integer arithmetic. This ensures exact results for all 32-bit integer
      values. You may override this by passing ``engine=nki.isa.engine.vector`` explicitly.

    See :ref:`nki-type-casting` for more information about type casting behavior.

    Since GpSimd Engine cannot access PSUM, the input/output tiles cannot be in PSUM if ``op`` is ``nl.power``.
    Similarly, the automatic GpSimd dispatch for int32/uint32 falls back to Vector Engine when any operand
    resides in PSUM. (See :ref:`arch_sec_neuron_core_engines` for details.)

    Otherwise, the output tile can be in either SBUF or PSUM.
    However, the two input tiles, ``data1`` and ``data2`` cannot both reside in PSUM.
    The three legal cases are:

    1. Both ``data1`` and ``data2`` are in SBUF.
    2. ``data1`` is in SBUF, while ``data2`` is in PSUM.
    3. ``data1`` is in PSUM, while ``data2`` is in SBUF.

    Note, if you need broadcasting capability in the free dimension for either input tile, you should consider
    using :doc:`nki.isa.tensor_scalar <nki.isa.tensor_scalar>` API instead,
    which has better performance than ``nki.isa.tensor_tensor`` in general.

    The ``data1``, ``data2``, and ``dst`` tiles can have at most three free
    dimensions (maximum rank 4, including the partition dimension).

    **Tensor indirection.**

    On NeuronCore-v4 and later, ``dst`` and ``data1`` support tensor indirection
    (gather/scatter) by passing a view created with ``.indirect(index)``. ``data2``
    does **not** support tensor indirection. When tensor indirection is used,
    pass ``engine=nki.isa.engine.vector``. Other engines, including the default
    ``nki.isa.engine.unknown``, are rejected.

    When tensor indirection is used and operands are manually allocated, these
    start at partition 0:

    - ``data1`` and ``data2`` in SBUF, and ``data1`` in PSUM when it uses
      ``.indirect()``;
    - the ``index`` of ``data1``, when ``data1`` uses ``.indirect()``;
    - the ``index`` of ``dst``, when ``dst`` uses ``.indirect()``. The exception
      is a ``data1`` in PSUM that does not use ``.indirect()``. Then the
      ``index`` of ``dst`` only has to start on a quadrant boundary (a multiple
      of 32).

    **Dynamic access patterns.**

    ``data1``, ``data2`` and ``dst`` may each carry a dynamic access pattern built
    with :meth:`nki.language.NkiTensor.ap`, whose ``stride`` and ``count`` slots hold
    a :class:`nki.isa.NkiScalar` read at runtime.

    The partition dimension (dim 0) is the exception, and both its ``stride`` and its
    ``count`` must be Python ``int`` values, so put the dynamic slots on a free
    dimension.

    :param dst: an output tile of the element-wise operation
    :param data1: lhs input operand of the element-wise operation
    :param data2: rhs input operand of the element-wise operation
    :param op: a binary math operator (see :ref:`nki-aluop` for supported operators)
    :param engine: (optional) the engine to use for the operation: `nki.isa.engine.vector`, `nki.isa.engine.gpsimd`
                   or `nki.isa.engine.unknown` (default, let compiler select best engine based on the input tile shape)."""
    ...

def tensor_scalar(dst: NkiTensor, data: NkiTensor, op0, operand0: float | NkiTensor, reverse0=False, op1=None, operand1: float | NkiTensor | None=None, reverse1=False, engine=engine.unknown, name=None):
    r"""Apply up to two math operators to the input ``data`` tile by broadcasting scalar/vector operands
    in the free dimension using Vector or Scalar or GpSimd Engine: ``(data <op0> operand0) <op1> operand1``.

    The input ``data`` tile can be an SBUF or PSUM tile. Both ``operand0`` and ``operand1`` can be
    SBUF or PSUM tiles of shape ``(data.shape[0], 1)``, i.e., vectors,
    or compile-time constant scalars.

    ``op1`` and ``operand1`` are optional, but must be ``None`` (default values) when unused.
    Note, performing one operator has the same performance cost as performing two operators in the instruction.

    When the operators are non-commutative (e.g., subtract), we can reverse ordering of the inputs for each operator through:

      - ``reverse0 = True``: ``tmp_res = operand0 <op0> data``
      - ``reverse1 = True``: ``operand1 <op1> tmp_res``

    The ``tensor_scalar`` instruction supports two types of operators: 1) bitvec
    operators (e.g., bitwise_and) and 2) arithmetic operators (e.g., add).
    See :ref:`nki-aluop` for the full list of supported operators.
    The two operators, ``op0`` and ``op1``, in a ``tensor_scalar`` instruction must be of the same type
    (both bitvec or both arithmetic).
    Bitvec operators run only on Vector Engine, so set ``engine`` to ``nki.isa.engine.vector`` or
    ``nki.isa.engine.unknown``. ``nki.isa.engine.scalar`` and ``nki.isa.engine.gpsimd`` are
    deprecated for bitvec operators: the instruction runs on Vector Engine and NKI gives a
    ``DeprecationWarning``. A later release will reject them.
    Bitvec operators treat elements as raw bit patterns,
    and require ``data`` and ``dst`` to have the same integer dtype.

    If arithmetic operators are used, the ``tensor_scalar`` instruction can run on Vector or Scalar or GpSimd Engine.
    However, each engine supports limited arithmetic operators (see :ref:`tbl-aluop`). The Scalar Engine on trn2 only
    supports some operator combinations:

      - ``op0=nl.multiply`` and ``op1=nl.add``
      - ``op0=nl.multiply`` and ``op1=None``
      - ``op0=nl.add`` and ``op1=None``

    The GpSimd Engine supports these arithmetic operators, depending on the NeuronCore version:

      - NeuronCore-v2+: ``nl.rsqrt``, only as ``op0`` with ``op1`` and ``operand1`` set to ``None``
      - NeuronCore-v3+: ``nl.add`` and ``nl.multiply``, as ``op0`` or ``op1``
      - NeuronCore-v4+: ``nl.subtract``, ``nl.maximum``, ``nl.minimum``, ``nl.equal``,
        ``nl.greater``, ``nl.greater_equal``, ``nl.less_equal`` and ``nl.less``, as ``op0`` or ``op1``

    ``nl.rsqrt`` is only supported on the GpSimd Engine.

    Also, arithmetic operators impose no restriction on the data types of input tensor ``data`` and output tensor ``dst``,
    but the operand0 and operand1 (if used) must be float32.
    The compute engine automatically casts ``data.dtype`` to float32
    and performs the operators in float32 math.
    The float32 computation results are cast to ``dst.dtype`` at no additional performance cost.
    See :ref:`nki-type-casting` for more information about type casting behavior.

    **Integer arithmetic for int32.**

    Float32 math cannot represent every int32 value above ``2**24`` in magnitude.
    When ``data`` and ``dst`` are int32 and the operands are integer scalars, these forms use
    32-bit integer math on the GpSimd Engine instead:

      - ``op0=nl.multiply`` and ``op1=nl.add``, or ``op0=nl.multiply`` and ``op1=None``,
        with ``engine`` set to ``nki.isa.engine.gpsimd`` or ``nki.isa.engine.unknown``
      - ``op0=nl.add`` and ``op1=None``, with ``engine=nki.isa.engine.gpsimd``. This form
        requires ``operand0`` in the int32 range, at most two free dimensions, and no
        tensor indirection. Otherwise, it uses float32 math.

    An explicit ``engine=nki.isa.engine.vector`` or ``engine=nki.isa.engine.scalar`` keeps
    float32 math.

    **Tensor indirection.**

    On NeuronCore-v4 and later, ``dst`` and ``data`` support tensor indirection
    (gather/scatter) by passing a view created with ``.indirect(index)``. ``operand0``
    and ``operand1`` do **not** support tensor indirection. When tensor indirection is
    used, pass ``engine=nki.isa.engine.vector``, ``engine=nki.isa.engine.scalar``, or
    ``engine=nki.isa.engine.gpsimd``. Tensor indirection is **not** supported when
    the op matches the int32/uint32 address-arithmetic pattern.

    When operands are manually allocated, their base partitions must satisfy:

    - the ``index`` of every ``.indirect()`` view starts on a quadrant boundary
      (a multiple of 32);
    - if ``data`` uses ``.indirect()``, ``data`` starts on the same partition as
      its ``index``;
    - if ``dst`` uses ``.indirect()`` and ``data`` is in SBUF, ``dst``'s ``index``
      starts on the same partition as ``data``;
    - if ``dst`` uses ``.indirect()`` and ``data`` is in PSUM and uses
      ``.indirect()``, ``dst``'s ``index`` starts on the same partition as
      ``data``'s ``index``.

    In addition, on the Scalar engine a scattered ``dst`` cannot be in PSUM.

    The ``data`` and ``dst`` tiles can normally have at most three free dimensions
    (maximum rank 4, including the partition dimension). The specialized int32/uint32
    address-arithmetic patterns have a lower limit of two free dimensions (maximum rank 3).

    **Dynamic access patterns.**

    ``data`` and ``dst`` may each carry a dynamic access pattern built with
    :meth:`nki.language.NkiTensor.ap`, whose ``stride`` and ``count`` slots hold a
    :class:`nki.isa.NkiScalar` read at runtime.

    The partition dimension (dim 0) is the exception, and both its ``stride`` and its
    ``count`` must be Python ``int`` values, so put the dynamic slots on a free
    dimension. A tile ``operand0`` or ``operand1`` does not support a dynamic access
    pattern.

    :param dst: an output tile of ``(data <op0> operand0) <op1> operand1`` computation
    :param data: the input tile
    :param op0: the first math operator used with operand0 (see :ref:`nki-aluop` for supported operators).
    :param operand0: a scalar constant or a tile of shape ``(data.shape[0], 1)``, where data.shape[0]
                    is the partition axis size of the input ``data`` tile.
                    Must be ``None`` or ``0`` when ``op0`` is a unary operator (e.g., ``nl.abs``).
    :param reverse0: reverse ordering of inputs to ``op0``; if false, ``operand0`` is the rhs of ``op0``;
                     if true, ``operand0`` is the lhs of ``op0``
    :param op1: the second math operator used with operand1 (see :ref:`nki-aluop` for supported operators);
                this operator is optional
    :param operand1: a scalar constant or a tile of shape ``(data.shape[0], 1)``, where data.shape[0]
                    is the partition axis size of the input ``data`` tile
    :param reverse1: reverse ordering of inputs to ``op1``; if false, ``operand1`` is the rhs of ``op1``;
                     if true, ``operand1`` is the lhs of ``op1``
    :param engine: (optional) the engine to use for the operation: `nki.isa.engine.vector`, `nki.isa.engine.scalar`,
                   `nki.isa.engine.gpsimd` (supports the subset of arithmetic operators listed above) or
                   `nki.isa.engine.unknown` (default, let compiler select best engine based on the input tile shape)."""
    ...

def tensor_reduce(dst: NkiTensor, op, data: NkiTensor, axis, negate=False, keepdims=False, name=None, *, engine=engine.unknown):
    r"""Apply a reduction operation to the free axes of an input ``data`` tile.

    The reduction operator is specified in the ``op`` input field
    (see :ref:`nki-aluop` for a list of supported reduction operators).
    ``nisa.tensor_reduce`` supports two types of reduction operators: 1) bitvec operators (e.g., bitwise_and, bitwise_or)
    and 2) arithmetic operators (e.g., add, subtract, multiply).

    The reduction axes are specified in the ``axis`` field as an int or list of ints indicating
    which dimensions to reduce. The reduction axes must be the last contiguous free dimension(s)
    of the tile, ending at the final dimension. Axis 0 (partition axis) cannot be reduced.

    For example, given a 4D tile ``(P, D1, D2, D3)``:

    - ``axis=(3,)`` reduces only ``D3``
    - ``axis=(2, 3)`` reduces ``D2`` and ``D3``
    - ``axis=(1, 2, 3)`` reduces ``D1``, ``D2``, and ``D3``

    On Vector Engine, when the reduction ``op`` is an arithmetic operator, the
    instruction can also multiply the output reduction results by ``-1.0``
    before writing into the output tile, at no additional performance cost.
    This behavior is controlled by the ``negate`` input field.

    **Memory types.**

    Both the input ``data`` and ``dst`` tiles can be in SBUF or PSUM on Vector
    Engine. GpSimd requires both tiles in SBUF.

    **Data types.**

    For bitvec operators, the input/output data types must be integer types and Vector Engine treats
    all input elements as bit patterns without any data type casting. On Vector Engine, for arithmetic operators,
    the input/output data types can be any supported NKI data types, but the engine automatically casts
    input data types to float32
    and performs the reduction operation in float32 math. The float32 reduction results are cast to the
    data type of ``dst``.
    See :ref:`nki-type-casting` for more information about type casting behavior.

    On NeuronCore-v3/v4, ``engine=nki.isa.engine.gpsimd`` supports ``nl.add``,
    ``nl.multiply``, ``nl.minimum``, ``nl.maximum``, ``nl.abs_min``, and
    ``nl.abs_max`` with matching ``int32`` or matching ``uint32`` input/output
    tiles in SBUF. GpSimd does not support ``negate``, tensor indirection, or
    scalar/vector offset indirection for this instruction.

    GpSimd performs these reductions without converting the inputs to float32:

    - ``add`` and ``multiply`` are exact modulo ``2**32``. Overflow wraps, and
      the result is interpreted in the input/output dtype.
    - ``minimum`` and ``maximum`` use signed ordering for ``int32`` and
      unsigned ordering for ``uint32``.
    - For ``int32``, ``abs_min`` and ``abs_max`` compare signed int32
      absolute-value keys, where the key wraps on overflow. They return the
      original signed input value, not its magnitude.
      In particular, ``key(-2**31) = -2**31``; all other keys are
      ``abs(x)``. The accumulator starts with the first real input, and equal
      keys retain the first original value in reduction order. Thus, for
      ``[-2**31, 1]``, ``abs_min`` returns ``-2**31`` and ``abs_max`` returns
      ``1``. Both operations return ``-7`` for ``[-7, 7]`` and preserve a
      singleton input unchanged.
    - For ``uint32`` on GpSimd, ``abs_min`` and ``abs_max`` are aliases of
      ``minimum`` and ``maximum``, respectively.

    Neither engine supports ``int64`` or ``uint64`` input/output tiles for
    ``tensor_reduce``.

    **Engine selection.**

    Omitting ``engine`` is equivalent to ``engine=nki.isa.engine.unknown``.
    The public API resolves automatic selection before dispatching to a
    compiler or simulator backend. On NeuronCore-v3/v4, eligible ``int32``
    calls for all six operations above, and eligible ``uint32`` calls for
    ``add``, ``multiply``, ``minimum``, and ``maximum``, select GpSimd.
    Eligibility requires matching input/output dtypes, both tiles in SBUF,
    ``negate=False``, and no tensor or scalar/vector offset indirection.
    Other automatic calls use Vector Engine, subject to its existing
    operator, dtype, buffer, and addressing restrictions.

    Automatic ``uint32`` ``abs_min`` and ``abs_max`` remain on Vector Engine
    with float32 arithmetic. The unsigned aliases are applied only after
    GpSimd has been selected; request ``engine=nki.isa.engine.gpsimd`` for
    exact unsigned extrema. Vector ``abs_min`` and ``abs_max`` require
    NeuronCore-v4 or later; explicit Vector and automatic unsigned-absolute
    calls are rejected on earlier targets. Vector ``add``, ``multiply``,
    ``minimum``, and ``maximum`` remain available on NeuronCore-v2/v3/v4.
    Explicit ``engine=nki.isa.engine.vector`` retains Vector's float32
    arithmetic even for matching ``int32`` or ``uint32`` tiles.

    **Layout.**

    ``nisa.tensor_reduce`` only supports free axes reduction. Therefore, the partition dimension of the input
    ``data`` is considered the parallel compute dimension. To perform a partition axis reduction, we can either:

    1. invoke a ``nisa.nc_transpose`` instruction on the input tile and then this ``nisa.tensor_reduce``
       on the transposed tile, or
    2. invoke ``nisa.nc_matmul`` instructions to multiply a ``nl.ones([128, 1], dtype=data.dtype)`` tile as a stationary
       tensor with the input tile as a moving tensor. See more discussion on Tensor Engine alternative usage in
       `Trainium architecture guide <https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/arch/trainium2_arch.html>`_.

    **Tile size.**

    The partition dimension size of input ``data`` and output ``dst`` tiles must be the same and must not exceed 128.
    The number of elements per partition of ``data`` must not
    exceed the physical size of each SBUF partition. Both ``data`` and ``dst`` can have at most four
    free dimensions (maximum rank 5, including the partition dimension). The number of elements per
    partition in ``dst`` must be consistent with the ``axis`` field. For example, if ``axis`` indicates all free dimensions of ``data`` are reduced,
    the number of elements per partition in ``dst`` must be 1.

    **Tensor indirection.**

    On NeuronCore-v4 and later, both ``dst`` and ``data`` support tensor indirection
    (gather/scatter) by passing a view created with ``.indirect(index)``. Runs on the
    Vector engine.

    When operands are manually allocated, their base partitions must satisfy:

    - the ``index`` of every ``.indirect()`` view starts on a quadrant boundary
      (a multiple of 32);
    - if ``data`` uses ``.indirect()``, ``data`` starts on the same partition as
      its ``index``;
    - if ``dst`` uses ``.indirect()`` and ``data`` is in SBUF, ``dst``'s ``index``
      starts on the same partition as ``data``;
    - if ``dst`` uses ``.indirect()`` and ``data`` is in PSUM and uses
      ``.indirect()``, ``dst``'s ``index`` starts on the same partition as
      ``data``'s ``index``.

    **Dynamic access patterns.**

    ``data`` and ``dst`` may each carry a dynamic access pattern built with
    :meth:`nki.language.NkiTensor.ap`, whose ``stride`` and ``count`` slots hold a
    :class:`nki.isa.NkiScalar` read at runtime.

    The partition dimension (dim 0) is the exception, and both its ``stride`` and its
    ``count`` must be Python ``int`` values, so put the dynamic slots on a free
    dimension.

    :param dst: output tile of the reduction result
    :param op: the reduction operator (see :ref:`nki-aluop` for supported reduction operators)
    :param data: the input tile to be reduced
    :param axis: int or tuple/list of ints. The axis (or axes) along which to reduce;
                 must be the last contiguous free dimension(s) ending at the final dim.
                 For example, for a 4D tile ``(P, D1, D2, D3)``: valid values are
                 ``(3,)``, ``(2, 3)``, or ``(1, 2, 3)``. Axis 0 (partition dim) cannot be reduced.
    :param negate: if True, reduction result is multiplied by ``-1.0``;
                   only applicable to arithmetic operators on Vector Engine.
                   Must be False on GpSimd.
    :param keepdims: If this is set to True, the axes which are reduced are left in the result as dimensions with size one.
                     With this option, the result will broadcast correctly against the input array.
    :param name: optional instruction name
    :param engine: keyword-only engine selection. ``unknown`` preserves automatic
                   selection; ``vector`` selects Vector Engine; ``gpsimd`` supports
                   the matching int32/uint32 reductions described above."""
    ...

def tensor_partition_reduce(dst: NkiTensor, op, data: NkiTensor, name=None):
    r"""Apply a reduction operation across partitions of an input ``data`` tile using GpSimd Engine.

    The ``data`` and ``dst`` tiles can have at most four free dimensions (maximum
    rank 5, including the partition dimension).

    :param dst: output tile with reduced result
    :param op: the reduction operator (add, mean, max, bitwise_or, bitwise_and,
        bitwise_xor)
    :param data: the input tile to be reduced"""
    ...

def tensor_scalar_cumulative(dst: NkiTensor, src: NkiTensor, op0, op1, imm0: float | NkiTensor, imm1: float | NkiTensor | None=None, reduce_cmd=reduce_cmd.reset_reduce, name=None):
    r"""Perform tensor-scalar arithmetic operation with cumulative reduction using Vector Engine.

    The operation applies a scalar operation to each tensor element, then performs a cumulative
    reduction, storing the cumulative results in the destination tensor.

    The operation can be expressed in pseudocode as:

    .. code-block:: python

        if reduce_cmd == reset_reduce:
            if op1 == add or op1 == subtract:
                reg = 0
            elif op1 == mult:
                reg = 1
            elif op1 == max:
                reg = -inf
            elif op1 == min:
                reg = +inf
        elif reduce_cmd == reduce:
            reg = reg
        elif reduce_cmd == load_reduce:
            reg = imm1

        for i in len(in_tensor):
            if not reverse0:
                reg = op1(op0(in_tensor[i], imm0), reg)
                out_tensor[i] = reg
            else:
                reg = op1(op0(imm0, in_tensor[i]), reg)
                out_tensor[i] = reg

    **Operation constraints:**

    - Scalar operation (``op0``) must be an arithmetic op (e.g., add, mult, max)
    - Reduction operation (``op1``) is limited to add, subtract, mult, max, min
    - Input / output dtypes are restricted to BF16, FP16, FP32, FP8, UINT8, UINT16, INT8, INT16
        - INT32/UINT32 are not supported as input/output dtypes (ISA limitation)
    - ``src`` and ``dst`` can have at most three free dimensions (maximum rank 4,
      including the partition dimension)
    - ``src`` and ``dst`` must have the same partition dimension size and the same
      number of elements per partition

    **Accumulator behavior:**

    The Vector Engine maintains internal accumulator registers controlled via ``reduce_cmd``:

    - ``reset_reduce``: Reset accumulator based on reduction operation type
    - ``load_reduce``: Initialize accumulator with ``imm1`` value
    - ``reduce``: Continue with existing accumulator value

    .. note::
      The accumulator registers are shared across Vector Engine accumulation instructions including
      :func:`~nki.isa.exponential`,
      :func:`~nki.isa.range_select`,
      :func:`~nki.isa.scalar_tensor_tensor`,
      :func:`~nki.isa.select_reduce`,
      :func:`~nki.isa.tensor_scalar_cumulative`, and
      :func:`~nki.isa.tensor_scalar_reduce`.

    **Tensor indirection.**

    On NeuronCore-v4 and later, ``dst`` and ``src`` support tensor indirection
    (gather/scatter) by passing a view created with ``.indirect(index)``. ``imm0`` and
    ``imm1`` do **not** support tensor indirection. Runs on the Vector engine.

    When operands are manually allocated, their base partitions must satisfy:

    - the ``index`` of every ``.indirect()`` view starts on a quadrant boundary
      (a multiple of 32);
    - if ``src`` uses ``.indirect()``, ``src`` starts on the same partition as
      its ``index``;
    - if ``dst`` uses ``.indirect()`` and ``src`` is in SBUF, ``dst``'s ``index``
      starts on the same partition as ``src``;
    - if ``dst`` uses ``.indirect()`` and ``src`` is in PSUM and uses
      ``.indirect()``, ``dst``'s ``index`` starts on the same partition as
      ``src``'s ``index``.

    **Dynamic access patterns.**

    ``src`` and ``dst`` may each carry a dynamic access pattern built with
    :meth:`nki.language.NkiTensor.ap`, whose ``stride`` and ``count`` slots hold a
    :class:`nki.isa.NkiScalar` read at runtime. A tile ``imm0`` or ``imm1`` must be
    static, with no register-bound ``stride`` or ``count``.

    The partition dimension (dim 0) is the exception, and both its ``stride`` and its
    ``count`` must be Python ``int`` values, so put the dynamic slots on a free
    dimension.

    :param dst: The destination tensor to write cumulative results to
    :param src: The source tensor to process
    :param op0: Scalar arithmetic operation to apply to each element
    :param op1: Cumulative arithmetic operation for cumulative computation
    :param imm0: Scalar or vector value for tensor-scalar operation. Must be FP32 datatype
    :param imm1: (optional) Initial scalar or vector value for the accumulator when ``load_reduce``
                            is specified as the ``reduce_cmd``. Must be FP32 datatype
    :param reduce_cmd: (optional) Control accumulator behavior using ``nisa.reduce_cmd`` values,
                                defaults to ``reset_reduce``"""
    ...

def activation(dst: NkiTensor, op, data: NkiTensor, bias: float | NkiTensor | None=None, scale: float | NkiTensor=1.0, reduce_op=None, reduce_res: NkiTensor | None=None, reduce_cmd=reduce_cmd.idle, engine: engine=engine.scalar, name=None):
    r"""Apply an activation function on every element of the input tile using Scalar Engine
    or GpSIMD Engine (on NeuronCore-v3+),
    with an optional scale/bias operation before the activation and an optional reduction
    operation after the activation in the same instruction (on Scalar Engine).

    The activation function is specified in the ``op`` input field (see :ref:`nki-act-func` for a list of
    supported activation functions and their valid input ranges).

    ``nisa.activation`` can optionally multiply the input ``data`` by a scalar or vector ``scale``
    and then add another vector ``bias`` before the activation function is applied.

    ``op=nl.is_finite`` is supported on the Scalar Engine on NeuronCore-v2 and
    newer. It requires constant ``scale=1`` and ``bias=0`` (or their defaults);
    tensor-valued scale and bias are not supported.

    **Accumulator behavior:**

    Accumulator is only available on the Scalar engine.

    After the activation function
    is applied, Scalar Engine can also reduce along the free dimensions of the activated data per lane, using
    ``reduce_op`` operation. ``reduce_op`` must be ``nl.add``: the Scalar Engine reduction registers can only
    sum the activated data. To reduce with ``nl.max``/``nl.min`` instead, either reduce the activation output
    with a separate :doc:`nisa.tensor_reduce <nki.isa.tensor_reduce>`, or use
    :doc:`nisa.activate2 <nki.isa.activate2>` on NeuronCore-v4 and later, whose fused reduction op is
    configurable.

    The reduction result is then either stored into or reduced on top of a set of internal engine registers
    called ``reduce_regs`` (one 32-bit register per compute lane, 128 registers in total), controlled by the
    ``reduce_cmd`` field:

    - ``nisa.reduce_cmd.reset``: Reset ``reduce_regs`` to zero only.
    - ``nisa.reduce_cmd.idle``: Do not modify ``reduce_regs``.
    - ``nisa.reduce_cmd.reduce``: Reduce activated data over existing values in ``reduce_regs``.
    - ``nisa.reduce_cmd.reset_reduce``: Reset ``reduce_regs`` to zero and then store the reduction result
      of the activated data.

    ``nisa.activation`` can also emit another instruction to read out ``reduce_regs`` by
    passing an SBUF/PSUM tile in the ``reduce_res`` arguments.
    The ``reduce_regs`` state can persist across multiple ``nisa.activation`` instructions without the need to
    be evicted back to SBUF/PSUM (``reduce_res`` tile).

    The following is the pseudo code for ``nisa.activation``:

    .. code-block:: python

        output = op(data * scale + bias)

        if reduce_cmd == nisa.reduce_cmd.reset or reduce_cmd == nisa.reduce_cmd.reset_reduce:
            reduce_regs = 0

        if reduce_cmd == nisa.reduce_cmd.reduce or reduce_cmd == nisa.reduce_cmd.reset_reduce:
            reduce_regs += sum(output, axis=<FreeAxis>)

        if reduce_res:
            reduce_res = reduce_regs

    All these optional operations incur no further performance penalty compared to only applying the activation function,
    except reading out ``reduce_regs`` into ``reduce_res`` will have a small overhead due to an extra instruction.

    **Memory types.**

    On Scalar Engine, the input ``data`` tile can be an SBUF or PSUM tile. Similarly, the instruction
    can write the output ``dst`` tile into either SBUF or PSUM.

    On the GpSIMD engine, both ``data`` and ``dst`` must be in SBUF; the GpSIMD engine cannot access PSUM.

    **Data types.**

    Both input ``data`` and output ``dst`` tiles can be in any valid NKI data type
    (see :ref:`nki-dtype` for more information).
    The Scalar Engine always performs the math operations in float32 precision.
    Therefore, the engine automatically casts the input ``data`` tile to float32 before
    performing multiply/add/activate specified in the activation instruction.
    The engine is also capable of casting the float32 math results into another
    output data type in ``dst`` at no additional performance cost.
    See :ref:`nki-type-casting` for more information about type casting behavior.
    The ``scale`` parameter must
    have a float32 data type, while the ``bias`` parameter can be any supported dtype except tfloat32.

    **Layout.**

    The ``scale`` can either be a compile-time constant scalar or a
    ``[N, 1]`` vector from SBUF/PSUM. ``N`` must be the same as the partition dimension size of ``data``.
    In NeuronCore-v2, the ``bias`` must be a ``[N, 1]`` vector, but starting NeuronCore-v3, ``bias`` can either be
    a compile-time constant scalar or a ``[N, 1]`` vector similar to ``scale``.

    When the ``scale`` (or similarly, ``bias``) is a scalar, the scalar
    is broadcasted to all the elements in the input ``data`` tile to perform the computation.
    When the ``scale`` (or ``bias``) is a vector, the ``scale`` (or ``bias``) value in each partition is broadcast
    along the free dimension of the ``data`` tile.

    **Tile size.**

    The partition dimension size of input ``data`` and output ``dst`` tiles must be the same and must not exceed 128.
    The number of elements per partition of ``data`` and ``dst`` tiles must be the same and must not
    exceed the physical size of each SBUF partition. Both tiles can have at most three free
    dimensions (maximum rank 4, including the partition dimension).

    **Tensor indirection.**

    On NeuronCore-v4 and later, ``dst`` and ``data`` support tensor indirection
    (gather/scatter) by passing a view created with ``.indirect(index)``. ``bias``,
    ``scale``, and ``reduce_res`` do **not** support tensor indirection.

    When operands are manually allocated, their base partitions must satisfy:

    - the ``index`` of every ``.indirect()`` view starts on a quadrant boundary
      (a multiple of 32);
    - if ``data`` uses ``.indirect()``, ``data`` starts on the same partition as
      its ``index``;
    - if ``dst`` uses ``.indirect()`` and ``data`` is in SBUF, ``dst``'s ``index``
      starts on the same partition as ``data``;
    - if ``dst`` uses ``.indirect()`` and ``data`` is in PSUM and uses
      ``.indirect()``, ``dst``'s ``index`` starts on the same partition as
      ``data``'s ``index``.

    In addition, on the Scalar engine a scattered ``dst`` cannot be in PSUM.

    .. note::
        ``sin``, ``arctan``, ``log``, ``sqrt``, ``rsqrt``, and ``reciprocal``
        have limited valid input ranges. See :ref:`nki-act-func` for their
        ranges and out-of-range behavior.

    **Dynamic access patterns.**

    ``data`` and ``dst`` may each carry a dynamic access pattern built with
    :meth:`nki.language.NkiTensor.ap`, whose ``stride`` and ``count`` slots hold a
    :class:`nki.isa.NkiScalar` read at runtime.

    The partition dimension (dim 0) is the exception, and both its ``stride`` and its
    ``count`` must be Python ``int`` values, so put the dynamic slots on a free
    dimension. ``bias``, ``scale`` and ``reduce_res`` do not support a dynamic access
    pattern.

    :param dst: the activation output
    :param op: an activation function (see :ref:`nki-act-func` for supported functions).
    :param data: the input tile; layout: (partition axis <= 128, free axis)
    :param scale: a scalar or a vector for multiplication
    :param bias: a scalar (NeuronCore-v3 or newer) or a vector for addition
    :param reduce_op: the reduce operation to perform on the free dimension of the activated data.
        Must be ``nl.add``.
    :param reduce_res: a tile of shape ``(data.shape[0], 1)`` to hold the final state of
        ``reduce_regs``; one element per partition, of dtype float32, float16, bfloat16
        or tfloat32.

        Pass ``None`` to keep the reduction result in the Scalar Engine's internal
        accumulator without writing it out. This is useful when chaining multiple
        calls that reduce into the same accumulator — only the final call needs to
        pass a tile to retrieve the accumulated result.
    :param reduce_cmd: an enum member from ``nisa.reduce_cmd`` to control the state of ``reduce_regs``.
    :param engine: the engine to execute on. Supported engines: ``nki.isa.engine.scalar``
        (default), ``nki.isa.engine.gpsimd`` (NeuronCore-v3+ limited activation functions only).
        ``nki.isa.engine.unknown`` is not supported."""
    ...

def activation_reduce(dst: NkiTensor, op, data: NkiTensor, reduce_op, reduce_res: NkiTensor, bias: float | NkiTensor | None=None, scale: float | NkiTensor=1.0, name=None):
    r"""Perform the same computation as ``nisa.activation`` and also a reduction along the free dimension of the
    ``nisa.activation`` result using Scalar Engine. The results for the reduction is stored
    in the reduce_res.

    This API is equivalent to calling ``nisa.activation`` with
    ``reduce_cmd=nisa.reduce_cmd.reset_reduce`` and passing in reduce_res. This API is kept for
    backward compatibility, we recommend using ``nisa.activation`` moving forward.

    Refer to :doc:`nisa.activation <nki.isa.activation>` for semantics of ``op/data/bias/scale``.

    In addition to :doc:`nisa.activation <nki.isa.activation>` computation, this API also performs a reduction
    along the free dimension(s) of the :doc:`nisa.activation <nki.isa.activation>` result, at a small additional
    performance cost. The reduction result is written into ``reduce_res``, which must be a
    SBUF/PSUM tile with the same partition axis size as the input tile ``data`` and one element per partition.
    The ``reduce_op`` must be ``nl.add``: the Scalar Engine reduction registers can only sum the activated
    data (see :doc:`nisa.activation <nki.isa.activation>` for ``nl.max``/``nl.min`` alternatives).

    There are 128 registers on the scalar engine for storing reduction results, corresponding
    to the 128 partitions of the input. These registers are shared between ``activation`` and ``activation_accu`` calls.
    This instruction first resets those
    registers to zero, performs the reduction on the value after activation function is applied,
    stores the results into the registers,
    then reads out the reduction results from the register, eventually store them into ``reduce_res``.

    Note that ``nisa.activation`` can also change the state of the register. It's user's
    responsibility to ensure correct ordering. It's the best practice to not mixing
    the use of ``activation_reduce`` and ``activation``.

    Reduction axis is not configurable in this API. If the input tile has multiple free axis, the API will
    reduce across all of them. The ``data`` and ``dst`` tiles can have at most three free dimensions
    (maximum rank 4, including the partition dimension).

    Mathematically, this API performs the following computation:

    .. code-block:: python

        output = op(data * scale + bias)
        reduce_res = reduce_op(output, axis=<FreeAxis>)

    **Tensor indirection.**

    On NeuronCore-v4 and later, ``dst`` and ``data`` support tensor indirection
    (gather/scatter) by passing a view created with ``.indirect(index)``. ``bias``,
    ``scale``, and ``reduce_res`` do **not** support tensor indirection.

    When operands are manually allocated, their base partitions must satisfy:

    - the ``index`` of every ``.indirect()`` view starts on a quadrant boundary
      (a multiple of 32);
    - if ``data`` uses ``.indirect()``, ``data`` starts on the same partition as
      its ``index``;
    - if ``dst`` uses ``.indirect()`` and ``data`` is in SBUF, ``dst``'s ``index``
      starts on the same partition as ``data``;
    - if ``dst`` uses ``.indirect()`` and ``data`` is in PSUM and uses
      ``.indirect()``, ``dst``'s ``index`` starts on the same partition as
      ``data``'s ``index``.

    In addition, on the Scalar engine a scattered ``dst`` cannot be in PSUM.

    .. note::
        ``sin``, ``arctan``, ``log``, ``sqrt``, ``rsqrt``, and ``reciprocal``
        have limited valid input ranges. See :ref:`nki-act-func` for their
        ranges and out-of-range behavior.

    **Dynamic access patterns.**

    ``data`` and ``dst`` may each carry a dynamic access pattern built with
    :meth:`nki.language.NkiTensor.ap`, whose ``stride`` and ``count`` slots hold a
    :class:`nki.isa.NkiScalar` read at runtime.

    The partition dimension (dim 0) is the exception, and both its ``stride`` and its
    ``count`` must be Python ``int`` values, so put the dynamic slots on a free
    dimension. ``scale``, ``bias`` and ``reduce_res`` do not support a dynamic access
    pattern.

    :param dst: output tile of the activation instruction; layout: same as input ``data`` tile
    :param op: an activation function (see :ref:`nki-act-func` for supported functions).
    :param data: the input tile; layout: (partition axis <= 128, free axis)
    :param reduce_op: the reduce operation to perform on the free dimension of the activation result.
        Must be ``nl.add``.
    :param reduce_res: a tile of shape ``(data.shape[0], 1)``, where data.shape[0]
                    is the partition axis size of the input ``data`` tile, of dtype
                    float32, float16, bfloat16 or tfloat32. The result of
                    ``sum(ReductionResult)`` is written into the tensor.

                    Pass ``None`` to keep the reduction result in the Scalar Engine's internal
                    accumulator without writing it out. This is useful when chaining multiple
                    calls that reduce into the same accumulator — only the final call needs to
                    pass a tile to retrieve the accumulated result.
    :param bias: a vector with the same partition axis size as ``data``
                 for broadcast add (after broadcast multiply with ``scale``)
    :param scale: a scalar or a vector with the same partition axis size as ``data``
                  for broadcast multiply"""
    ...

def activate2(dst: NkiTensor, op, data: NkiTensor, imm0: float | NkiTensor, imm1: float | NkiTensor, op0, op1, relu_param: float | NkiTensor=0.0, reverse0=False, reverse1=False, reduce_op=None, reduce_res: NkiTensor | None=None, reduce_cmd=reduce_cmd.idle, engine: engine=engine.scalar, name=None):
    r"""Perform tensor activation with configurable tensor-scalar operations and optional reduction
    using Scalar Engine or GpSIMD Engine (on NeuronCore-v4+).

    .. note::
        Available only on NeuronCore-v4 and newer.

    This instruction provides a three-stage pipeline per partition:

    1. Tensor-scalar operations: ``(data op0 imm0) op1 imm1``
    2. Activation function application via ``op``
    3. Optional internal reduction controlled by ``reduce_op`` and ``reduce_cmd`` (Scalar engine only)

    The tensor-scalar stage supports six ``(op0, op1)`` combinations:

    - ``(nl.multiply, nl.add)`` — scale and bias
    - ``(nl.multiply, nl.subtract)`` — scale and negative bias
    - ``(nl.multiply, nl.bypass)`` — scale only
    - ``(nl.add, nl.bypass)`` — bias only
    - ``(nl.subtract, nl.bypass)`` — subtract only
    - ``(nl.bypass, nl.bypass)`` — no tensor-scalar operation

    When ``reverse0=True``, the first operation computes ``imm0 <op0> data`` instead of
    ``data <op0> imm0``. Similarly, ``reverse1=True`` computes ``imm1 <op1> result``.

    The Scalar Engine always performs math in float32 precision, automatically casting
    input data to float32 before computation and casting results to the output dtype
    at no additional performance cost.
    See :ref:`nki-type-casting` for more information about type casting behavior.

    With ``op=nl.is_finite``, the Scalar Engine classifies the FP32 result of
    ``op0``/``op1`` preprocessing. The identity-coefficient restriction of
    :doc:`nisa.activation <nki.isa.activation>` does not apply. Set
    ``op0=nl.bypass`` and ``op1=nl.bypass`` to classify the original input.

    **Constraints**

    - Supported engines: Scalar (default) or GpSIMD (on NeuronCore-v4+).
    - ``data`` and ``dst`` must be in SBUF (Scalar or GpSIMD) or PSUM (Scalar engine only).
    - ``data`` and ``dst`` must have the same partition dimension size (at most 128).
    - ``data`` and ``dst`` must have the same number of elements in the free dimensions.
    - ``data`` and ``dst`` can have at most two free dimensions (maximum rank 3,
      including the partition dimension).
    - All immediates (``imm0``, ``imm1``, ``relu_param``) must have the same dtype when they are tensors.
    - ``op1`` requires ``op0`` to be set.
    - ``reverse0`` requires ``op0`` to be set; ``reverse1`` requires ``op1`` to be set.

    **Tensor indirection.**

    ``dst`` and ``data`` support tensor indirection (gather/scatter) by passing a view
    created with ``.indirect(index)``. ``imm0``, ``imm1``, ``relu_param``, and
    ``reduce_res`` do **not** support tensor indirection.

    Tensor indirection is only supported on the Scalar engine on ``activate2``.

    When operands are manually allocated, their base partitions must satisfy:

    - the ``index`` of every ``.indirect()`` view starts on a quadrant boundary
      (a multiple of 32);
    - if ``data`` uses ``.indirect()``, ``data`` starts on the same partition as
      its ``index``;
    - if ``dst`` uses ``.indirect()`` and ``data`` is in SBUF, ``dst``'s ``index``
      starts on the same partition as ``data``;
    - if ``dst`` uses ``.indirect()`` and ``data`` is in PSUM and uses
      ``.indirect()``, ``dst``'s ``index`` starts on the same partition as
      ``data``'s ``index``.

    In addition, on the Scalar engine a scattered ``dst`` cannot be in PSUM.

    .. note::
        ``sin``, ``arctan``, ``log``, ``sqrt``, ``rsqrt``, and ``reciprocal``
        have limited valid input ranges. See :ref:`nki-act-func` for their
        ranges and out-of-range behavior.

    **Dynamic access patterns.**

    ``data`` and ``dst`` may each carry a dynamic access pattern built with
    :meth:`nki.language.NkiTensor.ap`, whose ``stride`` and ``count`` slots hold a
    :class:`nki.isa.NkiScalar` read at runtime. ``imm0``, ``imm1``, ``relu_param``
    and ``reduce_res`` must be static. The partition dimension (dim 0) is also an
    exception: both its ``stride`` and its ``count`` must be Python ``int`` values,
    so put the dynamic slots on a free dimension.

    :param dst: the activation output tile. Supported buffers: SBUF, PSUM
        (SBUF only on GpSIMD).
    :param op: an activation function (see :ref:`nki-act-func` for supported functions).
    :param data: the input tile; layout: (partition axis <= 128, free axis).
        Supported buffers: SBUF, PSUM (SBUF only on GpSIMD).
    :param imm0: scalar or ``[N, 1]`` vector value for the first tensor-scalar operation.
        ``N`` must match the partition dimension size of ``data``.
    :param imm1: scalar or ``[N, 1]`` vector value for the second tensor-scalar operation.
        ``N`` must match the partition dimension size of ``data``.
    :param op0: first ALU operation in tensor-scalar pipeline. Must be an arithmetic operator
        (e.g., ``nl.multiply``, ``nl.add``, ``nl.subtract``) or ``nl.bypass`` for no operation.
    :param op1: second ALU operation in tensor-scalar pipeline. Must be an arithmetic operator
        (e.g., ``nl.add``, ``nl.subtract``) or ``nl.bypass`` for no operation.
    :param relu_param: scalar or vector parameter for parameterized activation functions (e.g., PReLU).
        Defaults to ``0.0``.
    :param reverse0: reverse operand order for ``op0``. When ``True``, computes
        ``imm0 <op0> data`` instead of ``data <op0> imm0``. Requires ``op0`` to be set.
    :param reverse1: reverse operand order for ``op1``. When ``True``, computes
        ``imm1 <op1> result`` instead of ``result <op1> imm1``. Requires ``op1`` to be set.
    :param reduce_op: the reduce operation to perform on the free dimension of the activated data.
        Supported: ``nl.add``, ``nl.maximum``, ``nl.minimum``, ``nl.abs_max``, ``nl.abs_min``.
    :param reduce_res: a tile of shape ``(data.shape[0], 1)`` to hold the final state of the
        reduction registers. Supported buffers: SBUF, PSUM.

        Pass ``None`` to keep the reduction result in the Scalar Engine's internal
        accumulator without writing it out. This is useful when chaining multiple
        calls that reduce into the same accumulator — only the final call needs to
        pass a tile to retrieve the accumulated result.
    :param reduce_cmd: an enum member from ``nisa.reduce_cmd`` to control the state of the
        reduction registers.
    :param engine: the engine to execute on. Supported engines: ``nki.isa.engine.scalar``
        (default), ``nki.isa.engine.gpsimd`` (NeuronCore-v4+ limited activation functions only).
        ``nki.isa.engine.unknown`` is not supported.

    **Accumulator behavior:**

    Accumulator is only available on the Scalar engine.

    The Scalar Engine maintains internal accumulator registers (one FP32 value per lane, 128 total)
    that can be controlled via the ``reduce_cmd`` parameter:

    - ``reduce_cmd.reset_reduce``: Reset accumulators to the identity value for ``reduce_op``, then
      reduce the current activation results into the accumulators.
    - ``reduce_cmd.reduce``: Continue accumulating on top of existing accumulator values.
    - ``reduce_cmd.reset``: Reset accumulators only, without reducing current elements.
    - ``reduce_cmd.idle``: (default) Do not modify accumulator state.

    When ``reduce_res`` is provided, an additional instruction is emitted to read the accumulator
    values into the output tile.

    .. note::
      The accumulator registers are shared across Scalar Engine accumulation instructions including
      :doc:`nki.isa.activation <nki.isa.activation>` and ``nki.isa.activate2``.

    **Example**

    .. code-block:: python

        import nki
        import nki.isa as nisa
        import nki.language as nl
        import numpy as np
        import pytest

        @nki.jit
        def activate2_scale_bias_kernel(data_tensor):
            '''Apply scale-and-bias followed by GELU activation using activate2.'''
            out = nl.ndarray(data_tensor.shape, dtype=nl.float32, buffer=nl.shared_hbm)

            # Load input from HBM to SBUF
            x = nl.ndarray(data_tensor.shape, dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=data_tensor)

            # activate2: multiply by 2.0, add 0.5, then apply GELU
            result = nl.ndarray(data_tensor.shape, dtype=nl.float32, buffer=nl.sbuf)
            nisa.activate2(
                dst=result,
                op=nl.gelu,
                data=x,
                imm0=2.0,
                imm1=0.5,
                op0=nl.multiply,
                op1=nl.add,
            )

            nisa.dma_copy(dst=out, src=result)
            return out

    **Behavior**

    .. code-block:: python

        for i in range(num_elements_per_partition):
            # Stage 1: tensor-scalar operations
            val = data[i]
            if op0 is not bypass:
                val = op0(val, imm0)       # or op0(imm0, val) if reverse0
            if op1 is not bypass:
                val = op1(val, imm1)       # or op1(imm1, val) if reverse1

            # Stage 2: activation function
            dst[i] = op(val, relu_param=relu_param)

            # Stage 3: optional reduction
            if reduce_cmd in (reset_reduce, reduce):
                accumulator = reduce_op(accumulator, dst[i])"""
    ...

def iota(dst: NkiTensor, pattern, offset=0, channel_multiplier=0, name=None):
    r"""Generate a constant literal pattern into SBUF using GpSimd Engine.

    The pattern is defined by an int32 ``offset``, a tensor access pattern of up to 4D ``pattern`` and
    an int32 ``channel_multiplier``. The ``pattern`` field is a list of lists in the form of
    ``[[step_w, num_w], [step_z, num_z], [step_y, num_y], [step_x, num_x]]``. When fewer than 4D ``pattern``
    is provided, NKI compiler automatically pads remaining dimensions with size of 1.

    Given a 4D pattern (padded if needed), the instruction generates a stream of values using the following pseudo code:

    .. code-block:: python

        num_partitions = dst.shape[0]
        [[step_w, num_w], [step_z, num_z], [step_y, num_y], [step_x, num_x]] = pattern

        for channel_id in range(num_partitions):
            for w in range(num_w):
                for z in range(num_z):
                    for y in range(num_y):
                        for x in range(num_x):
                            value = offset + (channel_id * channel_multiplier) +
                                    (w * step_w) + (z * step_z) + (y * step_y) + (x * step_x)

                            dst[channel_id, w, z, y, x] = value

    The above pseudo code assumes ``dst`` has the same size in every dimension ``x/y/z/w`` for simplicity. However,
    the instruction allows any sizes in the free dimension, as long as the number of elements per partition in ``dst``
    matches the product: ``num_w * num_z * num_y * num_x``.

    **Memory types.**

    The output ``dst`` tile must be in SBUF.

    **Data types.**

    The generated values are computed in 32-bit integer arithmetic. The GpSimd Engine can cast
    these integer results to any valid NKI data type (see :ref:`nki-dtype` for more information)
    before writing to the output tile. The output data type is determined by the ``dst`` tile's
    data type.

    **Layout.**

    The partition dimension determines the number of active channels for parallel pattern generation.

    **Tile size.**

    The partition dimension size of ``dst`` must not exceed 128. The number of
    elements per partition of ``dst`` must not exceed the physical size of each SBUF partition.
    The total number of elements in ``pattern`` must match the number of elements per partition in the ``dst`` tile.
    ``dst`` can have at most four free dimensions (maximum rank 5, including the
    partition dimension).

    :param dst: the output tile in SBUF to store the generated pattern
    :param pattern: a list of [step, num] to describe up to 4D tensor sizes and strides
    :param offset: an int32 offset value to be added to every generated value
    :param channel_multiplier: an int32 multiplier to be applied to the channel (parition) ID"""
    ...

def affine_select(dst: NkiTensor, pattern, channel_multiplier, on_true_tile: NkiTensor, on_false_value, cmp_op=equal, offset=0, name=None):
    r"""Select elements between an input tile ``on_true_tile`` and a scalar value ``on_false_value``
    according to a boolean predicate tile using GpSimd Engine.

    The predicate tile is calculated on-the-fly in the engine by evaluating an affine expression element-by-element.
    The affine expression is defined by a ``pattern``, ``offset``, and ``channel_multiplier``, similar to ``nisa.iota``.
    The ``pattern`` field is a list of lists in the form of
    ``[[step_w, num_w], [step_z, num_z], [step_y, num_y], [step_x, num_x]]``. When fewer than 4D ``pattern``
    is provided, NKI compiler automatically pads remaining dimensions with size of 1.

    Given a 4D pattern (padded if needed), the instruction generates a predicate using the following pseudo code:

    .. code-block:: python

        num_partitions = dst.shape[0]
        [[step_w, num_w], [step_z, num_z], [step_y, num_y], [step_x, num_x]] = pattern

        for channel_id in range(num_partitions):
          for w in range(num_w):
            for z in range(num_z):
              for y in range(num_y):
                for x in range(num_x):
                  affine_value = offset + (channel_id * channel_multiplier) +
                                (w * step_w) + (z * step_z) + (y * step_y) + (x * step_x)

                  predicate = cmp_op(affine_value, 0)  # Compare with 0 using cmp_op

                  if predicate:
                      dst[channel_id, w, z, y, x] = on_true_tile[channel_id, w, z, y, x]
                  else:
                      dst[channel_id, w, z, y, x] = on_false_value

    The above pseudo code assumes ``dst`` has the same size in every dimension ``x/y/z/w`` for simplicity. However,
    the instruction allows any sizes in the free dimension, as long as the number of elements per partition in ``dst``
    matches the product: ``num_w * num_z * num_y * num_x``.

    A common use case for ``affine_select`` is to apply a causal mask on the attention
    scores for transformer decoder models.

    **Memory types.**

    The output ``dst`` tile must be in SBUF. The input ``on_true_tile`` must also be in SBUF.

    **Data types.**

    The input ``on_true_tile`` and output ``dst`` tile can be any valid NKI data type
    (see :ref:`nki-dtype` for more information). If the data type of ``on_true_tile`` differs from
    that of ``dst``, the input elements in ``on_true_tile``, if selected, are first cast to FP32
    before converting to the output data type in ``dst``.
    See :ref:`nki-type-casting` for more information about type casting behavior.
    The ``on_false_value`` must be float32, regardless of the input/output tile data types.

    **Layout.**

    The partition dimension determines the number of active channels for parallel pattern generation and selection.
    The input tile ``on_true_tile``, the calculated boolean predicate tile, and the returned output tile
    must have the same partition dimension size and.

    **Tile size.**

    - The partition dimension size of ``dst`` and ``on_true_tile`` must be the same and must not exceed 128.
    - The number of elements per partition of ``dst`` and ``on_true_tile`` must not
      exceed the physical size of each SBUF partition.
    - The total number of elements in ``pattern`` must match the number of elements
      per partition in the ``dst`` and ``on_true_tile`` tiles.
    - ``dst`` and ``on_true_tile`` can have at most two free dimensions (maximum
      rank 3, including the partition dimension).

    :param dst: the output tile in SBUF to store the selected values
    :param pattern: a list of [step, num] to describe up to 4D tensor sizes and strides for affine expression generation
    :param offset: an int32 offset value to be added to every generated affine value
    :param channel_multiplier: an int32 multiplier to be applied to the channel (partition) ID
    :param on_true_tile: an input tile for selection with a ``True`` predicate value
    :param on_false_value: a scalar value for selection with a ``False`` predicate value
    :param cmp_op: comparison operator to use for predicate evaluation (default: nl.equal)"""
    ...

def local_gather(dst: NkiTensor, src_buffer: NkiTensor, index: NkiTensor, num_elem_per_idx=1, num_valid_indices=None, name=None):
    r"""Gather SBUF data in ``src_buffer`` using ``index`` on GpSimd Engine.

    Each of the eight GpSimd cores in GpSimd Engine connects to 16 contiguous SBUF partitions
    (e.g., core[0] connected to partition[0:16]) and performs gather from the connected 16
    SBUF partitions *independently* in parallel. The indices used for gather on each core should also
    come from the same 16 connected SBUF partitions. If you only need to gather elements within a partition,
    consider using :doc:`nisa.nc_n_gather <nki.isa.nc_n_gather>` instead, which supports gathering more indices.

    During execution of the instruction, each GpSimd core reads a 16-partition slice from ``index``, flattens
    all indices into a 1D array ``indices_1d`` (along the partition dimension first).
    Each core consumes the first ``num_valid_indices`` entries of ``indices_1d``.

    Next, each GpSimd core uses the flattened ``indices_1d`` indices as *partition offsets* to gather from
    the connected 16-partition slice of ``src_buffer``. Optionally, this API also allows gathering of multiple
    contiguous elements starting at each index to improve gather throughput, as indicated by ``num_elem_per_idx``.
    Behavior of out-of-bound index access is undefined.

    In the constraints below, ``index_free_size`` and ``dst_free_size`` are the per-partition element counts of
    ``index`` and ``dst`` (the product of their free dimensions).

    ``num_valid_indices`` must satisfy
    ``num_valid_indices <= index_free_size * 16``,
    ``num_valid_indices * num_elem_per_idx == dst_free_size``, and
    ``num_valid_indices <= 4096`` (hardware limit). Exceeding 4096 raises an error. Violating
    either of the other two produces undefined results; it emits a ``FutureWarning`` in 0.8.0
    and raises an error in 0.9.0.

    Even though all eight GpSimd cores can gather with completely different indices, a common use case for
    this API is to make all cores gather with the same set of indices (i.e., partition offsets). In this case,
    users can generate indices into 16 partitions, replicate them eight times to 128 partitions and then feed them into
    ``local_gather``.

    As an example, if ``src_buffer`` is (128, 512) in shape and ``index`` is (128, 4) in shape, where the partition
    dimension size is 128, ``local_gather`` effectively performs the following operation:

    .. code-block:: python

        num_gpsimd_cores = 8
        num_partitions_per_core = 16

        src_buffer = np.random.random_sample([128, 512, 4]).astype(np.float32) * 100
        index_per_core = np.random.randint(low=0, high=512, size=(16, 4), dtype=np.uint16)
        # replicate 8 times for 8 GpSimd cores
        index = np.tile(index_per_core, (num_gpsimd_cores, 1))
        num_elem_per_idx = 4
        index_hw = index * num_elem_per_idx
        num_valid_indices = 64
        output_shape = (128, 4, 16, 4)

        output_np = np.ndarray(shape=(128, num_valid_indices, num_elem_per_idx),
                               dtype=src_buffer.dtype)

        for i_core in range(num_gpsimd_cores):
          start_par = i_core * num_partitions_per_core
          end_par = (i_core + 1) * num_partitions_per_core
          indices_1d = index[start_par:end_par].flatten(order='F')[0: num_valid_indices]

          output_np[start_par:end_par, :, :] = np.take(
            src_buffer[start_par:end_par],
            indices_1d, axis=1)

        output_np = output_np.reshape(output_shape)

    ``local_gather`` preserves the input data types from ``src_buffer`` in the gather output.
    Therefore, no data type casting is allowed in this API. The indices in ``index`` tile must be uint16 types.

    This API has three tile size constraints [subject to future relaxation]:

    #. The partition axis size of ``src_buffer`` must match that of ``index`` and must
       be a multiple of 16. In other words, ``src_buffer.shape[0] == index.shape[0] and src_buffer.shape[0] % 16 == 0``.
    #. The number of contiguous elements to gather per index per partition ``num_elem_per_idx``
       must be one of the following values: ``[1, 2, 4, 8, 16, 32]``.
    #. The number of indices for gather per core must be less than or equal to 4096.
    #. ``src_buffer`` and ``dst`` can have at most four free dimensions (maximum
       rank 5, including the partition dimension).

    .. deprecated:: 0.8.0
        Omitting ``num_valid_indices`` yields **undefined behavior** and emits a
        ``FutureWarning``. In 0.9.0 the default becomes
        ``dst_free_size / num_elem_per_idx``. Pass ``num_valid_indices``
        explicitly to get well-defined behavior and silence the warning.

    :param dst: an output tile of the gathered data
    :param src_buffer: an input tile for gathering.
    :param index: an input tile with indices used for gathering.
    :param num_elem_per_idx: an optional integer value to read multiple contiguous elements per index per partition; default is 1.
    :param num_valid_indices: an optional integer value to specify the number of valid indices per GpSimd core.
                              Must equal ``dst_free_size / num_elem_per_idx`` and must not exceed
                              ``index_free_size * 16`` or 4096 (see the constraints above). When omitted,
                              a ``FutureWarning`` is emitted and the result is undefined; the default
                              becomes ``dst_free_size / num_elem_per_idx`` in 0.9.0 (see the deprecation
                              note above).

    Click :download:`here <../../test/test_nki_isa_local_gather.py>` to download the
    full NKI code example with equivalent numpy implementation."""
    ...

def nc_n_gather(dst: NkiTensor, data: NkiTensor, indices: NkiTensor, name=None):
    r"""Gather elements from ``data`` according to ``indices`` using GpSimd Engine.

    This instruction performs a gather operation where elements are selected from the input ``data`` tile
    based on flattened indices specified in the ``indices`` tile. The free dimensions of ``data`` are
    treated as if they were flattened into a single dimension for indexing purposes, while the partition
    dimension defines the parallel compute boundary.

    The gather operation works independently within each partition. For each partition, the free dimensions
    of ``data`` are conceptually flattened, and elements are gathered according to the corresponding
    flattened indices from the same partition in ``indices``. If you need to gather elements across partitions
    (within groups of partitions), consider using :doc:`nisa.local_gather <nki.isa.local_gather>`.

    The ``n`` in ``nc_n_gather`` indicates that this instruction corresponds to ``n`` groups of instructions
    in the underlying ISA, where ``n = ceil(elems_per_partition / 512)``.

    Alternatively, we could gather elements by calling :doc:`nisa.dma_copy <nki.isa.dma_copy>` with an
    indirect access pattern derived from ``indices``. However, this is less efficient than ``nc_n_gather``,
    which uses GpSimd Engine to perform local data movement within SBUF, without using DMA engines.

    **Memory types.**

    All input and output tiles (``data``, ``indices``, and ``dst``) must be in SBUF.
    GpSimd Engine cannot access PSUM (see :ref:`arch_sec_neuron_core_engines` for details).

    **Data types.**

    The input ``data`` tile can be any valid NKI data type (see :ref:`nki-dtype` for more information).
    The output ``dst`` tile must have the same data type as ``data``.
    The ``indices`` tile must be uint32.

    **Layout.**

    The partition dimension of ``data``, ``indices``, and ``dst`` must be the same.
    Within each partition, the free dimensions of ``data`` are flattened for indexing.
    The free dimensions of ``indices`` determine the shape of the output ``dst``.

    **Tile size.**

    The partition dimension size of ``data``, ``indices``, and ``dst`` must be the same and must not exceed 128.
    The number of elements per partition in ``dst`` must match the number of elements per partition in ``indices``.
    The indices' values must be within the range ``[0, data.size / data.shape[0])``.
    The ``data`` and ``dst`` tiles can have at most four free dimensions (maximum
    rank 5, including the partition dimension).

    :param dst: output tile containing the gathered elements
    :param data: the input tile to gather elements from
    :param indices: the indices tile (uint32) specifying which elements to gather"""
    ...

def bn_stats(dst: NkiTensor, data: NkiTensor, name=None):
    r"""Compute mean- and variance-related statistics for each partition of an input tile ``data``
    in parallel using Vector Engine.

    The output tile of the instruction has 6 elements per partition:

    - the ``count`` of the even elements (of the input tile elements from the same partition)
    - the ``mean`` of the even elements
    - ``variance * count`` of the even elements
    - the ``count`` of the odd elements
    - the ``mean`` of the odd elements
    - ``variance * count`` of the odd elements

    To get the final mean and variance of the input tile,
    we need to pass the above ``bn_stats`` instruction output
    into the :doc:`bn_aggr <nki.isa.bn_aggr>`
    instruction, which will output two elements per partition:

    - mean (of the original input tile elements from the same partition)
    - variance

    Due to hardware limitation, the number of elements per partition
    (i.e., free dimension size) of the input ``data`` must not exceed 512 (nl.tile_size.bn_stats_fmax).
    To calculate per-partition mean/variance of a tensor with more than
    512 elements in free dimension, we can invoke ``bn_stats`` instructions
    on each 512-element tile and use a single ``bn_aggr`` instruction to
    aggregate ``bn_stats`` outputs from all the tiles.

    Vector Engine performs the above statistics calculation in float32 precision.
    The engine automatically casts the input ``data`` to float32 before performing computation.
    The float32 computation results are cast to ``dst.dtype`` at no additional performance cost.
    See :ref:`nki-type-casting` for more information about type casting behavior.

    ``data`` can have at most four free dimensions (maximum rank 5), while ``dst``
    can have at most two free dimensions (maximum rank 3). These ranks include the
    partition dimension.

    **Dynamic access patterns.**

    ``data`` and ``dst`` may each carry a dynamic access pattern built with
    :meth:`nki.language.NkiTensor.ap`. On both tiles, only the ``stride`` slots
    and a runtime ``scalar_offset`` may hold a :class:`nki.isa.NkiScalar`; every
    ``count`` must be a Python ``int``. The partition dimension (dim 0) of both
    tiles must be static.

    :param dst: an output tile with 6-element statistics per partition
    :param data: the input tile (up to 512 elements per partition)"""
    ...

def bn_aggr(dst: NkiTensor, data: NkiTensor, name=None):
    r"""Aggregate one or multiple ``bn_stats`` outputs to generate
    a mean and variance per partition using Vector Engine.

    The input ``data`` tile
    effectively has an array of ``(count, mean, variance*count)`` tuples per partition
    produced by  :doc:`bn_stats <nki.isa.bn_stats>` instructions. Therefore, the number of elements per partition
    of ``data`` must be a modulo of three.

    Note, if you need to aggregate multiple ``bn_stats`` instruction outputs,
    it is recommended to declare a SBUF tensor
    and then make each ``bn_stats`` instruction write its output into the
    SBUF tensor at different offsets.

    Vector Engine performs the statistics aggregation in float32 precision.
    The engine automatically casts the input ``data`` to float32 before performing computation.
    The float32 computation results are cast to ``dst.dtype`` at no additional performance cost.
    See :ref:`nki-type-casting` for more information about type casting behavior.

    ``data`` can have at most four free dimensions (maximum rank 5), while ``dst``
    can have at most two free dimensions (maximum rank 3). These ranks include the
    partition dimension.

    **Dynamic access patterns.**

    ``data`` and ``dst`` may each carry a dynamic access pattern built with
    :meth:`nki.language.NkiTensor.ap`, whose ``stride`` slots and runtime
    ``scalar_offset`` hold a :class:`nki.isa.NkiScalar` read at runtime. ``data``
    counts may be dynamic too; every ``dst`` count must be a Python ``int``.
    The partition dimension (dim 0) of both tiles must be static. When a
    ``data`` count is register-bound, the multiple-of-3 element count is not
    checked at compile time; the caller must make sure the runtime count is a
    multiple of 3.

    :param dst: an output tile with two elements per partition: a mean followed by a variance
    :param data: an input tile with results of one or more :doc:`bn_stats <nki.isa.bn_stats>`"""
    ...

def tensor_tensor_scan(dst: NkiTensor, data0: NkiTensor, data1: NkiTensor, initial: float | NkiTensor, op0, op1, reverse0=False, reverse1=False, name=None):
    r"""Perform a scan operation of two input tiles using Vector Engine.

    Mathematically, the tensor_tensor_scan instruction on Vector Engine performs
    the following computation per partition:

    .. code-block:: python

        # Let's assume we work with numpy, and data0 and data1 are 2D (with shape[0] being the partition axis)
        import numpy as np

        result = np.ndarray(data0.shape, dtype=data0.dtype)
        result[:, 0] = op1(op0(data0[:, 0], initial), data1[:, 0])

        for i in range(1, data0.shape[1]):
            result[:, i] = op1(op0(data0[:, i], result[:, i-1]), data1[:, i])

    The two input tiles (``data0`` and ``data1``) must have the same
    partition axis size and the same number of elements per partition.
    The third input ``initial`` can either be a float32 compile-time scalar constant
    that will be broadcasted in the partition axis of ``data0``/``data1``, or a tile
    with the same partition axis size as ``data0``/``data1`` and one element per partition.

    The two input tiles, ``data0`` and ``data1`` cannot both reside in PSUM. The three legal cases are:

    1. Both ``data0`` and ``data1`` are in SBUF.
    2. ``data0`` is in SBUF, while ``data1`` is in PSUM.
    3. ``data0`` is in PSUM, while ``data1`` is in SBUF.

    The scan operation supported by this API has two programmable
    math operators in ``op0`` and ``op1`` fields.
    Both ``op0`` and ``op1`` can be any binary arithmetic operator
    supported by NKI (see :ref:`nki-aluop` for details).
    We can optionally reverse the input operands of ``op0`` by setting ``reverse0`` to True
    (or ``op1`` by setting ``reverse1``). Reversing operands is useful for non-commutative
    operators, such as subtract.

    Input/output data types can be any supported NKI data type (see :ref:`nki-dtype`),
    but the engine automatically casts input data types to float32
    and performs the computation in float32 math. The float32 computation results are
    cast to ``dst.dtype`` at no additional performance cost.
    See :ref:`nki-type-casting` for more information about type casting behavior.

    The ``data0``, ``data1``, and ``dst`` tiles can have at most two free dimensions
    (maximum rank 3, including the partition dimension).

    **Dynamic access patterns.**

    ``data0``, ``data1`` and ``dst`` may each carry a dynamic access pattern built with
    :meth:`nki.language.NkiTensor.ap`, whose ``stride`` and ``count`` slots hold a
    :class:`nki.isa.NkiScalar` read at runtime. A tile ``initial`` must be static, with
    no register-bound ``stride`` or ``count``.

    The partition dimension (dim 0) is the exception, and both its ``stride`` and its
    ``count`` must be Python ``int`` values, so put the dynamic slots on a free
    dimension.

    :param dst: an output tile of the scan operation
    :param data0: lhs input operand of the scan operation
    :param data1: rhs input operand of the scan operation
    :param initial: starting state of the scan; can be a SBUF/PSUM tile with 1 element/partition or a scalar
                        compile-time constant
    :param op0: a binary arithmetic math operator (see :ref:`nki-aluop` for supported operators)
    :param op1: a binary arithmetic math operator (see :ref:`nki-aluop` for supported operators)
    :param reverse0: reverse ordering of inputs to ``op0``; if false, ``data0`` is the lhs of ``op0``;
                   if true, ``data0`` is the rhs of ``op0``
    :param reverse1: reverse ordering of inputs to ``op1``; if false, ``data1`` is the rhs of ``op1``;
                   if true, ``data1`` is the lhs of ``op1``"""
    ...

def nc_stream_shuffle(dst: NkiTensor, src: NkiTensor, shuffle_mask, name=None):
    r"""Apply cross-partition data movement within a quadrant of 32 partitions from source tile
    ``src`` to destination tile ``dst`` using Vector Engine.

    Both source and destination tiles can be in either SBUF or PSUM, and passed in by reference as arguments.
    In-place shuffle is allowed, i.e., ``dst`` same as ``src``. ``shuffle_mask`` is a 32-element list. Each mask
    element must be in data type int or affine expression. ``shuffle_mask[i]`` indicates which input partition the
    output partition [i] copies from within each 32-partition quadrant. The special value ``shuffle_mask[i]=255``
    means the output tensor in partition [i] will be unmodified. ``nc_stream_shuffle`` can be applied to multiple
    of quadrants. In the case with more than one quadrant, the shuffle is applied to each quadrant independently,
    and the same ``shuffle_mask`` is used for each quadrant. For more information about the cross-partition data movement,
    see :ref:`arch_guide_cross_partition_data_movement`.

    This API has 5 constraints on ``src`` and ``dst``:

    #. ``dst`` must have same data type as ``src``.
    #. ``dst`` must have the same number of elements per partition as ``src``.
    #. ``src`` and ``dst`` can have at most four free dimensions (maximum rank 5,
       including the partition dimension).
    #. The access start partition of ``src`` (``src_start_partition``), does not have to match or be in the same quadrant
       as that of ``dst`` (``dst_start_partition``). However, ``src_start_partition``/``dst_start_partition`` needs to follow
       some special hardware rules with the number of active partitions ``num_active_partitions``.
       ``num_active_partitions = ceil(max(src_num_partitions, dst_num_partitions)/32) * 32``, where ``src_num_partitions`` and
       ``dst_num_partitions`` refer to the number of partitions the ``src`` and ``dst`` tensors access respectively.
       ``src_start_partition``/``dst_start_partition`` is constrained based on the value of ``num_active_partitions``:

      * If ``num_active_partitions`` is 96/128, ``src_start_partition``/``dst_start_partition`` must be 0.

      * If ``num_active_partitions`` is 64, ``src_start_partition``/``dst_start_partition`` must be 0/64.

      * If ``num_active_partitions`` is 32, ``src_start_partition``/``dst_start_partition`` must be 0/32/64/96.

    #. In each active quadrant ``q``, every lane ``i < dst_num_partitions`` whose
       ``shuffle_mask[i]`` is not 255 reads ``src`` partition
       ``32 * q + shuffle_mask[i]``, counted from ``src_start_partition``. That
       partition must lie inside the partitions ``src`` accesses. Lanes at or past
       a ``dst`` of fewer than 32 partitions are disabled and are not checked. For
       example, broadcasting one ``src`` partition with ``shuffle_mask=[0] * 32``
       works only for a ``dst`` of at most 32 partitions.

    :param dst: the destination tile
    :param src: the source tile
    :param shuffle_mask: a 32-element list that specifies the shuffle source and destination partition
        Each entry must be in [0, 31] or be 255."""
    ...

def rng(dst: NkiTensor, engine=engine.vector, name=None):
    r"""Generate pseudo random numbers using the Vector or GpSimd Engine.

    This instruction generates 32 random bits per element and writes them to the
    destination tensor. Depending on the size of the dtype, the instruction truncates
    each 32-bit random value to the specified data type, taking the least significant bits.

    Example use case:
    To generate random FP32 numbers between 0.0 and 1.0, follow the Rng instruction
    with a normalization instruction (e.g., write 16 random bits as UINT16, then
    divide by (2^16-1) to get a random FP32 number between 0.0 and 1.0).

    **Memory types.**

    The output ``dst`` tile can be in SBUF or PSUM.

    **Data types.**

    The output ``dst`` tile must be an integer type: int8, int16, int32, uint8, uint16, or uint32.

    **Tile size.**

    The partition dimension size of ``dst`` must not exceed 128. The number of
    elements per partition of ``dst`` must not exceed the physical size of each SBUF/PSUM partition.
    ``dst`` can have at most four free dimensions (maximum rank 5, including the
    partition dimension).

    **Constraints.**

    - Supported arch versions: NeuronCore-v2+.
    - Supported engines: NeuronCore-v2: Vector. NeuronCore-v3+: GpSimd, Vector.
    - Since GpSimd Engine cannot access PSUM, ``dst`` must be in SBUF when using GpSimd Engine.

    :param dst: the destination tensor to write random values to
    :param engine: specify which engine to use: ``nki.isa.engine.vector`` (default)
                   or ``nki.isa.engine.gpsimd`` (NeuronCore-v3+)"""
    ...

def dropout(dst: NkiTensor, data: NkiTensor, prob: float | NkiTensor, name=None):
    r"""Randomly replace some elements of the input tile ``data`` with zeros
    based on input probabilities using Vector Engine.
    The probability of replacing input elements with zeros (i.e., drop probability)
    is specified using the ``prob`` field:
    - If the probability is 1.0, all elements are replaced with zeros.
    - If the probability is 0.0, all elements are kept with their original values.

    The ``prob`` field can be a scalar constant or a tile of shape ``(data.shape[0], 1)``,
    where each partition contains one drop probability value.
    The drop probability value in each partition is applicable to the input
    ``data`` elements from the same partition only.

    Data type of the input ``data`` tile can be any valid NKI data types
    (see :ref:`nki-dtype` for more information).
    However, data type of ``prob`` has restrictions based on the data type of ``data``:

    - If data type of ``data`` is any of the integer types (e.g., int32, int16),
      ``prob`` data type must be float32
    - If data type of data is any of the float types (e.g., float32, bfloat16),
      ``prob`` data can be any valid float type

    The output data type ``dst.dtype`` must match the input data type ``data.dtype``.
    The ``data`` and ``dst`` tiles can have at most three free dimensions (maximum
    rank 4, including the partition dimension).

    **Dynamic access patterns.**

    ``data`` and ``dst`` may each carry a dynamic access pattern built with
    :meth:`nki.language.NkiTensor.ap`, whose ``stride`` and ``count`` slots hold a
    :class:`nki.isa.NkiScalar` read at runtime.

    The partition dimension (dim 0) is the exception, and both its ``stride`` and its
    ``count`` must be Python ``int`` values, so put the dynamic slots on a free
    dimension. ``prob`` does not support a dynamic access pattern.

    :param dst: an output tile of the dropout result
    :param data: the input tile
    :param prob: a scalar or a tile of shape ``(data.shape[0], 1)`` to indicate the
                 probability of replacing elements with zeros"""
    ...

def set_rng_seed(src_seeds: NkiTensor, name=None):
    r"""Seed the pseudo random number generator (PRNG) inside the Vector Engine.

    The PRNG state is cached inside the engine as a persistent state during the rest of NEFF
    execution. However, the state cannot survive TPB resets or Runtime reload.

    Using the same seed will generate the same sequence of random numbers when used
    together with the ``nisa.rng()`` on the Vector Engine.

    **Memory types.**

    The input ``src_seeds`` must be in SBUF or PSUM.

    **Data types.**

    The input ``src_seeds`` must be a 32-bit value.

    **Tile size.**

    The input ``src_seeds`` must be a [1,1] tensor.

    :param src_seeds: a [1,1] tensor on SBUF or PSUM with a 32-bit value to be used as the seed"""
    ...

def rand_set_state(src_seeds: NkiTensor, engine=engine.gpsimd, name=None):
    r"""Seed the pseudo random number generator (PRNG) inside the engine.

    This instruction initializes the PRNG state for future random number generation operations.
    Each partition in the source tensor seeds the PRNG states for the corresponding compute lane
    inside the engine.

    The PRNG state is cached inside the engine as a persistent state during the rest of NEFF
    execution. However, the state cannot survive TPB resets or Runtime reload.

    **Memory types.**

    The input ``src_seeds`` tile must be in SBUF.

    **Data types.**

    The input ``src_seeds`` tile must be uint32.

    **Tile size.**

    - src_seeds element count for XORWOW must be 6 elements (GpSimd) or 24 elements (Vector).

    **Constraints.**

    - Supported arch versions: NeuronCore-v3+.
    - Supported engines: NeuronCore-v3: GpSimd. NeuronCore-v4+: GpSimd, Vector.
    - ``src_seeds`` must be in SBUF.

    :param src_seeds: the source tensor containing seed values for the PRNG; must be a 2D uint32 tensor
                      with the partition dimension representing the compute lanes and the free dimension
                      containing the seed values
    :param engine: specify which engine to use: ``nki.isa.engine.gpsimd`` (default)
                   or ``nki.isa.engine.vector`` (NeuronCore-v4+)"""
    ...

def rand_get_state(dst: NkiTensor, engine=engine.gpsimd, name=None):
    r"""Store the current pseudo random number generator (PRNG) states from the engine.

    This instruction stores the current PRNG states cached inside the engine to SBUF/PSUM.
    Each partition in the output tensor holds the PRNG states for the corresponding compute lane
    inside the engine.

    **Memory types.**

    The output ``dst`` tile must be in SBUF (NeuronCore-v3) or SBUF/PSUM (NeuronCore-v4+).

    **Data types.**

    The output ``dst`` tile must be uint32.

    **Tile size.**

    - dst element count for XORWOW must be 6 elements (GpSimd) or 24 elements (Vector).

    **Constraints.**

    - Supported arch versions: NeuronCore-v3+.
    - Supported engines: NeuronCore-v3: GpSimd. NeuronCore-v4+: GpSimd, Vector.
    - Since GpSimd Engine cannot access PSUM, ``dst`` must be in SBUF when using GpSimd Engine.

    :param dst: the destination tensor to store PRNG state values; must be a 2D uint32 tensor
    :param engine: specify which engine to use: ``nki.isa.engine.gpsimd`` (default)
                   or ``nki.isa.engine.vector`` (NeuronCore-v4+)"""
    ...

def rand2(dst: NkiTensor, min: float | NkiTensor, max: float | NkiTensor, name=None):
    r"""Generate pseudo random numbers with uniform distribution using Vector Engine.

    .. note::

      Available only on NeuronCore-v4 and newer.

    This instruction generates pseudo random numbers and stores them into SBUF/PSUM.
    The generated values follow a uniform distribution within the specified [min, max] range.

    Key features:

    - Uses XORWOW PRNG algorithm for high-quality random number generation
    - Generates FP32 random values with uniform distribution
    - Supports output conversion to various data types

    **Memory types.**

    The output ``dst`` tile can be in SBUF or PSUM.

    **Data types.**

    The output ``dst`` tile can be any of: float8_e4m3, float8_e5m2, float16, bfloat16, float32,
    tfloat32, int8, int16, int32, uint8, uint16, or uint32.

    **Tile size.**

    The partition dimension size of ``dst`` must not exceed 128. The number of
    elements per partition of ``dst`` must not exceed the physical size of each SBUF/PSUM partition.

    **Constraints.**

    - Supported arch versions: NeuronCore-v4+.
    - Supported engines: Vector.
    - min < max for valid range.
    - ``dst`` can have at most three free dimensions (maximum rank 4, including
      the partition dimension).

    :param dst: the destination tensor to write random values to
    :param min: minimum value for uniform distribution range (FP32), can be a scalar or vector value
    :param max: maximum value for uniform distribution range (FP32), can be a scalar or vector value"""
    ...

def exponential(dst: NkiTensor, src: NkiTensor, max_value: float | NkiTensor=0.0, reduce_res: NkiTensor | None=None, reduce_cmd: reduce_cmd=reduce_cmd.idle, reduce_init: float | NkiTensor=0.0, name=None):
    r"""Apply exponential function to each element after subtracting a max_value using Vector Engine.

    .. note::
        Available only on NeuronCore-v4 and newer.

    This instruction computes ``exp(src - max_value)`` for each element. The instruction can
    optionally maintain a running sum of the exponential values using shared internal reduction
    registers in the Vector Engine.

    The exponential operation is performed as:

    .. code-block::

        dst[i] = exp(src[i] - max_value)

    When accumulation is enabled through ``reduce_cmd``, the instruction also computes:

    .. code-block::

        reduce_res[i] = sum(dst[i])

    The Vector Engine performs the computation in float32 precision internally and can
    output results in various data types as specified by the ``dst`` dtype field.
    See :ref:`nki-type-casting` for more information about type casting behavior.

    **Constraints**

    - Supported engines: Vector.
    - ``src``, ``dst`` must have the same number of elements in the partition dimension.
    - ``src``, ``dst`` must have the same number of elements in the free dimensions.
    - ``src`` and ``dst`` can have at most three free dimensions (maximum rank 4,
      including the partition dimension).
    - ``reduce_init`` should be unset or set to ``0.0`` when ``reduce_cmd`` is not ``load_reduce``.

    **Tensor indirection.**

    ``dst`` and ``src`` support tensor indirection (gather/scatter) by passing a view
    created with ``.indirect(index)``. ``max_value``, ``reduce_res``, and
    ``reduce_init`` do **not** support tensor indirection. Runs on the Vector engine.
    (``exponential`` itself is only available on NeuronCore-v4 and later.)

    When operands are manually allocated, their base partitions must satisfy:

    - the ``index`` of every ``.indirect()`` view starts on a quadrant boundary
      (a multiple of 32);
    - if ``src`` uses ``.indirect()``, ``src`` starts on the same partition as
      its ``index``;
    - if ``dst`` uses ``.indirect()`` and ``src`` is in SBUF, ``dst``'s ``index``
      starts on the same partition as ``src``;
    - if ``dst`` uses ``.indirect()`` and ``src`` is in PSUM and uses
      ``.indirect()``, ``dst``'s ``index`` starts on the same partition as
      ``src``'s ``index``.

    :param dst: The output tile with exponential function applied. Supported buffers: SBUF, PSUM. Supported dtypes: float8_e4m3, float8_e5m2, float16, bfloat16, float32, tfloat32, int8, int16, int32, uint8, uint16.
    :param src: The input tile to apply exponential function on. Supported buffers: SBUF, PSUM. Supported dtypes: float8_e4m3, float8_e5m2, float16, bfloat16, float32, int8, int16, int32, uint8, uint16, uint32.
    :param max_value: The maximum value to subtract from each element before applying exponential (for numerical stability). Can be a scalar or vector of shape ``(src.shape[0], 1)``. Supported dtypes: float32.
    :param reduce_res: Optional tile to store reduction results (sum of exponentials). Must have shape ``(src.shape[0], 1)``. Supported buffers: SBUF, PSUM. Supported dtypes: float8_e4m3, float8_e5m2, float16, bfloat16, float32, tfloat32.

        Pass ``None`` to keep the reduction result in the Vector Engine's internal
        accumulator without writing it out. This is useful when chaining multiple
        calls that reduce into the same accumulator — only the final call needs to
        pass a tile to retrieve the accumulated result.
    :param reduce_cmd: Control the state of reduction registers for accumulating exponential results. Supported: ``idle``, ``reset_reduce``, ``reduce``, ``load_reduce``.
    :param reduce_init: Initial value for reduction when using ``reduce_cmd.load_reduce``. Supported dtypes: float32.
    :returns: A ``NkiInstruction`` handle for the exponential computation,
        excluding the separate accumulator read emitted when ``reduce_res``
        is provided.

    **Accumulator behavior:**

    The Vector Engine maintains internal accumulator registers that can be controlled via the ``reduce_cmd`` parameter:

    - ``reduce_cmd.reset_reduce``: Reset accumulators to 0, then accumulate the current results.
    - ``reduce_cmd.reduce``: Continue accumulating without resetting (useful for multi-step reductions).
    - ``reduce_cmd.load_reduce``: Load the values from ``reduce_init`` into the accumulator, then accumulate the current result on top of it.
    - ``reduce_cmd.idle``: (default) No accumulation performed, accumulator state unknown.

    .. note::
      Even when ``reduce_cmd`` is set to ``idle``, the accumulator state may still be modified.
      Always use ``reset_reduce`` after any Vector Engine operation that ran with ``idle`` mode to ensure
      consistent behavior.

    .. note::
      The accumulator registers are shared across Vector Engine accumulation instructions including
      :func:`~nki.isa.exponential`,
      :func:`~nki.isa.range_select`,
      :func:`~nki.isa.scalar_tensor_tensor`,
      :func:`~nki.isa.select_reduce`,
      :func:`~nki.isa.tensor_scalar_cumulative`, and
      :func:`~nki.isa.tensor_scalar_reduce`.

    **Behavior**

    .. code-block:: python

        # Initialize reduction if requested
        if reduce_cmd == reduce_cmd.reset_reduce:
            accumulator = 0
        elif reduce_cmd == reduce_cmd.load_reduce:
            accumulator = reduce_init
        elif reduce_cmd == reduce_cmd.idle:
            accumulator = undefined  # Not used

        # Process each element
        for i in range(num_elements):
            dst[i] = exp(src[i] - max_value)

            # Update reduction if active
            if reduce_cmd != reduce_cmd.idle:
                accumulator += dst[i]"""
    ...

def reciprocal(dst: NkiTensor, data: NkiTensor, name=None):
    r"""Compute element-wise reciprocal (1.0/x) of the input ``data`` tile using Vector Engine.

    **Memory types.**

    Both the input ``data`` and output ``dst`` tiles can be in SBUF or PSUM.

    **Data types.**

    The input ``data`` tile can be any valid NKI data type (see :ref:`nki-dtype` for more information).
    The Vector Engine automatically casts the input data type to float32 and performs the reciprocal
    computation in float32 math. The float32 results are cast to the data type of ``dst``.
    See :ref:`nki-type-casting` for more information about type casting behavior.

    **Layout.**

    The partition dimension of the input ``data`` is considered the parallel compute dimension.

    **Tile size.**

    The partition dimension size of input ``data`` and output ``dst`` tiles must be the same
    and must not exceed 128. The number of elements per partition of ``dst`` must match
    that of ``data`` and must not exceed the physical size of each SBUF partition.
    Both tiles can have at most four free dimensions (maximum rank 5, including
    the partition dimension).

    **Dynamic access patterns.**

    ``data`` and ``dst`` may each carry a dynamic access pattern built with
    :meth:`nki.language.NkiTensor.ap`, whose ``stride`` and ``count`` slots hold a
    :class:`nki.isa.NkiScalar` read at runtime.

    The partition dimension (dim 0) is the exception, and both its ``stride`` and its
    ``count`` must be Python ``int`` values, so put the dynamic slots on a free
    dimension.

    :param dst: the output tile
    :param data: the input tile"""
    ...

def max8(dst: NkiTensor, src: NkiTensor, name=None):
    r"""Find the 8 largest values in each partition of the source tile.

    This instruction reads the input elements, converts them to fp32 internally, and outputs
    the 8 largest values in descending order for each partition. Outputs are converted to
    ``dst.dtype`` automatically.
    See :ref:`nki-type-casting` for more information about type casting behavior.

    The source tile can have at most four free dimensions (maximum rank 5, including
    the partition dimension). The output tile can have at most two free dimensions
    (maximum rank 3), although it always contains exactly 8 elements per partition.
    The number of elements read per partition must be between 8 and 16,384 inclusive.
    The output will always contain exactly 8 elements per partition.
    The source and output must have the same partition dimension size:

    - source: [par_dim, ...]
    - output: [par_dim, 8]

    **Dynamic access patterns.**

    ``src`` may carry a dynamic access pattern built with
    :meth:`nki.language.NkiTensor.ap`, whose ``stride`` and ``count`` slots hold a
    :class:`nki.isa.NkiScalar` read at runtime. ``dst`` must be static, with no
    register-bound ``stride`` or ``count``. The partition dimension (dim 0) of
    ``src`` is also an exception: both its ``stride`` and its ``count`` must be
    Python ``int`` values, so put the dynamic slots on a free dimension.

    :param dst: a 2D tile containing the 8 largest values per partition in descending order with shape [par_dim, 8]
    :param src: the source tile to find maximum values from"""
    ...

def sequence_bounds(dst: NkiTensor, segment_ids: NkiTensor, name=None):
    r"""Compute the sequence bounds for a given set of segment IDs using GpSIMD Engine.

    Given a tile of segment IDs, this function identifies where each segment begins and ends.
    For each element, it returns a pair of values: [start_index, end_index] indicating
    the boundaries of the segment that element belongs to. All segment IDs must be non-negative
    integers. Padding elements (with segment ID of zero) receive special boundary
    values: a start index of n and an end index of (-1), where n is the length
    of ``segment_ids``. Padding inside a segment does not end it: the elements of
    ``[1, 1, 0, 1]`` with ID 1 all get the bounds ``[0, 4)``.

    The output tile contains two values per input element: the start index (first column)
    and end index (second column) of each segment. The partition dimension must always be 1.
    For example, with input shape (1, 512), the output shape becomes (1, 2, 512), where
    the additional dimension holds the start and end indices for each element.

    Both the input tile (``segment_ids``) and output tile (``dst``) must have data type ``nl.float32`` or ``nl.int32``.
    The input tile (``segment_ids``) can have at most two free dimensions (maximum rank 3).
    The output tile (``dst``) can have at most three free dimensions (maximum rank 4).

    **NumPy equivalent:**

    .. code-block:: python

        def compute_sequence_bounds(sequence):
          n = len(sequence)

          min_bounds = np.zeros(n, dtype=sequence.dtype)
          max_bounds = np.zeros(n, dtype=sequence.dtype)

          min_bound_pad = n
          max_bound_pad = -1

          # A run continues across padding (id 0): compare with the last
          # non-padding id.
          last_id, last_start = None, 0
          for i in range(n):
            if sequence[i] == 0:
              min_bounds[i] = min_bound_pad
            elif sequence[i] == last_id:
              min_bounds[i] = last_start
            else:
              min_bounds[i] = i
              last_id, last_start = sequence[i], i

          last_id, last_end = None, n
          for i in range(n - 1, -1, -1):
            if sequence[i] == 0:
              max_bounds[i] = max_bound_pad
            elif sequence[i] == last_id:
              max_bounds[i] = last_end
            else:
              max_bounds[i] = i + 1
              last_id, last_end = sequence[i], i + 1

          return np.vstack((min_bounds, max_bounds))

        b = (
          np.apply_along_axis(
            compute_sequence_bounds, axis=1, arr=reshaped_segment_ids
          )
          .reshape(m, 2, n)
          .astype(np.float32)
        )

    :param dst: tile containing the sequence bounds.
    :param segment_ids: tile containing the segment IDs. Elements with ID=0 are treated as padding."""
    ...

def scalar_tensor_tensor(dst: NkiTensor, data: NkiTensor, op0, operand0: float | NkiTensor, op1, operand1: NkiTensor, reverse0=False, reverse1=False, reduce_cmd: reduce_cmd=reduce_cmd.reset_reduce, reduce_op=..., reduce_res: NkiTensor | None=None, name=None):
    r"""Apply two math operators in sequence using Vector Engine: ``(data <op0> operand0) <op1> operand1``.

    This instruction is equivalent to running two operations back-to-back:
    1. ``temp_result = tensor_scalar(data, op0, operand0)`` - broadcast ``operand0`` and apply ``op0``
    2. ``dst = tensor_tensor(temp_result, op1, operand1)`` - element-wise operation with ``operand1``

    The ``operand0`` can be either a compile-time
    constant scalar for broadcast across all elements of ``data`` or
    a tile of shape ``(data.shape[0], 1)`` for broadcast along the free dimension.
    The ``operand1`` tile must have the same shape as ``data`` for element-wise operation.

    The scalar broadcasting in the first operation is performed at no additional performance cost,
    making this instruction have approximately the same latency as a regular ``tensor_tensor`` instruction.

    Both ``op0`` and ``op1`` must be arithmetic operators, or both must be bitvec
    operators (see :ref:`nki-aluop` for supported operators). When the operators are
    non-commutative (e.g., subtract), operand ordering can be reversed using
    ``reverse0`` and ``reverse1`` flags.

    **Memory types.**

    The input ``data`` tile can be an SBUF or PSUM tile. The ``operand0`` can be an SBUF or PSUM tile
    or a compile-time constant scalar. The ``operand1`` must be an SBUF or PSUM tile.
    However, ``data`` and ``operand1`` cannot both reside in PSUM. The output ``dst`` tile can be
    written to either SBUF or PSUM.

    **Data types.**

    For arithmetic operators, all input tiles can be any supported NKI data type (see
    :ref:`nki-dtype` for more information). The Vector Engine automatically casts input
    data types to float32 and performs all computations in float32 math. The float32
    results are cast to the data type of output ``dst``. See :ref:`nki-type-casting` for
    more information about type casting behavior.

    For bitvec operators, all tiles must have the same integer data type, and a scalar
    ``operand0`` must be an integer. The Vector Engine works on the raw bits and does
    not cast data types.

    **Layout.**

    The parallel computation dimension of ``nisa.scalar_tensor_tensor`` is along the partition dimension.

    **Tile size.**

    The partition dimension size of input ``data``, ``operand1``, and output ``dst`` tiles must be
    the same and must not exceed 128. The total number of elements per partition of input ``data``, ``operand1``,
    and output ``dst`` tiles must be the same and must not exceed the
    physical size of each SBUF partition.
    If operand0 is not a scalar, the partition dimension size of ``operand0`` must be the same as that of ``data``
    and the number of elements per partition of ``operand0`` must be 1.
    The ``data``, ``operand1``, and ``dst`` tiles can have at most two free dimensions
    (maximum rank 3, including the partition dimension).

    In addition to the elementwise computation above, this API can optionally perform a
    reduction along the free dimension(s) of the elementwise result using Vector Engine,
    at a small additional performance cost. The reduction result is written into
    ``reduce_res``, which must be a SBUF/PSUM tile with the same partition axis size as
    the input tile ``data`` and one element per partition. ``reduce_op`` must be
    ``nl.add``. With bitvec operators, you cannot use ``reduce_res``.

    .. math::
      dst = (data <op0> operand0) <op1> operand1 \\
      reduce\_res = reduce\_op(dst, axis=<FreeAxis>)

    **Accumulator behavior:**

    The Vector Engine maintains internal accumulator registers that can be controlled via the ``reduce_cmd`` parameter:

    - ``reduce_cmd.reset_reduce``: (default) Reset accumulators to 0, then accumulate the
      current results.
    - ``reduce_cmd.reduce``: Continue accumulating without resetting.

    .. note::
      The accumulator registers are shared across Vector Engine accumulation instructions including
      :func:`~nki.isa.exponential`,
      :func:`~nki.isa.range_select`,
      :func:`~nki.isa.scalar_tensor_tensor`,
      :func:`~nki.isa.select_reduce`,
      :func:`~nki.isa.tensor_scalar_cumulative`, and
      :func:`~nki.isa.tensor_scalar_reduce`.

    **Dynamic access patterns.**

    ``data``, ``operand1`` and ``dst`` may each carry a dynamic access pattern built
    with :meth:`nki.language.NkiTensor.ap`, whose ``stride`` and ``count`` slots hold a
    :class:`nki.isa.NkiScalar` read at runtime. ``operand0`` and ``reduce_res`` must be
    static, with no register-bound ``stride`` or ``count``.

    The partition dimension (dim 0) is the exception, and both its ``stride`` and its
    ``count`` must be Python ``int`` values, so put the dynamic slots on a free
    dimension.

    :param dst: the output tile
    :param data: the input tile
    :param op0: the first math operator used with operand0 (see :ref:`nki-aluop` for supported operators)
    :param operand0: a scalar constant or a tile of shape ``(data.shape[0], 1)``, where data.shape[0]
                    is the partition axis size of the input ``data`` tile
    :param reverse0: reverse ordering of inputs to ``op0``; if false, ``operand0`` is the rhs of ``op0``;
                     if true, ``operand0`` is the lhs of ``op0``
    :param op1: the second math operator used with operand1 (see :ref:`nki-aluop` for supported operators)
    :param operand1: a tile with the same size as ``data`` for element-wise operation
    :param reverse1: reverse ordering of inputs to ``op1``; if false, ``operand1`` is the rhs of ``op1``;
                     if true, ``operand1`` is the lhs of ``op1``
    :param reduce_cmd: (optional) Controls the accumulator behavior, supports:
                       ``reset_reduce`` (default) and ``reduce``.
    :param reduce_op: (optional) Reduction operator to apply (only ``nl.add`` is supported)
    :param reduce_res: (optional) ``(data.shape[0], 1)`` SBUF/PSUM tile that receives the DVE accumulator
                       value after ``reduce_cmd`` is applied, via a fused non-destructive read out
                       (the accumulator is preserved, so a following DVE reduction continues to accumulate into it).
                       Pass ``None`` to skip the read out when chaining multiple instructions.
                       Must be ``None`` when ``op0`` or ``op1`` is a bitvec operator."""
    ...

def tensor_scalar_reduce(dst: NkiTensor, data: NkiTensor, op0, operand0: float | NkiTensor, reduce_op, reduce_res: NkiTensor | None=None, reverse0=False, reduce_cmd: reduce_cmd=reduce_cmd.reset_reduce, reduce_init: float | NkiTensor | None=None, reduce_res_negate=False, name=None):
    r"""Perform the same computation as ``nisa.tensor_scalar`` with one math operator
    and also a reduction along the free dimension of the ``nisa.tensor_scalar`` result using Vector Engine.

    Refer to :doc:`nisa.tensor_scalar <nki.isa.tensor_scalar>` for semantics of ``data/op0/operand0``.
    Unlike regular ``nisa.tensor_scalar`` where two operators are supported, only one
    operator is supported in this API. Also, ``op0`` can only be arithmetic operation in :ref:`nki-aluop`.
    Bitvec operators are not supported in this API.

    In addition to :doc:`nisa.tensor_scalar <nki.isa.tensor_scalar>` computation, this API also performs a reduction
    along the free dimension(s) of the :doc:`nisa.tensor_scalar <nki.isa.tensor_scalar>` result, at a small additional
    performance cost. The reduction result is written into ``reduce_res``, which must be a
    SBUF/PSUM tile with the same partition axis size as the input tile ``data`` and one element per partition.
    The ``reduce_op`` can be any of ``nl.add``, ``nl.multiply``, ``nl.max`` or ``nl.min``.

    Reduction axis is not configurable in this API. If the input tile has multiple free axis, the API will
    reduce across all of them. The ``data`` and ``dst`` tiles can have at most three
    free dimensions (maximum rank 4, including the partition dimension).

    .. math::
      result = data <op0> operand0 \\
      reduce\_res = reduce\_op(dst, axis=<FreeAxis>)

    **Accumulator behavior:**

    The Vector Engine maintains internal accumulator registers that can be controlled via the ``reduce_cmd`` parameter:

    - ``reduce_cmd.reset_reduce``: (default) Reset accumulators to the identity value for ``reduce_op``,
      then accumulate the current results. The identity is ``0`` for ``nl.add``, ``1`` for ``nl.multiply``,
      ``-inf`` for ``nl.max`` and ``+inf`` for ``nl.min``.
    - ``reduce_cmd.reduce``: Continue accumulating without resetting (useful for multi-step reductions across tiles).
    - ``reduce_cmd.load_reduce``: Load the values from ``reduce_init`` into the accumulator, then accumulate
      the current result on top of it.

    .. note::
      ``reduce_init`` should only be set when ``reduce_cmd`` is ``load_reduce``.

    .. note::
      The accumulator registers are shared across Vector Engine accumulation instructions including
      :func:`~nki.isa.exponential`,
      :func:`~nki.isa.range_select`,
      :func:`~nki.isa.scalar_tensor_tensor`,
      :func:`~nki.isa.select_reduce`,
      :func:`~nki.isa.tensor_scalar_cumulative`, and
      :func:`~nki.isa.tensor_scalar_reduce`.

    **Tensor indirection.**

    On NeuronCore-v4 and later, ``dst`` and ``data`` support tensor indirection
    (gather/scatter) by passing a view created with ``.indirect(index)``. ``operand0``,
    ``reduce_res``, and ``reduce_init`` do **not** support tensor indirection. Runs on
    the Vector engine.

    When operands are manually allocated, their base partitions must satisfy:

    - the ``index`` of every ``.indirect()`` view starts on a quadrant boundary
      (a multiple of 32);
    - if ``data`` uses ``.indirect()``, ``data`` starts on the same partition as
      its ``index``;
    - if ``dst`` uses ``.indirect()`` and ``data`` is in SBUF, ``dst``'s ``index``
      starts on the same partition as ``data``;
    - if ``dst`` uses ``.indirect()`` and ``data`` is in PSUM and uses
      ``.indirect()``, ``dst``'s ``index`` starts on the same partition as
      ``data``'s ``index``.

    **Dynamic access patterns.**

    ``data`` and ``dst`` may each carry a dynamic access pattern built with
    :meth:`nki.language.NkiTensor.ap`, whose ``stride`` and ``count`` slots hold a
    :class:`nki.isa.NkiScalar` read at runtime.

    The partition dimension (dim 0) is the exception, and both its ``stride`` and its
    ``count`` must be Python ``int`` values, so put the dynamic slots on a free
    dimension. ``operand0``, ``reduce_res`` and ``reduce_init`` do not support a
    dynamic access pattern.

    :param dst: an output tile of ``(data <op0> operand0)`` computation
    :param data: the input tile
    :param op0: the math operator used with operand0 (any arithmetic operator in :ref:`nki-aluop` is allowed).
    :param operand0: a scalar constant or a tile of shape ``(data.shape[0], 1)``, where data.shape[0]
                    is the partition axis size of the input ``data`` tile.
                    Must be ``None`` or ``0`` when ``op0`` is a unary operator (e.g., ``nl.abs``).
    :param reverse0: `(not supported yet)` reverse ordering of inputs to ``op0``; if false, ``operand0`` is the rhs of ``op0``;
                     if true, ``operand0`` is the lhs of ``op0``. `<-- currently not supported yet.`
    :param reduce_op: the reduce operation to perform on the free dimension of ``data <op0> operand0``
    :param reduce_res: a tile of shape ``(data.shape[0], 1)``, where data.shape[0]
                    is the partition axis size of the input ``data`` tile. The result of ``reduce_op(data <op0> operand0)``
                    is written into the tile.

                    Pass ``None`` to keep the reduction result in the Vector Engine's internal
                    accumulator without writing it out. This is useful when chaining multiple
                    calls that reduce into the same accumulator — only the final call needs to
                    pass a tile to retrieve the accumulated result.
    :param reduce_cmd: Control the state of reduction registers for accumulating reduction results.
                       Supported: ``reset_reduce`` (default), ``reduce``, ``load_reduce``.
    :param reduce_init: Initial value for reduction when using ``reduce_cmd.load_reduce``.
                        Must be provided when ``reduce_cmd`` is ``load_reduce``. Supported dtypes: float32.
    :param reduce_res_negate: Negate the reduction result before writing it to ``reduce_res``, does not modify
                              the internal reduction registers."""
    ...

def core_barrier(data: NkiTensor, cores, engine=engine.gpsimd, name=None):
    r"""Synchronize execution across physical NeuronCores sharing an HBM stack.

    .. warning::

        This API is deprecated. Use :func:`nki.lnc.core_barrier` instead.

    .. note::
      Available only on NeuronCore-v3 or newer.

    This instruction creates a synchronization point where all specified NeuronCores
    must reach before any can proceed. The barrier is implemented using a
    semaphore-based protocol where each NeuronCore writes a semaphore to each other
    core (remote semaphore update) and then waits for the other cores' semaphores
    before continuing execution (local semaphore wait).

    The use case is when two NeuronCores both need to write to disjoint portions of a
    shared HBM tensor (``data``) and they both need to consume the tensor after both
    cores have finished writing into the tensor. In this case, both cores can
    perform the write to ``data`` in HBM using ``nki.isa.dma_copy``, and then signal
    to each other when the write operation is complete using ``nki.lnc.core_barrier``.

    Currently only ``cores=(0, 1)`` is supported, synchronizing exactly two physical
    NeuronCores that share the same HBM stack. This applies at LNC degree 1 and 2.
    At LNC degree 1, each physical core forms a separate Logical NeuronCore, but
    the pair can still access shared HBM and use the barrier to wait for each
    other's writes.

    The ``data`` parameter represents the shared data that all cores need to synchronize
    on. This must be data in shared HBM that multiple cores are accessing.

    The ``engine`` parameter allows specifying which engine inside the NeuronCores
    should execute the barrier instruction (that is, the remote semaphore update and
    local semaphore wait). The barrier will block execution on this engine, other
    engines will not be blocked. The DMA Engine
    (``nki.isa.engine.dma``) cannot execute the barrier instruction and is rejected.

    :param data: the shared data that all cores need to synchronize on; must be data in
        shared HBM
    :param cores: a tuple of core indices to synchronize; only ``(0, 1)`` is supported
    :param engine: the engine to execute the barrier instruction on; defaults to GpSimd
        Engine
    :param name: (optional) name for the instruction.

    Example:

    Run the kernel with LNC degree 2 and input shape ``(2, 128, 64)``.

    .. code-block:: python

        import nki
        import nki.isa as nisa
        import nki.language as nl
        import nki.lnc as lnc

        @nki.jit
        def core_barrier_kernel(src):
            rank = nl.program_id(0)
            tile = nl.ndarray(src.shape[1:], dtype=src.dtype, buffer=nl.sbuf)
            shared = nl.ndarray(src.shape, dtype=src.dtype, buffer=nl.shared_hbm)
            out = nl.ndarray(src.shape, dtype=src.dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=tile, src=src[rank])
            nisa.dma_copy(dst=shared[rank], src=tile)
            lnc.core_barrier(shared, (0, 1))
            nisa.dma_copy(dst=tile, src=shared[1 - rank])
            nisa.dma_copy(dst=out[rank], src=tile)
            return out"""
    ...

def dma_compute(dst: NkiTensor, srcs: list[NkiTensor], reduce_op, scales=None, unique_indices=True, oob_mode=oob_mode.error, name=None):
    r"""Perform math operations using compute logic inside DMA engines with element-wise scaling and reduction.

    This instruction leverages the compute capabilities within DMA engines to perform scaled element-wise operations
    followed by reduction across multiple source tensors. The computation follows the pattern:
    ``dst = reduce_op(srcs[0] * scales[0], srcs[1] * scales[1], ...)``, where each source tensor is first
    multiplied by its corresponding scale factor, then all scaled results are combined using the specified
    reduction operation.
    Currently, only ``nl.add`` is supported for ``reduce_op``, and
    all values in ``scales`` must be ``1.0`` (or ``scales`` can be ``None``
    which defaults to all 1.0).

    The DMA engines perform all computations in float32 precision internally. Input tensors are automatically
    cast from their source data types to float32 before computation, and the final float32 result is cast
    to the output data type in a pipelined fashion.

    **Read-Modify-Write with vector_offset (scatter and gather).**

    When one of the source tensors has a ``vector_offset`` (indirect indexing),
    ``dma_compute`` performs read-modify-write with two modes:

    **Scatter RMW**: ``dst(HBM)[indices] = dst(HBM)[indices] + src(SB)``
      - ``dst`` is in HBM with indirect indexing
      - One source matches ``dst`` and has ``vector_offset``
      - The other source is data in SBUF

    **Gather RMW**: ``dst(SB) = dst(SB) + src(HBM)[indices]``
      - ``dst`` is in SBUF
      - One source is data in HBM with ``vector_offset``
      - The other source matches ``dst``

    Both modes require:
      - Exactly 2 source tensors
      - All ``scales`` must be ``1.0`` (or ``None``)
      - ``unique_indices`` must be ``True`` (non-unique indices not yet supported)

    The only supported DGE mode for read-modify-write (scatter/gather) is SW DGE.
    For a static ``dma_compute`` without ``vector_offset``, the only supported DGE mode
    is None (static DMA).
    The compiler automatically assigns the correct DGE mode.

    **Memory types.**

    Both input ``srcs`` tensors and output ``dst`` tensor can be in HBM or SBUF.
    Both ``srcs`` and ``dst`` tensors must have compile-time known addresses,
    unless they use ``vector_offset`` for indirect access or a dynamic access
    pattern (see **Dynamic access patterns**).

    **Data types.**

    All input ``srcs`` tensors and the output ``dst`` tensor can be any supported NKI data types
    (see :ref:`nki-dtype` for more information). The DMA engines automatically cast input data types to float32
    before performing the scaled reduction computation. The float32 computation results are then cast to the
    data type of ``dst`` in a pipelined fashion.
    See :ref:`nki-type-casting` for more information about type casting behavior.

    **Layout.**

    The computation is performed element-wise across all tensors, with the reduction operation applied
    across the scaled source tensors at each element position.

    **Tile size.**

    The element count of each tensor in ``srcs`` and ``dst`` must match exactly.
    The max number of source tensors in ``srcs`` is 16 (1 with a dynamic access pattern).

    **Dynamic access patterns.**

    ``dst`` and the source may each carry a dynamic access pattern built with
    :meth:`nki.language.NkiTensor.ap`, whose ``stride`` and ``count`` slots hold a
    :class:`nki.isa.NkiScalar` read at runtime. A dynamic ``dma_compute`` requires:

      - Exactly 1 source tensor in ``srcs``
      - All ``scales`` must be ``1.0`` (or ``None``)
      - No ``vector_offset`` on ``dst`` or the source
      - ``dst`` and the source have the same rank
      - A static innermost (last) dimension: both its ``stride`` and its ``count``
        must be Python ``int`` values

    :param dst: the output tensor to store the computed results
    :param srcs: a list of input tensors to be scaled and reduced
    :param reduce_op: the reduction operation to apply (currently only ``nl.add`` is supported)
    :param scales: (optional) a list of scale factors corresponding to each
                   tensor in ``srcs``. Must be all 1.0 if provided.
                   Defaults to None (equivalent to [1.0, 1.0, ...]).
    :param unique_indices: (optional) Whether scatter indices are unique.
                          Must be True when using vector_offset (non-unique
                          not yet supported). Default: True.
    :param oob_mode: (optional) Specifies how to handle out-of-bounds (oob)
                     array indices during indirect access operations. Valid
                     modes are:

        - ``oob_mode.error``: (Default) Raises an error when encountering
          out-of-bounds indices.
        - ``oob_mode.skip``: Silently skips any operations involving
          out-of-bounds indices.

        For example, when using indirect gather/scatter operations with
        ``vector_offset``, out-of-bounds indices can occur if the index
        array contains values that exceed the dimensions of the target array."""
    ...

def quantize_mx(dst: NkiTensor, src: NkiTensor, dst_scale: NkiTensor, name=None):
    r"""Quantize FP16/BF16 data to MXFP8 tensors (both data and scales) using Vector Engine.

    .. note::

      Available only on NeuronCore-v4 and newer.

    The resulting ``dst`` and ``dst_scale`` tensors use the MXFP8 element and scale data types as defined in the
    `OCP Microscaling standard <https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf>`__.
    This instruction calculates the required scales for each group of 32 values in ``src``, divides them by the calculated scale,
    and casts to the target MXFP8 element data type.

    The scale calculation differs from the sample conversion algorithm described in the OCP
    specification: this instruction uses a block scale that is two times larger, reserving
    additional range for rounding the largest values in each group without saturation. This
    remains OCP MX-compliant.

    The output layout is suitable for direct consumption by the
    ``nisa.nc_matmul_mx`` API running on Tensor Engine.

    **Memory types.**

    All input ``src`` and output tiles (``dst`` and ``dst_scale``) must be in SBUF.

    **Data types.**

    The input ``src`` tile must be float16 or bfloat16. The output ``dst`` tile must be float8_e5m2_x4 or
    float8_e4m3fn_x4 (4-packed FP8 data types). The ``dst_scale`` tile must be float8_e8m0fnu or uint8
    (prefer ``float8_e8m0fnu``: OCP MX standard; uint8 accepted for backward compatibility).

    The 4-packed data types (float8_e5m2_x4/float8_e4m3fn_x4) are 32-bit data types that pack four 8-bit
    float8_e5m2/float8_e4m3fn values.

    **Layout.**

    The quantization operates on groups of 32 elements from the input ``src`` tile, where each group consists of
    8 partitions × 4 elements per partition. For each 32-element group, the instruction produces:

    - Quantized FP8 data in ``dst``
    - One shared scale value in ``dst_scale`` per group

    ``dst_scale`` stores groups of four consecutive scale rows, one group for
    each 32-partition quadrant used by ``dst``. Each group must occupy the
    matching SBUF quadrant at the same relative offset. The ``dst_scale`` view
    must start at offset 0, 4, 8, or 12 within the SBUF quadrant containing
    the first row of ``dst``.

    **Tile size.**

    - The partition dimension size of ``src`` must be a multiple of 32 and must not exceed 128.
    - The free dimension size of ``src`` must be a multiple of 4 and must not exceed the physical size of each SBUF
      partition.
    - The ``dst`` tile has the same partition dimension size as ``src`` but a free dimension size
      that is 1/4 of ``src`` free dimension size due to the special 4-packed FP8 data types.
    - The partition dimension size of the ``dst_scale`` view must be at least
      ``(P // 32 - 1) * 32 + 4``, where ``P`` is the partition dimension size
      of ``src``, so that it covers all four scale rows in the last quadrant.
    - The ``dst_scale`` tile has the same free dimension size as ``dst``.
    - ``src`` can have at most three free dimensions (maximum rank 4). ``dst`` and
      ``dst_scale`` must each be contiguous in memory (multiple free dimensions are
      allowed if they collapse to a single contiguous run). These ranks include the
      partition dimension.

    **Scale calculation.**

    For a group :math:`V` of 32 values, let

    .. math::

       a_{\max} = \max_{V_i \in V} |V_i|

    Let :math:`E_{\max}` be the maximum unbiased exponent of the destination
    element data type: 8 for ``float8_e4m3fn`` and 15 for ``float8_e5m2``.

    The block scale :math:`X` is calculated as

    .. math::

       X =
       2^{
         \left\lfloor \log_2(a_{\max}) \right\rfloor
         - (E_{\max} - 1)
       }

    For an all-zero group, where :math:`a_{\max} = 0`, the block scale is set to
    :math:`X = 2^{-127}`, the minimum value representable by ``float8_e8m0fnu``.

    :param dst: the quantized MXFP8 output tile
    :param src: the input FP16/BF16 tile to be quantized
    :param dst_scale: the MXFP8 output scale tile (float8_e8m0fnu or uint8)"""
    ...

def range_select(dst: NkiTensor, on_true_tile: NkiTensor, comp_op0, comp_op1, bound0: NkiTensor, bound1: NkiTensor, reduce_cmd=reduce_cmd.reset_reduce, reduce_res: NkiTensor | None=None, reduce_op=maximum, range_start=0, on_false_value=..., name=None):
    r"""Select elements from ``on_true_tile`` based on comparison with bounds using Vector Engine.

    .. note::

      Available only on NeuronCore-v3 and newer.

    For each element in ``on_true_tile``, compares its free dimension index + ``range_start`` against ``bound0`` and ``bound1``
    using the specified comparison operators (``comp_op0`` and ``comp_op1``). If both comparisons
    evaluate to True, copies the element to the output; otherwise uses  ``on_false_value``.

    Additionally performs a reduction operation specified by ``reduce_op`` on the results,
    storing the reduction result in ``reduce_res``.

    **Note on numerical stability:**

    In self-attention, we often have this instruction sequence: ``range_select`` (VectorE) -> ``reduce_res`` -> ``activation`` (ScalarE).
    When ``range_select`` outputs a full row of ``fill_value``, caution is needed to avoid NaN in the
    activation instruction that subtracts the output of ``range_select`` by ``reduce_res`` (max value):

    - If ``dst.dtype`` and ``reduce_res.dtype`` are both FP32, we should not hit any NaN issue
      since ``FP32_MIN - FP32_MIN = 0``. Exponentiation on 0 is stable (1.0 exactly).

    - If ``dst.dtype`` is FP16/BF16/FP8, the fill_value in the output tile will become ``-INF``
      since HW performs a downcast from FP32_MIN to a smaller dtype.
      In this case, you must make sure ``reduce_res.dtype`` is FP32 to avoid NaN in ``activation``.
      NaN can be avoided because ``activation`` always upcasts input tiles to FP32 to perform math operations: ``-INF - FP32_MIN = -INF``.
      Exponentiation on ``-INF`` is stable (0.0 exactly).

    **Constraints:**

    The comparison operators must be one of:

    - nl.equal
    - nl.less
    - nl.less_equal
    - nl.greater
    - nl.greater_equal

    Partition dim sizes must match across ``on_true_tile``, ``bound0``, and ``bound1``:

    - ``bound0`` and ``bound1`` must have one element per partition
    - ``on_true_tile`` must be one of the FP dtypes, and ``bound0/bound1`` must be FP32 types.
    - ``on_true_tile`` and ``dst`` can have at most two free dimensions (maximum rank 3,
      including the partition dimension).
    - ``dst`` must have the same number of elements per partition as ``on_true_tile``
      (their free-dim shapes may differ).

    Other rules:

    - **Memory:** ``on_true_tile``, ``dst``, ``bound0`` and ``bound1`` can be in SBUF
      or PSUM, but at most one of ``on_true_tile``, ``bound0`` and ``bound1`` can be
      in PSUM.
    - **Accumulator:** ``reduce_cmd`` must be ``reduce_cmd.idle``,
      ``reduce_cmd.reset_reduce`` or ``reduce_cmd.reduce``.
    - **Fill value:** ``on_false_value`` must round to the most negative finite float32,
      ``np.finfo(np.float32).min``.

    The comparison with ``bound0``, ``bound1``, and free dimension index is done in FP32.
    Make sure ``range_start`` + free dimension index is within 2^24 range.

    .. note::
      The accumulator registers are shared across Vector Engine accumulation instructions including
      :func:`~nki.isa.exponential`,
      :func:`~nki.isa.range_select`,
      :func:`~nki.isa.scalar_tensor_tensor`,
      :func:`~nki.isa.select_reduce`,
      :func:`~nki.isa.tensor_scalar_cumulative`, and
      :func:`~nki.isa.tensor_scalar_reduce`.

    **Numpy equivalent:**

    .. code-block:: python

        indices = np.zeros_like(on_true_tile, dtype=np.float32)
        indices[:] = range_start + np.arange(on_true_tile[0].size)

        mask = comp_op0(indices, bound0) & comp_op1(indices, bound1)
        select_out_tile = np.where(mask, on_true_tile, on_false_value)
        reduce_tile = reduce_op(select_out_tile, axis=1, keepdims=True)

    **Dynamic access patterns.**

    ``on_true_tile`` and ``dst`` may each carry a dynamic access pattern built with
    :meth:`nki.language.NkiTensor.ap`, whose ``stride`` and ``count`` slots hold a
    :class:`nki.isa.NkiScalar` read at runtime.

    The partition dimension (dim 0) is the exception, and both its ``stride`` and its
    ``count`` must be Python ``int`` values, so put the dynamic slots on a free
    dimension. ``bound0``, ``bound1`` and ``reduce_res`` do not support a dynamic
    access pattern.

    :param dst: output tile with selected elements
    :param on_true_tile: input tile containing elements to select from
    :param on_false_value: constant value to use when selection condition is False.
      Due to hardware constraints, this must be ``FP32_MIN`` (``-3.4028235e+38``,
      ``np.finfo(np.float32).min``).
      See the numerical stability note above for guidance on output dtype selection.
    :param comp_op0: first comparison operator
    :param comp_op1: second comparison operator
    :param bound0: tile with one element per partition for first comparison
    :param bound1: tile with one element per partition for second comparison
    :param reduce_op: reduction operator to apply on across the selected output. Currently only ``nl.maximum`` is supported.
    :param reduce_cmd: controls the state of the Vector Engine accumulator registers:
      ``reduce_cmd.idle``, ``reduce_cmd.reset_reduce`` or ``reduce_cmd.reduce``.
      Defaults to ``reduce_cmd.reset_reduce``.
    :param reduce_res: optional tile to store reduction results.

      Pass ``None`` to keep the reduction result in the Vector Engine's internal
      accumulator without writing it out. This is useful when chaining multiple
      calls that reduce into the same accumulator — only the final call needs to
      pass a tile to retrieve the accumulated result.
    :param range_start: starting base offset for index array for the free dimension of ``on_true_tile``.
        Defaults to 0, and must be a compile-time integer."""
    ...

def select_reduce(dst: NkiTensor, predicate: NkiTensor, on_true: NkiTensor, on_false: float | NkiTensor, reduce_res: NkiTensor | None=None, reduce_cmd=reduce_cmd.idle, reduce_op=maximum, reverse_pred=False, name=None):
    r"""Selectively copy elements from either ``on_true`` or ``on_false`` to the destination tile
    based on a ``predicate`` using Vector Engine, with optional reduction (max).

    The operation can be expressed in NumPy as:

    .. code-block:: python

        # Select:
        predicate = ~predicate if reverse_pred else predicate
        result = np.where(predicate, on_true, on_false)

        # With Reduce:
        reduction_result = np.max(result, axis=1, keepdims=True)

    **Memory constraints:**

    - Both ``on_true`` and ``predicate`` are permitted to be in SBUF
    - Either ``on_true`` or ``predicate`` may be in PSUM, but not both simultaneously
    - The destination ``dst`` can be in either SBUF or PSUM

    **Shape and data type constraints:**

    - ``on_true``, ``dst``, and ``predicate`` must have identical shapes (same number of partitions and elements per partition)
    - ``on_true`` can be any supported dtype except ``tfloat32``, ``int32``, ``uint32``
    - ``on_false`` dtype must be ``float32`` if ``on_false`` is a scalar.
    - ``on_false`` has to be either scalar or vector of shape ``(on_true.shape[0], 1)``
    - ``predicate`` dtype can be any supported integer type ``int8``, ``uint8``, ``int16``, ``uint16``
    - ``reduce_res`` must be a vector of shape ``(on_true.shape[0], 1)``
    - ``reduce_res`` dtype must of float type
    - ``reduce_op`` only supports ``max``
    - ``on_true``, ``predicate``, and ``dst`` can have at most two free dimensions
      (maximum rank 3, including the partition dimension)

    **Behavior:**

    - Where predicate is True: The corresponding elements from ``on_true`` are copied to ``dst``
    - Where predicate is False: The corresponding elements from ``on_false`` are copied to ``dst``
    - When reduction is enabled, the max value from each partition of the ``result`` is computed and stored in ``reduce_res``

    **Accumulator behavior:**

    The Vector Engine maintains internal accumulator registers that can be controlled via the ``reduce_cmd`` parameter:

    - ``nisa.reduce_cmd.reset_reduce``: Reset accumulators to -inf, then accumulate the current results
    - ``nisa.reduce_cmd.reduce``: Continue accumulating without resetting (useful for multi-step reductions)
    - ``nisa.reduce_cmd.idle``: No accumulation performed (default)

    .. note::
      Even when ``reduce_cmd`` is set to ``idle``, the accumulator state may still be modified.
      Always use ``reset_reduce`` after any operations that ran with ``idle`` mode to ensure
      consistent behavior.

    .. note::
      The accumulator registers are shared across Vector Engine accumulation instructions including
      :func:`~nki.isa.exponential`,
      :func:`~nki.isa.range_select`,
      :func:`~nki.isa.scalar_tensor_tensor`,
      :func:`~nki.isa.select_reduce`,
      :func:`~nki.isa.tensor_scalar_cumulative`, and
      :func:`~nki.isa.tensor_scalar_reduce`.

    **Dynamic access patterns.**

    ``on_true``, ``predicate`` and ``dst`` may each carry a dynamic access pattern built
    with :meth:`nki.language.NkiTensor.ap`, whose ``stride`` and ``count`` slots hold a
    :class:`nki.isa.NkiScalar` read at runtime. ``on_false`` and ``reduce_res`` must be
    static, with no register-bound ``stride`` or ``count``.

    The partition dimension (dim 0) is the exception, and both its ``stride`` and its
    ``count`` must be Python ``int`` values, so put the dynamic slots on a free
    dimension.

    :param dst: The destination tile to write the selected values to
    :param predicate: Tile that determines which value to select (on_true or on_false)
    :param on_true: Tile to select from when predicate is True
    :param on_false: Value to use when predicate is False, can be a scalar value or a vector tile of ``(on_true.shape[0], 1)``
    :param reduce_res: (optional) Tile to store reduction results, must have shape ``(on_true.shape[0], 1)``

        Pass ``None`` to keep the reduction result in the Vector Engine's internal
        accumulator without writing it out. This is useful when chaining multiple
        calls that reduce into the same accumulator — only the final call needs to
        pass a tile to retrieve the accumulated result.
    :param reduce_cmd: (optional) Control accumulator behavior using ``nisa.reduce_cmd`` values, defaults to idle
    :param reduce_op: (optional) Reduction operator to apply (only ``nl.maximum`` is supported)
    :param reverse_pred: (optional) Reverse the meaning of the predicate condition, defaults to False"""
    ...

def sendrecv(src: NkiTensor, dst: NkiTensor, send_to_rank, recv_from_rank, pipe_id=None, dma_engine=dma_engine.dma, name=None, priority=None):
    r"""Perform point-to-point communication between NeuronCores by sending and receiving
    data simultaneously using DMA engines.

    .. warning::

        This API is deprecated. Use :func:`nki.lnc.sendrecv` instead.

    When migrating to ``nki.lnc.sendrecv``, remove the ignored ``pipe_id`` argument.

    .. note::
      Available only on NeuronCore-v3 or newer.

    This instruction enables bidirectional data exchange between two NeuronCores
    within a Logical NeuronCore (LNC) configuration.
    The current NeuronCore sends its ``src`` tile to the ``dst`` location of the target
    NeuronCore specified by ``send_to_rank``,
    while simultaneously receiving data from ``recv_from_rank`` into its own ``dst``
    tile.

    The use case is when NeuronCores need to exchange data for distributed computation
    patterns, such as all-gather communication or other collective operations where
    cores need to coordinate their computations by exchanging tiles.

    This instruction is only allowed in NeuronCore-v3 or newer when
    `LNC (Logical NeuronCore) <https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-features/logical-neuroncore-config.html>`_
    degree 2 is enabled. The communication occurs between NeuronCores that share
    the same HBM stack within the LNC configuration. Therefore, ``send_to_rank``
    and ``recv_from_rank`` must be either 0 or 1.

    Sendrecv messages are paired across NeuronCore ranks positionally by program
    order: the Nth ``sendrecv`` on one rank rendezvous with the Nth ``sendrecv``
    on the peer rank. The compiler can reorder ``sendrecv`` ops, but applies
    the same order on every rank, so the pairing is unchanged.

    The ``dma_engine`` parameter specifies which DMA transfer mechanism to use:

    - ``nki.isa.dma_engine.dma`` (default): Uses the standard DMA engine with
      CoreBarrier synchronization.
      Can be triggered from any engine.
    - ``nki.isa.dma_engine.gpsimd_dma``: Uses the GpSimd Engine's internal DMA engine
      for low-latency SBUF-to-SBUF swaps in LNC=2. Implies GpSimd as the trigger
      engine. This mode restricts the data size per partition to not exceed:

       - 1024 bytes for 32-bit types
       - 512 bytes for 16-bit types
       - 256 bytes for 8-bit types

    **Constraints.**

    - ``src`` and ``dst`` tiles must both be in SBUF.
    - ``src`` and ``dst`` must have the same data type, but they can be any supported
      data types in NKI.
    - ``src`` and ``dst`` must have the same shape and layout.
    - ``src`` and ``dst`` must have the same partition dimension size and the same
      number of elements per partition.

    :param src: the source tile on the current NeuronCore to be sent to the target
        NeuronCore
    :param dst: the destination tile on the current NeuronCore where received data
        will be stored
    :param send_to_rank: rank ID of the target NeuronCore to send data to
    :param recv_from_rank: rank ID of the source NeuronCore to receive data from
    :param pipe_id: deprecated and ignored; exists only for backward compatibility.
    :param dma_engine: the DMA transfer mode; defaults to ``nki.isa.dma_engine.dma``
    :param name: (optional) name for the instruction.
    :param priority: DMA quality-of-service priority from 0 (highest) to 3 (lowest).
        Available on NeuronCore-v4 or newer. ``None`` uses the compiler default.
        Must be ``None`` when ``dma_engine=nki.isa.dma_engine.gpsimd_dma``.

    Example:

    Run the kernel with LNC degree 2 and input shape ``(2, 128, 64)``.
    On NeuronCore-v4 or newer, pass ``priority=0`` to select the highest priority.

    .. code-block:: python

        import nki
        import nki.isa as nisa
        import nki.language as nl
        import nki.lnc as lnc

        @nki.jit
        def sendrecv_kernel(src, priority=None, dma_engine=nisa.dma_engine.dma):
            rank = nl.program_id(0)
            tile = nl.ndarray(src.shape[1:], dtype=src.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=tile, src=src[rank])
            received = nl.ndarray(src.shape[1:], dtype=src.dtype, buffer=nl.sbuf)
            out = nl.ndarray(src.shape, dtype=src.dtype, buffer=nl.shared_hbm)
            lnc.sendrecv(
                src=tile,
                dst=received,
                send_to_rank=1 - rank,
                recv_from_rank=1 - rank,
                dma_engine=dma_engine,
                priority=priority,
            )
            nisa.dma_copy(dst=out[rank], src=received)
            return out"""
    ...

def sendrecv_compute(src: NkiTensor, dst: NkiTensor, send_to_rank, recv_from_rank, reduce_op, name=None, priority=None):
    r"""Perform point-to-point communication between NeuronCores and reduce the local
    and received tiles into a single result, using the DMA engine's reduction
    capability.

    .. warning::

        This API is deprecated. Use :func:`nki.lnc.sendrecv_compute` instead.

    .. note::
      Available only on NeuronCore-v3 or newer, when running with
      `LNC (Logical NeuronCore) <https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-features/logical-neuroncore-config.html>`_
      degree 2.

    This instruction combines a bidirectional data exchange (like ``nki.lnc.sendrecv``)
    with a reduction. The current NeuronCore sends its ``src`` tile to the target
    NeuronCore specified by ``send_to_rank``, simultaneously receives the peer
    tile from ``recv_from_rank``, and writes ``reduce_op(src, peer)`` to ``dst``.

    The use case is fusing an inter-core exchange with an element-wise reduction,
    such as cross-core all-reduce-style accumulation, without a separate
    ``nki.isa.tensor_tensor`` step after ``nki.lnc.sendrecv``.

    The communication is between the physical NeuronCores that make up the same
    Logical NeuronCore (LNC) and share an HBM stack, so this instruction requires
    an LNC degree of 2, and ``send_to_rank`` / ``recv_from_rank`` must be a valid
    rank within the LNC (0 or 1).

    The ``reduce_op`` parameter selects the reduction applied to the local ``src``
    and the peer tile. Supported operations are ``nl.add``, ``nl.maximum``,
    and ``nl.minimum``.

    **Constraints.**

    - ``src`` and ``dst`` tiles must be in the same memory space: both in SBUF or both
      in private HBM (mixing SBUF and HBM, or using shared HBM, is not supported).
    - ``src`` and ``dst`` must have the same data type.
    - ``src`` and ``dst`` must have the same shape and layout.
    - ``src`` and ``dst`` must have the same partition dimension size and the same
      number of elements per partition.

    :param src: the source tile on the current NeuronCore to be sent and reduced
    :param dst: the destination tile on the current NeuronCore where the reduced
        result is stored
    :param send_to_rank: rank ID of the target NeuronCore to send data to
    :param recv_from_rank: rank ID of the source NeuronCore to receive data from
    :param reduce_op: the reduction operation to apply: ``nl.add``, ``nl.maximum``, or
        ``nl.minimum``
    :param name: (optional) name for the instruction.
    :param priority: DMA quality-of-service priority from 0 (highest) to 3 (lowest).
        Available on NeuronCore-v4 or newer. ``None`` uses the compiler default.

    Example:

    Run the kernel with LNC degree 2 and input shape ``(2, 128, 64)``.
    On NeuronCore-v4 or newer, pass ``priority=0`` to select the highest priority.

    .. code-block:: python

        import nki
        import nki.isa as nisa
        import nki.language as nl
        import nki.lnc as lnc

        @nki.jit
        def sendrecv_compute_kernel(src, reduce_op=nl.add, priority=None):
            rank = nl.program_id(0)
            tile = nl.ndarray(src.shape[1:], dtype=src.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=tile, src=src[rank])
            reduced = nl.ndarray(src.shape[1:], dtype=src.dtype, buffer=nl.sbuf)
            out = nl.ndarray(src.shape, dtype=src.dtype, buffer=nl.shared_hbm)
            lnc.sendrecv_compute(
                src=tile,
                dst=reduced,
                send_to_rank=1 - rank,
                recv_from_rank=1 - rank,
                reduce_op=reduce_op,
                priority=priority,
            )
            nisa.dma_copy(dst=out[rank], src=reduced)
            return out"""
    ...

def register_alloc(x: int | None=None):
    r"""Allocate a virtual register and optionally initialize it with a value.

    .. warning::

        This API is deprecated. Use :func:`nki.isa.scalar_load` and a
        :class:`~nki.isa.NkiScalar`, which supports arithmetic and carries a
        dtype.

    Each engine sequencer (Tensor/Scalar/Vector/GpSimd/Sync Engine) within a NeuronCore maintains its own set of
    physical registers for scalar operations (64x 32-bit registers per engine sequencer in NeuronCore v2-v4).
    This API conceptually allocates a register within a virtual register space.
    Users do not need to explicitly free a register through nisa APIs. The NKI compiler
    handles physical register allocation (and deallocation) across the appropriate engine sequencers
    based on the dynamic program flow.

    NKI provides the following APIs to manipulate allocated registers:

    - ``nisa.register_move``: Move a constant integer or another register's value into a register
    - ``nisa.register_load``: Load a scalar (32-bit) value from HBM/SBUF into a register
    - ``nisa.register_store``: Store register contents to HBM/SBUF

    In the current NKI release, these registers are primarily used to specify dynamic loop boundaries and
    while loop conditions. The NKI compiler compiles such dynamic looping constructs to branching instructions
    executed by engine sequencers. For additional details, see
    :func:`nki.language.fori_loop` and :func:`nki.language.while_loop`. For more
    information on engine sequencer and its capabilities, see
    :doc:`Trainium/Inferentia2 architecture guide </nki/guides/architecture/trainium_inferentia2_arch>`.

    :param x: optional initialization value. Can be one of:

              - ``None`` (default): allocate an uninitialized register
              - ``int``: allocate a register initialized with this immediate integer value

    Example:

    Three ways to allocate a register initialized to zero:

    .. code-block:: python

        # Approach 1: Using an immediate value
        reg1 = nisa.register_alloc(0)

        # Approach 2: Two-step with register_load
        zero_tensor = nl.zeros([1, 1], dtype=nl.int32, buffer=nl.sbuf)
        reg2 = nisa.register_alloc(None)
        nisa.register_load(reg2, zero_tensor)"""
    ...

def register_move(dst, src):
    r"""Move a value into a virtual register.

    .. warning::

        This API is deprecated. Use :func:`nki.isa.scalar_load` and a
        :class:`~nki.isa.NkiScalar`, which supports arithmetic and carries a
        dtype.

    This instruction loads a value into the specified virtual register. The source can be
    either a compile-time constant integer or another virtual register.

    The virtual register system allows the NKI compiler to allocate physical registers across
    different engine sequencers as needed. See ``nisa.register_alloc`` for more details on
    virtual register allocation.

    This instruction operates on virtual registers only and does not access SBUF, PSUM, or HBM.

    :param dst: the destination virtual register (allocated via ``nisa.register_alloc``)
    :param src: source value - either a compile-time constant integer or a VirtualRegister

    Example:

    .. code-block:: python

        # Allocate a register and initialize it with a constant
        loop_count = nisa.register_alloc()
        nisa.register_move(loop_count, 10)  # Set register to 10

        # Copy from another register
        reg2 = nisa.register_alloc()
        nisa.register_move(reg2, loop_count)  # Copy value from loop_count"""
    ...

def register_load(dst, src: NkiTensor):
    r"""Load a scalar value from memory (HBM or SBUF) into a virtual register.

    .. warning::

        This API is deprecated. Use :func:`nki.isa.scalar_load` and a
        :class:`~nki.isa.NkiScalar`, which supports arithmetic and carries a
        dtype.

    This instruction reads a single scalar value (up to 32-bit) from a memory location (HBM or SBUF)
    and stores it in the specified virtual register. The source must be a NKI tensor with exactly
    one element (shape [1] or [1, 1]). This enables dynamic loading of values computed at
    runtime into registers for use in control flow operations.

    The virtual register system allows the NKI compiler to allocate physical registers across
    different engine sequencers as needed. See ``nisa.register_alloc`` for more details on
    virtual register allocation.

    ``src`` can be any valid NKI data type (see :ref:`nki-dtype`) except the
    packed MX x4 types (``nl.float8_e5m2_x4``, ``nl.float8_e4m3fn_x4``,
    ``nl.float4_e2m1fn_x4``), which are only defined for ``nisa.quantize_mx``
    and ``nisa.nc_matmul_mx``.

    :param dst: the destination virtual register (allocated via ``nisa.register_alloc``)
    :param src: the source tensor containing a single scalar value to load

    Example:

    .. code-block:: python

        # Load a computed value into a register
        computed_bound = nl.ones([1], dtype=nl.int32, buffer=nl.sbuf)  # bound of 1 in SBUF
        loop_reg = nisa.register_alloc()
        nisa.register_load(loop_reg, computed_bound)"""
    ...

def register_store(dst: NkiTensor, src):
    r"""Store the value from a virtual register into memory (HBM/SBUF).

    .. warning::

        This API is deprecated. Use :func:`nki.isa.scalar_load` and
        :func:`nki.isa.scalar_store`. :class:`~nki.isa.NkiScalar` supports
        arithmetic and carries a dtype.

    This instruction writes the scalar value (up to 32-bit) stored in a virtual register to a memory location
    (HBM or SBUF). The destination must be a tensor with exactly one element (shape [1] or [1, 1]).
    This enables saving register values back to memory for later use or for output purposes.

    The virtual register system allows the NKI compiler to allocate physical registers across
    different engine sequencers as needed. See ``nisa.register_alloc`` for more details on
    virtual register allocation.

    ``dst`` can be any valid NKI data type (see :ref:`nki-dtype`) except the
    packed MX x4 types (``nl.float8_e5m2_x4``, ``nl.float8_e4m3fn_x4``,
    ``nl.float4_e2m1fn_x4``), which are only defined for ``nisa.quantize_mx``
    and ``nisa.nc_matmul_mx``.

    :param dst: the destination tensor with a single element to store the register value
    :param src: the source virtual register (allocated via ``nisa.register_alloc``)

    Example:

    .. code-block:: python

        # Store a register value back to memory
        counter_reg = nisa.register_alloc(0)
        # ... perform operations that modify counter_reg ...
        result_tensor = nl.ndarray([1], dtype=nl.int32, buffer=nl.sbuf)
        nisa.register_store(result_tensor, counter_reg)"""
    ...

def scalar_load(src: NkiTensor, engine=None) -> NkiScalar:
    r"""Load a scalar value from a 1x1 tensor.

    Returns a :class:`~nki.isa.NkiScalar`, whose ``dtype`` matches ``src`` and
    fixes the width of every value derived from it. See that class for which
    operations each width supports, and :ref:`nki-scalar` for a walkthrough.

    Scalar loads operate on internal tiles in SBUF and HBM. You cannot use
    kernel input or output tensors with this API. For an input tile, use
    :func:`nki.isa.dma_copy` to copy the value into an internal tile before
    loading it. Kernel arguments and returned tensors cannot be used directly
    as ``src``; the same restriction applies to slices and views on such tiles.

    PSUM cannot be used with ``scalar_load`` either. Use
    :func:`nki.isa.tensor_copy` to copy a value from PSUM to SBUF before
    loading it.

    The source tensor must use ``nl.int32``, ``nl.uint32`` or ``nl.int64`` dtype.
    Unsigned scalars use unsigned comparisons and arithmetic modulo ``2**32``.

    Unlike the compute instructions, ``scalar_load`` accepts ``nl.int64``, and
    the value is not truncated. An int64 scalar can be written back with
    :func:`nki.isa.scalar_store`, and can be passed as ``scalar_offset`` to
    address an HBM tensor beyond the 4GB reach of a 32-bit byte offset. It
    cannot bound an :func:`nki.language.fori_loop`, because the loop's
    trip-count comparison has no 64-bit form.

    A signed scalar can be used as a ``scalar_offset`` argument to
    access-pattern methods for dynamic addressing, with one restriction: on an
    SBUF or PSUM operand the offset must be ``nl.int32``. On-chip buffers are
    megabytes, so a 64-bit offset there is rejected rather than silently
    narrowed.

    ``src`` must name exactly one element on one partition, which a 1x1 tile
    does, as does a 1x1 slice of a larger tile such as ``tile[0:1, 3:4]`` or an
    ``ap()`` whose counts are both 1. A source of several elements, or one
    spanning several partitions, will be rejected at this call.

    A ``scalar_offset`` on ``src`` is not supported, so the element to read is
    fixed while the kernel is built. Pass the offset to the access pattern of the
    instruction that consumes the scalar instead.

    By default the load runs on every engine and its result is available on all
    of them, which is what makes it the way to broadcast a value: one engine
    publishes with ``nisa.scalar_store(..., engine=...)`` and every engine reads
    it back. ``engine`` opts out of that -- the load runs on that one sequencer
    and the result is bound to it, so it can feed further scalar arithmetic and
    stores there, but not a loop bound, a loop-carried value, a condition, or an
    access pattern's ``scalar_offset``, stride or count.

    Args:
        src: An internal SBUF or HBM tile naming one element on one partition,
            with dtype ``nl.int32``, ``nl.uint32`` or ``nl.int64``.
        engine: the sequencer to run the load on, e.g. ``nisa.engine.sync``.
            Defaults to ``None``, meaning every engine.

    Returns:
        NkiScalar: The loaded scalar, with ``dtype`` matching ``src``.

    Example::

        buf = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=buf, src=src)
        idx = nisa.scalar_load(buf)
        idx = idx + 1  # arithmetic on the scalar"""
    ...

def scalar_store(dst: NkiTensor, value: NkiScalar, engine=None) -> None:
    r"""Store a scalar value to a 1x1 tensor in memory.

    Scalar stores operate on internal tiles in SBUF and HBM. You cannot use
    kernel input or output tensors with this API. For an output tile, store
    the scalar in an internal tile and then use :func:`nki.isa.dma_copy` to
    copy the result to the output tensor. Kernel arguments and returned
    tensors cannot be used directly as ``dst``; the same restriction applies
    to slices and views on such tiles.

    PSUM cannot be used with ``scalar_store`` either. Use
    :func:`nki.isa.tensor_copy` to copy a stored value from SBUF to PSUM.

    Like :func:`nki.isa.scalar_load`, this accepts ``nl.int64`` as well as
    ``nl.int32`` and ``nl.uint32``.

    ``dst`` must have the same dtype as ``value``. A 32-bit scalar cannot be
    stored into an ``nl.int64`` tile, nor a 64-bit scalar into an ``nl.int32``
    one, so store at the scalar's own width.

    ``value`` must be a :class:`~nki.isa.NkiScalar`.

    ``dst`` must name exactly one element, as ``src`` must for
    :func:`nki.isa.scalar_load`, so a 1x1 slice such as ``tile[0:1, 2:3]`` works
    and a wider destination will be rejected at this call.

    Always pass ``engine``; storing without it is discouraged. Without
    ``engine`` the store is replicated onto every sequencer the kernel uses:
    each one writes the same value to ``dst``, the next instruction that reads
    ``dst`` waits for all of those writes, and ``value`` has to be available on
    every engine, so a value bound to one sequencer is rejected.

    With ``engine`` only that sequencer writes ``dst``, and ``value`` only has
    to exist there: it may be bound to that engine or available on all of
    them, and a value bound to a different engine is an error.

    Args:
        dst: An internal SBUF or HBM tile naming one element, with dtype
            ``nl.int32``, ``nl.uint32`` or ``nl.int64``, matching the dtype
            of ``value``.
        value: A :class:`~nki.isa.NkiScalar` to store.
        engine: the sequencer to run the store on, e.g. ``nisa.engine.sync``.
            Defaults to ``None``, meaning every engine, which is discouraged;
            see above.

    Example::

        out_buf = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.scalar_store(out_buf, result, engine=nisa.engine.sync)"""
    ...

def scalar_alu(data1: NkiScalar | int, data2: NkiScalar | int, op, name=None):
    r"""Apply a binary integer operation to two scalar values.

    Each operand is a :class:`~nki.isa.NkiScalar` or a Python ``int``.
    Arithmetic preserves the scalar's dtype. When both operands
    are Python ints, the operation is evaluated at compile time and returns a
    Python ``int`` for arithmetic or ``bool`` for a comparison, without emitting
    an instruction.

    Overloaded Python operators on NkiScalars are equivalent to this API and
    are preferred when available. For example, ``a + b`` is equivalent to
    ``nisa.scalar_alu(a, b, op=nl.add)``.

    Supported arithmetic operations are ``nl.add``, ``nl.subtract``, ``nl.multiply``,
    ``nl.divide``, ``nl.fmod``, ``nl.maximum`` and ``nl.minimum``.
    ``nl.divide`` performs integer division rounded toward zero; ``nl.fmod``
    returns the remainder with the sign of ``data1``. For example, dividing
    ``-17`` by ``4`` gives ``-4``, with remainder ``-1``.

    Comparison operations are ``nl.less``, ``nl.less_equal``, ``nl.greater``,
    ``nl.greater_equal``, ``nl.equal`` and ``nl.not_equal``. A comparison involving
    a NkiScalar returns a ``nl.int32`` NkiScalar containing 1 when true or 0 when
    false. The result supports scalar arithmetic, stores, loop bounds and access
    pattern offsets. It cannot be used as a Python ``if`` or ``while`` condition.

    **Data types.**

    Scalars must have the same width and signedness. ``nl.int32`` and
    ``nl.uint32`` support every operation;
    ``nl.int64`` supports only add, subtract and multiply. A Python int
    combined with a NkiScalar must fit the scalar's dtype. Add, subtract and
    multiply wrap at the scalar's width; arithmetic on two Python ints is
    unbounded.

    **Constraints.**

    Tensor operands are not supported. Division and remainder require a nonzero
    divisor; signed division overflow is unsupported for NkiScalar operands.
    Operands are evaluated in the order ``data1 op data2``. This API is
    available with the tracer frontend and :func:`nki.simulate`.

    **Engines.**

    The result is bound to the sequencer an operand is bound to, if any (see
    :class:`~nki.isa.NkiScalar`). Operands bound to two different sequencers
    are an error.

    :param data1: Left operand, a NkiScalar or Python int.
    :param data2: Right operand, a NkiScalar or Python int.
    :param op: One of the supported ``nki.language`` binary operations.
    :param name: Optional instruction name. Ignored when both operands are
        Python ints.
    :return: A new NkiScalar, or a Python int or bool when both operands are ints.

    Examples:

    .. code-block:: python

        value = nisa.scalar_load(buf, engine=nisa.engine.sync)
        # Prefer overloaded Python operators when available.
        incremented = value + 1
        scaled = incremented * 3
        # Equivalent explicit ISA calls:
        # incremented = nisa.scalar_alu(value, 1, op=nl.add)
        # scaled = nisa.scalar_alu(incremented, 3, op=nl.multiply)
        out_buf = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        # scaled is bound to sync, like value.
        nisa.scalar_store(out_buf, scaled, engine=nisa.engine.sync)"""
    ...

def nc_find_index8(dst: NkiTensor, data: NkiTensor, vals: NkiTensor, name=None):
    r"""Find indices of the 8 given vals in each partition of the data tensor.

    This instruction first loads the 8 values,
    then loads the data tensor and outputs the indices (starting at 0) of the first
    occurrence of each value in the data tensor, for each partition. Each index is a
    position in the iteration order of the access pattern: 0 is the first element
    that the pattern visits, not column 0 of the tile.

    The ``data`` tensor can have at most four free dimensions (maximum rank 5),
    while ``dst`` and ``vals`` can have at most two free dimensions (maximum rank 3).
    These ranks include the partition dimension. The data tensor must have between
    8 and 16,384 elements per partition. The vals tensor must have exactly 8 elements per partition.
    The output will contain exactly 8 elements per partition and will be uint16 or
    uint32 type. Default output type is uint32.

    If a value in the vals tensor is not present in the data tensor, its
    output slot is set to an all-ones sentinel (``0xFFFFFFFF`` for uint32,
    ``0xFFFF`` for uint16).

    If provided, a mask is applied only to the data tensor.

    **Dynamic access patterns.**

    ``data`` may carry a dynamic access pattern built with
    :meth:`nki.language.NkiTensor.ap`, whose ``stride`` and ``count`` slots hold a
    :class:`nki.isa.NkiScalar` read at runtime. ``dst`` and ``vals`` must be static,
    with no register-bound ``stride`` or ``count``. The partition dimension (dim 0)
    of ``data`` is also an exception: both its ``stride`` and its ``count`` must be
    Python ``int`` values, so put the dynamic slots on a free dimension.

    :param dst: a 2D tile containing indices (uint16 or uint32) of the 8 values in each partition with shape [par_dim, 8]
    :param data: the data tensor to find indices from
    :param vals: tensor containing the 8 values per partition whose indices will be found"""
    ...

def nc_match_replace8(dst: NkiTensor, data: NkiTensor, vals: NkiTensor, imm: float, dst_idx: NkiTensor | None=None, name=None):
    r"""Replace first occurrence of each value in ``vals`` with ``imm`` in ``data``
    using the Vector engine and return the replaced tensor. If ``dst_idx``
    tile is provided, the indices of the matched values are written to ``dst_idx``.

    Behavior with duplicate vals: when ``vals`` contains the same value multiple
    times within a partition, the instruction processes ``vals`` in reverse
    order (``i = 7, 6, ..., 0``), so each occurrence of a duplicate in ``data``
    is paired with a distinct column of ``dst_idx``. The first matched data
    position (smallest input-position index) is written to the highest
    ``dst_idx`` slot among the duplicates, and subsequent occurrences fill
    lower slots in descending order. For example, with
    ``data = [1, 2, 3, 4, 8, 8, 8, 8, 8, 8, 8]`` and
    ``vals = [3, 8, 8, 8, 8, 8, 8, 8]``, ``dst_idx`` is
    ``[2, 10, 9, 8, 7, 6, 5, 4]``: column 0 holds the unique match for
    ``vals[0] = 3`` at position 2, and the seven duplicate ``8`` values are
    paired with their seven matching positions ``[4, 5, 6, 7, 8, 9, 10]`` in
    descending order across columns 1-7. This duplicate-vals tie-break is the
    opposite of :func:`nc_find_index8`, which pairs duplicate vals with their
    matching positions in ascending order across ``dst_idx`` columns.

    The ``data``, ``dst``, and optional ``dst_idx`` tensors can have at most four
    free dimensions (maximum rank 5). ``vals`` can have at most two free dimensions
    (maximum rank 3). These ranks include the partition dimension.

    :param dst: output tile with replaced values
    :param data: the data tensor to search and replace in
    :param vals: tensor containing the 8 values per partition to match
    :param imm: the immediate float value to replace matched values with
    :param dst_idx: optional tile to store indices of matched values"""
    ...

def nonzero_with_count(dst: NkiTensor, src: NkiTensor, index_offset=0, padding_val=-1, name=None):
    r"""Find indices of nonzero elements in an input tensor and their total count using GpSimd Engine.

    .. note::

      Available only on NeuronCore-v3 and newer.

    NOTE: this instruction only operates on partitions [0, 16, 32, ..., 112] of the input tile
    and writes to partitions [0, 16, 32, ..., 112] of the destination tile. The data in other
    partitions of the destination tile are not modified, including the last 'extra' slot for count.

    This behavior is due to the physical connectivity of GpSimd engine. Each of the eight GpSimd cores
    connects to 16 contiguous SBUF partitions (e.g., core[0] connects to partitions[0:16]).
    In nonzero_with_count, each GpSimd core reads from and writes to its 0-th partition only.

    This instruction takes an input array and produces an output array containing the indices of all
    nonzero elements, followed by padding values, and ending with the count of nonzero elements found.

    The output tensor has one more element in the free dimension than the input tensor:

    - **First N elements**: 0-indexed positions of nonzero elements, offset by ``index_offset``
    - **Next T-N elements**: Filled with ``padding_val``
    - **Last element**: Count ``N`` of nonzero elements found

    The ``index_offset`` parameter is useful when processing arrays in tiles, allowing
    indices to be relative to the original array position rather than the tile.

    Example for one partition of the tensor:

    .. code-block::

        Input array (T=8): [0, 1, 1, 0, 0, 1, 0, 0]
        index_offset = 16
        padding_val = -1

        Output (T+1=9): [17, 18, 21, -1, -1, -1, -1, -1, 3]

        Where:

        - 17, 18, 21 are the indices (1, 2, 5) plus offset 16
        - -1 is the padding value for unused slots
        - 3 is the count of nonzero elements

    **Constraints**

    - Supported arch versions: NeuronCore-v3+.
    - Supported engines: GpSimd.
    - Parameters ``src``, ``dst`` must have the same number of elements in the partition dimension.
    - Destination tensor must have exactly 1 more element than the source tensor in the free dimension.
    - Only accesses the 0-th partition for each GpSimd core (i.e., [0, 16, 32, ..., 112]).
    - ``src`` must be in SBUF with dtype float32 or int32.
    - ``dst`` must be in SBUF with dtype int32.
    - ``index_offset`` and ``padding_val`` must be int32.
    - ``src`` and ``dst`` can have at most three free dimensions (maximum rank 4,
      including the partition dimension).

    :param src: Input tensor to find nonzero indices from. Only partitions [0, 16, 32, ..., 112] are read from. Supported buffers: SBUF. Supported dtypes: float32, int32.
    :param dst: Output tensor containing nonzero indices, padding, and count. Only partitions [0, 16, 32, ..., 112] are written to. It must have one extra element than src in the free dimension. Supported buffers: SBUF. Supported dtypes: int32.
    :param index_offset: Offset to add to the found indices (useful for tiled processing). Supported dtypes: int32.
    :param padding_val: Value to use for padding unused output elements. Supported dtypes: int32.

    **Behavior**

    .. code-block:: python

        # Find all nonzero elements in input
        nonzero_indices = []
        for i in range(len(input_array)):
            if input_array[i] != 0:
                nonzero_indices.append(i + index_offset)

        # Build output array
        output = []
        # Add found indices
        for idx in nonzero_indices:
            output.append(idx)
        # Add padding for remaining slots
        for _ in range(len(input_array) - len(nonzero_indices)):
            output.append(padding_val)
        # Add count as last element
        output.append(len(nonzero_indices))

    **Example**

    .. code-block:: python

        def nonzero_with_count_kernel(in_tensor):
            in_shape = in_tensor.shape
            assert len(in_tensor.shape) == 2, "expected 2D tensor"

            in_tile = nl.ndarray(in_shape, dtype=in_tensor.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=in_tile, src=in_tensor)

            out_tile = nl.ndarray((in_shape[0], in_shape[1] + 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.nonzero_with_count(dst=out_tile, src=in_tile, index_offset=0, padding_val=-1)

            out_tensor = nl.ndarray(out_tile.shape, dtype=out_tile.dtype, buffer=nl.hbm)
            nisa.dma_copy(dst=out_tensor, src=out_tile)

            return out_tensor"""
    ...

def topk(val_dst: NkiTensor, idx_dst: NkiTensor, src: NkiTensor, n, sorted=False, name=None):
    r"""Find the k largest values and their indices in each 16-partition group using GpSIMD Engine.

    Each **group of 16 partitions** operates independently on its own data.
    Within a group the source is read in a snake layout: elements 0..15 fill
    partitions 0..15 at free-dim position 0, elements 16..31 fill position 1,
    and so on. The parameter ``n`` gives the number of active BF16 elements in
    one snake; storage slots past ``n`` are ignored. A tile with 128 partitions
    therefore holds 8 independent top-k problems, solved by one instruction.

    For each group, the instruction selects the top-k elements by value from that
    group's own data and writes:

    - ``val_dst``: the k largest values (BF16)
    - ``idx_dst``: the original 0-based indices of those values (uint32)

    ``k`` -- the number of results -- is not a parameter. It is exactly the
    per-partition free size of ``val_dst``: to ask for the top 64, pass a
    ``val_dst`` whose free dimension is 64.

    Results are written in the same snake layout as the input, so result ``j`` of a
    group lands at partition ``j % 16``, free-dim position ``j // 16``, and
    ``idx_dst`` holds indices into that group's own snake (0..n-1). All ``k``
    results therefore fit in the first ``ceil(k / 16)`` free-dim positions (for
    ``k = 64``, positions 0..3):

    - Positions ``0 .. ceil(k/16) - 1`` are written. The hardware writes each
      position across all 16 partitions at once, so when ``k`` is not a multiple of
      16 the last one carries ``16*ceil(k/16) - k`` slots of unspecified data,
      which may include NaN.
    - Positions ``ceil(k/16) .. k - 1`` are **never written**. They exist only
      because ``k`` is read from the free dimension; a narrower tile would simply
      request a smaller ``k``.

    Read only the first ``k`` results, using the mapping above.

    By default (``sorted=False``) the k results are written in an **unspecified
    order** -- the selected set is well defined, but the order within
    ``val_dst``/``idx_dst`` must not be relied upon. Pass ``sorted=True`` to get
    each group's results ordered descending by value; ``val_dst`` and ``idx_dst``
    are reordered consistently, so ``idx_dst[j]`` always remains the source index
    of ``val_dst[j]``. The sort is not stable: ties between equal values may
    resolve in any order. Sorting costs slightly more than the unsorted path and
    restricts k to at most 8192.

    NaN input is undefined behavior: a NaN may appear in the output even though
    NaN never compares greater than any value. Mask or replace NaN before calling
    topk. The CPU simulator warns when it sees NaN input.

    The source and outputs must be in SBUF. The source must be BF16.

    **Estimated instruction cost:**

    ``4*n + k`` GpSIMD Engine cycles per instruction. The 16-partition groups
    execute in parallel, one per GpSIMD core, so activating more of them does not
    add cycles.

    - ``n`` is the number of active BF16 elements in one 16-partition input snake
    - ``k`` is the number of top elements to select (= ``val_dst`` free dim)

    **Constraints:**

    - Source must be BF16 in SBUF.
    - ``val_dst`` must be BF16 in SBUF with shape ``[par_dim, k]``.
    - ``idx_dst`` must be uint32 in SBUF with shape ``[par_dim, k]``.
    - 8 <= n < 65536
    - 1 <= k <= 16384 and k <= n
    - k <= 8192 when ``sorted=True``
    - src free dim >= ceil(n / 16)
    - partition dim must be a multiple of 16
    - ``src`` can have at most three free dimensions (maximum rank 4); ``val_dst``
      and ``idx_dst`` can have at most two free dimensions (maximum rank 3). These
      ranks include the partition dimension.

    :param val_dst: Output tile for the top-k values (BF16), shape [par_dim, k].
    :param idx_dst: Output tile for the top-k indices (uint32), shape [par_dim, k].
    :param src: Source tile containing the input snake (BF16), shape [par_dim, src_x].
    :param n: Number of active BF16 elements in each 16-partition input snake.
    :param sorted: If True, sort the outputs of each 16-partition group descending
        by value. Defaults to False, which leaves the output order unspecified.

    **Example**

    .. code-block:: python

        import nki
        import nki.isa as nisa
        import nki.language as nl
        import numpy as np
        import pytest

        @nki.jit
        def topk_sorted_kernel(in_tensor):
            '''Select the 8 largest of 42 values per 16-partition group, sorted descending.'''
            par_dim = in_tensor.shape[0]
            n = 42  # number of active BF16 elements in the snake
            src_x = (n + 15) // 16  # = 3 columns; the 48 - 42 = 6 trailing slots are ignored
            k = 8

            src = nl.ndarray((par_dim, src_x), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=src, src=in_tensor)

            val_dst = nl.ndarray((par_dim, k), dtype=nl.bfloat16, buffer=nl.sbuf)
            idx_dst = nl.ndarray((par_dim, k), dtype=nl.uint32, buffer=nl.sbuf)
            nisa.topk(val_dst=val_dst, idx_dst=idx_dst, src=src, n=n, sorted=True)

            # The k results land in the first ceil(k/16) = 1 free-dim position: result j at
            # partition j % 16, position j // 16. Kernel outputs must live in shared_hbm.
            val_out = nl.ndarray((par_dim, k), dtype=nl.bfloat16, buffer=nl.shared_hbm)
            idx_out = nl.ndarray((par_dim, k), dtype=nl.uint32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=val_out, src=val_dst)
            nisa.dma_copy(dst=idx_out, src=idx_dst)
            return val_out, idx_out"""
    ...
