"""A kernel whose next load overlaps compute on the current tile only with prefetch_auto."""

# NKI_EXAMPLE_PREFETCH_AUTO_OVERLAP_BEGIN
import nki
import nki.isa as nisa
import nki.language as nl
from nki.compiler import Allocation, AllocationMode, CompileConfig


@nki.jit(
    compile_config=CompileConfig(
        allocation=Allocation.LINEAR,
        scheduling=True,
        experimental_sbuf_allocation_mode=AllocationMode.FAST,
        prefetch_auto=True,
    )
)
def double_each_tile(x):
    """out[i] = 2 * x[i] for x of shape (n, 128, 512)."""
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    for i in range(x.shape[0]):
        # A separate tensor for each tile, so the load of tile i + 1 does not
        # have to overwrite tile i.
        tile = nl.ndarray((128, 512), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=tile, src=x[i])
        doubled = nl.ndarray((128, 512), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=doubled, data=tile, op0=nl.multiply, operand0=2.0)
        nisa.dma_copy(dst=out[i], src=doubled)
    return out


# NKI_EXAMPLE_PREFETCH_AUTO_OVERLAP_END
