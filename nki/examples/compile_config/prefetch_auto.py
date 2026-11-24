"""A kernel with a DMA load destination and a prefetch=True tensor, for prefetch_auto."""

# NKI_EXAMPLE_PREFETCH_AUTO_BEGIN
import nki
import nki.isa as nisa
import nki.language as nl
from nki.compiler import Allocation, CompileConfig


@nki.jit(
    compile_config=CompileConfig(allocation=Allocation.LINEAR, prefetch_auto=True)
)
def prefetch_hint_kernel(x):
    """out = 1 / x + 1."""
    loaded = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=loaded, src=x)
    computed = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf, prefetch=True)
    nisa.reciprocal(dst=computed, data=loaded)
    result = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=result, data=computed, op0=nl.add, operand0=1.0)
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=result)
    return out


# NKI_EXAMPLE_PREFETCH_AUTO_END
