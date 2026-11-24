"""The CompileConfig of the compile configuration page's introduction."""

# NKI_EXAMPLE_COMPILE_CONFIG_INTRO_BEGIN
import nki
import nki.isa as nisa
import nki.language as nl
from nki.compiler import Allocation, CompileConfig


@nki.jit(
    compile_config=CompileConfig(allocation=Allocation.LINEAR, prefetch_auto=True)
)
def add_one_kernel(x):
    """out = x + 1."""
    tile = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=tile, src=x)
    result = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=result, data=tile, op0=nl.add, operand0=1.0)
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=result)
    return out


# NKI_EXAMPLE_COMPILE_CONFIG_INTRO_END
