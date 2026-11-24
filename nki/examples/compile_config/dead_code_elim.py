"""A kernel with an instruction whose output nothing reads, for dead_code_elim."""

# NKI_EXAMPLE_DEAD_CODE_ELIM_BEGIN
import nki
import nki.isa as nisa
import nki.language as nl
from nki.compiler import Allocation, CompileConfig, OptLevel


@nki.jit(
    compile_config=CompileConfig(allocation=Allocation.LINEAR, opt_level=OptLevel.O2)
)
def unused_reciprocal_kernel(x):
    """out = x. The reciprocal is never read, so the compiler removes it."""
    tile = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=tile, src=x)
    unused = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
    nisa.reciprocal(dst=unused, data=tile)
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=tile)
    return out


# NKI_EXAMPLE_DEAD_CODE_ELIM_END
