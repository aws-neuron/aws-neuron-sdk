"""A kernel that reuses SBUF tiles across loop iterations, for split_reused_buffers."""

# NKI_EXAMPLE_SPLIT_REUSED_BUFFERS_BEGIN
import nki
import nki.isa as nisa
import nki.language as nl
from nki.compiler import Allocation, CompileConfig


@nki.jit(
    compile_config=CompileConfig(
        allocation=Allocation.LINEAR, split_reused_buffers=True
    )
)
def split_reused_kernel(x):
    """out = 1 / x, streamed through SBUF 128 rows at a time."""
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    tile = nl.ndarray((128, x.shape[1]), dtype=x.dtype, buffer=nl.sbuf)
    res = nl.ndarray((128, x.shape[1]), dtype=x.dtype, buffer=nl.sbuf)
    for i in range(x.shape[0] // 128):
        nisa.dma_copy(dst=tile, src=x[i * 128 : (i + 1) * 128, :])
        nisa.reciprocal(dst=res, data=tile)
        nisa.dma_copy(dst=out[i * 128 : (i + 1) * 128, :], src=res)
    return out


# NKI_EXAMPLE_SPLIT_REUSED_BUFFERS_END
