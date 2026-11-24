"""A kernel that zero-pads a 2-byte tile, for element_widening."""

# NKI_EXAMPLE_ELEMENT_WIDENING_BEGIN
import nki
import nki.isa as nisa
import nki.language as nl
from nki.compiler import Allocation, CompileConfig


@nki.jit(
    compile_config=CompileConfig(allocation=Allocation.LINEAR, element_widening=True)
)
def element_widening_kernel(x):
    """out = x with 512 zero columns appended, for a (128, 512) float16 x."""
    out = nl.ndarray((128, 1024), dtype=x.dtype, buffer=nl.shared_hbm)

    tile = nl.ndarray((128, 512), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=tile, src=x)

    # Both instructions move 2-byte elements; element_widening runs each of
    # them on half as many 4-byte elements.
    padded = nl.ndarray((128, 1024), dtype=x.dtype, buffer=nl.sbuf)
    nisa.memset(dst=padded, value=0.0)
    nisa.tensor_copy(dst=padded[:, 0:512], src=tile)

    nisa.dma_copy(dst=out, src=padded)
    return out


# NKI_EXAMPLE_ELEMENT_WIDENING_END
