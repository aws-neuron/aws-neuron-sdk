"""A kernel whose PSUM to SBUF copy tensor_copy_elim removes."""

# NKI_EXAMPLE_TENSOR_COPY_ELIM_BEGIN
import nki
import nki.isa as nisa
import nki.language as nl
from nki.compiler import Allocation, CompileConfig


@nki.jit(
    compile_config=CompileConfig(
        allocation=Allocation.LINEAR,
        scheduling=True,
        tensor_copy_elim=True,
    )
)
def exp_of_matmul(a, b):
    """out = exp(a.T @ b) for a of shape (128, 128) and b of shape (128, 512)."""
    a_tile = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
    b_tile = nl.ndarray(b.shape, dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=a_tile, src=a)
    nisa.dma_copy(dst=b_tile, src=b)

    product = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=product, stationary=a_tile, moving=b_tile)

    # The copy only moves the matmul result out of PSUM. The activation can
    # read PSUM itself, so tensor_copy_elim removes the copy and the
    # activation reads `product` directly.
    product_sbuf = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=product_sbuf, src=product)

    result = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=result, op=nl.exp, data=product_sbuf)
    out = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=result)
    return out


# NKI_EXAMPLE_TENSOR_COPY_ELIM_END
