"""A kernel that loads the same weight tile twice, for dma_copy_elim."""

# NKI_EXAMPLE_DMA_COPY_ELIM_BEGIN
import nki
import nki.isa as nisa
import nki.language as nl
from nki.compiler import Allocation, CompileConfig


@nki.jit(
    compile_config=CompileConfig(allocation=Allocation.LINEAR, dma_copy_elim=True)
)
def dma_copy_elim_kernel(w):
    """out = 1 / w + w, in two stages that each load w."""
    out = nl.ndarray(w.shape, dtype=w.dtype, buffer=nl.shared_hbm)

    # Stage 1 loads w and computes 1 / w.
    a = nl.ndarray(w.shape, dtype=w.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=a, src=w)
    inv = nl.ndarray(w.shape, dtype=w.dtype, buffer=nl.sbuf)
    nisa.reciprocal(dst=inv, data=a)

    # Stage 2 loads w again. dma_copy_elim removes this load and reads a.
    b = nl.ndarray(w.shape, dtype=w.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=b, src=w)
    nisa.tensor_tensor(dst=inv, data1=inv, data2=b, op=nl.add)

    nisa.dma_copy(dst=out, src=inv)
    return out


# NKI_EXAMPLE_DMA_COPY_ELIM_END
