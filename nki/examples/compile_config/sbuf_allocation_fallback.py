"""A kernel that fits in trn2 SBUF only with a strategy more compact than RING,
for sbuf_allocation_fallback."""

# NKI_EXAMPLE_SBUF_ALLOCATION_FALLBACK_BEGIN
import nki
import nki.isa as nisa
import nki.language as nl
from nki.compiler import Allocation, CompileConfig

# Widths in float32 columns. trn2 SBUF holds about 53,000 per partition.
A, B, D, E = 17408, 11776, 11776, 20480


@nki.jit(
    compile_config=CompileConfig(
        allocation=Allocation.LINEAR,
        sbuf_allocation_fallback=False,
        nki_alloc_fallback=False,
    )
)
def fragmenting_kernel(x):
    """out = x, for x of shape (128, E)."""
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    a = nl.ndarray((128, A), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=a, src=x[:, :A])
    b = nl.ndarray((128, B), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=b, src=x[:, :B])
    # The last read of a: its SBUF is free from here on.
    nisa.dma_copy(dst=out[:, :A], src=a)
    d = nl.ndarray((128, D), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=d, src=x[:, :D])
    e = nl.ndarray((128, E), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=e, src=x)
    nisa.dma_copy(dst=out[:, :B], src=b)
    nisa.dma_copy(dst=out[:, :D], src=d)
    nisa.dma_copy(dst=out, src=e)
    return out


# NKI_EXAMPLE_SBUF_ALLOCATION_FALLBACK_END
