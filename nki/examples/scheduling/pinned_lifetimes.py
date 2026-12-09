"""Swap complete lifetimes of two buffers pinned to the same SBUF address."""

# NKI_EXAMPLE_PINNED_LIFETIMES_BEGIN
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def swap_pinned_lifetimes(
    x: nl.NkiTensor, y: nl.NkiTensor
) -> tuple[nl.NkiTensor, nl.NkiTensor]:
    out_a = nl.ndarray(x.shape, x.dtype, buffer=nl.shared_hbm)
    out_b = nl.ndarray(y.shape, y.dtype, buffer=nl.shared_hbm)
    a = nl.ndarray((128, 16), nl.float32, buffer=nl.sbuf, address=(0, 3040))
    b = nl.ndarray((128, 16), nl.float32, buffer=nl.sbuf, address=(0, 3040))
    load_a = nisa.dma_copy(dst=a, src=x, name="load_a")
    nisa.dma_copy(dst=out_a, src=a, name="store_a")
    load_b = nisa.dma_copy(dst=b, src=y, name="load_b")
    store_b = nisa.dma_copy(dst=out_b, src=b, name="store_b")
    load_b.schedule_before(load_a)
    store_b.schedule_after(load_b)
    return out_a, out_b
# NKI_EXAMPLE_PINNED_LIFETIMES_END
