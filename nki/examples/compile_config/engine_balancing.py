"""A kernel whose independent tensor_scalar instructions engine_balancing spreads."""

# NKI_EXAMPLE_ENGINE_BALANCING_BEGIN
import nki
import nki.isa as nisa
import nki.language as nl
from nki.compiler import Allocation, CompileConfig


@nki.jit(
    compile_config=CompileConfig(
        allocation=Allocation.LINEAR,
        scheduling=True,
        engine_balancing=True,
    )
)
def scale_four_ways(x):
    """out[k] = x * (k + 1) for k in 0..3, for x of shape (128, 512)."""
    x_tile = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_tile, src=x)

    out = nl.ndarray((4,) + x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    for k in range(4):
        # No engine=, so each multiply may run on Vector, Scalar or GpSimd.
        # Without engine_balancing all four run on Vector, one after another.
        scaled = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=scaled, data=x_tile, op0=nl.multiply, operand0=float(k + 1)
        )
        nisa.dma_copy(dst=out[k], src=scaled)
    return out


# NKI_EXAMPLE_ENGINE_BALANCING_END
