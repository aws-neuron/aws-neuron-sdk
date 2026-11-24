"""A kernel that selects its own compile flow through CompileConfig."""

# NKI_EXAMPLE_COMPILE_FLOW_BEGIN
import nki
import nki.isa as nisa
import nki.language as nl
from nki.compiler import Allocation, CompileConfig, OptLevel


@nki.jit(
    compile_config=CompileConfig(
        allocation=Allocation.LINEAR,
        scheduling=True,
        opt_level=OptLevel.O2,
    )
)
def add_one_per_tile(in_tensor):
    """out = in + 1, one (128, 512) tile at a time."""
    out = nl.ndarray(in_tensor.shape, dtype=in_tensor.dtype, buffer=nl.shared_hbm)
    for i in range(in_tensor.shape[0]):
        tile = nl.ndarray((128, 512), dtype=in_tensor.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=tile, src=in_tensor[i])
        result = nl.ndarray((128, 512), dtype=in_tensor.dtype, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=result, data=tile, op0=nl.add, operand0=1.0)
        nisa.dma_copy(dst=out[i], src=result)
    return out


# NKI_EXAMPLE_COMPILE_FLOW_END
