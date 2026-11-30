"""A kernel that reads one runtime index in several instructions, for register_load_reuse."""

# NKI_EXAMPLE_REGISTER_LOAD_REUSE_BEGIN
import nki
import nki.isa as nisa
import nki.language as nl
from nki.compiler import Allocation, CompileConfig


@nki.jit(
    compile_config=CompileConfig(
        allocation=Allocation.LINEAR,
        scheduling=True,
        register_load_reuse=True,
    )
)
def exp_of_entry(table, entry):
    """out = exp(table[:, entry[0, 0], :]) for a table of shape (128, 4, 512)."""
    index = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=index, src=entry)
    table_sb = nl.ndarray(table.shape, dtype=table.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=table_sb, src=table)

    # Each activation reads `table_sb` at the runtime index held in `index`, so
    # each needs the index in a register. With register_load_reuse, the four
    # activations share one register load.
    selected = table_sb.select(1, index)
    result = nl.ndarray((128, 512), dtype=table.dtype, buffer=nl.sbuf)
    for j in range(4):
        cols = slice(j * 128, (j + 1) * 128)
        nisa.activation(dst=result[:, cols], op=nl.exp, data=selected[:, cols])

    out = nl.ndarray((128, 512), dtype=table.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=result)
    return out


# NKI_EXAMPLE_REGISTER_LOAD_REUSE_END
