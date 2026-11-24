"""Tensor indirection examples for the NKI tensor indirection deep dive."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

P, F, NUM_ELEM = 128, 512, 64


# NKI_EXAMPLE_TI_INDEX_BEGIN
def make_index(offsets, num_partitions):
    """Build a (num_partitions, K) uint16 index that gives every partition
    the same offsets. Offset i goes to row i % 16 and column i // 16 of
    each group of 16 partitions."""
    offsets = np.asarray(offsets, dtype=np.uint16)
    k = (len(offsets) + 15) // 16
    group = np.zeros((16, k), dtype=np.uint16)
    for i, offset in enumerate(offsets):
        group[i % 16, i // 16] = offset
    return np.tile(group, (num_partitions // 16, 1))
# NKI_EXAMPLE_TI_INDEX_END


# NKI_EXAMPLE_TI_GATHER_BEGIN
@nki.jit
def gather_columns(data_hbm, index_hbm):
    data = nl.load(data_hbm)    # (128, 512) float32
    index = nl.load(index_hbm)  # (128, 4) uint16
    result = nl.ndarray((P, NUM_ELEM), dtype=nl.float32, buffer=nl.sbuf)

    # Gather: column i of `cols` is column offset[i] of `data`.
    cols = data.indirect(index, num_elem=NUM_ELEM)
    nisa.tensor_copy(dst=result, src=cols, engine=nisa.engine.vector)

    out = nl.ndarray((P, NUM_ELEM), dtype=nl.float32, buffer=nl.shared_hbm)
    nl.store(out, value=result)
    return out
# NKI_EXAMPLE_TI_GATHER_END


# NKI_EXAMPLE_TI_SCATTER_BEGIN
@nki.jit
def scatter_columns(data_hbm, index_hbm, values_hbm):
    data = nl.load(data_hbm)      # (128, 512) float32
    index = nl.load(index_hbm)    # (128, 4) uint16
    values = nl.load(values_hbm)  # (128, 64) float32

    # Scatter: column i of `values` goes to column offset[i] of `data`.
    # The other columns of `data` do not change.
    cols = data.indirect(index, num_elem=NUM_ELEM)
    nisa.tensor_copy(dst=cols, src=values, engine=nisa.engine.vector)

    out = nl.ndarray((P, F), dtype=nl.float32, buffer=nl.shared_hbm)
    nl.store(out, value=data)
    return out
# NKI_EXAMPLE_TI_SCATTER_END


# NKI_EXAMPLE_TI_UPDATE_BEGIN
@nki.jit
def scale_columns(data_hbm, index_hbm):
    data = nl.load(data_hbm)    # (128, 512) float32
    index = nl.load(index_hbm)  # (128, 4) uint16

    # Gather and scatter: read columns offset[i] of `data`, multiply them
    # by 2, and write them back to the same columns.
    cols = data.indirect(index, num_elem=NUM_ELEM)
    nisa.tensor_scalar(dst=cols, data=cols, op0=nl.multiply, operand0=2.0,
                       engine=nisa.engine.vector)

    out = nl.ndarray((P, F), dtype=nl.float32, buffer=nl.shared_hbm)
    nl.store(out, value=data)
    return out
# NKI_EXAMPLE_TI_UPDATE_END


# NKI_EXAMPLE_TI_MATMUL_BEGIN
@nki.jit
def matmul_gathered_moving(stationary_hbm, moving_hbm, index_hbm):
    stationary = nl.load(stationary_hbm)  # (128, 128) float16, [K, M]
    moving = nl.load(moving_hbm)          # (128, 512) float16, [K, F]
    index = nl.load(index_hbm)            # (128, 4) uint16

    # The Tensor Engine needs index rows that repeat every 16 partitions,
    # which make_index gives.
    moving_cols = moving.indirect(index, num_elem=NUM_ELEM)  # [K, N=64]

    result_psum = nl.ndarray((P, NUM_ELEM), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=result_psum, stationary=stationary, moving=moving_cols)

    result = nl.ndarray((P, NUM_ELEM), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=result, src=result_psum)
    out = nl.ndarray((P, NUM_ELEM), dtype=nl.float32, buffer=nl.shared_hbm)
    nl.store(out, value=result)
    return out
# NKI_EXAMPLE_TI_MATMUL_END


if __name__ == "__main__":
    # NKI_EXAMPLE_TI_RUN_BEGIN
    rng = np.random.default_rng(0)
    offsets = rng.permutation(F)[:NUM_ELEM]  # 64 different columns, any order
    index = make_index(offsets, P)           # shape (128, 4)
    data = rng.standard_normal((P, F)).astype(np.float32)

    gathered = nki.simulate(gather_columns)(data, index)
    assert np.array_equal(gathered, data[:, offsets])
    # NKI_EXAMPLE_TI_RUN_END
