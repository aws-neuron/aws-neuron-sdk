"""Direct and indirect tiled DMA transpose examples."""

import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def transpose_tiled(src):
    """Transpose each tile into its swapped output coordinate."""
    rows, cols = src.shape
    out = nl.ndarray((cols, rows), dtype=src.dtype, buffer=nl.shared_hbm)
    src_tiles = nl.tiles(src, tile_shape=(128, 128))
    out_tiles = nl.tiles(out, tile_shape=(128, 128))

    for i in range(src_tiles.shape[0]):
        for j in range(src_tiles.shape[1]):
            src_view = src_tiles[i, j]
            transposed_sbuf = nl.empty_like(
                src_view,
                buffer=nl.sbuf,
                transpose_axes=(1, 0),
            )
            nisa.dma_transpose(dst=transposed_sbuf.data, src=src_view.data)
            nisa.dma_copy(
                dst=out_tiles[j, i].data,
                src=transposed_sbuf.data,
            )
    return out


# NKI_EXAMPLE_TILED_GRID_TRANSPOSE_COALESCED_BEGIN
@nki.jit
def transpose_coalesced_single_store(src):
    """Transpose and write one complete tile row per DMA."""
    rows, cols = src.shape
    out = nl.ndarray((cols, rows), dtype=src.dtype, buffer=nl.shared_hbm)
    src_tiles = nl.tiles(src, tile_shape=(128, 128))
    out_tiles = nl.tiles(out, tile_shape=(128, 128))

    for i in range(src_tiles.shape[0]):
        src_row_view = src_tiles[i]
        transposed_sbuf = nl.empty_like(
            src_row_view,
            buffer=nl.sbuf,
            transpose_axes=(1, 0),
        )
        nisa.dma_transpose(dst=transposed_sbuf.data, src=src_row_view.data)
        nisa.dma_copy(
            dst=out_tiles[:, i].data,
            src=transposed_sbuf.data,
        )
    return out


# NKI_EXAMPLE_TILED_GRID_TRANSPOSE_COALESCED_END


# NKI_EXAMPLE_TILED_GRID_TRANSPOSE_BLOCK_ROW_BEGIN
@nki.jit
def transpose_block_row(src):
    """Transpose one complete row of ``(2, 2)`` tile blocks."""
    src_blocks = nl.blocks(
        src,
        tile_shape=(128, 128),
        block_shape=(2, 2),
    )
    src_row_view = src_blocks[0]
    transposed_sbuf = nl.empty_like(
        src_row_view,
        buffer=nl.sbuf,
        transpose_axes=(1, 0),
    )
    nisa.dma_transpose(
        dst=transposed_sbuf.data,
        src=src_row_view.data,
        axes=(3, 1, 2, 0),
    )

    out = nl.ndarray(
        (src.shape[1], 256),
        dtype=src.dtype,
        buffer=nl.shared_hbm,
    )
    out_blocks = nl.blocks(
        out,
        tile_shape=(128, 128),
        block_shape=(2, 2),
    )
    # The SBUF allocation traverses blocks before their interior tiles, while
    # the contiguous HBM output traverses tiles before blocks. permute swaps
    # those levels so one copy walks both sides in the same order.
    nisa.dma_copy(
        dst=out_blocks[:, 0].data,
        src=transposed_sbuf.data.permute((0, 2, 1, 3)),
    )
    return out


# NKI_EXAMPLE_TILED_GRID_TRANSPOSE_BLOCK_ROW_END


# NKI_EXAMPLE_TILED_GRID_TRANSPOSE_STREAMED_BEGIN
@nki.jit
def transpose_streamed(src):
    """Transpose each tile through a statically indexed double buffer."""
    rows, cols = src.shape
    out = nl.ndarray((cols, rows), dtype=src.dtype, buffer=nl.shared_hbm)
    src_tiles = nl.tiles(src, tile_shape=(128, 128))
    out_tiles = nl.tiles(out, tile_shape=(128, 128))

    for i in range(src_tiles.shape[0]):
        src_row_view = src_tiles[i, :]
        transposed_sbufs = nl.alloc_stream_buffers(
            src_row_view,
            buffer=nl.sbuf,
            dim=0,
            num_slots=2,
            transpose_axes=(1, 0),
        )
        for j in range(src_row_view.shape[0]):
            nisa.dma_transpose(
                dst=transposed_sbufs[j].data,
                src=src_row_view[j].data,
            )
            nisa.dma_copy(
                dst=out_tiles[j, i].data,
                src=transposed_sbufs[j].data,
            )
    return out


# NKI_EXAMPLE_TILED_GRID_TRANSPOSE_STREAMED_END


@nki.jit
def transpose_block_streamed(src):
    """Transpose two-tile blocks through a static slot pool."""
    rows, cols = src.shape
    tiles_per_block = 2
    out = nl.ndarray((cols, rows), dtype=src.dtype, buffer=nl.shared_hbm)
    src_tiles = nl.tiles(src, tile_shape=(128, cols))
    src_blocks = nl.blocks(src_tiles, block_shape=(tiles_per_block, 1))
    src_col_view = src_blocks[:, 0]
    out_blocks = nl.blocks(
        out,
        tile_shape=(cols, 128),
        block_shape=(1, tiles_per_block),
    )
    transposed_sbufs = nl.alloc_stream_buffers(
        src_col_view,
        buffer=nl.sbuf,
        dim=0,
        num_slots=2,
        transpose_axes=(1, 0),
    )

    for i in range(src_col_view.shape[0]):
        nisa.dma_transpose(
            dst=transposed_sbufs[i].data,
            src=src_col_view[i].data,
        )
        nisa.dma_copy(
            dst=out_blocks[0, i].data,
            src=transposed_sbufs[i].data,
        )
    return out


@nki.jit
def transpose_block_streamed_sharded(src):
    """Transpose interleaved row blocks into dense streamed slots."""
    rows, cols = src.shape
    num_shards = 2
    tiles_per_block = 2
    src_tiles = nl.tiles(src, tile_shape=(128, 128))
    owned_rows = nl.interleaved_indices(
        src_tiles.shape[0],
        shard_id=0,
        num_shards=num_shards,
    )
    owned_tiles = src_tiles[owned_rows, :]
    src_blocks = nl.blocks(owned_tiles, block_shape=(tiles_per_block, 1))
    out = nl.ndarray(
        (cols, rows // num_shards),
        dtype=src.dtype,
        buffer=nl.shared_hbm,
    )
    out_blocks = nl.blocks(
        out,
        tile_shape=(128, 128),
        block_shape=(1, tiles_per_block),
    )

    for i in range(src_blocks.shape[1]):
        src_col_view = src_blocks[:, i]
        transposed_sbufs = nl.alloc_stream_buffers(
            src_col_view,
            buffer=nl.sbuf,
            dim=0,
            num_slots=2,
            transpose_axes=(1, 0),
        )
        for j in range(src_col_view.shape[0]):
            src_block_tiles = nl.tiles(src_col_view[j])
            transposed_sbuf_tiles = nl.tiles(transposed_sbufs[j])
            out_block_tiles = nl.tiles(out_blocks[i, j])
            for k in range(src_block_tiles.shape[0]):
                nisa.dma_transpose(
                    dst=transposed_sbuf_tiles[0, k].data,
                    src=src_block_tiles[k, 0].data,
                )
                nisa.dma_copy(
                    dst=out_block_tiles[0, k].data,
                    src=transposed_sbuf_tiles[0, k].data,
                )
    return out


# NKI_EXAMPLE_TILED_GRID_GATHER_TRANSPOSE_BEGIN
@nki.jit
def gather_transpose(data, indices):
    """Gather rows and transpose the result to ``(D, K)``."""
    index_sbuf = nl.ndarray(indices.shape, dtype=indices.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=index_sbuf, src=indices)
    data_tiles = nl.tiles(data, tile_shape=(128, 128))
    src_view = data_tiles[index_sbuf]
    transposed_sbuf = nl.empty_like(
        src_view,
        buffer=nl.sbuf,
        transpose_axes=(1, 0),
    )
    out = nl.ndarray(
        transposed_sbuf.element_shape,
        dtype=data.dtype,
        buffer=nl.shared_hbm,
    )
    nisa.dma_transpose(dst=transposed_sbuf.data, src=src_view.data)
    nisa.dma_copy(dst=out, src=transposed_sbuf.data)
    return out


# NKI_EXAMPLE_TILED_GRID_GATHER_TRANSPOSE_END


@nki.jit
def gather_transpose_3d(data, indices):
    """Gather rows and apply the native rank-three transpose."""
    index_sbuf = nl.ndarray(indices.shape, dtype=indices.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=index_sbuf, src=indices)
    data_tiles = nl.tiles(data, tile_shape=(128,) + data.shape[1:])
    src_view = data_tiles[index_sbuf]
    transposed_sbuf = nl.empty_like(
        src_view,
        buffer=nl.sbuf,
        transpose_axes=(2, 1, 0),
    )
    out = nl.ndarray(
        transposed_sbuf.element_shape,
        dtype=data.dtype,
        buffer=nl.shared_hbm,
    )
    nisa.dma_transpose(dst=transposed_sbuf.data, src=src_view.data)
    nisa.dma_copy(dst=out, src=transposed_sbuf.data)
    return out


@nki.jit
def gather_transpose_4d(data, indices):
    """Gather rows, add the required singleton, and transpose rank four."""
    index_sbuf = nl.ndarray(indices.shape, dtype=indices.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=index_sbuf, src=indices)
    data_tiles = nl.tiles(data, tile_shape=(128,) + data.shape[1:])
    src_view = data_tiles[index_sbuf]
    src_tensor = src_view.data.expand_dim(1)
    transposed_sbuf = nl.empty_like(
        src_tensor,
        buffer=nl.sbuf,
        transpose_axes=(3, 1, 2, 0),
    )
    out = nl.ndarray(
        transposed_sbuf.shape,
        dtype=data.dtype,
        buffer=nl.shared_hbm,
    )
    nisa.dma_transpose(dst=transposed_sbuf, src=src_tensor)
    nisa.dma_copy(dst=out, src=transposed_sbuf)
    return out
