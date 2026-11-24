"""Tile-grid and block-grid allocation, indexing, and transfer examples."""

import nki
import nki.isa as nisa
import nki.language as nl

# ---------------------------------------------------------------------------
# Tile grids
# ---------------------------------------------------------------------------


# NKI_EXAMPLE_TILED_GRID_SCALE_KERNEL_BEGIN
@nki.jit
def scale_kernel(src, factor=2.0):
    """Scale each tile independently."""
    # src is a 2D tensor, for example (512, 512).
    tile_shape = (128, 128)
    dst = nl.ndarray(src.shape, dtype=src.dtype, buffer=nl.shared_hbm)
    src_tiles = nl.tiles(src, tile_shape=tile_shape)
    dst_tiles = nl.tiles(dst, tile_shape=tile_shape)

    for i in range(src_tiles.shape[0]):
        for j in range(src_tiles.shape[1]):
            tile_sbuf = nl.empty_like(src_tiles[i, j], buffer=nl.sbuf)
            nisa.dma_copy(tile_sbuf.data, src_tiles[i, j].data)
            nisa.tensor_scalar(tile_sbuf.data, tile_sbuf.data, nl.multiply, factor)
            nisa.dma_copy(dst_tiles[i, j].data, tile_sbuf.data)
    return dst


# NKI_EXAMPLE_TILED_GRID_SCALE_KERNEL_END


@nki.jit
def load_tile_row(src):
    """Transfer and process one complete tile row per DMA."""
    # src is a 2D tensor, for example (512, 512).
    tile_shape = (128, 128)
    dst = nl.ndarray(src.shape, dtype=src.dtype, buffer=nl.shared_hbm)
    src_tiles = nl.tiles(src, tile_shape=tile_shape)
    dst_tiles = nl.tiles(dst, tile_shape=tile_shape)

    for i in range(src_tiles.shape[0]):
        src_row_view = src_tiles[i]
        # allocate on chip memory for row of tiles
        src_sbuf = nl.empty_like(src_row_view, buffer=nl.sbuf)
        # copy row of tiles from HBM to SBUF in single DMA instruction
        nisa.dma_copy(dst=src_sbuf.data, src=src_row_view.data)
        for j in range(src_sbuf.shape[0]):
            tile_sbuf = src_sbuf[j].data
            nisa.tensor_scalar(tile_sbuf, tile_sbuf, nl.multiply, 2.0)
        # copy row of tiles from SBUF to HBM in single DMA instruction
        nisa.dma_copy(dst=dst_tiles[i].data, src=src_sbuf.data)
    return dst


@nki.jit
def load_tile_column(src):
    """
    Transfer and process one complete tile column per DMA.
    The tiles in a column are strided in memory, the example demonstrates
    selecting non-contiguous tiled memory region and copying it to on chip
    memory in single DMA instruction. Here, the on-chip memory allocation is
    contiguous and does not contain any gaps.
    """
    # src is a 2D tensor, for example (512, 512).
    tile_shape = (128, 128)
    dst = nl.ndarray(src.shape, dtype=src.dtype, buffer=nl.shared_hbm)
    src_tiles = nl.tiles(src, tile_shape=tile_shape)
    dst_tiles = nl.tiles(dst, tile_shape=tile_shape)

    for j in range(src_tiles.shape[1]):
        src_col_view = src_tiles[:, j]
        # allocate on chip memory for column of tiles
        src_sbuf = nl.empty_like(src_col_view, buffer=nl.sbuf)
        # copy column of tiles from HBM to SBUF in single DMA instruction
        nisa.dma_copy(dst=src_sbuf.data, src=src_col_view.data)
        for i in range(src_sbuf.shape[0]):
            tile_sbuf = src_sbuf[i].data
            nisa.tensor_scalar(tile_sbuf, tile_sbuf, nl.multiply, 3.0)
        nisa.dma_copy(dst=dst_tiles[:, j].data, src=src_sbuf.data)
    return dst


@nki.jit
def load_subgrid(src):
    """Scale a statically sliced two-by-two tile region."""
    # src is a 2D tensor, for example (512, 512).
    tile_shape = (128, 128)
    dst = nl.ndarray(src.shape, dtype=src.dtype, buffer=nl.shared_hbm)
    src_tiles = nl.tiles(src, tile_shape=tile_shape)
    dst_tiles = nl.tiles(dst, tile_shape=tile_shape)

    nisa.dma_copy(dst=dst_tiles.data, src=src_tiles.data)

    src_region_view = src_tiles[1:3, 1:3]
    src_sbuf = nl.empty_like(src_region_view, buffer=nl.sbuf)
    nisa.dma_copy(dst=src_sbuf.data, src=src_region_view.data)
    for i in range(src_sbuf.shape[0]):
        for j in range(src_sbuf.shape[1]):
            tile_sbuf = src_sbuf[i, j].data
            nisa.tensor_scalar(tile_sbuf, tile_sbuf, nl.multiply, 4.0)
    nisa.dma_copy(dst=dst_tiles[1:3, 1:3].data, src=src_sbuf.data)
    return dst


@nki.jit
def load_negative_index(src):
    """Use a negative index to copy and scale the final tile row."""
    # src is a 2D tensor, for example (512, 512).
    tile_shape = (128, 128)
    dst = nl.ndarray((128, src.shape[1]), dtype=src.dtype, buffer=nl.shared_hbm)
    src_tiles = nl.tiles(src, tile_shape=tile_shape)
    dst_tiles = nl.tiles(dst, tile_shape=tile_shape)

    src_row_view = src_tiles[-1]
    src_sbuf = nl.empty_like(src_row_view, buffer=nl.sbuf)
    nisa.dma_copy(dst=src_sbuf.data, src=src_row_view.data)
    for j in range(src_sbuf.shape[0]):
        tile_sbuf = src_sbuf[j].data
        nisa.tensor_scalar(tile_sbuf, tile_sbuf, nl.multiply, 2.0)
    nisa.dma_copy(dst=dst_tiles[0].data, src=src_sbuf.data)
    return dst


@nki.jit
def load_strided_rows(src):
    """Pack every other tile row into a contiguous scaled output."""
    # src is a 2D tensor, for example (512, 512).
    tile_shape = (128, 128)
    rows, cols = src.shape
    dst = nl.ndarray((rows // 2, cols), dtype=src.dtype, buffer=nl.shared_hbm)
    src_tiles = nl.tiles(src, tile_shape=tile_shape)
    dst_tiles = nl.tiles(dst, tile_shape=tile_shape)

    src_rows_view = src_tiles[::2]
    src_sbuf = nl.empty_like(src_rows_view, buffer=nl.sbuf)
    nisa.dma_copy(dst=src_sbuf.data, src=src_rows_view.data)
    for i in range(src_sbuf.shape[0]):
        for j in range(src_sbuf.shape[1]):
            tile_sbuf = src_sbuf[i, j].data
            nisa.tensor_scalar(tile_sbuf, tile_sbuf, nl.multiply, 2.0)
    nisa.dma_copy(dst=dst_tiles.data, src=src_sbuf.data)
    return dst


@nki.jit
def copy_tile_row_with_remainder(src):
    """Copy one tile row while isolating a partial final tile."""
    src_tiles = nl.tiles(src, tile_shape=(128, 128))
    src_sbuf = nl.empty_like(src_tiles[0], buffer=nl.sbuf)
    dst = nl.empty_like(src)
    dst_tiles = nl.tiles(dst, tile_shape=src_tiles.tile_shape)

    if src_tiles[0].is_remainder:
        nisa.dma_copy(dst=src_sbuf[:-1].data, src=src_tiles[0, :-1].data)
        nisa.dma_copy(dst=src_sbuf[-1:].data, src=src_tiles[0, -1:].data)
    else:
        nisa.dma_copy(dst=src_sbuf.data, src=src_tiles[0].data)

    # Process loaded tiles.

    if src_tiles[0].is_remainder:
        nisa.dma_copy(dst=dst_tiles[0, :-1].data, src=src_sbuf[:-1].data)
        nisa.dma_copy(dst=dst_tiles[0, -1:].data, src=src_sbuf[-1:].data)
    else:
        nisa.dma_copy(dst=dst_tiles[0].data, src=src_sbuf.data)
    return dst


@nki.jit
def batched_tile_iteration(src):
    """Index leading batch coordinates before tile coordinates."""
    # src is a 3D tensor, for example (4, 256, 256).
    tile_shape = (128, 128)
    dst = nl.ndarray(src.shape, dtype=src.dtype, buffer=nl.shared_hbm)
    src_tiles = nl.tiles(src, tile_shape=tile_shape)
    dst_tiles = nl.tiles(dst, tile_shape=tile_shape)

    for i in range(src_tiles.shape[0]):
        for j in range(src_tiles.shape[1]):
            for k in range(src_tiles.shape[2]):
                src_view = src_tiles[i, j, k]
                tile_sbuf = nl.empty_like(src_view, buffer=nl.sbuf)
                nisa.dma_copy(dst=tile_sbuf.data, src=src_view.data)
                nisa.tensor_scalar(tile_sbuf.data, tile_sbuf.data, nl.multiply, 2.0)
                nisa.dma_copy(dst=dst_tiles[i, j, k].data, src=tile_sbuf.data)
    return dst


@nki.jit
def higher_rank_tile(src):
    """Process independent free-dimension slices of a rank-three tile."""
    # src is a 3D tensor, for example (256, 4, 256).
    tile_shape = (128, 2, 128)
    dst = nl.ndarray(src.shape, dtype=src.dtype, buffer=nl.shared_hbm)
    src_tiles = nl.tiles(src, tile_shape=tile_shape)
    dst_tiles = nl.tiles(dst, tile_shape=tile_shape)

    for i in range(src_tiles.shape[0]):
        for j in range(src_tiles.shape[1]):
            for k in range(src_tiles.shape[2]):
                src_view = src_tiles[i, j, k]
                tile_sbuf = nl.empty_like(src_view, buffer=nl.sbuf)
                nisa.dma_copy(dst=tile_sbuf.data, src=src_view.data)
                first = tile_sbuf.data[:, 0:1, :]
                second = tile_sbuf.data[:, 1:2, :]
                nisa.tensor_scalar(first, first, nl.multiply, 2.0)
                nisa.tensor_scalar(second, second, nl.multiply, 3.0)
                nisa.dma_copy(dst=dst_tiles[i, j, k].data, src=tile_sbuf.data)
    return dst


# ---------------------------------------------------------------------------
# Block grids
# ---------------------------------------------------------------------------


# NKI_EXAMPLE_TILED_GRID_BLOCK_PARTIALS_BEGIN
def _move_block(dst_view, src_view):
    """Move one block, splitting it when its tiles have mixed partition extents."""
    if src_view.is_data_representable and dst_view.is_data_representable:
        nisa.dma_copy(dst=dst_view.data, src=src_view.data)
        return

    # A block that spans a partition remainder needs one transfer per extent.
    dst_tiles = nl.tiles(dst_view)
    src_tiles = nl.tiles(src_view)
    nisa.dma_copy(dst=dst_tiles[:-1].data, src=src_tiles[:-1].data)
    nisa.dma_copy(dst=dst_tiles[-1:].data, src=src_tiles[-1:].data)


@nki.jit
def block_level_scale(src):
    """Process full and partial boundary blocks one block at a time."""
    # src is a 2D tensor, for example (500, 500).
    tile_shape = (128, 128)
    block_shape = (2, 2)
    dst = nl.ndarray(src.shape, dtype=src.dtype, buffer=nl.shared_hbm)
    src_blocks = nl.blocks(src, tile_shape=tile_shape, block_shape=block_shape)
    dst_blocks = nl.blocks(dst, tile_shape=tile_shape, block_shape=block_shape)

    for i in range(src_blocks.shape[0]):
        for j in range(src_blocks.shape[1]):
            block_view = src_blocks[i, j]
            block_sbuf = nl.empty_like(block_view, buffer=nl.sbuf)
            _move_block(block_sbuf, block_view)
            # A partial boundary block exposes only the tiles it contains.
            tiles_sbuf = nl.tiles(block_sbuf)
            for k in range(tiles_sbuf.shape[0]):
                for p in range(tiles_sbuf.shape[1]):
                    tile_sbuf = tiles_sbuf[k, p].data
                    nisa.tensor_scalar(tile_sbuf, tile_sbuf, nl.multiply, 2.0)
            _move_block(dst_blocks[i, j], block_sbuf)
    return dst


# NKI_EXAMPLE_TILED_GRID_BLOCK_PARTIALS_END


@nki.jit
def load_block_row(src):
    """Transfer and process a complete row of blocks."""
    # src is a 2D tensor, for example (1024, 512).
    tile_shape = (128, 128)
    block_shape = (2, 2)
    dst = nl.ndarray(src.shape, dtype=src.dtype, buffer=nl.shared_hbm)
    src_blocks = nl.blocks(src, tile_shape=tile_shape, block_shape=block_shape)
    dst_blocks = nl.blocks(dst, tile_shape=tile_shape, block_shape=block_shape)

    for i in range(src_blocks.shape[0]):
        src_row_view = src_blocks[i]
        src_sbuf = nl.empty_like(src_row_view, buffer=nl.sbuf)
        nisa.dma_copy(dst=src_sbuf.data, src=src_row_view.data)
        for j in range(src_sbuf.shape[0]):
            block_sbuf = src_sbuf[j]
            tiles_sbuf = nl.tiles(block_sbuf)
            for k in range(tiles_sbuf.shape[0]):
                for p in range(tiles_sbuf.shape[1]):
                    tile_sbuf = tiles_sbuf[k, p].data
                    nisa.tensor_scalar(tile_sbuf, tile_sbuf, nl.multiply, 2.0)
        nisa.dma_copy(dst=dst_blocks[i].data, src=src_sbuf.data)
    return dst


@nki.jit
def load_block_subgrid(src):
    """Scale a statically sliced block region."""
    # src is a 2D tensor, for example (1024, 512).
    tile_shape = (128, 128)
    block_shape = (2, 2)
    dst = nl.ndarray(src.shape, dtype=src.dtype, buffer=nl.shared_hbm)
    src_blocks = nl.blocks(src, tile_shape=tile_shape, block_shape=block_shape)
    dst_blocks = nl.blocks(dst, tile_shape=tile_shape, block_shape=block_shape)

    nisa.dma_copy(dst=dst_blocks.data, src=src_blocks.data)
    src_region_view = src_blocks[1:3, 0:2]
    src_sbuf = nl.empty_like(src_region_view, buffer=nl.sbuf)
    nisa.dma_copy(dst=src_sbuf.data, src=src_region_view.data)
    for i in range(src_sbuf.shape[0]):
        for j in range(src_sbuf.shape[1]):
            block_sbuf = src_sbuf[i, j]
            tiles_sbuf = nl.tiles(block_sbuf)
            for k in range(tiles_sbuf.shape[0]):
                for p in range(tiles_sbuf.shape[1]):
                    tile_sbuf = tiles_sbuf[k, p].data
                    nisa.tensor_scalar(tile_sbuf, tile_sbuf, nl.multiply, 4.0)
    nisa.dma_copy(dst=dst_blocks[1:3, 0:2].data, src=src_sbuf.data)
    return dst


@nki.jit
def retile_block_view(src):
    """Remove block grouping and retile the free dimension."""
    # src is a 2D tensor, for example (1024, 512).
    tile_shape = (128, 128)
    block_shape = (2, 2)
    retiled_size = (128, 64)
    dst = nl.ndarray(src.shape, dtype=src.dtype, buffer=nl.shared_hbm)
    src_blocks = nl.blocks(src, tile_shape=tile_shape, block_shape=block_shape)
    src_tiles = nl.tiles(src_blocks, tile_shape=retiled_size)
    dst_tiles = nl.tiles(dst, tile_shape=retiled_size)

    for i in range(src_tiles.shape[0]):
        for j in range(src_tiles.shape[1]):
            src_view = src_tiles[i, j]
            tile_sbuf = nl.empty_like(src_view, buffer=nl.sbuf)
            nisa.dma_copy(dst=tile_sbuf.data, src=src_view.data)
            nisa.tensor_scalar(tile_sbuf.data, tile_sbuf.data, nl.multiply, 2.0)
            nisa.dma_copy(dst=dst_tiles[i, j].data, src=tile_sbuf.data)
    return dst


# ---------------------------------------------------------------------------
# Allocation
# ---------------------------------------------------------------------------


# NKI_EXAMPLE_TILED_GRID_INITIALIZE_TILE_GRID_BEGIN
@nki.jit
def initialize_tile_grid():
    """Initialize an SBUF tile grid."""
    tile_shape = (128, 128)
    element_shape = (256, 512)
    out_sbuf = nl.alloc_tiles(
        tile_shape=tile_shape,
        element_shape=element_shape,
        buffer=nl.sbuf,
        dtype=nl.float32,
    )
    out = nl.ndarray(element_shape, dtype=nl.float32, buffer=nl.shared_hbm)
    out_tiles = nl.tiles(out, tile_shape=tile_shape)

    nisa.memset(dst=out_sbuf.data, value=1.5)
    nisa.dma_copy(dst=out_tiles.data, src=out_sbuf.data)
    return out


# NKI_EXAMPLE_TILED_GRID_INITIALIZE_TILE_GRID_END


# NKI_EXAMPLE_TILED_GRID_INITIALIZE_BLOCK_GRID_BEGIN
@nki.jit
def initialize_block_grid():
    """Initialize an SBUF block grid with a partial final column."""
    tile_shape = (128, 128)
    block_shape = (1, 2)
    element_shape = (128, 500)
    out_sbuf = nl.alloc_blocks(
        tile_shape=tile_shape,
        block_shape=block_shape,
        element_shape=element_shape,
        buffer=nl.sbuf,
        dtype=nl.float32,
    )
    out = nl.ndarray(element_shape, dtype=nl.float32, buffer=nl.shared_hbm)
    out_blocks = nl.blocks(out, tile_shape=tile_shape, block_shape=block_shape)

    assert out_sbuf[:, -1].is_remainder
    nisa.memset(dst=out_sbuf.data, value=2.5)
    nisa.dma_copy(dst=out_blocks.data, src=out_sbuf.data)
    return out


# NKI_EXAMPLE_TILED_GRID_INITIALIZE_BLOCK_GRID_END
