"""Render grid API diagrams and include styles with the published NKI subtree."""

import re
from pathlib import Path

_DIAGRAMS = {
    "nki.language.tiles": (
        (
            "produces a ``4 x 4`` grid:",
            "tile-grid-anatomy.svg",
            "A four-by-four tile grid with partition and free dimensions.",
            "A tensor decomposed into tile coordinates.",
        ),
        (
            "``tile_shape == (128, 256)``:",
            "partial-tile-grid.svg",
            "A 300 by 600 tensor tiled by 128 by 256 with partial boundary tiles.",
            "Partial tiles contain only valid source elements.",
        ),
    ),
    "nki.language.blocks": (
        (
            "``block_shape=(2, 2)`` creates a ``2 x 2`` block grid:",
            "block-grid.svg",
            "A four-by-four tile grid grouped into four two-by-two blocks.",
            "Thin boundaries separate tiles; heavy boundaries separate blocks.",
        ),
    ),
    "nki.language.alloc_stream_buffers": (
        (
            "and ``dim=1``, each step represents one four-tile column:",
            "stream-buffers.svg",
            "Six stream iterations reusing two physical slots by modulo indexing.",
            "Logical iterations rotate through a fixed physical slot pool.",
        ),
    ),
}


def configure_tiled_grid_styles(app, config):
    config.html_static_path.append(str(Path(__file__).resolve().parents[1] / "_static"))


def render_grid_docstring(name, text):
    for marker, filename, alt, caption in _DIAGRAMS.get(name, ()):
        start = text.find(marker)
        if start < 0:
            raise ValueError(f"{name}: grid diagram marker changed: {marker}")
        start += len(marker)
        block = re.match(
            r"\n+\.\. code-block:: text\n(?:\n|[ \t]+[^\n]*\n)+",
            text[start:],
        )
        if block is None:
            raise ValueError(f"{name}: missing ASCII diagram after {marker}")
        figure = (
            f"\n\n.. figure:: /nki/img/tiled-grids/{filename}\n"
            f"   :alt: {alt}\n"
            "   :align: center\n"
            "   :width: 100%\n"
            "\n"
            f"   {caption}\n\n"
        )
        text = text[:start] + figure + text[start + block.end() :]
    return text


def replace_tiled_grid_diagrams(app, what, name, obj, options, lines):
    if name in _DIAGRAMS:
        lines[:] = render_grid_docstring(name, "\n".join(lines)).splitlines()
