#!/usr/bin/env python3
"""Render the tiled-grid SVG diagrams used by NKI API and guide pages."""

from __future__ import annotations

import argparse
import html
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

COLORS = {
    "ink": "#1f2933",
    "muted": "#52606d",
    "line": "#7b8794",
    "surface": "#f5f7f8",
    "tile": "#e7ecef",
    "selected": "#cde8f6",
    "selected_strong": "#147d9a",
    "block_line": "#34495e",
    "partial": "#f8d477",
    "partial_line": "#a96800",
    "shard_0": "#bce3ee",
    "shard_1": "#f8d9a0",
    "stream_0": "#cde8f6",
    "stream_1": "#f8d9a0",
    "stream_2": "#d5ead8",
    "stream_2_line": "#4f7d55",
    "matmul_lhs": "#cfe8d5",
    "matmul_lhs_line": "#3f7d55",
    "matmul_rhs": "#cde3f4",
    "matmul_rhs_line": "#3c739e",
    "matmul_out": "#ddd1ea",
    "matmul_out_line": "#76558f",
    "hoisted": "#cde3f4",
    "hoisted_line": "#3c739e",
    "hoisted_current": "#78b9dc",
    "streamed": "#cfe8d5",
    "streamed_line": "#3f7d55",
    "streamed_current": "#82c995",
    "psum_active": "#b99bd2",
    "psum_active_line": "#67427f",
    "white": "#ffffff",
}

FONT_FAMILY = (
    "Inter, system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
)
MONO_FAMILY = "'SFMono-Regular', Consolas, 'Liberation Mono', monospace"


def _number(value: int | float) -> str:
    if isinstance(value, int) or value.is_integer():
        return str(int(value))
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _attributes(**attributes: object) -> str:
    rendered = []
    for name, value in attributes.items():
        if value is None:
            continue
        name = name.rstrip("_").replace("_", "-")
        rendered.append(f'{name}="{html.escape(str(value), quote=True)}"')
    return " ".join(rendered)


@dataclass
class Svg:
    width: int
    height: int
    title: str
    description: str
    elements: list[str] = field(default_factory=list)

    def rect(
        self,
        x: int | float,
        y: int | float,
        width: int | float,
        height: int | float,
        *,
        class_: str = "",
        fill: str | None = None,
        stroke: str | None = None,
        stroke_width: int | float | None = None,
        rx: int | float | None = None,
    ) -> None:
        attributes = _attributes(
            x=_number(x),
            y=_number(y),
            width=_number(width),
            height=_number(height),
            class_=class_ or None,
            fill=fill,
            stroke=stroke,
            stroke_width=stroke_width,
            rx=rx,
        )
        self.elements.append(f"  <rect {attributes}/>")

    def line(
        self,
        x1: int | float,
        y1: int | float,
        x2: int | float,
        y2: int | float,
        *,
        class_: str = "",
        marker_end: str | None = None,
    ) -> None:
        attributes = _attributes(
            x1=_number(x1),
            y1=_number(y1),
            x2=_number(x2),
            y2=_number(y2),
            class_=class_ or None,
            marker_end=marker_end,
        )
        self.elements.append(f"  <line {attributes}/>")

    def path(
        self,
        data: str,
        *,
        class_: str = "",
        fill: str | None = None,
        marker_end: str | None = None,
    ) -> None:
        attributes = _attributes(
            d=data,
            class_=class_ or None,
            fill=fill,
            marker_end=marker_end,
        )
        self.elements.append(f"  <path {attributes}/>")

    def circle(
        self,
        cx: int | float,
        cy: int | float,
        radius: int | float,
        *,
        class_: str = "",
        fill: str | None = None,
        stroke: str | None = None,
        stroke_width: int | float | None = None,
    ) -> None:
        attributes = _attributes(
            cx=_number(cx),
            cy=_number(cy),
            r=_number(radius),
            class_=class_ or None,
            fill=fill,
            stroke=stroke,
            stroke_width=stroke_width,
        )
        self.elements.append(f"  <circle {attributes}/>")

    def text(
        self,
        x: int | float,
        y: int | float,
        value: str,
        *,
        class_: str = "label",
        anchor: str | None = None,
        transform: str | None = None,
    ) -> None:
        attributes = _attributes(
            x=_number(x),
            y=_number(y),
            class_=class_,
            text_anchor=anchor,
            transform=transform,
        )
        self.elements.append(f"  <text {attributes}>{html.escape(value)}</text>")

    def render(self) -> str:
        title_id = "diagram-title"
        description_id = "diagram-description"
        definitions = f"""\
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5"
            markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="{COLORS["muted"]}"/>
    </marker>
    <pattern id="partial-hatch" width="10" height="10"
             patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <rect width="10" height="10" fill="{COLORS["partial"]}"/>
      <line x1="0" y1="0" x2="0" y2="10"
            stroke="{COLORS["partial_line"]}" stroke-width="2" opacity="0.45"/>
    </pattern>
    <style>
      .background {{ fill: {COLORS["white"]}; }}
      .heading {{
        fill: {COLORS["ink"]};
        font: 600 27px {FONT_FAMILY};
      }}
      .subheading {{
        fill: {COLORS["ink"]};
        font: 600 21px {FONT_FAMILY};
      }}
      .label {{
        fill: {COLORS["ink"]};
        font: 18px {FONT_FAMILY};
      }}
      .small {{
        fill: {COLORS["muted"]};
        font: 16px {FONT_FAMILY};
      }}
      .code {{
        fill: {COLORS["ink"]};
        font: 17px {MONO_FAMILY};
      }}
      .code-small {{
        fill: {COLORS["ink"]};
        font: 15px {MONO_FAMILY};
      }}
      .tile {{
        fill: {COLORS["tile"]};
        stroke: {COLORS["line"]};
        stroke-width: 1.25;
        vector-effect: non-scaling-stroke;
      }}
      .tile-muted {{
        fill: {COLORS["surface"]};
        stroke: {COLORS["line"]};
        stroke-width: 1;
        vector-effect: non-scaling-stroke;
      }}
      .tile-selected {{
        fill: {COLORS["selected"]};
        stroke: {COLORS["selected_strong"]};
        stroke-width: 2;
        vector-effect: non-scaling-stroke;
      }}
      .thin-line {{
        fill: none;
        stroke: {COLORS["line"]};
        stroke-width: 1.25;
        vector-effect: non-scaling-stroke;
      }}
      .heavy-line {{
        fill: none;
        stroke: {COLORS["block_line"]};
        stroke-width: 4;
        vector-effect: non-scaling-stroke;
      }}
      .dashed-line {{
        fill: none;
        stroke: {COLORS["muted"]};
        stroke-width: 1.5;
        stroke-dasharray: 7 5;
        vector-effect: non-scaling-stroke;
      }}
      .arrow {{
        fill: none;
        stroke: {COLORS["muted"]};
        stroke-width: 1.5;
        vector-effect: non-scaling-stroke;
      }}
      .panel {{
        fill: none;
        stroke: #d7dde2;
        stroke-width: 1;
        vector-effect: non-scaling-stroke;
      }}
      .partial {{
        fill: url(#partial-hatch);
        stroke: {COLORS["partial_line"]};
        stroke-width: 2;
        vector-effect: non-scaling-stroke;
      }}
      .slot-0 {{
        fill: {COLORS["stream_0"]};
        stroke: {COLORS["selected_strong"]};
        stroke-width: 1.5;
        vector-effect: non-scaling-stroke;
      }}
      .slot-1 {{
        fill: {COLORS["stream_1"]};
        stroke: {COLORS["partial_line"]};
        stroke-width: 1.5;
        vector-effect: non-scaling-stroke;
      }}
    </style>
  </defs>"""
        body = "\n".join(self.elements)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'viewBox="0 0 {self.width} {self.height}" width="100%" '
            f'role="img" aria-labelledby="{title_id} {description_id}" '
            f'preserveAspectRatio="xMidYMid meet">\n'
            f'  <title id="{title_id}">{html.escape(self.title)}</title>\n'
            f'  <desc id="{description_id}">{html.escape(self.description)}</desc>\n'
            f"{definitions}\n"
            f'  <rect class="background" width="{self.width}" '
            f'height="{self.height}"/>\n'
            f"{body}\n"
            "</svg>\n"
        )


def _draw_grid(
    svg: Svg,
    *,
    x: int,
    y: int,
    rows: int,
    columns: int,
    cell_width: int,
    cell_height: int,
    selected: set[tuple[int, int]] | None = None,
    labels: bool = True,
) -> None:
    selected = selected or set()
    for row in range(rows):
        for column in range(columns):
            cell_x = x + column * cell_width
            cell_y = y + row * cell_height
            class_name = "tile-selected" if (row, column) in selected else "tile-muted"
            svg.rect(
                cell_x,
                cell_y,
                cell_width,
                cell_height,
                class_=class_name,
            )
            if labels:
                svg.text(
                    cell_x + cell_width / 2,
                    cell_y + cell_height / 2 + 5,
                    f"({row},{column})",
                    class_="code-small",
                    anchor="middle",
                )


def tile_grid_anatomy() -> str:
    svg = Svg(
        980,
        540,
        "Tile-grid anatomy",
        (
            "A 512 by 2048 tensor decomposed into a four by four grid of "
            "128 by 512 tiles. The partition dimension runs down the rows "
            "and the free dimension runs across the columns."
        ),
    )
    svg.text(40, 42, "Tile-grid anatomy", class_="heading")
    svg.text(
        40,
        70,
        "source.shape = (512, 2048), tile_shape = (128, 512)",
        class_="code",
    )

    grid_x, grid_y = 205, 145
    cell_width, cell_height = 160, 72
    for row in range(4):
        for column in range(4):
            x = grid_x + column * cell_width
            y = grid_y + row * cell_height
            svg.rect(x, y, cell_width, cell_height, class_="tile")
            svg.text(
                x + cell_width / 2,
                y + cell_height / 2 + 5,
                f"({row}, {column})",
                class_="code",
                anchor="middle",
            )

    for column in range(4):
        svg.text(
            grid_x + column * cell_width + cell_width / 2,
            grid_y - 16,
            "512",
            class_="small",
            anchor="middle",
        )
    for row in range(4):
        svg.text(
            grid_x - 24,
            grid_y + row * cell_height + cell_height / 2 + 4,
            "128",
            class_="small",
            anchor="end",
        )

    svg.line(
        grid_x,
        103,
        grid_x + 4 * cell_width,
        103,
        class_="arrow",
        marker_end="url(#arrow)",
    )
    svg.text(
        grid_x + 2 * cell_width,
        92,
        "F: free dimension",
        class_="subheading",
        anchor="middle",
    )
    svg.line(
        135,
        grid_y,
        135,
        grid_y + 4 * cell_height,
        class_="arrow",
        marker_end="url(#arrow)",
    )
    svg.text(
        90,
        grid_y + 2 * cell_height,
        "P: partition",
        class_="subheading",
        anchor="middle",
        transform=f"rotate(-90 90 {grid_y + 2 * cell_height})",
    )

    svg.rect(205, 470, 28, 22, class_="tile")
    svg.text(246, 486, "one NkiTileGrid coordinate", class_="label")
    svg.text(
        615,
        486,
        "grid.shape = (4, 4)",
        class_="code",
    )
    return svg.render()


def _draw_indexing_example(
    svg: Svg,
    *,
    x: int,
    y: int,
    expression: str,
    meaning: str,
    selected: set[tuple[int, int]],
) -> None:
    panel_width, panel_height = 510, 280
    grid_x, grid_y = x + 112, y + 82
    cell_width, cell_height = 80, 40

    svg.rect(x, y, panel_width, panel_height, class_="panel")
    svg.text(x + 20, y + 34, expression, class_="code")
    svg.text(x + 20, y + 60, meaning, class_="small")
    _draw_grid(
        svg,
        x=grid_x,
        y=grid_y,
        rows=4,
        columns=4,
        cell_width=cell_width,
        cell_height=cell_height,
        selected=selected,
        labels=False,
    )
    for row in range(4):
        svg.text(
            grid_x - 14,
            grid_y + row * cell_height + cell_height / 2 + 5,
            str(row),
            class_="code-small",
            anchor="end",
        )
    for column in range(4):
        svg.text(
            grid_x + column * cell_width + cell_width / 2,
            grid_y + 4 * cell_height + 22,
            str(column),
            class_="code-small",
            anchor="middle",
        )


def tile_selection_indexing() -> str:
    svg = Svg(
        1120,
        1035,
        "Static tile-grid indexing options",
        (
            "Six four by four tile grids compare scalar, row, column, "
            "rectangular, negative-index, and stepped selections."
        ),
    )
    svg.text(35, 45, "Static tile-grid indexing", class_="heading")
    svg.text(
        35,
        75,
        "Each expression creates a zero-copy view over the highlighted tiles.",
        class_="label",
    )

    examples = (
        (
            "grid[1, 2]",
            "One tile; both dimensions consumed",
            {(1, 2)},
        ),
        (
            "grid[1, :] / grid[1]",
            "Tile row; one dimension preserved",
            {(1, column) for column in range(4)},
        ),
        (
            "grid[:, 2]",
            "Tile column; one dimension preserved",
            {(row, 2) for row in range(4)},
        ),
        (
            "grid[1:3, 1:3]",
            "Rectangular 2 x 2 tile view",
            {(row, column) for row in range(1, 3) for column in range(1, 3)},
        ),
        (
            "grid[2, ::2]",
            "Every other tile in row 2",
            {(2, column) for column in (0, 2)},
        ),
        (
            "grid[-1, -1]",
            "Final tile in both dimensions",
            {(3, 3)},
        ),
    )
    for index, (expression, meaning, selected) in enumerate(examples):
        _draw_indexing_example(
            svg,
            x=35 + (index % 2) * 540,
            y=105 + (index // 2) * 305,
            expression=expression,
            meaning=meaning,
            selected=selected,
        )
    return svg.render()


def _draw_block_cell(
    svg: Svg,
    *,
    x: int | float,
    y: int | float,
    width: int | float,
    height: int | float,
    fill: str,
    label: str = "",
    stroke: str = COLORS["block_line"],
) -> None:
    svg.rect(
        x,
        y,
        width,
        height,
        fill=fill,
        stroke=stroke,
        stroke_width=2,
    )
    svg.line(
        x + width / 2,
        y,
        x + width / 2,
        y + height,
        class_="thin-line",
    )
    svg.line(
        x,
        y + height / 2,
        x + width,
        y + height / 2,
        class_="thin-line",
    )
    if label:
        svg.rect(
            x + width * 0.12,
            y + height / 2 - 14,
            width * 0.76,
            28,
            fill=fill,
        )
        svg.text(
            x + width / 2,
            y + height / 2 + 5,
            label,
            class_="code-small",
            anchor="middle",
        )


def _draw_block_indexing_example(
    svg: Svg,
    *,
    x: int,
    y: int,
    expression: str,
    meaning: str,
    selected: set[tuple[int, int]],
) -> None:
    panel_width, panel_height = 510, 280
    grid_x, grid_y = x + 122, y + 84
    block_width, block_height = 78, 40

    svg.rect(x, y, panel_width, panel_height, class_="panel")
    svg.text(x + 20, y + 34, expression, class_="code")
    svg.text(x + 20, y + 60, meaning, class_="small")
    for row in range(4):
        svg.text(
            grid_x - 14,
            grid_y + row * block_height + block_height / 2 + 5,
            str(row),
            class_="code-small",
            anchor="end",
        )
        for column in range(4):
            _draw_block_cell(
                svg,
                x=grid_x + column * block_width,
                y=grid_y + row * block_height,
                width=block_width,
                height=block_height,
                fill=(
                    COLORS["selected"] if (row, column) in selected else COLORS["tile"]
                ),
            )
    for column in range(4):
        svg.text(
            grid_x + column * block_width + block_width / 2,
            grid_y + 4 * block_height + 22,
            str(column),
            class_="code-small",
            anchor="middle",
        )


def block_selection_indexing() -> str:
    svg = Svg(
        1120,
        1035,
        "Static block-grid indexing",
        (
            "Six four by four block grids compare scalar, row, column, "
            "rectangular, stepped, and negative-index selections. Each block "
            "contains two by two tiles."
        ),
    )
    svg.text(35, 45, "Static block-grid indexing", class_="heading")
    svg.text(
        35,
        75,
        "The expressions match tile-grid indexing; "
        "each coordinate now selects a block.",
        class_="label",
    )
    examples = (
        ("blocks[1, 2]", "One block", {(1, 2)}),
        (
            "blocks[1, :] / blocks[1]",
            "One block row",
            {(1, column) for column in range(4)},
        ),
        (
            "blocks[:, 2]",
            "One block column",
            {(row, 2) for row in range(4)},
        ),
        (
            "blocks[1:3, 1:3]",
            "Rectangular 2 x 2 block view",
            {(row, column) for row in range(1, 3) for column in range(1, 3)},
        ),
        (
            "blocks[2, ::2]",
            "Every other block in row 2",
            {(2, column) for column in (0, 2)},
        ),
        ("blocks[-1, -1]", "Final block", {(3, 3)}),
    )
    for index, (expression, meaning, selected) in enumerate(examples):
        _draw_block_indexing_example(
            svg,
            x=35 + (index % 2) * 540,
            y=105 + (index // 2) * 305,
            expression=expression,
            meaning=meaning,
            selected=selected,
        )
    return svg.render()


def runtime_block_selection() -> str:
    svg = Svg(
        1120,
        520,
        "Select a block at runtime",
        (
            "A scalar SBUF value supplies the second coordinate of a two by "
            "four block grid. Each block contains two by two tiles."
        ),
    )
    svg.text(35, 45, "Select a block at runtime", class_="heading")
    svg.text(35, 80, "src_blocks[1, block_i_sbuf]", class_="code")

    _flow_box(
        svg,
        x=45,
        y=205,
        width=220,
        height=110,
        title="block_i_sbuf",
        detail="runtime value = 2",
        fill="partial",
    )
    grid_x, grid_y = 420, 145
    block_width, block_height = 150, 120
    for row in range(2):
        svg.text(
            grid_x - 16,
            grid_y + row * block_height + block_height / 2 + 5,
            f"row {row}",
            class_="code-small",
            anchor="end",
        )
        for column in range(4):
            selected = (row, column) == (1, 2)
            _draw_block_cell(
                svg,
                x=grid_x + column * block_width,
                y=grid_y + row * block_height,
                width=block_width,
                height=block_height,
                fill=COLORS["selected"] if selected else COLORS["tile"],
                label=f"({row},{column})",
                stroke=(
                    COLORS["selected_strong"] if selected else COLORS["block_line"]
                ),
            )
    for column in range(4):
        svg.text(
            grid_x + column * block_width + block_width / 2,
            grid_y - 18,
            f"column {column}",
            class_="code-small",
            anchor="middle",
        )
    selected_center_x = grid_x + 2.5 * block_width
    svg.path(
        (
            f"M 265 260 L 330 410 L {selected_center_x} 410 "
            f"L {selected_center_x} {grid_y + 2 * block_height}"
        ),
        class_="arrow",
        marker_end="url(#arrow)",
    )
    svg.text(
        720,
        455,
        "The runtime scalar resolves to logical block coordinate (1, 2).",
        class_="label",
        anchor="middle",
    )
    return svg.render()


def sharding_block_columns() -> str:
    svg = Svg(
        1160,
        500,
        "Shard block columns between NeuronCores",
        (
            "Six block columns are divided into adjacent ranges for "
            "NeuronCore zero and NeuronCore one. Every block contains two by "
            "two tiles."
        ),
    )
    svg.text(35, 45, "Shard block columns", class_="heading")
    svg.text(
        35,
        80,
        "owned_cols = nl.contiguous_indices(6, shard_id=core_id, num_shards=2)",
        class_="code",
    )
    grid_x, grid_y = 165, 145
    block_width, block_height = 145, 105
    for row in range(2):
        svg.text(
            grid_x - 14,
            grid_y + row * block_height + block_height / 2 + 5,
            f"row {row}",
            class_="code-small",
            anchor="end",
        )
        for column in range(6):
            owner = 0 if column < 3 else 1
            _draw_block_cell(
                svg,
                x=grid_x + column * block_width,
                y=grid_y + row * block_height,
                width=block_width,
                height=block_height,
                fill=COLORS[f"shard_{owner}"],
                label=f"({row},{column})",
            )
    for column in range(6):
        svg.text(
            grid_x + column * block_width + block_width / 2,
            grid_y - 16,
            f"column {column}",
            class_="code-small",
            anchor="middle",
        )
    for owner, x in enumerate((330, 690)):
        svg.rect(
            x,
            420,
            34,
            24,
            fill=COLORS[f"shard_{owner}"],
            stroke=COLORS["block_line"],
            stroke_width=1,
        )
        svg.text(x + 46, 439, f"NeuronCore {owner}", class_="label")
    return svg.render()


def interleaved_tiles_to_blocks() -> str:
    svg = Svg(
        1160,
        820,
        "Promote interleaved tile rows to blocks",
        (
            "A four by three HBM tile grid is sharded by alternating rows "
            "across two NeuronCores. Each core groups two selected rows into "
            "one logical block and moves the block to dense SBUF storage with "
            "one aggregate DMA."
        ),
    )
    svg.text(35, 45, "Promote interleaved tile rows to blocks", class_="heading")
    svg.text(
        35,
        80,
        "owned_rows = nl.interleaved_indices(..., num_shards=2)",
        class_="code",
    )
    svg.text(
        35,
        112,
        "src_blocks = nl.blocks(src_tiles[owned_rows, :], block_shape=(2, 1))",
        class_="code",
    )

    grid_x, grid_y = 310, 195
    tile_width, tile_height = 175, 62
    svg.text(
        grid_x + 1.5 * tile_width,
        155,
        "Global HBM tile grid",
        class_="subheading",
        anchor="middle",
    )
    for column in range(3):
        svg.text(
            grid_x + column * tile_width + tile_width / 2,
            grid_y - 14,
            f"column {column}",
            class_="code-small",
            anchor="middle",
        )
    for row in range(4):
        owner = row % 2
        svg.text(
            grid_x - 14,
            grid_y + row * tile_height + tile_height / 2 + 5,
            f"Core {owner}, row {row}",
            class_="small",
            anchor="end",
        )
        for column in range(3):
            svg.rect(
                grid_x + column * tile_width,
                grid_y + row * tile_height,
                tile_width,
                tile_height,
                fill=COLORS[f"shard_{owner}"],
                stroke=COLORS["block_line"],
                stroke_width=1.25,
            )
            svg.text(
                grid_x + column * tile_width + tile_width / 2,
                grid_y + row * tile_height + tile_height / 2 + 6,
                f"({row}, {column})",
                class_="code",
                anchor="middle",
            )

    svg.text(
        580,
        475,
        "Same HBM storage: slicing and nl.blocks() create views only.",
        class_="label",
        anchor="middle",
    )

    group_centers = (300, 860)
    group_members = ("{(0, 0), (2, 0)}", "{(1, 0), (3, 0)}")
    for owner, center_x in enumerate(group_centers):
        svg.text(
            center_x,
            525,
            f"Core {owner} src_blocks[0, 0]",
            class_="label",
            anchor="middle",
        )
        svg.text(
            center_x,
            557,
            group_members[owner],
            class_="code",
            anchor="middle",
        )
        _flow_arrow(svg, center_x, 575, center_x, 635)
        svg.text(
            center_x + 16,
            610,
            "one aggregate DMA",
            class_="small",
        )

    block_width, cell_height = 260, 58
    block_y = 680
    for owner, center_x in enumerate(group_centers):
        block_x = center_x - block_width / 2
        svg.text(
            center_x,
            665,
            f"Core {owner} dense SBUF block",
            class_="label",
            anchor="middle",
        )
        source_rows = (0, 2) if owner == 0 else (1, 3)
        for local_row, source_row in enumerate(source_rows):
            svg.rect(
                block_x,
                block_y + local_row * cell_height,
                block_width,
                cell_height,
                fill=COLORS[f"shard_{owner}"],
                stroke=COLORS["block_line"],
                stroke_width=1.25,
            )
            svg.text(
                center_x,
                block_y + local_row * cell_height + cell_height / 2 + 6,
                f"({source_row}, 0)",
                class_="code",
                anchor="middle",
            )
    return svg.render()


def transpose_block_row() -> str:
    svg = Svg(
        1160,
        610,
        "Transpose one block row",
        (
            "A source row containing three two by two tile blocks is "
            "transposed into a destination column of three blocks."
        ),
    )
    svg.text(35, 45, "Transpose one block row", class_="heading")
    svg.text(
        35,
        80,
        "src_blocks[0]  ->  transposed_sbuf",
        class_="code",
    )
    source_x, source_y = 65, 205
    block_width, block_height = 150, 120
    for column in range(3):
        _draw_block_cell(
            svg,
            x=source_x + column * block_width,
            y=source_y,
            width=block_width,
            height=block_height,
            fill=COLORS["selected"],
            label=f"(0,{column})",
            stroke=COLORS["selected_strong"],
        )
    svg.text(
        source_x + 1.5 * block_width,
        365,
        "one source block row",
        class_="label",
        anchor="middle",
    )

    _flow_arrow(svg, 540, 265, 690, 265)
    svg.text(615, 235, "dma_transpose", class_="small", anchor="middle")

    destination_x, destination_y = 805, 130
    for row in range(3):
        _draw_block_cell(
            svg,
            x=destination_x,
            y=destination_y + row * block_height,
            width=block_width,
            height=block_height,
            fill=COLORS["selected"],
            label=f"({row},0)",
            stroke=COLORS["selected_strong"],
        )
    svg.text(
        destination_x + block_width / 2,
        535,
        "one destination block column",
        class_="label",
        anchor="middle",
    )
    svg.text(
        580,
        565,
        "Block coordinates and every block's interior tile axes are transposed.",
        class_="label",
        anchor="middle",
    )
    return svg.render()


def block_grid() -> str:
    svg = Svg(
        940,
        555,
        "Block-grid hierarchy",
        (
            "A four by four tile grid grouped into a two by two block grid. "
            "Thin lines separate tiles and heavy lines separate blocks."
        ),
    )
    svg.text(40, 42, "Block-grid hierarchy", class_="heading")
    svg.text(
        40,
        70,
        "tile grid (4, 4), block_shape = (2, 2), block grid (2, 2)",
        class_="code",
    )

    grid_x, grid_y = 190, 145
    cell_width, cell_height = 140, 75
    for row in range(4):
        for column in range(4):
            x = grid_x + column * cell_width
            y = grid_y + row * cell_height
            svg.rect(
                x,
                y,
                cell_width,
                cell_height,
                fill=COLORS["tile"],
                stroke=COLORS["line"],
                stroke_width=1.25,
            )
            svg.text(
                x + cell_width / 2,
                y + cell_height / 2 + 5,
                f"tile ({row},{column})",
                class_="code-small",
                anchor="middle",
            )

    for index in (0, 2, 4):
        svg.line(
            grid_x + index * cell_width,
            grid_y,
            grid_x + index * cell_width,
            grid_y + 4 * cell_height,
            class_="heavy-line",
        )
        svg.line(
            grid_x,
            grid_y + index * cell_height,
            grid_x + 4 * cell_width,
            grid_y + index * cell_height,
            class_="heavy-line",
        )

    for column in range(2):
        svg.text(
            grid_x + (column * 2 + 1) * cell_width,
            grid_y - 20,
            f"block column {column}",
            class_="small",
            anchor="middle",
        )
    for row in range(2):
        svg.text(
            grid_x - 18,
            grid_y + (row * 2 + 1) * cell_height + 5,
            f"block row {row}",
            class_="small",
            anchor="end",
        )

    svg.line(225, 490, 285, 490, class_="thin-line")
    svg.text(300, 495, "tile boundary", class_="label")
    svg.line(495, 490, 555, 490, class_="heavy-line")
    svg.text(570, 495, "block boundary", class_="label")
    return svg.render()


def partial_tile_grid() -> str:
    svg = Svg(
        920,
        570,
        "Partial tiles in a source grid",
        (
            "A 300 by 300 source tiled by 128 by 128. Its valid source "
            "extent is a contiguous three by three tile grid. The final row "
            "contains 44 elements, the final column contains 44 elements, "
            "and the corner tile is 44 by 44."
        ),
    )
    svg.text(35, 45, "Partial tiles in a source grid", class_="heading")
    svg.text(
        35,
        80,
        "source.shape = (300, 300), tile_shape = (128, 128)",
        class_="code",
    )

    grid_x, grid_y = 185, 135
    column_widths = (230, 230, 79)
    row_heights = (130, 130, 45)
    y = grid_y
    for row, row_height in enumerate(row_heights):
        x = grid_x
        for column, column_width in enumerate(column_widths):
            is_partial = row == 2 or column == 2
            svg.rect(
                x,
                y,
                column_width,
                row_height,
                class_="partial" if is_partial else "tile",
            )
            svg.text(
                x + column_width / 2,
                y + row_height / 2 + 4,
                f"({row},{column})",
                class_="code-small",
                anchor="middle",
            )
            x += column_width
        y += row_height

    x = grid_x
    for width, label in zip(column_widths, ("128", "128", "44")):
        svg.text(
            x + width / 2,
            grid_y - 15,
            label,
            class_="small",
            anchor="middle",
        )
        x += width
    y = grid_y
    for height, label in zip(row_heights, ("128", "128", "44")):
        svg.text(
            grid_x - 14,
            y + height / 2 + 4,
            label,
            class_="small",
            anchor="end",
        )
        y += height

    svg.text(
        grid_x + sum(column_widths) / 2,
        grid_y + sum(row_heights) + 31,
        "element_shape = (300, 300)",
        class_="code",
        anchor="middle",
    )

    svg.text(
        460,
        515,
        "Solid boundaries are contiguous valid source data; "
        "no HBM padding is addressed.",
        class_="label",
        anchor="middle",
    )
    return svg.render()


def data_representability() -> str:
    svg = Svg(
        1140,
        570,
        "Representing a partial tile column in SBUF",
        (
            "A selected column contains three tiles with partition extent "
            "128 and one tile with partition extent 116. SBUF reserves four "
            "tile slots along its free dimension, but one native operand "
            "cannot expose the valid regions with one partition extent."
        ),
    )
    svg.text(35, 45, "Representing a partial tile column", class_="heading")
    svg.text(
        35,
        75,
        "source.shape = (500, 512), tile_shape = (128, 128)",
        class_="code",
    )

    svg.text(40, 125, "Selected grid column", class_="subheading")
    svg.text(40, 155, "column = src_tiles[:, 2]", class_="code")
    logical_x, logical_y = 85, 185
    logical_width, logical_height = 190, 70
    for tile in range(4):
        y = logical_y + tile * logical_height
        svg.rect(
            logical_x,
            y,
            logical_width,
            logical_height,
            class_="slot-1" if tile == 3 else "tile-selected",
        )
        svg.text(
            logical_x + logical_width / 2,
            y + 28,
            f"tile {tile}",
            class_="code",
            anchor="middle",
        )
        svg.text(
            logical_x + logical_width / 2,
            y + 52,
            "P=116, F=128" if tile == 3 else "P=128, F=128",
            class_="small",
            anchor="middle",
        )

    svg.line(
        305,
        325,
        410,
        325,
        class_="arrow",
        marker_end="url(#arrow)",
    )
    svg.text(
        357,
        305,
        "pack slots along F",
        class_="small",
        anchor="middle",
    )

    svg.text(430, 125, "Physical SBUF backing", class_="subheading")
    svg.text(430, 155, "capacity = (128, 4 x 128)", class_="code")
    backing_x, backing_y = 520, 220
    backing_width, backing_height = 520, 275
    slot_width = backing_width / 4
    valid_tail_height = 235

    svg.line(
        backing_x,
        185,
        backing_x + backing_width,
        185,
        class_="arrow",
        marker_end="url(#arrow)",
    )
    svg.text(
        backing_x + backing_width / 2,
        173,
        "free dimension F",
        class_="label",
        anchor="middle",
    )
    svg.line(
        485,
        backing_y,
        485,
        backing_y + backing_height,
        class_="arrow",
        marker_end="url(#arrow)",
    )
    svg.text(
        462,
        backing_y + backing_height / 2,
        "partition P",
        class_="label",
        anchor="middle",
        transform=(f"rotate(-90 462 {backing_y + backing_height / 2})"),
    )

    for tile in range(3):
        x = backing_x + tile * slot_width
        svg.rect(
            x,
            backing_y,
            slot_width,
            backing_height,
            class_="tile-selected",
        )
        svg.text(
            x + slot_width / 2,
            backing_y - 12,
            f"tile {tile}",
            class_="code-small",
            anchor="middle",
        )
        svg.text(
            x + slot_width / 2,
            backing_y + 125,
            "valid",
            class_="label",
            anchor="middle",
        )
        svg.text(
            x + slot_width / 2,
            backing_y + 152,
            "P=0..127",
            class_="code-small",
            anchor="middle",
        )

    tail_x = backing_x + 3 * slot_width
    svg.rect(
        tail_x,
        backing_y,
        slot_width,
        valid_tail_height,
        class_="tile-selected",
    )
    svg.rect(
        tail_x,
        backing_y + valid_tail_height,
        slot_width,
        backing_height - valid_tail_height,
        class_="tile-muted",
    )
    svg.text(
        tail_x + slot_width / 2,
        backing_y - 12,
        "tile 3",
        class_="code-small",
        anchor="middle",
    )
    svg.text(
        tail_x + slot_width / 2,
        backing_y + 105,
        "valid",
        class_="label",
        anchor="middle",
    )
    svg.text(
        tail_x + slot_width / 2,
        backing_y + 132,
        "P=0..115",
        class_="code-small",
        anchor="middle",
    )
    svg.text(
        tail_x + slot_width / 2,
        backing_y + valid_tail_height + 26,
        "reserved",
        class_="code-small",
        anchor="middle",
    )
    svg.text(
        tail_x + slot_width + 12,
        backing_y + valid_tail_height + 5,
        "P=116",
        class_="code-small",
    )
    svg.text(510, backing_y + 5, "P=0", class_="code-small", anchor="end")
    svg.text(
        510,
        backing_y + backing_height,
        "P=127",
        class_="code-small",
        anchor="end",
    )

    svg.rect(430, 525, 24, 18, class_="tile-selected")
    svg.text(466, 540, "valid elements", class_="small")
    svg.rect(625, 525, 24, 18, class_="tile-muted")
    svg.text(661, 540, "reserved capacity", class_="small")
    return svg.render()


def _sharding_diagram(
    *,
    title: str,
    expression: str,
    owners: Iterable[int],
    description: str,
) -> str:
    owners = tuple(owners)
    svg = Svg(1120, 390, title, description)
    svg.text(35, 45, title, class_="heading")
    svg.text(35, 80, expression, class_="code")

    grid_x, grid_y = 150, 145
    column_width, row_height = 115, 65
    for column, owner in enumerate(owners):
        column_x = grid_x + column * column_width
        svg.text(
            column_x + column_width / 2,
            grid_y - 18,
            f"column {column}",
            class_="code-small",
            anchor="middle",
        )
        for row in range(2):
            row_y = grid_y + row * row_height
            svg.rect(
                column_x,
                row_y,
                column_width,
                row_height,
                fill=COLORS[f"shard_{owner}"],
                stroke=COLORS["line"],
                stroke_width=1.25,
            )
            svg.text(
                column_x + column_width / 2,
                row_y + row_height / 2 + 5,
                f"({row},{column})",
                class_="code-small",
                anchor="middle",
            )
    for row in range(2):
        svg.text(
            grid_x - 12,
            grid_y + row * row_height + row_height / 2 + 5,
            f"row {row}",
            class_="code-small",
            anchor="end",
        )
    legend_y = 345
    for index, x in enumerate((350, 650)):
        svg.rect(
            x,
            legend_y - 18,
            32,
            24,
            fill=COLORS[f"shard_{index}"],
            stroke=COLORS["line"],
            stroke_width=1,
        )
        svg.text(x + 44, legend_y, f"NeuronCore {index}", class_="label")
    return svg.render()


def sharding_contiguous() -> str:
    return _sharding_diagram(
        title="Contiguous tile-column sharding",
        expression=("nl.contiguous_indices(8, shard_id=core_id, num_shards=2)"),
        owners=(0, 0, 0, 0, 1, 1, 1, 1),
        description=(
            "Eight tile columns assigned in adjacent ranges to NeuronCore zero "
            "and NeuronCore one."
        ),
    )


def sharding_interleaved() -> str:
    return _sharding_diagram(
        title="Interleaved tile-column sharding",
        expression=("nl.interleaved_indices(8, shard_id=core_id, num_shards=2)"),
        owners=(0, 1, 0, 1, 0, 1, 0, 1),
        description=(
            "Eight tile columns assigned round-robin to NeuronCore zero and "
            "NeuronCore one."
        ),
    )


def stream_buffers() -> str:
    svg = Svg(
        1100,
        560,
        "Double-buffered stream-slot reuse",
        (
            "Six logical source columns advance through two physical stream "
            "buffer slots. Iteration k selects source view column k and "
            "reuses physical slot k modulo two."
        ),
    )
    svg.text(35, 40, "Stream-buffer slot reuse", class_="heading")
    svg.text(
        35,
        68,
        "view.shape = (4, 6), dim = 1, num_slots = 2",
        class_="code",
    )

    start_x, column_step = 230, 140
    source_y, source_width, source_height = 125, 88, 100
    slot_y, slot_width, slot_height = 285, 92, 68

    svg.text(170, 105, "logical iteration k", class_="label", anchor="end")
    svg.text(170, 175, "source view", class_="label", anchor="end")
    svg.text(170, 325, "physical slot", class_="label", anchor="end")

    for iteration in range(6):
        center_x = start_x + iteration * column_step
        svg.text(
            center_x,
            105,
            str(iteration),
            class_="code",
            anchor="middle",
        )
        svg.rect(
            center_x - source_width / 2,
            source_y,
            source_width,
            source_height,
            class_="tile",
        )
        for row in range(1, 4):
            svg.line(
                center_x - source_width / 2,
                source_y + row * source_height / 4,
                center_x + source_width / 2,
                source_y + row * source_height / 4,
                class_="thin-line",
            )
        svg.text(
            center_x,
            source_y + source_height / 2 + 5,
            f"[:, {iteration}]",
            class_="code-small",
            anchor="middle",
        )
        svg.line(
            center_x,
            source_y + source_height + 13,
            center_x,
            slot_y - 12,
            class_="arrow",
            marker_end="url(#arrow)",
        )

        slot = iteration % 2
        svg.rect(
            center_x - slot_width / 2,
            slot_y,
            slot_width,
            slot_height,
            class_=f"slot-{slot}",
            rx=4,
        )
        svg.text(
            center_x,
            slot_y + 29,
            f"slot {slot}",
            class_="subheading",
            anchor="middle",
        )
        svg.text(
            center_x,
            slot_y + 51,
            f"{iteration} % 2",
            class_="code-small",
            anchor="middle",
        )

    rail_0_y, rail_1_y = 425, 485
    svg.text(170, rail_0_y + 5, "slot 0 reuse", class_="small", anchor="end")
    svg.text(170, rail_1_y + 5, "slot 1 reuse", class_="small", anchor="end")
    for rail_y, iterations in ((rail_0_y, (0, 2, 4)), (rail_1_y, (1, 3, 5))):
        first_x = start_x + iterations[0] * column_step
        last_x = start_x + iterations[-1] * column_step
        svg.line(first_x, rail_y, last_x, rail_y, class_="dashed-line")
        for iteration in iterations:
            center_x = start_x + iteration * column_step
            svg.circle(
                center_x,
                rail_y,
                8,
                fill=COLORS[f"stream_{iteration % 2}"],
                stroke=COLORS["line"],
                stroke_width=1.25,
            )
            svg.text(
                center_x,
                rail_y + 28,
                f"k={iteration}",
                class_="code-small",
                anchor="middle",
            )

    svg.text(
        550,
        545,
        "buffers[k] selects physical slot k % num_slots",
        class_="code",
        anchor="middle",
    )
    return svg.render()


def _transpose_coordinate_grid(
    svg: Svg,
    *,
    x: int,
    y: int,
    rows: int,
    columns: int,
    cell_width: int,
    cell_height: int,
    selected: set[tuple[int, int]],
    transpose_labels: bool = False,
) -> None:
    for row in range(rows):
        for column in range(columns):
            cell_x = x + column * cell_width
            cell_y = y + row * cell_height
            svg.rect(
                cell_x,
                cell_y,
                cell_width,
                cell_height,
                class_=("tile-selected" if (row, column) in selected else "tile-muted"),
            )
            label_row, label_column = (
                (column, row) if transpose_labels else (row, column)
            )
            svg.text(
                cell_x + cell_width / 2,
                cell_y + cell_height / 2 + 4,
                f"({label_row},{label_column})",
                class_="code-small",
                anchor="middle",
            )


def transpose_grid_allocation() -> str:
    svg = Svg(
        1080,
        500,
        "Allocate a transposed grid",
        (
            "A two-by-three HBM tile grid defines an uninitialized three-by-two "
            "SBUF grid without moving data."
        ),
    )
    svg.text(35, 45, "Allocate a transposed grid", class_="heading")
    svg.text(
        35,
        80,
        "nl.empty_like(src_tiles, buffer=nl.sbuf, transpose_axes=(1, 0))",
        class_="code",
    )

    source_x, source_y = 60, 170
    cell_width, cell_height = 110, 70
    svg.text(225, 135, "src_tiles.shape = (2, 3)", class_="label", anchor="middle")
    for row in range(2):
        for column in range(3):
            svg.rect(
                source_x + column * cell_width,
                source_y + row * cell_height,
                cell_width,
                cell_height,
                class_="tile-selected",
            )
            svg.text(
                source_x + column * cell_width + cell_width / 2,
                source_y + row * cell_height + cell_height / 2 + 5,
                f"({row},{column})",
                class_="code-small",
                anchor="middle",
            )
    svg.text(225, 345, "HBM source grid", class_="small", anchor="middle")

    _flow_arrow(svg, 430, 240, 690, 240)
    svg.text(560, 210, "allocate geometry", class_="small", anchor="middle")

    destination_x, destination_y = 760, 135
    svg.text(
        870,
        110,
        "transposed_sbuf.shape = (3, 2)",
        class_="label",
        anchor="middle",
    )
    for row in range(3):
        for column in range(2):
            svg.rect(
                destination_x + column * cell_width,
                destination_y + row * cell_height,
                cell_width,
                cell_height,
                class_="tile-muted",
            )
            svg.text(
                destination_x + column * cell_width + cell_width / 2,
                destination_y + row * cell_height + cell_height / 2 + 5,
                f"({row},{column})",
                class_="code-small",
                anchor="middle",
            )
    svg.text(870, 375, "uninitialized SBUF grid", class_="small", anchor="middle")
    svg.text(
        540,
        455,
        "No data moves until nisa.dma_transpose",
        class_="label",
        anchor="middle",
    )
    return svg.render()


def transpose_tile() -> str:
    svg = Svg(
        1050,
        480,
        "Transpose one tile",
        (
            "A selected source tile at coordinate zero two is transposed and "
            "written to output coordinate two zero."
        ),
    )
    svg.text(35, 45, "Transpose one tile", class_="heading")
    svg.text(
        35,
        80,
        "output_tiles[j, i] = dma_transpose(source_tiles[i, j])",
        class_="code",
    )
    _transpose_coordinate_grid(
        svg,
        x=65,
        y=155,
        rows=2,
        columns=3,
        cell_width=130,
        cell_height=85,
        selected={(0, 2)},
    )
    svg.text(260, 350, "source_tiles (2, 3)", class_="small", anchor="middle")
    svg.line(
        500,
        240,
        650,
        240,
        class_="arrow",
        marker_end="url(#arrow)",
    )
    svg.text(575, 215, "transpose tile data", class_="small", anchor="middle")
    _transpose_coordinate_grid(
        svg,
        x=725,
        y=135,
        rows=3,
        columns=2,
        cell_width=120,
        cell_height=70,
        selected={(2, 0)},
    )
    svg.text(845, 375, "output_tiles (3, 2)", class_="small", anchor="middle")
    return svg.render()


def transpose_coalesced_row() -> str:
    svg = Svg(
        1050,
        520,
        "Transpose a coalesced tile row",
        (
            "One selected source tile row is transposed and written as one "
            "output tile column."
        ),
    )
    svg.text(35, 45, "Transpose a coalesced tile row", class_="heading")
    svg.text(
        35,
        80,
        "src_tiles[i]  ->  out_tiles[:, i]",
        class_="code",
    )
    source_x, source_y = 50, 165
    for row in range(3):
        for column in range(4):
            svg.rect(
                source_x + column * 105,
                source_y + row * 65,
                105,
                65,
                class_="tile-selected" if row == 1 else "tile-muted",
            )
            svg.text(
                source_x + column * 105 + 52.5,
                source_y + row * 65 + 39,
                f"({row},{column})",
                class_="code-small",
                anchor="middle",
            )
    svg.text(260, 395, "one source tile row", class_="small", anchor="middle")

    svg.line(
        500,
        262,
        650,
        262,
        class_="arrow",
        marker_end="url(#arrow)",
    )
    svg.text(575, 235, "transpose_axes=(1, 0)", class_="small", anchor="middle")

    output_x, output_y = 720, 150
    for row in range(4):
        for column in range(3):
            svg.rect(
                output_x + column * 90,
                output_y + row * 55,
                90,
                55,
                class_="tile-selected" if column == 1 else "tile-muted",
            )
            svg.text(
                output_x + column * 90 + 45,
                output_y + row * 55 + 34,
                f"({row},{column})",
                class_="code-small",
                anchor="middle",
            )
    svg.text(
        855,
        395,
        "one output tile column",
        class_="small",
        anchor="middle",
    )
    return svg.render()


def transpose_streamed() -> str:
    svg = Svg(
        1100,
        470,
        "Stream a tile row through transpose slots",
        (
            "A source tile row is transposed through two modulo-reused SBUF "
            "slots and stored as an output tile column."
        ),
    )
    svg.text(35, 45, "Stream a tile row through transpose slots", class_="heading")
    svg.text(
        35,
        80,
        "alloc_stream_buffers(source_row, dim=0, num_slots=2, transpose_axes=(1, 0))",
        class_="code-small",
    )
    source_x, source_y = 40, 175
    for column in range(4):
        svg.rect(
            source_x + column * 115,
            source_y,
            105,
            85,
            class_="tile",
        )
        svg.text(
            source_x + column * 115 + 52.5,
            source_y + 50,
            f"(i,{column})",
            class_="code-small",
            anchor="middle",
        )
    svg.text(265, 295, "source row", class_="small", anchor="middle")

    svg.line(
        515,
        218,
        600,
        218,
        class_="arrow",
        marker_end="url(#arrow)",
    )
    svg.text(558, 190, "dma_transpose", class_="small", anchor="middle")
    for slot in range(2):
        svg.rect(
            625,
            145 + slot * 85,
            135,
            65,
            class_=f"slot-{slot}",
            rx=4,
        )
        svg.text(
            692,
            184 + slot * 85,
            f"slot {slot}",
            class_="subheading",
            anchor="middle",
        )
    svg.text(692, 335, "slot = j % 2", class_="code-small", anchor="middle")

    svg.line(
        785,
        218,
        860,
        218,
        class_="arrow",
        marker_end="url(#arrow)",
    )
    output_x, output_y = 895, 125
    for row in range(4):
        svg.rect(
            output_x,
            output_y + row * 55,
            160,
            55,
            class_="tile-selected",
        )
        svg.text(
            output_x + 80,
            output_y + row * 55 + 34,
            f"({row},i)",
            class_="code-small",
            anchor="middle",
        )
    svg.text(975, 380, "output column", class_="small", anchor="middle")
    return svg.render()


def transpose_block_sharded() -> str:
    svg = Svg(
        1100,
        620,
        "Transpose an interleaved block selection",
        (
            "Rows owned by NeuronCore zero are selected from an interleaved "
            "source, grouped into a vertical two by one block, transposed "
            "through SBUF, and written as a horizontal one by two block."
        ),
    )
    svg.text(35, 45, "Transpose an interleaved block selection", class_="heading")
    svg.text(
        35,
        80,
        "owned_rows = interleaved_indices(...); block_shape = (2, 1)",
        class_="code",
    )

    physical_x, physical_y = 45, 150
    for row in range(6):
        owner = row % 2
        svg.rect(
            physical_x,
            physical_y + row * 55,
            185,
            55,
            fill=COLORS[f"shard_{owner}"],
            stroke=COLORS["line"],
            stroke_width=1,
        )
        svg.text(
            physical_x + 92,
            physical_y + row * 55 + 34,
            f"row {row} / NC{owner}",
            class_="code-small",
            anchor="middle",
        )
    svg.text(137, 520, "physical source rows", class_="small", anchor="middle")

    svg.line(
        255,
        315,
        340,
        315,
        class_="arrow",
        marker_end="url(#arrow)",
    )
    svg.text(298, 290, "select rows 0, 2", class_="small", anchor="middle")
    selected_x, selected_y = 370, 205
    for row, source_row in enumerate((0, 2)):
        svg.rect(
            selected_x,
            selected_y + row * 115,
            185,
            115,
            fill=COLORS["shard_0"],
            stroke=COLORS["block_line"],
            stroke_width=3,
        )
        svg.text(
            selected_x + 92,
            selected_y + row * 115 + 65,
            f"tile row {source_row}",
            class_="code-small",
            anchor="middle",
        )
    svg.rect(
        selected_x,
        selected_y,
        185,
        230,
        fill="none",
        stroke=COLORS["block_line"],
        stroke_width=4,
    )
    svg.text(462, 475, "vertical 2 x 1 block", class_="small", anchor="middle")

    svg.line(
        580,
        320,
        680,
        320,
        class_="arrow",
        marker_end="url(#arrow)",
    )
    svg.text(630, 292, "transpose each tile", class_="small", anchor="middle")
    svg.rect(710, 245, 135, 150, class_="slot-0", rx=4)
    svg.text(777, 307, "SBUF", class_="subheading", anchor="middle")
    svg.text(777, 342, "slot j % 2", class_="code-small", anchor="middle")

    svg.line(
        870,
        320,
        925,
        320,
        class_="arrow",
        marker_end="url(#arrow)",
    )
    output_x, output_y = 950, 270
    for column, source_row in enumerate((0, 2)):
        svg.rect(
            output_x + column * 70,
            output_y,
            70,
            100,
            class_="tile-selected",
        )
        svg.text(
            output_x + column * 70 + 35,
            output_y + 58,
            f"row {source_row}",
            class_="code-small",
            anchor="middle",
        )
    svg.rect(
        output_x,
        output_y,
        140,
        100,
        fill="none",
        stroke=COLORS["block_line"],
        stroke_width=4,
    )
    svg.text(1020, 410, "horizontal 1 x 2 block", class_="small", anchor="middle")
    return svg.render()


def _flow_box(
    svg: Svg,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    title: str,
    detail: str = "",
    fill: str = "surface",
) -> None:
    svg.rect(
        x,
        y,
        width,
        height,
        fill=COLORS[fill],
        stroke=COLORS["line"],
        stroke_width=1.5,
        rx=4,
    )
    title_y = y + height / 2 + (0 if not detail else -5)
    svg.text(
        x + width / 2,
        title_y,
        title,
        class_="subheading",
        anchor="middle",
    )
    if detail:
        svg.text(
            x + width / 2,
            title_y + 27,
            detail,
            class_="code-small",
            anchor="middle",
        )


def _flow_arrow(svg: Svg, x1: int, y1: int, x2: int, y2: int) -> None:
    svg.line(x1, y1, x2, y2, class_="arrow", marker_end="url(#arrow)")


def _draw_matmul_grid(
    svg: Svg,
    *,
    x: int,
    y: int,
    rows: int,
    columns: int,
    cell_width: int,
    cell_height: int,
    row_axis: str,
    column_axis: str,
    selected: set[tuple[int, int]],
    selected_fill: str,
    selected_stroke: str,
) -> None:
    for column in range(columns):
        svg.text(
            x + column * cell_width + cell_width / 2,
            y - 14,
            f"{column_axis}={column}",
            class_="code-small",
            anchor="middle",
        )
    for row in range(rows):
        svg.text(
            x - 14,
            y + row * cell_height + cell_height / 2 + 5,
            f"{row_axis}={row}",
            class_="code-small",
            anchor="end",
        )
        for column in range(columns):
            cell_x = x + column * cell_width
            cell_y = y + row * cell_height
            if (row, column) in selected:
                svg.rect(
                    cell_x,
                    cell_y,
                    cell_width,
                    cell_height,
                    fill=selected_fill,
                    stroke=selected_stroke,
                    stroke_width=2,
                )
            else:
                svg.rect(
                    cell_x,
                    cell_y,
                    cell_width,
                    cell_height,
                    class_="tile-muted",
                )
            svg.text(
                cell_x + cell_width / 2,
                cell_y + cell_height / 2 + 5,
                f"({row},{column})",
                class_="code-small",
                anchor="middle",
            )


def _draw_block_matrix_grid(
    svg: Svg,
    *,
    x: int,
    y: int,
    rows: int,
    columns: int,
    block_width: int,
    block_height: int,
    row_axis: str,
    column_axis: str,
    selected: set[tuple[int, int]],
    selected_fill: str,
    selected_stroke: str,
    show_axis_labels: bool = True,
) -> None:
    if show_axis_labels:
        for column in range(columns):
            svg.text(
                x + column * block_width + block_width / 2,
                y - 14,
                f"{column_axis}={column}",
                class_="code-small",
                anchor="middle",
            )
    for row in range(rows):
        if show_axis_labels:
            svg.text(
                x - 14,
                y + row * block_height + block_height / 2 + 5,
                f"{row_axis}={row}",
                class_="code-small",
                anchor="end",
            )
        for column in range(columns):
            is_selected = (row, column) in selected
            _draw_block_cell(
                svg,
                x=x + column * block_width,
                y=y + row * block_height,
                width=block_width,
                height=block_height,
                fill=selected_fill if is_selected else COLORS["tile"],
                label=f"({row},{column})",
                stroke=selected_stroke if is_selected else COLORS["block_line"],
            )


def blocked_matmul_hierarchy() -> str:
    svg = Svg(
        1280,
        760,
        "Block and tile loops in matrix multiplication",
        (
            "For output block m one n two, the outer reduction walks matching "
            "LHS transpose and RHS blocks. Interior tile loops multiply tiles "
            "within each selected block pair."
        ),
    )
    svg.text(35, 45, "Blocked matrix multiplication", class_="heading")
    svg.text(
        35,
        80,
        "out_blocks[m, n] += lhsT_blocks[k, m].T @ rhs_blocks[k, n]",
        class_="code",
    )

    lhs_x, rhs_x, out_x = 70, 455, 900
    grid_y = 185
    svg.text(170, 130, "lhsT blocks [K, M]", class_="subheading", anchor="middle")
    svg.text(590, 130, "RHS blocks [K, N]", class_="subheading", anchor="middle")
    svg.text(1035, 130, "output blocks [M, N]", class_="subheading", anchor="middle")
    _draw_block_matrix_grid(
        svg,
        x=lhs_x,
        y=grid_y,
        rows=3,
        columns=2,
        block_width=100,
        block_height=72,
        row_axis="k",
        column_axis="m",
        selected={(k, 1) for k in range(3)},
        selected_fill=COLORS["matmul_lhs"],
        selected_stroke=COLORS["matmul_lhs_line"],
    )
    _draw_block_matrix_grid(
        svg,
        x=rhs_x,
        y=grid_y,
        rows=3,
        columns=3,
        block_width=90,
        block_height=72,
        row_axis="k",
        column_axis="n",
        selected={(k, 2) for k in range(3)},
        selected_fill=COLORS["matmul_rhs"],
        selected_stroke=COLORS["matmul_rhs_line"],
    )
    _draw_block_matrix_grid(
        svg,
        x=out_x,
        y=grid_y,
        rows=2,
        columns=3,
        block_width=90,
        block_height=108,
        row_axis="m",
        column_axis="n",
        selected={(1, 2)},
        selected_fill=COLORS["matmul_out"],
        selected_stroke=COLORS["matmul_out_line"],
    )

    svg.text(40, 505, "Inside one k step", class_="subheading")
    _draw_block_cell(
        svg,
        x=170,
        y=545,
        width=180,
        height=125,
        fill=COLORS["matmul_lhs"],
        label="lhsT block tiles",
        stroke=COLORS["matmul_lhs_line"],
    )
    _draw_block_cell(
        svg,
        x=500,
        y=545,
        width=180,
        height=125,
        fill=COLORS["matmul_rhs"],
        label="RHS block tiles",
        stroke=COLORS["matmul_rhs_line"],
    )
    _draw_block_cell(
        svg,
        x=890,
        y=545,
        width=205,
        height=125,
        fill=COLORS["matmul_out"],
        label="PSUM output tiles",
        stroke=COLORS["matmul_out_line"],
    )
    _flow_arrow(svg, 350, 607, 500, 607)
    _flow_arrow(svg, 680, 607, 890, 607)
    svg.text(425, 580, "p", class_="code", anchor="middle")
    svg.text(785, 580, "i, j", class_="code", anchor="middle")
    svg.text(
        640,
        725,
        "Outer loops choose blocks; inner p, i, and j loops address their tiles.",
        class_="label",
        anchor="middle",
    )
    return svg.render()


def simple_tiled_matmul() -> str:
    svg = Svg(
        1260,
        500,
        "Tile-grid coordinates in matrix multiplication",
        (
            "For a fixed output coordinate m equals one and n equals two, "
            "the reduction loop walks corresponding tiles from the lhsT and "
            "rhs tile grids."
        ),
    )
    svg.text(
        35,
        45,
        "Tile-grid coordinates in matrix multiplication",
        class_="heading",
    )
    svg.text(
        35,
        78,
        "out_tiles[m, n] = sum_k(lhsT_tiles[k, m].T @ rhs_tiles[k, n])",
        class_="code",
    )

    lhs_x, rhs_x, out_x = 70, 475, 890
    grid_y = 190
    lhs_width, rhs_width, out_width = 240, 280, 280

    svg.text(
        lhs_x + lhs_width / 2,
        125,
        "lhsT_tiles [K, M]",
        class_="subheading",
        anchor="middle",
    )
    svg.text(
        rhs_x + rhs_width / 2,
        125,
        "rhs_tiles [K, N]",
        class_="subheading",
        anchor="middle",
    )
    svg.text(
        out_x + out_width / 2,
        125,
        "out_tiles [M, N]",
        class_="subheading",
        anchor="middle",
    )

    _draw_matmul_grid(
        svg,
        x=lhs_x,
        y=grid_y,
        rows=4,
        columns=3,
        cell_width=80,
        cell_height=60,
        row_axis="k",
        column_axis="m",
        selected={(row, 1) for row in range(4)},
        selected_fill=COLORS["matmul_lhs"],
        selected_stroke=COLORS["matmul_lhs_line"],
    )
    _draw_matmul_grid(
        svg,
        x=rhs_x,
        y=grid_y,
        rows=4,
        columns=4,
        cell_width=70,
        cell_height=60,
        row_axis="k",
        column_axis="n",
        selected={(row, 2) for row in range(4)},
        selected_fill=COLORS["matmul_rhs"],
        selected_stroke=COLORS["matmul_rhs_line"],
    )
    _draw_matmul_grid(
        svg,
        x=out_x,
        y=grid_y,
        rows=3,
        columns=4,
        cell_width=70,
        cell_height=80,
        row_axis="m",
        column_axis="n",
        selected={(1, 2)},
        selected_fill=COLORS["matmul_out"],
        selected_stroke=COLORS["matmul_out_line"],
    )

    svg.text(
        lhs_x + lhs_width / 2,
        465,
        "lhsT_tiles[k, 1]",
        class_="code",
        anchor="middle",
    )
    svg.text(
        rhs_x + rhs_width / 2,
        465,
        "rhs_tiles[k, 2]",
        class_="code",
        anchor="middle",
    )
    svg.text(
        out_x + out_width / 2,
        465,
        "out_tiles[1, 2]",
        class_="code",
        anchor="middle",
    )

    svg.text(392, 320, "x", class_="subheading", anchor="middle")
    svg.text(822, 140, "sum over k", class_="small", anchor="middle")
    _flow_arrow(svg, 785, 158, 870, 158)

    return svg.render()


def runtime_scalar_selection() -> str:
    svg = Svg(
        960,
        520,
        "Select a tile with a runtime scalar",
        (
            "A runtime scalar supplies the first grid coordinate while a "
            "compile-time integer fixes the second coordinate."
        ),
    )
    svg.text(35, 45, "Runtime scalar selection", class_="heading")
    svg.text(35, 78, "src_view = src_tiles[index_sbuf, 0]", class_="code")
    _flow_box(
        svg,
        x=45,
        y=175,
        width=190,
        height=100,
        title="runtime scalar",
        detail="index_sbuf = i",
        fill="partial",
    )
    _flow_box(
        svg,
        x=300,
        y=165,
        width=225,
        height=120,
        title="grid key",
        detail="[i, 0]",
    )
    svg.text(350, 312, "i: runtime", class_="small", anchor="middle")
    svg.text(475, 312, "0: compile time", class_="small", anchor="middle")
    _flow_arrow(svg, 235, 225, 300, 225)

    grid_x, cell_width, cell_height = 645, 95, 60
    svg.text(787.5, 108, "tile grid", class_="subheading", anchor="middle")
    rows = (
        (130, "0"),
        (190, "1"),
        (300, "i"),
        (410, "R-1"),
    )
    for row_y, row_label in rows:
        for column in range(3):
            class_name = (
                "tile-selected" if row_label == "i" and column == 0 else "tile-muted"
            )
            svg.rect(
                grid_x + column * cell_width,
                row_y,
                cell_width,
                cell_height,
                class_=class_name,
            )
            svg.text(
                grid_x + column * cell_width + cell_width / 2,
                row_y + cell_height / 2 + 5,
                f"({row_label},{column})",
                class_="code-small",
                anchor="middle",
            )
    for ellipsis_y in (275, 385):
        for column in range(3):
            svg.text(
                grid_x + column * cell_width + cell_width / 2,
                ellipsis_y,
                "...",
                class_="code",
                anchor="middle",
            )
    _flow_arrow(svg, 525, 225, 635, 330)
    return svg.render()


def _indirect_rows(*, scatter: bool) -> str:
    title = "Scatter tile rows" if scatter else "Gather tile rows"
    description = (
        "Packed source rows are written to runtime-selected output rows."
        if scatter
        else "Runtime-selected source rows are packed into one output tile."
    )
    svg = Svg(1040, 560, title, description)
    svg.text(35, 45, title, class_="heading")
    expression = (
        "output_tiles[index_sbuf, j] <- source_tiles[i, j]"
        if scatter
        else "data_tiles[index_sbuf, j] -> output_tiles[i, j]"
    )
    svg.text(35, 78, expression, class_="code")
    left_x, right_x, top_y = 85, 700, 135
    row_height, width = 58, 250
    runtime_order = (3, 0, 4)
    for row in range(5):
        svg.rect(
            left_x,
            top_y + row * row_height,
            width,
            row_height,
            class_="tile-selected" if row in runtime_order else "tile-muted",
        )
        svg.text(
            left_x + width / 2,
            top_y + row * row_height + 36,
            f"row {row}",
            class_="code-small",
            anchor="middle",
        )
    for packed_row, source_row in enumerate(runtime_order):
        svg.rect(
            right_x,
            top_y + packed_row * row_height,
            width,
            row_height,
            class_="tile-selected",
        )
        right_label = (
            f"destination row {source_row}" if scatter else f"packed row {packed_row}"
        )
        svg.text(
            right_x + width / 2,
            top_y + packed_row * row_height + 36,
            right_label,
            class_="code-small",
            anchor="middle",
        )
        source_y = top_y + source_row * row_height + row_height / 2
        packed_y = top_y + packed_row * row_height + row_height / 2
        if scatter:
            _flow_arrow(svg, right_x, packed_y, left_x + width + 8, source_y)
        else:
            _flow_arrow(svg, left_x + width, source_y, right_x - 8, packed_y)
    svg.text(
        520,
        495,
        "index_sbuf = [3, 0, 4]",
        class_="code",
        anchor="middle",
    )
    return svg.render()


def gather_rows() -> str:
    return _indirect_rows(scatter=False)


def scatter_rows() -> str:
    return _indirect_rows(scatter=True)


def partial_index_gather() -> str:
    svg = Svg(
        1080,
        500,
        "Carry a partial index tile through gather",
        (
            "A full 128-entry index tile and a partial 72-entry index tile "
            "produce gathered data views with matching partition extents."
        ),
    )
    svg.text(35, 45, "Partial index tiles preserve gather extent", class_="heading")
    svg.text(185, 105, "Index tiles", class_="subheading", anchor="middle")
    svg.text(855, 105, "Gathered data views", class_="subheading", anchor="middle")

    left_x, right_x = 70, 700
    full_y, partial_y = 145, 345
    left_width, right_width = 230, 300
    full_height, partial_height = 140, 78

    svg.rect(
        left_x,
        full_y,
        left_width,
        full_height,
        fill=COLORS["selected"],
        stroke=COLORS["selected_strong"],
        stroke_width=2,
    )
    svg.text(
        left_x + left_width / 2,
        full_y + 58,
        "index tile 0",
        class_="label",
        anchor="middle",
    )
    svg.text(
        left_x + left_width / 2,
        full_y + 92,
        "128 valid indices",
        class_="code-small",
        anchor="middle",
    )

    svg.rect(
        left_x,
        partial_y,
        left_width,
        partial_height,
        fill=COLORS["partial"],
        stroke=COLORS["partial_line"],
        stroke_width=2,
    )
    svg.text(
        left_x + left_width / 2,
        partial_y + 31,
        "index tile 1",
        class_="label",
        anchor="middle",
    )
    svg.text(
        left_x + left_width / 2,
        partial_y + 59,
        "72 valid indices",
        class_="code-small",
        anchor="middle",
    )

    svg.rect(
        right_x,
        full_y,
        right_width,
        full_height,
        fill=COLORS["selected"],
        stroke=COLORS["selected_strong"],
        stroke_width=2,
    )
    svg.text(
        right_x + right_width / 2,
        full_y + 58,
        "resident data view",
        class_="label",
        anchor="middle",
    )
    svg.text(
        right_x + right_width / 2,
        full_y + 92,
        "128 x 512",
        class_="code",
        anchor="middle",
    )

    svg.rect(
        right_x,
        partial_y,
        right_width,
        partial_height,
        fill=COLORS["partial"],
        stroke=COLORS["partial_line"],
        stroke_width=2,
    )
    svg.text(
        right_x + right_width / 2,
        partial_y + 31,
        "resident data view",
        class_="label",
        anchor="middle",
    )
    svg.text(
        right_x + right_width / 2,
        partial_y + 59,
        "72 x 512",
        class_="code",
        anchor="middle",
    )

    _flow_arrow(
        svg,
        left_x + left_width + 15,
        full_y + full_height / 2,
        right_x - 15,
        full_y + full_height / 2,
    )
    svg.text(505, 200, "K = 128", class_="code", anchor="middle")
    _flow_arrow(
        svg,
        left_x + left_width + 15,
        partial_y + partial_height / 2,
        right_x - 15,
        partial_y + partial_height / 2,
    )
    svg.text(505, 365, "K = 72", class_="code", anchor="middle")
    return svg.render()


def gather_transpose() -> str:
    svg = Svg(
        1080,
        520,
        "Gather and transpose",
        (
            "A runtime vector gathers source rows and dma_transpose writes "
            "the packed rows as output columns."
        ),
    )
    svg.text(35, 45, "Gather and transpose", class_="heading")
    svg.text(
        35,
        78,
        "dma_transpose(data_tiles[index_sbuf, 0])",
        class_="code",
    )
    for row in range(5):
        selected = row in (1, 3, 4)
        svg.rect(
            55,
            130 + row * 55,
            220,
            55,
            class_="tile-selected" if selected else "tile-muted",
        )
        svg.text(
            165,
            165 + row * 55,
            f"source row {row}",
            class_="code-small",
            anchor="middle",
        )
    _flow_box(
        svg,
        x=390,
        y=205,
        width=235,
        height=115,
        title="dma_transpose",
        detail="indices [3, 1, 4]",
    )
    _flow_arrow(svg, 275, 267, 390, 267)
    _flow_arrow(svg, 625, 267, 745, 267)
    for column, source_row in enumerate((3, 1, 4)):
        svg.rect(
            760 + column * 90,
            150,
            90,
            235,
            class_="tile-selected",
        )
        svg.text(
            805 + column * 90,
            275,
            f"row {source_row}",
            class_="code-small",
            anchor="middle",
            transform=f"rotate(-90 {805 + column * 90} 275)",
        )
    svg.text(895, 430, "packed output columns", class_="label", anchor="middle")
    return svg.render()


def block_interior() -> str:
    svg = Svg(
        1160,
        700,
        "Coalesce movement and keep tile-level compute",
        (
            "Six tiles move from HBM to SBUF with six per-tile DMA "
            "instructions or one coalesced block-view DMA. Converting the "
            "SBUF block to a tile grid exposes the same six compute tiles "
            "without moving data."
        ),
    )
    svg.text(
        35,
        45,
        "Coalesce movement, keep tile-level compute",
        class_="heading",
    )
    svg.text(
        35,
        78,
        "The same six tiles move in both cases; only the DMA grain changes.",
        class_="label",
    )

    cell_width, cell_height = 72, 54
    grid_width, grid_height = 3 * cell_width, 2 * cell_height
    source_x, destination_x = 205, 805

    # Per-tile movement.
    svg.text(35, 145, "Per-tile movement", class_="subheading")
    svg.text(
        source_x + grid_width / 2,
        165,
        "HBM tile views",
        class_="small",
        anchor="middle",
    )
    svg.text(
        destination_x + grid_width / 2,
        165,
        "SBUF tiles",
        class_="small",
        anchor="middle",
    )
    _draw_grid(
        svg,
        x=source_x,
        y=180,
        rows=2,
        columns=3,
        cell_width=cell_width,
        cell_height=cell_height,
        labels=True,
    )
    _draw_grid(
        svg,
        x=destination_x,
        y=180,
        rows=2,
        columns=3,
        cell_width=cell_width,
        cell_height=cell_height,
        labels=True,
    )
    svg.text(
        630,
        165,
        "6 DMA instructions",
        class_="label",
        anchor="middle",
    )
    for index in range(6):
        arrow_y = 184 + index * 20
        _flow_arrow(svg, 485, arrow_y, 755, arrow_y)

    svg.line(35, 350, 1125, 350, class_="thin-line")

    # Block-view movement.
    svg.text(35, 410, "Block-view movement", class_="subheading")
    svg.text(
        source_x + grid_width / 2,
        430,
        "block_view in HBM",
        class_="code-small",
        anchor="middle",
    )
    svg.text(
        destination_x + grid_width / 2,
        430,
        "block_sbuf in SBUF",
        class_="code-small",
        anchor="middle",
    )
    all_tiles = {(row, column) for row in range(2) for column in range(3)}
    _draw_grid(
        svg,
        x=source_x,
        y=445,
        rows=2,
        columns=3,
        cell_width=cell_width,
        cell_height=cell_height,
        selected=all_tiles,
        labels=True,
    )
    svg.rect(
        source_x,
        445,
        grid_width,
        grid_height,
        fill="none",
        stroke=COLORS["block_line"],
        stroke_width=4,
    )
    _draw_grid(
        svg,
        x=destination_x,
        y=445,
        rows=2,
        columns=3,
        cell_width=cell_width,
        cell_height=cell_height,
        selected=all_tiles,
        labels=True,
    )
    svg.rect(
        destination_x,
        445,
        grid_width,
        grid_height,
        fill="none",
        stroke=COLORS["block_line"],
        stroke_width=4,
    )
    _flow_arrow(svg, 485, 499, 755, 499)
    svg.text(
        620,
        480,
        "1 coalesced DMA",
        class_="label",
        anchor="middle",
    )

    view_x = destination_x + grid_width / 2
    svg.line(
        view_x,
        555,
        view_x,
        600,
        class_="dashed-line",
    )
    svg.text(
        view_x,
        630,
        "tiles_sbuf = nl.tiles(block_sbuf)",
        class_="code",
        anchor="middle",
    )
    svg.text(
        view_x,
        662,
        "View only; no data movement. Exposes six compute tiles.",
        class_="small",
        anchor="middle",
    )
    return svg.render()


def partial_block_cases() -> str:
    svg = Svg(
        1180,
        640,
        "Partial blocks along the free and partition dimensions",
        (
            "A 500 by 500 logical region tiled by 128 by 128 and grouped into "
            "two by two tile blocks. Blocks in the first row are representable "
            "as one operand. Blocks in the second row span a 128-row tile and a "
            "116-row tile, so each needs one transfer per partition extent."
        ),
    )
    svg.text(35, 45, "Partial blocks: F remainder versus P remainder", class_="heading")
    svg.text(
        35,
        78,
        "element_shape = (500, 500), tile_shape = (128, 128), block_shape = (2, 2)",
        class_="code",
    )

    origin_x, origin_y = 150, 140
    full_w, full_h = 104, 84
    tail_w = full_w * 116 / 128
    tail_h = full_h * 116 / 128

    widths = [full_w, full_w, full_w, tail_w]
    heights = [full_h, full_h, full_h, tail_h]
    offsets_x = [origin_x + sum(widths[:c]) for c in range(5)]
    offsets_y = [origin_y + sum(heights[:r]) for r in range(5)]

    svg.text(
        offsets_x[0] + (offsets_x[4] - offsets_x[0]) / 2,
        origin_y - 24,
        "F dimension  (tile extents 128, 128, 128, 116)",
        class_="label",
        anchor="middle",
    )
    svg.text(
        origin_x - 26,
        origin_y + (offsets_y[4] - origin_y) / 2,
        "P dimension",
        class_="label",
        anchor="middle",
        transform=(
            f"rotate(-90 {_number(origin_x - 26)} "
            f"{_number(origin_y + (offsets_y[4] - origin_y) / 2)})"
        ),
    )

    # Reserved capacity behind the trailing tiles, drawn before the tiles.
    svg.rect(
        offsets_x[3] + tail_w,
        origin_y,
        full_w - tail_w,
        offsets_y[4] - origin_y,
        fill=COLORS["surface"],
        stroke=COLORS["line"],
        stroke_width=1,
    )
    svg.rect(
        origin_x,
        offsets_y[3] + tail_h,
        offsets_x[4] - origin_x + (full_w - tail_w),
        full_h - tail_h,
        fill=COLORS["surface"],
        stroke=COLORS["line"],
        stroke_width=1,
    )

    for row in range(4):
        for col in range(4):
            partial = row == 3 or col == 3
            row_extent = 116 if row == 3 else 128
            col_extent = 116 if col == 3 else 128
            svg.rect(
                offsets_x[col],
                offsets_y[row],
                widths[col],
                heights[row],
                class_="partial" if partial else "tile-selected",
            )
            svg.text(
                offsets_x[col] + widths[col] / 2,
                offsets_y[row] + heights[row] / 2 + 5,
                f"{row_extent}x{col_extent}",
                class_="code-small",
                anchor="middle",
            )

    # Heavy outlines separate the four blocks.
    for block_row in range(2):
        for block_col in range(2):
            svg.rect(
                offsets_x[block_col * 2],
                offsets_y[block_row * 2],
                offsets_x[block_col * 2 + 2] - offsets_x[block_col * 2],
                offsets_y[block_row * 2 + 2] - offsets_y[block_row * 2],
                fill="none",
                stroke=COLORS["block_line"],
                stroke_width=4,
            )

    panel_x = 700
    svg.rect(
        panel_x,
        origin_y - 46,
        440,
        offsets_y[4] - origin_y + 92,
        class_="panel",
    )
    svg.text(panel_x + 24, origin_y - 16, "Moving each block", class_="subheading")

    rows = [
        ("blocks[0, 0]", "no remainder", "one DMA", True),
        ("blocks[0, 1]", "F remainder only", "one DMA", True),
        ("blocks[1, 0]", "P remainder", "split in two", False),
        ("blocks[1, 1]", "P and F remainder", "split in two", False),
    ]
    row_y = origin_y + 24
    for name, kind, verdict, representable in rows:
        svg.rect(
            panel_x + 24,
            row_y - 20,
            18,
            18,
            class_="tile-selected" if representable else "partial",
        )
        svg.text(panel_x + 56, row_y - 5, name, class_="code-small")
        svg.text(panel_x + 186, row_y - 5, kind, class_="small")
        svg.text(panel_x + 330, row_y - 5, verdict, class_="code-small")
        row_y += 48

    svg.text(
        panel_x + 24,
        row_y + 4,
        "A remainder along F keeps one partition extent,",
        class_="small",
    )
    svg.text(
        panel_x + 24,
        row_y + 32,
        "so .data still describes the whole block. A",
        class_="small",
    )
    svg.text(
        panel_x + 24,
        row_y + 60,
        "remainder along P mixes 128 and 116, which no",
        class_="small",
    )
    svg.text(
        panel_x + 24,
        row_y + 88,
        "single operand can express.",
        class_="small",
    )

    svg.text(
        offsets_x[0],
        offsets_y[4] + 52,
        "Shaded strips are reserved capacity outside the logical extent.",
        class_="small",
    )
    return svg.render()


def _timeline_operation(
    svg: Svg,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    label: str,
    slot: int,
) -> None:
    stroke = (
        COLORS["selected_strong"]
        if slot == 0
        else COLORS["partial_line"]
        if slot == 1
        else COLORS["stream_2_line"]
    )
    svg.rect(
        x,
        y,
        width,
        height,
        fill=COLORS[f"stream_{slot}"],
        stroke=stroke,
        stroke_width=1.5,
        rx=4,
    )
    svg.text(
        x + width / 2,
        y + height / 2 - 2,
        label,
        class_="label",
        anchor="middle",
    )
    svg.text(
        x + width / 2,
        y + height / 2 + 24,
        f"slot {slot}",
        class_="code-small",
        anchor="middle",
    )


def stream_tensor_step() -> str:
    svg = Svg(
        1120,
        540,
        "Stream an NkiTensor along one dimension",
        (
            "A rank-three NkiTensor is divided into eight logical slices along "
            "dimension one. Slice two is selected and mapped to physical SBUF "
            "slot zero in a two-slot pool."
        ),
    )
    svg.text(35, 45, "Stream an NkiTensor", class_="heading")
    svg.text(
        35,
        78,
        "src.shape = (128, 8, 128), dim = 1, num_slots = 2",
        class_="code",
    )

    start_x, y = 55, 145
    cell_width, gap = 118, 10
    for m in range(8):
        x = start_x + m * (cell_width + gap)
        svg.text(
            x + cell_width / 2,
            y - 18,
            f"m={m}",
            class_="code-small",
            anchor="middle",
        )
        svg.rect(
            x,
            y,
            cell_width,
            95,
            class_="tile-selected" if m == 2 else "tile-muted",
            rx=3,
        )
        svg.text(
            x + cell_width / 2,
            y + 45,
            f"[:, {m}, :]",
            class_="code-small",
            anchor="middle",
        )
        svg.text(
            x + cell_width / 2,
            y + 71,
            "128 x 128",
            class_="small",
            anchor="middle",
        )

    selected_center = start_x + 2 * (cell_width + gap) + cell_width / 2
    svg.line(
        selected_center,
        y + 95,
        440,
        330,
        class_="arrow",
        marker_end="url(#arrow)",
    )
    svg.text(335, 280, "logical step m = 2", class_="label", anchor="middle")

    for slot, x in enumerate((350, 610)):
        svg.rect(x, 335, 210, 100, class_=f"slot-{slot}", rx=4)
        svg.text(
            x + 105,
            378,
            f"SBUF slot {slot}",
            class_="subheading",
            anchor="middle",
        )
        svg.text(
            x + 105,
            408,
            "(128, 128)",
            class_="code-small",
            anchor="middle",
        )

    svg.text(
        560,
        492,
        "logical steps 0..7 map to slots: 0, 1, 0, 1, 0, 1, 0, 1",
        class_="code",
        anchor="middle",
    )
    return svg.render()


def stream_tile_column_step() -> str:
    svg = Svg(
        1120,
        620,
        "Stream one complete tile column per step",
        (
            "A four by six tile grid is streamed along dimension one. The "
            "complete four-tile column at logical step two maps to physical "
            "slot zero."
        ),
    )
    svg.text(35, 45, "Stream a complete tile column", class_="heading")
    svg.text(
        35,
        78,
        "nl.alloc_stream_buffers(src_tiles, dim=1, num_slots=2)",
        class_="code",
    )

    grid_x, grid_y = 55, 160
    cell_width, cell_height = 108, 76
    for row in range(4):
        for column in range(6):
            x = grid_x + column * cell_width
            y = grid_y + row * cell_height
            svg.rect(
                x,
                y,
                cell_width,
                cell_height,
                class_="tile-selected" if column == 2 else "tile-muted",
            )
            svg.text(
                x + cell_width / 2,
                y + cell_height / 2 + 5,
                f"({row},{column})",
                class_="code-small",
                anchor="middle",
            )
    for column in range(6):
        svg.text(
            grid_x + column * cell_width + cell_width / 2,
            grid_y + 4 * cell_height + 24,
            f"j={column}",
            class_="code-small",
            anchor="middle",
        )
    svg.rect(
        grid_x + 2 * cell_width,
        grid_y,
        cell_width,
        4 * cell_height,
        fill="none",
        stroke=COLORS["selected_strong"],
        stroke_width=4,
    )
    svg.text(
        grid_x + 2.5 * cell_width,
        135,
        "step j = 2",
        class_="label",
        anchor="middle",
    )

    slot_y, slot_width, slot_height = 165, 130, 76
    for slot, slot_x in ((0, 790), (1, 955)):
        svg.text(
            slot_x + slot_width / 2,
            135,
            f"SBUF slot {slot}",
            class_="subheading",
            anchor="middle",
        )
        for row in range(4):
            svg.rect(
                slot_x,
                slot_y + row * slot_height,
                slot_width,
                slot_height,
                class_=f"slot-{slot}",
            )
            svg.text(
                slot_x + slot_width / 2,
                slot_y + row * slot_height + slot_height / 2 + 5,
                f"tile {row}",
                class_="code-small",
                anchor="middle",
            )
    source_center_x = grid_x + 3 * cell_width
    _flow_arrow(svg, source_center_x, 312, 790, 312)
    svg.text(725, 287, "one DMA", class_="label", anchor="middle")
    svg.text(
        890,
        520,
        "Each physical slot holds one complete column.",
        class_="label",
        anchor="middle",
    )
    return svg.render()


def pipeline_sequential() -> str:
    svg = Svg(
        1100,
        430,
        "Sequential load and compute",
        (
            "A single stream slot serializes three load and compute pairs. "
            "The compute engine is idle during each DMA, and the DMA engine is "
            "idle during each compute operation."
        ),
    )
    svg.text(35, 45, "Sequential execution", class_="heading")
    svg.text(
        35,
        78,
        "One slot: load(k) must complete before compute(k)",
        class_="code",
    )

    start_x, column_width = 190, 145
    for time in range(6):
        center_x = start_x + time * column_width + 62
        svg.text(
            center_x,
            128,
            f"t{time}",
            class_="code",
            anchor="middle",
        )
        svg.line(
            start_x + time * column_width,
            142,
            start_x + time * column_width,
            340,
            class_="thin-line",
        )
    svg.text(155, 205, "DMA load", class_="label", anchor="end")
    svg.text(155, 315, "Compute", class_="label", anchor="end")

    for item in range(3):
        _timeline_operation(
            svg,
            x=start_x + item * 2 * column_width,
            y=165,
            width=125,
            height=70,
            label=f"load {item}",
            slot=0,
        )
        _timeline_operation(
            svg,
            x=start_x + (item * 2 + 1) * column_width,
            y=275,
            width=125,
            height=70,
            label=f"compute {item}",
            slot=0,
        )
    svg.text(
        550,
        395,
        "The stages alternate; no DMA and compute operations overlap.",
        class_="label",
        anchor="middle",
    )
    return svg.render()


def pipeline_two_stage() -> str:
    svg = Svg(
        1100,
        500,
        "Double-buffered two-stage pipeline",
        (
            "Four logical items move through DMA load and compute stages. "
            "Load k plus one uses the physical slot opposite compute k during "
            "the steady state."
        ),
    )
    svg.text(35, 45, "Two-stage pipeline", class_="heading")
    svg.text(
        35,
        78,
        "load(k + 1) overlaps compute(k) on a different physical slot",
        class_="code",
    )

    start_x, column_width = 205, 165
    for time in range(5):
        center_x = start_x + time * column_width + 68
        svg.text(
            center_x,
            142,
            f"t{time}",
            class_="code",
            anchor="middle",
        )
        svg.line(
            start_x + time * column_width,
            155,
            start_x + time * column_width,
            390,
            class_="thin-line",
        )
    svg.text(165, 235, "DMA load", class_="label", anchor="end")
    svg.text(165, 365, "Compute", class_="label", anchor="end")

    for item in range(4):
        slot = item % 2
        _timeline_operation(
            svg,
            x=start_x + item * column_width,
            y=195,
            width=138,
            height=76,
            label=f"load {item}",
            slot=slot,
        )
        _timeline_operation(
            svg,
            x=start_x + (item + 1) * column_width,
            y=325,
            width=138,
            height=76,
            label=f"compute {item}",
            slot=slot,
        )
    svg.text(275, 455, "Prologue", class_="subheading", anchor="middle")
    svg.text(610, 455, "Steady state", class_="subheading", anchor="middle")
    svg.text(930, 455, "Epilogue", class_="subheading", anchor="middle")
    return svg.render()


def pipeline_three_stage() -> str:
    svg = Svg(
        1120,
        620,
        "Triple-buffered three-stage pipeline",
        (
            "Four logical items move through load, in-place compute, and store "
            "stages. In the steady state, three consecutive items occupy three "
            "different physical slots."
        ),
    )
    svg.text(35, 45, "Three-stage pipeline", class_="heading")
    svg.text(
        35,
        78,
        "steady state: load(k), compute(k - 1), store(k - 2)",
        class_="code",
    )

    start_x, column_width = 190, 145
    for time in range(6):
        center_x = start_x + time * column_width + 62
        svg.text(
            center_x,
            145,
            f"t{time}",
            class_="code",
            anchor="middle",
        )
        svg.line(
            start_x + time * column_width,
            158,
            start_x + time * column_width,
            535,
            class_="thin-line",
        )
    rows = (("DMA load", 195), ("Compute", 325), ("DMA store", 455))
    for label, y in rows:
        svg.text(155, y + 38, label, class_="label", anchor="end")

    for item in range(4):
        slot = item % 3
        _timeline_operation(
            svg,
            x=start_x + item * column_width,
            y=195,
            width=125,
            height=76,
            label=f"load {item}",
            slot=slot,
        )
        _timeline_operation(
            svg,
            x=start_x + (item + 1) * column_width,
            y=325,
            width=125,
            height=76,
            label=f"compute {item}",
            slot=slot,
        )
        _timeline_operation(
            svg,
            x=start_x + (item + 2) * column_width,
            y=455,
            width=125,
            height=76,
            label=f"store {item}",
            slot=slot,
        )
    svg.text(255, 585, "Prologue", class_="subheading", anchor="middle")
    svg.text(610, 585, "Steady state", class_="subheading", anchor="middle")
    svg.text(980, 585, "Epilogue", class_="subheading", anchor="middle")
    return svg.render()


def stream_partial_step() -> str:
    svg = Svg(
        1080,
        500,
        "Clamp the final stream step to its valid extent",
        (
            "A full-capacity physical stream slot contains reserved tail "
            "capacity. The final logical stream index returns a smaller "
            "zero-copy view that exposes only the valid extent."
        ),
    )
    svg.text(35, 45, "Final partial stream step", class_="heading")
    svg.text(
        35,
        78,
        "buffers[last] is a clamped view over its modulo-selected slot",
        class_="code",
    )

    physical_x, physical_y = 90, 155
    physical_width, physical_height = 330, 220
    valid_height = 155
    svg.text(
        physical_x + physical_width / 2,
        130,
        "Physical slot capacity",
        class_="subheading",
        anchor="middle",
    )
    svg.rect(
        physical_x,
        physical_y,
        physical_width,
        valid_height,
        fill=COLORS["selected"],
        stroke=COLORS["selected_strong"],
        stroke_width=2,
    )
    svg.text(
        physical_x + physical_width / 2,
        physical_y + 82,
        "valid final extent",
        class_="label",
        anchor="middle",
    )
    svg.rect(
        physical_x,
        physical_y + valid_height,
        physical_width,
        physical_height - valid_height,
        fill=COLORS["surface"],
        stroke=COLORS["line"],
        stroke_width=1.5,
    )
    svg.text(
        physical_x + physical_width / 2,
        physical_y + valid_height + 40,
        "reserved capacity",
        class_="small",
        anchor="middle",
    )

    _flow_arrow(svg, 450, 265, 625, 265)
    svg.text(537, 238, "zero-copy view", class_="label", anchor="middle")

    view_x, view_y = 660, 155
    view_width, view_height = 330, 155
    svg.text(
        view_x + view_width / 2,
        130,
        "buffers[last]",
        class_="subheading",
        anchor="middle",
    )
    svg.rect(
        view_x,
        view_y,
        view_width,
        view_height,
        fill=COLORS["selected"],
        stroke=COLORS["selected_strong"],
        stroke_width=2,
        rx=3,
    )
    svg.text(
        view_x + view_width / 2,
        view_y + 70,
        "exact logical shape",
        class_="label",
        anchor="middle",
    )
    svg.text(
        view_x + view_width / 2,
        view_y + 103,
        "passed directly to DMA",
        class_="small",
        anchor="middle",
    )
    svg.text(
        540,
        440,
        "The unused tail remains allocated but is not part of the final DMA operand.",
        class_="label",
        anchor="middle",
    )
    return svg.render()


def streamed_blocked_matmul() -> str:
    svg = Svg(
        1280,
        1330,
        "Streamed blocked matrix multiplication",
        (
            "A blue lhsT block column remains resident while a green RHS "
            "block column streams in reduction order. The current blocks "
            "expand into interior tile grids and accumulate into a dark "
            "purple four by two PSUM tile grid. The completed result moves "
            "through a light purple SBUF tile grid before one coalesced DMA "
            "stores the selected HBM output block."
        ),
    )
    svg.text(35, 45, "Streamed blocked matmul", class_="heading")
    svg.text(
        35,
        78,
        "One resident lhsT column and one streamed RHS column "
        "produce one output block.",
        class_="label",
    )

    block_y = 150
    block_width = 100
    block_height = 52
    current_k = 1

    def draw_operand_grid(
        *,
        x: int,
        title: str,
        column_axis: str,
        selected_column: int,
        selected_fill: str,
        selected_stroke: str,
        current_fill: str,
    ) -> None:
        svg.text(
            x + 150,
            112,
            title,
            class_="subheading",
            anchor="middle",
        )
        for column in range(3):
            svg.text(
                x + column * block_width + block_width / 2,
                block_y - 14,
                f"{column_axis}={column}",
                class_="code-small",
                anchor="middle",
            )
        for row in range(4):
            svg.text(
                x - 14,
                block_y + row * block_height + block_height / 2 + 5,
                f"k={row}",
                class_="code-small",
                anchor="end",
            )
            for column in range(3):
                is_selected = column == selected_column
                is_current = is_selected and row == current_k
                fill = COLORS["tile"]
                stroke = COLORS["block_line"]
                if is_selected:
                    fill = selected_fill
                    stroke = selected_stroke
                if is_current:
                    fill = current_fill
                cell_x = x + column * block_width
                cell_y = block_y + row * block_height
                svg.rect(
                    cell_x,
                    cell_y,
                    block_width,
                    block_height,
                    fill=fill,
                    stroke=stroke,
                    stroke_width=2,
                )
                svg.text(
                    cell_x + block_width / 2,
                    cell_y + block_height / 2 + 5,
                    f"({row},{column})",
                    class_="code-small",
                    anchor="middle",
                )

    def draw_tile_grid(
        *,
        x: int,
        y: int,
        rows: int,
        columns: int,
        cell_width: int,
        cell_height: int,
        row_axis: str,
        column_axis: str,
        label_prefix: str,
        fill: str,
        stroke: str,
        show_axes: bool = True,
    ) -> None:
        if show_axes:
            for column in range(columns):
                svg.text(
                    x + column * cell_width + cell_width / 2,
                    y - 13,
                    f"{column_axis}={column}",
                    class_="code-small",
                    anchor="middle",
                )
        for row in range(rows):
            if show_axes:
                svg.text(
                    x - 12,
                    y + row * cell_height + cell_height / 2 + 5,
                    f"{row_axis}={row}",
                    class_="code-small",
                    anchor="end",
                )
            for column in range(columns):
                cell_x = x + column * cell_width
                cell_y = y + row * cell_height
                svg.rect(
                    cell_x,
                    cell_y,
                    cell_width,
                    cell_height,
                    fill=fill,
                    stroke=stroke,
                    stroke_width=2,
                )
                svg.text(
                    cell_x + cell_width / 2,
                    cell_y + cell_height / 2 + 5,
                    f"{label_prefix}[{row},{column}]",
                    class_="code-small",
                    anchor="middle",
                )

    lhs_x = 55
    rhs_x = 925
    draw_operand_grid(
        x=lhs_x,
        title="lhsT block grid [K, M]",
        column_axis="m",
        selected_column=1,
        selected_fill=COLORS["hoisted"],
        selected_stroke=COLORS["hoisted_line"],
        current_fill=COLORS["hoisted_current"],
    )
    draw_operand_grid(
        x=rhs_x,
        title="RHS block grid [K, N]",
        column_axis="n",
        selected_column=2,
        selected_fill=COLORS["streamed"],
        selected_stroke=COLORS["streamed_line"],
        current_fill=COLORS["streamed_current"],
    )

    svg.text(
        lhs_x + 165,
        385,
        "column m=1 is hoisted once into SBUF",
        class_="label",
        anchor="middle",
    )
    svg.text(
        rhs_x + 165,
        385,
        "column n=2 streams in k order",
        class_="label",
        anchor="middle",
    )
    svg.line(
        rhs_x + 350,
        block_y + 10,
        rhs_x + 350,
        block_y + 4 * block_height - 10,
        class_="arrow",
        marker_end="url(#arrow)",
    )

    svg.text(
        640,
        420,
        "Current k=1 block pair, exposed by nl.tiles()",
        class_="subheading",
        anchor="middle",
    )

    tile_y = 510
    tile_height = 44
    lhs_tiles_x = 55
    lhs_tile_width = 70
    rhs_tiles_x = 985
    rhs_tile_width = 105
    psum_x = 500
    psum_tile_width = 140

    svg.text(
        lhs_tiles_x + 2 * lhs_tile_width,
        465,
        "Current lhsT tiles [p, i]",
        class_="subheading",
        anchor="middle",
    )
    svg.text(
        rhs_tiles_x + rhs_tile_width,
        465,
        "Current RHS tiles [p, j]",
        class_="subheading",
        anchor="middle",
    )
    svg.text(
        psum_x + psum_tile_width,
        455,
        "PSUM tile grid [i, j]",
        class_="subheading",
        anchor="middle",
    )
    svg.text(
        psum_x + psum_tile_width,
        482,
        "active accumulation for output block (m=1, n=2)",
        class_="small",
        anchor="middle",
    )

    draw_tile_grid(
        x=lhs_tiles_x,
        y=tile_y,
        rows=4,
        columns=4,
        cell_width=lhs_tile_width,
        cell_height=tile_height,
        row_axis="p",
        column_axis="i",
        label_prefix="L",
        fill=COLORS["hoisted_current"],
        stroke=COLORS["hoisted_line"],
    )
    draw_tile_grid(
        x=rhs_tiles_x,
        y=tile_y,
        rows=4,
        columns=2,
        cell_width=rhs_tile_width,
        cell_height=tile_height,
        row_axis="p",
        column_axis="j",
        label_prefix="R",
        fill=COLORS["streamed_current"],
        stroke=COLORS["streamed_line"],
    )
    draw_tile_grid(
        x=psum_x,
        y=tile_y,
        rows=4,
        columns=2,
        cell_width=psum_tile_width,
        cell_height=tile_height,
        row_axis="i",
        column_axis="j",
        label_prefix="P",
        fill=COLORS["psum_active"],
        stroke=COLORS["psum_active_line"],
        show_axes=False,
    )

    current_tiles_y = tile_y + 2 * tile_height
    _flow_arrow(
        svg,
        lhs_tiles_x + 4 * lhs_tile_width,
        current_tiles_y,
        psum_x,
        current_tiles_y,
    )
    _flow_arrow(
        svg,
        rhs_tiles_x,
        current_tiles_y,
        psum_x + 2 * psum_tile_width,
        current_tiles_y,
    )
    svg.text(
        418,
        current_tiles_y - 14,
        "reduce p",
        class_="small",
        anchor="middle",
    )
    svg.text(
        882,
        current_tiles_y - 14,
        "reduce p",
        class_="small",
        anchor="middle",
    )

    sbuf_y = 815
    svg.text(
        psum_x + psum_tile_width,
        760,
        "SBUF output tile grid [i, j]",
        class_="subheading",
        anchor="middle",
    )
    svg.text(
        psum_x + psum_tile_width,
        787,
        "completed result with the same 4 x 2 geometry",
        class_="small",
        anchor="middle",
    )
    draw_tile_grid(
        x=psum_x,
        y=sbuf_y,
        rows=4,
        columns=2,
        cell_width=psum_tile_width,
        cell_height=tile_height,
        row_axis="i",
        column_axis="j",
        label_prefix="out_sbuf",
        fill=COLORS["matmul_out"],
        stroke=COLORS["matmul_out_line"],
        show_axes=False,
    )
    svg.path(
        (
            f"M {psum_x + psum_tile_width} {tile_y + 4 * tile_height} "
            "L 430 686 L 430 800 L 500 800 L 500 815"
        ),
        class_="arrow",
        marker_end="url(#arrow)",
    )
    svg.text(300, 745, "tensor_copy per tile", class_="label", anchor="middle")

    output_x = 490
    output_y = 1085
    svg.text(
        640,
        1050,
        "HBM output block grid [M, N]",
        class_="subheading",
        anchor="middle",
    )
    for row in range(3):
        for column in range(3):
            is_selected = row == 1 and column == 2
            cell_x = output_x + column * block_width
            cell_y = output_y + row * block_height
            svg.rect(
                cell_x,
                cell_y,
                block_width,
                block_height,
                fill=(COLORS["matmul_out"] if is_selected else COLORS["tile"]),
                stroke=(
                    COLORS["matmul_out_line"] if is_selected else COLORS["block_line"]
                ),
                stroke_width=2,
            )
            svg.text(
                cell_x + block_width / 2,
                cell_y + block_height / 2 + 5,
                f"({row},{column})",
                class_="code-small",
                anchor="middle",
            )
    svg.path(
        (
            f"M {psum_x + 2 * psum_tile_width} "
            f"{sbuf_y + 2 * tile_height} "
            "L 900 903 L 900 1163 "
            f"L {output_x + 3 * block_width} 1163"
        ),
        class_="arrow",
        marker_end="url(#arrow)",
    )
    svg.text(1040, 1010, "one coalesced DMA", class_="label", anchor="middle")
    svg.text(
        1040,
        1039,
        "writes out_blocks[1,2]",
        class_="code-small",
        anchor="middle",
    )

    legend_y = 1285
    legend_items = (
        (35, COLORS["hoisted"], COLORS["hoisted_line"], "hoisted"),
        (245, COLORS["streamed"], COLORS["streamed_line"], "streamed"),
        (
            690,
            COLORS["psum_active"],
            COLORS["psum_active_line"],
            "active PSUM",
        ),
        (
            975,
            COLORS["matmul_out"],
            COLORS["matmul_out_line"],
            "completed result",
        ),
    )
    for x, fill, stroke, label in legend_items:
        svg.rect(
            x,
            legend_y - 18,
            28,
            22,
            fill=fill,
            stroke=stroke,
            stroke_width=2,
        )
        svg.text(x + 40, legend_y, label, class_="label")
    svg.rect(
        430,
        legend_y - 18,
        18,
        22,
        fill=COLORS["hoisted_current"],
        stroke=COLORS["hoisted_line"],
        stroke_width=2,
    )
    svg.rect(
        452,
        legend_y - 18,
        18,
        22,
        fill=COLORS["streamed_current"],
        stroke=COLORS["streamed_line"],
        stroke_width=2,
    )
    svg.text(482, legend_y, "current k pair", class_="label")
    return svg.render()


def _mlp_grid(
    svg: Svg,
    *,
    x: int,
    y: int,
    rows: int,
    columns: int,
    cell_width: int,
    cell_height: int,
    fill: str,
    stroke: str,
    label: Callable[[int, int], str] | None = None,
    row_axis: str | None = None,
    column_axis: str | None = None,
) -> None:
    if column_axis:
        for column in range(columns):
            svg.text(
                x + column * cell_width + cell_width / 2,
                y - 13,
                f"{column_axis}{column}",
                class_="code-small",
                anchor="middle",
            )
    for row in range(rows):
        if row_axis:
            svg.text(
                x - 12,
                y + row * cell_height + cell_height / 2 + 5,
                f"{row_axis}{row}",
                class_="code-small",
                anchor="end",
            )
        for column in range(columns):
            cell_x = x + column * cell_width
            cell_y = y + row * cell_height
            svg.rect(
                cell_x,
                cell_y,
                cell_width,
                cell_height,
                fill=fill,
                stroke=stroke,
                stroke_width=2,
            )
            if label:
                svg.text(
                    cell_x + cell_width / 2,
                    cell_y + cell_height / 2 + 5,
                    label(row, column),
                    class_="code-small",
                    anchor="middle",
                )


def _mlp_box(
    svg: Svg,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    title: str,
    detail: str,
    fill: str,
    stroke: str,
) -> None:
    svg.rect(
        x,
        y,
        width,
        height,
        fill=fill,
        stroke=stroke,
        stroke_width=2,
        rx=4,
    )
    svg.text(
        x + width / 2,
        y + height / 2 - 6,
        title,
        class_="label",
        anchor="middle",
    )
    svg.text(
        x + width / 2,
        y + height / 2 + 22,
        detail,
        class_="code-small",
        anchor="middle",
    )


def mlp_block_grid_mapping() -> str:
    svg = Svg(
        1400,
        980,
        "Map the MLP equation to block grids",
        (
            "Input, gate, and up block grids reduce over K to produce gate "
            "and up grids indexed by M and I. SwiGLU combines those grids "
            "into A, which contracts with down over I to produce output "
            "blocks indexed by M and H."
        ),
    )
    svg.text(35, 45, "Map the MLP equation to block grids", class_="heading")
    svg.text(
        35,
        78,
        "G = X @ gate; U = X @ up; A = silu(G) * U; Y = A @ down",
        class_="label",
    )

    svg.rect(25, 105, 1350, 525, class_="panel", rx=4)
    svg.text(50, 145, "Gate and up projections reduce over K", class_="subheading")

    for y, weight_name, result_name, weight_prefix, result_prefix in (
        (230, "gate [K,I]", "G [M,I]", "gate", "G"),
        (455, "up [K,I]", "U [M,I]", "up", "U"),
    ):
        svg.text(168, y - 50, "X [M,K]", class_="subheading", anchor="middle")
        _mlp_grid(
            svg,
            x=55,
            y=y,
            rows=2,
            columns=3,
            cell_width=75,
            cell_height=62,
            fill=COLORS["hoisted"],
            stroke=COLORS["hoisted_line"],
            label=lambda row, column: f"X[{row},{column}]",
            row_axis="m",
            column_axis="k",
        )
        svg.text(305, y + 70, "@", class_="heading", anchor="middle")
        svg.text(505, y - 50, weight_name, class_="subheading", anchor="middle")
        _mlp_grid(
            svg,
            x=420,
            y=y - 10,
            rows=3,
            columns=2,
            cell_width=85,
            cell_height=48,
            fill=COLORS["streamed"],
            stroke=COLORS["streamed_line"],
            label=lambda row, column, prefix=weight_prefix: f"{prefix}[{row},{column}]",
            row_axis="k",
            column_axis="i",
        )
        svg.text(620, y + 70, "=", class_="heading", anchor="middle")
        svg.text(760, y - 50, result_name, class_="subheading", anchor="middle")
        _mlp_grid(
            svg,
            x=670,
            y=y,
            rows=2,
            columns=2,
            cell_width=90,
            cell_height=62,
            fill=COLORS["psum_active"],
            stroke=COLORS["psum_active_line"],
            label=lambda row, column, prefix=result_prefix: f"{prefix}[{row},{column}]",
            row_axis="m",
            column_axis="i",
        )

    svg.path(
        "M 850 292 L 885 292 L 900 365",
        class_="arrow",
        marker_end="url(#arrow)",
    )
    svg.text(900, 270, "silu", class_="code-small", anchor="middle")
    svg.path(
        "M 850 517 L 885 517 L 900 435",
        class_="arrow",
        marker_end="url(#arrow)",
    )
    svg.circle(
        945,
        400,
        45,
        fill=COLORS["surface"],
        stroke=COLORS["line"],
        stroke_width=2,
    )
    svg.text(945, 408, "*", class_="code", anchor="middle")
    _flow_arrow(svg, 990, 400, 1065, 400)
    svg.text(1155, 325, "A [M,I]", class_="subheading", anchor="middle")
    _mlp_grid(
        svg,
        x=1065,
        y=350,
        rows=2,
        columns=2,
        cell_width=90,
        cell_height=62,
        fill=COLORS["matmul_out"],
        stroke=COLORS["matmul_out_line"],
        label=lambda row, column: f"A[{row},{column}]",
        column_axis="i",
    )
    svg.text(
        1155,
        505,
        "resident gated_sbuf",
        class_="code-small",
        anchor="middle",
    )

    svg.rect(25, 660, 1350, 315, class_="panel", rx=4)
    svg.text(50, 700, "Down projection reduces over I", class_="subheading")

    svg.text(165, 755, "A [M,I]", class_="subheading", anchor="middle")
    _mlp_grid(
        svg,
        x=80,
        y=785,
        rows=2,
        columns=2,
        cell_width=85,
        cell_height=60,
        fill=COLORS["matmul_out"],
        stroke=COLORS["matmul_out_line"],
        label=lambda row, column: f"A[{row},{column}]",
        row_axis="m",
        column_axis="i",
    )
    svg.text(305, 860, "@", class_="heading", anchor="middle")
    svg.text(535, 755, "down [I,H]", class_="subheading", anchor="middle")
    _mlp_grid(
        svg,
        x=400,
        y=785,
        rows=2,
        columns=3,
        cell_width=90,
        cell_height=60,
        fill=COLORS["streamed"],
        stroke=COLORS["streamed_line"],
        label=lambda row, column: f"down[{row},{column}]",
        row_axis="i",
        column_axis="h",
    )
    svg.text(715, 860, "=", class_="heading", anchor="middle")
    svg.text(898, 755, "Y [M,H]", class_="subheading", anchor="middle")
    _mlp_grid(
        svg,
        x=770,
        y=785,
        rows=2,
        columns=3,
        cell_width=85,
        cell_height=60,
        fill=COLORS["psum_active"],
        stroke=COLORS["psum_active_line"],
        label=lambda row, column: f"Y[{row},{column}]",
        row_axis="m",
        column_axis="h",
    )
    svg.text(1080, 815, "Y[m,h] =", class_="code")
    svg.text(
        1080,
        850,
        "sum_i A[m,i] @ down[i,h]",
        class_="code-small",
    )
    return svg.render()


def mlp_dataflow() -> str:
    svg = Svg(
        1400,
        480,
        "MLP CTE on-chip dataflow",
        (
            "An activation block moves from HBM to SBUF, passes through gate "
            "and up PSUM accumulation, SwiGLU in SBUF, and down PSUM "
            "accumulation before the completed output returns to HBM."
        ),
    )
    svg.text(35, 45, "One activation block through the fused MLP", class_="heading")
    svg.text(
        35,
        77,
        "Gate, up, and down weights stream from HBM "
        "while the activation stays on chip.",
        class_="label",
    )

    boxes = (
        (
            30,
            "x block",
            "HBM [Mᵦ,K]",
            COLORS["tile"],
            COLORS["line"],
        ),
        (
            220,
            "x block",
            "SBUF",
            COLORS["hoisted"],
            COLORS["hoisted_line"],
        ),
        (
            410,
            "gate / up",
            "PSUM [m,i]",
            COLORS["psum_active"],
            COLORS["psum_active_line"],
        ),
        (
            600,
            "SwiGLU",
            "SBUF [Mᵦ,I]",
            COLORS["matmul_out"],
            COLORS["matmul_out_line"],
        ),
        (
            790,
            "down",
            "PSUM [m,h]",
            COLORS["psum_active"],
            COLORS["psum_active_line"],
        ),
        (
            980,
            "output block",
            "SBUF [Mᵦ,H]",
            COLORS["matmul_out"],
            COLORS["matmul_out_line"],
        ),
        (
            1170,
            "out block",
            "HBM [Mᵦ,H]",
            COLORS["tile"],
            COLORS["line"],
        ),
    )
    for x, title, detail, fill, stroke in boxes:
        _mlp_box(
            svg,
            x=x,
            y=245,
            width=165,
            height=95,
            title=title,
            detail=detail,
            fill=fill,
            stroke=stroke,
        )
    for left in (195, 385, 575, 765, 955, 1145):
        _flow_arrow(svg, left, 292, left + 25, 292)

    _mlp_box(
        svg,
        x=410,
        y=115,
        width=165,
        height=80,
        title="gate / up",
        detail="HBM [K,I]",
        fill=COLORS["streamed"],
        stroke=COLORS["streamed_line"],
    )
    _mlp_box(
        svg,
        x=790,
        y=115,
        width=165,
        height=80,
        title="down",
        detail="HBM [I,H]",
        fill=COLORS["streamed"],
        stroke=COLORS["streamed_line"],
    )
    _flow_arrow(svg, 492, 195, 492, 245)
    _flow_arrow(svg, 872, 195, 872, 245)
    svg.text(492, 218, "stream", class_="small", anchor="middle")
    svg.text(872, 218, "stream", class_="small", anchor="middle")

    legend = (
        (35, COLORS["hoisted"], COLORS["hoisted_line"], "resident SBUF"),
        (285, COLORS["streamed"], COLORS["streamed_line"], "streamed HBM"),
        (
            535,
            COLORS["psum_active"],
            COLORS["psum_active_line"],
            "PSUM accumulation",
        ),
        (
            840,
            COLORS["matmul_out"],
            COLORS["matmul_out_line"],
            "completed SBUF",
        ),
    )
    for x, fill, stroke, text in legend:
        svg.rect(x, 405, 30, 22, fill=fill, stroke=stroke, stroke_width=2)
        svg.text(x + 42, 423, text, class_="label")
    return svg.render()


def mlp_core_ownership() -> str:
    svg = Svg(
        1220,
        470,
        "Matching M-axis ownership",
        (
            "Input and output block grids use the same global M block "
            "coordinates. NeuronCore zero owns coordinates zero through "
            "three and NeuronCore one owns coordinates four through seven."
        ),
    )
    svg.text(35, 45, "Shard matching input and output block ranges", class_="heading")
    svg.text(
        35,
        77,
        "owned_m is one contiguous slice over global M block coordinates.",
        class_="label",
    )

    start_x = 215
    cell_width = 112
    for row, (name, detail) in enumerate(
        (("x_blocks", "[M,K] HBM"), ("out_blocks", "[M,H] HBM"))
    ):
        y = 145 + row * 145
        svg.text(35, y + 30, name, class_="subheading")
        svg.text(35, y + 59, detail, class_="code-small")
        for block in range(8):
            core = 0 if block < 4 else 1
            fill = COLORS[f"shard_{core}"]
            stroke = COLORS["selected_strong"] if core == 0 else COLORS["partial_line"]
            x = start_x + block * cell_width
            svg.rect(
                x,
                y,
                cell_width,
                78,
                fill=fill,
                stroke=stroke,
                stroke_width=2,
            )
            svg.text(
                x + cell_width / 2,
                y + 32,
                f"m={block}",
                class_="code",
                anchor="middle",
            )
            svg.text(
                x + cell_width / 2,
                y + 59,
                f"Core {core}",
                class_="small",
                anchor="middle",
            )

    svg.rect(
        215,
        410,
        28,
        20,
        fill=COLORS["shard_0"],
        stroke=COLORS["selected_strong"],
        stroke_width=2,
    )
    svg.text(255, 427, "NeuronCore 0", class_="label")
    svg.rect(
        450,
        410,
        28,
        20,
        fill=COLORS["shard_1"],
        stroke=COLORS["partial_line"],
        stroke_width=2,
    )
    svg.text(490, 427, "NeuronCore 1", class_="label")
    return svg.render()


def mlp_activation_stream() -> str:
    svg = Svg(
        1400,
        650,
        "Each NeuronCore streams its owned activation blocks",
        (
            "A split view shows NeuronCore zero on the left and NeuronCore "
            "one on the right. Each core advances through four globally "
            "owned activation blocks using its own two physical SBUF slots."
        ),
    )
    svg.text(35, 45, "Stream core-owned activation blocks", class_="heading")
    svg.text(
        35,
        77,
        "Each core advances independently through its own HBM view "
        "and two-slot SBUF pool.",
        class_="label",
    )

    panel_width = 650
    panel_y = 105
    panel_height = 485
    for core, panel_x in enumerate((30, 720)):
        fill = COLORS[f"shard_{core}"]
        stroke = COLORS["selected_strong"] if core == 0 else COLORS["partial_line"]
        global_start = core * 4

        svg.rect(
            panel_x,
            panel_y,
            panel_width,
            panel_height,
            class_="panel",
            rx=4,
        )
        svg.rect(
            panel_x,
            panel_y,
            panel_width,
            64,
            fill=fill,
            stroke=stroke,
            stroke_width=2,
            rx=4,
        )
        svg.text(
            panel_x + panel_width / 2,
            panel_y + 27,
            f"NeuronCore {core}",
            class_="subheading",
            anchor="middle",
        )
        svg.text(
            panel_x + panel_width / 2,
            panel_y + 51,
            f"owned global blocks m={global_start}..{global_start + 3}",
            class_="code-small",
            anchor="middle",
        )

        svg.text(
            panel_x + 28,
            198,
            "HBM activation blocks",
            class_="label",
        )
        block_width = 128
        block_gap = 16
        blocks_x = panel_x + 45
        for step in range(4):
            block_x = blocks_x + step * (block_width + block_gap)
            global_m = global_start + step
            svg.rect(
                block_x,
                218,
                block_width,
                72,
                fill=fill,
                stroke=stroke,
                stroke_width=2,
                rx=3,
            )
            svg.text(
                block_x + block_width / 2,
                249,
                f"m={global_m}",
                class_="code",
                anchor="middle",
            )
            svg.text(
                block_x + block_width / 2,
                275,
                f"x_view[{step}]",
                class_="code-small",
                anchor="middle",
            )
            _flow_arrow(
                svg,
                block_x + block_width / 2,
                290,
                block_x + block_width / 2,
                328,
            )
            svg.rect(
                block_x,
                328,
                block_width,
                54,
                fill=COLORS["white"],
                stroke=stroke,
                stroke_width=2,
                rx=3,
            )
            svg.text(
                block_x + block_width / 2,
                350,
                f"step {step}",
                class_="code-small",
                anchor="middle",
            )
            svg.text(
                block_x + block_width / 2,
                372,
                f"slot {step % 2}",
                class_="code-small",
                anchor="middle",
            )

        svg.text(
            panel_x + 28,
            425,
            "Two physical SBUF slots",
            class_="label",
        )
        slot_width = 205
        for slot in range(2):
            slot_x = panel_x + 100 + slot * 245
            first_m = global_start + slot
            second_m = first_m + 2
            svg.rect(
                slot_x,
                450,
                slot_width,
                92,
                fill=fill,
                stroke=stroke,
                stroke_width=2,
                rx=4,
            )
            svg.text(
                slot_x + slot_width / 2,
                484,
                f"slot {slot}",
                class_="subheading",
                anchor="middle",
            )
            svg.text(
                slot_x + slot_width / 2,
                518,
                f"m={first_m} → m={second_m}",
                class_="code",
                anchor="middle",
            )

    svg.text(
        700,
        625,
        "A slot is reused only after the preceding block assigned to it "
        "has been consumed.",
        class_="small",
        anchor="middle",
    )
    return svg.render()


def mlp_activation_pipeline() -> str:
    svg = Svg(
        1420,
        470,
        "Activation stream pipeline",
        (
            "The first activation load fills the pipeline. Later time steps "
            "overlap loading block m plus one with projection work for block m."
        ),
    )
    svg.text(
        35,
        45,
        "Load the next activation block while computing the current block",
        class_="heading",
    )
    svg.text(35, 80, "time →", class_="label")

    start_x = 205
    cell_width = 220
    gap = 12
    for step in range(4):
        x = start_x + step * (cell_width + gap)
        svg.text(
            x + cell_width / 2,
            80,
            f"t{step}",
            class_="code",
            anchor="middle",
        )
    svg.text(35, 165, "HBM → SBUF", class_="subheading")
    svg.text(35, 315, "projection work", class_="subheading")

    for step in range(4):
        x = start_x + step * (cell_width + gap)
        _mlp_box(
            svg,
            x=x,
            y=120,
            width=cell_width,
            height=82,
            title=f"load x{step}",
            detail=f"slot {step % 2}",
            fill=COLORS["streamed"],
            stroke=COLORS["streamed_line"],
        )
        if step > 0:
            _mlp_box(
                svg,
                x=x,
                y=270,
                width=cell_width,
                height=82,
                title=f"compute x{step - 1}",
                detail=f"slot {(step - 1) % 2}",
                fill=COLORS["hoisted"],
                stroke=COLORS["hoisted_line"],
            )
    x = start_x + 4 * (cell_width + gap)
    _mlp_box(
        svg,
        x=x,
        y=270,
        width=cell_width,
        height=82,
        title="compute x3",
        detail="drain slot 1",
        fill=COLORS["hoisted"],
        stroke=COLORS["hoisted_line"],
    )
    svg.text(
        start_x + cell_width / 2,
        230,
        "prologue",
        class_="small",
        anchor="middle",
    )
    svg.text(
        start_x + 4 * (cell_width + gap) + cell_width / 2,
        385,
        "drain",
        class_="small",
        anchor="middle",
    )
    return svg.render()


def mlp_projection_stream() -> str:
    svg = Svg(
        1400,
        1030,
        "Narrow weight block columns before streaming",
        (
            "Two columns are selected from a full gate block grid. The "
            "narrowed view streams along its K-block dimension, and the "
            "current streamed row contracts with resident transposed "
            "activation tiles into a matching PSUM group."
        ),
    )
    svg.text(35, 45, "Narrow weight columns, then stream over K", class_="heading")
    svg.text(
        35,
        77,
        "Gate is shown; up uses the same I-group selection and stream pattern.",
        class_="label",
    )

    full_x = 65
    full_y = 165
    block_width = 90
    block_height = 58
    selected_columns = (2, 3)
    current_q = 1
    svg.text(
        full_x + 3 * block_width,
        120,
        "Full gate block grid [K blocks, I blocks]",
        class_="subheading",
        anchor="middle",
    )
    for column in range(6):
        svg.text(
            full_x + column * block_width + block_width / 2,
            full_y - 13,
            f"i{column}",
            class_="code-small",
            anchor="middle",
        )
    for row in range(4):
        svg.text(
            full_x - 12,
            full_y + row * block_height + block_height / 2 + 5,
            f"q={row}",
            class_="code-small",
            anchor="end",
        )
        for column in range(6):
            is_selected = column in selected_columns
            is_current = is_selected and row == current_q
            fill = COLORS["tile"]
            stroke = COLORS["line"]
            if is_selected:
                fill = COLORS["streamed"]
                stroke = COLORS["streamed_line"]
            if is_current:
                fill = COLORS["streamed_current"]
            x = full_x + column * block_width
            y = full_y + row * block_height
            svg.rect(
                x,
                y,
                block_width,
                block_height,
                fill=fill,
                stroke=stroke,
                stroke_width=2,
            )
            svg.text(
                x + block_width / 2,
                y + block_height / 2 + 5,
                f"G[{row},{column}]",
                class_="code-small",
                anchor="middle",
            )
    svg.rect(
        full_x + selected_columns[0] * block_width,
        full_y,
        len(selected_columns) * block_width,
        4 * block_height,
        fill="none",
        stroke=COLORS["streamed_line"],
        stroke_width=4,
    )
    svg.text(
        full_x + 3 * block_width,
        425,
        "gate_view = gate[:, i_start:i_start + i_count]",
        class_="code-small",
        anchor="middle",
    )

    view_x = 890
    view_y = 165
    view_width = 110
    svg.text(
        view_x + view_width,
        120,
        "Narrowed gate_view [K blocks, i_count=2]",
        class_="subheading",
        anchor="middle",
    )
    for column, source_column in enumerate(selected_columns):
        svg.text(
            view_x + column * view_width + view_width / 2,
            view_y - 13,
            f"i{source_column}",
            class_="code-small",
            anchor="middle",
        )
    for row in range(4):
        fill = COLORS["streamed_current"] if row == current_q else COLORS["streamed"]
        svg.text(
            view_x - 12,
            view_y + row * block_height + block_height / 2 + 5,
            f"q={row}",
            class_="code-small",
            anchor="end",
        )
        for column, source_column in enumerate(selected_columns):
            x = view_x + column * view_width
            y = view_y + row * block_height
            svg.rect(
                x,
                y,
                view_width,
                block_height,
                fill=fill,
                stroke=COLORS["streamed_line"],
                stroke_width=2,
            )
            svg.text(
                x + view_width / 2,
                y + block_height / 2 + 5,
                f"G[{row},{source_column}]",
                class_="code-small",
                anchor="middle",
            )
        svg.text(
            view_x + 2 * view_width + 18,
            view_y + row * block_height + block_height / 2 + 5,
            f"slot {row % 2}" + ("  current" if row == current_q else ""),
            class_="code-small",
        )

    _flow_arrow(svg, 635, 280, 850, 280)
    svg.text(
        742,
        245,
        "select current I group",
        class_="small",
        anchor="middle",
    )

    svg.path(
        "M 1000 397 L 1000 475 L 820 475 L 820 640 L 790 640",
        class_="arrow",
        marker_end="url(#arrow)",
    )
    svg.text(
        835,
        455,
        "stream dim=0; current q=1 uses slot 1",
        class_="code-small",
        anchor="middle",
    )

    svg.text(
        230, 620, "resident xT_sbuf[q] [m,k]", class_="subheading", anchor="middle"
    )
    _mlp_grid(
        svg,
        x=80,
        y=660,
        rows=2,
        columns=4,
        cell_width=75,
        cell_height=55,
        fill=COLORS["hoisted_current"],
        stroke=COLORS["hoisted_line"],
        label=lambda row, column: f"xT[{row},{column}]",
        row_axis="m",
        column_axis="k",
    )

    svg.text(
        675,
        525,
        "nl.tiles(gate_sbufs[q]) [k,i]",
        class_="subheading",
        anchor="middle",
    )
    _mlp_grid(
        svg,
        x=570,
        y=550,
        rows=4,
        columns=2,
        cell_width=105,
        cell_height=45,
        fill=COLORS["streamed_current"],
        stroke=COLORS["streamed_line"],
        label=lambda row, column: f"G[{row},{selected_columns[column]}]",
        row_axis="k",
        column_axis="i",
    )

    svg.text(1170, 635, "gate_psum [m,i]", class_="subheading", anchor="middle")
    _mlp_grid(
        svg,
        x=1050,
        y=675,
        rows=2,
        columns=2,
        cell_width=120,
        cell_height=70,
        fill=COLORS["psum_active"],
        stroke=COLORS["psum_active_line"],
        label=lambda row, column: f"P[{row},{column}]",
        row_axis="m",
        column_axis="i",
    )
    svg.path(
        "M 380 715 L 430 715 L 430 775 L 1020 775",
        class_="arrow",
        marker_end="url(#arrow)",
    )
    _flow_arrow(svg, 780, 640, 1020, 760)
    svg.text(510, 755, "reduce k", class_="small", anchor="middle")
    svg.text(
        700,
        885,
        "The PSUM columns match gated_group, gate_view, and up_view for this I group.",
        class_="label",
        anchor="middle",
    )

    legend = (
        (120, COLORS["tile"], COLORS["line"], "unselected weight block"),
        (420, COLORS["streamed"], COLORS["streamed_line"], "selected I group"),
        (
            690,
            COLORS["streamed_current"],
            COLORS["streamed_line"],
            "current stream row",
        ),
        (955, COLORS["hoisted"], COLORS["hoisted_line"], "resident xT"),
        (
            1160,
            COLORS["psum_active"],
            COLORS["psum_active_line"],
            "PSUM",
        ),
    )
    for x, fill, stroke, text in legend:
        svg.rect(x, 955, 28, 22, fill=fill, stroke=stroke, stroke_width=2)
        svg.text(x + 38, 973, text, class_="small")
    return svg.render()


def mlp_psum_group() -> str:
    svg = Svg(
        1040,
        440,
        "Eight-tile PSUM group",
        (
            "Two M tiles and four I tiles form a two by four output group "
            "that occupies all eight PSUM tiles."
        ),
    )
    svg.text(35, 45, "Fit one output group in the PSUM budget", class_="heading")
    svg.text(
        35,
        78,
        "m_tiles = 2, i_count = 4, live accumulators = 2 × 4 = 8",
        class_="code",
    )
    _mlp_grid(
        svg,
        x=245,
        y=155,
        rows=2,
        columns=4,
        cell_width=140,
        cell_height=88,
        fill=COLORS["psum_active"],
        stroke=COLORS["psum_active_line"],
        label=lambda row, column: f"psum[{row},{column}]",
        row_axis="m",
        column_axis="i",
    )
    svg.text(
        525,
        382,
        "The next I group starts after these accumulators move to SBUF.",
        class_="label",
        anchor="middle",
    )
    return svg.render()


def mlp_gate_up() -> str:
    svg = Svg(
        1380,
        650,
        "Evaluate SwiGLU with one PSUM budget",
        (
            "The gate projection passes through SiLU into SBUF, ending the "
            "gate PSUM lifetime. The same PSUM budget then accumulates the "
            "up projection, which multiplies into the resident SBUF result."
        ),
    )
    svg.text(35, 45, "Evaluate SwiGLU with one PSUM budget", class_="heading")
    svg.text(
        35,
        78,
        "gated_group = silu(x @ gate_view) * (x @ up_view)",
        class_="label",
    )

    grid_width = 70
    grid_height = 52
    svg.text(
        235,
        135,
        "1  gate_psum = x @ gate_view",
        class_="subheading",
        anchor="middle",
    )
    _mlp_grid(
        svg,
        x=95,
        y=170,
        rows=2,
        columns=4,
        cell_width=grid_width,
        cell_height=grid_height,
        fill=COLORS["psum_active"],
        stroke=COLORS["psum_active_line"],
        label=lambda row, column: f"G{row}{column}",
    )
    svg.text(
        690,
        135,
        "2  gated_group = silu(gate_psum)",
        class_="subheading",
        anchor="middle",
    )
    _mlp_grid(
        svg,
        x=550,
        y=170,
        rows=2,
        columns=4,
        cell_width=grid_width,
        cell_height=grid_height,
        fill=COLORS["matmul_out"],
        stroke=COLORS["matmul_out_line"],
        label=lambda row, column: f"S{row}{column}",
    )
    _flow_arrow(svg, 390, 222, 525, 222)
    svg.text(458, 195, "silu", class_="code", anchor="middle")

    svg.text(
        235,
        390,
        "3  up_psum = x @ up_view",
        class_="subheading",
        anchor="middle",
    )
    _mlp_grid(
        svg,
        x=95,
        y=425,
        rows=2,
        columns=4,
        cell_width=grid_width,
        cell_height=grid_height,
        fill=COLORS["psum_active"],
        stroke=COLORS["psum_active_line"],
        label=lambda row, column: f"U{row}{column}",
    )
    svg.text(
        235,
        560,
        "same PSUM budget after gate_psum ends",
        class_="small",
        anchor="middle",
    )

    svg.circle(
        1000,
        350,
        55,
        fill=COLORS["surface"],
        stroke=COLORS["line"],
        stroke_width=2,
    )
    svg.text(1000, 357, "*", class_="code", anchor="middle")
    _flow_arrow(svg, 830, 250, 950, 327)
    _flow_arrow(svg, 390, 477, 950, 373)

    svg.text(
        1225,
        245,
        "4  gated_group *= up_psum",
        class_="subheading",
        anchor="middle",
    )
    _mlp_grid(
        svg,
        x=1085,
        y=280,
        rows=2,
        columns=4,
        cell_width=grid_width,
        cell_height=grid_height,
        fill=COLORS["matmul_out"],
        stroke=COLORS["matmul_out_line"],
        label=lambda row, column: f"S{row}{column}",
    )
    _flow_arrow(svg, 1055, 350, 1085, 350)
    return svg.render()


def mlp_retile_intermediate() -> str:
    svg = Svg(
        1400,
        790,
        "Retile and group one resident SBUF allocation",
        (
            "A two by two grid of 128 by 512 tiles is re-viewed as a two by "
            "eight grid of 128 by 128 square tiles. Each square-tile row is "
            "then grouped into two one-by-four SBUF blocks."
        ),
    )
    svg.text(35, 45, "Retile and group the same SBUF allocation", class_="heading")
    svg.text(
        35,
        78,
        "Example: two tile rows and 1024 elements along the free dimension",
        class_="label",
    )

    svg.text(
        700,
        132,
        "Original view: tile_shape = (128, 512)",
        class_="subheading",
        anchor="middle",
    )
    _mlp_grid(
        svg,
        x=250,
        y=175,
        rows=2,
        columns=2,
        cell_width=450,
        cell_height=78,
        fill=COLORS["matmul_out"],
        stroke=COLORS["matmul_out_line"],
        label=lambda row, column: f"wide[{row},{column}]",
    )
    svg.text(225, 216, "row i=0", class_="code-small", anchor="end")
    svg.text(225, 294, "row i=1", class_="code-small", anchor="end")
    svg.text(475, 160, "column 0", class_="code-small", anchor="middle")
    svg.text(925, 160, "column 1", class_="code-small", anchor="middle")

    _flow_arrow(svg, 700, 340, 700, 405)
    svg.text(
        430,
        378,
        "nl.tiles(block_sbuf, tile_shape=(128, 128))",
        class_="code",
        anchor="middle",
    )
    svg.text(770, 390, "view only", class_="small")

    svg.text(
        700,
        445,
        "Square-tile view grouped with block_shape = (1, 4)",
        class_="subheading",
        anchor="middle",
    )
    _mlp_grid(
        svg,
        x=220,
        y=500,
        rows=2,
        columns=8,
        cell_width=120,
        cell_height=72,
        fill=COLORS["matmul_out"],
        stroke=COLORS["matmul_out_line"],
        label=lambda row, column: f"t[{row},{column}]",
    )
    svg.text(195, 541, "i=0", class_="code-small", anchor="end")
    svg.text(195, 613, "i=1", class_="code-small", anchor="end")
    svg.text(460, 485, "block column k=0", class_="code-small", anchor="middle")
    svg.text(940, 485, "block column k=1", class_="code-small", anchor="middle")

    for row in range(2):
        for block_column in range(2):
            svg.rect(
                220 + block_column * 480,
                500 + row * 72,
                480,
                72,
                fill="none",
                stroke=COLORS["block_line"],
                stroke_width=4,
            )
    svg.text(
        700,
        685,
        "Each outlined 1 × 4 region is one sbuf_banks[i,k] block.",
        class_="label",
        anchor="middle",
    )
    svg.text(
        700,
        745,
        "element_shape and the physical SBUF allocation are unchanged",
        class_="subheading",
        anchor="middle",
    )
    return svg.render()


def mlp_psum_transpose() -> str:
    svg = Svg(
        1420,
        900,
        "Transpose one square-tile row and copy it back",
        (
            "For fixed row i equals zero, two one-by-four SBUF blocks "
            "transpose tile by tile into two rows of a temporary PSUM grid. "
            "Each complete PSUM row then copies back to the same SBUF region."
        ),
    )
    svg.text(
        35,
        45,
        "Transpose one row and copy it back in bank-sized regions",
        class_="heading",
    )
    svg.text(
        35,
        78,
        "Fixed square-tile row i=0 from the grouped view above",
        class_="label",
    )

    group_x = (230, 780)
    cell_width = 120
    cell_height = 72

    svg.text(
        710,
        112,
        "Phase 1: nc_transpose each square tile into its matching PSUM slot",
        class_="code-small",
        anchor="middle",
    )
    svg.text(35, 188, "1  SBUF source", class_="subheading")
    for block_column, x in enumerate(group_x):
        svg.text(
            x + 2 * cell_width,
            135,
            f"bank_view = nl.tiles(sbuf_banks[0,{block_column}])",
            class_="code-small",
            anchor="middle",
        )
        _mlp_grid(
            svg,
            x=x,
            y=165,
            rows=1,
            columns=4,
            cell_width=cell_width,
            cell_height=cell_height,
            fill=COLORS["hoisted"],
            stroke=COLORS["hoisted_line"],
            label=lambda _row, column, block_column=block_column: (
                f"t[0,{block_column * 4 + column}]"
            ),
        )
        svg.rect(
            x,
            165,
            4 * cell_width,
            cell_height,
            fill="none",
            stroke=COLORS["block_line"],
            stroke_width=4,
        )
        for slot in range(4):
            tile_x = x + slot * cell_width + cell_width / 2
            _flow_arrow(svg, tile_x, 237, tile_x, 350)

    svg.text(35, 435, "2  Temporary PSUM grid", class_="subheading")
    for block_column, x in enumerate(group_x):
        svg.text(
            x + 2 * cell_width,
            375,
            f"transpose_psum[{block_column},:]",
            class_="code-small",
            anchor="middle",
        )
        _mlp_grid(
            svg,
            x=x,
            y=395,
            rows=1,
            columns=4,
            cell_width=cell_width,
            cell_height=cell_height,
            fill=COLORS["psum_active"],
            stroke=COLORS["psum_active_line"],
            label=lambda _row, column, block_column=block_column: (
                f"tT[0,{block_column * 4 + column}]"
            ),
        )
        _flow_arrow(
            svg,
            x + 2 * cell_width,
            467,
            x + 2 * cell_width,
            620,
        )
        svg.text(
            x + 2 * cell_width + 26,
            550,
            "one tensor_copy",
            class_="code-small",
        )

    svg.text(35, 675, "3  Same SBUF regions", class_="subheading")
    for block_column, x in enumerate(group_x):
        _mlp_grid(
            svg,
            x=x,
            y=635,
            rows=1,
            columns=4,
            cell_width=cell_width,
            cell_height=cell_height,
            fill=COLORS["matmul_out"],
            stroke=COLORS["matmul_out_line"],
            label=lambda _row, column, block_column=block_column: (
                f"tT[0,{block_column * 4 + column}]"
            ),
        )
        svg.rect(
            x,
            635,
            4 * cell_width,
            cell_height,
            fill="none",
            stroke=COLORS["block_line"],
            stroke_width=4,
        )
        svg.text(
            x + 2 * cell_width,
            738,
            f"sbuf_banks[0,{block_column}] after copyback",
            class_="code-small",
            anchor="middle",
        )

    svg.text(
        710,
        800,
        "tensor_copy writes each complete PSUM row back to its original "
        "bank_view region.",
        class_="label",
        anchor="middle",
    )
    svg.text(
        710,
        855,
        "No output SBUF allocation is created; only the tile contents change.",
        class_="label",
        anchor="middle",
    )
    return svg.render()


def mlp_down_projection() -> str:
    svg = Svg(
        1320,
        980,
        "Streamed blocked down projection",
        (
            "A two by four resident transposed SwiGLU region contracts with "
            "a four by four streamed down-weight block. The two by four PSUM "
            "result moves to SBUF and then to one HBM output block."
        ),
    )
    svg.text(
        35,
        45,
        "Stream down weights while the SwiGLU block stays resident",
        class_="heading",
    )
    svg.text(
        35,
        78,
        "Current I block contributes to one [m,h] output block.",
        class_="label",
    )

    svg.text(230, 135, "resident gatedT [m,i]", class_="subheading", anchor="middle")
    _mlp_grid(
        svg,
        x=70,
        y=180,
        rows=2,
        columns=4,
        cell_width=80,
        cell_height=62,
        fill=COLORS["hoisted_current"],
        stroke=COLORS["hoisted_line"],
        label=lambda row, column: f"A[{row},{column}]",
        row_axis="m",
        column_axis="i",
    )

    svg.text(230, 365, "streamed down [i,h]", class_="subheading", anchor="middle")
    _mlp_grid(
        svg,
        x=70,
        y=405,
        rows=4,
        columns=4,
        cell_width=80,
        cell_height=50,
        fill=COLORS["streamed_current"],
        stroke=COLORS["streamed_line"],
        label=lambda row, column: f"D[{row},{column}]",
        row_axis="i",
        column_axis="h",
    )

    svg.text(970, 235, "out_psum [m,h]", class_="subheading", anchor="middle")
    _mlp_grid(
        svg,
        x=810,
        y=280,
        rows=2,
        columns=4,
        cell_width=80,
        cell_height=62,
        fill=COLORS["psum_active"],
        stroke=COLORS["psum_active_line"],
        label=lambda row, column: f"P[{row},{column}]",
        row_axis="m",
        column_axis="h",
    )
    _flow_arrow(svg, 390, 273, 775, 310)
    _flow_arrow(svg, 390, 505, 775, 375)
    svg.text(570, 275, "reduce i", class_="small", anchor="middle")

    svg.text(970, 540, "completed out_sbuf [m,h]", class_="subheading", anchor="middle")
    _mlp_grid(
        svg,
        x=810,
        y=580,
        rows=2,
        columns=4,
        cell_width=80,
        cell_height=62,
        fill=COLORS["matmul_out"],
        stroke=COLORS["matmul_out_line"],
        label=lambda row, column: f"O[{row},{column}]",
        row_axis="m",
        column_axis="h",
    )
    _flow_arrow(svg, 970, 405, 970, 570)
    svg.text(995, 500, "tensor_copy", class_="code-small")

    _mlp_box(
        svg,
        x=810,
        y=805,
        width=320,
        height=92,
        title="out_view[m_block]",
        detail="one HBM output block",
        fill=COLORS["tile"],
        stroke=COLORS["line"],
    )
    _flow_arrow(svg, 970, 705, 970, 795)
    svg.text(
        1005,
        760,
        "one coalesced DMA",
        class_="code-small",
    )
    return svg.render()


DIAGRAMS: dict[str, Callable[[], str]] = {
    "tile-grid-anatomy.svg": tile_grid_anatomy,
    "tile-selection-indexing.svg": tile_selection_indexing,
    "block-selection-indexing.svg": block_selection_indexing,
    "runtime-block-selection.svg": runtime_block_selection,
    "sharding-block-columns.svg": sharding_block_columns,
    "interleaved-tiles-to-blocks.svg": interleaved_tiles_to_blocks,
    "transpose-block-row.svg": transpose_block_row,
    "block-grid.svg": block_grid,
    "partial-tile-grid.svg": partial_tile_grid,
    "data-representability.svg": data_representability,
    "sharding-contiguous.svg": sharding_contiguous,
    "sharding-interleaved.svg": sharding_interleaved,
    "stream-buffers.svg": stream_buffers,
    "stream-tensor-step.svg": stream_tensor_step,
    "stream-tile-column-step.svg": stream_tile_column_step,
    "pipeline-sequential.svg": pipeline_sequential,
    "pipeline-two-stage.svg": pipeline_two_stage,
    "pipeline-three-stage.svg": pipeline_three_stage,
    "stream-partial-step.svg": stream_partial_step,
    "transpose-grid-allocation.svg": transpose_grid_allocation,
    "transpose-tile.svg": transpose_tile,
    "transpose-coalesced-row.svg": transpose_coalesced_row,
    "transpose-streamed.svg": transpose_streamed,
    "transpose-block-sharded.svg": transpose_block_sharded,
    "tiled-matmul-grid-coordinates.svg": simple_tiled_matmul,
    "blocked-matmul-hierarchy.svg": blocked_matmul_hierarchy,
    "runtime-scalar-selection.svg": runtime_scalar_selection,
    "gather-rows.svg": gather_rows,
    "scatter-rows.svg": scatter_rows,
    "partial-index-gather.svg": partial_index_gather,
    "gather-transpose.svg": gather_transpose,
    "block-interior.svg": block_interior,
    "partial-block.svg": partial_block_cases,
    "streamed-blocked-matmul.svg": streamed_blocked_matmul,
    "mlp-block-grid-mapping.svg": mlp_block_grid_mapping,
    "mlp-dataflow.svg": mlp_dataflow,
    "mlp-core-ownership.svg": mlp_core_ownership,
    "mlp-activation-stream.svg": mlp_activation_stream,
    "mlp-activation-pipeline.svg": mlp_activation_pipeline,
    "mlp-projection-stream.svg": mlp_projection_stream,
    "mlp-psum-group.svg": mlp_psum_group,
    "mlp-gate-up.svg": mlp_gate_up,
    "mlp-retile-intermediate.svg": mlp_retile_intermediate,
    "mlp-psum-transpose.svg": mlp_psum_transpose,
    "mlp-down-projection.svg": mlp_down_projection,
}


def main() -> int:
    repository_root = Path(__file__).resolve().parents[2]
    default_output = repository_root / "nki/img/tiled-grids"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_output,
        help=f"output directory (default: {default_output})",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail if generated diagrams are missing or stale",
    )
    args = parser.parse_args()

    rendered = {name: renderer() for name, renderer in DIAGRAMS.items()}
    unexpected = sorted(
        path for path in args.output_dir.glob("*.svg") if path.name not in rendered
    )
    if args.check:
        stale = [
            name
            for name, content in rendered.items()
            if not (args.output_dir / name).is_file()
            or (args.output_dir / name).read_text() != content
        ]
        problems = stale + [path.name for path in unexpected]
        if problems:
            parser.error(
                f"missing, stale, or unexpected diagrams: {', '.join(problems)}"
            )
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path in unexpected:
        path.unlink()
        try:
            display_path = path.relative_to(repository_root)
        except ValueError:
            display_path = path
        print(f"removed {display_path}")
    for name, content in rendered.items():
        path = args.output_dir / name
        if not path.is_file() or path.read_text() != content:
            path.write_text(content)
            try:
                display_path = path.relative_to(repository_root)
            except ValueError:
                display_path = path
            print(display_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
