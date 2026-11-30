#!/usr/bin/env python3
"""Synchronize canonical tiled-grid examples into the documentation tree."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

EXAMPLES = {
    "__init__.py": "__init__.py",
    "tile_block_grids.py": "tile_block_grids.py",
    "matmul.py": "matmul.py",
    "indirect_indexing.py": "indirect_indexing.py",
    "sharding.py": "sharding.py",
    "streaming.py": "streaming.py",
    "transpose.py": "transpose.py",
    "kernels/__init__.py": "kernels/__init__.py",
    "kernels/mlp_cte.py": "kernels/mlp_cte.py",
}


def _parse_args() -> argparse.Namespace:
    repository_root = Path(__file__).resolve().parents[2]
    default_output = repository_root / "nki/examples/tiled_grid/canonical"
    default_source = os.environ.get(
        "NKI_TILED_GRID_EXAMPLES_ROOT",
        str(
            repository_root.parents[1]
            / "integration-tests/tests/kernel/docs/grid/examples"
        ),
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path(default_source) if default_source else None,
        help=(
            "NKI integration-tests grid examples directory "
            "(or set NKI_TILED_GRID_EXAMPLES_ROOT)"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_output,
        help=f"generated include directory (default: {default_output})",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail if generated examples differ from their canonical sources",
    )
    args = parser.parse_args()
    if args.source_root is None:
        parser.error("--source-root or NKI_TILED_GRID_EXAMPLES_ROOT is required")
    return args


def main() -> int:
    args = _parse_args()
    missing = [
        source
        for source in EXAMPLES.values()
        if not (args.source_root / source).is_file()
    ]
    if missing:
        raise SystemExit("missing canonical examples: " + ", ".join(sorted(missing)))

    stale = []
    for destination, source in EXAMPLES.items():
        source_path = args.source_root / source
        destination_path = args.output_dir / destination
        content = source_path.read_bytes()
        if not destination_path.is_file() or destination_path.read_bytes() != content:
            stale.append(destination)
            if not args.check:
                destination_path.parent.mkdir(parents=True, exist_ok=True)
                destination_path.write_bytes(content)
                print(destination_path)

    expected = {args.output_dir / path for path in EXAMPLES}
    unexpected = sorted(
        path for path in args.output_dir.rglob("*.py") if path not in expected
    )
    if args.check and (stale or unexpected):
        problems = stale + [
            str(path.relative_to(args.output_dir)) for path in unexpected
        ]
        raise SystemExit(
            "missing, stale, or unexpected generated examples: " + ", ".join(problems)
        )

    if not args.check:
        for path in unexpected:
            path.unlink()
            print(f"removed {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
