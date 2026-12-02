from __future__ import annotations

from pathlib import Path
import importlib.util


SCRIPT = Path(__file__).parents[1] / "scripts" / "extract_han_ye_figure8.py"
SPEC = importlib.util.spec_from_file_location("extract_han_ye_figure8", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_longest_monotone_chain_excludes_legend_point() -> None:
    points = [(1.0, 9.0), (2.0, 8.0), (2.5, 12.0), (3.0, 7.0)]
    assert MODULE._longest_monotone_chain(points) == [
        (1.0, 9.0),
        (2.0, 8.0),
        (3.0, 7.0),
    ]
