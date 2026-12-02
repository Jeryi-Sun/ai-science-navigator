#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


X_MIN = 225.302178
X_MAX = 532.200915
Y_BOTTOM = 646.747569
Y_TOP = 1503.877092 - 754.760427 * 1.398299
X_DATA_MAX = 0.04
Y_DATA_MAX = 11.0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _longest_monotone_chain(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    ordered = sorted(points)
    best: list[list[int]] = [[] for _ in ordered]
    for index, (_, y_value) in enumerate(ordered):
        candidates = [
            best[previous]
            for previous in range(index)
            if ordered[previous][1] > y_value
        ]
        prefix = max(candidates, key=len) if candidates else []
        best[index] = [*prefix, index]
    indices = max(best, key=len)
    return [ordered[index] for index in indices]


def extract_field_markers(svg_text: str) -> list[tuple[float, float]]:
    pattern = re.compile(
        r'<path fill-rule="nonzero" fill="rgb\(0%, 0%, 0%\)"[^>]* d="([^"]+)"/>'
    )
    circles = []
    for match in pattern.finditer(svg_text):
        path_data = match.group(1)
        if " C " not in path_data:
            continue
        numbers = [float(value) for value in re.findall(r"-?\d+(?:\.\d+)?", path_data)]
        x_values = numbers[0::2]
        y_values = numbers[1::2]
        if not x_values or not y_values:
            continue
        width = max(x_values) - min(x_values)
        height = max(y_values) - min(y_values)
        center = ((max(x_values) + min(x_values)) / 2, (max(y_values) + min(y_values)) / 2)
        if (
            X_MIN <= center[0] <= X_MAX
            and Y_TOP <= center[1] <= Y_BOTTOM
            and 6.0 <= width <= 8.0
            and 6.0 <= height <= 8.0
        ):
            circles.append(center)
    chain = _longest_monotone_chain(circles)
    if len(circles) != 17 or len(chain) != 16:
        raise ValueError(
            f"Expected 16 field markers plus one legend marker; found "
            f"{len(circles)} circles and monotone chain length {len(chain)}"
        )
    return chain


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract Han-Ye field markers from Figure 8 SVG.")
    parser.add_argument("--svg", type=Path, required=True)
    parser.add_argument("--source-pdf", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output_root.exists():
        raise FileExistsError(f"Output root already exists: {args.output_root}")
    args.output_root.mkdir(parents=True)
    points = extract_field_markers(args.svg.read_text())
    rows = []
    for point_index, (x_value, y_value) in enumerate(points):
        rows.append(
            {
                "point_index": point_index,
                "svg_x": x_value,
                "svg_y": y_value,
                "se_over_b": (x_value - X_MIN) / (X_MAX - X_MIN) * X_DATA_MAX,
                "q_over_cu": (Y_BOTTOM - y_value) / (Y_BOTTOM - Y_TOP) * Y_DATA_MAX,
            }
        )
    frame = pd.DataFrame(rows)
    if not np.all(np.diff(frame["se_over_b"]) > 0):
        raise ValueError("Digitized settlement values are not strictly increasing")
    if not np.all(np.diff(frame["q_over_cu"]) > 0):
        raise ValueError("Digitized field response is not strictly increasing")
    csv_path = args.output_root / "han_ye_field_curve.csv"
    frame.to_csv(csv_path, index=False)
    manifest = {
        "source": "Geosciences 2025 Figure 8, field results reported by Han and Ye 2006",
        "source_pdf_path": str(args.source_pdf),
        "source_pdf_sha256": sha256_file(args.source_pdf),
        "svg_path": str(args.svg),
        "svg_sha256": sha256_file(args.svg),
        "field_csv_sha256": sha256_file(csv_path),
        "extraction": "direct vector-circle centers; longest monotone chain excludes legend marker",
        "raw_circle_count": 17,
        "field_point_count": 16,
        "axis_calibration": {
            "x_svg_min": X_MIN,
            "x_svg_max": X_MAX,
            "x_data_min": 0.0,
            "x_data_max": X_DATA_MAX,
            "y_svg_bottom": Y_BOTTOM,
            "y_svg_top": Y_TOP,
            "y_data_min": 0.0,
            "y_data_max": Y_DATA_MAX,
        },
        "geometry": {
            "d_over_b": 0.1,
            "l_over_b": 5.333,
            "n_piles": 4.0,
            "s_over_b": 0.5,
            "t_over_b": 0.3667,
        },
        "ks_sensitivity": [0.513, 0.641, 0.77],
        "primary_ks": 0.77,
        "primary_ks_rationale": "Type-B pressure grouting; approximately 1.5 times site K0=0.513 as specified before model evaluation",
    }
    (args.output_root / "data_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    (args.output_root / "failure_ledger.jsonl").write_text("")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
