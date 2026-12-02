"""Nature-style figures for the Agent1-Agent3 semantic-type snapshot.

The public entry point is :func:`generate_all_plots`.  It consumes normalized
tables only; it never discovers run artifacts.  Agent1 cross-tabulations are
rebuilt from ``tables["agent1_rows"]`` so every panel shares one denominator.

The radial hierarchy uses equal-area depth rings.  Within every ring, angular
width is proportional to the node count, so the *actual wedge area* is
proportional to count at every hierarchy level.  One layout, learned from the
full cohort, is reused for the OPEN cohort to prevent reordering from being
mistaken for a composition change.
"""

from __future__ import annotations

import json
import math
import re
import textwrap
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors as mcolors
from matplotlib.patches import Patch, Rectangle, Wedge
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter

from .common import (
    QUALITY_QUESTION_TYPES,
    VALID_QUESTION_TYPES,
    AnalysisError,
    atomic_write_text,
    write_csv,
)


PNG_DPI = 450
MIN_FONT_SIZE = 6.5
LOW_N_THRESHOLD = 20
FIGURE_FORMATS: tuple[str, ...] = ("pdf", "svg", "png")
NATURE_MAIN_WIDTH_MM = 183.0
NATURE_MAIN_HEIGHT_MM = 156.0
NATURE_MAIN_EXPECTED_ELIGIBLE_FIELDS = 20
NATURE_MAIN_COLOR_LIMIT_PP = 30.0
NATURE_MAIN_PANEL_C_ANNOTATION_THRESHOLD_PP = 7.0
COMPOSITION_CANDIDATE_WIDTH_MM = 183.0
COMPOSITION_CANDIDATE_HEIGHT_MM = 68.0
COMPOSITION_CANDIDATE_MIN_FONT_PT = 7.0
COMPOSITION_TREEMAP_WIDTH = 100.0
COMPOSITION_TREEMAP_HEIGHT = 30.0

DEFAULT_TYPE_COLORS: dict[str, str] = {
    "empirical": "#B4DDF4",
    "methodological": "#579FCA",
    "mechanistic": "#DE7D82",
    "applied": "#F0BBC1",
    "theoretical": "#F7DC7C",
    "missing": "#B8B8B8",
    "invalid": "#6F6F6F",
}

COHORT_COLORS: dict[str, str] = {
    "full": "#579FCA",
    "open": "#DE7D82",
}

TYPE_HATCHES: dict[str, str] = {
    "empirical": "",
    "methodological": "///",
    "mechanistic": "\\\\",
    "applied": "..",
    "theoretical": "xx",
    "missing": "--",
    "invalid": "++",
}

FIELD_DISPLAY_LABELS: dict[str, str] = {
    "Agricultural and Biological Sciences": "Agric. & Biol. Sci.",
    "Biochemistry Genetics and Molecular Biology": "Biochem., Genet. & Mol. Biol.",
    "Biochemistry, Genetics and Molecular Biology": "Biochem., Genet. & Mol. Biol.",
    "Business Management and Accounting": "Business & Mgmt.",
    "Business, Management and Accounting": "Business & Mgmt.",
    "Chemical Engineering": "Chemical Eng.",
    "Computer Science": "Computer Sci.",
    "Decision Sciences": "Decision Sci.",
    "Earth and Planetary Sciences": "Earth & Planet. Sci.",
    "Economics Econometrics and Finance": "Econ., Econometrics & Finance",
    "Economics, Econometrics and Finance": "Econ., Econometrics & Finance",
    "Energy": "Energy",
    "Environmental Science": "Environ. Sci.",
    "Health Professions": "Health Prof.",
    "Immunology and Microbiology": "Immunol. & Microbiol.",
    "Materials Science": "Materials Sci.",
    "Mathematics": "Mathematics",
    "Neuroscience": "Neuroscience",
    "Nursing": "Nursing",
    "Pharmacology Toxicology and Pharmaceutics": "Pharmacol. & Toxicol.",
    "Pharmacology, Toxicology and Pharmaceutics": "Pharmacol. & Toxicol.",
    "Physics and Astronomy": "Physics & Astron.",
    "Social Sciences": "Social Sci.",
    "Veterinary": "Veterinary",
}


def apply_nature_style() -> None:
    """Apply the repository's publication contract before creating figures."""

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial"],
            "font.size": 7.0,
            "axes.labelsize": 7.5,
            "axes.titlesize": 8.0,
            "axes.linewidth": 0.7,
            "axes.edgecolor": "#272727",
            "axes.labelcolor": "#272727",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "xtick.labelsize": MIN_FONT_SIZE,
            "ytick.labelsize": MIN_FONT_SIZE,
            "xtick.color": "#272727",
            "ytick.color": "#272727",
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "legend.fontsize": MIN_FONT_SIZE,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


apply_nature_style()


@dataclass(frozen=True)
class HierarchyLayout:
    """Frozen full-cohort ordering for paired hierarchy figures."""

    fields: tuple[str, ...]
    subfields_by_field: dict[str, tuple[str, ...]]
    types: tuple[str, ...]
    labelled_subfields: frozenset[tuple[str, str]]
    subfield_assignment: dict[tuple[str, str], dict[str, Any]]


def _required_rows(value: Any, *, name: str) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise AnalysisError(f"{name} must be a list of row objects")
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(value):
        if not isinstance(row, Mapping):
            raise AnalysisError(f"{name}[{index}] is not an object")
        rows.append(dict(row))
    return rows


def _optional_rows(value: Any, *, name: str) -> list[dict[str, Any]]:
    if value is None:
        return []
    return _required_rows(value, name=name)


def _lookup_path(value: Mapping[str, Any], path: Sequence[str]) -> Any:
    current: Any = value
    for key in path:
        if not isinstance(current, Mapping) or key not in current:
            return None
        current = current[key]
    return current


def _first_path(value: Mapping[str, Any], paths: Sequence[Sequence[str]]) -> Any:
    for path in paths:
        found = _lookup_path(value, path)
        if found is not None:
            return found
    return None


def _text(row: Mapping[str, Any], names: Sequence[str]) -> str:
    for name in names:
        value = row.get(name)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _truthy(value: Any, *, context: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value != 0
    normalized = str(value or "").strip().casefold()
    if normalized in {"1", "true", "yes", "y", "selected", "open", "complete", "completed", "present"}:
        return True
    if normalized in {"", "0", "false", "no", "n", "unselected", "pending", "absent", "none", "null"}:
        return False
    raise AnalysisError(f"{context}: cannot interpret {value!r} as boolean")


def _type_contract(taxonomy: Mapping[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...], dict[str, str]]:
    valid = tuple(str(item) for item in taxonomy.get("valid_question_types", VALID_QUESTION_TYPES))
    quality = tuple(str(item) for item in taxonomy.get("quality_question_types", QUALITY_QUESTION_TYPES))
    if set(valid) != set(VALID_QUESTION_TYPES) or len(valid) != len(VALID_QUESTION_TYPES):
        raise AnalysisError(
            "taxonomy.valid_question_types must contain exactly the five declared semantic types"
        )
    if set(quality) != set(QUALITY_QUESTION_TYPES) or len(quality) != len(QUALITY_QUESTION_TYPES):
        raise AnalysisError("taxonomy.quality_question_types must contain missing and invalid")
    colors = dict(DEFAULT_TYPE_COLORS)
    configured = taxonomy.get("colors")
    if configured is not None:
        if not isinstance(configured, Mapping):
            raise AnalysisError("taxonomy.colors must be an object")
        for key, value in configured.items():
            if key in set(valid) | set(quality):
                try:
                    colors[str(key)] = mcolors.to_hex(value)
                except ValueError as exc:
                    raise AnalysisError(f"invalid color for {key}: {value!r}") from exc
    return valid, quality, colors


def _normalise_agent1_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    taxonomy: Mapping[str, Any],
) -> list[dict[str, Any]]:
    valid_types, quality_types, _ = _type_contract(taxonomy)
    allowed = set(valid_types) | set(quality_types)
    aliases_raw = taxonomy.get("semantic_type_aliases") or {}
    if not isinstance(aliases_raw, Mapping):
        raise AnalysisError("taxonomy.semantic_type_aliases must be an object")
    aliases = {str(key): str(value) for key, value in aliases_raw.items()}

    output: list[dict[str, Any]] = []
    unknown_types: Counter[str] = Counter()
    for index, source in enumerate(rows):
        question_type = _text(source, ("question_type", "semantic_type", "type"))
        question_type = aliases.get(question_type, question_type)
        if question_type not in allowed:
            unknown_types[question_type or "(empty)"] += 1
            continue
        # The scientific hierarchy is the topic-catalog hierarchy.  A run label
        # is useful for QA but is not a substitute for a missing OpenAlex join.
        field = _text(source, ("openalex_field",))
        subfield = _text(source, ("openalex_subfield",))
        if not field or not subfield:
            field = "(missing)"
            subfield = "(missing)"
        if "open_selected" in source:
            open_selected = _truthy(
                source.get("open_selected"), context=f"agent1_rows[{index}].open_selected"
            )
        elif "scope" in source:
            open_selected = str(source.get("scope") or "").casefold() == "open"
        else:
            raise AnalysisError(
                f"agent1_rows[{index}] lacks open_selected; paired full/OPEN figures require it"
            )
        output.append(
            {
                "field": field,
                "subfield": subfield,
                "question_type": question_type,
                "open_selected": open_selected,
            }
        )
    if unknown_types:
        detail = ", ".join(f"{key}={count}" for key, count in sorted(unknown_types.items()))
        raise AnalysisError(
            "agent1_rows contains out-of-contract semantic types; no implicit repair is allowed: "
            + detail
        )
    if not output:
        raise AnalysisError("agent1_rows is empty")
    return output


def _derive_subfield_assignment(
    rows: Sequence[Mapping[str, Any]],
    taxonomy: Mapping[str, Any],
) -> dict[tuple[str, str], dict[str, Any]]:
    explicit = taxonomy.get("subfield_to_field")
    explicit_map: dict[str, str] = {}
    if explicit is not None:
        if not isinstance(explicit, Mapping):
            raise AnalysisError("taxonomy.subfield_to_field must be an object")
        explicit_map = {str(key): str(value) for key, value in explicit.items()}

    pair_counts: Counter[tuple[str, str]] = Counter()
    for row in rows:
        field = str(row["field"])
        subfield = str(row["subfield"])
        if (field == "(missing)") != (subfield == "(missing)"):
            raise AnalysisError(
                "OpenAlex field/subfield must either both be mapped or both be missing"
            )
        pair_counts[(field, subfield)] += 1

    assignment: dict[tuple[str, str], dict[str, Any]] = {}
    for (field, subfield), count in sorted(pair_counts.items()):
        if subfield in explicit_map and explicit_map[subfield] != field:
            raise AnalysisError(
                f"taxonomy field for {subfield!r} disagrees with OpenAlex row pair: "
                f"expected {explicit_map[subfield]!r}, observed {field!r}"
            )
        assignment[(field, subfield)] = {
            "field": field,
            "method": (
                "unmapped"
                if field == "(missing)"
                else "taxonomy"
                if subfield in explicit_map
                else "openalex_catalog_pair"
            ),
            "support_count": count,
            "total_count": count,
            "support_pct": 100.0,
        }
    return assignment


def _aggregate_cube(
    rows: Sequence[Mapping[str, Any]],
    *,
    subfield_assignment: Mapping[tuple[str, str], Mapping[str, Any]],
) -> list[dict[str, Any]]:
    counts: dict[tuple[str, str, str], list[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        field = str(row["field"])
        subfield = str(row["subfield"])
        assigned = subfield_assignment.get((field, subfield))
        if assigned is None:
            raise AnalysisError(
                f"no hierarchy assignment for OpenAlex pair {(field, subfield)!r}"
            )
        key = (str(assigned["field"]), subfield, str(row["question_type"]))
        counts[key][0] += 1
        if bool(row["open_selected"]):
            counts[key][1] += 1
    return [
        {
            "field": field,
            "subfield": subfield,
            "question_type": question_type,
            "full_count": values[0],
            "open_count": values[1],
        }
        for (field, subfield, question_type), values in sorted(counts.items())
    ]


def _aggregate_field_cube(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        key = (str(row["field"]), str(row["question_type"]))
        counts[key][0] += 1
        if bool(row["open_selected"]):
            counts[key][1] += 1
    return [
        {
            "field": field,
            "question_type": question_type,
            "full_count": values[0],
            "open_count": values[1],
        }
        for (field, question_type), values in sorted(counts.items())
    ]


def _aggregate_subfield_cube(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[tuple[str, str, str], list[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        key = (
            str(row["field"]),
            str(row["subfield"]),
            str(row["question_type"]),
        )
        counts[key][0] += 1
        if bool(row["open_selected"]):
            counts[key][1] += 1
    return [
        {
            "field": field,
            "subfield": subfield,
            "question_type": question_type,
            "full_count": values[0],
            "open_count": values[1],
        }
        for (field, subfield, question_type), values in sorted(counts.items())
    ]


def _taxonomy_field_order(taxonomy: Mapping[str, Any]) -> list[str]:
    configured = taxonomy.get("field_order")
    if configured is None:
        return []
    if not isinstance(configured, list):
        raise AnalysisError("taxonomy.field_order must be a list")
    return [str(item) for item in configured]


def build_hierarchy_layout(
    cube: Sequence[Mapping[str, Any]],
    *,
    type_order: Sequence[str],
    taxonomy: Mapping[str, Any],
    subfield_assignment: Mapping[tuple[str, str], Mapping[str, Any]],
) -> HierarchyLayout:
    """Freeze a deterministic full-cohort DFS order for both hierarchy plots."""

    field_totals: Counter[str] = Counter()
    subfield_totals: Counter[tuple[str, str]] = Counter()
    for row in cube:
        count = int(row.get("full_count") or 0)
        field = str(row["field"])
        subfield = str(row["subfield"])
        field_totals[field] += count
        subfield_totals[(field, subfield)] += count

    configured_fields = _taxonomy_field_order(taxonomy)
    configured_index = {name: index for index, name in enumerate(configured_fields)}
    fields = tuple(
        sorted(
            field_totals,
            key=lambda value: (
                0 if value in configured_index else 1,
                configured_index.get(value, 0),
                -field_totals[value],
                value.casefold(),
                value,
            ),
        )
    )
    subfields_by_field: dict[str, tuple[str, ...]] = {}
    labelled: set[tuple[str, str]] = set()
    top_n = int(taxonomy.get("top_subfields_per_field", 1))
    if top_n < 0:
        raise AnalysisError("taxonomy.top_subfields_per_field must be non-negative")
    for field in fields:
        subfields = tuple(
            sorted(
                (subfield for parent, subfield in subfield_totals if parent == field),
                key=lambda value: (
                    -subfield_totals[(field, value)],
                    value.casefold(),
                    value,
                ),
            )
        )
        subfields_by_field[field] = subfields
        labelled.update((field, subfield) for subfield in subfields[:top_n])
    return HierarchyLayout(
        fields=fields,
        subfields_by_field=subfields_by_field,
        types=tuple(type_order),
        labelled_subfields=frozenset(labelled),
        subfield_assignment={key: dict(value) for key, value in subfield_assignment.items()},
    )


def _node_id(*parts: str) -> str:
    return json.dumps(parts, ensure_ascii=False, separators=(",", ":"))


def build_sunburst_geometry(
    cube: Sequence[Mapping[str, Any]],
    *,
    cohort: str,
    layout: HierarchyLayout,
) -> list[dict[str, Any]]:
    """Return deterministic wedge geometry, including zero-count nodes.

    ``cohort`` must be ``full`` or ``open``.  Four equal-area rings are used:
    root, field, subfield and question type.  Therefore ``wedge_area`` has the
    same count-to-area constant at every depth.
    """

    if cohort not in {"full", "open"}:
        raise AnalysisError("sunburst cohort must be 'full' or 'open'")
    count_key = f"{cohort}_count"
    leaf_counts: Counter[tuple[str, str, str]] = Counter()
    for row in cube:
        key = (str(row["field"]), str(row["subfield"]), str(row["question_type"]))
        value = int(row.get(count_key) or 0)
        if value < 0:
            raise AnalysisError(f"negative hierarchy count for {key!r}")
        leaf_counts[key] += value

    field_counts: Counter[str] = Counter()
    subfield_counts: Counter[tuple[str, str]] = Counter()
    for field in layout.fields:
        for subfield in layout.subfields_by_field[field]:
            for question_type in layout.types:
                value = leaf_counts[(field, subfield, question_type)]
                field_counts[field] += value
                subfield_counts[(field, subfield)] += value
    total = sum(field_counts.values())
    if total <= 0:
        raise AnalysisError(f"cannot plot empty {cohort} hierarchy")

    radii = tuple(math.sqrt(index / 4.0) for index in range(5))
    output: list[dict[str, Any]] = []

    def append_node(
        *,
        level: str,
        depth: int,
        node_id: str,
        parent_id: str,
        label: str,
        count: int,
        start: float,
        end: float,
        field: str = "",
        subfield: str = "",
        question_type: str = "",
        label_selected: bool = False,
    ) -> None:
        angle = max(0.0, end - start)
        area = math.pi * (radii[depth + 1] ** 2 - radii[depth] ** 2) * angle / 360.0
        assignment = (
            layout.subfield_assignment.get((field, subfield), {})
            if subfield
            else {}
        )
        output.append(
            {
                "cohort": cohort,
                "node_order": len(output),
                "level": level,
                "depth": depth,
                "node_id": node_id,
                "parent_id": parent_id,
                "label": label,
                "field": field,
                "subfield": subfield,
                "question_type": question_type,
                "count": count,
                "share_pct": 100.0 * count / total,
                "start_deg": start,
                "end_deg": end,
                "angle_deg": angle,
                "inner_radius": radii[depth],
                "outer_radius": radii[depth + 1],
                "wedge_area": area,
                "area_per_count": area / count if count else None,
                "label_selected": label_selected,
                "field_assignment_method": assignment.get("method"),
                "field_assignment_support_pct": assignment.get("support_pct"),
            }
        )

    root_id = _node_id("root")
    append_node(
        level="root",
        depth=0,
        node_id=root_id,
        parent_id="",
        label="All questions",
        count=total,
        start=0.0,
        end=360.0,
        label_selected=True,
    )
    field_cursor = 0.0
    for field in layout.fields:
        field_count = field_counts[field]
        field_end = field_cursor + 360.0 * field_count / total
        field_id = _node_id("field", field)
        append_node(
            level="field",
            depth=1,
            node_id=field_id,
            parent_id=root_id,
            label=field,
            field=field,
            count=field_count,
            start=field_cursor,
            end=field_end,
            label_selected=True,
        )
        subfield_cursor = field_cursor
        for subfield in layout.subfields_by_field[field]:
            subfield_count = subfield_counts[(field, subfield)]
            subfield_end = subfield_cursor + 360.0 * subfield_count / total
            subfield_id = _node_id("subfield", field, subfield)
            is_labelled = (field, subfield) in layout.labelled_subfields
            append_node(
                level="subfield",
                depth=2,
                node_id=subfield_id,
                parent_id=field_id,
                label=subfield,
                field=field,
                subfield=subfield,
                count=subfield_count,
                start=subfield_cursor,
                end=subfield_end,
                label_selected=is_labelled,
            )
            type_cursor = subfield_cursor
            for question_type in layout.types:
                type_count = leaf_counts[(field, subfield, question_type)]
                type_end = type_cursor + 360.0 * type_count / total
                append_node(
                    level="question_type",
                    depth=3,
                    node_id=_node_id("question_type", field, subfield, question_type),
                    parent_id=subfield_id,
                    label=question_type,
                    field=field,
                    subfield=subfield,
                    question_type=question_type,
                    count=type_count,
                    start=type_cursor,
                    end=type_end,
                )
                type_cursor = type_end
            subfield_cursor = subfield_end
        field_cursor = field_end
    return output


def build_pruned_hierarchy(
    cube: Sequence[Mapping[str, Any]],
    *,
    type_order: Sequence[str],
    max_fields: int = 12,
    max_subfields: int = 3,
) -> dict[str, Any]:
    """Aggregate a readable hierarchy while preserving both cohort totals.

    Fields and subfields are ranked once using Full counts.  The frozen mapping
    is then applied unchanged to OPEN.  Bare subfield names are never keys;
    every source node is identified by ``(field, subfield)``.
    """

    if max_fields < 1 or max_subfields < 1:
        raise AnalysisError("pruned hierarchy limits must be positive")
    allowed_types = tuple(str(value) for value in type_order)
    allowed_set = set(allowed_types)
    leaf_counts: Counter[tuple[str, str, str, str]] = Counter()
    field_full: Counter[str] = Counter()
    field_open: Counter[str] = Counter()
    subfield_full: Counter[tuple[str, str]] = Counter()
    subfield_open: Counter[tuple[str, str]] = Counter()
    for row in cube:
        field = str(row["field"])
        subfield = str(row["subfield"])
        question_type = str(row["question_type"])
        if question_type not in allowed_set:
            raise AnalysisError(
                f"pruned hierarchy encountered unsupported type {question_type!r}"
            )
        full_count = int(row.get("full_count") or 0)
        open_count = int(row.get("open_count") or 0)
        if full_count < 0 or open_count < 0 or open_count > full_count:
            raise AnalysisError(
                f"invalid hierarchy counts for {(field, subfield, question_type)!r}: "
                f"full={full_count}, open={open_count}"
            )
        leaf_counts[(field, subfield, question_type, "full")] += full_count
        leaf_counts[(field, subfield, question_type, "open")] += open_count
        field_full[field] += full_count
        field_open[field] += open_count
        subfield_full[(field, subfield)] += full_count
        subfield_open[(field, subfield)] += open_count

    if not field_full:
        raise AnalysisError("cannot prune an empty hierarchy")
    reserved_labels = {"Other fields", "Other subfields", "All subfields"}
    field_collisions = sorted(reserved_labels & set(field_full))
    subfield_collisions = sorted(
        reserved_labels & {subfield for _field, subfield in subfield_full}
    )
    if field_collisions or subfield_collisions:
        raise AnalysisError(
            "source hierarchy collides with reserved aggregation labels: "
            f"fields={field_collisions}, subfields={subfield_collisions}"
        )
    ranked_fields = sorted(
        (field for field in field_full if field != "(missing)"),
        key=lambda field: (-field_full[field], field.casefold(), field),
    )
    top_fields = ranked_fields[:max_fields]
    top_field_set = set(top_fields)
    field_order = list(top_fields)
    remaining_fields = [
        field for field in field_full if field not in top_field_set
    ]
    if remaining_fields:
        field_order.append("Other fields")

    top_subfields: dict[str, list[str]] = {}
    subfields_by_field: dict[str, list[str]] = {}
    for field in top_fields:
        ranked = sorted(
            (subfield for parent, subfield in subfield_full if parent == field),
            key=lambda subfield: (
                -subfield_full[(field, subfield)],
                subfield.casefold(),
                subfield,
            ),
        )
        selected = ranked[:max_subfields]
        top_subfields[field] = selected
        ordered = list(selected)
        if len(ranked) > len(selected):
            ordered.append("Other subfields")
        subfields_by_field[field] = ordered
    if remaining_fields:
        subfields_by_field["Other fields"] = ["All subfields"]

    mapping_rows: list[dict[str, Any]] = []
    pair_mapping: dict[tuple[str, str], tuple[str, str]] = {}
    pruned_pair_members: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)
    pruned_field_members: dict[str, set[str]] = defaultdict(set)
    for field, subfield in sorted(subfield_full):
        if field in top_field_set:
            pruned_field = field
            pruned_subfield = (
                subfield
                if subfield in set(top_subfields[field])
                else "Other subfields"
            )
        else:
            pruned_field = "Other fields"
            pruned_subfield = "All subfields"
        pair_mapping[(field, subfield)] = (pruned_field, pruned_subfield)
        pruned_pair_members[(pruned_field, pruned_subfield)].add((field, subfield))
        pruned_field_members[pruned_field].add(field)
        mapping_rows.append(
            {
                "source_field": field,
                "source_subfield": subfield,
                "pruned_field": pruned_field,
                "pruned_subfield": pruned_subfield,
                "full_count": subfield_full[(field, subfield)],
                "open_count": subfield_open[(field, subfield)],
            }
        )
    membership_rows = [
        {
            "pruned_field": field,
            "pruned_subfield": subfield,
            "source_field_count": len(pruned_field_members[field]),
            "source_subfield_count": len(members),
            "source_members": [
                {"field": source_field, "subfield": source_subfield}
                for source_field, source_subfield in sorted(members)
            ],
        }
        for (field, subfield), members in sorted(
            pruned_pair_members.items(),
            key=lambda item: (
                field_order.index(item[0][0]),
                subfields_by_field[item[0][0]].index(item[0][1]),
            ),
        )
    ]
    membership_lookup = {
        (row["pruned_field"], row["pruned_subfield"]): row
        for row in membership_rows
    }
    for row in mapping_rows:
        membership = membership_lookup[(row["pruned_field"], row["pruned_subfield"])]
        row["pruned_source_field_count"] = membership["source_field_count"]
        row["pruned_source_subfield_count"] = membership["source_subfield_count"]

    aggregate: dict[tuple[str, str, str], list[int]] = defaultdict(lambda: [0, 0])
    for (field, subfield, question_type, cohort), count in leaf_counts.items():
        pruned_field, pruned_subfield = pair_mapping[(field, subfield)]
        target = aggregate[(pruned_field, pruned_subfield, question_type)]
        target[0 if cohort == "full" else 1] += count
    field_index = {field: index for index, field in enumerate(field_order)}
    subfield_index = {
        (field, subfield): index
        for field, subfields in subfields_by_field.items()
        for index, subfield in enumerate(subfields)
    }
    type_index = {question_type: index for index, question_type in enumerate(allowed_types)}
    pruned_cube = [
        {
            "field": field,
            "subfield": subfield,
            "question_type": question_type,
            "full_count": values[0],
            "open_count": values[1],
        }
        for (field, subfield, question_type), values in sorted(
            aggregate.items(),
            key=lambda item: (
                field_index[item[0][0]],
                subfield_index[(item[0][0], item[0][1])],
                type_index[item[0][2]],
            ),
        )
    ]
    original_full = sum(int(row.get("full_count") or 0) for row in cube)
    original_open = sum(int(row.get("open_count") or 0) for row in cube)
    pruned_full = sum(int(row["full_count"]) for row in pruned_cube)
    pruned_open = sum(int(row["open_count"]) for row in pruned_cube)
    if (original_full, original_open) != (pruned_full, pruned_open):
        raise AnalysisError(
            "pruned hierarchy is not count-conserving: "
            f"original={(original_full, original_open)}, pruned={(pruned_full, pruned_open)}"
        )
    top_full = sum(field_full[field] for field in top_fields)
    top_open = sum(field_open[field] for field in top_fields)
    top_subfield_pairs = {
        (field, subfield)
        for field, subfields in top_subfields.items()
        for subfield in subfields
    }
    top_subfields_full = sum(subfield_full[pair] for pair in top_subfield_pairs)
    top_subfields_open = sum(subfield_open[pair] for pair in top_subfield_pairs)
    top_fields_other_full = top_full - top_subfields_full
    top_fields_other_open = top_open - top_subfields_open
    qa = {
        "max_fields": max_fields,
        "max_subfields_per_field": max_subfields,
        "selected_field_count": len(top_fields),
        "source_field_count": len(field_full),
        "source_field_subfield_pair_count": len(subfield_full),
        "pruned_field_count": len(field_order),
        "pruned_field_subfield_pair_count": sum(
            len(values) for values in subfields_by_field.values()
        ),
        "pruned_node_count": (
            1
            + len(field_order)
            + sum(len(values) for values in subfields_by_field.values())
            + sum(len(values) for values in subfields_by_field.values())
            * len(allowed_types)
        ),
        "full_total": original_full,
        "open_total": original_open,
        "top_fields_full_count": top_full,
        "top_fields_open_count": top_open,
        "top_fields_full_coverage_pct": 100.0 * top_full / original_full,
        "top_fields_open_coverage_pct": 100.0 * top_open / original_open,
        "selected_top_subfield_count": len(top_subfield_pairs),
        "top_subfields_full_count": top_subfields_full,
        "top_subfields_open_count": top_subfields_open,
        "top_subfields_full_coverage_pct": 100.0 * top_subfields_full / original_full,
        "top_subfields_open_coverage_pct": 100.0 * top_subfields_open / original_open,
        "top_fields_other_subfields_full_count": top_fields_other_full,
        "top_fields_other_subfields_open_count": top_fields_other_open,
        "top_fields_other_subfields_full_share_pct": 100.0 * top_fields_other_full / top_full,
        "top_fields_other_subfields_open_share_pct": 100.0 * top_fields_other_open / top_open,
        "full_conservation_delta": pruned_full - original_full,
        "open_conservation_delta": pruned_open - original_open,
    }
    return {
        "cube": pruned_cube,
        "field_order": field_order,
        "subfields_by_field": subfields_by_field,
        "type_order": list(allowed_types),
        "mapping": mapping_rows,
        "membership": membership_rows,
        "qa": qa,
    }


def build_icicle_geometry(
    pruned: Mapping[str, Any],
    *,
    cohort: str,
) -> list[dict[str, Any]]:
    """Build count-proportional icicle rectangles using one frozen order."""

    if cohort not in {"full", "open"}:
        raise AnalysisError("icicle cohort must be 'full' or 'open'")
    cube = _required_rows(pruned.get("cube"), name="pruned.cube")
    fields = [str(value) for value in pruned.get("field_order") or []]
    subfields_by_field = {
        str(field): [str(value) for value in values]
        for field, values in (pruned.get("subfields_by_field") or {}).items()
    }
    type_order = [str(value) for value in pruned.get("type_order") or []]
    membership_rows = _required_rows(
        pruned.get("membership"), name="pruned.membership"
    )
    membership = {
        (str(row["pruned_field"]), str(row["pruned_subfield"])): row
        for row in membership_rows
    }
    field_source_fields: dict[str, set[str]] = defaultdict(set)
    field_source_pairs: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for row in membership_rows:
        pruned_field = str(row["pruned_field"])
        source_members = row.get("source_members") or []
        if not isinstance(source_members, list):
            raise AnalysisError(
                f"pruned membership source_members must be a list for {pruned_field!r}"
            )
        for member in source_members:
            if not isinstance(member, Mapping):
                raise AnalysisError(
                    f"pruned membership source member must be an object for {pruned_field!r}"
                )
            source_field = str(member.get("field") or "")
            source_subfield = str(member.get("subfield") or "")
            if not source_field or not source_subfield:
                raise AnalysisError(
                    f"pruned membership source member is incomplete for {pruned_field!r}"
                )
            field_source_fields[pruned_field].add(source_field)
            field_source_pairs[pruned_field].add((source_field, source_subfield))
    count_key = f"{cohort}_count"
    leaves: Counter[tuple[str, str, str]] = Counter()
    for row in cube:
        leaves[(str(row["field"]), str(row["subfield"]), str(row["question_type"]))] += int(
            row.get(count_key) or 0
        )
    subfield_counts: Counter[tuple[str, str]] = Counter()
    field_counts: Counter[str] = Counter()
    for field in fields:
        for subfield in subfields_by_field[field]:
            for question_type in type_order:
                count = leaves[(field, subfield, question_type)]
                subfield_counts[(field, subfield)] += count
                field_counts[field] += count
    total = sum(field_counts.values())
    if total <= 0:
        raise AnalysisError(f"cannot plot empty {cohort} pruned hierarchy")

    rows: list[dict[str, Any]] = []

    def append_node(
        *,
        level: str,
        depth: int,
        node_id: str,
        parent_id: str,
        label: str,
        count: int,
        x0: float,
        x1: float,
        field: str = "",
        subfield: str = "",
        question_type: str = "",
    ) -> None:
        y0 = 1.0 - (depth + 1) / 4.0
        y1 = 1.0 - depth / 4.0
        area = (x1 - x0) * (y1 - y0)
        membership_row = membership.get((field, subfield), {})
        if level == "field":
            source_field_count: int | None = len(field_source_fields[field])
            source_subfield_count: int | None = len(field_source_pairs[field])
        else:
            source_field_count = membership_row.get("source_field_count")
            source_subfield_count = membership_row.get("source_subfield_count")
        rows.append(
            {
                "record_type": "geometry",
                "cohort": cohort,
                "node_order": len(rows),
                "level": level,
                "depth": depth,
                "node_id": node_id,
                "parent_id": parent_id,
                "label": label,
                "field": field,
                "subfield": subfield,
                "question_type": question_type,
                "count": count,
                "share_pct": 100.0 * count / total,
                "x0": x0,
                "x1": x1,
                "y0": y0,
                "y1": y1,
                "rectangle_area": area,
                "area_per_count": area / count if count else None,
                "source_field_count": source_field_count,
                "source_subfield_count": source_subfield_count,
            }
        )

    root_id = _node_id("pruned_root")
    append_node(
        level="root",
        depth=0,
        node_id=root_id,
        parent_id="",
        label="All questions",
        count=total,
        x0=0.0,
        x1=1.0,
    )
    field_cursor = 0.0
    for field in fields:
        field_end = field_cursor + field_counts[field] / total
        field_id = _node_id("pruned_field", field)
        append_node(
            level="field",
            depth=1,
            node_id=field_id,
            parent_id=root_id,
            label=field,
            field=field,
            count=field_counts[field],
            x0=field_cursor,
            x1=field_end,
        )
        subfield_cursor = field_cursor
        for subfield in subfields_by_field[field]:
            subfield_count = subfield_counts[(field, subfield)]
            subfield_end = subfield_cursor + subfield_count / total
            subfield_id = _node_id("pruned_subfield", field, subfield)
            append_node(
                level="subfield",
                depth=2,
                node_id=subfield_id,
                parent_id=field_id,
                label=subfield,
                field=field,
                subfield=subfield,
                count=subfield_count,
                x0=subfield_cursor,
                x1=subfield_end,
            )
            type_cursor = subfield_cursor
            for question_type in type_order:
                count = leaves[(field, subfield, question_type)]
                type_end = type_cursor + count / total
                append_node(
                    level="question_type",
                    depth=3,
                    node_id=_node_id(
                        "pruned_type", field, subfield, question_type
                    ),
                    parent_id=subfield_id,
                    label=question_type,
                    field=field,
                    subfield=subfield,
                    question_type=question_type,
                    count=count,
                    x0=type_cursor,
                    x1=type_end,
                )
                type_cursor = type_end
            subfield_cursor = subfield_end
        field_cursor = field_end
    return rows


def plot_pruned_hierarchy_icicle(
    pruned: Mapping[str, Any],
    *,
    output_dir: Path,
    colors: Mapping[str, str],
) -> dict[str, Any]:
    """Render a paired, readable Full/OPEN icicle with frozen node order."""

    full = build_icicle_geometry(pruned, cohort="full")
    opened = build_icicle_geometry(pruned, cohort="open")
    if [row["node_id"] for row in full] != [row["node_id"] for row in opened]:
        raise AnalysisError("Full and OPEN pruned hierarchy node orders diverged")
    field_order = [str(value) for value in pruned["field_order"]]
    field_index = {field: index for index, field in enumerate(field_order)}
    field_bases = ("#FAE6D7", "#B4DDF4", "#F4E4B0", "#F3C7BF")
    qa = dict(pruned["qa"])

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.8), sharex=True)
    for ax, geometry, cohort_label in zip(
        axes, (full, opened), ("Full ranked", "OPEN filtered")
    ):
        for row in geometry:
            if int(row["count"]) <= 0:
                continue
            level = str(row["level"])
            if level == "root":
                continue
            field = str(row.get("field") or "")
            if level == "field":
                facecolor = field_bases[field_index[field] % len(field_bases)]
            elif level == "subfield":
                base = field_bases[field_index[field] % len(field_bases)]
                facecolor = _blend_with_white(base, 0.42)
            else:
                facecolor = colors[str(row["question_type"])]
            x0 = float(row["x0"]) * 100.0
            width = (float(row["x1"]) - float(row["x0"])) * 100.0
            # Geometry keeps a four-level root band for source-data parity.
            # The static view omits that uninformative full-width band and
            # expands the remaining three hierarchy levels to the whole axis.
            y0 = float(row["y0"]) / 0.75
            height = (float(row["y1"]) - float(row["y0"])) / 0.75
            ax.add_patch(
                Rectangle(
                    (x0, y0),
                    width,
                    height,
                    facecolor=facecolor,
                    edgecolor="white",
                    linewidth=0.4,
                )
            )
            if level in {"field", "subfield"}:
                minimum = 2.3 if level == "field" else 3.2
                if width >= minimum:
                    label_text = str(row["label"])
                    if level == "field":
                        label_text = FIELD_DISPLAY_LABELS.get(
                            label_text, label_text
                        )
                    if label_text.startswith("Other") or label_text == "All subfields":
                        member_count = (
                            row.get("source_field_count")
                            if level == "field"
                            else row.get("source_subfield_count")
                        )
                        label_text += f" (N={int(row['count']):,}; k={int(member_count or 0)})"
                    rotate_label = level == "field" and width < 6.0
                    wrap_width = max(8, min(24, int(width * 1.75)))
                    label = (
                        label_text
                        if rotate_label
                        else textwrap.fill(
                            label_text,
                            width=wrap_width,
                            break_long_words=False,
                            break_on_hyphens=False,
                        )
                    )
                    ax.text(
                        x0 + width / 2,
                        y0 + height / 2,
                        label,
                        ha="center",
                        va="center",
                        fontsize=MIN_FONT_SIZE,
                        color="#272727",
                        rotation=90 if rotate_label else 0,
                        rotation_mode="anchor",
                        clip_on=True,
                    )
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 1)
        ax.set_yticks(
            (1.0 / 6.0, 0.5, 5.0 / 6.0),
            labels=("Type", "Subfield", "Field"),
        )
        ax.set_ylabel("Hierarchy level")
        ax.set_title(
            f"{cohort_label} (N={int(geometry[0]['count']):,})",
            loc="left",
            pad=3,
        )
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[-1].set_xlabel("Cumulative cohort share (%)")
    axes[-1].xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    handles = [
        Patch(
            facecolor=colors[question_type],
            edgecolor="#767676",
            linewidth=0.35,
            label=question_type,
        )
        for question_type in pruned["type_order"]
    ]
    fig.legend(
        handles=handles,
        ncol=min(4, len(handles)),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
    )
    fig.text(
        0.5,
        0.066,
        (
            f"Top {qa['selected_field_count']} fields cover "
            f"{qa['top_fields_full_count']:,}/{qa['full_total']:,} "
            f"({qa['top_fields_full_coverage_pct']:.2f}%) Full and "
            f"{qa['top_fields_open_count']:,}/{qa['open_total']:,} "
            f"({qa['top_fields_open_coverage_pct']:.2f}%) OPEN; "
            f"top {qa['selected_top_subfield_count']} subfields cover "
            f"{qa['top_subfields_full_coverage_pct']:.2f}% Full; "
            f"Top-field Other subfields retain {qa['top_fields_other_subfields_full_share_pct']:.2f}%. "
            "All remaining nodes are conserved in labelled Other groups."
        ),
        ha="center",
        va="bottom",
        fontsize=MIN_FONT_SIZE,
        color="#4D4D4D",
    )
    source_rows: list[dict[str, Any]] = [dict(row) for row in full + opened]
    source_rows.extend(
        {"record_type": "aggregation_map", **dict(row)}
        for row in pruned["mapping"]
    )
    source_rows.extend(
        {"record_type": "membership", **dict(row)}
        for row in pruned["membership"]
    )
    source_rows.append({"record_type": "qa", **qa})
    fig.tight_layout(rect=(0, 0.115, 1, 1), pad=0.8, h_pad=1.0)
    return _save_figure(
        fig,
        output_dir=output_dir,
        stem="openalex_hierarchy_pruned_icicle",
        source_rows=source_rows,
        metadata={
            "family": "pruned_hierarchy",
            "static_display_levels": ["field", "subfield", "question_type"],
            "root_geometry_in_source_data": True,
            "root_row_drawn": False,
            **qa,
        },
    )


def _save_figure(
    fig: plt.Figure,
    *,
    output_dir: Path,
    stem: str,
    source_rows: Sequence[Mapping[str, Any]],
    metadata: Mapping[str, Any] | None = None,
    preserve_canvas_size: bool = False,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    source_path = output_dir / "source_data" / f"{stem}.csv"
    write_csv(source_path, list(source_rows))
    files: dict[str, str] = {}
    try:
        for extension in FIGURE_FORMATS:
            path = output_dir / f"{stem}.{extension}"
            path.parent.mkdir(parents=True, exist_ok=True)
            save_kwargs: dict[str, Any] = {
                "facecolor": "white",
                "transparent": False,
            }
            save_kwargs["bbox_inches"] = (
                fig.bbox_inches if preserve_canvas_size else "tight"
            )
            if extension == "png":
                save_kwargs["dpi"] = PNG_DPI
            fig.savefig(path, **save_kwargs)
            files[extension] = str(path)
    finally:
        plt.close(fig)
    artifact = {
        "name": stem,
        "kind": "static_figure",
        "files": files,
        "source_data": str(source_path),
        "source_row_count": len(source_rows),
    }
    if metadata:
        artifact.update(dict(metadata))
    return artifact


def _format_count(value: float, _position: float | None = None) -> str:
    return f"{int(round(value)):,}"


def _ordered_fields(field_cube: Sequence[Mapping[str, Any]], taxonomy: Mapping[str, Any]) -> list[str]:
    totals: Counter[str] = Counter()
    for row in field_cube:
        totals[str(row["field"])] += int(row.get("full_count") or 0)
    configured = _taxonomy_field_order(taxonomy)
    configured_index = {name: index for index, name in enumerate(configured)}
    return sorted(
        totals,
        key=lambda field: (
            0 if field in configured_index else 1,
            configured_index.get(field, 0),
            -totals[field],
            field.casefold(),
            field,
        ),
    )


def _five_type_treemap_geometry(
    counts: Sequence[int],
    *,
    width: float = COMPOSITION_TREEMAP_WIDTH,
    height: float = COMPOSITION_TREEMAP_HEIGHT,
) -> list[dict[str, float]]:
    """Return a deterministic five-block treemap in the supplied order."""

    values = [int(value) for value in counts]
    if len(values) != 5 or any(value <= 0 for value in values):
        raise AnalysisError(
            "composition candidate treemap requires five positive type counts"
        )
    if width <= 0 or height <= 0:
        raise AnalysisError(
            "composition candidate treemap dimensions must be positive"
        )
    total = sum(values)
    remaining = sum(values[1:])
    top = values[1] + values[2]
    bottom = values[3] + values[4]
    if not remaining or not top or not bottom:
        raise AnalysisError("composition candidate treemap grouping is empty")

    first_width = width * values[0] / total
    remaining_width = width - first_width
    top_height = height * top / remaining
    bottom_height = height - top_height
    second_width = remaining_width * values[1] / top
    fourth_width = remaining_width * values[3] / bottom
    rectangles = [
        {"x": 0.0, "y": 0.0, "width": first_width, "height": height},
        {
            "x": first_width,
            "y": bottom_height,
            "width": second_width,
            "height": top_height,
        },
        {
            "x": first_width + second_width,
            "y": bottom_height,
            "width": remaining_width - second_width,
            "height": top_height,
        },
        {
            "x": first_width,
            "y": 0.0,
            "width": fourth_width,
            "height": bottom_height,
        },
        {
            "x": first_width + fourth_width,
            "y": 0.0,
            "width": remaining_width - fourth_width,
            "height": bottom_height,
        },
    ]
    canvas_area = width * height
    for rectangle, count in zip(rectangles, values):
        area = rectangle["width"] * rectangle["height"]
        rectangle["area"] = area
        rectangle["area_pct"] = 100.0 * area / canvas_area
        expected = 100.0 * count / total
        if not math.isclose(
            rectangle["area_pct"], expected, rel_tol=0.0, abs_tol=1e-9
        ):
            raise AnalysisError("composition candidate treemap loses area")
    if not math.isclose(
        sum(value["area"] for value in rectangles),
        canvas_area,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise AnalysisError("composition candidate treemap does not fill its canvas")
    return rectangles


def build_valid_composition_candidate_data(
    rows: Sequence[Mapping[str, Any]],
    *,
    valid_type_order: Sequence[str],
    quality_type_order: Sequence[str] = QUALITY_QUESTION_TYPES,
    colors: Mapping[str, str],
) -> dict[str, Any]:
    """Build one Full-cohort, valid-only table shared by three candidate plots."""

    valid_types = tuple(str(value) for value in valid_type_order)
    quality_types = tuple(str(value) for value in quality_type_order)
    if len(valid_types) != 5 or set(valid_types) != set(VALID_QUESTION_TYPES):
        raise AnalysisError(
            "composition candidates require exactly the five valid semantic types"
        )
    if len(quality_types) != 2 or set(quality_types) != set(
        QUALITY_QUESTION_TYPES
    ):
        raise AnalysisError(
            "composition candidate quality types must contain missing and invalid"
        )
    if not rows:
        raise AnalysisError("composition candidates require non-empty Agent1 rows")

    quality_set = set(quality_types)
    allowed = set(valid_types) | quality_set
    type_colors: dict[str, str] = {}
    for question_type in valid_types:
        try:
            type_colors[question_type] = mcolors.to_hex(colors[question_type])
        except (KeyError, TypeError, ValueError) as exc:
            raise AnalysisError(
                f"composition candidate has no valid color for {question_type!r}"
            ) from exc
    counts: Counter[str] = Counter()
    quality_counts: Counter[str] = Counter()
    mapped_fields: set[str] = set()
    mapped_pairs: set[tuple[str, str]] = set()
    unmapped_valid_n = 0
    for index, row in enumerate(rows):
        question_type = str(row.get("question_type") or "")
        if question_type not in allowed:
            raise AnalysisError(
                f"composition candidate row {index} has unsupported type "
                f"{question_type!r}"
            )
        if question_type in quality_set:
            quality_counts[question_type] += 1
            continue
        counts[question_type] += 1
        field = str(row.get("field") or "(missing)")
        subfield = str(row.get("subfield") or "(missing)")
        if field == "(missing)" or subfield == "(missing)":
            unmapped_valid_n += 1
        else:
            mapped_fields.add(field)
            mapped_pairs.add((field, subfield))

    ordered_counts = [int(counts[value]) for value in valid_types]
    if any(value <= 0 for value in ordered_counts):
        raise AnalysisError(
            "composition candidates require positive counts for all five valid types"
        )
    denominator = sum(ordered_counts)
    excluded_quality_n = sum(quality_counts.values())
    if denominator + excluded_quality_n != len(rows):
        raise AnalysisError(
            "composition candidate valid/quality partition is not conserved"
        )
    rectangles = _five_type_treemap_geometry(ordered_counts)

    source_rows: list[dict[str, Any]] = []
    cumulative_n = 0
    for order, (question_type, count, rectangle) in enumerate(
        zip(valid_types, ordered_counts, rectangles)
    ):
        next_cumulative = cumulative_n + count
        share = 100.0 * count / denominator
        source_rows.append(
            {
                "cohort": "full",
                "level": "question_type",
                "parent_key": "valid_semantic_types",
                "key": question_type,
                "label": question_type.capitalize(),
                "display_order": order,
                "full_n": count,
                "denominator_n": denominator,
                "share_pct": share,
                "bar_start_pct": 100.0 * cumulative_n / denominator,
                "bar_end_pct": 100.0 * next_cumulative / denominator,
                "start_deg": 360.0 * cumulative_n / denominator,
                "end_deg": 360.0 * next_cumulative / denominator,
                "color": type_colors[question_type],
                "treemap_x": rectangle["x"],
                "treemap_y": rectangle["y"],
                "treemap_width": rectangle["width"],
                "treemap_height": rectangle["height"],
                "treemap_area": rectangle["area"],
                "treemap_area_pct": rectangle["area_pct"],
                "label_shown": True,
                "eligibility": "displayed_valid_type",
                "excluded_quality_n": excluded_quality_n,
                "excluded_missing_n": int(quality_counts["missing"]),
                "excluded_invalid_n": int(quality_counts["invalid"]),
                "mapped_field_count": len(mapped_fields),
                "mapped_field_subfield_pair_count": len(mapped_pairs),
                "mapped_valid_n": denominator - unmapped_valid_n,
                "unmapped_valid_n": unmapped_valid_n,
            }
        )
        cumulative_n = next_cumulative

    if cumulative_n != denominator:
        raise AnalysisError("composition candidate type counts are not conserved")
    if not math.isclose(
        sum(float(row["share_pct"]) for row in source_rows),
        100.0,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise AnalysisError("composition candidate shares do not sum to 100%")
    if not math.isclose(
        float(source_rows[-1]["end_deg"]),
        360.0,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise AnalysisError("composition candidate angles do not close at 360 degrees")

    metadata = {
        "family": "main_figure_candidate",
        "cohort": "full",
        "denominator_scope": "five valid semantic types",
        "full_valid_n": denominator,
        "full_all_type_n": len(rows),
        "excluded_quality_n": excluded_quality_n,
        "excluded_missing_n": int(quality_counts["missing"]),
        "excluded_invalid_n": int(quality_counts["invalid"]),
        "mapped_field_count": len(mapped_fields),
        "mapped_field_subfield_pair_count": len(mapped_pairs),
        "mapped_valid_n": denominator - unmapped_valid_n,
        "unmapped_valid_n": unmapped_valid_n,
        "question_type_order": list(valid_types),
        "canvas_width_mm": COMPOSITION_CANDIDATE_WIDTH_MM,
        "canvas_height_mm": COMPOSITION_CANDIDATE_HEIGHT_MM,
        "fixed_media_box": True,
        "font_family": "Arial",
        "minimum_font_size_pt": COMPOSITION_CANDIDATE_MIN_FONT_PT,
        "export_formats": list(FIGURE_FORMATS),
        "png_dpi": PNG_DPI,
        "source_data_conservation_checked": True,
    }
    return {
        "source_rows": source_rows,
        "metadata": metadata,
    }


def _composition_candidate_metadata(
    data: Mapping[str, Any],
    *,
    candidate_kind: str,
) -> dict[str, Any]:
    metadata = dict(data.get("metadata") or {})
    metadata["family"] = "main_figure_candidate"
    metadata["candidate_kind"] = candidate_kind
    return metadata


def _composition_candidate_summary(data: Mapping[str, Any]) -> str:
    metadata = data.get("metadata")
    if not isinstance(metadata, Mapping):
        raise AnalysisError("composition candidate metadata must be a mapping")
    try:
        full_valid_n = int(metadata["full_valid_n"])
        field_count = int(metadata["mapped_field_count"])
        pair_count = int(metadata["mapped_field_subfield_pair_count"])
    except (KeyError, TypeError, ValueError) as exc:
        raise AnalysisError(
            "composition candidate metadata lacks dynamic coverage counts"
        ) from exc
    return (
        f"N={full_valid_n:,} valid questions · {field_count} OpenAlex Fields · "
        f"{pair_count} Field–Subfield pairs"
    )


def _add_composition_candidate_header(
    fig: plt.Figure,
    data: Mapping[str, Any],
) -> None:
    fig.text(
        0.055,
        0.94,
        "Overall valid semantic composition",
        ha="left",
        va="top",
        fontsize=8.0,
        fontweight="bold",
    )
    fig.text(
        0.055,
        0.82,
        _composition_candidate_summary(data),
        ha="left",
        va="top",
        fontsize=7.0,
        color="#272727",
    )


def plot_overall_composition_bar_candidate(
    data: Mapping[str, Any],
    *,
    output_dir: Path,
) -> dict[str, Any]:
    """Render a 100% stacked-bar candidate from shared valid-only rows."""

    rows = _required_rows(
        data.get("source_rows"), name="composition_candidate.source_rows"
    )
    fig = plt.figure(
        figsize=(
            COMPOSITION_CANDIDATE_WIDTH_MM / 25.4,
            COMPOSITION_CANDIDATE_HEIGHT_MM / 25.4,
        ),
        facecolor="white",
    )
    _add_composition_candidate_header(fig, data)
    ax = fig.add_axes((0.055, 0.18, 0.90, 0.50))
    for row in rows:
        start = float(row["bar_start_pct"])
        share = float(row["share_pct"])
        ax.barh(
            0.0,
            share,
            left=start,
            height=0.48,
            color=str(row["color"]),
            edgecolor="white",
            linewidth=0.5,
        )
        ax.text(
            start + share / 2.0,
            0.0,
            f"{row['label']}\n{share:.2f}%",
            ha="center",
            va="center",
            fontsize=7.0,
            color="#272727",
        )
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, 0.7)
    ax.set_yticks([])
    ax.set_xticks((0, 20, 40, 60, 80, 100))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.tick_params(axis="x", labelsize=7.0, width=0.6, length=2.5)
    ax.set_xlabel("Share of valid questions (%)", fontsize=7.0, labelpad=2)
    ax.spines["left"].set_visible(False)
    metadata = _composition_candidate_metadata(data, candidate_kind="bar")
    metadata.update(
        {"xlim_pct": [0, 100], "xticks_pct": [0, 20, 40, 60, 80, 100]}
    )
    return _save_figure(
        fig,
        output_dir=output_dir,
        stem="agent1_overall_composition_bar_candidate",
        source_rows=rows,
        metadata=metadata,
        preserve_canvas_size=True,
    )


def plot_overall_composition_donut_candidate(
    data: Mapping[str, Any],
    *,
    output_dir: Path,
) -> dict[str, Any]:
    """Render a five-slice donut with an exact count/share ledger."""

    rows = _required_rows(
        data.get("source_rows"), name="composition_candidate.source_rows"
    )
    fig = plt.figure(
        figsize=(
            COMPOSITION_CANDIDATE_WIDTH_MM / 25.4,
            COMPOSITION_CANDIDATE_HEIGHT_MM / 25.4,
        ),
        facecolor="white",
    )
    _add_composition_candidate_header(fig, data)
    ax = fig.add_axes((0.03, 0.055, 0.36, 0.67))
    ledger = fig.add_axes((0.45, 0.08, 0.51, 0.64))
    values = [int(row["full_n"]) for row in rows]
    ax.pie(
        values,
        colors=[str(row["color"]) for row in rows],
        startangle=90,
        counterclock=False,
        wedgeprops={"width": 0.34, "edgecolor": "white", "linewidth": 0.5},
    )
    denominator = int(rows[0]["denominator_n"])
    ax.text(
        0,
        0,
        f"N={denominator:,}\nvalid",
        ha="center",
        va="center",
        fontsize=7.5,
        color="#272727",
    )
    ax.set_aspect("equal")
    ax.axis("off")

    ledger.set_xlim(0, 1)
    ledger.set_ylim(0, 1)
    ledger.axis("off")
    ledger.text(
        0.06, 0.98, "Semantic type", fontsize=7.0, fontweight="bold", va="top"
    )
    ledger.text(
        0.78,
        0.98,
        "n",
        fontsize=7.0,
        fontweight="bold",
        ha="right",
        va="top",
    )
    ledger.text(
        0.98,
        0.98,
        "Share",
        fontsize=7.0,
        fontweight="bold",
        ha="right",
        va="top",
    )
    for index, row in enumerate(rows):
        y = 0.80 - index * 0.16
        ledger.add_patch(
            Rectangle(
                (0.06, y - 0.025),
                0.025,
                0.05,
                transform=ledger.transAxes,
                facecolor=str(row["color"]),
                edgecolor="none",
            )
        )
        ledger.text(0.11, y, str(row["label"]), fontsize=7.0, va="center")
        ledger.text(
            0.78,
            y,
            f"{int(row['full_n']):,}",
            fontsize=7.0,
            ha="right",
            va="center",
        )
        ledger.text(
            0.98,
            y,
            f"{float(row['share_pct']):.2f}%",
            fontsize=7.0,
            ha="right",
            va="center",
        )
    metadata = _composition_candidate_metadata(data, candidate_kind="donut")
    metadata.update(
        {
            "ledger_count_precision": "integer",
            "ledger_share_decimal_places": 2,
            "donut_start_angle_deg": 90,
            "donut_clockwise": True,
        }
    )
    return _save_figure(
        fig,
        output_dir=output_dir,
        stem="agent1_overall_composition_donut_candidate",
        source_rows=rows,
        metadata=metadata,
        preserve_canvas_size=True,
    )


def plot_overall_composition_treemap_candidate(
    data: Mapping[str, Any],
    *,
    output_dir: Path,
) -> dict[str, Any]:
    """Render the deterministic five-block, area-conserving treemap."""

    rows = _required_rows(
        data.get("source_rows"), name="composition_candidate.source_rows"
    )
    fig = plt.figure(
        figsize=(
            COMPOSITION_CANDIDATE_WIDTH_MM / 25.4,
            COMPOSITION_CANDIDATE_HEIGHT_MM / 25.4,
        ),
        facecolor="white",
    )
    _add_composition_candidate_header(fig, data)
    ax = fig.add_axes((0.055, 0.055, 0.89, 0.67))
    for row in rows:
        x = float(row["treemap_x"])
        y = float(row["treemap_y"])
        width = float(row["treemap_width"])
        height = float(row["treemap_height"])
        ax.add_patch(
            Rectangle(
                (x, y),
                width,
                height,
                facecolor=str(row["color"]),
                edgecolor="white",
                linewidth=0.7,
            )
        )
        ax.text(
            x + width / 2.0,
            y + height / 2.0,
            (
                f"{row['label']}\n"
                f"n={int(row['full_n']):,}\n"
                f"{float(row['share_pct']):.2f}%"
            ),
            ha="center",
            va="center",
            fontsize=7.0,
            color="#272727",
        )
    ax.set_xlim(0, COMPOSITION_TREEMAP_WIDTH)
    ax.set_ylim(0, COMPOSITION_TREEMAP_HEIGHT)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    metadata = _composition_candidate_metadata(data, candidate_kind="treemap")
    metadata.update(
        {
            "treemap_layout": "deterministic_five_block",
            "treemap_canvas_width": COMPOSITION_TREEMAP_WIDTH,
            "treemap_canvas_height": COMPOSITION_TREEMAP_HEIGHT,
            "treemap_area_conservation_checked": True,
        }
    )
    return _save_figure(
        fig,
        output_dir=output_dir,
        stem="agent1_overall_composition_treemap_candidate",
        source_rows=rows,
        metadata=metadata,
        preserve_canvas_size=True,
    )


def build_nature_main_screening_data(
    rows: Sequence[Mapping[str, Any]],
    *,
    valid_type_order: Sequence[str],
    quality_type_order: Sequence[str] = QUALITY_QUESTION_TYPES,
    low_n_threshold: int = LOW_N_THRESHOLD,
) -> dict[str, Any]:
    """Build the count-conserving table behind the Agent1 Nature main figure.

    The plotted denominators are deliberately narrow: composition panels use
    the five valid semantic types, whereas the overall screening reference and
    field eligibility retain every row, including ``missing`` and ``invalid``.
    All excluded cells remain in ``source_rows`` with an explicit eligibility
    reason so the display cannot silently discard low-N fields or quality rows.
    """

    valid_types = tuple(str(value) for value in valid_type_order)
    quality_types = tuple(str(value) for value in quality_type_order)
    all_types = valid_types + quality_types
    if len(valid_types) != 5 or set(valid_types) != set(VALID_QUESTION_TYPES):
        raise AnalysisError(
            "Nature main figure requires exactly the five declared valid semantic types"
        )
    if set(quality_types) != set(QUALITY_QUESTION_TYPES):
        raise AnalysisError(
            "Nature main figure quality types must contain missing and invalid"
        )
    if len(set(all_types)) != len(all_types):
        raise AnalysisError("Nature main figure type order contains duplicates")
    if "mechanistic" not in valid_types:
        raise AnalysisError("Nature main figure requires a mechanistic semantic type")
    if isinstance(low_n_threshold, bool) or int(low_n_threshold) < 1:
        raise AnalysisError("Nature main figure low_n_threshold must be a positive integer")
    low_n_threshold = int(low_n_threshold)
    if not rows:
        raise AnalysisError("Nature main figure requires non-empty Agent1 rows")

    allowed_types = set(all_types)
    type_counts: dict[str, list[int]] = {
        question_type: [0, 0] for question_type in all_types
    }
    field_type_counts: dict[tuple[str, str], list[int]] = defaultdict(
        lambda: [0, 0]
    )
    field_names: set[str] = set()
    for index, row in enumerate(rows):
        question_type = str(row.get("question_type") or "")
        if question_type not in allowed_types:
            raise AnalysisError(
                f"Nature main figure row {index} has unsupported semantic type "
                f"{question_type!r}"
            )
        field = str(row.get("field") or "(missing)")
        opened = bool(row.get("open_selected"))
        type_counts[question_type][0] += 1
        type_counts[question_type][1] += int(opened)
        field_type_counts[(field, question_type)][0] += 1
        field_type_counts[(field, question_type)][1] += int(opened)
        field_names.add(field)

    full_total = len(rows)
    open_total = sum(int(bool(row.get("open_selected"))) for row in rows)
    if any(open_count > full_count for full_count, open_count in type_counts.values()):
        raise AnalysisError("Nature main figure has OPEN type counts above Full counts")
    if sum(value[0] for value in type_counts.values()) != full_total:
        raise AnalysisError("Nature main figure Full type counts are not conserved")
    if sum(value[1] for value in type_counts.values()) != open_total:
        raise AnalysisError("Nature main figure OPEN type counts are not conserved")

    full_valid_total = sum(type_counts[value][0] for value in valid_types)
    open_valid_total = sum(type_counts[value][1] for value in valid_types)
    if full_valid_total <= 0 or open_valid_total <= 0:
        raise AnalysisError(
            "Nature main figure requires non-zero Full and OPEN valid-type denominators"
        )
    quality_full_total = sum(type_counts[value][0] for value in quality_types)
    quality_open_total = sum(type_counts[value][1] for value in quality_types)
    if full_valid_total + quality_full_total != full_total:
        raise AnalysisError("Nature main figure Full valid/quality partition is not conserved")
    if open_valid_total + quality_open_total != open_total:
        raise AnalysisError("Nature main figure OPEN valid/quality partition is not conserved")
    overall_retention = 100.0 * open_total / full_total
    valid_overall_retention = 100.0 * open_valid_total / full_valid_total

    def percentage(numerator: int, denominator: int) -> float | None:
        return 100.0 * numerator / denominator if denominator else None

    type_metrics: dict[str, dict[str, Any]] = {}
    for question_type in all_types:
        full_count, open_count = type_counts[question_type]
        is_valid = question_type in set(valid_types)
        full_share = (
            percentage(full_count, full_valid_total) if is_valid else None
        )
        open_share = (
            percentage(open_count, open_valid_total) if is_valid else None
        )
        type_metrics[question_type] = {
            "question_type": question_type,
            "full_n": full_count,
            "open_n": open_count,
            "full_share": full_share,
            "open_share": open_share,
            "delta_pp": (
                float(open_share) - float(full_share)
                if full_share is not None and open_share is not None
                else None
            ),
            "retention": percentage(open_count, full_count),
            "full_all_share": percentage(full_count, full_total),
            "open_all_share": percentage(open_count, open_total),
            "type_eligibility": "valid_type" if is_valid else "excluded_quality_type",
        }
    if not math.isclose(
        sum(float(type_metrics[value]["full_share"]) for value in valid_types),
        100.0,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise AnalysisError("Nature main figure Full valid shares do not sum to 100%")
    if not math.isclose(
        sum(float(type_metrics[value]["open_share"]) for value in valid_types),
        100.0,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise AnalysisError("Nature main figure OPEN valid shares do not sum to 100%")

    field_metrics: dict[str, dict[str, Any]] = {}
    for field in sorted(field_names, key=lambda value: (value.casefold(), value)):
        full_field_total = sum(
            field_type_counts[(field, question_type)][0]
            for question_type in all_types
        )
        open_field_total = sum(
            field_type_counts[(field, question_type)][1]
            for question_type in all_types
        )
        full_field_valid = sum(
            field_type_counts[(field, question_type)][0]
            for question_type in valid_types
        )
        open_field_valid = sum(
            field_type_counts[(field, question_type)][1]
            for question_type in valid_types
        )
        if field == "(missing)":
            field_eligibility = "excluded_missing_openalex_field"
        elif open_field_total < low_n_threshold:
            field_eligibility = "excluded_low_open_n"
        elif full_field_valid <= 0 or open_field_valid <= 0:
            field_eligibility = "excluded_zero_valid_denominator"
        else:
            field_eligibility = "displayed"

        cells: dict[str, dict[str, Any]] = {}
        for question_type in all_types:
            full_count, open_count = field_type_counts[(field, question_type)]
            if open_count > full_count:
                raise AnalysisError(
                    f"Nature main figure OPEN count exceeds Full for "
                    f"{(field, question_type)!r}"
                )
            is_valid = question_type in set(valid_types)
            full_share = (
                percentage(full_count, full_field_valid) if is_valid else None
            )
            open_share = (
                percentage(open_count, open_field_valid) if is_valid else None
            )
            cells[question_type] = {
                "full_n": full_count,
                "open_n": open_count,
                "full_share": full_share,
                "open_share": open_share,
                "delta_pp": (
                    float(open_share) - float(full_share)
                    if full_share is not None and open_share is not None
                    else None
                ),
                "retention": percentage(open_count, full_count),
                "full_all_share": percentage(full_count, full_field_total),
                "open_all_share": percentage(open_count, open_field_total),
                "type_eligibility": (
                    "valid_type" if is_valid else "excluded_quality_type"
                ),
            }
        if field_eligibility == "displayed":
            if not math.isclose(
                sum(float(cells[value]["full_share"]) for value in valid_types),
                100.0,
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                raise AnalysisError(
                    f"Nature main figure Full shares do not sum to 100% for {field!r}"
                )
            if not math.isclose(
                sum(float(cells[value]["open_share"]) for value in valid_types),
                100.0,
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                raise AnalysisError(
                    f"Nature main figure OPEN shares do not sum to 100% for {field!r}"
                )
        field_metrics[field] = {
            "field": field,
            "full_n": full_field_total,
            "open_n": open_field_total,
            "full_valid_n": full_field_valid,
            "open_valid_n": open_field_valid,
            "field_eligibility": field_eligibility,
            "cells": cells,
        }

    if sum(value["full_n"] for value in field_metrics.values()) != full_total:
        raise AnalysisError("Nature main figure Full field counts are not conserved")
    if sum(value["open_n"] for value in field_metrics.values()) != open_total:
        raise AnalysisError("Nature main figure OPEN field counts are not conserved")
    for question_type in all_types:
        if (
            sum(
                field_metrics[field]["cells"][question_type]["full_n"]
                for field in field_metrics
            )
            != type_counts[question_type][0]
        ):
            raise AnalysisError(
                f"Nature main figure Full field/type cells do not conserve {question_type}"
            )
        if (
            sum(
                field_metrics[field]["cells"][question_type]["open_n"]
                for field in field_metrics
            )
            != type_counts[question_type][1]
        ):
            raise AnalysisError(
                f"Nature main figure OPEN field/type cells do not conserve {question_type}"
            )

    eligible_fields = sorted(
        (
            field
            for field, values in field_metrics.items()
            if values["field_eligibility"] == "displayed"
        ),
        key=lambda field: (
            -float(field_metrics[field]["cells"]["mechanistic"]["delta_pp"]),
            -int(field_metrics[field]["open_n"]),
            field.casefold(),
            field,
        ),
    )
    if not eligible_fields:
        raise AnalysisError(
            "Nature main figure panel c has no eligible OpenAlex field at "
            f"OPEN n>={low_n_threshold}"
        )
    excluded_fields = sorted(
        (field for field in field_metrics if field not in set(eligible_fields)),
        key=lambda field: (
            str(field_metrics[field]["field_eligibility"]),
            -int(field_metrics[field]["full_n"]),
            field.casefold(),
            field,
        ),
    )
    field_source_order = eligible_fields + excluded_fields
    eligible_order = {field: index for index, field in enumerate(eligible_fields)}

    source_rows: list[dict[str, Any]] = []
    for panel in ("a_composition", "b_retention"):
        for row_order, question_type in enumerate(all_types):
            metric = type_metrics[question_type]
            is_displayed = question_type in set(valid_types)
            source_rows.append(
                {
                    "panel": panel,
                    "row": question_type,
                    "key": question_type,
                    "row_order": row_order,
                    "plot_row_order": (
                        valid_types.index(question_type) if is_displayed else None
                    ),
                    "field": "",
                    "question_type": question_type,
                    "full_n": metric["full_n"],
                    "open_n": metric["open_n"],
                    "full_denominator_n": full_valid_total,
                    "open_denominator_n": open_valid_total,
                    "full_share": metric["full_share"],
                    "open_share": metric["open_share"],
                    "delta_pp": metric["delta_pp"],
                    "retention": metric["retention"],
                    "full_all_share": metric["full_all_share"],
                    "open_all_share": metric["open_all_share"],
                    "eligibility": "displayed" if is_displayed else "excluded_quality_type",
                    "field_eligibility": "not_applicable",
                    "type_eligibility": metric["type_eligibility"],
                    "displayed": is_displayed,
                    "low_n_threshold": low_n_threshold,
                    "overall_full_n": full_total,
                    "overall_open_n": open_total,
                    "overall_retention_pct": overall_retention,
                    "valid_overall_retention_pct": valid_overall_retention,
                    "full_valid_n": full_valid_total,
                    "open_valid_n": open_valid_total,
                    "full_label_shown": (
                        panel == "a_composition"
                        and is_displayed
                    ),
                    "open_label_shown": (
                        panel == "a_composition"
                        and is_displayed
                    ),
                    "full_label_text": (
                        f"{float(metric['full_share']):.1f}%"
                        if panel == "a_composition" and is_displayed
                        else ""
                    ),
                    "open_label_text": (
                        f"{float(metric['open_share']):.1f}%"
                        if panel == "a_composition" and is_displayed
                        else ""
                    ),
                    "annotation_shown": panel == "b_retention" and is_displayed,
                }
            )

    for source_order, field in enumerate(field_source_order):
        field_metric = field_metrics[field]
        field_eligibility = str(field_metric["field_eligibility"])
        for question_type in all_types:
            cell = field_metric["cells"][question_type]
            is_valid = question_type in set(valid_types)
            if field_eligibility == "displayed" and is_valid:
                eligibility = "displayed"
            elif field_eligibility == "displayed":
                eligibility = "excluded_quality_type"
            elif is_valid:
                eligibility = field_eligibility
            else:
                eligibility = f"{field_eligibility};excluded_quality_type"
            delta_pp = cell["delta_pp"]
            annotation_shown = bool(
                eligibility == "displayed"
                and delta_pp is not None
                and (
                    question_type == "mechanistic"
                    or abs(float(delta_pp))
                    >= NATURE_MAIN_PANEL_C_ANNOTATION_THRESHOLD_PP
                )
            )
            source_rows.append(
                {
                    "panel": "c_field_delta",
                    "row": field,
                    "key": f"{field}::{question_type}",
                    "row_order": source_order,
                    "plot_row_order": eligible_order.get(field),
                    "field": field,
                    "question_type": question_type,
                    "full_n": cell["full_n"],
                    "open_n": cell["open_n"],
                    "full_denominator_n": field_metric["full_valid_n"],
                    "open_denominator_n": field_metric["open_valid_n"],
                    "full_share": cell["full_share"],
                    "open_share": cell["open_share"],
                    "delta_pp": delta_pp,
                    "retention": cell["retention"],
                    "full_all_share": cell["full_all_share"],
                    "open_all_share": cell["open_all_share"],
                    "eligibility": eligibility,
                    "field_eligibility": field_eligibility,
                    "type_eligibility": cell["type_eligibility"],
                    "displayed": eligibility == "displayed",
                    "low_n_threshold": low_n_threshold,
                    "field_full_n": field_metric["full_n"],
                    "field_open_n": field_metric["open_n"],
                    "overall_full_n": full_total,
                    "overall_open_n": open_total,
                    "overall_retention_pct": overall_retention,
                    "valid_overall_retention_pct": valid_overall_retention,
                    "full_valid_n": full_valid_total,
                    "open_valid_n": open_valid_total,
                    "full_label_shown": False,
                    "open_label_shown": False,
                    "full_label_text": "",
                    "open_label_text": "",
                    "annotation_shown": annotation_shown,
                }
            )

    panel_a_rows = [row for row in source_rows if row["panel"] == "a_composition"]
    panel_b_rows = [row for row in source_rows if row["panel"] == "b_retention"]
    panel_c_rows = [row for row in source_rows if row["panel"] == "c_field_delta"]
    for panel_rows, panel_name in (
        (panel_a_rows, "a"),
        (panel_b_rows, "b"),
    ):
        if sum(int(row["full_n"]) for row in panel_rows) != full_total:
            raise AnalysisError(f"Nature main figure panel {panel_name} loses Full rows")
        if sum(int(row["open_n"]) for row in panel_rows) != open_total:
            raise AnalysisError(f"Nature main figure panel {panel_name} loses OPEN rows")
    if sum(int(row["full_n"]) for row in panel_c_rows) != full_total:
        raise AnalysisError("Nature main figure panel c loses Full rows")
    if sum(int(row["open_n"]) for row in panel_c_rows) != open_total:
        raise AnalysisError("Nature main figure panel c loses OPEN rows")

    low_n_fields = [
        field
        for field in excluded_fields
        if field_metrics[field]["field_eligibility"] == "excluded_low_open_n"
    ]
    missing_fields = [
        field
        for field in excluded_fields
        if field_metrics[field]["field_eligibility"]
        == "excluded_missing_openalex_field"
    ]
    zero_valid_fields = [
        field
        for field in excluded_fields
        if field_metrics[field]["field_eligibility"]
        == "excluded_zero_valid_denominator"
    ]
    mechanistic_deltas = [
        float(field_metrics[field]["cells"]["mechanistic"]["delta_pp"])
        for field in eligible_fields
    ]
    mechanistic_positive_delta_field_count = sum(
        value > 0.0 for value in mechanistic_deltas
    )
    metadata = {
        "family": "main_figure",
        "style_family": "nature_main_figure",
        "figure_conclusion": (
            "OPEN screening changes semantic composition overall and unevenly "
            "across OpenAlex fields"
        ),
        "canvas_width_mm": NATURE_MAIN_WIDTH_MM,
        "canvas_height_mm": NATURE_MAIN_HEIGHT_MM,
        "fixed_media_box": True,
        "full_total_all_types": full_total,
        "open_total_all_types": open_total,
        "overall_retention_pct": overall_retention,
        "valid_overall_retention_pct": valid_overall_retention,
        "full_valid_type_total": full_valid_total,
        "open_valid_type_total": open_valid_total,
        "quality_full_count": quality_full_total,
        "quality_open_count": quality_open_total,
        "quality_counts_by_type": {
            value: {"full_n": type_counts[value][0], "open_n": type_counts[value][1]}
            for value in quality_types
        },
        "quality_types_in_source_data": True,
        "quality_types_excluded_from_valid_composition": True,
        "field_eligibility_denominator": "OPEN count across all semantic types",
        "low_n_threshold": low_n_threshold,
        "source_field_count": len(field_metrics),
        "nonmissing_source_field_count": sum(field != "(missing)" for field in field_metrics),
        "eligible_field_count": len(eligible_fields),
        "eligible_fields": eligible_fields,
        "expected_production_eligible_field_count": NATURE_MAIN_EXPECTED_ELIGIBLE_FIELDS,
        "eligible_field_count_matches_expected_production": (
            len(eligible_fields) == NATURE_MAIN_EXPECTED_ELIGIBLE_FIELDS
        ),
        "excluded_field_count": len(excluded_fields),
        "excluded_low_n_field_count": len(low_n_fields),
        "excluded_low_n_fields": low_n_fields,
        "excluded_missing_field_count": len(missing_fields),
        "excluded_missing_fields": missing_fields,
        "excluded_zero_valid_field_count": len(zero_valid_fields),
        "excluded_zero_valid_fields": zero_valid_fields,
        "mechanistic_positive_delta_field_count": mechanistic_positive_delta_field_count,
        "mechanistic_delta_min_pp": min(mechanistic_deltas),
        "mechanistic_delta_max_pp": max(mechanistic_deltas),
        "field_sort": "descending mechanistic OPEN-minus-Full share (percentage points)",
        "panel_a_label_rule": "all five valid semantic types; one decimal place",
        "panel_a_label_decimals": 1,
        "panel_a_legend_visual_order": list(valid_types),
        "panel_b_title": "Retention by type",
        "panel_b_reference_label": f"All valid {valid_overall_retention:.1f}%",
        "panel_b_reference_label_position": "adjacent_to_reference_line",
        "panel_b_reference_label_x_offset_pct": 0.25,
        "panel_b_reference_label_axes_y": 0.975,
        "panel_b_reference_label_horizontal_alignment": "left",
        "panel_b_reference_label_vertical_alignment": "top",
        "panel_b_nonmechanistic_color": "#6F6F6F",
        "panel_b_mechanistic_color": "#DE7D82",
        "panel_b_xlim_pct": [0.0, 20.5],
        "panel_b_xticks_pct": [0, 5, 10, 15, 20],
        "panel_c_annotation_rule": (
            "mechanistic column or absolute delta at least "
            f"{NATURE_MAIN_PANEL_C_ANNOTATION_THRESHOLD_PP:g} percentage points"
        ),
        "panel_c_annotation_threshold_pp": NATURE_MAIN_PANEL_C_ANNOTATION_THRESHOLD_PP,
        "panel_c_color_norm_pp": [-NATURE_MAIN_COLOR_LIMIT_PP, NATURE_MAIN_COLOR_LIMIT_PP],
        "panel_c_colorbar_ticks_pp": [-30, -15, 0, 15, 30],
        "panel_c_title": (
            "Mechanistic share increased in all "
            f"{len(eligible_fields)} "
            f"{'field' if len(eligible_fields) == 1 else 'fields'}"
            if mechanistic_positive_delta_field_count == len(eligible_fields)
            else (
                "Mechanistic share increased in "
                f"{mechanistic_positive_delta_field_count} of "
                f"{len(eligible_fields)} "
                f"{'field' if len(eligible_fields) == 1 else 'fields'}"
            )
        ),
        "panel_n_xlim": [80, 10000],
        "panel_n_xticks": [100, 1000, 10000],
        "source_data_conservation_checked": True,
    }
    return {
        "valid_type_order": valid_types,
        "quality_type_order": quality_types,
        "type_metrics": type_metrics,
        "field_metrics": field_metrics,
        "eligible_fields": eligible_fields,
        "excluded_fields": excluded_fields,
        "source_rows": source_rows,
        "metadata": metadata,
    }


def plot_agent1_nature_main_screening_effect(
    rows: Sequence[Mapping[str, Any]],
    *,
    output_dir: Path,
    valid_type_order: Sequence[str],
    quality_type_order: Sequence[str],
    colors: Mapping[str, str],
    low_n_threshold: int = LOW_N_THRESHOLD,
    expected_eligible_field_count: int | None = NATURE_MAIN_EXPECTED_ELIGIBLE_FIELDS,
) -> dict[str, Any]:
    """Render the fixed-size, three-panel Nature main figure for Agent1."""

    data = build_nature_main_screening_data(
        rows,
        valid_type_order=valid_type_order,
        quality_type_order=quality_type_order,
        low_n_threshold=low_n_threshold,
    )
    valid_types = tuple(data["valid_type_order"])
    type_metrics = data["type_metrics"]
    field_metrics = data["field_metrics"]
    eligible_fields = list(data["eligible_fields"])
    metadata = dict(data["metadata"])
    if expected_eligible_field_count is not None:
        if (
            isinstance(expected_eligible_field_count, bool)
            or int(expected_eligible_field_count) < 1
        ):
            raise AnalysisError(
                "Nature main figure expected_eligible_field_count must be a positive integer or null"
            )
        expected_eligible_field_count = int(expected_eligible_field_count)
        if len(eligible_fields) != expected_eligible_field_count:
            raise AnalysisError(
                "Nature main figure eligible field count changed: "
                f"expected {expected_eligible_field_count}, observed {len(eligible_fields)} "
                f"at OPEN n>={metadata['low_n_threshold']}"
            )
        if (
            expected_eligible_field_count == NATURE_MAIN_EXPECTED_ELIGIBLE_FIELDS
            and int(metadata["mechanistic_positive_delta_field_count"])
            != len(eligible_fields)
        ):
            raise AnalysisError(
                "Nature main figure production invariant failed: mechanistic "
                "OPEN-minus-Full delta must be positive in every eligible field; "
                f"observed {metadata['mechanistic_positive_delta_field_count']}/"
                f"{len(eligible_fields)}"
            )
    metadata["expected_eligible_field_count"] = expected_eligible_field_count
    metadata["eligible_field_count_matches_expected"] = (
        expected_eligible_field_count is None
        or len(eligible_fields) == expected_eligible_field_count
    )

    width_inches = NATURE_MAIN_WIDTH_MM / 25.4
    height_inches = NATURE_MAIN_HEIGHT_MM / 25.4
    fig = plt.figure(figsize=(width_inches, height_inches), facecolor="white")
    ax_a = fig.add_axes((0.075, 0.69, 0.47, 0.245))
    ax_b = fig.add_axes((0.64, 0.69, 0.31, 0.245))
    ax_c = fig.add_axes((0.275, 0.105, 0.455, 0.485))
    ax_n = fig.add_axes((0.765, 0.105, 0.13, 0.485))
    cax = fig.add_axes((0.925, 0.105, 0.012, 0.485))

    # a, valid semantic composition before and after OPEN screening.
    full_shares = np.array(
        [float(type_metrics[value]["full_share"]) for value in valid_types]
    )
    open_shares = np.array(
        [float(type_metrics[value]["open_share"]) for value in valid_types]
    )
    category_colors = [colors[value] for value in valid_types]
    left = np.zeros(2, dtype=float)
    bar_y = np.array((0.75, 0.0))
    for index, question_type in enumerate(valid_types):
        values = np.array((full_shares[index], open_shares[index]))
        bars = ax_a.barh(
            bar_y,
            values,
            left=left,
            height=0.48,
            color=category_colors[index],
            edgecolor="white",
            linewidth=0.45,
            label=question_type.capitalize(),
        )
        for bar, value, start in zip(bars, values, left):
            ax_a.text(
                start + value / 2.0,
                bar.get_y() + bar.get_height() / 2.0,
                f"{value:.1f}%",
                ha="center",
                va="center",
                fontsize=5.5,
                color="#272727",
            )
        left += values
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(-0.45, 1.65)
    ax_a.set_yticks(
        bar_y,
        labels=(
            f"Full valid\n(n={metadata['full_valid_type_total']:,})",
            f"OPEN valid\n(n={metadata['open_valid_type_total']:,})",
        ),
    )
    ax_a.set_xticks((0, 50, 100))
    ax_a.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax_a.set_xlabel(
        "Composition among valid semantic types (%)", labelpad=2, fontsize=6.5
    )
    ax_a.set_title(
        "Semantic composition",
        loc="left",
        pad=3,
        fontsize=7.0,
        fontweight="bold",
    )
    legend_handles = [
        Patch(
            facecolor=colors[question_type],
            edgecolor="none",
            label=question_type.capitalize(),
        )
        for question_type in valid_types
    ]
    # Matplotlib fills a two-row, three-column legend column-major.  This
    # input order yields the declared semantic order when read row-wise.
    legend_column_major_order = (0, 3, 1, 4, 2)
    ax_a.legend(
        handles=[legend_handles[index] for index in legend_column_major_order],
        ncol=3,
        loc="upper left",
        bbox_to_anchor=(-0.005, 0.985),
        handlelength=0.9,
        handleheight=0.7,
        columnspacing=0.8,
        borderaxespad=0,
        fontsize=5.5,
    )
    ax_a.tick_params(axis="y", length=0)

    # b, type-specific screening retention with the all-row reference.
    retention = np.array(
        [float(type_metrics[value]["retention"]) for value in valid_types]
    )
    y = np.arange(len(valid_types), dtype=float)
    overall = float(metadata["valid_overall_retention_pct"])
    ax_b.hlines(y, 0, retention, color="#B8B8B8", linewidth=0.7, zorder=1)
    point_colors = [
        "#DE7D82" if value == "mechanistic" else "#6F6F6F"
        for value in valid_types
    ]
    ax_b.scatter(
        retention,
        y,
        s=20,
        c=point_colors,
        edgecolors="#272727",
        linewidths=0.35,
        zorder=3,
    )
    ax_b.axvline(overall, color="#272727", linestyle=(0, (3, 2)), linewidth=0.75)
    for yi, value in zip(y, retention):
        ax_b.text(
            value + 0.35,
            yi,
            f"{value:.1f}",
            ha="left",
            va="center",
            fontsize=5.5,
            color="#272727",
        )
    ax_b.text(
        overall + float(metadata["panel_b_reference_label_x_offset_pct"]),
        float(metadata["panel_b_reference_label_axes_y"]),
        f"All valid {overall:.1f}%",
        transform=ax_b.get_xaxis_transform(),
        ha=str(metadata["panel_b_reference_label_horizontal_alignment"]),
        va=str(metadata["panel_b_reference_label_vertical_alignment"]),
        fontsize=5.5,
        color="#272727",
    )
    ax_b.set_yticks(y, labels=[value.capitalize() for value in valid_types])
    ax_b.set_ylim(len(valid_types) - 0.5, -1.0)
    ax_b.set_xlim(0, 20.5)
    ax_b.set_xticks((0, 5, 10, 15, 20))
    ax_b.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax_b.set_xlabel("OPEN/Full retention (%)", labelpad=2, fontsize=6.5)
    ax_b.set_title(
        "Retention by type",
        loc="left",
        pad=3,
        fontsize=7.0,
        fontweight="bold",
    )
    ax_b.tick_params(axis="y", length=0)

    # c, field-level changes in within-field valid-type composition.
    matrix = np.array(
        [
            [
                float(field_metrics[field]["cells"][question_type]["delta_pp"])
                for question_type in valid_types
            ]
            for field in eligible_fields
        ],
        dtype=float,
    )
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "nature_screening_delta",
        ("#579FCA", "#FFFFFF", "#DE7D82"),
    )
    norm = mcolors.TwoSlopeNorm(
        vmin=-NATURE_MAIN_COLOR_LIMIT_PP,
        vcenter=0.0,
        vmax=NATURE_MAIN_COLOR_LIMIT_PP,
    )
    image = ax_c.imshow(
        matrix,
        cmap=cmap,
        norm=norm,
        aspect="auto",
        interpolation="nearest",
    )
    ax_c.set_xticks(
        np.arange(len(valid_types)),
        labels=[value.capitalize() for value in valid_types],
        rotation=22,
        ha="right",
    )
    ax_c.set_yticks(
        np.arange(len(eligible_fields)),
        labels=[FIELD_DISPLAY_LABELS.get(value, value) for value in eligible_fields],
    )
    ax_c.set_ylabel("OpenAlex field", fontsize=6.5)
    ax_c.set_title(
        str(metadata["panel_c_title"]),
        loc="left",
        pad=4,
        fontsize=7.0,
        fontweight="bold",
    )
    ax_c.tick_params(axis="x", length=0, labelsize=5.5)
    ax_c.tick_params(axis="y", length=0, labelsize=6.0)
    for spine in ax_c.spines.values():
        spine.set_visible(False)
    mechanistic_column = valid_types.index("mechanistic")
    ax_c.add_patch(
        Rectangle(
            (mechanistic_column - 0.5, -0.5),
            1.0,
            len(eligible_fields),
            fill=False,
            edgecolor="#272727",
            linewidth=0.55,
            clip_on=False,
        )
    )
    for (row_index, column_index), value in np.ndenumerate(matrix):
        if (
            column_index == mechanistic_column
            or abs(float(value)) >= NATURE_MAIN_PANEL_C_ANNOTATION_THRESHOLD_PP
        ):
            ax_c.text(
                column_index,
                row_index,
                f"{value:+.1f}",
                ha="center",
                va="center",
                fontsize=5.5,
                color="#272727",
            )

    open_field_counts = np.array(
        [int(field_metrics[field]["open_n"]) for field in eligible_fields],
        dtype=float,
    )
    ax_n.scatter(
        open_field_counts,
        np.arange(len(eligible_fields)),
        s=15,
        color="#4D4D4D",
        edgecolors="white",
        linewidths=0.35,
        zorder=3,
    )
    ax_n.set_xscale("log")
    ax_n.set_xlim(80, 10_000)
    ax_n.set_xticks((100, 1_000, 10_000))
    ax_n.set_ylim(len(eligible_fields) - 0.5, -0.5)
    ax_n.set_yticks([])
    ax_n.xaxis.set_major_formatter(FuncFormatter(_format_count))
    ax_n.minorticks_off()
    ax_n.set_xlabel("Count (log scale)", fontsize=6.5)
    ax_n.set_title(
        "OPEN n", loc="left", pad=4, fontsize=7.0, fontweight="bold"
    )
    ax_n.spines["left"].set_visible(False)
    ax_n.spines["top"].set_visible(False)
    ax_n.spines["right"].set_visible(False)
    colorbar = fig.colorbar(image, cax=cax)
    colorbar.set_ticks((-30, -15, 0, 15, 30))
    colorbar.set_label("Δ share (pp)", fontsize=6.5)
    colorbar.ax.tick_params(labelsize=5.5, width=0.5, length=2.0)
    colorbar.outline.set_linewidth(0.5)

    fig.text(0.018, 0.95, "a", fontsize=8.0, fontweight="bold", va="top")
    fig.text(0.59, 0.95, "b", fontsize=8.0, fontweight="bold", va="top")
    fig.text(0.075, 0.605, "c", fontsize=8.0, fontweight="bold", va="top")
    return _save_figure(
        fig,
        output_dir=output_dir,
        stem="agent1_nature_main_screening_effect",
        source_rows=data["source_rows"],
        metadata=metadata,
        preserve_canvas_size=True,
    )


def plot_question_type_overall(
    rows: Sequence[Mapping[str, Any]],
    *,
    output_dir: Path,
    type_order: Sequence[str],
) -> dict[str, Any]:
    counts: dict[str, list[int]] = {question_type: [0, 0] for question_type in type_order}
    for row in rows:
        question_type = str(row["question_type"])
        counts[question_type][0] += 1
        counts[question_type][1] += int(bool(row["open_selected"]))
    source_rows = [
        {
            "question_type": question_type,
            "full_count": counts[question_type][0],
            "open_count": counts[question_type][1],
            "open_retention_pct": (
                100.0 * counts[question_type][1] / counts[question_type][0]
                if counts[question_type][0]
                else None
            ),
        }
        for question_type in type_order
    ]

    fig, ax = plt.subplots(figsize=(5.8, 3.45))
    y = np.arange(len(type_order), dtype=float)
    height = 0.36
    full_values = np.array([counts[item][0] for item in type_order])
    open_values = np.array([counts[item][1] for item in type_order])
    ax.barh(
        y + height / 2,
        full_values,
        height=height,
        color=COHORT_COLORS["full"],
        edgecolor="#272727",
        linewidth=0.45,
        label="Full ranked",
    )
    ax.barh(
        y - height / 2,
        open_values,
        height=height,
        color=COHORT_COLORS["open"],
        edgecolor="#272727",
        linewidth=0.45,
        hatch="///",
        label="OPEN filtered",
    )
    ax.set_yticks(y, labels=list(type_order))
    ax.invert_yaxis()
    ax.set_xlabel("Canonical problems (count)")
    ax.set_ylabel("Question type")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.xaxis.set_major_formatter(FuncFormatter(_format_count))
    ax.legend(loc="lower right")
    maximum = max(float(full_values.max(initial=0)), 1.0)
    for yi, full_count, open_count in zip(y, full_values, open_values):
        ax.text(
            full_count + maximum * 0.012,
            yi + height / 2,
            f"{int(full_count):,}",
            va="center",
            ha="left",
            fontsize=MIN_FONT_SIZE,
        )
        ax.text(
            open_count + maximum * 0.012,
            yi - height / 2,
            f"{int(open_count):,}",
            va="center",
            ha="left",
            fontsize=MIN_FONT_SIZE,
        )
    ax.set_xlim(0, maximum * 1.18)
    fig.tight_layout(pad=0.8)
    return _save_figure(
        fig,
        output_dir=output_dir,
        stem="question_type_overall_distribution",
        source_rows=source_rows,
    )


def plot_field_type_stacked(
    field_cube: Sequence[Mapping[str, Any]],
    *,
    output_dir: Path,
    taxonomy: Mapping[str, Any],
    type_order: Sequence[str],
    colors: Mapping[str, str],
) -> dict[str, Any]:
    fields = _ordered_fields(field_cube, taxonomy)
    lookup = {
        (str(row["field"]), str(row["question_type"])): row for row in field_cube
    }
    source_rows: list[dict[str, Any]] = []
    shares: dict[str, np.ndarray] = {}
    cohort_totals: dict[str, dict[str, int]] = {"full": {}, "open": {}}
    for cohort in ("full", "open"):
        matrix = np.zeros((len(fields), len(type_order)), dtype=float)
        for i, field in enumerate(fields):
            values = np.array(
                [
                    int(lookup.get((field, question_type), {}).get(f"{cohort}_count") or 0)
                    for question_type in type_order
                ],
                dtype=float,
            )
            denominator = float(values.sum())
            cohort_totals[cohort][field] = int(denominator)
            if denominator:
                matrix[i, :] = values / denominator * 100.0
            for question_type, count, share in zip(type_order, values, matrix[i, :]):
                source_rows.append(
                    {
                        "cohort": cohort,
                        "field": field,
                        "question_type": question_type,
                        "count": int(count),
                        "field_total": int(denominator),
                        "within_field_pct": share if denominator else None,
                        "low_n_threshold": LOW_N_THRESHOLD,
                        "low_open_n": (
                            cohort == "open" and denominator < LOW_N_THRESHOLD
                        ),
                        "interpretation_note": (
                            "OPEN composition visually de-emphasized because N<20"
                            if cohort == "open" and denominator < LOW_N_THRESHOLD
                            else ""
                        ),
                    }
                )
        shares[cohort] = matrix

    for row in source_rows:
        field = str(row["field"])
        open_total = cohort_totals["open"][field]
        row["full_field_total"] = cohort_totals["full"][field]
        row["open_field_total"] = open_total
        row["low_open_n"] = open_total < LOW_N_THRESHOLD
        row["interpretation_note"] = (
            "OPEN composition visually de-emphasized because N<20"
            if open_total < LOW_N_THRESHOLD
            else ""
        )

    height = max(5.2, 0.25 * len(fields) + 1.35)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, height), sharey=True)
    y = np.arange(len(fields))
    for ax, cohort, title in zip(axes, ("full", "open"), ("Full ranked", "OPEN filtered")):
        left = np.zeros(len(fields), dtype=float)
        for column, question_type in enumerate(type_order):
            values = shares[cohort][:, column]
            bars = ax.barh(
                y,
                values,
                left=left,
                height=0.72,
                color=colors[question_type],
                edgecolor="white",
                linewidth=0.35,
                hatch=TYPE_HATCHES.get(question_type, ""),
                label=question_type,
            )
            for field, bar, value, start in zip(fields, bars, values, left):
                if cohort == "open" and cohort_totals["open"][field] < LOW_N_THRESHOLD:
                    bar.set_alpha(0.38)
                if value >= 14.0:
                    ax.text(
                        start + value / 2,
                        bar.get_y() + bar.get_height() / 2,
                        f"{value:.0f}%",
                        ha="center",
                        va="center",
                        fontsize=MIN_FONT_SIZE,
                        color="#272727",
                    )
            left += values
        ax.set_xlim(0, 100)
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.set_xlabel("Within-field composition (%)")
        ax.set_title(title, pad=4)
    field_labels = [
        (
            f"{field}  (F={cohort_totals['full'][field]:,}; "
            f"O={cohort_totals['open'][field]:,}"
            f"{'†' if cohort_totals['open'][field] < LOW_N_THRESHOLD else ''})"
        )
        for field in fields
    ]
    axes[0].set_yticks(y, labels=field_labels)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("OpenAlex field")
    handles = [
        Patch(
            facecolor=colors[item],
            edgecolor="#767676",
            linewidth=0.35,
            hatch=TYPE_HATCHES.get(item, ""),
            label=item,
        )
        for item in type_order
    ]
    fig.legend(
        handles=handles,
        ncol=min(4, len(handles)),
        loc="lower center",
        bbox_to_anchor=(0.5, -0.002),
    )
    fig.text(
        0.5,
        0.038,
        f"† OPEN N<{LOW_N_THRESHOLD}; percentages are retained but visually de-emphasized.",
        ha="center",
        va="bottom",
        fontsize=MIN_FONT_SIZE,
        color="#4D4D4D",
    )
    fig.tight_layout(rect=(0, 0.085, 1, 1), pad=0.8, w_pad=1.2)
    return _save_figure(
        fig,
        output_dir=output_dir,
        stem="question_type_by_field_stacked",
        source_rows=source_rows,
        metadata={
            "low_n_threshold": LOW_N_THRESHOLD,
            "low_n_encoding": "OPEN bars with N below threshold use alpha=0.38 and dagger labels",
        },
    )


def plot_subfield_type_heatmap(
    subfield_cube: Sequence[Mapping[str, Any]],
    *,
    output_dir: Path,
    valid_type_order: Sequence[str],
) -> dict[str, Any]:
    lookup = {
        (str(row["field"]), str(row["subfield"]), str(row["question_type"])): row
        for row in subfield_cube
    }
    totals: Counter[tuple[str, str]] = Counter()
    for row in subfield_cube:
        pair = (str(row["field"]), str(row["subfield"]))
        totals[pair] += int(row.get("full_count") or 0)
    field_totals: Counter[str] = Counter()
    for (field, _subfield), count in totals.items():
        field_totals[field] += count
    fields = sorted(
        field_totals,
        key=lambda value: (-field_totals[value], value.casefold(), value),
    )
    pairs = [
        pair
        for field in fields
        for pair in sorted(
            (candidate for candidate in totals if candidate[0] == field),
            key=lambda value: (-totals[value], value[1].casefold(), value[1]),
        )
    ]
    matrix = np.zeros((len(pairs), len(valid_type_order)), dtype=float)
    source_rows: list[dict[str, Any]] = []
    for i, (field, subfield) in enumerate(pairs):
        valid_counts = np.array(
            [
                int(
                    lookup.get((field, subfield, question_type), {}).get(
                        "full_count"
                    )
                    or 0
                )
                for question_type in valid_type_order
            ],
            dtype=float,
        )
        valid_total = float(valid_counts.sum())
        quality_total = totals[(field, subfield)] - int(valid_total)
        if valid_total:
            matrix[i, :] = valid_counts / valid_total * 100.0
        for question_type, count, share in zip(valid_type_order, valid_counts, matrix[i, :]):
            source_rows.append(
                {
                    "row_order": i,
                    "field": field,
                    "subfield": subfield,
                    "question_type": question_type,
                    "full_count": int(count),
                    "full_valid_type_count": int(valid_total),
                    "full_quality_type_count": quality_total,
                    "within_valid_types_pct": share if valid_total else None,
                    "open_count": int(
                        lookup.get((field, subfield, question_type), {}).get(
                            "open_count"
                        )
                        or 0
                    ),
                }
            )

    fig, ax = plt.subplots(figsize=(7.2, 10.0))
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "observatory_blues", ["#FFFFFF", "#B4DDF4", "#579FCA", "#245A80"]
    )
    image = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=100, aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(len(valid_type_order)), labels=list(valid_type_order), rotation=28, ha="right")
    field_centres: list[float] = []
    boundaries: list[float] = []
    cursor = 0
    for field in fields:
        count = sum(pair[0] == field for pair in pairs)
        field_centres.append(cursor + (count - 1) / 2)
        cursor += count
        boundaries.append(cursor - 0.5)
    ax.set_yticks(field_centres, labels=fields)
    for boundary in boundaries[:-1]:
        ax.axhline(boundary, color="white", linewidth=0.8)
    ax.set_xlabel("Question type")
    ax.set_ylabel(
        f"OpenAlex field (n={len(fields)}; field-subfield pairs={len(pairs)})"
    )
    ax.tick_params(axis="both", length=0)
    ax.set_frame_on(False)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.018)
    colorbar.set_label("Share among five valid types (%)", fontsize=7.5)
    colorbar.ax.tick_params(labelsize=MIN_FONT_SIZE, width=0.6, length=2.5)
    fig.tight_layout(pad=0.8)
    return _save_figure(
        fig,
        output_dir=output_dir,
        stem="question_type_by_subfield_heatmap",
        source_rows=source_rows,
    )


def plot_type_retention(
    rows: Sequence[Mapping[str, Any]],
    *,
    output_dir: Path,
    type_order: Sequence[str],
    colors: Mapping[str, str],
) -> dict[str, Any]:
    counts: dict[str, list[int]] = {question_type: [0, 0] for question_type in type_order}
    for row in rows:
        question_type = str(row["question_type"])
        counts[question_type][0] += 1
        counts[question_type][1] += int(bool(row["open_selected"]))
    total_full = sum(value[0] for value in counts.values())
    total_open = sum(value[1] for value in counts.values())
    overall = 100.0 * total_open / total_full
    values = np.array(
        [100.0 * counts[item][1] / counts[item][0] if counts[item][0] else np.nan for item in type_order]
    )
    source_rows = [
        {
            "question_type": question_type,
            "full_count": counts[question_type][0],
            "open_count": counts[question_type][1],
            "retention_pct": values[index],
            "overall_retention_pct": overall,
        }
        for index, question_type in enumerate(type_order)
    ]

    fig, ax = plt.subplots(figsize=(5.8, 3.25))
    y = np.arange(len(type_order))
    bars = ax.barh(
        y,
        np.nan_to_num(values, nan=0.0),
        color=[colors[item] for item in type_order],
        edgecolor="#272727",
        linewidth=0.45,
        hatch=[TYPE_HATCHES.get(item, "") for item in type_order],
    )
    ax.axvline(overall, color="#4D4D4D", linestyle="--", linewidth=0.9, label=f"Overall {overall:.1f}%")
    ax.set_yticks(y, labels=list(type_order))
    ax.invert_yaxis()
    ax.set_xlabel("OPEN filtered retention (%)")
    ax.set_ylabel("Question type")
    finite = values[np.isfinite(values)]
    upper = max(20.0, math.ceil((float(finite.max()) if finite.size else 0.0) * 1.25 / 5.0) * 5.0)
    ax.set_xlim(0, upper)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    for bar, value, question_type in zip(bars, values, type_order):
        if np.isfinite(value):
            ax.text(
                value + upper * 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}% ({counts[question_type][1]:,}/{counts[question_type][0]:,})",
                va="center",
                ha="left",
                fontsize=MIN_FONT_SIZE,
            )
    ax.legend(loc="lower right")
    fig.tight_layout(pad=0.8)
    return _save_figure(
        fig,
        output_dir=output_dir,
        stem="agent1_type_retention",
        source_rows=source_rows,
    )


def plot_field_type_retention(
    field_cube: Sequence[Mapping[str, Any]],
    *,
    output_dir: Path,
    taxonomy: Mapping[str, Any],
    type_order: Sequence[str],
) -> dict[str, Any]:
    fields = _ordered_fields(field_cube, taxonomy)
    lookup = {
        (str(row["field"]), str(row["question_type"])): row for row in field_cube
    }
    matrix = np.full((len(fields), len(type_order)), np.nan, dtype=float)
    source_rows: list[dict[str, Any]] = []
    for i, field in enumerate(fields):
        for j, question_type in enumerate(type_order):
            row = lookup.get((field, question_type), {})
            full_count = int(row.get("full_count") or 0)
            open_count = int(row.get("open_count") or 0)
            retention = 100.0 * open_count / full_count if full_count else None
            if retention is not None:
                matrix[i, j] = retention
            source_rows.append(
                {
                    "field": field,
                    "question_type": question_type,
                    "full_count": full_count,
                    "open_count": open_count,
                    "retention_pct": retention,
                }
            )

    finite = matrix[np.isfinite(matrix)]
    vmax = max(20.0, math.ceil((float(finite.max()) if finite.size else 0.0) / 5.0) * 5.0)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "retention_blues", ["#FFFFFF", "#B4DDF4", "#579FCA", "#245A80"]
    )
    cmap.set_bad("#F2F2F2")
    height = max(5.0, 0.245 * len(fields) + 1.25)
    fig, ax = plt.subplots(figsize=(7.2, height))
    image = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=vmax, aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(len(type_order)), labels=list(type_order), rotation=28, ha="right")
    ax.set_yticks(np.arange(len(fields)), labels=fields)
    ax.set_xlabel("Question type")
    ax.set_ylabel("OpenAlex field")
    ax.tick_params(axis="both", length=0)
    ax.set_frame_on(False)
    norm = mcolors.Normalize(vmin=0, vmax=vmax)
    for (i, j), value in np.ndenumerate(matrix):
        if np.isfinite(value):
            rgba = cmap(norm(value))
            luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            text_color = "white" if luminance < 0.52 else "#272727"
            label = f"{value:.0f}"
        else:
            text_color = "#767676"
            label = "—"
        ax.text(j, i, label, ha="center", va="center", fontsize=MIN_FONT_SIZE, color=text_color)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    colorbar.set_label("OPEN retention (%)", fontsize=7.5)
    colorbar.ax.tick_params(labelsize=MIN_FONT_SIZE, width=0.6, length=2.5)
    fig.tight_layout(pad=0.8)
    return _save_figure(
        fig,
        output_dir=output_dir,
        stem="field_by_question_type_retention",
        source_rows=source_rows,
    )


def _field_slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")
    return slug[:64] or "unnamed"


def plot_field_detail_heatmaps(
    hierarchy_cube: Sequence[Mapping[str, Any]],
    *,
    output_dir: Path,
    valid_type_order: Sequence[str],
) -> list[dict[str, Any]]:
    """Write one Full-composition/OPEN-retention detail figure per field."""

    lookup = {
        (str(row["field"]), str(row["subfield"]), str(row["question_type"])): row
        for row in hierarchy_cube
    }
    field_totals: Counter[str] = Counter()
    subfield_totals: Counter[tuple[str, str]] = Counter()
    subfield_open_totals: Counter[tuple[str, str]] = Counter()
    for row in hierarchy_cube:
        field = str(row["field"])
        subfield = str(row["subfield"])
        full_count = int(row.get("full_count") or 0)
        open_count = int(row.get("open_count") or 0)
        field_totals[field] += full_count
        subfield_totals[(field, subfield)] += full_count
        subfield_open_totals[(field, subfield)] += open_count
    fields = sorted(
        (field for field in field_totals if field != "(missing)"),
        key=lambda field: (-field_totals[field], field.casefold(), field),
    )
    artifacts: list[dict[str, Any]] = []
    field_count = len(fields)
    for field_index, field in enumerate(fields, start=1):
        subfields = sorted(
            (subfield for parent, subfield in subfield_totals if parent == field),
            key=lambda subfield: (
                -subfield_totals[(field, subfield)],
                subfield.casefold(),
                subfield,
            ),
        )
        composition = np.full(
            (len(subfields), len(valid_type_order)), np.nan, dtype=float
        )
        retention = np.full_like(composition, np.nan)
        source_rows: list[dict[str, Any]] = []
        for i, subfield in enumerate(subfields):
            valid_counts = np.array(
                [
                    int(
                        lookup.get((field, subfield, question_type), {}).get(
                            "full_count"
                        )
                        or 0
                    )
                    for question_type in valid_type_order
                ],
                dtype=float,
            )
            valid_total = int(valid_counts.sum())
            full_total = subfield_totals[(field, subfield)]
            open_total = subfield_open_totals[(field, subfield)]
            if valid_total:
                composition[i, :] = valid_counts / valid_total * 100.0
            for j, question_type in enumerate(valid_type_order):
                cell = lookup.get((field, subfield, question_type), {})
                full_count = int(cell.get("full_count") or 0)
                open_count = int(cell.get("open_count") or 0)
                cell_retention = (
                    100.0 * open_count / full_count if full_count else None
                )
                if cell_retention is not None:
                    retention[i, j] = cell_retention
                source_rows.append(
                    {
                        "field": field,
                        "field_index": field_index,
                        "field_count": field_count,
                        "subfield_order": i,
                        "subfield": subfield,
                        "question_type": question_type,
                        "full_count": full_count,
                        "open_count": open_count,
                        "full_subfield_total_all_types": full_total,
                        "open_subfield_total_all_types": open_total,
                        "full_subfield_valid_type_total": valid_total,
                        "full_composition_pct": (
                            composition[i, j] if valid_total else None
                        ),
                        "open_retention_pct": cell_retention,
                        "zero_full_cell_denominator": full_count == 0,
                        "low_open_n_threshold": LOW_N_THRESHOLD,
                        "low_open_n": open_total < LOW_N_THRESHOLD,
                    }
                )

        height = max(3.25, 0.34 * len(subfields) + 1.65)
        fig, axes = plt.subplots(1, 2, figsize=(7.2, height), sharey=True)
        composition_cmap = mcolors.LinearSegmentedColormap.from_list(
            f"composition_{field_index}",
            ["#FFFFFF", "#B4DDF4", "#579FCA", "#245A80"],
        )
        composition_cmap.set_bad("#F2F2F2")
        retention_cmap = mcolors.LinearSegmentedColormap.from_list(
            f"detail_retention_{field_index}",
            ["#FFFFFF", "#F4E4B0", "#DE7D82", "#8A3E45"],
        )
        retention_cmap.set_bad("#F2F2F2")
        images = (
            axes[0].imshow(
                composition,
                cmap=composition_cmap,
                vmin=0,
                vmax=100,
                aspect="auto",
                interpolation="nearest",
            ),
            axes[1].imshow(
                retention,
                cmap=retention_cmap,
                vmin=0,
                vmax=100,
                aspect="auto",
                interpolation="nearest",
            ),
        )
        row_labels = [
            (
                f"{subfield}  F={subfield_totals[(field, subfield)]:,} "
                f"O={subfield_open_totals[(field, subfield)]:,}"
                f"{'†' if subfield_open_totals[(field, subfield)] < LOW_N_THRESHOLD else ''}"
            )
            for subfield in subfields
        ]
        for ax, matrix, cmap, title in zip(
            axes,
            (composition, retention),
            (composition_cmap, retention_cmap),
            (
                "Full composition among five valid types (%)",
                "OPEN retention within each type (%)",
            ),
        ):
            ax.set_xticks(
                np.arange(len(valid_type_order)),
                labels=list(valid_type_order),
                rotation=30,
                ha="right",
            )
            ax.set_xlabel("Question type")
            ax.set_title(title, pad=4)
            ax.tick_params(axis="both", length=0)
            ax.set_frame_on(False)
            norm = mcolors.Normalize(vmin=0, vmax=100)
            for (i, j), value in np.ndenumerate(matrix):
                if np.isfinite(value):
                    rgba = cmap(norm(value))
                    luminance = (
                        0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                    )
                    color = "white" if luminance < 0.52 else "#272727"
                    label = f"{value:.0f}"
                else:
                    color = "#767676"
                    label = "—"
                ax.text(
                    j,
                    i,
                    label,
                    ha="center",
                    va="center",
                    fontsize=MIN_FONT_SIZE,
                    color=color,
                )
        axes[0].set_yticks(np.arange(len(subfields)), labels=row_labels)
        axes[0].set_ylabel("OpenAlex subfield; Full/OPEN N")
        axes[0].invert_yaxis()
        for ax, image, label in zip(
            axes,
            images,
            ("Composition (%)", "Retention (%)"),
        ):
            colorbar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.025)
            colorbar.set_label(label, fontsize=7.5)
            colorbar.ax.tick_params(
                labelsize=MIN_FONT_SIZE, width=0.6, length=2.5
            )
        fig.suptitle(field, y=0.995, fontsize=8.0)
        fig.text(
            0.5,
            0.012,
            (
                f"† subfield OPEN N<{LOW_N_THRESHOLD}. Empty Full cell denominators "
                "are shown as grey em dashes."
            ),
            ha="center",
            va="bottom",
            fontsize=MIN_FONT_SIZE,
            color="#4D4D4D",
        )
        fig.tight_layout(rect=(0, 0.04, 1, 0.975), pad=0.8, w_pad=1.0)
        stem = (
            f"field_details/field_{field_index:02d}_{_field_slug(field)}"
            "_subfield_type_detail"
        )
        artifacts.append(
            _save_figure(
                fig,
                output_dir=output_dir,
                stem=stem,
                source_rows=source_rows,
                metadata={
                    "family": "field_detail",
                    "field": field,
                    "field_index": field_index,
                    "field_count": field_count,
                    "subfield_count": len(subfields),
                    "low_n_threshold": LOW_N_THRESHOLD,
                },
            )
        )
    return artifacts


def _weighted_row_count(rows: Sequence[Mapping[str, Any]]) -> int:
    if rows and all(
        "count" in row and not any(key in row for key in ("item_id", "entity_key", "problem_name"))
        for row in rows
    ):
        return sum(int(row.get("count") or 0) for row in rows)
    return len(rows)


def _evidence_present(row: Mapping[str, Any], aliases: Sequence[str]) -> bool | None:
    for alias in aliases:
        if alias not in row:
            continue
        value = row.get(alias)
        if alias.endswith("_nonempty"):
            return _truthy(value, context=alias)
        return bool(str(value or "").strip())
    return None


def build_agent2_plot_tables(
    canonical: Sequence[Mapping[str, Any]],
    pending: Sequence[Mapping[str, Any]],
    duplicates: Sequence[Mapping[str, Any]],
    exclusions: Sequence[Mapping[str, Any]],
    *,
    type_order: Sequence[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Normalize Agent2 completion and evidence coverage at question-type grain."""

    completion: list[dict[str, Any]] = []
    evidence: list[dict[str, Any]] = []
    evidence_aliases: tuple[tuple[str, tuple[str, ...]], ...] = (
        (
            "search space",
            ("search_space_evidence_nonempty", "evidence_search_space_nonempty", "search_space_evidence"),
        ),
        (
            "objective function",
            (
                "objective_function_evidence_nonempty",
                "evidence_objective_function_nonempty",
                "objective_function_evidence",
            ),
        ),
        (
            "data / simulator",
            (
                "data_or_simulator_evidence_nonempty",
                "evidence_data_or_simulator_nonempty",
                "data_or_simulator_evidence",
            ),
        ),
        (
            "incumbent bottleneck",
            ("current_bottlenecks_nonempty", "evidence_current_bottlenecks_nonempty", "current_bottlenecks"),
        ),
    )

    canonical_by_type: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    pending_by_type: Counter[str] = Counter()
    for row in canonical:
        question_type = _text(row, ("type", "question_type", "semantic_type")) or "missing"
        canonical_by_type[question_type].append(row)
    for row in pending:
        question_type = _text(row, ("type", "question_type", "semantic_type")) or "missing"
        pending_by_type[question_type] += 1

    for question_type in type_order:
        completed = len(canonical_by_type[question_type])
        pending_count = pending_by_type[question_type]
        denominator = completed + pending_count
        completion.append(
            {
                "question_type": question_type,
                "input_count": denominator,
                "completed_count": completed,
                "pending_count": pending_count,
                "completion_pct": 100.0 * completed / denominator if denominator else None,
            }
        )
        for metric, aliases in evidence_aliases:
            observed = [_evidence_present(row, aliases) for row in canonical_by_type[question_type]]
            available = [value for value in observed if value is not None]
            filled = sum(bool(value) for value in available)
            evidence.append(
                {
                    "question_type": question_type,
                    "evidence_dimension": metric,
                    "completed_count": completed,
                    "measured_count": len(available),
                    "nonempty_count": filled,
                    "coverage_pct": 100.0 * filled / len(available) if available else None,
                }
            )

    completion.append(
        {
            "question_type": "__workflow_audit__",
            "input_count": sum(item["input_count"] for item in completion),
            "completed_count": _weighted_row_count(canonical),
            "pending_count": _weighted_row_count(pending),
            "duplicate_count": _weighted_row_count(duplicates),
            "exclusion_count": _weighted_row_count(exclusions),
            "completion_pct": (
                100.0 * len(canonical) / (len(canonical) + len(pending))
                if canonical or pending
                else None
            ),
        }
    )
    return completion, evidence


def plot_agent2_completion_by_type(
    completion_rows: Sequence[Mapping[str, Any]],
    *,
    output_dir: Path,
    type_order: Sequence[str],
    colors: Mapping[str, str],
) -> dict[str, Any]:
    lookup = {
        str(row["question_type"]): row
        for row in completion_rows
        if row.get("question_type") != "__workflow_audit__"
    }
    values = np.array(
        [
            float(lookup.get(question_type, {}).get("completion_pct"))
            if lookup.get(question_type, {}).get("completion_pct") is not None
            else np.nan
            for question_type in type_order
        ]
    )
    fig, ax = plt.subplots(figsize=(5.8, 3.25))
    y = np.arange(len(type_order))
    bars = ax.barh(
        y,
        np.nan_to_num(values, nan=0.0),
        color=[colors[item] for item in type_order],
        edgecolor="#272727",
        linewidth=0.45,
        hatch=[TYPE_HATCHES.get(item, "") for item in type_order],
    )
    ax.set_yticks(y, labels=list(type_order))
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_xlabel("Agent2 formal completion (%)")
    ax.set_ylabel("Question type")
    for bar, question_type, value in zip(bars, type_order, values):
        row = lookup.get(question_type, {})
        if np.isfinite(value):
            ax.text(
                min(value + 1.2, 98.0),
                bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}% ({int(row.get('completed_count') or 0):,}/{int(row.get('input_count') or 0):,})",
                va="center",
                ha="left" if value < 85 else "right",
                fontsize=MIN_FONT_SIZE,
            )
    fig.tight_layout(pad=0.8)
    return _save_figure(
        fig,
        output_dir=output_dir,
        stem="agent2_completion_by_type",
        source_rows=completion_rows,
    )


def plot_agent2_evidence_by_type(
    evidence_rows: Sequence[Mapping[str, Any]],
    *,
    output_dir: Path,
    type_order: Sequence[str],
) -> dict[str, Any]:
    dimensions = [
        "search space",
        "objective function",
        "data / simulator",
        "incumbent bottleneck",
    ]
    lookup = {
        (str(row["question_type"]), str(row["evidence_dimension"])): row
        for row in evidence_rows
    }
    matrix = np.full((len(type_order), len(dimensions)), np.nan, dtype=float)
    for i, question_type in enumerate(type_order):
        for j, dimension in enumerate(dimensions):
            value = lookup.get((question_type, dimension), {}).get("coverage_pct")
            if value is not None:
                matrix[i, j] = float(value)

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "evidence_blues", ["#FFFFFF", "#B4DDF4", "#579FCA", "#245A80"]
    )
    cmap.set_bad("#F2F2F2")
    fig, ax = plt.subplots(figsize=(6.6, 3.45))
    image = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=100, aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(len(dimensions)), labels=dimensions, rotation=24, ha="right")
    ax.set_yticks(np.arange(len(type_order)), labels=list(type_order))
    ax.set_xlabel("Core evidence dimension")
    ax.set_ylabel("Question type")
    ax.tick_params(axis="both", length=0)
    ax.set_frame_on(False)
    norm = mcolors.Normalize(vmin=0, vmax=100)
    for (i, j), value in np.ndenumerate(matrix):
        if np.isfinite(value):
            rgba = cmap(norm(value))
            luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            text_color = "white" if luminance < 0.52 else "#272727"
            row = lookup[(type_order[i], dimensions[j])]
            label = f"{value:.0f}%\n{int(row.get('nonempty_count') or 0)}/{int(row.get('measured_count') or 0)}"
        else:
            text_color = "#767676"
            label = "n/a"
        ax.text(j, i, label, ha="center", va="center", fontsize=MIN_FONT_SIZE, color=text_color)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
    colorbar.set_label("Non-empty evidence (%)", fontsize=7.5)
    colorbar.ax.tick_params(labelsize=MIN_FONT_SIZE, width=0.6, length=2.5)
    fig.tight_layout(pad=0.8)
    return _save_figure(
        fig,
        output_dir=output_dir,
        stem="agent2_evidence_coverage_by_type",
        source_rows=evidence_rows,
    )


def _blend_with_white(color: str, fraction: float) -> str:
    rgb = np.array(mcolors.to_rgb(color), dtype=float)
    blended = rgb * (1.0 - fraction) + np.ones(3) * fraction
    return mcolors.to_hex(blended)


HIERARCHY_DISPLAY_LABELS: dict[str, str] = {
    "Agricultural and Biological Sciences": "Agricultural sciences",
    "Arts and Humanities": "Arts & humanities",
    "Biochemistry, Genetics and Molecular Biology": "Biochemistry & genetics",
    "Business, Management and Accounting": "Business & management",
    "Earth and Planetary Sciences": "Earth sciences",
    "Economics, Econometrics and Finance": "Economics & finance",
    "Pharmacology, Toxicology and Pharmaceutics": "Pharmacology & toxicology",
    "Physics and Astronomy": "Physics & astronomy",
    "Public Health, Environmental and Occupational Health": "Public & occupational health",
    "Electrical and Electronic Engineering": "Electrical engineering",
    "Management, Monitoring, Policy and Law": "Environmental policy",
}


def _hierarchy_display_label(value: Any) -> str:
    raw = str(value)
    return HIERARCHY_DISPLAY_LABELS.get(raw, raw)


def _hierarchy_label_minimum_angle(label: str, level: str) -> float:
    # At final figure size the inner field ring provides about 0.026 inch of
    # arc per degree; the subfield ring provides about 0.035 inch.  These
    # conservative character-width estimates prevent tangential labels from
    # crossing neighbouring wedges.
    per_character = 1.50 if level == "field" else 0.75
    floor = 10.0 if level == "field" else 9.0
    return max(floor, per_character * len(label))


def _draw_sunburst(
    geometry: Sequence[Mapping[str, Any]],
    *,
    cohort: str,
    output_dir: Path,
    colors: Mapping[str, str],
    type_order: Sequence[str],
) -> dict[str, Any]:
    field_nodes = [row for row in geometry if row["level"] == "field"]
    field_index = {str(row["field"]): index for index, row in enumerate(field_nodes)}
    field_bases = ("#FAE6D7", "#B4DDF4", "#F4E4B0", "#F3C7BF")
    total = int(geometry[0]["count"])

    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    ax.set_aspect("equal")
    ax.set_xlim(-1.28, 1.28)
    ax.set_ylim(-1.28, 1.28)
    ax.axis("off")
    label_shown: dict[str, bool] = {}
    display_labels: dict[str, str] = {}
    for row in geometry:
        node_id = str(row["node_id"])
        display_labels[node_id] = _hierarchy_display_label(row["label"])
        count = int(row["count"])
        angle = float(row["angle_deg"])
        if count <= 0 or angle <= 0:
            label_shown[node_id] = False
            continue
        level = str(row["level"])
        field = str(row.get("field") or "")
        if level == "root":
            facecolor = "#F7F7F7"
        elif level == "field":
            facecolor = field_bases[field_index[field] % len(field_bases)]
        elif level == "subfield":
            base = field_bases[field_index[field] % len(field_bases)]
            facecolor = _blend_with_white(base, 0.42)
        else:
            facecolor = colors[str(row["question_type"])]
        inner = float(row["inner_radius"])
        outer = float(row["outer_radius"])
        wedge = Wedge(
            (0, 0),
            outer,
            90.0 - float(row["end_deg"]),
            90.0 - float(row["start_deg"]),
            width=outer - inner,
            facecolor=facecolor,
            edgecolor="white",
            linewidth=0.32,
        )
        ax.add_patch(wedge)
        label_shown[node_id] = False

    cohort_label = "Full ranked" if cohort == "full" else "OPEN filtered"
    ax.text(
        0,
        0,
        f"{cohort_label}\nN={total:,}",
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color="#272727",
    )
    label_shown[str(geometry[0]["node_id"])] = True

    for row in geometry:
        if int(row["count"]) <= 0:
            continue
        level = str(row["level"])
        selected = bool(row.get("label_selected"))
        angle_width = float(row["angle_deg"])
        display_label = display_labels[str(row["node_id"])]
        if level == "field":
            show = selected and angle_width >= _hierarchy_label_minimum_angle(
                display_label, level
            )
            radius = (float(row["inner_radius"]) + float(row["outer_radius"])) / 2
            fontsize = MIN_FONT_SIZE
        elif level == "subfield":
            show = selected and angle_width >= _hierarchy_label_minimum_angle(
                display_label, level
            )
            radius = (float(row["inner_radius"]) + float(row["outer_radius"])) / 2
            fontsize = MIN_FONT_SIZE
        else:
            continue
        if not show:
            continue
        cartesian_angle = 90.0 - (float(row["start_deg"]) + float(row["end_deg"])) / 2
        radians = math.radians(cartesian_angle)
        x = radius * math.cos(radians)
        y = radius * math.sin(radians)
        rotation = cartesian_angle - 90.0
        if rotation < -90.0:
            rotation += 180.0
        if rotation > 90.0:
            rotation -= 180.0
        ax.text(
            x,
            y,
            display_label,
            ha="center",
            va="center",
            rotation=rotation,
            rotation_mode="anchor",
            fontsize=fontsize,
            color="#272727",
            clip_on=False,
        )
        label_shown[str(row["node_id"])] = True

    handles = [
        Patch(
            facecolor=colors[item],
            edgecolor="#767676",
            linewidth=0.35,
            label=item,
        )
        for item in type_order
    ]
    ax.legend(
        handles=handles,
        ncol=min(4, len(handles)),
        loc="lower center",
        bbox_to_anchor=(0.5, -0.075),
    )
    ax.text(
        0,
        -1.13,
        "Wedge area proportional to canonical problems (count)",
        ha="center",
        va="center",
        fontsize=MIN_FONT_SIZE,
        color="#4D4D4D",
    )
    source_rows = [
        {
            **dict(row),
            "display_label": display_labels[str(row["node_id"])],
            "label_shown": label_shown.get(str(row["node_id"]), False),
        }
        for row in geometry
    ]
    fig.tight_layout(rect=(0, 0.055, 1, 1), pad=0.6)
    return _save_figure(
        fig,
        output_dir=output_dir,
        stem=f"openalex_hierarchy_agent1_{cohort}",
        source_rows=source_rows,
    )


def build_interactive_hierarchy_tree(
    hierarchy_cube: Sequence[Mapping[str, Any]],
    *,
    layout: HierarchyLayout,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build the complete, zero-cell-preserving hierarchy used by HTML."""

    lookup: dict[tuple[str, str, str], tuple[int, int]] = {}
    for row in hierarchy_cube:
        key = (str(row["field"]), str(row["subfield"]), str(row["question_type"]))
        if key in lookup:
            raise AnalysisError(f"duplicate complete hierarchy leaf: {key!r}")
        lookup[key] = (
            int(row.get("full_count") or 0),
            int(row.get("open_count") or 0),
        )
    source_rows: list[dict[str, Any]] = []
    node_order = 0
    root: dict[str, Any] = {
        "id": _node_id("interactive_root"),
        "parentId": "",
        "nodeOrder": node_order,
        "level": "root",
        "label": "All questions",
        "displayLabel": "All questions",
        "counts": {"full": 0, "open": 0},
        "children": [],
    }
    node_order += 1
    for field in layout.fields:
        field_node: dict[str, Any] = {
            "id": _node_id("interactive_field", field),
            "parentId": root["id"],
            "nodeOrder": node_order,
            "level": "field",
            "label": field,
            "displayLabel": _hierarchy_display_label(field),
            "counts": {"full": 0, "open": 0},
            "children": [],
        }
        node_order += 1
        for subfield in layout.subfields_by_field[field]:
            subfield_node: dict[str, Any] = {
                "id": _node_id("interactive_subfield", field, subfield),
                "parentId": field_node["id"],
                "nodeOrder": node_order,
                "level": "subfield",
                "label": subfield,
                "displayLabel": subfield,
                "field": field,
                "counts": {"full": 0, "open": 0},
                "children": [],
            }
            node_order += 1
            for question_type in layout.types:
                full_count, open_count = lookup.get(
                    (field, subfield, question_type), (0, 0)
                )
                type_node = {
                    "id": _node_id(
                        "interactive_type", field, subfield, question_type
                    ),
                    "parentId": subfield_node["id"],
                    "nodeOrder": node_order,
                    "level": "question_type",
                    "label": question_type,
                    "displayLabel": question_type,
                    "field": field,
                    "subfield": subfield,
                    "counts": {"full": full_count, "open": open_count},
                    "children": [],
                }
                node_order += 1
                subfield_node["children"].append(type_node)
                subfield_node["counts"]["full"] += full_count
                subfield_node["counts"]["open"] += open_count
                source_rows.append(
                    {
                        "cell_order": len(source_rows),
                        "field": field,
                        "subfield": subfield,
                        "question_type": question_type,
                        "full_count": full_count,
                        "open_count": open_count,
                        "type_node_id": type_node["id"],
                        "type_node_order": type_node["nodeOrder"],
                    }
                )
            field_node["children"].append(subfield_node)
            field_node["counts"]["full"] += subfield_node["counts"]["full"]
            field_node["counts"]["open"] += subfield_node["counts"]["open"]
        root["children"].append(field_node)
        root["counts"]["full"] += field_node["counts"]["full"]
        root["counts"]["open"] += field_node["counts"]["open"]
    return root, source_rows


def write_interactive_hierarchy_html(
    hierarchy_cube: Sequence[Mapping[str, Any]],
    *,
    layout: HierarchyLayout,
    output_dir: Path,
    colors: Mapping[str, str],
) -> dict[str, Any]:
    """Write a dependency-free, self-contained interactive full hierarchy."""

    tree, source_rows = build_interactive_hierarchy_tree(
        hierarchy_cube, layout=layout
    )
    payload = json.dumps(
        {
            "tree": tree,
            "typeColors": {key: colors[key] for key in layout.types},
            "typeOrder": list(layout.types),
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).replace("</", "<\\/")
    template = r'''<!doctype html>
<html lang="en" data-self-contained="true">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Complete OpenAlex semantic hierarchy</title>
<style>
:root{color-scheme:light;--ink:#272727;--muted:#666;--line:#d7d7d7;--blue:#579FCA;--red:#DE7D82}
*{box-sizing:border-box}body{margin:0;background:#fff;color:var(--ink);font:14px Arial,sans-serif}
main{max-width:1500px;margin:0 auto;padding:20px 24px 30px}h1{font-size:20px;margin:0 0 6px}p{margin:4px 0 12px;color:var(--muted)}
.toolbar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:12px 0}.toolbar button{font:13px Arial,sans-serif;background:#fff;border:1px solid #999;border-radius:3px;padding:6px 10px;cursor:pointer}.toolbar button.active{background:#272727;color:#fff}.toolbar button:focus{outline:2px solid var(--blue);outline-offset:2px}
#crumbs{font-weight:bold;min-height:20px;margin:5px 0 8px}.chart-wrap{border:1px solid var(--line);background:#fff;overflow-x:auto}svg{display:block;width:100%;min-width:900px;height:auto}.node{cursor:pointer}.node:hover{stroke:#272727;stroke-width:2}.label{pointer-events:none;fill:#272727;font:12px Arial,sans-serif}.axis{fill:#555;font:12px Arial,sans-serif}.legend{display:flex;flex-wrap:wrap;gap:12px;margin-top:10px}.swatch{display:inline-block;width:12px;height:12px;border:1px solid #777;margin-right:5px;vertical-align:-2px}
#tooltip{position:fixed;display:none;z-index:5;pointer-events:none;background:#fff;border:1px solid #777;padding:7px 9px;font:12px Arial,sans-serif;box-shadow:0 2px 8px #0002;max-width:330px}.qa{margin-top:12px;font:12px Arial,sans-serif;color:#555}
</style>
</head>
<body><main>
<h1>Complete OpenAlex hierarchy: field to subfield to semantic type</h1>
<p>Click a rectangle to zoom. Full and OPEN use one frozen node order; zero-count type cells remain in the embedded source data.</p>
<div class="toolbar" role="group" aria-label="Hierarchy controls">
<button id="full" class="active" type="button">Full ranked</button><button id="open" type="button">OPEN filtered</button><button id="reset" type="button">Reset hierarchy</button>
</div>
<div id="crumbs" aria-live="polite"></div><div class="chart-wrap"><svg id="chart" viewBox="0 0 1400 620" role="img" aria-label="Interactive OpenAlex icicle hierarchy"></svg></div>
<div id="legend" class="legend"></div><div class="qa" id="qa"></div></main><div id="tooltip"></div>
<script id="hierarchy-data" type="application/json">__DATA_JSON__</script>
<script>
"use strict";
const DATA=JSON.parse(document.getElementById("hierarchy-data").textContent);const NS="http://www.w3.org/2000/svg";const svg=document.getElementById("chart"),tip=document.getElementById("tooltip"),crumbs=document.getElementById("crumbs");let cohort="full",focus=DATA.tree;
const byId=new Map(),parents=new Map(),fieldIndex=new Map();let nodeCount=0,cellCount=0;function index(node,parent){byId.set(node.id,node);if(parent)parents.set(node.id,parent);if(node.level==="field")fieldIndex.set(node.label,fieldIndex.size);if(node.level==="question_type")cellCount++;nodeCount++;node.children.forEach(child=>index(child,node))}index(DATA.tree,null);
const fieldPalette=["#FAE6D7","#B4DDF4","#F4E4B0","#F3C7BF"];
function color(node){if(node.level==="root")return"#F2F2F2";if(node.level==="question_type")return DATA.typeColors[node.label]||"#B8B8B8";let cursor=node;while(cursor&&cursor.level!=="field")cursor=parents.get(cursor.id);const base=fieldPalette[(fieldIndex.get(cursor?cursor.label:"")||0)%fieldPalette.length];return node.level==="subfield"?base+"99":base}
function clear(){while(svg.firstChild)svg.removeChild(svg.firstChild)}function el(name,attrs){const value=document.createElementNS(NS,name);Object.entries(attrs||{}).forEach(([key,val])=>value.setAttribute(key,String(val)));return value}
function maxDepth(node){return node.children.length?1+Math.max(...node.children.map(maxDepth)):0}
function layout(node,x0,x1,depth,out){out.push({node,x0,x1,depth});let cursor=x0,denominator=node.counts[cohort]||0;node.children.forEach(child=>{const width=denominator?((child.counts[cohort]||0)/denominator)*(x1-x0):0;layout(child,cursor,cursor+width,depth+1,out);cursor+=width})}
function path(node){const parts=[];let cursor=node;while(cursor){parts.push(cursor.displayLabel);cursor=parents.get(cursor.id)}return parts.reverse().join(" / ")}
function draw(){clear();const width=1400,margin={left:94,right:18,top:18,bottom:38},depth=maxDepth(focus),rows=depth+1,rowH=(620-margin.top-margin.bottom)/rows,total=focus.counts[cohort]||0,nodes=[];layout(focus,margin.left,width-margin.right,0,nodes);
nodes.forEach(item=>{const w=Math.max(0,item.x1-item.x0),y=margin.top+item.depth*rowH;const rect=el("rect",{x:item.x0,y,width:w,height:rowH-2,fill:color(item.node),stroke:"#fff","stroke-width":1,class:"node",tabindex:0,"data-node-id":item.node.id});const title=el("title");title.textContent=`${path(item.node)} | ${cohort}: ${(item.node.counts[cohort]||0).toLocaleString()} (${total?((item.node.counts[cohort]||0)/total*100).toFixed(2):"0.00"}%)`;rect.appendChild(title);rect.addEventListener("click",()=>{if(item.node.children.length){focus=item.node;draw()}});rect.addEventListener("keydown",event=>{if((event.key==="Enter"||event.key===" ")&&item.node.children.length){focus=item.node;draw()}});rect.addEventListener("mousemove",event=>{tip.style.display="block";tip.style.left=(event.clientX+12)+"px";tip.style.top=(event.clientY+12)+"px";tip.textContent=title.textContent});rect.addEventListener("mouseleave",()=>tip.style.display="none");svg.appendChild(rect);if(w>68){const text=el("text",{x:item.x0+5,y:y+rowH/2+4,class:"label"});text.textContent=`${item.node.displayLabel} (${(item.node.counts[cohort]||0).toLocaleString()})`;svg.appendChild(text)}});
for(let i=0;i<rows;i++){const label=el("text",{x:8,y:margin.top+i*rowH+rowH/2+4,class:"axis"});label.textContent=["Root","Field","Subfield","Type"][Math.min(3,(focus.level==="root"?0:focus.level==="field"?1:focus.level==="subfield"?2:3)+i)]||"Type";svg.appendChild(label)}crumbs.textContent=`${cohort==="full"?"Full ranked":"OPEN filtered"}: ${path(focus)} | N=${total.toLocaleString()}`;document.getElementById("qa").textContent=`Complete hierarchy: ${nodeCount.toLocaleString()} nodes; ${cellCount.toLocaleString()} field-subfield-type cells; no external JavaScript or CSS dependencies.`}
document.getElementById("full").onclick=()=>{cohort="full";document.getElementById("full").classList.add("active");document.getElementById("open").classList.remove("active");draw()};document.getElementById("open").onclick=()=>{cohort="open";document.getElementById("open").classList.add("active");document.getElementById("full").classList.remove("active");draw()};document.getElementById("reset").onclick=()=>{focus=DATA.tree;draw()};
DATA.typeOrder.forEach(type=>{const item=document.createElement("span");item.innerHTML=`<span class="swatch" style="background:${DATA.typeColors[type]}"></span>${type}`;document.getElementById("legend").appendChild(item)});draw();
</script></body></html>'''
    html_text = template.replace("__DATA_JSON__", payload)
    output_dir.mkdir(parents=True, exist_ok=True)
    html_path = output_dir / "openalex_hierarchy_interactive.html"
    source_path = output_dir / "source_data" / "openalex_hierarchy_interactive.csv"
    write_csv(source_path, source_rows)
    atomic_write_text(html_path, html_text)
    field_subfield_pairs = sum(len(values) for values in layout.subfields_by_field.values())
    node_count = 1 + len(layout.fields) + field_subfield_pairs + len(source_rows)
    return {
        "name": "openalex_hierarchy_interactive",
        "kind": "interactive_html",
        "family": "complete_hierarchy",
        "files": {"html": str(html_path)},
        "source_data": str(source_path),
        "source_row_count": len(source_rows),
        "field_count": len(layout.fields),
        "field_subfield_pair_count": field_subfield_pairs,
        "type_cell_count": len(source_rows),
        "node_count": node_count,
        "self_contained": True,
        "external_dependency_count": 0,
    }


def generate_all_plots(
    tables: dict[str, list[dict[str, Any]]],
    output_dir: Path,
    taxonomy: dict[str, Any],
) -> list[dict[str, Any]]:
    """Generate all independent publication figures and source-data tables.

    Required input
    --------------
    ``tables["agent1_rows"]``
        Full-grain Agent1 rows with ``openalex_field``, ``openalex_subfield``,
        ``question_type`` and ``open_selected``.

    Optional Agent2 input
    ---------------------
    ``agent2_canonical``, ``agent2_pending``, ``agent2_duplicates`` and
    ``agent2_exclusions`` may be supplied directly.  The same keys are also
    accepted under ``tables["agent2"]``.  If canonical/pending data are absent,
    Agent2 figures are omitted instead of inventing a completed denominator.
    """

    if not isinstance(tables, Mapping):
        raise AnalysisError("tables must be a mapping")
    if not isinstance(taxonomy, Mapping):
        raise AnalysisError("taxonomy must be a mapping")
    output = Path(output_dir)
    valid_types, quality_types, colors = _type_contract(taxonomy)
    all_types = valid_types + quality_types

    agent1_value = _first_path(
        tables,
        (
            ("agent1_rows",),
            ("agent1", "agent1_rows"),
            ("agent1", "rows", "full"),
            ("rows", "full"),
        ),
    )
    if agent1_value is None:
        raise AnalysisError(
            "generate_all_plots requires agent1_rows; one-dimensional summaries cannot reconstruct hierarchy cross-tabs"
        )
    agent1_raw = _required_rows(agent1_value, name="agent1_rows")
    agent1_rows = _normalise_agent1_rows(agent1_raw, taxonomy=taxonomy)
    subfield_assignment = _derive_subfield_assignment(agent1_rows, taxonomy)
    hierarchy_cube = _aggregate_cube(
        agent1_rows, subfield_assignment=subfield_assignment
    )
    field_cube = _aggregate_field_cube(agent1_rows)
    subfield_cube = _aggregate_subfield_cube(agent1_rows)
    layout = build_hierarchy_layout(
        hierarchy_cube,
        type_order=all_types,
        taxonomy=taxonomy,
        subfield_assignment=subfield_assignment,
    )

    artifacts: list[dict[str, Any]] = []
    artifacts.append(
        plot_agent1_nature_main_screening_effect(
            agent1_rows,
            output_dir=output,
            valid_type_order=valid_types,
            quality_type_order=quality_types,
            colors=colors,
            low_n_threshold=taxonomy.get(
                "nature_main_low_n_threshold", LOW_N_THRESHOLD
            ),
            expected_eligible_field_count=taxonomy.get(
                "nature_main_expected_eligible_fields",
                NATURE_MAIN_EXPECTED_ELIGIBLE_FIELDS,
            ),
        )
    )
    composition_candidate_data = build_valid_composition_candidate_data(
        agent1_rows,
        valid_type_order=valid_types,
        quality_type_order=quality_types,
        colors=colors,
    )
    artifacts.append(
        plot_overall_composition_bar_candidate(
            composition_candidate_data,
            output_dir=output,
        )
    )
    artifacts.append(
        plot_overall_composition_donut_candidate(
            composition_candidate_data,
            output_dir=output,
        )
    )
    artifacts.append(
        plot_overall_composition_treemap_candidate(
            composition_candidate_data,
            output_dir=output,
        )
    )
    artifacts.append(
        plot_question_type_overall(
            agent1_rows, output_dir=output, type_order=all_types
        )
    )
    artifacts.append(
        plot_field_type_stacked(
            field_cube,
            output_dir=output,
            taxonomy=taxonomy,
            type_order=all_types,
            colors=colors,
        )
    )
    artifacts.append(
        plot_subfield_type_heatmap(
            subfield_cube,
            output_dir=output,
            valid_type_order=valid_types,
        )
    )
    artifacts.append(
        plot_type_retention(
            agent1_rows,
            output_dir=output,
            type_order=all_types,
            colors=colors,
        )
    )
    artifacts.append(
        plot_field_type_retention(
            field_cube,
            output_dir=output,
            taxonomy=taxonomy,
            type_order=all_types,
        )
    )
    full_geometry = build_sunburst_geometry(
        hierarchy_cube, cohort="full", layout=layout
    )
    open_geometry = build_sunburst_geometry(
        hierarchy_cube, cohort="open", layout=layout
    )
    artifacts.append(
        _draw_sunburst(
            full_geometry,
            cohort="full",
            output_dir=output,
            colors=colors,
            type_order=all_types,
        )
    )
    pruned = build_pruned_hierarchy(
        hierarchy_cube,
        type_order=all_types,
        max_fields=12,
        max_subfields=3,
    )
    artifacts.append(
        plot_pruned_hierarchy_icicle(
            pruned,
            output_dir=output,
            colors=colors,
        )
    )
    artifacts.extend(
        plot_field_detail_heatmaps(
            hierarchy_cube,
            output_dir=output,
            valid_type_order=valid_types,
        )
    )
    artifacts.append(
        write_interactive_hierarchy_html(
            hierarchy_cube,
            layout=layout,
            output_dir=output,
            colors=colors,
        )
    )
    artifacts.append(
        _draw_sunburst(
            open_geometry,
            cohort="open",
            output_dir=output,
            colors=colors,
            type_order=all_types,
        )
    )

    canonical_value = _first_path(
        tables,
        (("agent2_canonical",), ("agent2", "canonical"), ("canonical",)),
    )
    pending_value = _first_path(
        tables,
        (("agent2_pending",), ("agent2", "pending"), ("pending",)),
    )
    if canonical_value is not None or pending_value is not None:
        canonical = _optional_rows(canonical_value, name="agent2_canonical")
        pending = _optional_rows(pending_value, name="agent2_pending")
        duplicates = _optional_rows(
            _first_path(tables, (("agent2_duplicates",), ("agent2", "duplicates"))),
            name="agent2_duplicates",
        )
        exclusions = _optional_rows(
            _first_path(tables, (("agent2_exclusions",), ("agent2", "exclusions"))),
            name="agent2_exclusions",
        )
        completion_rows, evidence_rows = build_agent2_plot_tables(
            canonical,
            pending,
            duplicates,
            exclusions,
            type_order=all_types,
        )
        artifacts.append(
            plot_agent2_completion_by_type(
                completion_rows,
                output_dir=output,
                type_order=all_types,
                colors=colors,
            )
        )
        artifacts.append(
            plot_agent2_evidence_by_type(
                evidence_rows,
                output_dir=output,
                type_order=all_types,
            )
        )
    return artifacts


__all__ = [
    "COMPOSITION_CANDIDATE_HEIGHT_MM",
    "COMPOSITION_CANDIDATE_MIN_FONT_PT",
    "COMPOSITION_CANDIDATE_WIDTH_MM",
    "COMPOSITION_TREEMAP_HEIGHT",
    "COMPOSITION_TREEMAP_WIDTH",
    "HierarchyLayout",
    "LOW_N_THRESHOLD",
    "NATURE_MAIN_EXPECTED_ELIGIBLE_FIELDS",
    "NATURE_MAIN_COLOR_LIMIT_PP",
    "NATURE_MAIN_HEIGHT_MM",
    "NATURE_MAIN_PANEL_C_ANNOTATION_THRESHOLD_PP",
    "NATURE_MAIN_WIDTH_MM",
    "PNG_DPI",
    "apply_nature_style",
    "build_agent2_plot_tables",
    "build_hierarchy_layout",
    "build_icicle_geometry",
    "build_interactive_hierarchy_tree",
    "build_nature_main_screening_data",
    "build_pruned_hierarchy",
    "build_sunburst_geometry",
    "build_valid_composition_candidate_data",
    "generate_all_plots",
    "plot_agent1_nature_main_screening_effect",
    "plot_agent2_completion_by_type",
    "plot_agent2_evidence_by_type",
    "plot_field_detail_heatmaps",
    "plot_field_type_retention",
    "plot_field_type_stacked",
    "plot_overall_composition_bar_candidate",
    "plot_overall_composition_donut_candidate",
    "plot_overall_composition_treemap_candidate",
    "plot_pruned_hierarchy_icicle",
    "plot_question_type_overall",
    "plot_subfield_type_heatmap",
    "plot_type_retention",
    "write_interactive_hierarchy_html",
]
