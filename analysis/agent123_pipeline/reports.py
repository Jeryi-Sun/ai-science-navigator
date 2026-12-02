"""Markdown reports for the semantic-type snapshot."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .common import (
    ALL_QUESTION_TYPES,
    QUALITY_QUESTION_TYPES,
    VALID_QUESTION_TYPES,
    AnalysisError,
    atomic_write_text,
)


NATURE_MAIN_FIGURE_STEM = "agent1_nature_main_screening_effect"


AGENT1_OVERALL_COMPOSITION_CANDIDATES = (
    (
        "agent1_overall_composition_bar_candidate",
        "Bar candidate",
        "Counts and proportions for five question types on a common baseline.",
    ),
    (
        "agent1_overall_composition_donut_candidate",
        "Donut candidate",
        "The ring displays the five categories and their shares.",
    ),
    (
        "agent1_overall_composition_treemap_candidate",
        "Treemap candidate",
        "Rectangle area represents the share of each category.",
    ),
)


REPORT_READING_ORDER = (
    ("00_executive_summary.md", "Summary"),
    ("01_agent1_question_types.md", "Discovery question types"),
    ("02_agent2_evidence_by_type.md", "Evidence coverage"),
    ("03_agent3_outcomes_by_type.md", "Readiness ratings"),
    ("04_openalex_hierarchy_and_selection.md", "OpenAlex hierarchy"),
    ("05_methodology_and_label_quality.md", "Methods and quality"),
    ("06_figure_and_html_index.md", "Figure and HTML index"),
    ("07_agent1_overall_composition_candidates.md", "Alternative composition plots"),
)


def _fmt_int(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "—"


def _fmt_pct(value: Any, digits: int = 2) -> str:
    if value is None or value == "":
        return "—"
    try:
        return f"{float(value):.{digits}f}%"
    except (TypeError, ValueError):
        return "—"


def _md_table(
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[tuple[str, str]],
    limit: int | None = None,
) -> str:
    def cell(value: Any) -> str:
        return str(value).replace("|", "\\|").replace("\n", "<br>")

    visible = list(rows[:limit] if limit is not None else rows)
    header = "| " + " | ".join(label for _, label in columns) + " |"
    separator = "|" + "|".join("---" for _ in columns) + "|"
    body = [
        "| " + " | ".join(cell(row.get(key, "—")) for key, _ in columns) + " |"
        for row in visible
    ]
    return "\n".join([header, separator, *body])


def _table(tables: Mapping[str, Any], name: str) -> list[dict[str, Any]]:
    value = tables.get(name, [])
    return [dict(row) for row in value] if isinstance(value, list) else []


def _row_by(rows: Iterable[Mapping[str, Any]], key: str, value: Any) -> dict[str, Any]:
    return next((dict(row) for row in rows if row.get(key) == value), {})


def _figure(output_dir: Path, stem: str, alt: str) -> str:
    png = output_dir.parent / "figures" / f"{stem}.png"
    if not png.is_file():
        return ""
    return f"![{alt}](../figures/{png.name})"


def _write(path: Path, title: str, sections: Sequence[str]) -> None:
    body = [f"# {title}", *[section.strip() for section in sections if section.strip()]]
    atomic_write_text(path, "\n\n".join(body).rstrip() + "\n")


def _path_key(value: Any) -> str:
    return Path(str(value or "")).as_posix()


def _report_href(report_dir: Path, value: Any) -> str:
    """Build a report-relative link from a snapshot-relative artifact path."""

    text = str(value or "").strip()
    if not text:
        return ""
    path = Path(text)
    if path.is_absolute():
        try:
            path = path.resolve().relative_to(report_dir.parent.resolve())
        except ValueError as exc:
            raise AnalysisError(
                f"report artifact link is outside snapshot: {path}"
            ) from exc
    parts = path.parts
    if parts and parts[0] == "reports":
        return Path(*parts[1:]).as_posix()
    return "../" + path.as_posix().lstrip("./")


def _figure_inventory(
    *,
    figure_artifacts: Sequence[Mapping[str, Any]],
    figure_files: Sequence[str | Path],
) -> list[dict[str, Any]]:
    """Flatten semantic plot metadata and expose every generated file."""

    rows: list[dict[str, Any]] = []
    claimed: set[str] = set()
    for index, supplied in enumerate(figure_artifacts):
        if not isinstance(supplied, Mapping):
            raise AnalysisError(f"figure_artifacts[{index}] must be an object")
        files = supplied.get("files")
        if not isinstance(files, Mapping):
            raise AnalysisError(
                f"figure artifact {supplied.get('name', index)} has invalid files"
            )
        file_entries: list[tuple[str, str]] = []
        for file_format, path in sorted(files.items(), key=lambda item: str(item[0])):
            path_text = str(path or "").strip()
            if not path_text:
                continue
            file_entries.append((str(file_format), path_text))
            claimed.add(_path_key(path_text))
        source_data = str(supplied.get("source_data") or "").strip()
        if source_data:
            claimed.add(_path_key(source_data))
        rows.append(
            {
                "name": str(supplied.get("name") or f"artifact_{index + 1}"),
                "kind": str(supplied.get("kind") or "figure_artifact"),
                "family": str(supplied.get("family") or ""),
                "field": str(supplied.get("field") or ""),
                "field_index": supplied.get("field_index"),
                "field_count": supplied.get("field_count"),
                "file_entries": file_entries,
                "source_data": source_data,
                "source_row_count": supplied.get("source_row_count"),
                "metadata_status": "declared",
            }
        )

    for value in sorted({_path_key(path) for path in figure_files if str(path).strip()}):
        if value in claimed:
            continue
        suffix = Path(value).suffix.casefold().lstrip(".") or "file"
        rows.append(
            {
                "name": value,
                "kind": "unclaimed_html" if suffix == "html" else "unclaimed_file",
                "family": "recursive_inventory",
                "field": "",
                "field_index": None,
                "field_count": None,
                "file_entries": [(suffix, value)],
                "source_data": "",
                "source_row_count": None,
                "metadata_status": "recursive_only",
            }
        )
    return (
        [row for row in rows if row.get("family") == "main_figure"]
        + [row for row in rows if row.get("family") != "main_figure"]
    )


def _figure_inventory_markdown(
    rows: Sequence[Mapping[str, Any]], report_dir: Path
) -> str:
    display: list[dict[str, Any]] = []
    for row in rows:
        links = []
        for file_format, path in row.get("file_entries", []):
            links.append(
                f"[{str(file_format).upper()}]({_report_href(report_dir, path)})"
            )
        source_data = str(row.get("source_data") or "")
        source_link = (
            f"[Source data]({_report_href(report_dir, source_data)})"
            if source_data
            else "—"
        )
        display.append(
            {
                "name": row.get("name", "—"),
                "kind": row.get("kind", "—"),
                "family": row.get("family") or "—",
                "field": row.get("field") or "—",
                "outputs": " · ".join(links) or "—",
                "source_data": source_link,
                "source_rows": _fmt_int(row.get("source_row_count")),
                "status": row.get("metadata_status", "—"),
            }
        )
    return _md_table(
        display,
        (
            ("name", "Artifact"),
            ("kind", "Kind"),
            ("family", "Family"),
            ("field", "Field"),
            ("outputs", "Outputs"),
            ("source_data", "Source data"),
            ("source_rows", "Source rows"),
            ("status", "Inventory status"),
        ),
    )


def _candidate_figure_sections(
    rows: Sequence[Mapping[str, Any]], report_dir: Path
) -> list[str]:
    """Render the three unpromoted Agent1 composition candidates in fixed order."""

    candidates = {
        str(row.get("name")): row
        for row in rows
        if row.get("family") == "main_figure_candidate"
    }
    sections: list[str] = []
    for index, (stem, label, rationale) in enumerate(
        AGENT1_OVERALL_COMPOSITION_CANDIDATES,
        start=1,
    ):
        row = candidates.get(stem)
        if row is None:
            sections.append(
                f"## {index}. {label}\n\n"
                f"**Alternative visualization.** No entry for `{stem}` in this snapshot."
            )
            continue

        files = {
            str(file_format).casefold(): path
            for file_format, path in row.get("file_entries", [])
        }
        png = files.get("png")
        preview = (
            f"![{label}]({_report_href(report_dir, png)})"
            if png
            else "PNG preview unavailable."
        )
        links = [
            f"[{file_format.upper()}]({_report_href(report_dir, files[file_format])})"
            for file_format in ("pdf", "svg")
            if files.get(file_format)
        ]
        source_data = str(row.get("source_data") or "")
        if source_data:
            links.append(
                f"[Source data]({_report_href(report_dir, source_data)})"
            )
        linked_outputs = " · ".join(links) or "No PDF, SVG or source-data links are available."
        sections.append(
            f"## {index}. {label}\n\n"
            f"**Alternative visualization.** {rationale}\n\n"
            f"{preview}\n\n{linked_outputs}"
        )
    return sections


def _figure_index_html(
    *,
    snapshot_id: str,
    as_of: str,
    rows: Sequence[Mapping[str, Any]],
    report_dir: Path,
) -> str:
    navigation = "".join(
        f'<li><a href="{escape(filename, quote=True)}">{escape(label)}</a></li>'
        for filename, label in REPORT_READING_ORDER
    )
    cards: list[str] = []
    for row in rows:
        file_entries = list(row.get("file_entries", []))
        preview = next(
            (path for file_format, path in file_entries if str(file_format).casefold() == "png"),
            "",
        )
        links = " ".join(
            '<a class="chip" href="{}">{}</a>'.format(
                escape(_report_href(report_dir, path), quote=True),
                escape(str(file_format).upper()),
            )
            for file_format, path in file_entries
        )
        source_data = str(row.get("source_data") or "")
        if source_data:
            links += ' <a class="chip source" href="{}">Source data</a>'.format(
                escape(_report_href(report_dir, source_data), quote=True)
            )
        preview_html = (
            '<a href="{href}"><img loading="lazy" src="{href}" alt="{alt}"></a>'.format(
                href=escape(_report_href(report_dir, preview), quote=True),
                alt=escape(str(row.get("name") or "figure"), quote=True),
            )
            if preview
            else ""
        )
        descriptors = " · ".join(
            value
            for value in (
                str(row.get("kind") or ""),
                str(row.get("family") or ""),
                str(row.get("field") or ""),
            )
            if value
        )
        if row.get("family") == "main_figure_candidate":
            descriptors += " · Alternative visualization"
        cards.append(
            '<article class="card">{preview}<div class="body"><h2>{name}</h2>'
            '<p class="meta">{meta}</p><p>{links}</p></div></article>'.format(
                preview=preview_html,
                name=escape(str(row.get("name") or "artifact")),
                meta=escape(descriptors or "figure artifact"),
                links=links or "No linked file",
            )
        )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escape(snapshot_id)} — Figure index</title>
  <style>
    :root {{ color-scheme: light; --ink:#17202a; --muted:#5f6b76; --line:#d8dee5; --blue:#579FCA; --paper:#fff; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; font-family:Arial,sans-serif; color:var(--ink); background:#f6f8fa; }}
    main {{ width:min(1180px,94vw); margin:32px auto 64px; }}
    header {{ padding:24px; background:var(--paper); border:1px solid var(--line); border-radius:12px; }}
    h1 {{ margin:0 0 8px; font-size:26px; }}
    h2 {{ font-size:16px; overflow-wrap:anywhere; }}
    .meta {{ color:var(--muted); font-size:13px; }}
    nav ul {{ display:flex; flex-wrap:wrap; gap:8px 18px; padding-left:18px; }}
    a {{ color:#235f86; }}
    .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:16px; margin-top:20px; }}
    .card {{ background:var(--paper); border:1px solid var(--line); border-radius:10px; overflow:hidden; }}
    .card img {{ display:block; width:100%; height:220px; object-fit:contain; background:#fff; border-bottom:1px solid var(--line); }}
    .body {{ padding:14px 16px; }}
    .chip {{ display:inline-block; margin:2px 5px 2px 0; padding:4px 8px; border:1px solid var(--blue); border-radius:999px; font-size:12px; text-decoration:none; }}
    .source {{ border-color:#777; }}
  </style>
</head>
<body><main>
  <header><h1>Agent1–Agent3 Figure and HTML index</h1>
    <p>Snapshot <code>{escape(snapshot_id)}</code> · {escape(as_of)} · {len(rows)} artifacts</p>
    <nav aria-label="Reading order"><ul>{navigation}</ul></nav>
  </header>
  <section class="grid">{''.join(cards)}</section>
</main></body></html>
"""


def generate_reports(
    *,
    snapshot_id: str,
    as_of: str,
    tables: Mapping[str, Any],
    summaries: Mapping[str, Any],
    output_dir: str | Path,
    figure_artifacts: Sequence[Mapping[str, Any]] = (),
    figure_files: Sequence[str | Path] = (),
) -> list[Path]:
    """Generate the complete technical-report reading path."""

    report_dir = Path(output_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    figure_inventory = _figure_inventory(
        figure_artifacts=figure_artifacts,
        figure_files=figure_files,
    )
    field_detail_count = sum(
        1 for row in figure_inventory if row.get("family") == "field_detail"
    )
    html_file_count = len(
        {
            _path_key(path)
            for row in figure_inventory
            for file_format, path in row.get("file_entries", [])
            if str(file_format).casefold() == "html"
            or Path(str(path)).suffix.casefold() == ".html"
        }
    )
    interactive_html_link = next(
        (
            f"[{row.get('name')}]({_report_href(report_dir, path)})"
            for row in figure_inventory
            if row.get("kind") == "interactive_html"
            for file_format, path in row.get("file_entries", [])
            if str(file_format).casefold() == "html"
        ),
        "Interactive chart unavailable",
    )
    field_detail_rows = [
        row for row in figure_inventory if row.get("family") == "field_detail"
    ]
    field_detail_links: list[str] = []
    for row in sorted(
        field_detail_rows,
        key=lambda item: (
            int(item.get("field_index") or 0),
            str(item.get("field") or ""),
        ),
    ):
        preferred = next(
            (
                (file_format, path)
                for preferred_format in ("pdf", "png", "svg")
                for file_format, path in row.get("file_entries", [])
                if str(file_format).casefold() == preferred_format
            ),
            None,
        )
        if preferred is None:
            continue
        file_format, target = preferred
        field_detail_links.append(
            f"{int(row.get('field_index') or len(field_detail_links) + 1)}. "
            f"[{row.get('field') or row.get('name')}]({_report_href(report_dir, target)}) "
            f"({str(file_format).upper()})"
        )
    field_detail_index = (
        "\n".join(field_detail_links)
        if field_detail_links
        else "Field detail plots unavailable."
    )

    overall = _table(tables, "question_type_overall")
    funnel = _table(tables, "stage_funnel")
    retention = _table(tables, "agent1_type_retention")
    a2_completion = _table(tables, "agent2_completion_by_type")
    a2_evidence = _table(tables, "agent2_evidence_by_type")
    a3_class = _table(tables, "agent3_class_by_type")
    hierarchy = _table(tables, "openalex_hierarchy")
    hierarchy_field_count = len(
        {str(row.get("field")) for row in hierarchy}
    )
    hierarchy_pair_count = len(
        {
            (str(row.get("field")), str(row.get("subfield")))
            for row in hierarchy
        }
    )

    overall_display = []
    for row in overall:
        overall_display.append(
            {
                "question_type": row.get("question_type"),
                "count": _fmt_int(row.get("count")),
                "pct_all": _fmt_pct(row.get("pct_all")),
                "pct_valid_only": _fmt_pct(row.get("pct_valid_only")),
            }
        )
    funnel_display = [
        {
            "stage": row.get("stage"),
            "count": _fmt_int(row.get("count")),
            "pct_previous": _fmt_pct(row.get("pct_previous")),
            "status": row.get("status", ""),
        }
        for row in funnel
    ]

    top_type = max(
        (row for row in overall if row.get("question_type") in ALL_QUESTION_TYPES),
        key=lambda row: int(row.get("count", 0)),
        default={},
    )
    a1_summary = summaries.get("agent1", {}) if isinstance(summaries.get("agent1"), Mapping) else {}
    a2_summary = summaries.get("agent2", {}) if isinstance(summaries.get("agent2"), Mapping) else {}
    a3_summary = summaries.get("agent3", {}) if isinstance(summaries.get("agent3"), Mapping) else {}
    technical_summary = (
        f"Snapshot **{as_of}** contains **{_fmt_int(a1_summary.get('full_count'))}** ranked question clusters. "
        f"The most frequent type is **{top_type.get('question_type', 'unavailable')}** "
        f"({_fmt_int(top_type.get('count'))}, {_fmt_pct(top_type.get('pct_all'))}). "
        f"Evidence dossiers are complete for **{_fmt_int(a2_summary.get('completed_count'))}/"
        f"{_fmt_int(a2_summary.get('input_count'))}** questions. "
        f"Readiness assessment status is **{a3_summary.get('status', 'unavailable')}**."
    )
    caveat = (
        "Each question has one model-assigned type. Overall denominators include missing and invalid labels. "
        "Pending dossiers are counted separately from reviewed evidence."
    )

    overall_by_type = {
        str(row.get("question_type")): row for row in overall
    }
    retention_by_type = {
        str(row.get("question_type")): row for row in retention
    }
    full_total = a1_summary.get("full_count")
    if full_total is None:
        full_total = sum(int(row.get("count") or 0) for row in overall)
    open_total = a1_summary.get("open_count")
    if open_total is None:
        open_total = sum(int(row.get("open_count") or 0) for row in retention)
    full_valid_total = sum(
        int(overall_by_type.get(question_type, {}).get("count") or 0)
        for question_type in VALID_QUESTION_TYPES
    )
    open_valid_total = sum(
        int(retention_by_type.get(question_type, {}).get("open_count") or 0)
        for question_type in VALID_QUESTION_TYPES
    )
    overall_retention_pct = (
        100.0 * int(open_total) / int(full_total) if int(full_total or 0) else None
    )
    valid_retention_pct = (
        100.0 * open_valid_total / full_valid_total if full_valid_total else None
    )
    full_quality = ", ".join(
        f"{question_type}={_fmt_int(overall_by_type.get(question_type, {}).get('count'))}"
        for question_type in QUALITY_QUESTION_TYPES
    )
    open_quality = ", ".join(
        f"{question_type}={_fmt_int(retention_by_type.get(question_type, {}).get('open_count'))}"
        for question_type in QUALITY_QUESTION_TYPES
    )
    nature_main_caption = (
        "**Screening and the composition of scientific questions.** "
        f"Full **N={_fmt_int(full_total)}** and OPEN **N={_fmt_int(open_total)}**. "
        f"The five-type distribution uses Full valid **N={_fmt_int(full_valid_total)}** and "
        f"OPEN valid **N={_fmt_int(open_valid_total)}**. Panel a gives the within-cohort shares. "
        f"Panel b gives type-specific retention, with a combined valid-type retention of {_fmt_pct(valid_retention_pct)}. "
        f"Full {_fmt_int(full_total)} to OPEN {_fmt_int(open_total)} gives overall retention {_fmt_pct(overall_retention_pct)}. "
        f"Label quality: Full {full_quality}, OPEN {open_quality}. "
        "Panel c includes fields with an OPEN count (including missing/invalid) of at least 20. "
        "Shares use valid types within each field. The difference is OPEN within-field share − Full within-field share, "
        "in percentage points. In the reference census, the mechanistic share increased in all 20 fields. "
        "These are descriptive census results. Error bars for sampling uncertainty are inapplicable."
    )
    nature_main_block = (
        _figure(
            report_dir,
            NATURE_MAIN_FIGURE_STEM,
            "Effect of screening on question types",
        )
        + "\n\n"
        + nature_main_caption
    )

    path = report_dir / "00_executive_summary.md"
    _write(
        path,
        "Question types, evidence and readiness",
        [
            "## Summary\n\n" + technical_summary,
            "## Study populations\n\n"
            + _md_table(funnel_display, (("stage", "Stage"), ("count", "Count"), ("pct_previous", "Share of previous stage"), ("status", "Status"))),
            "## Screening at cohort and field levels\n\n"
            + nature_main_block,
            "## Supplementary hierarchy atlas\n\n"
            "The supplementary atlas contains a pruned icicle, radial plots and field-level details. "
            "Use it to inspect the hierarchy and check counts. [OpenAlex hierarchy](04_openalex_hierarchy_and_selection.md).",
            "## Discovery question types\n\n"
            + _md_table(overall_display, (("question_type", "Type"), ("count", "Count"), ("pct_all", "Share of all"), ("pct_valid_only", "Share of valid types")))
            + "\n\n"
            + _figure(report_dir, "question_type_overall_distribution", "Distribution of discovery question types"),
            "## Interpretation\n\n" + caveat,
            "## Related reports\n\n"
            "- [Discovery and screening](01_agent1_question_types.md)\n"
            "- [Evidence and dossier completion](02_agent2_evidence_by_type.md)\n"
            "- [Readiness assessments](03_agent3_outcomes_by_type.md)\n"
            "- [Hierarchy and screening](04_openalex_hierarchy_and_selection.md)\n"
            "- [Methods and limitations](05_methodology_and_label_quality.md)\n"
            "- [Figure and HTML index](06_figure_and_html_index.md)\n"
            "- [Alternative composition plots](07_agent1_overall_composition_candidates.md)\n"
            "- [Interactive figures](index.html)",
        ],
    )
    written.append(path)

    retention_display = [
        {
            "question_type": row.get("question_type"),
            "full_count": _fmt_int(row.get("full_count")),
            "open_count": _fmt_int(row.get("open_count")),
            "retention_pct": _fmt_pct(row.get("retention_pct")),
            "full_share_pct": _fmt_pct(row.get("full_share_pct")),
            "open_share_pct": _fmt_pct(row.get("open_share_pct")),
        }
        for row in retention
    ]
    path = report_dir / "01_agent1_question_types.md"
    _write(
        path,
        "Literature-derived question types and screening",
        [
            "## Screening effects\n\n"
            + nature_main_block,
            "## Counts and composition after screening\n\n"
            "The table gives counts, within-type retention and composition.\n\n"
            + _md_table(
                retention_display,
                (("question_type", "Type"), ("full_count", "Full"), ("open_count", "OPEN"), ("retention_pct", "Retention"), ("full_share_pct", "Full share"), ("open_share_pct", "Screened share")),
            )
            + "\n\n"
            + _figure(report_dir, "agent1_type_retention", "Retention by question type"),
            "## Counts and shares within fields\n\n"
            "Field and subfield tables give counts, within-parent shares, retention and denominators.\n\n"
            + _figure(report_dir, "question_type_by_field_stacked", "Question types by OpenAlex field"),
            "## Data quality\n\n"
            f"Included runs: **{_fmt_int(a1_summary.get('run_count'))}**. Exact type joins cover "
            f"**{_fmt_pct(a1_summary.get('type_join_coverage_pct'))}**. "
            "The quality table records invalid labels and differences between run subfields and the topic taxonomy.",
        ],
    )
    written.append(path)

    a2_completion_display = [
        {
            "question_type": row.get("question_type"),
            "input_count": _fmt_int(row.get("input_count")),
            "completed_count": _fmt_int(row.get("completed_count")),
            "pending_count": _fmt_int(row.get("pending_count")),
            "completion_pct": _fmt_pct(row.get("completion_pct")),
        }
        for row in a2_completion
    ]
    a2_evidence_display = [
        {
            "question_type": row.get("question_type"),
            "completed_count": _fmt_int(row.get("completed_count")),
            "search_space_pct": _fmt_pct(row.get("search_space_pct")),
            "objective_pct": _fmt_pct(row.get("objective_pct")),
            "data_or_simulator_pct": _fmt_pct(row.get("data_or_simulator_pct")),
            "bottleneck_pct": _fmt_pct(row.get("bottleneck_pct")),
        }
        for row in a2_evidence
    ]
    path = report_dir / "02_agent2_evidence_by_type.md"
    _write(
        path,
        "Evidence coverage and dossier completion by type",
        [
            "## Completed dossiers\n\n"
            f"Complete dossiers: **{_fmt_int(a2_summary.get('completed_count'))}/"
            f"{_fmt_int(a2_summary.get('input_count'))}**. The rest are pending.\n\n"
            + _md_table(a2_completion_display, (("question_type", "Type"), ("input_count", "Input"), ("completed_count", "Completed"), ("pending_count", "Pending"), ("completion_pct", "Completion (%)")))
            + "\n\n"
            + _figure(report_dir, "agent2_completion_by_type", "Completion by question type"),
            "## Coverage of four evidence fields\n\n"
            + _md_table(a2_evidence_display, (("question_type", "Type"), ("completed_count", "Completed N"), ("search_space_pct", "Search space"), ("objective_pct", "Objective"), ("data_or_simulator_pct", "Data or simulator"), ("bottleneck_pct", "Bottleneck")))
            + "\n\n"
            + _figure(report_dir, "agent2_evidence_coverage_by_type", "Evidence field coverage"),
            "## Differences in evidence collection\n\n"
            "Retrieval workflows differ in their reference coverage and record fields. "
            "An uncollected existing_ai_attempts field is marked not_collected_by_pipeline_version.",
        ],
    )
    written.append(path)

    path = report_dir / "03_agent3_outcomes_by_type.md"
    if a3_class:
        class_display = [
            {
                "question_type": row.get("question_type"),
                "class_a": _fmt_int(row.get("A", 0)),
                "class_b": _fmt_int(row.get("B", 0)),
                "class_c": _fmt_int(row.get("C", 0)),
                "class_d": _fmt_int(row.get("D", 0)),
            }
            for row in a3_class
        ]
        a3_body = _md_table(class_display, (("question_type", "Type"), ("class_a", "A"), ("class_b", "B"), ("class_c", "C"), ("class_d", "D")))
    else:
        a3_body = (
            "No complete readiness assessment in this snapshot meets the inclusion criteria. The exclusions table lists the omitted runs."
        )
    _write(
        path,
        "Research readiness assessments",
        [
            "## Assessment results\n\n" + a3_body,
            "## Inclusion criteria\n\n"
            "The class distribution includes complete runs with full input coverage, unique question identifiers and documented model and rubric provenance.",
            "## Interpretation\n\n"
            "Question types describe the scientific objective. The readiness rubric evaluates conditions for applying AI.",
        ],
    )
    written.append(path)

    path = report_dir / "04_openalex_hierarchy_and_selection.md"
    _write(
        path,
        "OpenAlex field hierarchy and screening",
        [
            "## Cohort and field distributions\n\n"
            + nature_main_block,
            "## Supplementary pruned icicle\n\n"
            "The hierarchy follows root, field, subfield and question type. Width encodes question counts. "
            "Smaller nodes are combined into Other. The source tables retain the membership and counts. "
            "This view belongs to the **supplementary atlas**.\n\n"
            + _figure(report_dir, "openalex_hierarchy_pruned_icicle", "OpenAlex pruned icicle"),
            "## Interactive hierarchy\n\n"
            "The interactive chart includes all field, subfield and type combinations. Switch cohorts or zoom to inspect counts. "
            + interactive_html_link,
            f"## Field detail index ({field_detail_count})\n\n"
            "Each field has a subfield-by-type breakdown and screening retention. The Extended Data/interactive atlas includes "
            "editable PDFs, images and source tables. [Figure index](06_figure_and_html_index.md).\n\n"
            + field_detail_index,
            f"## Matrix of {hierarchy_field_count} fields and {hierarchy_pair_count} field–subfield pairs\n\n"
            "The heatmap and source tables cover all field and subfield pairs.\n\n"
            + _figure(report_dir, "question_type_by_subfield_heatmap", "Question types by subfield"),
            "## Supplementary radial plots\n\n"
            "The radial plots show overall sector areas and cohort totals. **Use the detailed index for field labels**. "
            "Both plots use the same ordering. OPEN sector angles use its own counts.\n\n"
            + _figure(report_dir, "openalex_hierarchy_agent1_full", "Full cohort radial plot")
            + "\n\n"
            + _figure(report_dir, "openalex_hierarchy_agent1_open", "Screened cohort radial plot"),
        ],
    )
    written.append(path)

    path = report_dir / "05_methodology_and_label_quality.md"
    _write(
        path,
        "Methods, data quality and reproduction",
        [
            "## Cohorts and denominators\n\n"
            "Discovery, screening, evidence inputs, completed dossiers and eligible readiness assessments have separate denominators. "
            "Each table identifies the numerator, denominator, source and snapshot.",
            "## Question-type assignment\n\n"
            "A language model assigned one of five question types from the title, abstract and available introduction. "
            "An empty or out-of-range value is marked missing or invalid. Types are joined by exact canonical text within the same run.",
            "## OpenAlex field mapping\n\n"
            "Topic identifiers link to the OpenAlex field and subfield. The quality table retains discrepancies with the recorded run subfield.",
            "## Evidence and readiness status\n\n"
            "A completed dossier passes schema and identity checks. Pending jobs are recorded separately. Only complete readiness assessments enter the class distribution.",
            "## Reproduction\n\n"
            f"For snapshot `{snapshot_id}`, the parent manifest lists source paths, sizes, checksums, exclusions and duplicates. "
            "The artifact index uses paths relative to the snapshot, and figure metadata record source-table sizes.",
        ],
    )
    written.append(path)

    path = report_dir / "06_figure_and_html_index.md"
    _write(
        path,
        "Figures, field details and interactive charts",
        [
            "## Contents\n\n"
            f"There are **{len(figure_inventory)}** artifacts including **{field_detail_count}** field details and **{html_file_count}** HTML files. "
            "Files found in the figure directory but absent from plotting metadata are marked recursive_only.",
            "## Files\n\n"
            + _figure_inventory_markdown(figure_inventory, report_dir),
            "## Navigation\n\n"
            "- [HTML figure index](index.html)\n"
            "- [Summary](00_executive_summary.md)\n"
            "- [Methods and data quality](05_methodology_and_label_quality.md)\n"
            "- [Alternative composition plots](07_agent1_overall_composition_candidates.md)\n"
            "- [Snapshot manifest](../manifest.json)\n"
            "- [Artifact inventory](../audits/artifact_index.csv)",
        ],
    )
    written.append(path)

    path = report_dir / "07_agent1_overall_composition_candidates.md"
    _write(
        path,
        "Alternative views of question-type composition",
        [
            "## Alternative plots\n\n"
            "These visualizations have the family `main_figure_candidate`. "
            f"The primary figure is `{NATURE_MAIN_FIGURE_STEM}`. Each view links to an image and the underlying data.",
            *_candidate_figure_sections(figure_inventory, report_dir),
            "## Reading the plots\n\n"
            "Compare the five type shares, check labels at final size and use the stated denominators and OpenAlex coverage.",
        ],
    )
    written.append(path)

    html_path = report_dir / "index.html"
    atomic_write_text(
        html_path,
        _figure_index_html(
            snapshot_id=snapshot_id,
            as_of=as_of,
            rows=figure_inventory,
            report_dir=report_dir,
        ),
    )
    written.append(html_path)
    return written
