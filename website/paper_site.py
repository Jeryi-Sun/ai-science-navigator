"""Serve the public analysis tables and question assessments over HTTP."""

import argparse
import csv
import json
import os
import re
from functools import lru_cache
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit


HERE = Path(__file__).resolve().parent
STYLE_POLICY = (
    "default-src 'none'; style-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
)


PUBLIC_EDITION_ID = "navigator-question-library-v1"
_RUNTIME_FIELDS = {
    "source_model", "source_cohort", "provenance", "text_translation", "planner",
    "model_config", "model", "requested_model", "returned_model", "provider",
    "model_runs", "execution_source", "retrieval_backend", "raw", "run_id",
}


_PRIVATE_FIELDS = {
    "apikey", "api_key", "token", "access_token", "refresh_token", "authorization",
    "proxy_authorization", "password", "client_secret", "headers", "call", "usage",
}
_SECRET_TEXT = re.compile(
    r"(?P<prefix>\bAuthorization[ \t]*:[ \t]*Bearer[ \t]+|\bBearer[ \t]+(?=[\w.+/~=-]{16,})|"
    r"[?&](?:api[_-]?key|access[_-]?token|refresh[_-]?token|token)=)"
    r"[^\s&#\"'<>]+|(?<![A-Za-z0-9])(?:sk-[A-Za-z0-9_-]{24,}|gh[pousr]_[A-Za-z0-9]{25,}|"
    r"github_pat_[A-Za-z0-9_]{30,}|hf_[A-Za-z0-9]{24,}|xox[bpars]-[A-Za-z0-9-]{18,}|"
    r"AKIA[A-Z0-9]{16}|AIza[0-9A-Za-z_-]{35})",
    re.IGNORECASE,
)


def _private_model_pattern():
    names = {name.strip() for name in os.environ.get("OBSERVATORY_PRIVATE_MODEL_NAMES", "").split(",")}
    names.discard("")
    if names:
        return re.compile("|".join(re.escape(name) for name in sorted(names, key=len, reverse=True)), re.I)
    return None


_PRIVATE_MODELS = _private_model_pattern()


def public_fields(value):
    """Project library API results onto the scientific fields used in the public edition."""
    if isinstance(value, list):
        return [public_fields(entry) for entry in value]
    if isinstance(value, str):
        text = _SECRET_TEXT.sub(lambda match: (match["prefix"] or "") + "[redacted]", value)
        return _PRIVATE_MODELS.sub("a language model", text) if _PRIVATE_MODELS else text
    if not isinstance(value, dict):
        return value
    result = {}
    for key, entry in value.items():
        field = key.casefold().replace("-", "_")
        if (field in _RUNTIME_FIELDS or field in _PRIVATE_FIELDS
                or field.endswith(("_run_id", "_api_key", "_access_token"))):
            continue
        if key == "source" and isinstance(entry, str) and entry.lower() not in {
            "openalex", "arxiv", "pubmed", "semantic_scholar", "crossref", "web"
        }:
            continue
        result[key] = PUBLIC_EDITION_ID if key == "release_id" else public_fields(entry)
    return result


def default_data():
    return Path(
        os.environ.get(
            "OBSERVATORY_PAPER_DATA",
            HERE.parent.parent / "ai-science-navigator-data",
        )
    )


@lru_cache(maxsize=2)
def _records(path, modified):
    with path.open(encoding="utf-8", newline="") as stream:
        result = {}
        for row in csv.DictReader(stream):
            key = row["item_id"]
            if not key or key in result:
                raise ValueError("Duplicate or missing public record identifier")
            result[key] = row
    return result


@lru_cache(maxsize=2)
def _source_links(data, case_stamp, evidence_stamp):
    sources = {}
    tables = (
        ("landscape/case_sources.csv", ("source_dois",)),
        ("progress/contribution_evidence.csv", ("decision_paper_identifiers", "dossier_literature_identifiers")),
    )
    for filename, fields in tables:
        with (data / filename).open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                urls = sources.setdefault(row["item_id"], {})
                for field in fields:
                    for entry in row[field].split(" | "):
                        ref = entry.strip()
                        url = "https://doi.org/" + ref if ref.startswith("10.") else ref
                        if urlsplit(url).scheme in ("http", "https") and urlsplit(url).hostname:
                            urls.setdefault(url, ref)
    return sources


def anchor(url, label):
    return '<a href="' + escape(str(url), quote=True) + '">' + escape(label) + "</a>"


class PaperSite:
    def __init__(self, data, library_url=None):
        self.data = Path(data)
        if library_url and library_url != "/":
            parts = urlsplit(library_url)
            if parts.scheme not in ("http", "https") or not parts.hostname or parts.query or parts.fragment:
                raise ValueError("Supply the base URL of a reviewed Navigator installation")
        self.library_url = library_url
        self.meta = json.loads((self.data / "manifest.json").read_text())
        if self.meta["library_release"] != PUBLIC_EDITION_ID or self.meta["version"] not in {"1.0.0", "1.1.0", "1.1.1", "1.1.2", "1.1.3", "1.1.4"}:
            raise ValueError("This lookup requires a matching analysis archive")
        self.links = json.loads((HERE / "paper_links.json").read_text())
        for url in self.links.values():
            if url and (urlsplit(url).scheme != "https" or not urlsplit(url).netloc):
                raise ValueError("Publication links must be complete HTTPS URLs")
        version = self.meta["version"]
        code_version = "1.1.1" if version in {"1.1.2", "1.1.3"} else version
        self.downloads = {
            "records": self.data / "progress/records.csv",
            "figure5": self.data / "execution/figure5_questions.csv",
            "index": self.data / "file_index.csv",
            "guide": self.data / "README.md",
            "code": self.data.parent / f"ai-science-navigator-v{code_version}.zip",
            "data": self.data.parent / f"ai-science-navigator-data-v{version}.zip",
        }
        if version == "1.0.0" and not self.downloads["figure5"].is_file():
            self.downloads["figure5"] = HERE.parent / "experiments/figure5_questions.csv"

    def response(self, path, query):
        if path == "/paper/style.css":
            return 200, "text/css; charset=utf-8", (HERE / "paper.css").read_bytes(), []
        if path.startswith("/paper/download/"):
            file = self.downloads.get(path.removeprefix("/paper/download/"))
            if file and file.is_file():
                mime = {
                    ".csv": "text/csv; charset=utf-8",
                    ".md": "text/plain; charset=utf-8",
                    ".zip": "application/zip",
                }[file.suffix]
                return (
                    200,
                    mime,
                    file.read_bytes(),
                    [("Content-Disposition", f'attachment; filename="{file.name}"')],
                )
            return 404, "text/plain; charset=utf-8", b"File unavailable", []
        if path.rstrip("/") != "/paper":
            return 404, "text/plain; charset=utf-8", b"Page unavailable", []
        item = query.get("item_id", [""])[0].strip()
        content, status = self.page(item)
        return status, "text/html; charset=utf-8", content.encode(), []

    def page(self, item):
        resources = []
        for kind, remote, label in (("code", "github", "Source code"), ("data", "zenodo", "Analysis data")):
            if self.links[remote]:
                resources.append(anchor(self.links[remote], label))
            if self.downloads[kind].is_file():
                resources.append(anchor("/paper/download/" + kind, label + " ZIP"))
        for key, label in (("index", "File index"), ("records", "Figure 3 question ratings"), ("figure5", "Figure 5 questions and AI outputs (CSV)"), ("guide", "Data guide")):
            if self.downloads[key].is_file():
                resources.append(anchor("/paper/download/" + key, label))
        counts = self.meta["counts"]
        stats = "".join(
            f"<div><dt>{label}</dt><dd>{counts[key]:,}</dd></div>"
            for key, label in (("paired_progress", "Questions with paired progress ratings"),
                               ("joint_candidates", "Candidate questions"),
                               ("supported", "Questions AI could help advance"))
        )
        status, result = 200, ""
        if item:
            case_file = self.downloads["figure5"]
            cases = _records(case_file, case_file.stat().st_mtime_ns) if case_file.is_file() else {}
            case = cases.get(item)
            if case is None:
                term = item.casefold()
                matches = [r for r in cases.values() if term in r["title"].casefold()
                           or term in (r["panel"], "figure " + r["panel"], "fig. " + r["panel"])]
                if len(matches) == 1:
                    case = matches[0]
                    item = case["item_id"]
            path = self.data / "progress/records.csv"
            row = _records(path, path.stat().st_mtime_ns).get(item)
            if row is None:
                if case is None:
                    status, result = 404, '<p role="status">No public analysis record is available for this search.</p>'
            else:
                rating_rows = (("Library and manuscript rating", "ai", "general"),) if row["progress_source"] == "literature_reassessment" else (("Original browser assessment", "library_ai", "library_general"),
                                               ("Reviewed assessment", "ai", "general"))
                levels = "".join(
                    f"<tr><th scope='row'>{label}</th><td>L{escape(row[ai])}</td>"
                    f"<td>L{escape(row[general])}</td></tr>"
                    for label, ai, general in rating_rows
                )
                membership = {"yes": "Included", "no": "Outside the candidate set", "": "Outside the paired analysis"}
                alignment = {"direct": "Directly addresses the remaining goal", "partial": "Addresses a specific subgoal",
                             "unsupported": "Insufficient evidence for the proposed role", "not_candidate": "Outside the candidate set",
                             "no_releasable_annotation": "Assessment unavailable"}
                assessment = alignment.get(row["contribution"], "Outside the annotated sample" if row["annotated"] == "0" else "Assessment unavailable")
                case_table = self.data / "landscape/case_sources.csv"
                evidence_table = self.data / "progress/contribution_evidence.csv"
                references = _source_links(self.data, case_table.stat().st_mtime_ns, evidence_table.stat().st_mtime_ns)
                links = references.get(item, {})
                sources = ""
                if links:
                    entries = "".join("<li>" + anchor(url, label) + "</li>" for url, label in links.items())
                    sources = "<details><summary>Published literature sources</summary><ul>" + entries + "</ul></details>"
                dossier = ""
                if self.library_url:
                    target = self.library_url + "?" + urlencode({"focus": item})
                    dossier = "<p>" + anchor(target, "Open the original question and evidence") + "</p>"
                result = f"""<section class="record"><h3><code>{escape(item)}</code></h3>
<p>{escape(row['field'])} · Readiness {escape(row['readiness'])}</p>
<table><thead><tr><th>Assessment</th><th>AI progress</th><th>All-method progress</th></tr></thead>
<tbody>{levels}</tbody></table><p>Figure 3 candidate · {membership[row['joint_candidate']]}<br>
How the proposed AI output relates to the goal · {assessment}</p>{sources}{dossier}</section>"""
            if case:
                basis = ("Supplemental source review · " + case["progress_review_date"]
                         if case["assessment_basis"] == "supplemental_source_review" else "Archived question assessment")
                browser = self.library_url or "https://aisciencenavigator.top/"
                joint = browser + "?" + urlencode({"focus": item, "preset": "joint"})
                supported = browser + "?" + urlencode({"focus": item, "preset": "contribution"})
                result += f"""<section class="record"><h3>Figure {escape(case['panel'])} · {escape(case['title'])}</h3>
<p>{escape(case['execution_question'])}</p><p>{escape(basis)} · <code>{escape(item)}</code></p>
<p>Readiness {escape(case['readiness'])} · AI progress L{escape(case['ai'])} · All-method progress L{escape(case['general'])}</p>
<p>Remaining goal · {escape(case['remaining_target'])}</p><p>Proposed AI output · {escape(case['proposed_ai_output'])}</p>
<p>Output alignment · {escape(case['ai_alignment'])}</p><p>{escape(case['evidence_and_scope'])}</p>
<p>{anchor(joint, 'Check the candidate filter')} · {anchor(supported, 'Check the AI-opportunity filter')}</p></section>"""
        example = anchor("/paper?item_id=a3_e36ab29f88e337761ad06742", "Example question on solar hydrogen production")
        content = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Question assessments · AI Science Navigator</title><link rel="stylesheet" href="/paper/style.css">
<header><b>AI Science Navigator</b><nav>{anchor(self.library_url, 'Question browser') if self.library_url else ''}</nav></header><main>
<h1>Question assessments</h1><p>Research data and software · v{escape(self.meta['version'])}</p>
<section><h2>Code and data</h2><div class="resources">{' '.join(resources)}</div></section>
<section><h2>Analysis population</h2><dl>{stats}</dl>
<p>Among {counts['annotated_candidates']:,} annotated candidates, the literature links the proposed AI output
to the remaining goal for {counts['direct']:,} questions and to a specific subgoal for {counts['partial']:,} others.</p></section>
<section><h2>Look up a question</h2><form action="/paper" method="get">
<label for="item">Question identifier, Figure 5 panel or study title</label><div class="lookup"><input id="item" name="item_id" value="{escape(item, quote=True)}" required maxlength="100">
<button>Look up</button></div></form><p>{example}</p>{result}</section></main></html>"""
        return content, status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, required=True, help="Extracted ai-science-navigator-data directory"
    )
    parser.add_argument("--port", type=int, default=8810)
    parser.add_argument("--library-url", help="Optional base URL of a reviewed, public Navigator installation")
    args = parser.parse_args()
    site = PaperSite(args.data, library_url=args.library_url)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urlsplit(self.path)
            path = "/paper" if parsed.path == "/" else parsed.path
            status, mime, body, headers = site.response(path, parse_qs(parsed.query))
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Content-Security-Policy", STYLE_POLICY)
            for key, value in headers:
                self.send_header(key, value)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        do_HEAD = do_GET

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Question lookup: http://127.0.0.1:{server.server_port}/paper", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
