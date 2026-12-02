"""Fulltext fetching for Agent 2.

Thin re-export of ``benchmark_agent.fulltext.fetch_paper_sections`` so callers
inside agent2 don't reach across packages. No behavior change.

Returns ``{"intro": str, "methods": str, "results": str}`` for a VenueHit.
"""
from __future__ import annotations

from ..benchmark_agent.fulltext import fetch_paper_sections  # noqa: F401

__all__ = ["fetch_paper_sections"]
