"""Research-Mode Routing and AI-Readiness Gap Mapping.

The engineering package joins frozen readiness and solution-status artifacts,
obtains one schema-constrained preliminary advisory for every question, and
publishes both the full route report and the model paths requiring enabling
conditions. It never starts downstream research automatically.
"""
from __future__ import annotations

from .managed import ManagedGapOptions, ManagedGapResult, run_managed_gap

__all__ = ["ManagedGapOptions", "ManagedGapResult", "run_managed_gap"]
