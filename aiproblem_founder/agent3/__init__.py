"""Agent 3 – Scoring & Ranking Agent.

Reads EvidenceDossier records from Agent 2, scores each one on five
dimensions, assigns an overall A/B/C/D class, and ranks the problems.
"""

from .pipeline import run_pipeline, ScoringOptions


def main(argv: list[str] | None = None) -> None:
    """Lazy CLI import avoids runpy double-import warnings."""
    from .cli import main as cli_main

    cli_main(argv)

__all__ = ["run_pipeline", "ScoringOptions", "main"]
