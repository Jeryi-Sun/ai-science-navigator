"""Agent 2 – Evidence Collection Agent.

Receives CandidateProblem / ProblemCluster records from Agent 1,
performs targeted multi-source retrieval for each Hassabis criterion,
extracts structured evidence, validates consistency, and assembles
enriched EvidenceDossier objects for Agent 3.
"""

from .pipeline import run_pipeline, EvidenceCollectionOptions
from .cli import main

__all__ = ["run_pipeline", "EvidenceCollectionOptions", "main"]
