"""Agent 1 – Problem Discovery Agent.

Discovers candidate scientific problems from OpenAlex, arXiv and
Semantic Scholar, clusters duplicates, and outputs a list of
CandidateProblem / ProblemCluster records for Agent 2 to enrich.
"""

from .pipeline import PipelineOptions, run_pipeline
from .cli import main

__all__ = ["PipelineOptions", "run_pipeline", "main"]
