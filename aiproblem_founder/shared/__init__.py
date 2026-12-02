"""Shared data models, utilities, and settings used across all three agents."""

from .config import DomainConfig, load_domain_configs, select_domain_configs
from .models import (
    CandidateProblem,
    CanonicalProblem,
    EvidenceDossier,
    JudgeResult,
    PipelineResult,
    ProblemCluster,
    RankedProblem,
    ReviewRecord,
    SourceRecord,
    dataclass_to_dict,
)
from .settings import ApiSettings
from .models import GeneralSolutionAssessment, GeneralSolutionKeyPaper
from .text import (
    contains_any,
    find_first_sentence,
    first_sentence,
    normalize_phrase,
    normalize_whitespace,
    shorten,
    similarity,
)

__all__ = [
    "DomainConfig",
    "load_domain_configs",
    "select_domain_configs",
    "CandidateProblem",
    "CanonicalProblem",
    "EvidenceDossier",
    "JudgeResult",
    "PipelineResult",
    "ProblemCluster",
    "RankedProblem",
    "ReviewRecord",
    "SourceRecord",
    "dataclass_to_dict",
    "ApiSettings",
    "GeneralSolutionAssessment",
    "GeneralSolutionKeyPaper",
    "contains_any",
    "find_first_sentence",
    "first_sentence",
    "normalize_phrase",
    "normalize_whitespace",
    "shorten",
    "similarity",
]
