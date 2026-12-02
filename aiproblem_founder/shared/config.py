from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .models import DomainConfig


ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DOMAINS_PATH = ROOT / "configs" / "domains.json"
SCIENCE_TOPICS_INDEX_PATH = ROOT / "configs" / "science_topics_index.json"


# ---------------------------------------------------------------------------
# Science Topics Index helpers
# ---------------------------------------------------------------------------

def load_science_topics_index(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load the full science topics index (configs/science_topics_index.json).

    Returns a list of topic dicts, each with:
        topic_id, display_name, field, subfield, domain, keywords, works_count
    """
    p = Path(path) if path else SCIENCE_TOPICS_INDEX_PATH
    if not p.exists():
        raise FileNotFoundError(
            f"Science topics index not found at {p}. "
            "Run: python tools/fetch_openalex_topics.py fetch-all"
        )
    return json.loads(p.read_text(encoding="utf-8"))


def select_topics_by_filter(
    topics: list[dict[str, Any]],
    field: str | None = None,
    subfield: str | None = None,
    topic_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Filter the science topics index by field, subfield, or explicit IDs.

    Parameters
    ----------
    topics:     Full index from load_science_topics_index().
    field:      Exact field name (case-insensitive), e.g. "Chemistry".
    subfield:   Exact subfield name (case-insensitive), e.g. "Oncology".
    topic_ids:  Explicit list of topic IDs, e.g. ["T10030", "T10078"].

    At least one filter must be provided.  topic_ids takes priority over
    field/subfield when all three are specified.
    """
    if topic_ids:
        id_set = {tid.strip().upper() for tid in topic_ids}
        return [t for t in topics if t["topic_id"].upper() in id_set]

    if not field and not subfield:
        raise ValueError("Provide at least one of: field, subfield, topic_ids")

    result = topics
    if field:
        field_lc = field.lower()
        result = [t for t in result if t.get("field", "").lower() == field_lc]
    if subfield:
        subfield_lc = subfield.lower()
        result = [t for t in result if t.get("subfield", "").lower() == subfield_lc]
    return result


def domain_config_from_topics(
    topics: list[dict[str, Any]],
    name: str,
) -> DomainConfig:
    """Build a DomainConfig on-the-fly from a list of science topic dicts.

    The topic's own keywords are used as focus_terms — no manual configuration
    needed.  The domain name is set to the field / subfield label so it's
    human-readable in output.
    """
    topic_ids = [t["topic_id"] for t in topics]
    # Aggregate all keywords across topics, de-duplicate, limit to 60
    kw_set: list[str] = []
    seen_kw: set[str] = set()
    for t in topics:
        for kw in t.get("keywords", []):
            kw_lc = kw.lower().strip()
            if kw_lc and kw_lc not in seen_kw:
                seen_kw.add(kw_lc)
                kw_set.append(kw.strip())
            if len(kw_set) >= 60:
                break
        if len(kw_set) >= 60:
            break

    return DomainConfig(
        name=name,
        query_patterns=[],     # topic-based retrieval ignores query_patterns
        focus_terms=kw_set,    # aggregated from topic keywords
        search_terms=[],
        objective_terms=[],
        data_terms=[],
        bottleneck_terms=[],
        topic_ids=topic_ids,
    )


def normalize_domain_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def _build_domain_config(entry: dict) -> DomainConfig:
    return DomainConfig(
        name=entry["name"],
        query_patterns=list(entry.get("query_patterns", [])),
        focus_terms=list(entry.get("focus_terms", [])),
        search_terms=list(entry.get("search_terms", [])),
        objective_terms=list(entry.get("objective_terms", [])),
        data_terms=list(entry.get("data_terms", [])),
        bottleneck_terms=list(entry.get("bottleneck_terms", [])),
        topic_ids=list(entry.get("topic_ids", [])),
    )


def default_domain_configs() -> dict[str, DomainConfig]:
    if DEFAULT_DOMAINS_PATH.exists():
        return load_domain_configs(DEFAULT_DOMAINS_PATH)
    return {
        normalize_domain_key("biomedicine"): DomainConfig(
            name="biomedicine",
            query_patterns=[
                "{domain} open problem benchmark",
                "{domain} grand challenge artificial intelligence",
                "{domain} inverse design dataset",
                "{domain} optimization simulator",
                "{domain} high-throughput screening",
                "{domain} prediction task dataset",
            ],
            focus_terms=["protein", "drug", "cell", "genome", "biomedical", "clinical", "diagnosis"],
            search_terms=["combinatorial", "large-scale", "high-dimensional", "massive", "expensive"],
            objective_terms=["predict", "classify", "optimize", "design", "discover", "infer"],
            data_terms=["dataset", "benchmark", "cohort", "simulator", "screening", "assay"],
            bottleneck_terms=["scarce labels", "expensive experiments", "limited data", "manual review"],
        ),
        normalize_domain_key("materials science"): DomainConfig(
            name="materials science",
            query_patterns=[
                "{domain} open problem benchmark",
                "{domain} inverse design dataset",
                "{domain} synthesis optimization simulator",
                "{domain} high-throughput screening",
                "{domain} prediction task dataset",
            ],
            focus_terms=["materials", "alloy", "battery", "catalyst", "polymer", "crystal", "electrolyte"],
            search_terms=["combinatorial", "high-dimensional", "large search space", "massive"],
            objective_terms=["optimize", "design", "predict", "discover", "screen"],
            data_terms=["dataset", "benchmark", "simulator", "high-throughput", "dft"],
            bottleneck_terms=["expensive experiments", "slow synthesis", "sparse labels", "uncertain structure"],
        ),
        normalize_domain_key("energy and climate"): DomainConfig(
            name="energy and climate",
            query_patterns=[
                "{domain} open problem benchmark",
                "{domain} policy optimization simulator",
                "{domain} forecasting dataset",
                "{domain} control benchmark",
                "{domain} prediction task dataset",
            ],
            focus_terms=["grid", "climate", "emissions", "energy", "storage", "dispatch", "policy"],
            search_terms=["combinatorial", "uncertain", "large-scale", "high-dimensional"],
            objective_terms=["forecast", "optimize", "predict", "control", "reduce"],
            data_terms=["dataset", "benchmark", "simulation", "simulator", "time series"],
            bottleneck_terms=["noisy data", "uncertain demand", "slow evaluation", "policy complexity"],
        ),
        normalize_domain_key("robotics"): DomainConfig(
            name="robotics",
            query_patterns=[
                "{domain} manipulation simulator benchmark",
                "{domain} navigation benchmark",
                "{domain} control task dataset",
                "{domain} dexterous manipulation dataset",
                "{domain} policy optimization simulator",
            ],
            focus_terms=["robotics", "manipulation", "navigation", "grasp", "control", "policy", "embodiment"],
            search_terms=["continuous", "high-dimensional", "combinatorial", "multi-step"],
            objective_terms=["control", "plan", "predict", "optimize", "navigate", "manipulate"],
            data_terms=["simulator", "benchmark", "dataset", "demonstration", "trajectory"],
            bottleneck_terms=["sample inefficient", "unsafe exploration", "expensive data collection", "domain shift"],
        ),
        normalize_domain_key("education and social systems"): DomainConfig(
            name="education and social systems",
            query_patterns=[
                "{domain} personalized learning dataset",
                "{domain} intervention optimization benchmark",
                "{domain} prediction task dataset",
                "{domain} policy simulator",
                "{domain} recommendation benchmark",
            ],
            focus_terms=["education", "learning", "student", "intervention", "recommendation", "policy", "social"],
            search_terms=["large-scale", "multi-objective", "uncertain", "heterogeneous"],
            objective_terms=["predict", "recommend", "optimize", "assign", "intervene"],
            data_terms=["dataset", "benchmark", "log data", "simulator", "trial"],
            bottleneck_terms=["privacy constraints", "confounding", "limited labels", "causal complexity"],
        ),
    }


def load_domain_configs(path: str | Path | None = None) -> dict[str, DomainConfig]:
    config_path = Path(path) if path else DEFAULT_DOMAINS_PATH
    if not config_path.exists():
        return default_domain_configs()
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("domains config must be a JSON list")
    return {normalize_domain_key(entry["name"]): _build_domain_config(entry) for entry in payload}


def select_domain_configs(all_configs: dict[str, DomainConfig], requested: list[str] | None) -> list[DomainConfig]:
    if not requested:
        return list(all_configs.values())
    selected: list[DomainConfig] = []
    for name in requested:
        key = normalize_domain_key(name)
        if key not in all_configs:
            raise KeyError(f"Unknown domain: {name}")
        selected.append(all_configs[key])
    return selected

