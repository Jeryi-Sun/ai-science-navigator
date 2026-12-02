"""Top-tier venue whitelist for the solved_agent.

Tier 1 = Nature/Cell/Science main journals + their family subjournals.
Tier 2 = Top domain-specific journals + flagship ML venues.

All IDs are OpenAlex source IDs (short form, e.g. "S137773608").
Sources were probed via `GET /sources?search=...` against the OpenAlex API.

Functions
---------
- classify_venue(source_id) -> "tier1" | "tier2" | ""
- tier_source_filter() -> "S137773608|S110447773|..."  (for OpenAlex `filter` param)
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Tier 1 — Nature / Cell / Science family
# ---------------------------------------------------------------------------

TIER1_SOURCE_IDS: dict[str, str] = {
    # Nature main + Nature Communications (broad-scope flagship)
    "S137773608": "Nature",
    "S64187185":  "Nature Communications",
    # Nature family — discipline subjournals
    "S137905309": "Nature Genetics",
    "S203256638": "Nature Medicine",
    "S106963461": "Nature Biotechnology",
    "S103895331": "Nature Materials",
    "S2298632":   "Nature Neuroscience",
    "S127827428": "Nature Methods",
    "S41063453":  "Nature Immunology",
    "S7822423":   "Nature Nanotechnology",
    "S151741590": "Nature Cell Biology",
    "S109387254": "Nature Protocols",
    "S2912241403": "Nature Machine Intelligence",
    "S156274416": "Nature Physics",
    "S202193212": "Nature Chemistry",
    "S2764528046": "Nature Energy",
    "S4210229375": "Nature Catalysis",
    "S4210188283": "Nature Sustainability",
    "S2764494557": "Nature Astronomy",
    "S183584863": "Nature Climate Change",
    "S2764884935": "Nature Ecology & Evolution",
    # Nature Reviews (high-impact reviews)
    "S160464432": "Nature Reviews Cancer",
    "S26843219":  "Nature Reviews Neuroscience",
    "S93373720":  "Nature Reviews Immunology",
    "S8553189":   "Nature Reviews Genetics",
    "S196724125": "Nature Reviews Molecular Cell Biology",
    "S186543748": "Nature Reviews Drug Discovery",
    "S4210234670": "Nature Reviews Physics",
    "S4210174246": "Nature Reviews Chemistry",
    # Cell main + flagship subjournals
    "S110447773": "Cell",
    "S156208185": "Molecular Cell",
    "S25671836":  "Cancer Cell",
    "S128124174": "Cell Stem Cell",
    "S177533077": "Cell Metabolism",
    "S199671312": "Immunity",
    "S45757444":  "Neuron",
    "S207313999": "Cell Host & Microbe",
    "S83804233":  "Developmental Cell",
    "S4210207453": "Cell Reports Medicine",
    "S4210231961": "Cell Chemical Biology",
    "S169236886": "Cell Reports",
    # Science main
    "S3880285":   "Science",
}

# ---------------------------------------------------------------------------
# Tier 2 — Top domain-specific journals + flagship ML venues
# ---------------------------------------------------------------------------

TIER2_SOURCE_IDS: dict[str, str] = {
    # Top medical journals
    "S62468778":  "New England Journal of Medicine",
    "S49861241":  "The Lancet",
    "S172573765": "JAMA",
    "S116900674": "The Lancet Oncology",
    "S70053155":  "The Lancet Neurology",
    "S2531556786": "The Lancet Psychiatry",
    "S65364685":  "JAMA Internal Medicine",
    "S2495708506": "JAMA Psychiatry",
    "S164389565": "JAMA Neurology",
    "S2756165422": "JAMA Oncology",
    "S4389157821": "NEJM AI",
    # General-science / multidisciplinary
    "S125754415": "PNAS",
    # Physics
    "S24807848":  "Physical Review Letters",
    # Chemistry
    "S111155417": "Journal of the American Chemical Society",
    # ML/CS top venues
    "S2912241403": "Nature Machine Intelligence",  # also in Tier1 — overlap is intentional
    "S199944782": "IEEE Transactions on Pattern Analysis and Machine Intelligence",
    "S118988714": "Journal of Machine Learning Research",
    "S4306419727": "Conference on Neural Information Processing Systems",   # NeurIPS
    "S4306419644": "International Conference on Machine Learning",          # ICML
    "S4306419637": "International Conference on Learning Representations",  # ICLR
    "S4306417987": "Computer Vision and Pattern Recognition",               # CVPR (top-level)
    "S157921468": "ACM Computing Surveys",
}

# ---------------------------------------------------------------------------
# Data-descriptor venues — for Agent 2's `data` (Hassabis) criterion
# ---------------------------------------------------------------------------
# These journals publish *data descriptors* / dataset papers rather than
# method papers. They are the best OpenAlex-reachable signal for "a public
# dataset exists for this problem", so Agent 2's deep search may target them
# with ``openalex_journal_search`` even though they are NOT Tier1/Tier2
# (citation-weighted impact is the wrong lens for a dataset venue). IDs probed
# via GET /sources?search=... against the OpenAlex API.

DATA_VENUE_SOURCE_IDS: dict[str, str] = {
    "S2607323502": "Scientific Data",            # Nature data-descriptor journal (ISSN 2052-4463)
    "S2481029507": "Data in Brief",              # Elsevier (ISSN 2352-3409)
    "S2735135405": "GigaScience",                # Oxford/BGI (ISSN 2047-217X)
    "S106909380":  "Earth System Science Data",  # Copernicus (ISSN 1866-3508)
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalize(source_id: str) -> str:
    """Accept either short ('S137773608') or full URI form."""
    if not source_id:
        return ""
    sid = source_id.strip()
    if sid.startswith("http"):
        sid = sid.rstrip("/").rsplit("/", 1)[-1]
    return sid.upper() if sid.startswith("S") else sid


def classify_venue(source_id: str) -> str:
    """Return "tier1" / "tier2" / "" for an OpenAlex source ID."""
    sid = _normalize(source_id)
    if not sid:
        return ""
    if sid in TIER1_SOURCE_IDS:
        return "tier1"
    if sid in TIER2_SOURCE_IDS:
        return "tier2"
    return ""


def venue_name(source_id: str) -> str:
    """Return the human-readable venue name, or '' if not whitelisted."""
    sid = _normalize(source_id)
    return TIER1_SOURCE_IDS.get(sid) or TIER2_SOURCE_IDS.get(sid) or ""


def tier_source_filter(include_tier2: bool = True) -> str:
    """Return an OpenAlex-compatible pipe-joined source-id filter.

    Example output suitable for ``filter=primary_location.source.id:<value>``.
    """
    ids = list(TIER1_SOURCE_IDS.keys())
    if include_tier2:
        # de-dup: Nature Machine Intelligence is in both
        for sid in TIER2_SOURCE_IDS.keys():
            if sid not in ids:
                ids.append(sid)
    return "|".join(ids)


def all_source_ids() -> set[str]:
    return set(TIER1_SOURCE_IDS.keys()) | set(TIER2_SOURCE_IDS.keys())


def data_venue_name(source_id: str) -> str:
    """Return the data-descriptor venue name, or '' if not a known data venue."""
    return DATA_VENUE_SOURCE_IDS.get(_normalize(source_id), "")
