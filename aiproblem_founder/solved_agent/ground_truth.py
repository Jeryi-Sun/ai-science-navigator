"""Hand-curated ground-truth examples for regression testing.

Each entry is a (canonical_problem, domain, expected_level, expected_key_paper_url)
tuple. Levels follow the rubric in assessor.py.

These are used by the `test-ground-truth` CLI subcommand to verify that the
solved_agent pipeline still classifies famous AI breakthroughs correctly when
prompts, models, or venue whitelists change.

When adding entries: prefer well-known, high-citation papers with stable URLs.
Cross-check the expected level against the assessor rubric before merging.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GTItem:
    canonical_problem: str
    domain: str
    expected_level: int
    expected_key_paper_url: str = ""
    notes: str = ""


GROUND_TRUTH: list[GTItem] = [
    # ---------- Level 5 — Solved & SOTA ----------
    GTItem(
        canonical_problem="Predicting the 3D structure of a protein from its amino acid sequence",
        domain="Structural biology",
        expected_level=5,
        expected_key_paper_url="https://www.nature.com/articles/s41586-021-03819-2",
        notes="AlphaFold2 (Jumper et al., Nature 2021) — definitive solution",
    ),
    GTItem(
        canonical_problem="Predicting structures of biomolecular interactions including protein-ligand and protein-nucleic acid complexes",
        domain="Structural biology",
        expected_level=4,
        expected_key_paper_url="https://www.nature.com/articles/s41586-024-07487-w",
        notes="AlphaFold3 is a landmark full-scope advance, with material robustness gaps remaining",
    ),
    GTItem(
        canonical_problem="Detecting diabetic retinopathy and macular edema from retinal fundus photographs at specialist level",
        domain="Medical imaging",
        expected_level=5,
        expected_key_paper_url="https://jamanetwork.com/journals/jama/fullarticle/2588763",
        notes="Gulshan et al., JAMA 2016; matched or exceeded specialist accuracy",
    ),
    GTItem(
        canonical_problem="Classifying skin lesions for malignancy from dermoscopic images at dermatologist level",
        domain="Medical imaging",
        expected_level=4,
        expected_key_paper_url="https://www.nature.com/articles/nature21056",
        notes=(
            "Esteva et al., Nature 2017 is a landmark dermatologist-level result, "
            "but the strict dermoscopic-only scope and later robustness gaps support Level 4"
        ),
    ),
    # ---------- Level 4 — Major Progress ----------
    GTItem(
        canonical_problem="Solving olympiad-level Euclidean geometry theorems automatically",
        domain="Mathematical reasoning",
        expected_level=4,
        expected_key_paper_url="https://www.nature.com/articles/s41586-023-06747-5",
        notes=(
            "AlphaGeometry and TongGeometry are landmark systems, but construction-type "
            "and broader out-of-benchmark coverage limitations keep the full task at Level 4"
        ),
    ),
    GTItem(
        canonical_problem="Global medium-range weather forecasting up to 10 days ahead",
        domain="Atmospheric science",
        expected_level=5,
        expected_key_paper_url="https://www.science.org/doi/10.1126/science.adi2336",
        notes="GraphCast and Pangu-Weather outperform operational NWP across the stated 10-day global task",
    ),
    GTItem(
        canonical_problem="Discovering novel antibiotic compounds against drug-resistant bacteria from large molecule libraries",
        domain="Drug discovery",
        expected_level=4,
        expected_key_paper_url="https://www.cell.com/cell/fulltext/S0092-8674(20)30102-1",
        notes="Halicin (Stokes et al., Cell 2020)",
    ),
    GTItem(
        canonical_problem="Floorplanning of computer chips for performance, power, and area co-optimization",
        domain="Electronic design automation",
        expected_level=4,
        expected_key_paper_url="https://www.nature.com/articles/s41586-021-03544-w",
        notes="Chip placement (Mirhoseini et al., Nature 2021)",
    ),
    GTItem(
        canonical_problem="Predicting tissue-specific gene expression from DNA sequence at long range",
        domain="Genomics",
        expected_level=4,
        expected_key_paper_url="https://www.nature.com/articles/s41592-021-01252-x",
        notes="Enformer (Avsec et al., Nature Methods 2021)",
    ),
    GTItem(
        canonical_problem="Discovering stable inorganic crystalline materials at scale",
        domain="Materials science",
        expected_level=4,
        expected_key_paper_url="https://www.nature.com/articles/s41586-023-06735-9",
        notes="GNoME (Merchant et al., Nature 2023)",
    ),
    # ---------- Level 3 — Active SOTA Effort ----------
    GTItem(
        canonical_problem="De novo generation of drug-like small molecules with desired binding properties",
        domain="Drug discovery",
        expected_level=4,
        expected_key_paper_url="",
        notes=(
            "Top-venue pocket-conditioned generation now includes synthesized molecules and "
            "improved in-vitro CDK2 activity, a major advance with narrow-target limitations"
        ),
    ),
    GTItem(
        canonical_problem="Batch effect correction and atlas integration of single-cell RNA-seq data across studies",
        domain="Single-cell genomics",
        expected_level=4,
        expected_key_paper_url="",
        notes=(
            "scVI and follow-up top-venue methods are widely used for atlas integration; "
            "major progress despite no single universally dominant method"
        ),
    ),
    GTItem(
        canonical_problem="Predicting RNA tertiary structure from sequence accurately across families",
        domain="Structural biology",
        expected_level=4,
        expected_key_paper_url="",
        notes="RhoFold+ shows cross-family and expert-competitive blind-test progress, but is not fully solved",
    ),
    GTItem(
        canonical_problem="Long-horizon climate change downscaling from global model outputs to regional impacts",
        domain="Climate science",
        expected_level=3,
        expected_key_paper_url="",
        notes="Multiple ML approaches, active but no consensus winner",
    ),
    # ---------- Level 2 — Initial Attempts ----------
    GTItem(
        canonical_problem="Causal discovery from purely observational social-science data without strong parametric assumptions",
        domain="Causal inference",
        expected_level=2,
        expected_key_paper_url="",
        notes="ML attempts (NOTEARS, DAG-GNN) exist but no top-venue SOTA on real social data",
    ),
    GTItem(
        canonical_problem="Reliably identifying genuine theory-of-mind reasoning in large language models",
        domain="Cognitive science",
        expected_level=2,
        expected_key_paper_url="",
        notes="Evaluation papers exist; no solution to robust ToM",
    ),
    # ---------- Calibrated low-maturity cases ----------
    GTItem(
        canonical_problem="Inferring the precise prebiotic chemical pathways that gave rise to life on Earth",
        domain="Origin of life",
        expected_level=2,
        expected_key_paper_url="https://doi.org/10.1073/pnas.2322040121",
        notes=(
            "PNAS neural-network potentials directly explore a prebiotic-reaction subproblem, "
            "but do not infer the pathways that produced life"
        ),
    ),
    GTItem(
        canonical_problem="Objectively measuring the level of consciousness from neural recordings in a generalizable way",
        domain="Neuroscience",
        expected_level=4,
        expected_key_paper_url="https://doi.org/10.1038/s41467-022-28451-0",
        notes=(
            "Nature Communications reports interpretable neural-recording indicators across "
            "sleep, anesthesia, severe brain injury, and independent datasets; modality and transfer gaps remain"
        ),
    ),
    GTItem(
        canonical_problem="Predicting individual long-term life outcomes from childhood social and behavioral data",
        domain="Computational social science",
        expected_level=2,
        expected_key_paper_url="https://doi.org/10.1073/pnas.2301990120",
        notes=(
            "PNAS longitudinal child-cohort work studies algorithmic prediction of later criminal-justice "
            "involvement, but covers only one outcome and exposes cohort-bias limitations"
        ),
    ),
]


def to_cluster_list() -> list[dict]:
    """Render GROUND_TRUTH as a list compatible with pipeline._load_clusters()."""
    return [
        {
            "rank": i + 1,
            "canonical_problem": gt.canonical_problem,
            "domain": gt.domain,
            "_expected_level": gt.expected_level,
            "_expected_key_paper_url": gt.expected_key_paper_url,
            "_notes": gt.notes,
        }
        for i, gt in enumerate(GROUND_TRUTH)
    ]
