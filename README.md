<h1 align="center">AI Science Navigator</h1>

<p align="center"><strong>Which scientific questions could AI help answer?</strong></p>

<p align="center">
  <a href="https://aisciencenavigator.top/"><strong>🧭 Explore questions</strong></a>
  &nbsp;·&nbsp; <a href="https://aisciencenavigator.top/paper?lang=en"><strong>📖 Paper materials</strong></a>
  &nbsp;·&nbsp; <a href="https://huggingface.co/datasets/Jeryi/ai-science-navigator"><strong>🤗 Hugging Face dataset</strong></a>
  &nbsp;·&nbsp; <a href="#reproduce-the-analysis"><strong>🧪 Reproduce the analysis</strong></a>
</p>

![An open scientific atlas with a brass compass and a route across an engraved landscape.](docs/images/navigator-atlas.jpg)

AI Science Navigator finds scientific questions in the literature, reviews what AI and other methods have already achieved, and proposes a first research test grounded in the available evidence. Each question has a stable `item_id` linking its assessment, research plan and public dossier. [Explore a question about building-integrated hydrogen production](https://aisciencenavigator.top/?focus=a3_e36ab29f88e337761ad06742)

The library contains **24,349 assessed question records**. The reviewed analysis identified **2,780 candidates**, of which **2,623** could be assessed. For **1,073** of those questions, the literature supports a proposed AI output that could address the remaining research goal (**130**) or a specific subgoal (**943**).

## Load the question library

The [Hugging Face dataset](https://huggingface.co/datasets/Jeryi/ai-science-navigator) includes **23,266 public question records** across 24 fields. Each row contains the question, its readiness assessment, AI and overall scientific progress ratings, a proposed research route and a link to the evidence. The remaining 1,083 records are available as aggregate counts.

```bash
python -m pip install datasets
```

```python
from datasets import load_dataset

questions = load_dataset("Jeryi/ai-science-navigator", split="train")
print(questions[0]["question"])
print(questions[0]["question_url"])
```

The default `questions` table uses a single `train` split for all public records. To load the supporting references, pass `"contribution_evidence"` as the second argument to `load_dataset` and join on `item_id`.

## Reproduce the analysis

Use [software v1.2.0](https://github.com/Jeryi-Sun/ai-science-navigator/releases/tag/v1.2.0) with the v1.2.0 data archive. Extract the archive beside the software directory. It contains the numerical source tables and the assessments for the four execution studies. [Zenodo v1.2.0](https://doi.org/10.5281/zenodo.25184794) · [Download the final dataset](https://zenodo.org/records/25184794/files/ai-science-navigator-data-v1.2.0.zip?download=1) · [Question library mirror](https://aisciencenavigator.top/paper/download/data)

From the software directory, run the following command with Python 3.10 or later. It uses the standard library and works offline.

```bash
python3 scripts/reproduce_paper.py --data ../ai-science-navigator-data --output results.json
```

The output includes population counts, blind-review comparisons, planning effects and four execution studies. Compare `results.json` with the reference output. The data archive's `file_index.csv` maps each source table to its figure or supplementary table. [Reference output](examples/expected_manuscript_results.json) · [Results and verification](VALIDATION.md)

<details>
<summary><strong>Source tables by manuscript figure</strong></summary>

| Analysis | Source tables | Unit |
|---|---|---|
| Discovery and readiness (Figs. 1–2, S1) | `landscape/`, `progress/records.csv` | Question record |
| Remaining scientific goals (Figs. 3a–c, 3e, S2) | `progress/`, `landscape/case_sources.csv` | Candidate question and proposed AI output |
| Blinded review (Fig. 3d) | `blind_review/ratings.csv` | Question with two independent reviews |
| Research planning (Figs. 4, S3) | `planning/` | Proposal pair, question or question family |
| Execution (Figs. 5, S4–S5) | `execution/` | Micropile curve, salt-cavern observation, river site or acoustic region |

</details>

## Four execution studies

Each study evaluates a different scientific prediction. Open a protocol for its source data, evaluation split and reproduction commands.

Search the four questions by title, panel or identifier in the [case assessment table on Zenodo (v1.2.0)](https://zenodo.org/records/25184794/files/figure5_questions.csv?download=1). Each row links the assessed question to the specific task tested, its readiness and progress ratings, the proposed AI output, and the supporting publications and datasets. [Public question browser](https://aisciencenavigator.top/)

<table align="center">
  <tr>
    <td align="center" width="50%"><a href="experiments/README.md#micropiled-raft-fig-5--rq4"><img src="docs/images/micropiled-raft.png" width="104" alt="Cross section of a loaded micropiled raft"><br><strong>Micropiled rafts</strong></a><br>53 load–settlement curves</td>
    <td align="center" width="50%"><a href="experiments/README.md#salt-cavern-fig-5--rq4"><img src="docs/images/salt-cavern.png" width="104" alt="Underground salt cavern and access well"><br><strong>Salt caverns</strong></a><br>419 cases in 85 groups</td>
  </tr>
  <tr>
    <td align="center" width="50%"><a href="experiments/README.md#river-bedload-fig-5--rq4"><img src="docs/images/river-bedload.png" width="104" alt="River cross section showing sediment on the bed"><br><strong>River bedload</strong></a><br>134 river sites</td>
    <td align="center" width="50%"><a href="experiments/README.md#acoustic-emission-fig-5--rq4"><img src="docs/images/acoustic-emission.png" width="104" alt="Pressure vessel fitted with acoustic sensors"><br><strong>Acoustic emission</strong></a><br>39 regions on one vessel</td>
  </tr>
</table>

## Browse question assessments

```bash
python3 website/paper_site.py --data ../ai-science-navigator-data --port 8810
```

Look up an `item_id` to compare the original browser ratings with the reviewed analysis, inspect candidate membership and open the literature references. The original browser and the reviewed analysis report their own ratings and denominators. An integrated installation also links to the full question dossier. [Local question lookup](http://127.0.0.1:8810/paper) · [Website integration](website/README.md)

## Run the workflow

Install the live workflow on Linux with Python 3.10. Configure your own chat-completions endpoint, model identifier and OpenAlex credentials in a local environment file.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[analysis,test]'
cp .env.example .env
# Fill in the empty connection fields in .env.
python scripts/check_config.py --env-file .env
python scripts/run_pipeline.py --env-file .env --input-clusters examples/pipeline.filtered.json --max-items 1 --output-dir runs/example
```

The Question Discovery Agent, Evidence Collection Agent, Readiness Evaluation Agent, AI Solution Review Agent and Research Planning Agent implement the research workflow. A separate review records progress across scientific methods. The experiment guide includes data sources, splits, baseline methods and evaluation commands for the four execution studies. [Workflow and configuration](WORKFLOW.md) · [Experiment protocols](experiments/README.md) · [Examples and attribution](examples/README.md)

## Citation and licensing

Cite the software and dataset versions used. Preserve the question identifier and underlying literature citation when reporting a record-level result. Original software is licensed under MIT. The data archive documents the CC BY 4.0 license for original analysis tables and the terms of upstream datasets. [Citation metadata](CITATION.cff) · [License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
