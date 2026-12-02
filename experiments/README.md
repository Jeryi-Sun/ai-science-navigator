# Data preparation and paper experiments

Run these commands from the repository root in Python 3.10. Install
`python -m pip install -e '.[experiments,test]'` first. Use new output directories.
The code keeps the original statistical units: curves, salt parameter groups,
river sites and acoustic regions. Random row splitting is not an equivalent protocol.

## Small real-data checks

```bash
python scripts/run_examples.py --output-dir runs/examples
python scripts/prepare_salt_data.py --output-dir data/salt
python scripts/run_examples.py --salt-data data/salt/materialized \
  --output-dir runs/examples-with-salt-training
```

The first command fits the micropile residual model and training-only routing gate,
evaluates acoustic representations, recomputes paired bedload statistics, aggregates
salt metrics, and runs the RQ3 evaluator on archived two-judge records. The second
example also trains the original salt ExtraTrees model on a group-disjoint subset.
Every example output is labelled `sample_only`. See [sample provenance](../examples/README.md).
Download failures are errors; `--source-docx` accepts a previously downloaded official
salt appendix. No upstream salt file is included in this distribution.

## Micropiled raft: Fig. 5 / RQ4

Sources: Elsawwaf and El Naggar, [Geosciences 15, 120 (2025)](https://doi.org/10.3390/geosciences15040120),
and [Scientific Reports (2026)](https://doi.org/10.1038/s41598-026-54119-6).
Download the Geosciences article PDF and the Scientific Reports numerical supplement
(DOCX) from their publishers. Preserve the originals. Install Poppler's `pdftotext`
command for appendix extraction. Do not replace the canonical curve reconstruction
with a random row split.

```bash
python experiments/micropiled_raft_ai/scripts/build_canonical_dataset.py \
  --scirep-docx data/micropile/scirep_supplement.docx \
  --geosciences-pdf data/micropile/geosciences.pdf --output-root data/micropile/canonical

python experiments/micropiled_raft_ai/scripts/run_repeated_seed.py \
  --dataset data/micropile/canonical/canonical_dimensionless.csv \
  --fold-manifest data/micropile/canonical/fold_manifest.json \
  --data-manifest data/micropile/canonical/data_manifest.json \
  --output-root runs/micropile/base-20260716 --seed 20260716 --thread-count 4

python experiments/micropiled_raft_ai/scripts/run_local_trust_gate.py \
  --dataset data/micropile/canonical/canonical_dimensionless.csv \
  --fold-manifest data/micropile/canonical/fold_manifest.json \
  --data-manifest data/micropile/canonical/data_manifest.json \
  --base-run-root runs/micropile/base-20260716 --protocol repeated \
  --output-root runs/micropile/gate-20260716 --seed 20260716 --thread-count 4
```

Repeat the seed run using the seeds in the generated frozen fold manifest; aggregate
with `aggregate_local_trust.py` and explicit `--run-root`/`--seed` pairs.
`run_source_holdout.py` creates the source-transfer base run; apply the same gate
with `--protocol source_holdout`. `run_external_field_validation.py` takes explicit
`--field-curve` and `--field-manifest` inputs from `extract_han_ye_figure8.py`.
Those external digitized curves are separate from the bundled six-curve sample.
The source-holdout result constrains the claim; a within-source improvement does
not establish general field transfer. Outputs include predictions, curve metrics,
selection records, gate decisions and a failure ledger.

## Salt cavern: Fig. 5 / RQ4

Obtain the appendix from the [authors' repository](https://github.com/WangMeng0734/Stability-Prediction-of-Energy-Storage-Salt-Caverns).
The repository has no explicit license in the inspected snapshot. This release
contains our adapters and aggregate results, not the upstream DOCX/XLSX or HOA code.

```bash
python scripts/prepare_salt_data.py --output-dir data/salt
python experiments/salt_cavern_geomech_ai/scripts/reproduce_scalar_419_baselines.py \
  --materialization-dir data/salt/materialized --out runs/salt/baselines \
  --seeds 20260741 20260742 20260743 --outer-splits 5 --inner-splits 3
python experiments/salt_cavern_geomech_ai/scripts/run_scalar_419_candidate.py \
  --materialization-dir data/salt/materialized --baseline-dir runs/salt/baselines \
  --out runs/salt/candidate --seeds 20260741 20260742 20260743 --outer-splits 5
```

The formal candidate requires all 419 cases, the original 85 connected groups and
the same-protocol random-forest baseline. It fails if those contracts do not match.
Outputs include predictions, fold audits, per-seed scores and paired group statistics.
The exact upstream HOA adapter is optional and requires separately obtained upstream
code; see `reproduce_scalar_419_exact_hoa.py --help`. The paper comparison does not
claim external field superiority.

## River bedload: Fig. 5 / RQ4

The [Hosseiny et al. data archive](https://doi.org/10.5281/zenodo.7641313) contains
`Hosseiny et al_Supplemental_Data_Tables.xlsx`. The corresponding paper is
[Earth Surface Dynamics 11, 681–693](https://doi.org/10.5194/esurf-11-681-2023).
The full workbook has 8,117 observations from 134 sites. The former final 27 sites
had already been examined before V11: pooled V11/V12 results are reused-data
cross-validation, not independent final confirmation.

```bash
python scripts/prepare_bedload_data.py --output-dir data/bedload
# If the archive is unavailable, supply your downloaded official workbook:
# python scripts/prepare_bedload_data.py --workbook /path/to/workbook.xlsx --output-dir data/bedload

# Runtime check on 20 real sites with the original nested model-selection grid:
python scripts/run_examples.py --bedload-data data/bedload --output-dir runs/bedload-small

python experiments/bedload/candidate_v11_pooled_134_nested_cv/run_v11_pooled_nested_cv.py \
  --workbook data/bedload/observations.xlsx \
  --source-fold-manifest data/bedload/source_fold_manifest.csv \
  --pooled-outer-fold-manifest data/bedload/pooled/pooled_outer_fold_manifest.csv \
  --v8-metrics experiments/bedload/protocol/v8/metrics.json \
  --v8-protocol experiments/bedload/protocol/v8/screen_protocol_v8.json \
  --v8-code experiments/bedload/archive_v8/screen_v8_metric_aligned_calibration.py \
  --v6-metrics experiments/bedload/protocol/v6/metrics.json \
  --v10-metrics experiments/bedload/protocol/v10/metrics.json \
  --protocol experiments/bedload/protocol/v11/frozen_protocol_v11.json \
  --run-config experiments/bedload/protocol/v11/frozen_run_config_v11.json \
  --output-dir runs/bedload/v11

python experiments/bedload/candidate_v12_published_baseline_closure/run_v12_baseline_closure.py \
  --protocol experiments/bedload/protocol/v12/frozen_protocol_v12.json \
  --workbook data/bedload/observations.xlsx \
  --fold-manifest data/bedload/pooled/pooled_outer_fold_manifest.csv \
  --candidate-predictions runs/bedload/v11/predictions.csv --output-dir runs/bedload/v12
```

Add `--preflight-only` to the V11 command for an integrity and fold check before
fitting. The V11 run configuration records the expected digests of the distributed inputs
and analysis code. The preflight also checks the observation and fold assignments.

The official ANN comparator additionally requires `python -m pip install -e '.[ann]'`:

```bash
python experiments/bedload/candidate_v12_published_baseline_closure/run_v12_official_ann.py \
  --protocol experiments/bedload/protocol/v12/frozen_protocol_v12.json \
  --workbook data/bedload/observations.xlsx \
  --fold-manifest data/bedload/pooled/pooled_outer_fold_manifest.csv \
  --output-dir runs/bedload/v12 --epochs 600 --batch-size 1200
python experiments/bedload/candidate_v12_published_baseline_closure/finalize_v12_baseline_closure.py \
  --protocol experiments/bedload/protocol/v12/frozen_protocol_v12.json --output-dir runs/bedload/v12
```

Frozen V5–V10 method-development and negative-control code is retained for provenance.
V11 consumes the archived V6/V8/V10 selection summaries distributed with the protocol, so rerunning
all exploratory searches is not required. Full baseline closure is substantially
more expensive than the bundled 30-site error-statistics example. The ANN dependency
is optional and its historical environment may be needed for exact floating-point replay.

## Acoustic emission: Fig. 5 / RQ4

Download version 1 of [Blaha et al.'s COPV dataset](https://doi.org/10.17632/ndwr9vb53p.1)
using the dataset page's Download All action. It includes HDF5 arrivals/waveforms and
Vallen `.pridb` acquisition metadata. Keep the complete ZIP for the admission gate.

```bash
python scripts/run_acoustic.py --archive data/COPV_v1.zip --output-dir runs/acoustic
```

This executes the frozen identity, clock and exact-copy checks, reconstructs the
reference/query split, and evaluates the representations over 39 admitted regions.
The wrapper only makes the archive and output locations explicit; admission rules
and the evaluation algorithm are unchanged. The four-region bundled sample evaluates
the saved event split and does not rerun raw-waveform admission.

## RQ1–RQ3 analyses

For descriptive RQ1/RQ2 counts, supply the three matching, flattened frozen JSONL
files with the same `item_id` set. To reproduce the paper's counts these must be
the reviewed AI and evidence-integrated General records, not the raw independent
reviews. The count script does not perform that adjudication:

```bash
python scripts/analyze_landscape.py --agent3 data/ranked.jsonl \
  --solved data/solved.jsonl --general data/general.jsonl --output runs/landscape.json
python -m aiproblem_founder benchmark r5-stats \
  --generations examples/rq3_generations.jsonl --scores examples/rq3_judge_scores.jsonl \
  --output-dir runs/rq3-archived-example
```

The second command reruns evaluation from two real archived items, all four E0–E3
conditions, and two distinct judges. It does not call new judges or reproduce the
119/71/72-item paper analyses. `scripts/run_examples.py` also exports this calculation.

The frozen post-retrieval evidence-integration protocol and input/output tools are
in `papers/analysis/general_ai_integration_20261006/`. Set
`AIPROBLEM_INTEGRATION_BASE` to the original complete frozen release and
`AIPROBLEM_INTEGRATION_WORK` to a new work directory, then run `prepare_inputs.py`.
Apply the record-level protocol to the retained evidence. The validator checks completed
reviews with `validate_outputs.py --complete`. The integrated general rating is the
larger of the independent general rating and the reviewed AI rating.

To generate a real one-item proposal using your configured model:

```bash
python -m aiproblem_founder benchmark r5-generate --env-file .env \
  --dataset examples/rq3_public_input.jsonl \
  --source-protocol papers/Result/R5-method-proposal/source_protocol.yaml \
  --condition E0 --model EXACT_MODEL_ID --limit 1 --natural-json \
  --output-dir runs/rq3-new-generation
```

The full planning evaluation uses question, evidence and outcome layers with
condition assignments and pre-cutoff literature packets. Use `r5-score --help`
for judge panels and `r5-stats --help` for paired analyses. The analysis dataset
contains the completed comparisons for the 119 questions, the 71 questions with
resolved reference decisions and the 72 question families used to assess executability.

The semantic-analysis module reads a taxonomy and explicitly selected input runs.
Edit `analysis/agent123_pipeline/config/release.example.json` to specify paths, then run
`python -m analysis.agent123_pipeline validate --config YOUR_CONFIG.json` before
`build --config YOUR_CONFIG.json --snapshot-id YOUR_SNAPSHOT`. The original discovery
inventory and the final 24,349-question cohort have different denominators.

## Computational resources

The small numerical examples use one CPU worker for fitting. Full nested model
selection and repeated-seed comparisons can take many CPU hours. Allow additional
disk space for publication PDFs and the original acoustic archive. Live data
retrieval and model calls use the credentials configured by the operator.
