# Real samples and selection rules

All scientific samples below are subsets of observed project artifacts. Test-only
synthetic objects in `tests/` are used for software assertions, not research results.

| File | Source and selection | Units / grouping / split |
|---|---|---|
| `pipeline.filtered.json` | One previously screened Atmospheric Science question from the production input, original rank 135 and topic T11333 | Question and supporting source identifiers retained; discovery already performed |
| `micropiled_curves.csv` | First six complete curves in the canonical Geosciences Appendix A1 source table; Elsawwaf and El Naggar (2025), DOI 10.3390/geosciences15040120 | 28 dimensionless rows; six `curve_id` groups; first four sorted IDs train, last two test in the example |
| `acoustic_emission.csv` | First four sorted regions from the frozen COPV split; first eight reference and eight query rows per region | 64 events; arrival times in seconds; original region, event row, sensor indices and roles retained |
| `salt_metrics.csv` | First six per-seed rows from the scalar419 candidate artifact | Two seeds × three models; normalized MAE and original target metrics; no raw upstream observations |
| `bedload_paired_sample.csv` | First 30 rows of the frozen V12 paired per-site comparison | Site identity, row count, log10 MAE/RMSE and signed error; metrics only |
| `rq3_model_effects.csv` | Six actual model-level E2–E0 effects from the frozen Fig. 4 export | One effect per generator; example bootstrap uses models as units |
| `rq3_generations.jsonl`, `rq3_judge_scores.jsonl` | Two questions with complete E0–E3 generations from M05 and two independent assessments per generation | 8 generations, 16 scores; question, generation and assessor pairings preserved using public identifiers |
| `rq3_public_input.jsonl` | First public item in the corrected frozen maturity benchmark (26 July 2026) | Research question and maturity evidence, without hidden outcome labels; separate from the archived two-item evaluation sample |
| `solved_floorplanning.json`, `general_question.jsonl` | Existing source-grounded floorplanning and Ar2+ canaries | Additional manually curated software input fixtures, not evaluation datasets |

These subsets were selected for execution checks, not to estimate the paper's effect
sizes. The archived two-item RQ3 slice can have a different effect direction from the
full study. Full data and original grouping manifests are required for paper claims.

Micropile data are attributed to Ahmed Elsawwaf and Hany El Naggar,
[Load–Settlement Modeling of Micropiled Rafts in Cohesive Soils Using an Artificial Intelligence Technique](https://doi.org/10.3390/geosciences15040120),
Geosciences 15, 120 (2025), CC BY 4.0. The sample is a dimensionless reconstruction
of Appendix A1, with source labels added; retain that attribution when sharing it.

Acoustic data are attributed to David Blaha, Denis Bogomolov, Sina Zolfagharysarav,
Nicola Testoni and Alessandro Marzani,
[AE data (Hsu-Nielsen tests) from overwrapped composite pressure vessel type-IV](https://doi.org/10.17632/ndwr9vb53p.1),
Mendeley Data, v1 (2025), CC BY 4.0. Changes are event admission, centering arrival
times, reference/query assignment and subsetting. The applicable license is
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Salt, bedload and RQ3 summary records are project-produced research outputs;
upstream data ownership is unchanged. See [third-party notices](../THIRD_PARTY_NOTICES.md)
and [full experiment commands](../experiments/README.md).
