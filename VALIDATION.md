# Reference results

Run `scripts/reproduce_paper.py` on the analysis archive and compare its JSON output with the reference file. The calculation uses the Python standard library. [Reference output](examples/expected_manuscript_results.json)

| Computation | Result |
|---|---|
| Full cohort and public/grouped reconstruction | 24,349 assessments, 5,642 A/B records, 12,579 with low feedback scores, 17,030 enabling-condition routes |
| Manuscript progress and questions AI could help advance | 24,260 paired assessments and 2,780 candidates. Of 2,623 assessable candidates, 1,073 had literature support for the proposed AI output to address the remaining goal (130 questions) or a specific subgoal (943). |
| Blind review | Both readers supported immediate start on 4/18 versus 1/18 questions. All five differences favoured the screened group. Within-domain exact one-sided permutation probability 0.0348181995. |
| Proposal evaluation | 714 pairs, 362 expert-reviewed. Agreement counts were 327 and 344, with κ of 0.74328 and 0.91499. |
| Startup decision | Mean balanced-accuracy change 0.1190201 from the 71-question human reference. Archived 95% interval 0.06103 to 0.17328. |
| Executability | Six-model mean E2 minus E0, E1 and E3 effects of 0.077691, −0.014178 and 0.429905. The three Holm-adjusted model sign probabilities are 0.09375, 0.21875 and 0.09375. |
| Execution | Relative errors fell by 38.05795% for micropiles, 23.26318% for salt caverns and 4.94585% for bedload. Acoustic region accuracy improved by 29.34127 percentage points. |
