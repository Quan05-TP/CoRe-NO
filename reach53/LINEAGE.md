# Correction to the acoustic trajectory history

**Frontier cannot count as a fresh acoustic holdout.** The original check counted repeated initial arrays, block hashes and row identities within the history supplied to it. That history omitted earlier selections. A wider ID audit after scoring found previous selections of all 300 acoustic trajectories in Frontier, and at least 160 of the 200 acoustic trajectories in APERTURE. The integrity hashes, choices, nominal confidence intervals and negative results remain unchanged. The original eligibility flags only describe the scope of the original check. They do not certify project-wide independence.

| Experiment | File | Recorded earlier | Evidence |
| --- | --- | ---: | --- |
| Frontier | Inclusions test 36 | 100/100 | [Earlier ID ledger](../observatory/h11/inventory.json) |
| Frontier | Maze test 18 | 100/100 | 96 in the ledger and 4 in the [H11 selection](../observatory/h11/results/selection.json) |
| Frontier | Discontinuous test 18 | 100/100 | [H15](../observatory/h15/DATA.md) main and supplement. All 100 startup pressure hashes also match. |
| APERTURE | Inclusions validation 35 | 100/100 | Earlier ID ledger |
| APERTURE | Maze validation 16 | 60/100 | 28 H11 and 32 [H12](../observatory/h12/results/selection.json) |

The audit identifies episodes by dataset, split, chunk and row. An episode can recur with a different time interval, spatial extraction or endpoint. This is evidence of earlier exposure in the research program. It does not demonstrate that hidden test labels were inputs to optimization. The Frontier and APERTURE fits use simulated training data. Previous exposure still matters for model development, hyperparameter choices, and evaluation design.

**How to use this evidence.** Keep all panels in every reported score. Treat comparisons on these cohorts as retrospective. This correction also applies to the [disjoint calibration diagnostic](DISJOINT.md), which already labels the reuse. Validation chunks 32, 33 and 34 of Inclusions are also in the earlier ledger and affect FORK, CENTER and SCALE respectively. A project-wide fresh test must use new trajectories and reject previously registered IDs before extraction. The 208 other Frontier records were outside this acoustic audit. This document does not certify their novelty or declare them an independent replacement subset.

[Code](lineage.py) · [APERTURE audit](report/lineage/split53a.json) · [Frontier audit](report/lineage/split54a.json)

Run `python -m reach53.lineage OUT ROOT observatory -` with ROOT/split53a and ROOT/split54a containing the original proof files. This reproduces the ID counts without pressure fields. The last argument may be changed to the private history directory containing h15/audit/Acoustic.json, MoreWave.json and Maze.json to check the H15 startup hashes. A zero in identical_start for a panel without a matching H15 record means no such comparison was available. The original H15 selection code uses all 100 rows of each named file across its two disjoint stages.
