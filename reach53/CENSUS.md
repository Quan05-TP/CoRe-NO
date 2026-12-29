# Census | New trajectory protocol

This prospectively specified experiment follows the [wider ID audit](LINEAGE.md). Only archive metadata, including time coordinates, were checked before this data commitment. Curate and seal the measurements and answers separately. Freeze the method, baselines, budgets and decision criteria in a separate commitment before reading the pilot packets. Retain every result, including failures.

## Source sampling

Use 568 records in six panels. The counts below refer to each of the three distances. All IDs and revision hashes are fixed in [census_data.py](census_data.py). No user of the labels or measurements may choose a different source row to repair a poor result.

| Panel | Field and file | Rows | Frames | Windows | Statistical unit |
| --- | --- | --- | --- | ---: | --- |
| Scatter | [The Well inclusions](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_inclusions), train 8 | 0–98 | 44–50 | 2,673 | 99 episodes |
| Maze | [The Well maze](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_maze), train 10 | 0–99 | 94–100 | 2,700 | 100 episodes |
| Jump | [The Well discontinuous](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_discontinuous), train 8 and 9 | Odd rows in each file | 44–50 | 2,700 | 100 episodes |
| Plume | [PDEArena smoke](https://huggingface.co/datasets/pdearena/NavierStokes-2D), test, 20 seeds in PLUMES | 0–7 | 5–11 | 2,400 | 20 files |
| Rolls | Convection source with new coefficients and starts | All | APERTURE times | 3,456 | 24 coefficient pairs |
| Elastic | [The Well viscoelastic instability](https://huggingface.co/datasets/polymathic-ai/viscoelastic_instability), train EIT and CAR | All 28 and 33 segments | Clock rule below | 2,196 | 2 whole files |

Use the pressure field in all four pressure panels. In Elastic, many segments have nonmonotone time coordinates and segments can belong to the same long run. For each row select the start closest to index 24 in 10–44 with six consecutive steps within 0.01 of one, breaking ties toward the earlier index. Reject overlapping evaluation intervals within each file. Treat transfer to Elastic as a **descriptive external stress test**. Two source runs cannot establish population replication. Preserve Elastic in the report, with a separate equal-four-family summary. The primary three-family macro gives acoustics, smoke and Rolls one third each, splitting the acoustic weight equally. This matches [Frontier](FRONTIER_TEST.md) across the five comparable panels. Also report the public-only mean across acoustic and smoke families. No official leaderboard is involved. A public file labelled train is used exclusively as held-out evaluation data here.

Use pitches 1, 3 and 6 for pressure, 1 and 3 for smoke. Use the same centered increment, full increment, gap 14 primary and gaps 4 and 8 secondary, six purchases and 27 plus 48 measurement budget as in Frontier. The 16,125 windows per gap include multiple time windows, pitches and locations per episode. Resample paired clusters, never individual windows. Use the same test for all six panels and publish all comparisons. Neither a pitch nor an equation ID is passed to a model.

Rolls uses Ra in {39500,64500,93400,137600,183500,202500} and Pr in {1.115,1.735,2.475,3.28} with two initializations per pair. In lexicographic order use seed 22437083 + 1973 i. Retain the 5% relative increment discrepancy limit for refinements of cases 2 and 42. All readers share training access to a related solver. This tests parameter shift.

## Audit before use

Exclude the older ledger, H11, H12 and H15 selections and earlier train runs through Frontier. H19 used only the even rows of Jump 8 and 9. Check each selected acoustic ID against that expanded ledger **before field reads**. Check known simulation seeds, file identities, prior initial arrays and block hashes including both preceding splits before release. Preserve the provenance hashes and clock intervals. Reject a new-holdout claim on collisions or failed resolution checks. The historical register may be incomplete. Absence of a recorded match cannot establish independence from arbitrary external pretraining. Training uses controlled simulations only.
