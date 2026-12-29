# Transfer | What happened on the four public archives

[Predeclared cohort](TRANSFER.md) · [Source revision and row digests](report/transfer/proof/manifest.json) · [Evaluation](report/transfer/decision.json) · [Reproduction](TRANSPORT_RUN.md)

**Frozen transfer failed.** Origin beat adaptive kernel regression on the three-family average. Its advantage over Trace was uncertain, and it lost to a single shared competitor as well as to specialists. Its paired selector Floor did not demonstrate a gain from matching purchases to individual cases.

The four archives come from the [Poseidon project](https://github.com/camlab-ethz/poseidon). We use a custom inverse problem on 384 previously unused rows, with 1,440 views per task per distance. We use the scalar or first stored channel as specified in the [design](TRANSFER.md). The [official forward task](https://arxiv.org/abs/2405.19101) has different inputs and targets. All methods were adapted to the same exterior interface. This comparison measures neither the original forward leaderboard nor performance on an arbitrary new physical law.

## Main endpoint

Every reader saw exactly the same 27 pilot and 48 subsequent measurements on each paired trial. Every learned selector faced the same frozen reader, Origin. The [lock](report/transfer/proof/locked.json) and [ledger](report/transfer/proof/costs.csv) match [Origin's ledger](report/origin/proof/costs.csv) across 416 reader fits and 512 policy fits. No training took place on the new panels. The [seal](report/transfer/proof/sealed.json) covers all 3,384 files. The final cohort met the design without replacement after a data-pipeline correction.

At distance 14 the score is the sum of within-window centered RMS errors divided by the corresponding sum of target magnitudes. A zero spatial change scores 1. Each panel contributes once to the mean with weights 1/3, 1/3, 1/6 and 1/6, in the order below. Both clocks refer to earlier training. All entries are shown as time-limited / update-matched.

| Task | Origin | Rank of 66 | Best competitor | Competitor |
| --- | ---: | ---: | --- | ---: |
| Allen–Cahn | 1.03203 / 1.03003 | 13 / 11 | Zero / Zero | 1.00000 / 1.00000 |
| Forced Kolmogorov flow | 0.97581 / 0.97939 | 2 / 3 | NoRadius / NoAtom | 0.97567 / 0.97853 |
| Richtmyer–Meshkov | 1.00973 / 1.00810 | 56 / 43 | Zero / Zero | 1.00000 / 1.00000 |
| Rayleigh–Taylor | 0.93894 / 0.95852 | 24 / 42 | OddGraph / Senseiver | 0.73743 / 0.75152 |
| Family mean | 0.99406 / 0.99758 | 11 / 17 | Senseiver / Senseiver | 0.97986 / 0.97706 |
| Equal task mean | 0.98913 / 0.99401 | 18 / 26 | OddGraph / Senseiver | 0.95546 / 0.95228 |

Source [shared method ranks](report/transfer/shared.csv). A single model per mean is a deployable reference. Taking a different best competitor per panel defines a more stringent envelope. Confidence intervals recompute the latter per bootstrap, preserving each original record and the shared seed draws. All estimates and intervals below are percent error reductions. Negative values favor the reference.

| Contrast | 78 s | 16,384 updates | Seed wins |
| --- | ---: | ---: | ---: |
| Origin vs AKR | +1.369 [0.572, 2.156] | +1.088 [0.390, 1.816] | 8 / 8, 8 / 8 |
| Origin vs Trace | +1.138 [−0.123, 2.309] | +0.800 [−0.363, 1.897] | 8 / 8, 8 / 8 |
| Origin vs Zero | +0.594 [−0.546, 1.635] | +0.242 [−0.798, 1.197] | 7 / 8, 7 / 8 |
| Origin vs panel envelope | −4.844 [−6.189, −3.742] | −4.851 [−6.288, −3.811] | 0 / 8, 0 / 8 |
| Floor vs matched frequency | −0.059 [−0.228, 0.097] | −0.109 [−0.264, 0.047] | 3 / 8, 3 / 8 |

[Time results](report/transfer/time/gap14/comparisons.csv) · [Fixed-update results](report/transfer/fixed/gap14/comparisons.csv). Seed wins alone ignore variation across trajectories. The intervals are conditional on the four archives, not a distribution of new laws. Floor placed 31st and 34th of 53 deployable choices. Its improvement over a fixed Even design can be explained without an advantage from assigning designs to cases. Full uncentered error was 0.895 and 0.900, while centered error was near 1. Learning the patch mean does not guarantee recovering a spatial pattern.

## What broke

In Gravity the deficit against the best competitor exceeded 27% in both budgets. At native pitch the leading two spatial modes had cosine 0.312 and amplitude ratio 0.222, compared to 0.606 and 0.553 for OddGraph under the time cut. Even an oracle scalar only lowered the **two-mode squared error** from 0.911 to 0.902. At pitch 3 the cosine was 0.050. [Geometry table](report/transfer/geometry.csv). The near-zero benefit of scalar rescaling points to an alignment error. It cannot determine if the cause is limited training support or missing observations.

The subsequent [diagnostic](gradient_probe.py) used the released outcomes for development. It suggested testing a direct derivative continuation with a switch for cases where it fails. See [the follow-up design](TRANSPORT.md). Its findings do not change these transfer scores.
