# WITNESS results

The auxiliary objective predicted the last **exterior** increment without seeing it. We tested whether the resulting prediction error improved spatial recovery at unmeasured interior points. The [registered comparison](WITNESS_TEST.md) failed under both training budgets. The decision, all 62 methods, supplementary contrasts and training costs are in [the tables](report/witness/). The [prediction ledger](report/evidence/witness.json) was committed before unblinding.

| Budget | Witness | Per-panel minimum among 61 alternatives | Gain (%) | 95% paired interval (%) | Seed wins |
|---|---:|---:|---:|---:|---:|
| 135 s | 0.871129 | 0.866608 | −0.522 | [−0.753, −0.432] | 0/8 |
| 16,384 updates | 0.880845 | 0.877597 | −0.370 | [−0.592, −0.317] | 0/8 |

Lower centered error is better. The four panels have equal weight. Each contributes the ratio of summed centered RMS errors to summed centered target RMS. Uncertainty resamples trajectory clusters and paired training seeds. At gap 14 the relative gains were −0.646% and −0.647%. The minimum over alternatives is an evaluation envelope. Its method may change across panels and bootstrap draws.

The comparison with a positive-gain-only head favored Witness by 5.85% and 5.84%. The gains against our DeepONet implementation were 2.25% and 3.03%. Removing the external prediction loss improved the point estimate on both clocks. Witness gained −0.177% and −0.119% against NoWitness and won two seeds out of eight on each. Allowing a change of direction appears useful. These results give no support to attributing that benefit to the external prediction objective. A good predictor on observed sites can still leave the signed direction of the interior response ambiguous.

The Wave and Plume files use distinct runs or rows from previously studied families. Rolls is a controlled simulation. Interface3D uses a single section of a 3-D flow. The intervals condition on these panels and their grouping. No conclusions about unseen physics in general follow from these four tests.
