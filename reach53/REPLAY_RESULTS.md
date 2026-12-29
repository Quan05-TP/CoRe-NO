# What the historical controls change

This [retrospective analysis](REPLAY.md) returns to the original six panels. It uses the same archived information and stored training checkpoints. These data helped motivate the newer variants. None of the comparisons here qualify as fresh validation. All three reports bind the original result digest and the prediction ledger. The original primary decision remains unchanged.

## Relative reduction in centered error

Positive entries favor RelayPlain. The percentages below refer to the mean of the six panel risks. Each cell uses the indicated baseline. The envelope selects a rival separately within each panel. Trace uses fixed rules with no training. It is an information-matched reference, with a separate compute profile.

| Baseline | 135 seconds | 16,384 updates | Timed at distance 14 | Fixed steps at distance 14 |
|---|---:|---:|---:|---:|
| [DeepONet adaptation](report/replay/later/contrasts.csv) | +2.154% | +2.391% | +0.780% | +0.897% |
| [Expanded envelope](report/replay/later/contrasts.csv) | −0.354% | −0.565% | −0.144% | −0.286% |

* The new evaluation includes 22 readers added later. Reference replications of RelayPlain and NoProduct differed by at most 8.31 × 10⁻¹⁰ in the checked risks. The [checks](report/replay/later/checks.csv) cover all panels and both clocks. Against DeepONet the original nominee won eight seeds in each cell above. Against the expanded envelope it won zero in each cell.
* Against [TraceJ0](report/replay/trace/contrasts.csv) the gains over all primary layouts were 24.95% [23.51, 26.63] and 24.02% [22.56, 25.72]. The geometric and duration conventions are documented in the protocol. TraceJ0 fixes a radial rule in the earlier analytical comparator. The corrected version matters greatly on Cross, where four original precision matrices were indefinite. For Layer on Cross it lowered spatial error from 2.43982 to 0.66312. The same comparison on the primary layouts is 1.58490 versus 1.57900. Keep the corrected and original curves separate.
* For Layer at the timed checkpoint, primary spatial error was 0.70006 for RelayPlain and 0.80603 for AKR. At distance 14 their respective errors increased to 0.91182 and 0.97709. The zero prediction has risk one. Beating kernel regression at this distance leaves much of the target spatial pattern unexplained.
* Replacing measured durations with nominal ones on [Planet](report/replay/clock/durations.csv) changed the main RelayPlain errors by +0.000097 and +0.000086. Both paired intervals include zero. This rules out a large discrepancy from that particular timestamp convention on these data. It does not test whether a different sampling cadence would help.

The gap to the strongest alternatives depends on the comparison group. The task rewards learning directional information that the frozen priors fail to extrapolate, yet the particular decomposition into reader components remains unproven.
