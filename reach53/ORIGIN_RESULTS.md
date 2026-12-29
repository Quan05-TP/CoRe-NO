# Origin | Choosing when to return a flat spatial response

[Design](ORIGIN.md) · [Estimator](ORIGIN_METHOD.md) · [Commands](ORIGIN_RUN.md) · [Complete results](report/origin/decision.json) · [Checksummed predictions](report/origin/proof/sealed.json)

**The data passed the prespecified eligibility checks. The joint transfer and acquisition criterion failed.** Origin placed second of 66 on the primary three-system average under both budgets. NoRadius, an ablation that shares its directional correction across radii, was slightly better on both. All four task panels had other winners. On the two public primary tasks there was little signal beyond predicting no centered change.

### Experiment

There were 313 source records, 8,736 windows per distance and 3,384 prediction files. The two refinement discrepancies were below 0.9%. The [split](report/origin/proof/manifest.json) excludes previously registered trajectory, start and block identities. Some Plume files recur across cohorts with different rows. Elastic has just five source files also used in Path and remains descriptive. Rolls uses a simulator family seen in training. This is internal replication within known systems. No label-based selection on this cohort was permitted.

All trained readers used the original simulation bank and paired sample sequences. There are 416 entries for readers, including 64 new fits, and 512 new policy fits in the [ledger](report/origin/proof/costs.csv). The two matched reader checkpoints are 78 A800 seconds and 16,384 updates. Policies get a separate 24 seconds and 8,192 updates per seed and reader clock. Frequentist comparisons use 10,000 paired seed and cluster draws. Initial training and inference costs are distinct. Analytic rules have no training cost and input-dependent runtimes differ. Treat the intervals as conditional on the tasks, without multiplicity adjustment.

### Same measurements

Apply [Floor's saved decisions](report/origin/proof/locked.json) to every reader. Each entry at gap 14 reports summed centered RMS relative to a flat prediction, rank, and best alternative. Smaller is better. The first three panels are weighted equally. See the [complete list of ranks](report/origin/shared.csv).

| Panel | Time | Updates |
| --- | --- | --- |
| Maze | 1.001049 · 4 · Zero | 1.001345 · 12 · Zero |
| Plume | 0.997634 · 23 · NoChart | 0.997108 · 13 · OnePoint |
| Rolls | 0.915229 · 4 · MeanShell | 0.924874 · 2 · NoRadius |
| Elastic, descriptive | 0.202836 · 45 · Clean | 0.214805 · 39 · Clean |
| Primary macro | 0.971304 · 2 · NoRadius | 0.974442 · 2 · NoRadius |
| Public primary | 0.999342 · 7 · OneSweep | 0.999226 · 10 · Census |

On a fixed Even array Origin also ranked second with errors of 0.971717 and 0.974414. With Floor its ranks at gaps 4 and 8 were 16 and 8 under time, 20 and 9 under updates. Pooled ranks were 7 and 14. The two public panels together had uncentered errors 1.00279 and 1.00144 at gap 14. The small spatial improvement relative to zero did not carry over to the full signal.

Percentage reduction in macro error against the same acquired data. Positive is better for Origin. The envelope can change the comparator in every panel and draw. It has privileged hindsight about which method to deploy in which system.

| Comparator | Time [95% interval] | Updates [95% interval] |
| --- | ---: | ---: |
| Trace | +3.631 [2.478, 5.114] | +3.365 [2.290, 4.746] |
| AKR | +1.807 [1.210, 2.525] | +1.456 [0.940, 2.074] |
| DeepONet | +1.271 [0.939, 1.671] | +0.924 [0.637, 1.262] |
| ExternalAndKernel envelope | +0.618 [0.335, 0.893] | +0.438 [0.172, 0.707] |
| FieldStep | +0.184 [−0.148, 0.484] | +0.185 [−0.049, 0.408] |
| Census | +0.092 [−0.137, 0.325] | +0.009 [−0.174, 0.195] |
| NoAtom | +0.072 [0.004, 0.147] | +0.053 [−0.002, 0.124] |
| SameLine | +0.198 [0.033, 0.381] | +0.088 [−0.032, 0.230] |
| NoRadius | −0.039 [−0.188, 0.104] | −0.070 [−0.192, 0.067] |
| All other readers, per panel | −0.191 [−0.554, −0.053] | −0.124 [−0.343, −0.029] |

The three main external references and the prelisted ExternalAndKernel group lost to Origin on all eight seeds at both clocks. The latter group excludes the newer masked Fourier and graph controls. They are retained in the full pool. The full envelope beat Origin on every paired seed at both clocks. [Time comparisons](report/origin/time/gap14/comparisons.csv) · [Update comparisons](report/origin/fixed/gap14/comparisons.csv)


### What the flat option did

In Maze the initial prediction had errors 1.00863 and 1.00873. Setting the centered estimate to zero occurred on 81.81% and 80.22% of instances averaged over seeds, covering 78.54% and 77.55% of the summed target norm. Relative to keeping the initial prediction on those instances, flat output saved 0.00547 and 0.00492 in overall normalized units. The total savings of the refiner were 0.00758 and 0.00738. Most improvement was therefore suppressing a bad guess. The retained predictions still had spatial errors 1.00489 [0.99769, 1.01431] and 1.00599 [0.99848, 1.01654] relative to their own signal. These calculations provide no proof that the suppressed signal was fundamentally unrecoverable.

In contrast, the time-matched thermal score moved from 0.92071 to 0.91523 with only 1.12% flat. The paired improvement interval [−0.00142, 0.01151] still included zero. Elastic is a direct counterexample to universal benefits from refinement. Its error went from 0.16015 to 0.20284 under time, and 0.16099 to 0.21481 under steps, with no suppressed examples. These are within-reader diagnostics on five files. Results are [tabulated by pitch](report/origin/audit/span.csv) and [with intervals](report/origin/audit/scores.csv).

### Which observations were worth buying?

With Origin held fixed, Floor ranked 21/53 and 25/53. Its gains against Even were +0.0425% [−0.0552, 0.1511] and −0.0029% [−0.0959, 0.0895]. Compared with randomizing the observed action frequencies within a panel and distance, gains were +0.0220% [−0.0499, 0.0959] and +0.0051% [−0.0616, 0.0748]. The absolute matching contributions were 0.000213 and 0.000050. With all outcomes revealed there was 0.04697 and 0.04284 of hindsight opportunity relative to Even. That information is unavailable to the pilot. The [conditional effects audit](report/origin/audit/values.csv) therefore supports no claim of improved sample-specific acquisition at the primary distance.

These results leave three open questions. Can external data supply an estimate of propagation direction on previously unseen media? Can the reader retain very strong increments without attenuating them? Can a strategy decide which additional measurements are useful using only the pilot? The [frozen public transfer test](TRANSFER.md) addresses generality without adjusting the model and the [repeat](REPEAT.md) isolates the original Census weights from policy changes.
