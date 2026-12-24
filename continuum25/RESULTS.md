# Blind H25 results for a completely unmeasured center

**The registered hypothesis failed.** Across all seven external panels,
the nominated [estimator](RESPONSE.md) wins none against the best available
alternative under either clock. No primary panel or main signed effect
clears the stability test even against the matched non-Response networks
alone. This trial does not establish cross-system leadership.

[Decision before evaluation](DECISION.md) · [Locked predictions](results/prediction/all_predictions25.json) · [Formal decisions](results/final/decision.csv) · [Resampling code](resampling.py) · [All results](results/final)

### Fixed information and the primary comparison

There are 75 exterior scalars, no central-block history and no true
previous state supplied. The field endpoint is the final signed change
in the deepest 4 × 4 cells. The score is 100 times one minus mean
spatial RMSE divided by that for a zero increment (Hold).
Negative values indicate harm. A gap is measured in skill points.
The registered choice is Response.Inward.adjusted with the common
pilot policy. Table values use eight seeds, no test ensembling, and
the 300-second A800 cap. The final column repeats the comparison using
32,768 updates. Each comparison includes all current controls and 43
legacy methods. Each draw reselects the strongest control.

|Panel|Windows|Skill|Best at 300 s|Gap and paired 95% interval|Fixed-update gap|
|---|---:|---:|---|---:|---:|
|Wave-Layer|480|36.10|Response.Free.raw|−1.82 [−2.87, −1.29]|−0.34|
|Wave-Gauss|480|42.22|Strong.SymWide.raw|−3.33 [−4.48, −2.45]|−0.92|
|Collision|69|−3.96|TraceJ0|−4.08 [−6.43, −2.18]|−3.95|
|Porous|92|−0.58|Response.Neutral.adjusted|−1.72, fixed conditions|−1.69|
|FilterDNS|536|−44.62|Hold|−44.62, one trajectory|−44.47|
|Discontinuous|100|−8.92|TraceJ0|−9.01 [−13.05, −5.51]|−9.53|
|Inclusions|100|−13.32|Hold|−13.32 [−18.78, −8.82]|−13.91|

[Raw fields](results/final/fields.csv) · [Envelope and intervals](results/final/envelopes.csv) · [Every paired comparison](results/final/paired.csv) · [Eight replicates](results/final/replicates.csv)

The main mean uses weights ¼, ¼, ½ for Layer, Gauss and Collision.
Resampling pairs the training seeds across methods and keeps the three
windows from each Collision trajectory together (23 starts). Each
non-descriptive comparison uses 10,000 paired draws. The intervals in
this table are marginal. Nominal gains do not replace the joint rule.

* Main skill is **17.60**. The relative decrease in normalized risk is
  20.15% against Trace and 19.15% against FullAKR. These comparisons
  substantially overstate progress against strong neural competitors.
* A single alternative, Strong.SymWide.adjusted, reaches 18.86.
  The gap is −1.26 [−1.82, −0.91]. At fixed updates the gap narrows to
  −0.25 [−0.64, +0.03]. There is no resolved fixed-step advantage here.
* Against the best alternatives selected separately in each panel,
  normalized risk is **4.21% higher** [3.04%, 5.84%] under the training
  cap and **2.87% higher** [1.80%, 4.40%] at fixed updates. Against
  only matched non-Response neural controls it is 1.92% and 0.66%
  higher. A panelwise minimum uses outcome information and describes
  a performance threshold. It is unavailable at inference.

### What failed and what is still useful

1. **Throughput matters.** On Twelve the main model averages 27,392
   updates compared with 60,864 for Strong.SymWide and 54,976 for
   Response.Free. The fixed-update times are 356.56, 160.82 and 178.28
   seconds. Fixed steps narrow the wave gaps but leave the failures in
   scattering and thermal motion. This does not establish a causal
   decomposition of training and model error. [Costs](results/final/cost.csv)
2. **Mechanism.** For Layer and Gauss the unadjusted model's gain over
   retraining without phase is 0.14 and 0.50 points. Without the
   cross-band links the gaps are 0.19 and 0.63. The simultaneous intervals
   cover zero in all four cases. The direct control gains 2.39 points
   on Gauss [0.52, 4.26]. The [ablations](results/final/ablation.csv)
   give no justification to label the fitted poles physical.
3. **The calibrated event fails to transfer.** Mean predicted versus
   realized probability of improving on Hold is .749 versus .111
   on FilterDNS and .697 versus .341 on Collision. AUROCs are .443 and
   .461. [Calibration](results/final/time/recovery.csv) is much better
   in the simulated families. Amplitude adjustment improves FilterDNS
   skill from −82.99 to −44.62. Correcting the scale leaves a poor
   direction or a badly estimated amplitude, or both.
   [Support and corrections](results/final/time/support.csv)
4. **Absolute changes do not identify interventions.** For the primary
   signed response on simulated strata, bumps and plume, the point
   deficits against the strongest current control are 3.77, 4.57 and
   6.86 under the cap. The second thermal contrast (change with width,
   averaged over signs) has skill −15.87. The motion branch alone
   attains 17.68 for the first thermal contrast versus 15.13 for the
   complete raw model and 12.85 after adjustment. The best global
   rescaling of the raw direction in hindsight reaches 19.10.
   The same branch alone loses on both simulated wave families.
   [Branch audit](results/final/ceiling.csv) · [All contrasts](results/final/interventions.csv)

The study contains 704 fits, both clocks per fit, 1,857 external windows
and 27,648 simulation rows. Windows sharing a trajectory and members of
a quartet are dependent. The [independent check](reconcile.py) verified
11,652 comparisons, 5,754 field entries and 42,300 intervention entries.
The reduction software kept the [sealed design](ASSESSMENT.md).
No revised model can be nominated on these results.
