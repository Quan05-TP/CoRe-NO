# H14 held-family acquisition and selective transfer

Locked before held-out labels. The two target panels have 64 new acoustic
inclusion trajectories and 50 previously unused Rayleigh–Bénard trajectories.
For acoustics use only convection development and vice versa. Use 32 source
trajectories to fit, 16 for validation across all actions, and 16 disjoint
ones for rewards and source-only calibration. Histories may share conditions or
initial noise with earlier studies. The test claim is about held trajectories,
not new equations, independent noise or unseen families in the project's history.

The signed future change at lags +2 minus +1 on the deep 4 by 4 patch is the
endpoint. As in H13, take 50 recent exterior scalar measurements and 25
additional readings. Add six scalar histories at lags 40,32,24,16,8 to the
original 48 layouts. An archive is required. No early velocity is available.
Choose a single complete block using only the first 50 values of that query.
No equation identifiers or neighbor test queries. Keep a 50-only control.

Estimate propagation on exterior increments. Check earlier-to-later forecasts
both with and without the validation station. Fuse signed increments using a
coefficient-wise reader and estimate the probability of reducing squared
error over zero. The primary Transfer.Gate retains modes with probability
above 0.5. Raw and source projected variants are secondary. Check Brier
against the constant half forecast, within-mode high/low ranking, amplitude,
direction and change error including abstentions. Blind removes exterior
diagnostic features. Static also removes the extra propagation proposals.

For each time budget, freeze Transfer.Gate on source validation. For all 54
actions measure its real reduction in trajectory RMSE versus the pilot
predictor on the source reward split. Average rewards over the eight training
replicas for a single common policy. No test-dependent choice of gates,
scale, hyperparameters, layout or best arm. Pool by pilot similarity and
action attributes. All readers get the same ordered samples for each policy.
A shared acquisition stage is charged once to every competing pipeline.
Compare against a fixed source action, physical variance reduction, seeded
random, scalar only, short only, no spatial choice, recent only, original
farthest and the H13 acquisition rule. No target outcomes for acquisition.

Use eight A800s, eight seeds, 11 neural arms per fold, 12 s of CUDA updates
per fit and a second comparison using checkpoints up through 512 updates.
Same batches, AdamW, validation schedule and selection rule. Report costs
of shared compilation, policy, inference and setup separately. They are not
included in the update cap. Analytic controls have no neural training cap.
This protocol matches training budgets and scalar input, not total FLOPs.

Primary comparison uses the clock budget, Active and the best same-readings
control, including Hold, Trace, GP, AKR, propagation-only and neural controls.
Separately compare all control-policy pairs at equal reading count including
11 fixed scalar legacy controls. Reselect in each of 10,000 paired draws.
Use RB parameter blocks, individual acoustic trajectories, and a crossed seed
draw. Also recheck RB by initial perturbation family and without its largest
parameter block. Require eight seed wins, positive trajectory, block and
crossed lower bounds, and positive equal-family average. No claim based on
a favorable ablation. Freeze and verify both folds before releasing responses.
