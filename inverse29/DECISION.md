# H29 prospective decision

Nominate **Inverse.Wave.raw**, independently of scores in H28 and H29.
The H25 to H27 results, older development measurements, public source
descriptions and synthetic probes informed the design. No H29 target,
forecast error or observation aggregate informed it. This is a prospective
transfer test on the populations in the [reservation](RESERVE.md).
A model developed for a known class of physics is allowed to use that
prior. An improvement on such data alone cannot establish recovery of
the underlying equations.

## Question and measurements

Can one rule reconstruct the signed time increment deep in a region
that was never instrumented, and can it tell when that forecast has
positive value? There is no feedback from the new system. No identifier,
initial condition, event clock, wave band, medium, view, uncertainty
label or internal value is provided. Every method receives the identical
75 scalars. The target is the change from future time 1 to future time 2
in the middle 4 by 4 of the hidden 10 by 10. The reader sees only times
up to zero. All changes of units map back before comparison.

## Primary endpoint and allocation

The [plan](plan.py) fixes 40 new fits per seed and 8 paired seeds.
The two endpoints of a single optimization trajectory are the last
checkpoint at or below 300 seconds and the one at 32,768 updates.
They control for training time and exposure separately. Fixed steps
do not fix FLOPs. Count work on fitted transforms against the time cap.
Report common data generation, setup, calibration and test time separately.
Charge the entire shared feature cost to each method for comparison of
standalone use, even though the sweep computes it once per worker.
Report both budgets. Do not use a test score to switch between them.

* The same underlying study bank, augmentation, grouped draws, target
  information, optimizer, measurement geometry and transport decision
  are available to all 40 refits. Every fourth quartet of each study
  stream is replaced by a fixed synthetic quartet. Preserve every
  quartet across members, runs and models. The retained H25 to H28
  fits saw the original stream and have a different training distribution.
* Additional H29 source data use six families. The 6,144 decision
  references and 30,720 event calibration examples occupy disjoint
  groups outside the study data. The design keeps all groups from
  one historical simulation together. Synthetic sources are independent
  draws. Ratios in the logs describe source performance only.
* Include the 24 frozen alternatives to the decision, the 107 earlier
  readers, one raw and one source-adjusted answer per reader, 40 neural
  outputs before decision and six practical controls (Hold, Trace,
  TraceJ0, Ridge, Nystrom and FullAKR). There are 388 distinct entries in
  the field table. Entries can coincide numerically and share training.
  Reuse 2,736 reader exports and three numerical exports, with local
  Trace references fixed before reveal. No additional test observations.
* For each case, RMSE over the 16 deep cells. Average cases then seeds.
  Divide each panel's average by Hold for the same panel. Report native
  units as primary, also add 0.5, then separately multiply by 0.1 and
  add 0.21. Do not count these other encodings as independent observations.
  Panel metrics weight all slices equally. The new-system mean uses
  25% DevitoIn, 25% DevitoOut and 50% Roll. Report another with equal
  mass on DevitoIn and Roll and a third on the three recurring waves.
  The first includes only one Penobscot geology in its second term.
  Disclose all bands, scales, geology types and planes.

## Competitors, sampling and pass rule

The 24 models from Free through Tangent in the [fixed order](plan.py)
are the competing readers refit on the identical expanded sources.
Include each of their raw, adjusted and uncorrected network outputs.
Include the raw and adjusted linear-source substitute NoLearn and
the zero substitute NoEmpirical in the matched postprocessing pool.
These two alternatives replace the fitted field direction. They retain
the fitted covariance, source decision, and learned confidence features.
Their raw central predictions do not use the fitted network field.
They call the network in this implementation. Report cost accordingly.

The primary practical pool adds all earlier readers in both conventions
and the six classical controls. Use the best competitor **per panel**.
Also report the best single method across a macro, both matched
subsets, and an unrestricted envelope of all other entries, including
adjustment of the nominee itself, variants and ablations. The comparison
of matched training does not imply equal parameter counts, identical
deployed costs or identical cost to Trace. Always state which pool won.

Use 10,000 paired cluster and seed draws. Resample starts independently
on each recurring archive. Keep four views from each seismic slice
together and group slices by the 41 test-in medium IDs. Keep all 320
Penobscot cases together (seed sensitivity only). Group all 16 times and
four planes by each of the six simulation chains. Do not sample individual
pixels. Re-select the best opponent inside each draw and inside each
seed contrast. Require a positive 2.5th percentile and eight positive
seed differences at **both** budgets for a stable win on a panel or
average. Require all six panels and the new-system mean for a complete
sweep. Give separate claims for practical and matched comparisons.
The small number of independent units, especially one geology or six
thermal runs, limits interpretation. Intervals are per endpoint. They
do not correct for the history of the research program.

## Mechanism probes

1. Compare paired endpoint sensitivity with NoLink, NoTie, NoGate,
   NoEdge and NoSecant. The last removes both added pairing penalties.
   Include a higher-capacity version. Use the underlying network and
   the final output to distinguish representation and transfer.
2. Compare the finite packet with NoPacket and ReversePath. ReversePath
   evaluates only the fitted packet at reversed target times. It retains
   the measured history, the separate radial covariance and its posterior.
   Compare with NoPulse, and remove the periodic path via NoWave.
   Report cosine alignment, sign agreement by positive dot product,
   error in the spatial average and nonconstant error separately.
3. Compare motion corrections with NoDrift, NoRoll, LockSpeed, NoBridge
   and NoFlank. LockSpeed ties the velocities of the two transported
   scales in the increment banks. NoFlank removes the conditional flank
   tests. NoDirectional removes the extra packet and motion channels.
   NoRoll suppresses the directed thermal path and local slow estimate.
   These treatments do not alter the fitted neural response.
4. Compare the learned joint conditional loss with NoValue, SingleScale,
   NoShift, NoReject, Point and Static. NoValue bypasses the conditional
   action. Static stops at the preceding two-mean choice. Check minimax
   support inequalities at the endpoints and count violations on the
   realized response. The latter do not estimate coverage of the mean.
5. Score strict improvement over Hold for the **actual** raw decision.
   Compare event frequencies, Brier risk against half and source rate,
   confidence after shrinkage, ranking and retained-risk curves. Evaluate
   each quadrant. Report a retrospective candidate oracle only as a
   diagnostic of errors in generation versus selection. A calibrated
   success chance does not imply a uniquely identifiable interior.

## Order

Publish the forecast commitment before invoking the separate target
release. Verify the draw stream and immutable upstream receipts on both
sides. Recover incomplete work from the original checkpoints. Disclose
any compatibility fixes and any change to these decisions.

* Upstream code `c7e0fc82868e4f1407ded7676c555f893ce46672feb936b8580b738509798915`
* Execution manifest `230ffddfa96769550e5d2ff7c9c8ac4736d795779649a2ccddad7a74e7f45788`
* Observation manifest `347e1fc2e5d3562f4e1db1e9269f96d28d0a98ef5c5240da8ac2f67adc9eeff1`
* Observation archive `3d2577bdd970eb4817420d5290a3875e272f2fe1e085bfcdd1cc81fb67ef9641`
* Local receipts `09e539406634b513f7bb06fe031407443a3f9661dd878bae0bf1d37ce09e91a9`
