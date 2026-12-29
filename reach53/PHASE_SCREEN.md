# Do explicitly aligned phase candidates help a learned residual?

This is a development comparison on the same four CUT panels used in
[the scale screen](SCALE_SCREEN.md), after the [alias diagnostic](ODD_PROBE.md).
It does not change the registered studies or provide independent replication.

The quadrature estimate and its two native-step candidate responses are
computed entirely from the 75 purchased scalars. Phasor supplies the
de-rotated complex carrier and its diagnostics to a signed residual network,
and learns the combined gain and relative weight of the two candidates.
BlindWave zeros those extra inputs and output gain, keeping the same
parameter tensors, initialization stream and quadrature computations.
OnlyResidual disables just the direct output contribution. Unmoved also
undoes the back-rotation of the carrier. They are separately trained.

Four seeds, 8 new arms per seed, identical 524,288-row source archive,
batch stream and CUT window design as the six reused references. One
optimizer path gives the two clocks. The 50 s budget includes reader
construction, setup and training on one laptop GPU. Cross-study time
comparisons use the same device but different runs. Values are equal-weight
means of the four panel spatial risks, averaged over seeds. Lower is better.
Gap 14 is a separate far readout.

|Method|50 s|8,192 updates|50 s far|8,192 far|
|---|---:|---:|---:|---:|
|Phasor|0.877365|0.880244|0.970336|0.970660|
|OnlyResidual|0.876395|0.878231|0.969920|0.969611|
|Unmoved|0.874223|0.876596|0.968914|0.968488|
|BlindWave|0.873715|0.876347|0.968317|0.968081|
|HalfWeight (reuse)|0.872802|0.876767|0.968324|0.968103|
|Wavelength (reuse)|0.873450|0.876951|0.969169|0.967938|
|NoProductFocus (reuse)|0.881291|0.889235|0.971145|0.974547|
|RelayPlain (reuse)|0.884596|0.894694|0.969411|0.974322|

|Panel|Phasor 50 s|BlindWave 50 s|Phasor updates|BlindWave updates|
|---|---:|---:|---:|---:|
|Wave|0.825179|0.819910|0.832025|0.824533|
|Rolls|0.717740|0.712171|0.720789|0.715030|
|Plume|0.989493|0.988003|0.989405|0.988893|
|Gas|0.977048|0.974776|0.978759|0.976931|

BlindWave beats Phasor on all four seed-wise macro pairs at both clocks.
The disadvantage remains with equal updates, and it occurs on both main
physical targets. The direct candidate branch accounts for only part of
this failure. Consistent with the restricted candidate oracle, the inferred
phase need not describe what propagated to the center. The controls cannot
rule out different phase models, propagation paths or a much larger
training distribution. This implementation should not be promoted.

Reproduce with `python -m reach53.phase_screen train HOME CUT_PANELS` then
`python -m reach53.phase_screen export HOME OUT` after the scale replication.
[All 14 methods and separate gaps](report/phasor/phases.csv) and
[per-seed checksums, prior draws and randomized order](report/phasor/archive.json)
are included.
