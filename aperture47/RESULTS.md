# H47. Gains for spatial contrasts transfer unevenly

[Training](SOURCE.md) · [Elastic waves](RESERVE.md) · [Porous movies](STAGES.md) · [Tables](report)

**Concord on Cross fails the replication rule in all 13 panels.**
It is competitive on the measured plate at the longer training endpoint.
The favorable sign disappears at equal update count. The four ISOBEL
rooms and original 12 paired C simulations were development data.
The additional single and diffuse elastic fields and the ten A simulations
were reserved for H47 and [H48](../orbit48/RESULTS.md) together.

Each predictor gets one strictly isolated query of 25 exterior sites at
three frames. The response is the signed change over the last interval
at 16 sites in the middle of the excluded 10 by 10 square. Delay zero
uses the matching exterior interval. Delays one and two use earlier
observations for the same target. Lower risk is better. The denominator
of a panel's mean spatial RMS is the corresponding mean for zero change.
Gain is 100 times one minus the risk ratio to the best competing reader.
The leader is reselected per panel, draw and budget, using the 21 Cross
entries for this table. Each comparison includes all windows.

|Test|135 s risk|135 s leader|Gain %|16,384 step gain %|
|---|---:|---|---:|---:|
|[Room sound](report/Archive/leaders.csv)|1.010|Conservative|−1.74|−0.48|
|Porous C center|0.532|Witness|−3.11|−2.87|
|Porous C boundary|0.676|DeepONet|−2.79|−10.92|
|[Raw room](report/Room/leaders.csv)|1.006|Hold|−0.62|+0.09|
|[Guided plate](report/Plate/leaders.csv)|0.785|Attention|+1.02|−0.99|
|[Solar energy](report/Solar/leaders.csv)|0.577|Witness|−3.99|−3.85|
|Solar vertical|0.549|DirectMix|−2.82|−2.31|
|[Single source 0](report/Single/leaders.csv)|0.996|DeepONet|−0.18|+0.04|
|Single source 1|0.983|DirectMix|−0.83|−0.21|
|[Diffuse 0](report/Diffuse/leaders.csv)|1.001|DirectMix|−0.37|−0.001|
|Diffuse 1|1.003|DirectMix|−0.56|+0.03|
|[Porous A early](report/Stages/leaders.csv)|0.817|DirectMix|−2.60|−8.33|
|Porous A late|0.622|DeepONet|−1.04|−10.26|

For the room/C composite, weight room, center and boundary by ½, ¼,
¼. Across 10,000 paired cluster and seed draws the gain is −2.18%
[−3.29, −1.50] at 135 s and −2.94% [−3.94, −2.15] at fixed updates.
The best over two geometries also wins by 2.21% on the 135 s gain
scale. For both A stages paired by run, the gain is −1.92%
[−4.18, −0.21] and −9.17% [−11.26, −7.50]. Intervals are pointwise.
The directions are consistent across all eight seed comparisons in both
composites. The elastic components have no independent repeats for
a physical replication claim. The single and diffuse records cannot
establish generalization across new media. The two forecasts are also
behind on the room/C composite by 2.58% and 2.12% at 135 s.

## What went wrong

* Against Trace, TraceJ0, FullAKR and DeltaAKR individually, the
  [room/C gains](report/Archive/pairs.csv) are +30.42%, +13.34%,
  +12.00% and +8.79% at 135 s. This comparison alone hides failures
  against stronger readers and the −0.55% sound gain against TraceJ0.
* The tied-weight Common replay beats Concord on sound by 1.89% on
  the gain scale, while Concord gains 17.23% on boundary. Refitting
  Scalar yields the corresponding −1.04% and +6.89%. Specific gains
  across modes matter in one regime but can be harmful in another.
  Removing phase features changes the room/C gain by −0.15%
  [−0.50, +0.12] for Concord relative to NoPhase.
* In [spatial bands](report/Archive/spectra.csv), the residual sound
  band carries 61.36% of target energy and has pooled cosine 0.055.
  The coefficient for post hoc least squares is only 0.284. Boundary
  instead puts 61.42% in the spatial mean. Its cosine 0.766 trails
  DeepONet at 0.798. A gain can scale a wrong response but cannot
  rotate it into the correct direction. These squared-error diagnostics
  were never used to rescale a test output.

## Replication

There are 224 fits on eight distinct A800 devices and two geometries,
with 458 unique prediction files per archive (3,206 total). Seven
archives give 35,130 queries including repeated views and overlapping
times. Count unique training fits once even though each report folder
has a copy of the receipt-derived timing table. Median selected updates
at 135 s are 65,280 for Concord and 288,000 for DeepONet on Cross.
The same step count took 34.33 s and 7.74 s respectively. All three lags
of each kernel fit together were under the cap. Inference prices the
nominee together with its diagnostic replays. Budgets match fitting
limits. They do not imply equal inference speed.

Use `python -B -m aperture47.analysis Summary47KEY.zip DIGEST aperture47/report`
with the corresponding archive key and digest in each manifest.
The [training checks](audit.py) require the bank hash, common draw
prefix, weight hashes, time histories, eight distinct devices and
complete predictions. The [additional A preparation](stage.py)
changes the inventory and uses the same fitted states. No raw data
or private server identifiers are published.
