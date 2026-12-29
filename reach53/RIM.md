# Angular coverage and observed spatial derivatives

**Development study.** Every case was used earlier. A 4 × 4 patch is
excluded along with the same square buffer as in H53. The target is
the change between native frames −1 and 0. The reader receives 25 sites
at times −2s, −s and 0, with s equal to 1 or 2, their positions, the step
and clock. No absolute mesh pitch or family indicator. A change to the
layout is an acquisition effect. Compare models within a layout.

## Data

Recover the same seven frames for 20 Inclusion, 20 Interface and
20 Buoyant records from the public development manifest. Verify
byte hashes before slicing. Regenerate 12 previously unblinded CUT
Rolls simulations and, when present, check their target tensors. This
gives 540, 540, 300 and 864 windows respectively. All layouts reuse the
same centers and labels. This is 72 records and 2,244 windows, not
107,712 independent observations. Keep only the 75 selected entries
per evaluation. Relay inputs corresponding to the two existing geometries
are checked coordinate by coordinate in the test suite.

Each of eight layouts has six sensors in a sector, three quarter-turn
copies and one landmark. Tight and Wide are the original choices. Even
spreads points over each face of the inner square. Angular approximates
equal angles subject to the lattice. Pairs and Ends move some points
toward corners. InnerOuter and Radial keep measurements at two radii.
The input array in development contains the union of sites solely for
paired cost and coverage experiments. Never send this union to a reader.

## What is recoverable?

For a candidate covariance K on levels observed at the 75 paid sites
and the two target times, write G for the observation block plus
0.0025 I, B for the cross-covariance of the patch change with the data,
and V for the covariance of this change. Eliminate an unknown constant
mean by Q = G⁻¹ − G⁻¹1 (1ᵀG⁻¹1)⁻¹ 1ᵀG⁻¹. The best linear unbiased
estimate is BQx. Its residual covariance is V − BQBᵀ. This follows by
expanding the error covariance for any other linear estimate R with
R1=0. The excess is (R−BQ) G (R−BQ)ᵀ, positive semidefinite.
For an orthogonal projector P the fraction of prior energy removed is
tr(P BQBᵀ)/tr(P V), when the denominator is positive. These quantities
refer to a specified second moment. They are not calibration guarantees
on a new family.

Use 42 wave spectra, 35 random drift covariances and 14 drift covariances
mixed with a static background. Use the reference likelihood for an
unknown scale and mean, tempered to 16 effective observations per family
or across the whole dictionary. Short and Clean set this number to 4
and 74. The bands in [prior.csv](report/rim/prior.csv) are equal means
of **known** covariance reductions, before mixing. The real-data risks
in [linear.csv](report/rim/linear.csv) are after mixing. The two metrics
answer different questions.

|Estimator, all panels, both strides|Tight|Wide|Even|Angular|Radial|
|---|---:|---:|---:|---:|---:|
|Wave dictionary|1.6904|1.4294|1.5060|1.5819|1.3893|
|Random drift|0.9084|0.9007|0.8886|0.8914|0.9011|
|Drift and static background|0.8983|0.8895|0.8803|0.8811|0.8899|
|All, 16 effective observations|0.9318|0.9136|0.9231|0.9311|0.9063|

Equal means over panels, gaps and strides of centered RMS sums divided
by the analogous zero-predictor sum (scale=0 pools all pitches).
At gap 14 with a static background the Wide → Even change is 0.93563 →
0.87583 on Rolls, 0.99183 → 0.99497 on Inclusion, 0.99324 → 0.99144 on
Interface and 1.00094 → 0.99999 on Buoyant. Under the stated wave prior
the respective mean explained first-mode fractions for Wide and Even at
this gap are 0.532 and 0.491. Better prior observability can coexist
with poor estimation when the covariance family or its mixing is wrong.

## Learned alternative

Let P project onto the first two nonconstant DCT modes. The two basis
vectors change sign under a 180° rotation. For 12 diameters with one
endpoint rᵢ and the other −rᵢ, define dᵢ = u(rᵢ) − u(−rᵢ). For an affine
increment u(r)=b+cᵀr, recover c exactly as

    c = (1/12) sum_i d_i r_i / ||r_i||².

Quarter-turn closure of the full aperture gives sum_i r_i r_iᵀ / ||r_i||²
= 6 I, since the sum is symmetric, invariant under a quarter-turn and
has trace 12. Applying P to this affine map is exact for the two projected
coefficients. No affine assumption holds in general at large radii.

Diameter learns signed weights on the five level and difference channels
for each diameter, separately per chart. Project their contraction onto
P and predict the orthogonal complement with a signed spatial network.
BlendRim adds the contraction to an unconstrained head. FreeRim retains
all inputs and the computation with zero contraction. SharedRadius ties
the twelve weights per channel. NoTangent drops within-sector secants,
NoLength fixes the scale values passed to the network and the contraction
to one (the tangent features retain normalization). DirectRim disables
both the correction and the explicit output scaling. GatedRim uses an
antisymmetrized multilayer head. D4 chart averaging uses transformed
coordinates for the asymmetric landmark.

Use 262,144 analytic draws crossed with 16 source families, plus
262,144 windows from 2,048 newly generated numerical fields. Every
arm receives the same 524,288 rows, four seeds, batch size 128,
learning rate 0.00054 and common loss (0.8 centered, 0.2 full).
The source sample order and data digests are checked across readers.
Two checkpoints per optimizer path, 50 s including setup and 8,192
updates on the A800 runs. An interrupted earlier run on a different device
is excluded in full. No target tuning. The best **observed**
layout or method here is exploratory.

## Reproduction

Run from the repository root. HOME is a writable work folder and H52
contains the development manifest. All files under OUT are aggregate.

```sh
python -m reach53.rim_fields public HOME H52
python -m reach53.rim_fields thermal HOME cpu
python -m reach53.rim_invert HOME/panels OUT
# S runs from 0 to 7, one visible A800 per worker. PREVIOUS contains the
# eight completed upstream lane logs. All workers share the same HOME.
python -m reach53.rim_gpu HOME S PREVIOUS
python -m reach53.rim_gpu HOME report OUT
python -m unittest reach53.test_rim reach53.test_rim_reader
```
