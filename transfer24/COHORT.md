# Blind input receipt

The [data contract](ARCHIVES.md) precedes collection and the [common
inverse lock](FRONT.md) precedes running on the shuffled cohort.
The original archives remain external to the repository.

|Distribution|Clusters|Windows|Resampling unit|
|---|---:|---:|---|
|Wave-Layer|240|240|one initial condition|
|Wave-Gauss|240|240|one initial condition|
|DampedVal|119|1190|one speed and damping pair|
|Extreme|12|120|one speed and damping pair|
|Dedalus|800|3200|one realization over four cutoffs|
|All|1411|4990|stratified by panel|

The 800 submitted convection trajectories have 800 different input
and initial-state hashes. Their dependence on common background
fields in the [published generator](https://github.com/katiana22/latent-deeponet/blob/main/code/data/generate-data-rayleigh-benard.py)
is a limitation. Treat their uncertainty as conditional on the
represented preparation and numerical solver. Include sensitivity
by archive part. All selected windows within a trajectory are
non-overlapping. Excluded the first ten validation cases from
ZEBRA as planned. No other exclusion for exact repeats. On all
four of pilot, union, long, short there were zero constant traces,
zero exact duplicate traces and zero exact matches against the
history tables included in [the audit](cohort.py).

These are five external panels, three broad numerical families and
one convection distribution. A held-out initial condition in a seen
family is different from a new governing equation. Do not count
the two damped wave conditions as two independent mechanisms.

|Item|SHA-256|
|---|---|
|Zenodo archive, 9914248906 bytes|89f064535b4e7fdd2a590f87bc334b5f0331455a51028d419d22ba05ebade460|
|cohort.json|53ffaf4db14432c931ff6e0e8945bfef3a3d85d4e1123040aea94330471c223d|
|table.npz|b4e4ba40746e62a4103a13e43ec8e8766e758585cb3480da5218a04bf42b1a8e|
|float32 table in row-major order|638667a748b65031789118f8b98eaec5f7a141b5bc81cfabed918e4329c48e47|
|blind.json|4db4923576ad15ff9dc5eeed1c4301e370f947a7f05dd5ff385530bd2b3690d4|
