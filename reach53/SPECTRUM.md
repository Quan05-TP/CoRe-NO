# Matched source bandwidth intervention

[Paired errors](report/scale/matched.csv) · [Training ledger](report/scale/matched.json) · [Original development comparison](SCALE_SCREEN.md)

Could a mismatch in spatial bandwidth alone explain the far-field failure?
On the source simulations only, apply a periodic Gaussian multiplier
exp(−σ² |k|² / 2) to every frame before measuring **both** input and target.
Use σ between 2 and 7 grid cells, striped uniformly within each simulation
batch in a seeded random order. Keep analytic examples intact. This
intervention changes training statistics and the physical content of
targets. It does not simulate a finer numerical grid.

There are 524,288 paired rows, half from numerical fields. For each
numerical field and layout use the same eight centers. Mixed substitutes
the first four by filtered versions. Smooth substitutes all eight.
The generator checks bitwise recovery of the old numerical rows before
allowing the substitution. Locations, history, channel, relative jitter
coefficient, normalized noise draw and the index sequence in training
stay fixed. All four seeds use a single common bank for each condition.
They quantify optimizer variation only. Native uses the previously
stored 16 paths. Mixed and Smooth add 32. Generation and evaluation are
outside each training clock.

The following errors average the four previously scored CUT panels,
with equal weight per panel and seed. The columns marked 14 restrict
the same risk to the most distant group. Smaller is better.

|Reader|Source|50 s|50 s at 14|8,192 updates|8,192 at 14|
|---|---|---:|---:|---:|---:|
|HalfWeight|Native|0.872802|0.968324|0.876767|0.968103|
|HalfWeight|Mixed|0.874167|0.968970|0.877819|0.968786|
|HalfWeight|Smooth|0.878226|0.970852|0.880406|0.969190|
|NoProductFocus|Native|0.881291|0.971145|0.889235|0.974547|
|NoProductFocus|Mixed|0.881912|0.971562|0.889020|0.974029|
|NoProductFocus|Smooth|0.883965|0.971798|0.891087|0.974418|
|RelayPlain|Native|0.884596|0.969411|0.894694|0.974322|
|RelayPlain|Mixed|0.884655|0.968964|0.893859|0.973175|
|RelayPlain|Smooth|0.886891|0.970304|0.896603|0.973752|
|Wavelength|Native|0.873450|0.969169|0.876951|0.967938|
|Wavelength|Mixed|0.874608|0.969345|0.878799|0.968866|
|Wavelength|Smooth|0.878274|0.970156|0.881250|0.968750|

At equal training time, smoothing every numerical example reduces
RelayPlain error on Rolls by 0.604% while increasing Wave error by
0.872% (mean of four paired relative changes). The fixed-update gains
from partial smoothing on RelayPlain fail to displace the native
HalfWeight reader. For each seed, take the minimum native error over
the four readers per panel, then average the panels. No filtered arm
beats that reference on any seed under either clock. This narrow test
does not rule out changing the simulated equation or the source scales
in time. We retain native training for the phase diagnostic.

Run the native replication first. HOME contains replicate and banks.
DATA is the CUT directory and REPORT is an output directory.

```sh
python -m reach53.spectrum train HOME DATA
python -m reach53.spectrum export HOME REPORT
```
