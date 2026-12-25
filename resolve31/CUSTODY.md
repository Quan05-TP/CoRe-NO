# H31 data independence and computation

The [reservation](RESERVE.md) preceded the H29 and H30 outcomes.
The sources below were locked at the observation and reference stage.
The [lineage record](sources/lineage.json) was checked before looking
at H31 outcomes. Duplicate checks read hashes and exterior data only.
The [full index](sources/records.json) contains archive and array
digests, simulation metadata and acquisition times. It stays off the
prediction workers. Only one shuffled matrix with 75 readings per row
and its checksum receipt travel to the learning program. Each encoding
is treated in isolation.

|Primary panel|Windows|Grouping for uncertainty|Relation to prior evaluations|
|---|---:|---|---|
|Wave-Layer, Wave-Gauss|256 each|Start|512 new starts distinct from 6,136 previous starts|
|Periodic|264|Start|New starts, same generator|
|Devito|328|41 velocity model IDs|Same geology IDs as H30, 82 disjoint slices and 164 disjoint files|
|Mantle1, Mantle2|873, 927|97 and 103 simulations|No start, time vector or stored exterior history repeats H30|
|Viking, Marmousi, Overthrust|144, 144, 576|One geology per panel|New velocity models, wavefields generated here|
|Silicon|576|71 circle layouts|New provider, 96 files including repeated devices|
|Cooling|108|Nine cooling times|New provider, common initial scalar field|
|Mix|120|Five runs|New provider, normalized concentration|

The 4,572 windows include all 12 panels and all scheduled measurement
strides. The other two encodings are unit checks only. The two silicon
calibration devices at indices 78 and 82 encode an empty circle list
as a rank-one empty array. We fixed the metadata parser and repeated
the integrity check for all 96 devices. Five repeated layout groups have
multiplicities 10, 8, 7, 3 and 2. In the non-PDEGym records there are
4,060 histories of 333 eligible measurements with 3,910 distinct
fingerprints. Retain all repeated records and report a layout-balanced
sensitivity. All 18 cooling proxy fields have the same first digest
and 18 different second digests. Generality across initial conditions
cannot be inferred from the cooling comparison.

The [wave simulator](media.py) uses a centered eighth-order spatial
stencil, 1 ms step and 10 m spacing. Maximum Courant ratios relative
to the two-dimensional Fourier stability limit are 0.715 or less
on Viking, 0.843 or less on Marmousi and 0.992 or less on Overthrust.
Each run was checked for finite fields. A stability bound alone does
not certify resolution of the smallest wavelength, numerical
dispersion or boundary reflections. The 864 simulated windows are
tests on external media using our wave solver. Independent provider
wavefields are tested separately using Devito.

### Reproduction

Run the following from the parent of this package on a machine with
the earlier archives in their original folders, local H19/H20 material,
an environment supporting the HDF5 filters and CUDA. The shell variables
`D`, `W`, `E` and `R` denote a fresh data root, the local work folder,
the parent of the CoReNO-H* archives and a fresh receipt path. Do not
replace any files in the published receipt tree. File downloads are
resumable. Training and scoring use separate scripts.

```sh
python -m resolve31.pressure "$D" "$W" 3 "$E"
python -m resolve31.periodic "$D" 2
python -m resolve31.seismic "$D" 3 "$E"
python -m resolve31.mantle "$D" 6
python -m resolve31.media "$D"
python -m resolve31.mixing "$D" 3 cool
python -m resolve31.mixing "$D" 3 mix
python -m resolve31.silicon "$D" 3
python -m resolve31.custody inputs "$D" "$R" "$W/Histories31.zip" "$E"
python -m resolve31.lineage "$D" "$E/CoReNO-H30"
```

The lineage command validates the published source index against
local records. It never opens a reference increment. Binary ZIP
metadata can change with file timestamps. Compare array digests in
the receipts independently of the container digests.
