# H19 fresh observations

Predict the signed increment from frame +1 to +2 in the 4 × 4 center
of a 20 × 20 scalar field. All 10 × 10 central cells, at all times,
are withheld from the observation operator. Each prediction uses 75
scalar readings on the exterior. The first 16 are shared. The policy
can select one of two retrospective extensions. [Twelve](geometry.py)
uses frames −12, −8, −4, −1, 0. Thermal1Now uses −4 through 0.
Both are available for every case. There is no new sensor deployment
or oracle choice of a physics-specific layout. No geometry, driver,
velocity, law, physical time stamp or simulator ID is revealed beyond
the selected layout and the values in it. The spacing is in saved
frames. The target has the same units as the observed scalar.

## Main tests

| Panel | Archive and sample | Native observations | Unit of inference |
|---|---|---|---|
| Layer | [Wave-Layer](https://huggingface.co/datasets/camlab-ethz/Wave-Layer) | 128 × 128, cutoff 18 of 0…20 | 240 initial fields |
| Gauss | [Wave-Gauss](https://huggingface.co/datasets/camlab-ethz/Wave-Gauss) | 128 × 128, cutoff 13 of 0…15 | 240 initial fields |
| Forced | [Dedalus](https://huggingface.co/datasets/ajthor/rayleigh-benard-pi-dedalus), training shards 120…159 | 256 × 64 buoyancy, cutoff 26 | 200 forcing settings, 40 file clusters |
| Volume | [3D RBC](https://huggingface.co/datasets/tmarkmann/dataset-rbc-fno), Ra 2500 validation | temperature, cutoff 500 | 20 volumes, 8 tiles per volume |

[Layer and Gauss](pdegym.py) use the last 240 trajectories of solution_2.nc
in each archive, global indices 10272…10511. The
[reference split](https://github.com/camlab-ethz/poseidon/blob/main/scOT/problems/base.py)
and [wave loader](https://github.com/camlab-ethz/poseidon/blob/main/scOT/problems/wave/acoustic.py)
provide context for the original task. We use a new sparse readout.
We independently checked the HDF5 address catalogue against its index
leaves for 8,880 frames. No speed or source amplitude map is read.
[Development](frame.py) uses the first 128 training starts per archive.
[Training simulator design](NUMERICS.md) used development statistics.
All 480 start hashes are different and disjoint from these 256.
Layer and Gauss test distinct media within a common wave equation.

[Forced](convection.py) uses every trajectory in each selected shard
and the exact numerical quadrature of the prior [Dedalus reader](../h16/dedalus.py).
The drivers are disjoint from all 440 earlier ones. The initial conductive
profile, numerical implementation and source family are shared.
[Volume](fresh.py) uses the validation file separately from H18's test
file. Check 20 initial temperature hashes against the 20 starts in that
file. All 40 differ. Take the [same channel and slice rule](../h18/DATA.md)
for both files. All eight 24 × 32 tiles stay together in resampling.
Each is inferred independently. The model has no observations from its
other seven tiles. No claim about official leaderboard scores follows
from either of these new prediction tasks.

## Stress tests

[The Well](https://polymathic-ai.org/the_well/datasets/acoustic_scattering_inclusions/)
supplies 100 starts each in inclusions, discontinuous materials and
maze scattering. Use even episodes of training files 24–25, 8–9 and
6–7 respectively. Cutoff 50. The [pressure reader](pressure.py) fetches
only the frames needed for overlap checks, observation and evaluation.
Unused frame indices in its cache must never be interpreted as data.
The sampled lags are present in full. The 300 start digests are
disjoint from 2,624 earlier acoustic hashes. This pressure test,
including the maze, is reported separately from the two wave archives.

## Isolation and provenance

Disjoint cell averaging or [masked quadrature](../h16/dedalus.py)
prevents native points inside the hole from contributing to an exterior
average. The [ledger](cohort.py) records input and response hashes in
separate files. It checks all start and driver overlaps, the sample
counts, the common pilot and the absence of a nonzero interior in every
observation cache. Each 75-element row is unique within its layout.
Only randomly permuted exterior-only matrices and a manifest are sent
to the training folder. File identity is a duplicate check. It cannot
establish independence of all generative mechanisms across archives.

* Cohort SHA-256 `06e1104a992b34ba8bf1d32651ee38c76ca5d9e0d942c90f3b532143c99f0bb6`
* Blind manifest `794075fb9aeaa70788043bd31a2eb0e42e2889a7afd6d896df2a17a2b5786dec`
* Development manifest `50d723097daeebebbbf58e7a238ed71f49eddc1029cee318b973d550d5e04714`

Run from the repository root. H14…H18 are the corresponding curator
directories with their historical start indices. Keep the curator
outside the trainer working directory.

~~~sh
python -Bm observatory.h19.pdegym plan ROOT
python -Bm observatory.h19.pdegym audit ROOT
python -Bm observatory.h19.pdegym collect ROOT 4
python -Bm observatory.h19.frame ROOT 4 128
python -Bm observatory.h19.fresh ROOT H18
python -Bm observatory.h19.convection volume ROOT 4
python -Bm observatory.h19.convection forced ROOT H16 H18 4
python -Bm observatory.h19.pressure ROOT 4
python -Bm observatory.h19.cohort ROOT H14 H15 H16 H17 H18
~~~
