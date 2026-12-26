# Transfer check fixed before extraction

Two separate reserves will be used for the next fixed nomination.
**PDEGym** uses [Wave-Layer](https://huggingface.co/datasets/camlab-ethz/Wave-Layer)
and [Wave-Gauss](https://huggingface.co/datasets/camlab-ethz/Wave-Gauss),
CC BY-NC 4.0, part of the Poseidon downstream collection. Use only the
signed pressure in solution_1.nc, first 128 trajectories of that file
(global 3504 to 3631) per generator. The wave source code in the earlier
experiments selected the last shard and a separate development range in the
first. Keep all new IDs and record hashes of initial fields. Check for
collisions and disclose them before claiming independence. Consider the two
families paired by index for pooled comparisons. Do not double the number
of independent units if they share initial conditions. Using the published
training distribution for this held transfer check does not replicate
the established supervised Poseidon benchmark.

Take two windows of five consecutive frames ending at indices 8 and 14
for both generators. Use four spatial centers (40,40), (40,88), (88,40)
and (88,88) at integer point strides 1 and 3 with offsets -10 through 9
in each coordinate. This gives 16 windows per start. Do not rescale
readout time by the field energy, give the solver its physical constants,
or discard quiet windows. Preserve pairing across spatial scales.
These are tests within known generator families.

**Porous** uses all six remaining C simulations 12,13,15,16,17,18 in the
[De Paoli, Pirozzoli and Kondic release](https://zenodo.org/records/17529345)
under CC BY 4.0. These large runs were excluded by the original header
size limit in [H44](../alias44/porous.py). Keep both paired planes,
all ten snapshots, and all six consecutive five-frame windows. Take the
same 16 centers at odd eighths on each axis as H44. Use block averages
with strides 1, 2, 3 and 4 on a 20 by 20 grid. Retain the H44 convention
of adding 0.5 before taking float64 averages, then round each field to
float32 before differencing. Keep 384 queries per run and plane. Physical
conditions and grid resolutions vary jointly. This is transfer within
a known family. The complete public ZIP must match the record MD5.

## Comparison

No new readings per query. Use the [same Cross layout](../interval46/geometry.py)
with 25 exterior sites at three frames per delay. Reconstruct the last
signed change at 16 centers and report the two delays separately.
Prepare separate labels before model evaluation. Require all methods
and seeds on the exact input bytes. Weight each of the two wave panels
equally and each thermal plane equally. Report both physical families
separately. Average the two family scores equally for a summary.
Recompute leaders on 10,000 paired resamples with settings and fit
seeds as the units. Keep all eight positive signs and lower limit above
zero at 16,384 steps and 135 seconds as in [H49](../law49/PROTOCOL.md).
Separate pointwise intervals from a joint success claim. These tests
can support a transfer comparison and stress test. They cannot prove
that the algorithm identifies an unknown differential equation.

Only file descriptions, earlier code and header metadata have been used
to make these choices. The released earlier tests remain development
data. Do not use scores on these new windows to choose the first
nomination. No raw measurement or simulation data go into Git.
