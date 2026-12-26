# H46 exterior timing, geometry and reconstruction

This study separates a fixed target change into three information
regimes. It revisits the [H44](../alias44/TEST.md) archive. All results
from those rooms and porous media are **exploratory**, including the
224 extra exterior traces verified by [annulus.py](annulus.py).

The requested answer is the signed change between two consecutive
snapshots at the central 4 by 4 sites of a 10 by 10 hole. Sites in
the entire hole are never measured. Use exactly 25 exterior locations
on three consecutive frames. Write the latest observed time as 0.

| Delay | Times used | Change requested | Task |
|---:|---|---|---|
| 0 | -2, -1, 0 | 0 minus -1 | reconstruction |
| 1 | -2, -1, 0 | 1 minus 0 | one-step forecast |
| 2 | -2, -1, 0 | 2 minus 1 | original forecast horizon |

For a given physical window shift the exterior times so that all
methods and delays are scored on the same change. The corresponding
exterior windows overlap. No model sees a previous query, the other
two windows, a training example from the target system, or any
interior value. Never claim a delay-zero result as a gain on H44's
forecast horizon. Compare methods within each delay and layout.
Every fit on simulated data uses all three response contrasts, in
the same order. Selection of a contrast is deterministic.

## Geometry

The layouts in [geometry.py](geometry.py) are fixed independently of
the measurements. For a query at position q and exterior site p,
count ordered exterior pairs whose displacement is q minus p. This
covers 0, 256, and 400 of 400 required signed spatial displacements
(counting multiplicities) for Cross, Even, and Cover respectively.
The [search](coverage.py) starts with Even and uses a fixed 60,000
swap proposals. The primary engineering question is whether the
population information advantage can offset sampling noise and
a spatially asymmetric layout. Check the effect on strong references
too. Every layout has the same number of physical sites.

## Initial controls

Fit Dense, DeepONet, Fourier, Conv and Attention on all three layouts
for each of eight seeds, 120 fits in total. Conv and Fourier operate
on a circular sequence ordered by azimuth with the physical positions
included. The models are small task adaptations. All train on the
same 215,040 simulated examples per layout, with identical latent
trajectories, targets and training-index prefixes. [simulate.py](simulate.py)
covers diffuse and directional waves, radial pulses, sweeping, shear,
nonlinear scalars and independently refreshed phases. Responses
come from these generators only. No training involves a field reader
for a dataset used in evaluation.

The two endpoints are 16,384 updates and the last complete block of
256 updates within 135 seconds. Both include the same running parameter
average. Keep GPU data generation and inference separate from fitting.
The first array of 262,144 training indices per batch position was
exhausted early on some readers. The clock deliberately raised an
error before producing either endpoint in those cases. [finish.py](finish.py)
waits for its own original worker to finish, verifies the count of
missing receipts against this error, and runs only those missing fits,
using two successive arrays with the same initial draw. This changes
the allocation of indices and preserves both endpoint definitions.
The extra allocation time counts toward the wall budget. Failed work
is separately accounted for. No predicted or measured errors enter
that decision.

Build the two overlays with `package.build(folder)` and
`package.build(folder, "Finish46", package.BASE + ("reserve", "finish"))`.
Place the base H45 tree on the import path after the overlay. Each
entry point takes the experiment home, source manifest SHA-256 and
the slot from 0 to 7. Bind a single GPU and use one CPU thread per
process. The base process must hold the slot lock named
`base46{slot}.lock` at the experiment home.

| Bundle | SHA-256 of manifest | SHA-256 of ZIP |
|---|---|---|
| Base46 | 77136338b68eba7c478163fa64de36e38d5b97f6bb5c1a460671d7f7fead2679 | 6dc959abd2e16fbdade62e1c33fc77b3de9f98485d207bdff09d4a3e47a21b53 |
| Finish46 | d448ff85892587c2a48fcba4ba394dd8c683d58a55b425091dc0a59a25cc7097 | 51b14501fe33c3e4f02b5211d7ae4a7e4770bce0e15aab1d6385d8beb3fe6b51 |
