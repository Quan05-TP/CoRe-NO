# What the local experiments can and cannot explain

These experiments extend the [exploratory pilot](README.md). They use
only simulated sources and a previously scored public set. The released
3D flow has six runs. Three training seeds do not create more flows.
The full blind test and the development program have different budgets
and different source library sizes. Do not compare development scores
as though these were eight full A800 fits.

## Thermal boundary conditions

The reference [pySDC solver](https://parallel-in-time.org/pySDC/coverage/z_91faa57f8583c837_RayleighBenard3D_py.html)
constrains the horizontal velocities on the plates. In the auxiliary
Fourier simulation the original free-slip extension permits nonzero
horizontal velocities. We projected both tangential traces to zero
within the divergence-free subspace in [plates.py](../plates.py).

For one horizontal wave vector k the tangential block of the solenoidal
projector is I minus k kᵀ divided by the squared 3D wave number. The
traces at the top and bottom split a cosine series into its even and odd
orders. In either parity the minimum-energy velocity correction is a
projected constant tangential multiplier. Its two-dimensional normal
matrix is aI − b k kᵀ with a the sum of Fourier weights and b the sum
of weights divided by squared wave number. This gives the closed-form
inverse in the simulator. The zero mode is excluded. This constrains
the discretized traces. Artificial damping, resolution, rates, initial
conditions and grid remapping still differ from the published solver.

[Tests](../plates.py) compare eager and captured steps, repeat the
constraint, measure wall velocity and divergence, and test that the two
simulators use the same face selector for a given seed. [Paired
evaluation](../walls.py) uses 384 independent initial draws for checking,
768 different draws for local risk and 1,152 for training augmentation.
Batch size 32 and the fixed age/stride schedule are part of that recipe.
Wall training uses the longer integration and stride schedule as well
as the changed projection. The *test* controls share the schedule.
A training contrast cannot attribute all of the effect to the wall alone.

[All 18 readouts](plates.csv) report three initializations and two
outputs for each of three training mixes. The adaptive rule uses the
same augmented risk library for all three. H0/H1 and V0/V1 are the
released horizontal and vertical planes. SlipH through WallV are new
matched synthetic planes. Roll pools all four released views and Both
pools the synthetic pair. Scores relative to the zero increment are

| Training boundary | Raw model on Roll | Adaptive on Roll | Adaptive on WallH | Adaptive on WallV |
| --- | ---:| ---:| ---:| ---:|
| Free slip (full) | −9.21 | −0.98 | −4.96 | 7.42 |
| Half of each (mixed) | −8.70 | −0.88 | −4.71 | 7.77 |
| Constrained (plates) | −8.15 | −0.92 | −4.78 | 8.47 |

The gap between the horizontal and vertical planes remains after the
source change. The small change on Roll varies with initialization.

## Architecture, exposure and fitting time

[Attribution](../attribution.py) and [scores](attribution.csv) hold the
study subsample, initialization seed and batch size fixed. Earlier uses
the older random transport augmentation, sparse restores a large part
of the empirical source, and full interleaves 3D convection, cross-plane
transport, wave packets, Stokes flow and other simulations. A matching
index means a matched position in the selected training set. Source
comparisons intentionally replace the corresponding examples.

The first horizon comparison used a different maximum sample array
length. Sampling each of three streams sequentially changes where the
second and third streams start. The extra full-prefix runs fix this.
Only compare full-prefix at 8,192 steps to full at 16,384 steps for
a horizon effect. The program checks both stream digests. For both
models the first hash starts 700d7bd23da5ca and the second starts
66353a84d20a4f. No quality-based stopping is used.

| Reader | Steps | Long acoustic | Simulated plume | Released Roll |
| --- | ---:| ---:| ---:| ---:|
| LiftNative | 8,192 | 28.26 | 64.69 | −8.87 |
| LiftNative | 16,384 | 34.42 | 68.21 | −11.13 |
| PastWave | 8,192 | 24.02 | 42.87 | −2.32 |
| PastWave | 16,384 | 30.73 | 48.80 | −5.83 |

Longer optimization helped both acoustic and simulated plume scores and
hurt both on Roll for this initialization. The reduced experiment cannot
predict a learning curve at full source diversity or establish why the
original full H29 network scored positively. It rules out the claim that
more optimization alone reliably fixes this transfer failure.

## Identifiability

[Initial source evidence](source.csv) evaluates 24 combinations for a
single initialization. [Orientation search](orientations.csv) logs 162
unique development combinations including failures. It uses the complete
H29 and acoustic sets and a deterministic stride-31 subset of other
simulated cases. Blank Brier entries indicate no probabilistic fit in
that scan. [Replication](replication.csv) repeats seven choices on all
28,768 examples, two boundary conditions and three initializations.
All diagnostics use test labels only after the reader is frozen for a
given exploratory trial. We inspected the results while designing H31.

The Brier target is a lower central field error than Hold for the
particular prediction. Accuracy and difficulty both change with the
prediction. Compare the forecast to its own source constant before
comparing Brier scores across methods. Success probabilities in this
table are pooled over a simulated-heavy mixture. They do not demonstrate
calibration within a new physical system.
