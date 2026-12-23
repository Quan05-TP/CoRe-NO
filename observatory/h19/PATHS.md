# Which observed pulses can physically arrive in time?

This is a historical diagnostic on the 96 maze trajectories in the
[H15 stress test](../h15/RESULTS_ZH.md). The measurement locations and
response are unchanged. We read only their archived material densities
after H15. Training and prediction have no access to the density maps.

The [simulator](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_maze/blob/main/generation/acoustics_2d_interface_maze.py)
uses c = 2/√ρ on [−1,1]². We checked the stored density for every case.
The passage speed is 2/√3. The walls have density 1,000,003.
With pixel width 2/256 and frame duration 4/201, the time to cross the
free space from the nearest allowed exterior cell to even the edge of
the deep center is at least (102−64) × (2/256) × √3/2 × 201/4,
or about 12.9 frames. The short plan measures back four frames and
forecasts at most two ahead. Its observations cannot physically launch
a new acoustic disturbance in the center by the forecast time.

For the long plan we also estimated the first geometric arrival.
We give each reading the entire support of its coarse pixel. This
optimistically credits one scalar with all possible launch locations.
Each path segment has endpoint-averaged slowness. A shortest-path
calculation on the eight-neighbor 256² lattice adds each station's
earliest measurement time, followed by a minimum over stations.
The graph can both round around corners and overestimate oblique path
length. This is a diagnostic, with no guarantee of a strict bound for
the continuum through a particular maze. It does not model amplitude,
interference, numerical dissipation or correlations from a common
unobserved source.

| End frame | Center pixel fraction reached | Coarse cells touched | Coarse cells with majority reached | Fraction of squared change in touched cells |
|---|---:|---:|---:|---:|
| +1, long | 39.48% | 61.07% | 37.63% | 77.71% |
| +2, long | 42.03% | 64.52% | 39.39% | 82.83% |
| +1 or +2, short | 0% | 0% | 0% | 0% |

Replacing all walls by passage material puts every deep pixel inside
the long-plan arrival region by +1. The same pressure increments are
used in both weightings. The wall removal comparison changes only
the graph distances. An arrival does not mean the phase of the target
is known, just as a late arrival does not imply independence of the
two trajectories. Stronger tests require separating common-cause
prediction from direct transmission and comparing response
distributions under exactly repeated observations.

See the [measurements and source hashes](routes.json). Reuse the H15
maze folder with local history and answers. The extraction downloads
one density table per historical trajectory.

```bash
python -m observatory.h19.routes fetch densities
python -m observatory.h19.routes report path/to/h15 densities routes.json
```
