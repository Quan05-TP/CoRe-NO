# H15 data boundaries

The endpoint is the next 2 minus next 1 primary scalar at the 16 central
cells of a 20 by 20 grid. The whole middle 10 by 10 square is hidden.
Remove native interior points before averaging exterior cells. Delay units
are stored frames. A single read is one scalar mean in one cell and frame.

## Held trajectories

* [The Well](https://polymathic-ai.org/the_well/), CC BY 4.0,
  [inclusions](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_inclusions)
  chunks 14 and 15 from the public train partition used as custom holdouts,
  [discontinuous](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_discontinuous)
  chunks 18 and 19 from the test partition. The selection function pins two
  source revisions and a group hash rule, 32 per chunk plus the remaining
  68 per chunk as a disjoint extension before unsealing. No fitting on these
  files. Response pressure at 52 minus 51. Most recent observed frame 50.
* [Markmann et al.](https://huggingface.co/datasets/tmarkmann/dataset-rbc-fno),
  MIT, 2D Oceananigans. The first variable in the raw file has the conductive
  temperature profile, consistent with the [training code](https://github.com/HammerLabML/RBC-FNO-Surrogate/blob/main/src/rbc_fno_surrogate/data/datamodule_2d.py).
  The data card channel list is inconsistent with this file. The intermediate
  cache orders vertical velocity, temperature and horizontal velocity.
  Use temperature 502 minus 501, observations up to 500. All seven
  Rayleigh numbers, same initial states reused across conditions. Keep
  the official test panel (20 starts) and a custom holdout from the final
  ten writer slots of the train archive plus nine more slots (31 through 39)
  separate from official test data. Writer slots are ordered
  by HDF5 object header offset, not interpreted as names in the file.
  The published validation trajectories share initial conditions with
  the official test set. They were quarantined upon detection, after
  metadata and early-frame physical consistency checks. No model trained
  on them. Use writer slots 21 through 30 of the train partition for
  development only. Slot 20 fails the initial-condition check against
  official test and is never used. Do not count conditions as independent
  starts. No more than 19 independent starts in the custom panel and 20
  in the official panel. The same starts recur across all seven settings.
* H14 is a historical development benchmark only. Some long lags are
  absent there. Such comparisons are omitted. No historical response is
  part of the two randomized numerical solvers.

## Simulated sources

The pressure solver is a finite-volume approximation with two reflecting
and two damped faces and implicit face density averaging. The 2D convection
surrogate solves a projected vorticity/temperature system on doubled height
with odd extension, subgrid filtering and randomized drag. It uses free slip.
Neither solver makes a claim of reproducing the reference DNS. Do not use the
stored simulator parameters or trajectory names as model inputs. The first
flow archives use a reader correction for a deterministic time-independent
background offset. The stored scalar increment cancels the background.
The dispersion-only controls operate on relative time and space in grid units.

Only the curator reads raw held data. The estimator receives the selected
observations and their coordinates. Targets stay in a separate directory
until predictions are sealed. Code revisions and the actual scoreboard are
tracked separately.

### Additional simulated boundary and solver controls

The four numerical source pairs comprise 3,809,280 trajectories before
partitioning. The two base and expanded pressure panels use a second-order
wave update. The next two integrate pressure and velocity using directional
Riemann solves and a monotonized-central limiter. In the last one the
reflecting faces are both normal to the x axis, consistent with the
[documented configuration](https://polymathic-ai.org/the_well/datasets/acoustic_scattering_inclusions/).
Initial shapes, material generation and grid are approximate independent
priors. The first two thermal panels use free slip, the third varies aspect
ratio and near-wall drag, and the last projects tangential velocity to zero
at both plates after each step. This is a finite-resolution projected
surrogate, not the Oceananigans DNS. The [earlier author paper](https://arxiv.org/pdf/2501.16209)
describes fixed temperature and no slip. Source times vary. We do not assume
a solver time step equals one saved step on every archive.

All eight input panels were checked against their raw compressed simulation
batches, including every selected reading, the 16 targets, and the split
index. A shared-file preparation race during development led to six worker
exits. Only the completed archive passed to training, and all six exited
workers were relaunched. Production uses one designated writer.

The 6,112 batch files use 5,344 distinct integer seed values. There are
384 shared values between transport and thermalV, and another 384 between
reflect and noslip. The solvers initialize different fields, but the batch
pairs need not be independent. All repeated values belong to the same split
in both generators. No seed crosses a development, calibration, design or
fitting boundary. Population counts below the batch level refer to
trajectories, not independent simulation interventions.

### Boundary provenance

The acoustic inclusion overview and the [published generation
code](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_inclusions/blob/c17cd1d16fd351594ccea628e575650b404c4a91/generation/acoustics_2d_interface_random_medium.py)
give different descriptions of the reflective faces. The generation code
assigns a wall on the lower side and extrapolation on the upper side of each
coordinate. The original numerical prior uses this orientation. The fourth
wave panel tests a boundary shift motivated by the overview. The fourth
pair is called "match" in development scripts only for historical reasons.
No conclusion relies on the source integrator being identical to the target.

We separately test an unseen topology using [The Well maze
data](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_maze),
96 SHA-ordered trajectories from train files 12 and 13. Stored time coordinates
are used to validate the archive (4/201 per step). Pressure-only estimator,
history up to frame 50. Keep its scores apart from the primary comparison.
