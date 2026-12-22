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
  source revisions and a group hash rule, 32 per chunk. No fitting on these
  files. Response pressure at 52 minus 51. Most recent observed frame 50.
* [Markmann et al.](https://huggingface.co/datasets/tmarkmann/dataset-rbc-fno),
  MIT, 2D Oceananigans. The first variable in the raw file has the conductive
  temperature profile, consistent with the [training code](https://github.com/HammerLabML/RBC-FNO-Surrogate/blob/main/src/rbc_fno_surrogate/data/datamodule_2d.py).
  The data card channel list is inconsistent with this file. The intermediate
  cache orders vertical velocity, temperature and horizontal velocity.
  Use temperature 502 minus 501, observations up to 500. All seven
  Rayleigh numbers, same initial states reused across conditions. Keep
  the official test panel (20 starts) and a custom holdout from the final
  ten writer slots of the train archive separate. Writer slots are ordered
  by HDF5 object header offset, not interpreted as names in the file.
  The published validation trajectories share initial conditions with
  the official test set. They were quarantined upon detection, after
  metadata and early-frame physical consistency checks. No model trained
  on them. Do not count conditions as independent starts.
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
