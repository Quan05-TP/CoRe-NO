# New trajectories and new physical process

Prospective collection guard. No tuning or evaluation on the following
data until a separate reader contract is posted. Measurement support is
the same exterior-only 75 scalar problem as [the previous
evaluation](../transfer24/DECISION.md). Candidate algorithms can use
results already released from older trials, including the old wave
and convection families. No ID, medium, elapsed time, archive label
or sibling observations enter a reader. Both forecasts of a 75-reading
policy must be scored individually. Offline acquisition uses one pilot
of 16, followed by 59 disjoint readings. Target the 16 central changes
at +2 minus +1. All measured values have time at most zero. Retain
every failure and numerical tie.

* Use fresh samples of [Wave-Layer](https://huggingface.co/datasets/camlab-ethz/Wave-Layer)
  and [Wave-Gauss](https://huggingface.co/datasets/camlab-ethz/Wave-Gauss).
  Select global IDs **9012 to 9491** inclusive in each for increased
  precision, 480 per archive. Use the previous timing, geometry and
  orientation. Check for collisions against the earlier 2,296
  initial hashes and within this selection. These are blind examples
  from official training partitions, not a new physical system.
* Use the first version of [Cheng et al.](https://zenodo.org/records/18449273),
  CC BY 4.0. This is a **new physical setting**, a porous stratum
  with Darcy flow driven by a concentration gradient. The
  [paper](https://doi.org/10.1103/vp58-v6xc) specifies bottom
  concentration zero, top concentration one. The second component
  of the point data in the solver output has this signature in
  header checks on a development frame outside the candidate windows.
  Do not use the first component, permeability or images.
  Retain stored orientation. Do not relabel it as temperature.
  Include all 92 paths in the four solution archives. Cutoff 118,
  family of time indices 106 through 120 in each, 100 solver steps
  between successive frames. Use full-domain non-overlapping cell
  averages on a 20 by 20 grid, and withhold all times in the
  10 by 10 center. No other view of a trajectory enters the estimator.
  Verify byte ranges, member CRC, dimensions, storage, regularity,
  no gaps or overlaps in the grid, finite values and unique paths.
  Keep scores by nominal Rayleigh number, heterogeneity and
  correlation length. Repeated conditions may share random fields
  and preparation. This is a **fixed test grid** of conditions.
  Sensitivity to omitting a Rayleigh number or a length is more
  informative than treating the 92 paths as independent draws.
  Report all, including low-change steady cases. No claim of
  coverage for independent initial states from this panel.
* The Darcy pass checks transfer of an operator to a new equation
  and scalar. It cannot substitute for a temperature task. Register
  any further external source before running predictions on it.
  In parallel [independent intervention tests](../transfer24/crossing.py)
  use temperatures and new random inputs to a known simulation family.

No public solution labels enter optimization or hyperparameter
selection. Header checks on pre-window values and coordinate checks
are for the data custodian. Public archives and raw trajectories stay
outside this repository. Store hashes and aggregate diagnostics.
