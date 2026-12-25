# Prospective sensor comparison on constructed pairs

This exploratory comparison follows [H31](../DECISION.md). It changes
no H31 input, decision or label. It asks how much of the ambiguity of a
specific pair is removed by moving some of the 75 measurements. It is
a decision between two known candidates, not free reconstruction.

* Fix origins with seeds 3188500 + 47 j, j from 0 to 7. The first four
  are for design, with a 24 by 24 by 16 grid. The other four use
  32 by 32 by 20. Do not use their separation under the new designs
  to change any position. While building this comparison the first
  finer origin had completed simulation and its summary for the
  original instrument was visible. The other designs on the finer
  grid have not been scored.
* [Generation](../velocity_pairs.py) varies initial velocity in a
  112-dimensional energy-orthonormal subspace while keeping the
  temperature fixed. It seeks directions that change the target and
  barely affect the 75 original values. Reintegrate each sign in the
  nonlinear model. Report every amplitude, both orientations, and all
  starts regardless of the quality of the construction. Amplitudes and
  orientations of a given start share the same initial state.
  The pilot has demonstrated numerical ambiguity, not typicality.
* A development draft did not remove the potential velocity before
  projecting the initial tangential traces. It failed an initial
  no-slip check in the replay. All its outcomes are excluded. The
  corrected procedure projects each velocity, checks its constraints,
  checks all starts before stepping, and archives the first state for
  independent [replay](../replay_pairs.py).
* The primary numerical diagnostic uses the independently implemented
  double-precision replay at half time step (0.00625), from the same
  single-precision warm state. Also report single precision and double
  precision at the original step, with another halving on origin zero.
  Hold the spacing at 0.5 units and amplitudes fixed. Time refinement
  of the rollout does not verify the warm state, spatial convergence
  or continuous dynamics. The finer origins have different seeds.
* The [layouts](layout_pairs.json) have SHA-256
  `c6761b9f962f12af3a5816c762dc98e13b8b4fb6bd610417a8fad33dc01a397d`.
  The layout file was generated from the four design origins only.
  [Code](../sensor_pairs.py) retains 16 common readings, selects
  59 further observations among 333 positions and times or moves one
  or four original readings. Use the same 256 pilot-conditional random
  layouts on all cases. The variance design ranks temporal and spatial
  locations by variance over both signs in the design pool.
* Compare the directional uncertainty of the original and redesigned
  instruments. Report the mean optimal sign error at independent normal
  measurement noise 0.001 and 0.01, with 0.0001 as a low-noise check.
  For adversarial coordinate errors use the half-gap in maximum norm
  at the same three limits. Show changes separately for each grid
  and origin. Do not count a pair that can be separated as evidence
  of low reconstruction error. The original instrument is deliberately
  targeted by this construction. It is essential to compare with random
  layouts, and to generate fresh difficult pairs against any redesigned
  layout before claiming robust recovery.
