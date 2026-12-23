# Pre-confirmation experiments

This directory is under development. A separate locked evaluation is in
[H17](../h17/PROTOCOL.md). This work does not modify H15–17 training.

* [The target and a convex surrogate](THEORY.md) describe how information
  about the *direction* of a response differs from information about its
  magnitude. [moments](moments.py) partitions responses at training time.
* [scattering](scattering.py) tests relative phases measured from
  temporal and spatial portions of the exterior input. It synthesizes
  a third response at the sum of signed wave vectors and frequencies.
  Signed sums include difference frequencies. The phase condition alone
  does not specify an energy flux.
* [advance](advance.py) constructs a time shift on paired complex
  amplitudes followed by spatial transfer. The matrices need not commute.
  [losses](losses.py) superposes errors at overlapping forecast origins,
  giving an explicit comparison to shuffled and unlinked training.
  All reported predictions still take one input per trajectory.
* The contact graph and plate simulators generate new samples independent
  of held-out simulations. [sequence](sequence.py) stores adjacent
  windows from each draw. A trajectory and its neighbor stay together,
  and all arms use the same sampler.

Local screening uses a subset of eight numerical training sources with
only the center endpoint. Every test in the attached pilot logs uses
[historical data](../h17/archive.py). Neither paired nor dense training is
active in these local runs. The pilots screen capacity and units. Their
numbers do not test the linked-training hypothesis. Reproduce using
[scout](scout.py) and [sandbox](../h17/sandbox.py). A fixed local time cap
is hardware-dependent. Runs use seed 56231 for radial and 71832 for loss
diagnostics. A local run with seed 172903 compares coupled and separate
phase models. Treat all of these as exploratory.

All four acquisition scripts write a curator-side record. The only
evaluation files intended for fitting machines are the anonymous x-only
views in the blind folder. Exterior variability and time ordering were
checked on the archive before modeling. Hidden responses are quarantined.
