# Comparators on the fixed exterior arrays

These implementations adapt methods to a 75-scalar input with staggered
timestamps and one shared strip readout. They are not official checkpoints
or claims of best published performance. The core is the last 4 by 4
change inside a predicted 4-time, 4-position, 10-depth strip.

* [Reference](reference.py) includes a residual multilayer perceptron,
  a coordinate trunk with a measurement-dependent branch and inner
  product, a GRU-style decoder with masks and two residual lifting
  variants. A pointwise control drops contrast supervision. The Fourier
  convolution, local, multilevel and attention encoders see an ordered
  cylinder of 32 peripheral positions with a distinct channel for
  each lag and radius. A mask accompanies each value. The Fourier
  layers retain the DC mode and ten sine/cosine pairs, with learned
  complex matrices, local linear paths and GELU. Convolution here is
  periodic on that sensor ordering, not on the unknown interior field.
* [Strong](strong.py) adds a masked LSTM with a shallow dense decoder
  motivated by [SHRED](https://arxiv.org/abs/2301.12011). The second
  adaptation uses sparse-to-latent and latent-to-query attention as
  in [Senseiver](https://www.nature.com/articles/s42256-023-00746-x).
  It concatenates sensor values, local scale summaries and positional
  encodings in space and time. Each of 160 fixed output queries has
  its own coordinate. These methods have the same increment and
  paired loss as the main reference group. No solution at the prior
  time step is supplied to any network.
* Projected and Direct remove the unused optimization graph of
  [Transit.Direct](TRANSIT.md). They preserve the matched loss and
  1024-wide decoder hidden layer, using respectively orthogonal and
  physical coordinates for the last 160 outputs. Symmetric removes
  the unused packet operations from [Orbit.Cartesian](ORBIT.md).
  It has the same supervision, orientation, feature map and gain.
  Unweighted and Intensive test the contrast weights 0 and .31,
  and SymWide increases the main width from 384 to 512.
  Trimming a final matrix changes initialization and arithmetic.
  These are new training runs, never reused old checkpoints.
* Temporal observations are not dense. The LSTM receives every
  lag from −12 to 0 with masks, including fully empty lags. A reader
  can learn from gaps and from absolute level. Changing the latter
  can break transfer. Fixed-array, level-blind and individually paired
  comparisons are needed before ascribing an effect to an operator.

None of these models receives a trajectory ID, solver indicator or
partner at inference. Paired supervision, where used, exploits more
structure in the **training** labels and is available to the comparison
models as well. The same training budgets apply to unpadded variants.
Run `python -Bm continuum25.strong` and `python -Bm continuum25.reader`
for CPU checks of losses, gradients, singleton and restored predictions.
