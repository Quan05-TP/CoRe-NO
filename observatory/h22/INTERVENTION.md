# Does the prediction change for the right reason?

This is a **secondary** mechanism test on reserved blocks from the
[crossed bank](CROSSED.md). It cannot nominate a method, supply a
feature or change a public prediction. [Exterior-only probe](intervention.py)
and [curator](sensitivity.py) have separate entry points. No additional
training runs are required. This is not a seventh public test system.

### Sampling and isolation

* Reserve the two wave files with index 3, the eight heated runs with
  file index equal to 3 modulo 4 below 32, and the eight slab starts
  with $(i+\lfloor i/8 \rfloor)\bmod 4=3$ below 32. All files are
  absent from training, validation, calibration and policy design.
* Keep 256 stratified and 256 smooth-medium wave quartets, 32 heated
  quartets and 64 slab quartets. Use **256, 256, 8 and 8** independent
  groups for resampling. The four heated blocks sharing a clock and
  the eight views of one slab start stay together.
* Only 124 exterior coordinates are packed. The manifest includes
  hashes of the full 18 simulation files and ordered exterior matrix.
  After the [registered timing correction](RESOLVABLE.md) the SHA-256
  of the 2,432 by 124 little-endian row-major float32 inputs is
  `dc6d881340e0a763c5be4082948c0257fd857f5acf9789652e10f507bcb19a6d`.
  This supersedes `bb026d3e8f687f6264d0253604f1545825a898df8a965668065cdeae77598a8c`
  from the original pilot audit. The [final receipt](stock.json)
  also fixes the hash of the .npy file and all 18 source hashes.
  Negative copies of the first 2,048 wave rows are generated in memory.
  Each arm receives the 75 values in one fixed layout independently.
  Both layouts are examined. The external pilot, masks, policy and
  primary competition stay unchanged.
* Use the validation-selected snapshot, without adapting or
  recalibrating on these queries. Record the extra time separately,
  including a separate application of the closed-form training rule
  with the same seed. Predictions enter the same sealed receipt as the
  public forecasts. The scorer rechecks inputs, archives and label
  correspondence before calculating any effect.

### The signed contrast test

For a scalar or vector output $Y$ let the four rows correspond to
$(s_0,m_0),(s_0,m_1),(s_1,m_0),(s_1,m_1)$ in that order.
Use the [orthogonal matrix](factorial.py) with rows
$(++++),(+-+-),(++--),(+--+)$ divided by two.
Compute the energy of each transformed **error**, normalized by the
energy of the corresponding transformed solution. Report percentage
reductions over a zero response, uncentered cosine and predicted scale.
Keep the mean term, medium, source and interaction separate. Never
compute the relative error for an individual near-zero difference and
average unstable ratios. Also report direct paired changes when only
one factor is varied, divided by two to keep the units comparable.

Writing $C,M,S,I$ for the four vectors, the mean squared signal is
$(\|C\|^2+\|M\|^2+\|S\|^2+\|I\|^2)/4$ up to a common division by the
number of output pixels. The change in medium at the two source levels
gives $(M+I)/2$ and $(M-I)/2$ with the prescribed half differences
(up to the sign convention). Thus the mean squared medium change
is $(\|M\|^2+\|I\|^2)/4$. The same identities hold for prediction error.
A model may score highly on the common response while missing the
medium entirely. A purely additive response model has $I=0$ so it
cannot have positive interaction skill when interaction energy is
nonzero. This is a statement about the response function on a quartet.
It does not require a unique neural representation of the medium.

### Reversing only the acoustic excitation

For these linear wave simulations reflection of every exterior value
has an exact target of $-Y$. Keep the original and reflected errors,
the error for the odd component against $Y$, and the squared size of
the even component normalized by original signal energy. The average
of the two orientation errors is the sum of odd error and even energy
by the parallelogram law. A zero predictor is perfectly odd and recovers
nothing. A positive accuracy result has to accompany the symmetry.
The original simulator samples a restricted distribution of sources.
Reflected excitations constitute a distribution shift. No symmetry of
this kind is assumed for temperature under convection.

### Inference and interpretation

Report every method, including Hold and Trace. On each layout and effect
compare the preregistered nominee with the strongest other reader. Use
2,000 joint cluster and training-seed bootstraps with the strongest
rival reselected on each draw. The difference is **percentage points
of zero-response error**, not the primary relative RMSE metric. Keep
energy shares visible. There is no ranking on the even defect, for
which zero is always attainable. With only eight groups per thermal
bank, treat those bands as descriptive. This mechanism test uses exact
finite perturbations in simulation. It cannot by itself establish
transport to an unseen archive, identify a PDE parameter or support a
causal claim about a measured fluid.
