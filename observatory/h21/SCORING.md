# What each comparison can establish

See the [prospective design](PROTOCOL.md). Each number below is
computed separately for independent readers. Never form a forecast
by taking the mean of seed outputs. No legal reader sees future
observations, another query or a test outcome. Diagnostics that
require test outcomes are always separate from the contest.

## Reproduction

On the matching development and query exports, let ROWS, DAMP and
PAIR be the three directories containing blind.json and table.npz.
Let WORK contain these same directories as h20b, h21b and h21p,
simulation and development files plus the first curator under h20,
and the remaining curator under h21. Give the trainer access to the
required simulator arrays and development files only. TRIAL must
be a fresh directory. Limit BLAS, MKL and OpenMP to one thread.

~~~sh
python -Bm observatory.h21.check SIM cuda
python -Bm observatory.h21.select SIM TRIAL
# Publish the hash of TRIAL/nomination.json as NOM
python -Bm observatory.h21.run SIM TRIAL ROWS DAMP PAIR NOM
python -Bm observatory.h21.lock seal TRIAL NOM
# Publish the hash of TRIAL/seal.json as PIN, then pass to the curator
python -Bm observatory.h21.tournament TRIAL PIN RESULTS WORK
python -Bm observatory.h21.tournament replay RESULTS
python -Bm observatory.h21.channel TRIAL PIN RESULTS WORK
python -Bm observatory.h21.recover TRIAL PIN RESULTS WORK
python -Bm observatory.h21.direction TRIAL PIN RESULTS WORK
~~~

Time limits are machine-specific. Retraining yields a new receipt,
even on the same GPU. The replay command, in contrast, uses only
cluster.npz and inference.json and checks the published estimates,
winners, ranks, counts and intervals. The trial inventory includes
every source directly under h15 to h21 and the protocol hash.
Do not include training inputs, forecasts or answer banks in Git.

## Contests

[Main](tournament.py) distinguishes the pilot decision, two fixed
designs and the expanded roster with all 249 reader/design pairs.
Labels in main.csv identify the strongest opponent within each panel
and include percentage gains over specified references. A tie for
first place has gain zero. Positive gain and eight wins plus strictly
positive lower endpoints are all required. Both the timed and 1,024
step tables matter. Paired bootstrap uses the same seeds across
panels. The resampling unit for the two supplementary thermal runs
is one shared initialization. They are never resampled or ranked as
independent systems.

The global nomination is never reselected on tests. The strongest
opponent changes on every resample. This convention is stricter than
a confidence interval against a single previously fixed rival.
The per-seed comparator is the smallest mean risk within that seed
and panel. Power is limited by the number of independent settings.
Neither a failure to meet this rule nor a tie demonstrates equivalence.

The acquisition diagnostic compares the deployed choice to both
static arrays, a random choice with matching frequency and the lower
risk on each test trajectory after averaging risks over seeds. The
last needs answers. It is unattainable by the policy.

## Diagnostics

* [Signed fields](channel.py). Use the RMS of the eight pilot
  innovations plus 0.005 times the pilot standard deviation, floored
  at 1e-12, for a common scale before radial saturation. The real
  and imaginary cross-products at each depth pair and the directed
  cross-scale products are joint second moments. Also evaluate the
  signed quadrature on all five depths behind the pilot stations,
  with unit weight and with innovation weight. The angle is in
  radians, oriented prediction times conjugate truth. Absolute phase
  and relative phase are different quantities. Angular error has
  little meaning when coherence is small. Report the signed changes
  in four nested square means, their differences and texture.
* [Recoverability](recover.py). Average the Brier scores, ROC areas,
  10-bin equal-width calibration errors, true and predicted mean
  gain per unit action across independent fits. Record ties and
  missing AUC. For each bin compare the observed success fraction
  with its average estimated lower and upper moment bounds. These are
  empirical diagnostics under shift, without a distribution-free
  guarantee. Price abstention as a zero forecast. If all examples
  are rejected, accepted risk is undefined. Check the [ray identity](RAYS.md)
  at each radius. Compare the predicted lower term and realized
  gain, also the cost of rejecting uncertain actions.
* [Direction](direction.py). Write s for forecast RMS, u for its
  unit direction, p for the RMS inner product of u with truth, and t
  for truth RMS. Set p to zero if s is zero. The smallest squared
  error on that ray is t² − max(p,0)². The additional squared error is
  (s − max(p,0))² + 2s max(−p,0). Report error after one optimal
  constant multiplier on a whole panel and after the optimal separate
  nonnegative or signed multiplier on each instance. These are
  diagnostics with hindsight. No single multiplier can beat the first
  of those oracle scores. No magnitude-only rule in this direction
  can beat the second. None is an upper bound on a different decoder.

Tests with synthetic inputs are in tests_channel, tests_recover,
tests_panels, tests_tournament and tests_paired_risk.
