# Distinguishing an unpredictable response from a small response

[All 30 fits](stress.csv) · [Intervention](stress.py) · [Likelihood](witness.py)
· [Marginal gains](benefit.py) · [Earlier exchange test](exchange.py)
· [Time swap](order_check.py) · [Diagnostics](temporal.csv) · [Reserved test](TEST.md)

The experiment is motivated by excess response magnitude in
[H42](../trial42/RESULTS.md). It uses role 1 source development
simulations only. Neither new test supplied any measurement or
endpoint. The first seed covers 20 variants. Five were repeated on
two other seeds. Guard against selection bias when reading the latter.
The training bank, sampling within a seed, batch, optimization and
development clocks are the ones in [H43](../design43/CONTINUATION.md).
All comparisons use the same 67 plus eight exterior scalar queries.

For each of 13 generator blocks with 576 windows, fix time zero and
replace each past snapshot with a cyclic shift of rows within its
block. All positions inside a snapshot keep their relationships.
The shifts are different at all four times. The units test rescales
each donor to the receiver's prefix mean and standard deviation. Raw
uses the values directly. Family and prefix statistics are used only
by the experimenter to construct the exercise. They are not passed as
input to a reader. For test stress only, present the two hypothetical
future responses +y and −y with equal weight and identical input. For
any prediction d, the triangle inequality gives

    (‖y−d‖ + ‖y+d‖)/2 ≥ ‖y‖.

Zero is optimal by construction in both stress tests. The same test
retains the natural chronologies and responses. A reader that always
reports zero scores one on all three, including the first. These
numbers are means of ratios over blocks, averaged equally over four
families. Each ratio divides summed spatial error norms by summed
response norms. Smaller is better.

## Development results

|8,192 steps, 3 seeds|Natural|Units|Raw|Raw convection|
|---|---:|---:|---:|---:|
|NoLong|0.60491|2.26109|2.97591|7.1234|
|Witness|0.60815|1.02440|1.40928|2.4668|
|Stop|0.61454|1.00602|1.19567|1.7244|
|Benefit|0.61420|1.00452|1.20738|1.7716|
|WeakNull|0.60964|1.01213|1.43582|2.5885|

|48 seconds, 3 seeds|Natural|Units|Raw|Raw convection|
|---|---:|---:|---:|---:|
|NoLong|0.60988|2.14351|2.84376|6.7917|
|Witness|0.61747|1.02306|1.37530|2.3523|
|Stop|0.62251|1.00558|1.18341|1.6791|
|Benefit|0.62319|1.00345|1.18752|1.7047|
|WeakNull|0.61543|1.01292|1.39789|2.4653|

With 8,192 updates, Witness lowers wave risk from 0.53639 to
0.53451 and heat risk from 0.52437 to 0.52312. These small
improvements disappear under the time limit. Its cost on the last
three groups of delayed pulses is larger than either gain. A direct
penalty on unreliable predictions trades valid response for safety.

## What the probability and decision mean

Train a balanced binary classifier with positive intact prefixes and
negative spliced prefixes. The negative construction is batch-local
and matches observable nuisance contrasts with randomized donors.
With unrestricted capacity and population loss minimization the
Bayes logit is the log density ratio of these *two training laws*.
Real data can depart from both. A potential failure mode is matching
the relative noise floor or detecting discontinuities between
simulated batches. Neither establishes physical irrecoverability.

With a forecast d already proposed by the reader, estimate the gain
in norm loss for increasing a scalar multiplier by 1/8. The head
sees the available features and forecast, with no gradient into the
proposal. Divide each realized gain by ‖d‖/8 for nonzero d. These
increments lie in [−1,1] by the reverse triangle inequality. Convexity
of norm loss makes them nonincreasing. Conditional expectation
preserves order. Project the learned vector onto the decreasing
cone and truncate to [−1,1]. For a mixture with intact weight p
and a possible additional symmetric law, p g − (1−p) is a lower
bound for the normalized conditional gain in one step, provided
g is the true intact gain. The other law can attain the negative
unit bound at zero response. Choose the longest initial segment of
positive lower bounds, possibly empty. This discrete rule optimizes
that lower bound, not a general worst-case physical guarantee.

Benefit estimates p with the classifier above. WeakNull shifts its
logit by 1.4. Witness multiplies d by p directly. Stop uses the
positive part of 2p−1. Neither the probability of a real null nor
the sign of its gain is known on a fresh physical system. The reported
success probabilities are approximations. In particular a classifier
posterior does not recalibrate a forecast after changing its length.
The evaluation measures this gap.
