# What a pair of additional measurements can resolve

A designed identifiability experiment, separate from transfer to experimental
archives. Run `python -m reach53.pulses` for the exact independent sign check.

For unit direction $n$, speed $c$, width $w$, and center $d$, let
$s=n^T x-ct-d$. Both $f(s)=\cos^4(\pi s/(2w))$ on $|s|<w$, zero elsewhere,
and any smooth function of $s$ solve the constant-speed scalar wave equation
on the plane. The compact pulse has three continuous derivatives at its edge.
Combine two unit-energy pulses, each multiplied by an independent fair sign.
Both have the same speed. Optionally add broad waves with the same two
trajectories, independent of both signs. This makes direction information
potentially observable without disclosing the narrow pulses' signs.

We condition on a deliberately rare geometry. Both pulses vanish on all
25 original sensors at all three observed times. Each appears at exactly
one of the eight remaining sensors, and at different ones. All 28 possible
location pairs receive the same weight. The narrow-pulse responses are
normalized so the centered one-tick change on the central 4 by 4 patch
has squared norm one for each pulse. The selection of these examples is
part of a mechanism experiment. It cannot establish a frequency or
irreducible risk in any natural population.

### Certificate

Give an oracle the two templates, candidate locations and broad waves,
but withhold the two signs. Let $H$ be the number of distinct concealed
signs exposed by a chosen action. For independent signs the conditional
mean retains all revealed contributions. The centered conditional MSE
per site is $(2-H)/16$, since the cross term has conditional expectation
zero. The two templates can be correlated or even collinear. The statement
concerns recovering each sign and mean square risk. Four distinct target
fields are not required. Enumeration also verifies this from the physical
values at every one of the 45 pairs, without consulting a presence flag.

|Rule|Expected signs revealed|Oracle spatial MSE|
|---|---:|---:|
|Original 25|0|0.125|
|Uniform among all 45 pairs|0.4|0.100|
|Best fixed pair|0.5|0.09375|
|Exact pair of hidden locations|2|0|

Without the broad waves the 69 common observations are constant. No
policy using only that history can improve on the best fixed action
in expectation. With broad waves a gain requires an association between
observable direction and hidden location. Disconnecting the directions
at random is a negative control. The known-template bound at nonzero
noise or with unknown templates can be optimistic. Record actual
reconstruction error and the number of signs exposed separately.

The diagnostic sweep uses six layouts, three speeds and 112 template
pairs per condition. Template draws can recur within each location
stratum. We do not count 2,016 independent replications or transfer scores.


### Out-of-distribution diagnostic

The learned policy sees 69 measurements and metadata. No sign or
location label enters its objective. Its auxiliary training targets
are central responses and candidate values on virtual data only. Fit
with five template speeds and evaluate at three other speeds, using
all six layouts and separate templates. Repeat the evaluation with
the broad signal removed, randomly decoupled, or contaminated by
measurement noise (standard deviations 0.005 and 0.025 in field units).
For a separate wider-pulse challenge with proposed width in [0.56, 1.02]
and speeds 0.68 and 1.19, the rejection sampler could not populate the
balanced location strata at gap four. For example, at speed 1.19 and
step one no accepted template appeared in 200 batches of 8,192 draws.
The wider comparison is restricted to gaps eight and fourteen before
fitting any models to these examples. This support limitation is not
a proof that the excluded wave class is empty.
