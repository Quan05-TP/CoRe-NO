# Can we learn when an interior response should stay at zero?

[Source, comparisons and resource envelope](SOURCE.md) were fixed first.
The nominated method is **OrbitFlow on Cross**. This is a scalar
conditional-risk calculation. It does not simulate a physical flow.
The H47 and H48 scores informed this experiment. All seven existing
archives are development tests. Run the full 13 panels, contemporaneous
reconstruction and the two delays with the same signed target. Keep all
quiet or hard cases. Only the 75 scalars in one query and their fixed
geometry are available to predictors. No repeated measurement of the
same interior cell or observation of any cell in the excluded area.

## Direction and size

The reader builds a bank from two estimates of response from the
[H46 covariance library](../interval46/transport.py) and three learned
fields. A signed branch takes all eight square coordinate systems and
their sign inversions. It predicts coefficients for three spatial
expansions and transports predictions to the original frame. An even
branch sees the fit to exterior samples, agreement of predictions,
scale-specific power, and a Gram matrix. For each spatial cosine
coefficient and delay it allocates weights across the five responses
and a zero option. The resulting field u defines a segment from zero
to twice this proposal. Evidence in an observation can justify a
particular action without a unique underlying physical law.

Write the spatial inner product as the mean over the 16 sites. Let
N(v) = sqrt(<v,v> + 1e-5) on the training scale. With a fixed proposal
given the readings x and delay, set

    R(t) = E[N(t u - Y) | x]                   for 0 <= t <= 2
    d(t) = R'(t) / N(u)
         = E[<t u - Y,u> / (N(t u - Y) N(u)) | x].

Each sample slope is bounded by one in absolute value. Its derivative
is nonnegative by Cauchy-Schwarz, including at an exact match due to
smoothing. Differentiation under the conditional expectation is justified
by the bound N(u) on the first derivative. For finite conditional first
moment, the minimum occurs at the first nonnegative slope or the right
endpoint. At u = 0 every t gives the same prediction.

Learn this monotone curve on nine knots with squared error on detached
sample slope labels. Integrate positive increments before a tanh and
solve for a crossing by linear interpolation. Keep a direct field loss
so a zero gain cannot silence learning of the candidate. If the estimated
curve has uniform error e on the whole segment, integrating the derivative
between a true minimizer and an exact minimizer of the fitted potential
bounds the excess smoothed conditional risk by 2 N(u) e. This includes
interpolation error and does not assume a particular field distribution.
For the numerical solution a nearly flat increment is floored at 1e-7
in the denominator. An additional bound for excess risk from a displacement
of size s in the root is s N(u). The argument is conditional on a given
direction and distribution. It gives no guarantee of small e, adequate
direction, generalization to another system, or success on unsmoothed
test risk. A conditional descent estimate is not a physical certificate
of identifiability.

## Interventions

* NoBank erases both library predictions and the explicit library evidence.
  NoEvidence erases the explicit evidence but keeps both predictions.
* SingleGain ties the coefficient mixing logits across spatial modes.
  NoCurve fixes the final gain to one and removes slope supervision.
  NoRay uses a scalar sigmoid of the merit output instead, shared with
  its auxiliary target. This control changes two objectives jointly.
* NoCost removes all three auxiliary utility losses. OpenFlow detaches
  the selected gain in the main loss. The slope loss can still train
  shared upstream features.
* Replays keep the trained weights. Unblocked uses u. ConservativeRay
  keeps a response when its merit exceeds a quarter of predicted harm.
  NoLearned and LearnedOnly retain either contribution at the original
  gain. Their sum must recover the nominated output. DirectRay reuses
  the original gain for the first learned field.
* Refit Plain and NoSign from [H48](../orbit48/PLAN.md) in addition
  to the [eleven learned references](SOURCE.md). Include them in
  the primary reference pool even if they win.

## Decision

For **same**, reselect the best of 27 Cross references for each panel,
seed comparison and bootstrap draw. The historical sets previous and
strong have 21 and 24 options. Variants additionally includes refits and
post-fit actions from this study. The first test is reconstruction at
delay zero. Report both clocks and both delays separately, performance
against persistence and the stronger references, and whether the
increment over NoCurve survives. Apply the [replication criteria](../interval46/FIELD.md)
of positive differences for eight seeds, both budgets and paired lower
limits with 10,000 draws of seeds and physical units. No replication
claim for single units. These are unadjusted exploratory intervals.
The two convection planes are paired, as are the two A stages. Neither
pair constitutes two independent physical systems. Count rooms and
runs separately from queries and model seeds.

Use the [eight-slot training procedure](runner.py), [locked inference](forward.py)
and [receipt checks](audit.py). Reproduce the checks with
`python -B -m unittest law49.test_response` in the repository root.
The first 88 control fits precede 80 refits on one device per seed.
Each of the seven input bundles needs 341 unique output files.
All outputs must exist before the corresponding target file is read by
the scoring process. The same archive labels were already opened in H48.

|Stage|SHA-256 of source manifest|
|---|---|
|Controls|`40e37fd5d1dbd84ef47ee1bdd530530ea0fcddc81fb3f762bc542704f5b9386b`|
|Refits|`265cbd4875adae612d909deb32c30706771a6dc5040e7f615904837c0474f1b1`|
|Inference|`12920052691082bf502180a6032b3116459b9d3b56bcda017bd09488530d85eb`|
|Audit|`1e124f2d9eb42fde2c71a047368a46b928cc1b499f965349d4f1d1d7a640be31`|
