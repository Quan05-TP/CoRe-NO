# Retrospective checks on the six H53 panels

These are post-test analyses on the original windows. They do not alter
the competition, weights, eligibility or ranking in [RESULTS](RESULTS.md).
They are kept separate from tests on new data.

## Repeat old predictions and evaluate the later readers

The eight lane jobs use the earlier 14 exterior-innovation readers and
eight mean-separation variants without further fitting. The input archive
is the original held53a with 75 exterior readings per layout and window.
There is no adaptation to the system. Only the original 12 primary
layouts are scored. The original cohort was already known when the
architectures were proposed. Two controls must replicate their previously
recorded risks on each seed and panel before new scores are reported.
The maximum absolute tolerance is 0.00001, to allow changes in CUDA batch
boundaries. Provide the previous eight successful lane logs in PREVIOUS.
Each worker should see exactly one GPU.

```bash
python -Bu -m reach53.revisit PRED S PREVIOUS held53a fit53a proof53a center53a
python -Bu -m reach53.revisit replayout53a report PRED answers53a results53a
```

Run the second command once, when all S from 0 to 7 have finished.
The reducer uses the original paired unit sums for the first 48 methods
and recomputes identically grouped sums for 22 more methods. It checks
the reference risk for a zero predictor on every reported subset.

## Historical analytical estimators

For each PANEL in Inclusion, Interface, Buoyant, Layer, Euler, Planet,
run the first command on CPU. Keep the BLAS and OpenMP thread count at
one. After all six, run the second command once.

```bash
python -Bu -m reach53.trace_replay predict TRACES held53a PANEL
python -Bu -m reach53.trace_replay score tracedata53a TRACES held53a answers53a results53a
```

[Trace](../interval46/trace.py) uses 44 propagation priors with evidence,
pilot error and disagreement shrinkage. TraceJ0 uses the corrected radial
prior from the same module. Both are frozen. They cost CPU work at
inference and have no fit clock. They see the same 75 readings but do not
receive the learned readers' training budget. Neither was in the registered
pool. Both use a signed current increment. Cross uses the original sites,
time scale and normalization. [Tests](test_trace_replay.py) require
exact agreement with the upstream prediction on Cross, including both
the uncorrected and corrected radial rules. Four of the original Cross
precision matrices have a negative eigenvalue below −0.000001. Keep
both results and prefer the corrected one when discussing robustness.

For the primary layouts, translate coordinates into the same central
target frame, extend the original covariance functions to these sensor
positions and count observed intervals as nominal ticks. Multiply the
predicted increment by the requested duration divided by the mean
observed interval. This is a secant approximation for step two and for
unequal spacings. The prior spectra and shrinkage rules are unchanged.
The periodic components can alias widely spaced sites. These results
describe this specific extension and do not bound alternative fits
or a redesign of the priors.

Both reducers need the original paired archives. A new run using
different hardware or random draws must bind its own recorded digests.
Keep the original record and checksums intact.


## Unequal sampling on the Planet panel

Keep the trained 42 neural predictors and six stationary predictors fixed.
Use all 12 primary layouts on Planet. Preserve each observed scalar reading,
mask, mean native interval, lag and grid coordinate. Change only the ratios
of intervals to their nominal values. The measured arm must reproduce
each originally recorded model and seed on the four spatial subsets with
absolute normalized risk discrepancy less than 0.00001. Prediction uses
no interior reference. Use one CPU process, eight independent GPU lanes
and one reducer after they finish.

```bash
python -Bu -m reach53.planet_clock PRED cpu held53a
python -Bu -m reach53.planet_clock PRED S PREVIOUS held53a fit53a fit53b
python -Bu -m reach53.planet_clock OUT report PRED answers53a results53a
```

The reported change is nominal minus measured normalized error. Positive
values indicate a benefit of using the actual relative durations. The
paired interval over seeds and initial states is descriptive. This
sensitivity analysis does not simulate collecting a different trajectory
at exactly regular times.
