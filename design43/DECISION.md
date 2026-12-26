# H43 prospective test of exterior sensing and propagation

[Original reservation](RESERVE.md) · [Thermal reservation](THERMAL.md)
· [Development](SENSORS.md) · [Rules](protocol.py) · [Packet](package.py)
· [Training](deploy.py) · [Observation access](forward.py) · [Commitment](seal.py)

## Question and decision

Can a reader using only external histories choose useful reports
and reconstruct the signed change between two future times in
the central 4 × 4 cells of a missing 10 × 10? Test a single model,
**Coupling.Learned**, for all 13 panels and both budgets. Use all
45,660 windows. No per-panel selection of the nominee. No held
signals have entered a predictor. The new source archive and this
decision precede any H41 and H42 results. This is an internally
administered comparison. H38 failures motivated the work.

The seven public panels are the four reserved laboratory velocity
sets, measured sound, temperature in rotating convection and speed
in a heated cylinder simulation. Report six additional role 2
panels from known simulators. The latter do not establish transfer
to unknown physics. Never treat different velocities, masks or
initial conditions as independent governing laws. Use no internal
report to predict another report, no trajectory labels, clocks,
filenames, withheld scalar statistics or cross-window context.

## Policy and response

The prefix consists of 67 exterior scalars through frame four.
Purchase four more at frame four to complete a temporal stencil or
measure a spatial normal derivative. Based on these and the prefix,
spend four more on the remaining temporal stencil or on lateral
coverage. The [four programs](designs.py) are a restricted design
family over 16 possible current reports. The serving array contains
83 entries. A reader obtains exactly 75. Temporal completion uses
20 sites in total. The alternatives may use 24 or 28. Zero delay
and equal cost per scalar are assumptions. Nothing here demonstrates
a lower deployment cost.

The [policy](junction.py) is trained on matched outcomes of all four
programs on one sixteenth of each source batch. The first decision
is fit to a paired cost difference under the current second decision.
The second observes actual innovation magnitudes and phase products.
The reader is trained on its selected program with probability .72
on the other examples. The remainder explores uniformly. Individual
action costs are clipped for training only at the difference step.
The cost is a smoothed spatial RMS divided by a mix of observed
temporal scale and hidden response magnitude during training. The
resulting value functions estimate a training surrogate under an
evolving decoder. Test their utility on the actual forecast errors.

In [Coupling](continuum.py), estimate unit complex transfers between
two adjacent rows at each face from 40 frequency pairs. Compose five
steps toward the center, compare eleven steps with an observed
opposite-face jump, and use agreement to modulate each continuation.
A second set of features combines four normal and four tangential
contrasts with cross-gap and temporal slopes, cubic Hermite midpoint
continuations and their disagreement. These predictions are conditional
features of a learned response operator. Time, spatial scale and
reflection contrasts drive a shared signed readout. Missing histories
are continued using a curvature-damped polynomial and the actual
reports replace those entries that were requested. The model has
no access to withheld values when selecting a program.

For a noiseless single plane-wave coefficient with a nonzero complex
ratio u between adjacent rows, translation consistency predicts
a ratio u^11 between the two inner rows. The five-cell response is
a multiplication by u^5 and the temporal phase advance. This is a
consistency test under a hypothesis. Aliasing, interference, curvature
and sparse observations break the argument in general. Even perfect
agreement does not imply uniqueness. The second-order model tests
a different hypothesis on slow fields. A linear profile must have
zero residual when the right-hand inward derivative is reversed before
comparison. Test both identities in [audit_paths.py](audit_paths.py).

## Comparators and budgets

Use 253,440 simulation rows for all trained readers. A source row
contains exterior candidates and one central response. No dense strip
labels. Fixed readers use their own 75-scalar design on this bank.
All receive the same source bank, held reports available on request
and common measurement budget. For strict equality of realized
information replay the nominee's actual layout for each case, seed
and budget on each of six other adaptive decoders from their four
forced forecasts. Do not select by the observed answer. This last
comparison includes shared sensing decisions by design.

Fit 41 learned models for eight seeds. A single GPU owns a seed.
Take the state after 32,768 updates at batch 128 and the last
eligible 256-step checkpoint under 270 seconds from the same run.
Use the same draw hashes within a seed, AdamW, rate .00054, gradient
clipping, moving averages and FP32. The timer includes the factory,
whitening, optimizer, source draws and graph construction. Common
source generation, saving, audit and inference are outside it.
Record per-rule inference time. Fixed steps allow different FLOPs.
The time comparison includes differing numbers of draws. Report
both. Do not claim equal end-to-end cost or identical parameter
counts. Classical models are separate measured comparators, with
no attempt to inflate them to the neural training limit.

Include the 14 fixed-design neural references, eight separately
trained spatial or temporal specialists, four other adaptive
approaches including a dense reference, and all seven deterministic
comparisons. The latter include the zero increment, Trace and TraceJ0,
ridge, Nyström, stacked adaptive kernel regression and its rescaled
variant. The classical calibration and regression sets each include
one simulator fold and half of every extra family. Neural operator
comparators are adaptations to this instrument and training set.
These are not official benchmark scores or exhaustive external
implementations. The practical pool has 69 options. The full study
compares with all other 110 named options. Within the same model
compare with precommitment, a four-site limit, choosing time vs
space using a fixed slope threshold, uniform choice, and four fixed
programs. Keep all results even on failure.

## Scoring

For each window compute RMS over the 16 forecast errors. For each
panel take the mean across windows, then normalize by the same
score for zero change. Report the ratio of mean errors, never
the mean of ratios by window. For each row use equal seed weight.
For groups average the panel ratios with equal weights. For a
pool choose the lowest mean risk across seeds separately within
each panel. Report the percentage gain 100(1 − nominee/reference)
and the winner. Also report a single common comparator for mixtures.
Rerun selection in paired resampling. Use 10,000 resamples of
whole independent units within each panel with replacement, joined
across every method, pair and seed. Resample the eight seeds as
paired replicates for each draw, shared between panels. Use pointwise
2.5 and 97.5 percentiles. Require positive lower limit and 8/8
positive seed gains under both budgets for a stable win. Against
the practical pool, require all five replicated public panels and
their equal-weight mean to pass to support broad transfer here.
Also require the same-layout comparison to pass for a decoder claim.
Report the all-method envelope separately. Thermal claims require
RIHAC separately. A robust acoustic transfer claim requires more
independent rooms than this test offers.

For the four flow panels resample by first filename parameter
(72, 1, 5 and 6 units). For the acoustic data use a single room.
The two singleton panels are descriptive only, including in groups
that contain them. For external simulations use each complete run
(9 and 23). Resample 32 complete initial states per no-slip regime
and 576 pulses per pulse family. The number of clusters may be small,
and sharing apparatus can make panel-level dependence stronger than
the bootstrap allows. Use point estimates, all seed signs, paired
intervals and individual units. A diagnostic does not replace a
failed primary test.

Report success over persistence, Brier score for predicted improvement,
calibration by confidence, change in error on retaining high-confidence
cases and realized regret against the four counterfactual paths.
Include the result if the four paths were known in hindsight only
as an unattainable diagnostic. No oracle enters the main comparison.
A model's conditional risk is not physical identifiability.

## Custody

The deployment waits for each H42 receipt and takes its slot lock.
Generate new training data once and verify the bank hash on both nodes.
The code can start training without a held packet. It must not
evaluate until all instruments and role 2 reports are installed.
The curator prepares the fixed Trace comparisons independently and
publishes one commitment over them and the 660 GPU prediction files
before any scoring. Preserve the same methods and cohort in any
operational repair and publish a revision for any scientific change.

|Item|SHA-256|
|---|---|
|Runtime inventory|0b8fc5a49755589c4b8cf53324749dc03b0f4e911fab34702dd548ef38f925cf|
|Runtime ZIP|fced31b22361050bd490ab0ac483119822102bce9e1fe1643fc8245ca6da7ee3|
|Decision specification|0c2d57be23fe8ac5258372d4ffedc33f28d0e5339abcccc0fccca74b24da0153|
|Measured instrument manifest|df283a63cd70cf83831e1de298aee1a294fd05925106f6d91df114abdbfcda1e|
