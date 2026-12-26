# Can the frozen simulator-trained operator transfer to instruments?

[Samples](RESERVE.md) · [Checksums and ranges](records.json) ·
[Methods](experiment.py) · [H41](../span41/DECISION.md)

Decision fixed before releasing the 75 reports to the models. H38
still in training, H41 queued. All 408 temporal blocks on the 102
reserved tracks passed byte-range, shape and finite-value checks.
One cylinder shard contained multiple Arrow batches. The curator now
follows the next batch header and verifies cumulative data offsets.
No change to the reservation. Nested windows share pixels and
temporal samples. Never treat them as independent observations.

## Transfer

Use H41's **OrderDense.Combined** without retraining, rejection,
instrument adaptation, threshold fitting or access to task labels.
In particular we do not select a prediction column using H38 or H41
scores. The 75 scalar reports through index 4 have the same addresses
for every method. Predict the signed change from index 5 to 6 over
the central 16 unobserved cells, retaining diagnostics of 160 strip
changes. Only the curator knows the time gaps, source, scale and
placement. No future exterior reports. Each method has the same
prior training examples as in H41. Verify all 384 model files,
the drawn batches, the shared library and all three control folds.
Report 32,768 updates and 300 training seconds separately. These are
two snapshots of each fit. The inference budgets differ and will be
reported. H41's training and setup times count once when reusing a fit.

The 34 matched models use the same Combined inference rule. Include
793 practical alternatives and the broader current and all columns
as in H41. Include standalone methods, Hold, Trace and FullAKR.
The prediction code is [assembled](package.py) from H41 with only
paths and code identities changed. The input packet contains shuffled
numeric readings. The target packet requires a published digest of
GPU and local forecasts. This separation is internal and auditable.

## Primary decision

Retain all 18,360 cases including stationary ones. Average the
per-window spatial RMS error by panel and divide by the corresponding
mean of Hold. No per-window division. Undefined ratios cannot pass.
The transfer risk weights flame intensity, both cylinders together,
fluid-structure interaction and foil equally. Split the cylinder weight
equally. Also report velocity alone with the other weights renormalized.
These scores balance scenarios, without implying independence across
physical processes, sensors or facilities. The application differs
from the source benchmark's forecasting and imputation scores.

Gain is 100 times one minus the ratio of our risk to rival risk.
Resample seeds jointly across methods and panels. Within each panel
resample entire runs, using a common draw for all methods. Join the
three repeats at each FSI setting before resampling. Panel counts
are 30, 20, 20, **4** and 20. Use 10,000 draws with seed 42155351.
Reselect the comparator in each draw, including the per-panel minimum
in both summaries. Report paired pointwise percentile intervals and
leave-one-run-out sensitivity. Especially with four FSI clusters the
intervals do not establish generalization to the population of
instruments. Report provider splits where both parts exist, time
gaps, widths and interactions descriptively. These exploratory
breakdowns cannot replace a failed main decision.

Require strictly positive 2.5th percentile and eight positive seed
comparisons for each panel, both summaries and both training budgets
against matched and practical alternatives. Report the same decision
against broader pools. No claim of superior performance given an
incomplete fit, missing forecast or change of primary. A successful
test would concern these measured settings. It cannot establish an
optimal operator for all unseen dynamics or measure sound pressure
and temperature directly.

|Identifier|SHA-256|
|---|---|
|Raw range manifest|764c971d784d9b0c3039a8540b0deee8d1f5b0b0f0fc11f87ec8a1e73ec4f1ca|
|Training code in H41|496096568fbc5fcddb23caf0f08e842412df971e6643f885d19a98fce6e28f14|
|Forward manifest|a2e9726c62928a7838958392b70ad757e7cc3fafd7e786d29e27a09706434580|
|Forward archive|28c55aa85fcff80bfae1e5aed50b3aabd7cf2bb05525bb968bf8056997c30b8d|
|Protocol|a3d28284427f82c26435332a01ab261949462ed9cf935bfccfb7025f6dd2bc09|
