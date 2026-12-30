# Reproducing H67

Use a clean shared Linux work directory RUN, with the repository at SRC. Execute commands with RANK on each of two four-GPU hosts (ranks 0 and 1), with no other GPU jobs. Execute commands with literal 0 on rank 0 after both hosts exit their preceding stage. The dependencies and setup are in [RUN](RUN.md), [RUN65](RUN65.md) and [the H66 launcher](run66.sh). Downloading the five pinned [archives](RESERVE67.md) uses the cluster internet connection. History and predictions need considerably more space than the summaries.

Use the same synthetic banks as H65, plus the paired reader directories comparison65a, reader65a and reader66a. Independent users can generate these from the H65 and H66 source fits. All inherited readers must have the same source hash, draw and action assignments as each new reader at the given seed. Do not substitute a similar training set or old predictions from another archive. Timed reruns can produce different step counts and hashes.

## In preparation

~~~bash
export SRC="$PWD"
export RUN=/path/to/shared/fresh-run
# Set RANK separately on each node.
bash -n "$SRC/infer60/run67.sh"
bash "$SRC/infer60/run67.sh" "$RUN" 0 checks
python -Bu -m infer60.vault67 "$RUN"
bash "$SRC/infer60/run67.sh" "$RUN" "$RANK" input
bash "$SRC/infer60/run67.sh" "$RUN" 0 inputs
~~~

Write down the vault and split hashes. The scorer verifies its registered split, including shapes, origins, address hashes and counts. The deployment uses hashes in [COMMITMENTS](COMMITMENTS.md). A reimplementation with different serialization must compare the decoded arrays and provenance before using a different digest, then record it before access by estimators. The custodian writes the private responses to answer67a. Keep them separate until scoring.

## Eligibility and purchases

After freezing the [comparisons and gates](CONTRACT67.md), run the following two phases on both hosts.

~~~bash
bash "$SRC/infer60/run67.sh" "$RUN" "$RANK" support
bash "$SRC/infer60/run67.sh" "$RUN" "$RANK" train
bash "$SRC/infer60/run67.sh" "$RUN" 0 lock
~~~

The concurrent equivalent is to launch fit on both hosts, then queue on both hosts while fit is running. Queue prepares the CPU controls and waits for all eight support tasks and its own decision learner before using its assigned GPU. Run lock once all orders finish. A lane with a successful log and completion marker can be reused. If a lane fails, inspect the error and files before moving its own incomplete log aside. Never overwrite a sealed result. Stage files are written once and verified by digest.

## Prediction and evaluation

Publish the purchase digest printed by lock before entering predict. Only the selected layout is scored for each decision. Prediction precomputes potential responses independently for each layout. Publish the prediction digest printed by seal before entering score.

~~~bash
bash "$SRC/infer60/run67.sh" "$RUN" "$RANK" predict "$PURCHASE_SHA256"
bash "$SRC/infer60/run67.sh" "$RUN" 0 seal "$PURCHASE_SHA256"
bash "$SRC/infer60/run67.sh" "$RUN" "$RANK" score "$PREDICTION_SHA256"
bash "$SRC/infer60/run67.sh" "$RUN" 0 report "$PREDICTION_SHA256"
~~~

The two clocks are checkpoints of a common trajectory. Panel and seed resamples are paired across models. A second implementation checks errors using Helmert contrasts and indicator matrix products, including whole-run weights, all paid choices, both norms, random choices, and the non-deployable best-of-six diagnostic. Report checks every expected condition before writing a ZIP of summaries. Rank 1 includes ties. The Hindsight row has no rank. The column wins_over_it is the number of seeds in which the nominated model beats the listed model. The available reference family in a comparison is listed in [statistics67](statistics67.py). The Single row optimizes a common model across the panels. Envelope optimizes a model in each panel separately. On individual panels the two rows coincide.
