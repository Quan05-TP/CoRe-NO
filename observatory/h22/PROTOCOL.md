# Prospective evaluation of signed dynamics under a finite observation budget

Development protocol, to be frozen before model selection. There are
separate [launch instructions](RUN.md). This trial will not modify
the decisions or results of [H18](../h18/PROTOCOL.md), [H19](../h19/PROTOCOL.md)
or [H21](../h21/PROTOCOL.md).

## Scientific question

Can a single mapping learn to predict the signed change in an entirely
unmeasured subregion, identify when its prediction will improve on
holding the field fixed, and estimate how much the next batch of
measurements helps? Neither the system identity nor the governing
parameters are inputs. The applications include retrospective
assimilation with a hole in a sensor array. No claim about arbitrary
unseen laws is possible in view of the [acoustic twins](TWINS.md)
and [convection counterexample](THERMAL.md). Average predictive
improvement, recovery of structured responses and identification of
a physical law are distinct claims.

### Observations and target

For each episode take a 20 by 20 grid and withhold its central 10 by 10
patch at all past times. Give 75 exterior scalar readings, all at time
zero or earlier. Both layouts include a common 16-reading pilot at
times 0 and −1. The long layout Twelve uses times 0, −1, −4, −8 and
−12. The short layout Thermal1Now uses times 0 through −4.
[Coordinates and array indices](geometry.json) are exact. Predict the
signed field difference between two future frames (+2 minus +1) on
the central 4 by 4 patch. Hold predicts a zero difference. Report
error on the **change** and never recover a future absolute level by
adding a hidden previous value. Missingness is permanent. The input
is one scalar channel at one location per reading. Time resolution
in seconds, coordinates in physical units, medium, additional fields,
forcing labels and initial conditions are unavailable.

Primary design is the [unchanged pilot policy](../h21/policy.py).
Predict the preferred array from the first 16 readings. Request only
the remaining 59 readings of that array. Use the exact same receipt
for all readers. During evaluation also predict each fixed design
separately. Those extra passes are for counterfactual scoring only.
Never blend the two predictions or access the other readings inside a
reader. Offline acquisition assumes retrievable histories. No real-time
forward sensor placement is claimed.

## Test units

Use the [previously pinned panels](HISTORICAL.md) and
[three additional external sources](OUTGROUP.md), with the global
[permutation and digests](panel.py). Out of 1,231 deployment
queries there are 1,218 main examples and 13 descriptive stress cases.
Resample whole clusters. Never count windows from one trajectory as
independent starts.

|Panel|Clusters|Rows per cluster|Role|
|---|---:|---:|---|
|Wave-Layer|240|1|Main, new initial fields|
|Wave-Gauss|240|1|Main, new initial fields|
|Forced|48|5|Main, new groups of boundary forcing|
|Volume|26|8|Main, new 3D starts|
|Elastic|20|8|Main, unseen elastic surface velocity|
|Turbulent|10|13|Main, new convection source at high Rayleigh number|
|Convection|1|13|Descriptive, high-Prandtl test run|

The first four panels are additional cases of known archive conditions.
They use parts of public training splits kept out of our training and
all earlier evaluations. Elastic and Turbulent provide new archive
tests. The panels are not six statistically independent laws of
physics. Even with non-overlap of data, choice of questions and
development work are informed by earlier tests. The one-run condition
cannot support a replicated performance claim.
