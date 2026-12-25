# Is an exterior projection predictive?

All 20 comparisons share the short screen's training draw digest,
seed 344047, simulator bank, aperture, nominal optimizer steps and time
cap. The [readers](../subspace.py) see four coordinate views of each
individual 75-value history. Rank 64 per source for the fitted models.
No exposure to a new reserve. See [clocks](space/clocks.csv),
[skills](space/scores.csv) and [strip diagnostics](space/phase.csv).
This is a single-seed architecture screen with correlated panels. The
[design](../README.md) was motivated by the full rank of the interior
ambiguity in the unconstrained modal treatment.

|8,192 updates|Layer|Gauss|Periodic|Devito in|Devito out|Roll H|Roll V|
|---|---:|---:|---:|---:|---:|---:|---:|
|Rotate|22.78|22.13|13.92|48.40|50.14|−0.79|9.75|
|Break|20.99|21.46|10.60|47.20|49.86|−1.35|10.70|
|Plain|23.38|22.96|12.19|49.29|53.15|−0.60|10.42|
|Aligned|23.29|23.00|14.17|50.60|55.10|−0.68|11.60|
|Raw|24.37|23.58|13.17|49.36|52.06|−1.00|10.17|
|StaticMap|24.39|22.34|10.85|50.53|55.82|−0.66|11.08|
|PlainWide|24.03|23.21|11.77|51.08|56.88|−0.86|11.01|
|RotateWide|23.65|22.07|14.14|50.25|54.80|−0.95|9.88|

The intended pairing beats a shuffled synthesis in six panels. It
also loses to the simple decoder in six. Removing the extra source
projections from the encoder and restricting coefficient changes to
the diagonal is more promising (Aligned). However, StaticMap, a
fixed average with an unrestricted residual, is already competitive.
Even the best horizontal forecast here loses to zero change. In the
36 s comparisons Plain and PlainWide can make use of more updates.
The four most useful controls for a repeat include unrestricted
decoding, fixed source average with a residual, learned analysis with
no fitting stage, and signed pairing against a within-source shuffle.
No claim of a broadly successful mechanism follows from these data.
