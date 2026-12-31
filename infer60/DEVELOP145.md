# H145 and H148 · Learning directions and checking transfer

[Predictor](relay145.py) · [Source training](train145.py) · [Selection](choose145.py) · [Cost accounting](audit146.py) · [Interventions](read146.py) · [Spatial transfer](transfer148.py) · [Frozen test protocol](PROTOCOL149.md) · [Reproduction](REPRODUCE150.md)

## Scientific target

Let Y be the centered signed spatial change on a 4 by 4 patch, observed nowhere in the historical input. The current packet contains synchronized exterior values including their last step. The problem is to recover the part of the last interior change conditionally predictable from exterior data of one episode. Unique recovery of a governing equation is strictly stronger. A missing sign in the target relation can be invisible in the observed law, even when the observation covariance is known exactly. The [displacement result](RECOVERY125.md), [controlled response design](RECOVERY138.md) and [criterion for norm loss](RECOVERY143.md) give separate statements about this distinction. None implies general recovery on real flows.

## Signed corrections

H145 learns ten candidate directions from one packet, sharing parameters across twenty historical subproblems and the current one. It rotates or reflects eight square charts and maps the candidate fields back to the original coordinates before averaging. The historical targets are measured exterior changes at four translated locations. The current patch itself is never observed.

A reference averages seven estimates using empirical center residuals and features of the query. The neural reader estimates the alignment between each candidate and the unit residual on historical patches. It pools over all centers and over a similar-context subset, estimates site and time dispersion, regularizes by a curvature surrogate, then predicts an amount of the signed change to transfer. A separate path predicts the contemporaneous spatial field, while a bias permits a change in a direction lacking empirical alignment. The normalized network loss is smoothed and includes a training-only pair term. Historical inputs are contrasts and normalized fields. The neural input is derived from the full exterior record and is not an invertible presentation of the raw signal.

To measure temporal direction the network pairs latent features of complete history and the measured exterior center at consecutive windows. Their antisymmetric product reverses sign when the order is reversed. The symmetric product, squared antisymmetric feature and product of the increments remain unchanged under reversal. This explains why Flip145 and Reverse145 almost coincide. Reversing and permuting this branch do not permute current features or alter weights. Still145 disables explicit temporal moments. NoBias145 removes the additive coefficient offset on all ten modes. Each change uses the trained weights. NoSign145, NoPath145 and NoTime145 instead retrain on the same streams.

## Two levels of deletion

When the same network is judged on its own historical observations the held center must first be made inaccessible. H148 removes the complete outer corner and substitutes its diagonally opposite one. This operation changes the empirical distribution seen by the network and can make it less representative of an ordinary 20-window history. For a temporal group being judged, each of its five queries supplies exactly 75 scalars. Four held histories give 20 such judgments. At deployment the model sees all four real locations and only its current query.

There is a second channel of possible contamination when scoring a spatial mixture. A base predictor evaluated at another location can have used the first location in estimating a kernel. We rebuild its support without the first location. We also leave the duplicated donor and its copy out of the validation error weights, leaving the other two distinct locations. A direct corruption test changes the measured centers at each held site. The [fixture](kernel148.py) verifies that the nested weights and the forecasts describing that site's exterior probes remain unchanged. A numerical fixture cannot rule out a data-dependent bias from physical correlations.

Only a **single** source-trained reader competes with a common spatial anchor at a time. Normalized proxy gains at seven fixed knots give evidence on the direction to the learned estimate. The rule subtracts site variation and mismatch penalties, chooses a knot using that evidence and shrinks the resulting displacement. Transfer statistics are measured outside the target. They have no access to test errors. The empirical penalties depend on the choice of units and anchor mismatch. A conditional bound on secant errors would imply [a bound on the gain](RECOVERY143.md), but this implementation does not establish the required uniform coverage.

## Cost and selection before test inference

All 96 H145 fits passed the [audit](probes145/comparisons.csv). Each slot has identical training, validation and base draw digests for H117, H118 and H145, three rate trials each. The [ledger](probes145/ledger.csv) reports time, updates, search costs, parameters and peak allocation. Additional evaluation costs and the frozen prior are not included in the optimizer clock. [All fits](probes145/fits.csv) · [Selected weights](probes145/weights.json) · [Overlap](probes145/overlap.csv). Exact matches of historical arrays, current requests or entire packets totaled zero in 196 cross-panel checks. This says nothing about close matches or the use of related simulators.

| Reader | 162 s objective | Updates | Fixed 24,576 | Source-selected step | Selected objective |
|---|---:|---:|---:|---:|---:|
| Relay145 | .630356 | 61,504 | .613426 | 8,192 | .608461 |
| NoSign145 | .632839 | 61,448 | .617053 | 8,192 | .611545 |
| NoPath145 | .626176 | 60,256 | .614989 | 8,192 | .612087 |
| NoTime145 | .611158 | 61,464 | .607281 | 16,384 | .607183 |

These are means of validation objectives on the source, not scores on a withheld physical system. Extra updates look harmful and removing the temporal features improves the objective at either evaluation budget. The H149 primary remains unchanged. The early trajectory was evaluated on source validation only. All four networks have 262,570 parameters by construction. Some parameters do not contribute in the interventions.

Selection SHA-256 `ae2e43e5854862ebbdd527b9f13c45160b64851ec19d978ff8a1c9fd0b001839`. Archive `9790cff28b98791af4bd49f43ef2ff9c099a0ee6efba0b1f3c66f628a105aadd`. [Manifest](probes145/manifest.json). The [public protocol](https://github.com/Quan05-TP/CoRe-NO/commit/fca163595f20d310804f10621e75b656f75c3f68) preceded the test kernel computations. This selection precedes application of the trained readers to the new panels.
