# Separating the signed field from the decision to act

[Reserved cases](RESERVE.md) · [Model](lift.py) · [Training](runner.py) · [Two clocks](../law49/PROTOCOL.md)

## Main question

Can estimating which of several exterior orientations carries information
about a given interior coefficient improve over sign-aware direct fit?
The H49 conditional scalar correction hurt the preceding recovery in
the four-room and C-plane development composite. Here we remove that
last correction, train confidence on detached features, and learn a map
from exterior differences to a spatially varying mixture over orientations.
The sole nominee is **Lift on Cross**. Scores from the two new archives
have not been seen. Preserve the two pressure families and six large
thermal cases in the reservation, along with all earlier panels. Keep
the full inputs, schedules, hidden square and scoring rule.

## Representation

1. In a frame, four near sensors share the target columns. A second
   paired line lies one step outside. Take along-line first and second
   differences and cross-line differences. The same construction is made
   for all four sides on levels and temporal increments. Retain all raw
   normalized readings and the location of the extra site.
2. A sign-odd latent o and a sign-even state e separate response from
   reliability. The two layers multiply signed features by functions of
   quadratic contrasts and of the common even state of all frames.
   Each layer transports signs by a gated linear map. Relative signs
   can influence the gate, while simultaneous negation leaves it
   unchanged. If every input is negated, recentering negates the
   normalized inputs, scales are preserved, the first o changes sign
   and the first e is unchanged. Induction on both updates proves the
   same parity at their outputs. Both fields are odd and the orientation
   logits are even, so their weighted sum remains sign-odd.
3. Return the sum of a line-based contribution and a full oriented field
   in global coordinates. At each cell and delay, average with normalized
   weights over the eight coordinate systems. Evaluate uniform averaging
   with fitted weights frozen. Auxiliary decision and alignment losses
   see detached features and detached labels. They cannot change the
   forward field through gradient flow. A guarded policy is a replay.

The stencil adds no new observations. It is a redundant linear
parameterization of input features, so a benefit can be an optimization
effect. A near-line contribution can use global nonlinear evidence in
its gate. It does not establish a causal path. Neither parity nor a
multiplicative transfer implies recovery of the generating PDE. Lift
is tested against wider networks that also encode sign changes.

## Source and controls

Use 2,150,400 simulator records with the H49 source proportions, new
seeds and ten times as many examples. Generate the bank once before
timed fitting. Every model uses that same bank byte-for-byte, with
identical random index generation within each seed, batch 128 and
replacement. There are 2,097,152 draws to the fixed endpoint. These
draws can repeat. The earlier 215,040-record H49 has a different set of
source samples. Differences from H49 do not independently identify the
effect of quantity. Report setup and inference in addition to the
135-second fitting limit. Training seeds are paired within each study.

Fit 14 references x 8 seeds, including the H48 and H49 nominees and
H48 Plain. Then fit seven architectures including the nominee and
six retrainings, plus three additional controls, for 192 fits total.

* NoStencil zeros explicit contrasts, NoAgreement zeros the shared
  state input, NoCascade bypasses the second update, NoReadout makes
  all orientation weights equal. LocalOnly drops the full field and
  the common conditioning input. NoLinear removes the near-line term.
* Folded is a wide signed group reader. SignedTrunk adds a coordinate
  trunk. DeepWide uses the wide trunk model without antisymmetrization.
  Include all three in the primary **same** pool of 31 controls.
* Refit the four classical kernels, retain the seven static readers,
  and include all three analytic predictions. Include all additional
  learned fits and replays in the **variants** pool. Keep **h49**,
  **strong** and **previous** for comparisons to earlier reference sets.
* For exploration, report the score of each fixed action and compare
  the strongest single reader to the per-panel best. Do not switch
  methods using test labels or report the best ablation as the nominee.
  Report spatial direction, amplitude, win probabilities, calibration
  and both forecast delays independently of contemporaneous recovery.

All inference needs to finish for an archive before labels enter the
scorer. The two reserves may finish at different times. Do not modify
the model or participants between them. Both sets use the identical
checkpoints, 389 files per archive, 42 actions across the shared readers
and replays. Publish failures even for settings with one physical record.
A result that only beats Trace or only improves average error in one
panel does not establish a general recovery law.

|Source manifest|SHA-256|
|---|---|
|Six thermal runs|`e8a24cbb1cf36ec2048324e6aaf908e6b5ac68684084659a11dfc7b42c0e5bfb`|
|Reference training|`1f609a742fea1a90570e4db7bc4c92017e65b50844f6a947c0f6eed12a29a0d9`|
|New fits|`623b520137fe327ab423278c93d9d2ecc740654b31c03108deb188cb29251b9e`|
|Inference|`988938763233a0529c1fe10615f67e28210497be71d545412f6970369f6815d8`|
|Reduction|`50a10edd529c76642acd565612fd6e9eecf338f5e1144107bcaf63435b26d3d1`|

The runner imports the [H49 score overlay](../law49/PROTOCOL.md) after
the current package. The 4,096-query Pressure input archive has digest
`f30e7aa8bb45524f706fc8310bbcece3028ce8a68b9b6ee7a1fcbf782879955f`.
It contains no central measurements. Generate it with
`python -B -m interior50.pressure DEST`. No raw data is included in Git.
