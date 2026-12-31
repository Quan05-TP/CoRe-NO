# H83 · Can an orthogonalized history improve transfer?

[Estimator](transfer83.py) · [Source fits](probes83/fits.csv) · [Selection](probes83/selected.csv) · [All 12 studies](probes83/neural.csv) · [Macro scores](probes83/macro.csv)

We estimated a spatial prediction, projected the temporal features and target off a regularized spatial span, and learned to transfer the remaining changes. Twenty exterior windows furnish the regression. Each of the six variants sees the same history via its exterior examples, spatial proposals and context. The direct head still uses history via its weights and the proposal. The transfer during the last update uses a different basis in each arm. None of the studies here belongs to the sealed public evaluation.

The six arms have 111,567 parameters each. Each sees the same source training draws at a given update, 245,760 training and 81,920 validation observations per seed. There are 144 independent fit paths, six readers × eight seeds × three rates. The fixed endpoint uses 32,768 updates. The 210-second endpoint uses the last completed 64-update block within the training clock. Validation at the five update counts supports the early selection. Checkpoint selection averages source loss over eight seeds before selecting a common rate and endpoint. Data preparation, validation and serialization are separate from the training clock. A timed checkpoint and a fixed one from the same job share optimization noise.

| Reader | Far fixed | Far timed | Far early | Near early |
|---|---:|---:|---:|---:|
| Innovation | 0.86404 | 0.86421 | 0.86404 | 0.40022 |
| Spatial | 0.86620 | 0.86601 | 0.86620 | 0.40262 |
| Direct | 0.84904 | 0.84919 | 0.84625 | 0.40210 |

A small change relative to Spatial coexists with a deficit against Direct at the larger gap. Using the same early weights for Innovation and [disabling the residual channel](review83.py) gives 0.86330 far and 0.40055 near. Reversing the channel gives 0.86718 and 0.40225. Shuffling only the lag calculation within a corner gives 0.86434 and 0.40019. These tests are compatible with learning a small correlated correction that fails to improve on discarding it. They do not establish that the estimator recovered the evolution law. In particular, these interventions leave other time-dependent features in place.

On source validation, Spatial achieves 0.47442 compared with Direct at 0.49208. The misordering of the two readers on the far-gap study mean persists under the common training clock. The early selector for Direct chose 16,384 updates. Extra optimization of that same family offers little evidence of closing the gap. The source metric differs in distribution and weighting from the per-study reporting metric.

For a recheck run `python -Bu -m infer60.wrap81 DEST . f11925d7a706557b4559e075ce9aa574f4273bac59b89fb4f43f34faf58740ca 83` in the shared cluster workspace with an empty destination. The archive SHA-256 is `f56c5ab5be19a7d803466be3c9b93ef5da08f74a2d3e0bd511d50fc8becab0c4`. The cluster retains raw inputs, all saved weights and forecasts. The [manifest](probes83/manifest.json) covers exported summaries.
