# H10 compact export check

Stable against the strongest prespecified control on 0/2 primary panels.
The two other panels are secondary. Positive gain means lower mean center change RMSE.

| Panel | Control | Gain | Lowest 95% bound | Seed wins |
|---|---|---:|---:|---:|
| Acoustic | Cone | -1.5036% | -3.9151% | 0/8 |
| RB | SpectralProbe | -0.0000% | -0.3993% | 0/8 |
| CFD | SpectralPrior | -0.3483% | -4.0234% | 0/8 |
| Maze | Harmonic | -3.1090% | -9.1285% | 0/8 |

The signed changes use 64 trajectories per panel. Maze shares the acoustic fits.
The compact export contains seven predictor trajectories averaged across the eight seeds.
All four endpoints for these seven predictors were reconciled with their aggregate means.
All panel and macro point gains, selected controls and interval decision rules were checked.
The archive omits the seed-by-trajectory table, so seed wins and bootstrap quantiles
are inputs to the rule check. The recorded pin binds the 655-entry manifest. Files outside
this export require verification on the scoring host.

Slot groups 0–3 and 4–7 represent planned host assignments. The tables include no GPU
serial numbers or observed host IDs. Step rates can depend on time, occupancy and model.
The median speed difference of slots 4–7 versus 0–3 is +181.679% across 150 matched recipes.
The skill table measures increments over SpectralProbe in percentage points of pooled MSE
skill. Updated includes rejected fits. Deployed sets rejected corrections to zero.
The largest gap to the actual deployed skill difference is 1.08004e-06 percentage points.
A fallback passes the prior through FP32 packing while the independent control remains FP64.
A large gap requires checking individual predictions.

Accepted update time across 1,200 fits totals 22.466 GPU hours.
This excludes setup, validation, inference and discarded updates.
