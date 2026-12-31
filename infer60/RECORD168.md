# H168 · Prediction commitment on additional trajectories

[Design](PROTOCOL168.md) · [Original predictor version](https://github.com/Quan05-TP/CoRe-NO/commit/0a5a3c53822fb3323d3faaef199ecfeae8d84b99) · [Input manifest](survey165/manifest.json) · [Older predictions](probes166/sealed.json) · [Additional predictions](probes168/sealed.json) · [Scoring implementation](score169.py)

Eight A800 workers finished all 256 additional predictions and 16 shared candidate artifacts. The 398 columns include the 341 previous outputs, the primary and 25 related controls, 20 different solver-matched references and 11 alternatives from H156. Each file has 100 records with three requests per trajectory, so each gap accounts for 2,400 requests before replicating training slots. The method is H168_Restore168. All predictions have been sealed before response access.

| Record | SHA-256 |
|---|---|
| Input archive | `8eb96549c92d39593a6a08e2f4e747ed82014d955412a5d43fc626d11a0540fb` |
| Prior outputs archive | `795a8de2616df8f00a2f873b5a4ac3b9b9026b48b19b20b0943d03b2f3adc29e` |
| H167 diagnostic archive on older data | `78601a85d88921e7e036c624db3f44a043a32cddf2299388c65dcfcdfdb78a27` |
| Additional predictions, seal | `ef021730d80f1127b6f9783a5823152b9ff7521a8f55d7e5e386d9369e9f0df2` |
| Prediction summary archive | `5c580f81c12e9eb3f34b6619c500b21b51837544e7f787e060d312e6315e2881` |

Use `python -Bu -m infer60.score169 score169a . J ef021730d80f1127b6f9783a5823152b9ff7521a8f55d7e5e386d9369e9f0df2` with J from 0 to 7 on separate devices and then summary on CPU for J. The H167 [mean scores](probes167/macro.csv), [perturbation tests](probes167/check.csv) and [per-panel results](probes167/scores.csv) used slot zero and previously opened H153 answers only. The hard deployment comparison scored .618990 in that retrospective evaluation. Its single-slot comparison starts from .839151. Power-only, wrong age and scrambled phase within the earlier continuous gate yielded .642422, 1.082842 and 1.138194 respectively. Only subsequent replication can test these effects on fresh trajectories.

### Interpretation of the controls

In H167 the column named no_level uses the original fitted field and omits the midpoint only from its query correction. The power-only version discards the fitted phase in the query readout, while weights, clock and generator still use phases. An improvement over this curve is evidence for transferring the fitted phase in the readout. The term phase_random denotes a deterministic golden-angle phase intervention. H168 uses the same readouts, with a hard decision and a different replicate protocol. The direct H167 batch comparison reports a latent diagnostic maximum as well as the difference of the gated output normalized by a current measurement scale. Large movement of an unused generator need not cause large movement of a prediction.
