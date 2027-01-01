# H217–221 · Decisions on open data

[Panel construction](panel217.py) · [H219](probes219/score.csv) · [H221](probes221/score.csv) · [Development folds](dev221.py) · [Independent draws of the H193 interventions](RESERVE198.md)

We train on 1,408 open trajectories with 2,816 requests. H173 accounts for 800 from PDE-OBS, H193 for 224 and H204 for 384. The 32 H193 Hidden trajectories and their incompatible futures are excluded. We have access to H173 answers during development. No H188 or H198 answer is used to train or choose a readout.

H219 and H221 each contain eight disjoint development folds. A fold can include both halves of one physical panel, the analogous generated cases and other related interventions. These divisions are heuristics, and related laws can still occur in training. Each trainable reader has 46,802 parameters, the same candidate bank, an identical sample stream, and the same number of optimizer steps within a run. One third of the training draws remove the legacy branch and recompute peer distances. Queries are never pooled. The data are dominated by the simplest spectrum. The reported average below weights 23 validation blocks equally. Each half of an H173 panel is one block in this diagnostic. This is a development score. Its weighting and folds will not be used for the public decision.

| Run and diagnostic | Relative error | Masked H185 |
|---|---:|---:|
| H219 direct mixture | .2382 | .2850 |
| H219 ranking | .2027 | .2525 |
| H219 all constraints, nominal radii | .4790 | .4998 |
| H219 concentrated reliability weights | .19747 | .23987 |
| H221 direct mixture | .2023 | .2519 |
| H221 ranking | .2049 | .2630 |
| H221 screened intersection | .1908 | .2420 |
| H221 intersection with fallback | .18735 | .2390 |
| H221 continuous weights with fallback | .18755 | .2362 |

Changes from H219 to H221 include the seed, steps (2048 to 3072), physical diagnostics used by the rules, and estimation procedure. Compare methods **within** runs. The generic all-constraint optimization has poor performance when its upper bounds conflict. Merely excluding incompatible bounds can leave a bad anchor with unjustified certainty. H221 also limits its own contrast amplitudes to .9 times the observed change RMS. The legacy method used no such restriction. We audit the effect separately. All H219 and H221 fits use the development batch solvers for the coarse and fine components. Final fits use the sequentially replayed components.

[H213](probes213/sealed.json) now adds the same 341 historical and full-history outputs to the H198 simulation controls. There are 128 locked blocks with eight trained replicas, two source clocks and eight panels. The [earlier controls](RECORD192.md) remain frozen on their own domains.

| Digest | SHA-256 |
|---|---|
| H213 seal | `69d21650c42347d1f0888b71a0cc13d778126cb4e06971fc2456262f9721f484` |
| H213 summaries | `0ed486280a383b33d55154ee6941da485b2d36a3be050ada1cea5c7164a27c84` |
| H219 summaries | `5562c79f190b9f59f006f7de6520dedb5f404955a559a7dc0ea673029f1ef469` |
| H221 summaries | `ebc6c22b83db9134776b992bd20f1cd815a029c5c721f42c4aef60db1e953aed` |
