# H204–210 · Distinguish stationary spatial smoothness from useful dynamical evidence

[Generator](simulate204.py) · [Checks](probes204/checks.csv) · [Transfer](probes205/stats.csv) · [Higher frequencies](engine206.py) · [All exploratory runs](probes206/sweep.csv) · [Periodic covariance](kernel208.py) · [Covariance controls](probes208/stats.csv)

## Additional exploratory trajectories

The earlier H193 sample was too smooth to explore spatial truncation. This new sample has 48 trajectories in each of eight groups, drawn at seed 20413987. Propagate on a 256 square. Apply finite-difference derivative symbols, exponential diffusion and fourth-order reaction and transport substeps, average disjoint cells and take the H188 observation layout on a 128 square. Time refinement uses the first case in each group. The simulation and responses are open to the design process. This procedure deliberately shares the physics assumptions of some candidate branches. It cannot establish independent scientific performance.

H206 retains the shared dictionary of diffusion, reaction, scalar flux and vorticity transport. It estimates the active term from exterior increments and spatial derivatives, then fits the conditional initial state on much wider bases. At a fixed clock, let A and B be the Jacobians of the query and the hidden increment, C the inverse normal matrix from the regularized history, Q = ACAᵀ + I/w and e the innovation about the history update. The readout adds BCAᵀQ⁻¹e. For a group J consisting of all current readings at one physical location, the residual predicted without J is

```
r_J = [(Q⁻¹)_{JJ}]⁻¹ (Q⁻¹e)_J .
```

Multiply the block row of the inverse by Q to recover the Schur prediction from the complementary coordinates. Every query is scored with all 33 locations held out in turn. The identity applies at a fixed age with the history linearization fixed. Choosing the age by the deletion errors introduces selection bias in their minimum. The diagnostic never deletes the other recording's sensor by accident because each request is a separate fit. The condition assessment combines deletion disagreement, prior mismatch and propagated covariance. It is a heuristic under misspecification. A numerical check by direct deletion is part of the separate audit.

H208 considers a periodic covariance family for the increment, with 12 possible lengths, eight radial or directional spectra and three independent noise levels. Historical evidence uses the increments from 388 locations at ten complete measured times. The first 36 measurements at t=0 lack the same spatial coverage and are not used by this branch. The other branches receive them. The joint input bank is the same for all selectors. An unknown constant level is eliminated by universal kriging. The posterior model weights are obtained from profiled likelihoods of the exterior changes, pilot increments and history. A leave-one-site-out correction and a centered variance probe provide alternatives. It is possible to predict an observed site from nearby readings without being able to reconstruct the internal patch. This explains why this diagnostic requires careful validation.

| H204 development case | H185 | H200 | H206 trial 2 | H208 |
|---|---:|---:|---:|---:|
| Conduction | .24921 | .07177 | .00067 | .13166 |
| Kinetics | .51069 | .28658 | .17697 | .54335 |
| Cascade | .99226 | .68110 | .70439 | .79284 |
| Incompressible | .45966 | .15632 | .00251 | .35203 |
| Bumpy | 1.98745 | .99853 | .72635 | .55975 |
| Oblique | 1.38201 | 1.00019 | .99640 | .93263 |
| Flow | 1.41733 | .99987 | .96844 | .82932 |
| Steep | 1.97074 | .99970 | .98971 | .91119 |

Trial 2 was retained for the coarse component H207. The H206 configurations below vary the initial bandwidth, the frequency weight, optional refined scalar flux integration and batch size.

```
6 0.17 0 8
5 0.185 0 8
7 0.145 0 6
6 0.12 1 7
7 0.09 1 6
```

The two refined trials improve Cascade to .49184 and .47910, while remaining close to the zero-change rule on several rough fields. H210 keeps one intermediate weight .132, width 7 and fine flux mode. The branch was fixed using only these development experiments. All trials are retained, including those with worse errors.

| Sealed component | SHA-256 | Archive |
|---|---|---|
| [H207](probes207/sealed.json) | `27dfee153ea6fa1a5268fac2a619e5e9113779846e055e3da98e6108882ca3ba` | `eb995e45c415bcb7b720e7a5e9820971d925424d3391a32e1f7f955e7f13e219` |
| [H209](probes209/sealed.json) | `789dcf4899524e3728719b49fe91db0d2e8908a721c6783ef0f7dae9a0430aff` | `d1da8e2a769c3c8bcdac3259393710c353b7e0a846615c7259acb5dcc6577896` |

These branches finished without a numerical failure. Public and H198 labels remain withheld. Files called Minimax, Risk or Confident are identifiers of readouts in the code. Their names do not establish statistical optimality or calibration.
