# H222–227 · Challenge the amplitude and stationarity assumptions

[Cap check](probes222/check.csv) · [Directional fit](oblique223.py) · [Simulations](dev224.py) · [Directional validation](probes224/stats.csv) · [Kernel evolution](spectrum226.py)

## Amplitudes

For the second H173 Burgers half two requests exceed the imposed ratio of .9 between internal contrast RMS and the RMS of the current exterior increment. The development error rises from .004298 to .068616 in the H217 reader solely because of this guard on the older prediction. H228 removes this **additional** clipping from that branch before estimating decision features. Other amplitude constraints inside the various solvers are retained. The second intervention at inference re-applies clipping after computing decision weights. The two interventions differ. The per-query oracle columns in the check use retrospective knowledge of correct answers and cannot be deployed.

## Two directional coefficients

The [temporal data documentation](https://huggingface.co/datasets/ayz2/temporal_pdes) describes different coefficients along the two axes of the Burgers family. Its linked [initialization](https://github.com/anthonyzhou-1/mae-pdes/blob/main/data_gen/utils.py) and [generator](https://github.com/anthonyzhou-1/mae-pdes/blob/main/data_gen/simulate2D.py) inform this extra prior. The documentation and the [associated paper](https://arxiv.org/abs/2412.13074) describe a different number of saved frames for some panels. H188 uses the actual file geometry. No sample identifier, generation seed, full trajectory, internal observations, physical coefficients, test statistics or second request are used to instantiate this solver. The design is informed by the benchmark and cannot count as discovery without prior knowledge.

H223 fits a joint scalar transport and diffusion model with a free velocity coefficient for each quadratic flux and a common diffusivity. It tests two conventions for a nearly periodic starting field and uses a spectral time integrator on the native observation grid. The modified-equation correction for the offset candidate represents a leading derivative of the transport discretization. The two field components of the linked generator use matching initial values. Our scalar closure can fail with different hidden initial states, inhomogeneous transport or externally applied momentum. H223 only runs for admissible initial residual and drift magnitude, with zero contribution otherwise. The branch is offered on **all** collections. This is not the only branch that can estimate different directional terms. The earlier 17-term model did so under a different regularizer.

H224 comprises 96 development-only trajectories with independent directional rates and seven waves. Simulate at twice the inverse resolution with a finite-difference non-conservative transport term and a three-stage integrator. Sample the coarse exterior histories and use unknown ages in 13–18. The correct age was selected in 187 of 192 requests. The eight relative contrast errors of the nominal correction range from .0211 to .1091. There are no independent equations in these eight seed blocks. These data test only the directional solver, not the final trained reader. H225 checks it on the original open histories.

## Unknown increment spectrum

H226 estimates the power spectrum of exterior increments by iterative imputation of spectral second moments with radial shrinkage. A temporal coefficient for each Fourier mode is fitted from successive exterior estimates and projected onto the complex unit disk. The cross-spectrum between fields at two times is the fitted marginal spectrum times a power of this coefficient. Its per-mode 2 by 2 covariance is positive semidefinite because the off-diagonal modulus is at most the diagonal power. Successive conditional means can attenuate or bias the fitted temporal coefficient. The power iterations do not maximize a claimed likelihood. Extrapolation to later times, uniform spatial statistics and equality of marginal spectra are assumptions. H227 tests this component on open development data, retaining even the cases where it is worse than predicting zero.

| Record | SHA-256 |
|---|---|
| H222 archive | `0c002262fb969d9486423cf7e9b90f7142659b5f33addbf1a0ec79bacd1864b9` |
| H223 seal | `0e83750b8b4dc5380657df5d97d669bccdb0014f165658f3389ffcfa05de3dda` |
| H223 archive | `2a3a563e4d5c72fe15fc134e8a0ca7ade1609ad4fa2883c33e1f03e7cf3d9d36` |
| H224 archive | `c862f6eeb2216e8eb00fc8439dbeed7c93c78148e2b118454e736638c3f86d42` |
| H225 archive | `0fddf9879a3612f1b41de5edb0e7443ac1d6353fe11b4ead97ed4f8603a3052f` |
| H227 archive | `d2267c028bb30e43b9de0e7704694db4950cda0a1cedf7663c2dfa65a3fa9319` |
