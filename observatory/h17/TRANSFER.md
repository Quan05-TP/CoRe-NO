# Propagation and conditional observability

## A testable structural restriction

The new operator forecasts a signed change throughout a hidden square.
Supervision at the endpoint alone admits many representations, including
one that treats propagation distance as an arbitrary lookup index.
We expose a common state to losses at five times and ten distances.
Only two numerical sources have the full labels. All methods can see
these numerical fields during training. No value from the hidden square
is available during inference, including at the cutoff or in the past.

Use two transverse modes per pair. The encoder infers two complex
amplitudes, a coupling rotation R, and optionally a phase law from the
exterior trace. A pair at normal distance d and midpoint t evolves by

    T(d,t) = exp(i ω t − α d) R diag(exp(−i k₁ d), exp(−i k₂ d)) Rᵀ .

The columns of R have unit norm and are orthogonal by construction.
The transverse functions are fixed cosine modes. The response is the
real part of the superposition, averaged over orientation transforms.
Holding observations and hypotheses fixed, T(d,t) T(e,s) = T(d+e,t+s).
The spectral norm is exp(−α d) for nonnegative d and α. Off-diagonal
transfer is proportional to sin(θ) cos(θ) times the phase difference,
so equal normal wavenumbers imply zero cross-scale exchange. The law
applies to a single branch in its latent basis. The sum over orientations,
media or frequencies does not inherit a semigroup in pixel coordinates.

- [Path](propagation.py) learns shared phase, coupling conditioned on a
  trace, and opposing directions. Path.Free uses the same features
  and an unconstrained 500-output projection.
- [Refract](refract.py) uses phase correlation between disjoint time
  blocks to estimate the two normal wavenumbers, temporal frequency
  and attenuation for each orientation and realization.
- [Flow](ascent.py) learns a conditional distribution over two moving
  components and a spatially mixed component for each pair. Reuse the
  same branch along a path before marginalizing. Averaging at each
  hop would change the dynamics. Estimates of components are model
  interventions. They are not physical measurements or causal effects.
- For fixed state the same operator predicts the central 4×4 endpoint
  and its location in the larger 5×10×10 array. There is no unrestricted
  neural bypass in the three constrained readouts. The free controls
  deliberately lift this restriction.

The algebra guarantees consistency, not accuracy. Different latent
states may still give the same observation law and distinct interior
changes. A learned rotation is not evidence of physical energy flux.
A calibration experiment on disjoint samples measures the usefulness
of the predictions. See [the conditional-variance decomposition](DESIGN.md)
and [the pretraining audit](DIAGNOSIS.md). The timestamp audit here
includes H15. Neither H16 nor H17 outcomes informed this design.

## Validation separation

The fixed development inputs in [archive.py](archive.py) include scored
H15 panels, historical acoustic and thermal trajectories and 40 training
cases of the forcing study. The file hashes for both layouts are committed
in the validation manifest. A small rehearsal uses 4,608 of 6,144 evenly
spaced training rows per old numerical simulator, one seed, and none of
the dense intermediate supervision. It diagnoses code and inductive bias.
It cannot nominate the final reader or support an extrapolation claim.

[H17 cohort](DATA.md) SHA-256
`6b7ce544f954bfbe862f46ef04aae64c7fb04d73715fb84bc3884ec8cf285706`.
Development manifest SHA-256
`62f7edec1b858dd99059be8ea09143f3c89d63557fdc8d14d6977e0f87acf806`.
The data integrity and cadence checks inspected exterior statistics from
the archive. The eventual reader has no access to the condition or file,
and no fitting uses the query matrices, query summary or held outcomes.

~~~bash
python -Bm unittest observatory.h17.tests_physics observatory.h17.tests_transfer observatory.h17.tests_ascent
~~~
