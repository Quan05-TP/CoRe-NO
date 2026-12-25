# When can an internal field be recovered in risk?

Here recovery means strictly smaller mean spatial RMSE than predicting
no change at an observation x. It need not imply exact identifiability
of the hidden state. The [linear ambiguity](../relay34/OBSERVABLE.md)
can be full-dimensional at the same time. No statement here assumes
a probability law for an arbitrary new PDE follows from its exterior.

## A directional criterion

Use the RMS inner product, ⟨a,b⟩ = aᵀb / 16, and condition throughout
on a given exterior history. Write Y = R U for a future central
increment, R = ‖Y‖, with U = 0 if R = 0. Let M = E[U] and p₀ = P(R = 0).
For bounded first moment, a nonzero action improves on zero **if and
only if** ‖M‖ > p₀. Indeed the one-sided derivative of expected distance
at zero toward v is p₀ ‖v‖ − ⟨M,v⟩. The difference quotient is dominated
by ‖v‖. Convexity gives necessity and sufficiency, including equality.
This asks about a signed field. A precise estimate of R alone can have
zero value under this loss.

## A sharp partial-information guarantee

Choose lower endpoints 0 = L₀ < L₁ < … < Lₖ and label a shell by its
lower endpoint, assigning a tie to the previous bin in the implementation.
Let wⱼ be its probability and mⱼ its conditional mean direction. For
the bottom bin retain only its mass. The expected gain G(a) over zero
is at least

    B(a) = −w₀ ‖a‖ + Σⱼ₌₁ᵏ wⱼ [Lⱼ − √(Lⱼ² − 2 Lⱼ ⟨mⱼ,a⟩ + ‖a‖²)].

For any direction the gain R − ‖R U − a‖ is nondecreasing in R by the
triangle inequality. Replace R by the shell floor and use concavity
of the square root. The bottom bin uses the reverse triangle inequality.
There is no assumption on correlations of radius and direction inside
a bin. This handles unbounded top support and arbitrarily small motions.

For each proposed a the bound is sharp over laws satisfying these
moments and support restrictions. Put the mass of the bottom bin at
zero. In each other bin take the two directions mⱼ ± e √(1 − ‖mⱼ‖²)
with equal mass, e a unit vector orthogonal to mⱼ and a. These have
equal distance from a after multiplication by the same radius.
Approach the lower endpoint from above. This constructs an infimum
for each action, not one adversarial law attaining all actions. The
argument requires dimension at least three, satisfied here.

Writing the distance as √(‖a − Lⱼmⱼ‖² + Lⱼ²(1 − ‖mⱼ‖²)) proves
concavity of B. A positive optimum exists exactly when
‖Σⱼ>₀ wⱼmⱼ‖ > w₀. For aggregate moment errors Δw₀ and
Δqⱼ = Δ(wⱼ mⱼ), a sufficient condition for the true directional
criterion is a fitted margin greater than |Δw₀| + Σ‖Δqⱼ‖.
When the bottom bin contains positive radii, those directions can
all be adverse. That mass also covers the atom in this comparison.

## Implementation and tests

[Floor](robust.py) uses positive contractions of unrestricted vectors
into the open unit ball, bin cross entropy and a conditional directional
squared loss on source examples. Squared prediction loss for joint
direction and the original prediction task share the network. Jointly
optimizing them with limited capacity may bias the estimated moments.
The model observes the RMS of 55 same-location differences, never the
hidden scale, to set the units of the bin edges and to convert the
output back. One observation at a time, four coordinate views.
The positive bins have nonzero residual variance in exact arithmetic.

At the current iterate set hⱼ = wⱼ / distanceⱼ. A tangent to the
square root in squared distance gives a quadratic majorizer of risk.
Write V = Σ hⱼ Lⱼ mⱼ and D = Σ hⱼ. The minimizer with the zero bin
retained exactly is (1 − w₀ / ‖V‖)₊ V / D, taking zero at V = 0.
Start at zero. Each exact iteration increases or preserves B. Three
iterations are an approximation. Numerical floors prevent division
by zero. A prespecified additive penalty on ‖a‖ increases the threshold.
The signed directional criterion and the guarantee are conditional
on **true** moments. The fitted bound can be positive while the actual
gain is negative, particularly in an unseen medium.

[Shell](shell.py) is the comparison using representative radii and
a smoothed objective. It has no lower-bound interpretation with
arbitrary within-bin variation. The tests check the monotonicity of
both solvers, opposite directions, the floor criterion and its bound
on finite distributions, gradients, independent examples and the
applicable input symmetries. Run from the repository root.

```sh
python -c "from relay35 import shell, robust; shell.check(); robust.check()"
```
