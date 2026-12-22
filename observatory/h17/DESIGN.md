# What kind of propagation can the measurements resolve?

This is a development note, separate from the primary evaluations in
[H15](../h15/PROTOCOL.md) and [H16](../h16/PROTOCOL.md).
The new cohort is documented [here](DATA.md).

## Motivation

Proximity in sensor space is an unreliable guide to future response.
Nearly equal measurements are consistent with a wave moving toward
or away from the hidden zone. A plume can leave the edge and deform,
transfer energy to a different spatial scale or even reverse before
reaching the center. Pooling signed templates may cancel the only
informative signal. A large directional representation alone need not
improve prediction.

Two errors have different remedies.

* The correct map may be missing from the candidate set. The propagation
  features then have a large approximation error even when source and
  target have common statistics.
* The map may be available but hard to choose. A good fit to visible sites
  does not imply an accurate interior forecast. Hidden transfer can vary
  without any change to the exterior law.

## A source-only experiment that can distinguish them

On a fixed input and target, compare the distributions of *independent*
source trajectories. In the population, let X represent exterior data,
Y the signed interior increment, and S a latent environment. For a mode
v and environment s put m_s(x)=E[vᵀY | X=x,S=s]. Assume square integrability
and a common dominating measure. Then

    E Var(vᵀY | X)
      = E Var(vᵀY | X,S) + E Var(m_S(X) | X).

The last term is the mean-squared cost of hiding the environment, evaluated
for the chosen mixture. No approximate Bayesian method has permission to
claim this term exactly. Both conditional means may be misspecified.
Use fitted forecasts only as candidates and validate their corrections
on source-disjoint episodes. Shared simulation IDs, clocks and source
tags cannot be passed to the query reader.

If two environment laws cannot be separated on X, their posterior odds
are the prior odds. For two equally likely worlds with the same measurement
distribution and conditional means m1,m2, any exterior predictor pays at
least E[(m1(X)−m2(X))²]/4 of additional squared error compared with an
environment oracle. This follows by completing the square. A more flexible
selector can never remove this term. This bound is for squared error and
the specified pair of laws. It does not quantify the unobserved parameter
posterior of a benchmark or the absolute RMSE of a learned reader.

## Directions that would improve on the earlier formulation

1. Estimate responses across several known distances using the same
   signed propagation map. Let angular frequency and group delay affect
   transfer across each intervening step. Record whether the complex
   phase of a short path predicts the sign at larger separation.
2. Give the map a spatial multiresolution state. Compare within-band
   transport with exchange across levels at the same observation cost.
   Preserve the scalar offset symmetry and relative sign.
3. Estimate when choosing one of the plausible maps is defensible. Train
   against the actual change in target risk. A source-only certainty
   score requires checks of coverage, selective losses, false-confidence
   cost and unconditional risk including the chosen fallback.
4. Distinguish the effect of a new physical source from that of a new
   architecture. A baseline trained on the identical source mix and
   given the same action is the relevant comparator. Report stronger
   variants, controls and failures. Only an independently registered
   model can support a prospective claim.
