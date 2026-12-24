# Why the present experiment needs two endpoints

This is an audit of earlier decisions, written before opening H25.
See [the present decision rule](DECISION.md) and
[the implementation of the test](ASSESSMENT.md). The task is to
recover a **future change** inside an entirely unmeasured region.
Performance on a spatial interpolation or on a rollout initialized
with the true interior would answer a different question.

## The reference class changes the answer

Here each entry is a percent reduction in mean spatial RMSE, computed
using the weighting of that study. Negative means a loss. The first
two rows use the mixed source regime (`both`). The next three use
the pilot and the time budget. Trace is one comparator. Conventional
is the corresponding restricted family, with the best rival selected
per panel. Full includes other prior methods and controls under that
study's rules. The last column counts primary panels meeting the
study's stability test against the full comparison. Links lead to
the score files or the numerical report.

| Decision | Nominee | Trace | Conventional | Full | Stable |
|---|---|---:|---:|---:|---:|
| [H18](../observatory/h18/results/macro.csv) | Opening.Kinetic | 21.16 | 4.81 | −1.49 | 0/3 |
| [H19](../observatory/h19/results/macro.csv) | Caustic.Joint | 38.12 | 4.69 | −5.05 | 0/4 |
| [H21](../observatory/h21/OUTCOME.md) | Full-pace-coherent | 26.70 | 5.85 | −1.02 | 0/5 |
| [H22](../observatory/h22/OUTCOME.md) | Sharing | 22.87 | 2.40 | −4.27 | 0/6 |
| [H23](../assay23/OUTCOME.md) | ResolvePath | 27.08 | 3.76 | −1.86 | 0/3 |

Do **not** pool these as independent tests of a single model or
compare row magnitudes as a learning curve. The inputs, algorithms,
training sources, target mix, competitors and clocks changed. Physical
families recur. [H20](../observatory/h20/DEVELOPMENT.md) is development
on exposed cases. In particular H21 and H22 ran on a laptop GPU.
Training opportunity and the number of examples can change the result
even with the same competing methods. H23's +3.76 against conventional
becomes −2.15 at 768 updates. H22 has three such stable panel wins by
time and one common win across both budgets. The full field can come
very close on waves and still be far apart on thermal problems.

H24 needs a separate reading. [End](../transfer24/OUTCOME.md) lost
0.328 **points of normalized skill** to the per-panel best alternatives,
a 0.674 percent error deficit on its macro. It tied exactly with many
variants on two panels that shared an almost perfect physical inverse.
The losses on Layer, Gauss and Dedalus were 1.021, 0.525 and 0.212
points. The gain over Trace was 55.04 percent across that different
collection with a different computational prior. An inverse that solves
a known simulator family does not demonstrate recovery of unknown laws.

## Failure evidence and the tests it requires

1. **Does the mechanism transport phase?** In H19 the winners on
   [both wave panels](../observatory/h19/results/comparisons.csv)
   were controls with wrong links. H22's
   [error allocation](../assay23/FACTORS.md) assigned 53.79 of
   78.84 points on Layer and 42.11 of 71.45 on Gauss to relative
   phase. These reference-assisted decompositions diagnose the output.
   They cannot establish that the input reveals the missing phase.
   H25 measures transfer with depth alongside amplitude and ordinary
   errors, and compares rotation, independent depth, suppressed phase
   and wrong ordering. A successful readout alone is insufficient.
2. **Does scale mixing track the perturbation?** H19's
   [Forced and Volume](../observatory/h19/results/comparisons.csv)
   deficits were 9.47 and 7.73 percent. In H24 more updates helped
   ordinary heat prediction, yet [weighting by predictability](../transfer24/AGE_OUTCOME.md)
   achieved zero of four stable wins on signed pulse response.
   On H25 [development](TUNING.md), Lift.Free versus NoSign gained
   7.13 points of signed pulse skill and lost 0.75 points on the
   ordinary Plate forecast. Two signs can be fitted with a common
   bias that cancels in the contrast. A good mean forecast can also
   suppress both. H25 requires success on **both** outcomes. Signed
   success in the simulator alone cannot certify signed response on
   an archive with no interventions.
3. **Does confidence mean recoverability?** H22 on Elastic predicted
   56.1 percent wins against Hold and observed 33.4 percent. H24's
   JointProjection had Brier .09570 against Analog's .09003 on the
   same event. [Conditional decision theory](../observatory/h20/DECISION.md)
   separates probability of improvement from its magnitude. The
   [response constraint](RESPONSE.md) concerns changes for a frozen
   operator. The learned predictor can also change the operator and
   background. Report full, frozen and moving contributions,
   directional excitation, support and practical reliability separately.
   The population chance of improving on a known action cannot prove
   uniqueness of a dynamical law.

## What could falsify a successful explanation?

A win against Trace with a loss to a contemporary matched nonlinear
control leaves superiority unresolved. If the fitted action fails
on weak contrasts despite accurate ordinary forecasts, a smooth
conditional prior remains sufficient to explain the latter. If a
free or incorrectly ordered depth map matches the structured variant,
the predicted phase may be accurate without evidence for the proposed
factorization. Finally, confidence that ranks useful predictions on
a source simulator can fail after a shift in material or time scale.
All comparisons survive publication of unfavorable outcomes. No
archived failure is removed by changing the name of an algorithm.
