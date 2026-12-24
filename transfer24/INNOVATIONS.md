# What does an extra reading actually resolve?

All results below are exploratory simulator or historical evidence.
The [blind population](COHORT.md) provides no measurements for
these comparisons. The trial of the common library and the final
precommitment on readers are separate acts.

### Corrections that fail their own controls

The [innovations](response.py) use either *x minus a fitted trace*
or *x minus a predicted omitted group*. The latter predictions remove
the entire group, even from normalization. Correct an incoming phase
using a complex product of shallow and deep candidate increments.
Estimate a change in scale and delay on each measured face by
comparing values and the final observed difference. Apply the rotation
and a corresponding change in spatial derivative to the hidden field.
Estimate coefficients on simulations. Reflect only the final correction
in depth for the control. [Reproduce the comparison](advance.py).

Mean RMSE saved over no change on a check split already used for
development. Variable results average 256 simulated cases. Heat uses
768 windows from 192 held-out simulations and the first replicate.
The four estimator networks of the [library](LIBRARY.md) share exactly
the same training and calibration partition. These four estimators have
different auxiliary targets. Interpret their differences accordingly.

|Case|Fixed|All|Plus both corrections|Reflected correction|Global stacking|
|---|---:|---:|---:|---:|---:|
|Variable long|26.075|31.354|31.254|31.276|26.489|
|Variable short|24.185|27.931|28.119|28.101|24.979|
|Heat long|18.099|18.014|18.025|18.009|18.553|
|Heat short|22.425|22.418|22.421|22.415|23.193|

All columns except fixed use the same ridge .0001. Global stacking
includes every base forecast and has the benefit of multiple estimates.
The uncorrected All reader conditions on path agreement but discards
some complementary direct predictions. The reversal difference is
tiny. We cannot attribute its performance to the direction of travel.

### Local identifiability of a correction

Let d be the whitened innovation of dimension 75. Regress the hidden
error on these innovations over fit simulations, obtaining row-map K.
Let J have rows of weighted, centered exterior predictions mapped by
the same whitening. Let F be the corresponding centered interior
hypotheses. The unaccounted variation is R = F − J K. All terms are
in units of measured variation. Consider a local explanation of d by
coefficients b with squared cost

$$
 \|b\|^2+\lambda\|d-J^T b\|^2.
$$

The minimizer is $b_* = \lambda WJd$ where
$W=(I+\lambda JJ^T)^{-1}$. A correction combines the global
$K^T d$ with $R^T b_*$. For a tolerance of t **above the optimum**,
each feasible b obeys
$(b-b_*)^T W^{-1}(b-b_*) \le t$. Therefore the range along an
interior direction a has radius $\sqrt{t a^T R^T W R a}$ about the
reconstruction. This follows from completing the square and Cauchy–
Schwarz, with equality by moving parallel to $W R a$ when nonzero.
The contraction from the unit ball is described by $R^T(I-W)R$.
A direction may contract strongly and still have large uncertainty.
This result holds only inside the affine family and cost model.
It is neither an empirical coverage statement nor an assertion that
the candidate family contains every true hidden state.

[Implementation](secants.py) retains the global correction and three
local responses, the spatial mean, both axial modes and the full
field. Separate decisions for signed amplitude and slope give a
temporal control. A control reverses proposal indices of R but not J.
Here the correction and the reader use the same fit examples.
Overfitting is a potential failure mechanism.

|Case|Stack|Time|Transit|Global correction|Full correction|Permuted|
|---|---:|---:|---:|---:|---:|---:|
|Variable long|26.489|31.303|31.486|31.254|31.632|31.201|
|Variable short|24.979|28.046|28.086|27.770|27.735|27.806|
|Heat long|18.553|18.387|18.423|18.203|18.196|18.225|
|Heat short|23.193|23.087|23.108|22.879|22.878|22.863|

The new controls give every path method all the direct forecasts
through the stacking dictionary. The best long-window wave method
loses on the short window. On heat the strongest control still has
the simplest dictionary. The four rows do not support a general
advantage of making every correction available to the reader.

~~~sh
for d in varying heat
do
    python -Bm transfer24.advance OUT "$d" 0
    python -Bm transfer24.secants OUT "$d" 0
done
~~~
