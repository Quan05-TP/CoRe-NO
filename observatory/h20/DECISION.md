# What a model's confidence must predict

We care about the change in the expected Euclidean error of a vector,
in the same units as the observed signal. Choose a nonzero action $a$
from the 75 readings. For a hidden increment $Y$ set

$$
W=\frac{a^T Y}{\|a\|^2},\qquad
T=\frac{\|Y-Wa\|}{\|a\|}.
$$

For every $r>0$, predicting $ra$ beats predicting zero exactly when
$2W>r$. The change in vector RMSE, divided by the RMS of $a$, is

$$
g_r(W,T) = \frac{r(2W-r)}
{\sqrt{W^2+T^2}+\sqrt{(W-r)^2+T^2}}.
$$

This follows from orthogonal decomposition and rationalization. The
quantity is zero at $r=0$, lies in $[-r,r]$ and is concave in $r$.
The entire decision problem along this ray reduces to the joint law
of two coordinates, whatever the spatial dimension. Success probability
alone discards the magnitude of $g_r$. At $r=1$ take $W=1$ with
probability .8, $T=100$ there, and $(W,T)=(-1,0)$ otherwise. The
probability of improvement is .8 but expected improvement is negative.
This is an exact example in dimension two. No distributional shift is
needed. At $a=0$ every action along the ray is the zero prediction.

The [estimator](boundary.py) approximates that law on an interpolated
grid. It evaluates utility on 17 actions between 0 and 2. Its labels
use the evolving forecast on training simulations, with derivatives
stopped at the forecast and encoder. The target therefore changes during
optimization. Discretization clips tails, and a probability at a strict
threshold can be distorted by interpolation. Compare directly estimating
the win probability and the utility of the unscaled forecast. Compare
to the RMS of the forecast alone. The [second fit](reliability.py)
estimates out-of-fit errors on the simulation calibration fold, with
a separate sensitivity analysis dropping each training source from
the calibrator. This is not a distribution-free guarantee.

The quantity is decision-specific predictability. A calibrated probability
of success under one population would still not prove uniqueness from
the measurements. For the latter see the conditional [exact field
certificate](../h19/SEPARATION.md). Neither success on simulated
calibration episodes nor a narrow range on the considered laws
justifies a claim about unseen public trajectories.
