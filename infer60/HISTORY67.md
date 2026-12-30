# What does an earlier exterior record add?

[Acquisition](RESERVE67.md) · [transfer tests](TRANSFER67.md) · [operators](history67.py)

## Identifying the response under an explicit assumption

Take one rigid observation layout and translate a reconstruction task to sites strictly outside the hole at earlier times. Every wholly exterior example supplies an input $x_i$ and a response $y_i$. These responses, measured at the translated patches, are additional information. They do not arise from unsupervised modeling of the input distribution. The physical assumption needed for their transfer is that a shared conditional response operator, or a specified approximation to one, applies across those locations and time periods.

A quantitative statement is possible. Choose a fixed feature map $\phi$. For a query $x$, assume all measured examples satisfy $y_i=T\phi(x_i)+e_i$, with $\|e_i\|\le\delta_i$, and the desired response is $T\phi(x)+e_*$, $\|e_*\|\le\delta_*$. Use any Hilbert feature space, the centered RMS response norm and the induced operator norm bound $\|T\|\le L$. The assumption covers deterministic error as well as variation of the local operator expressed in the response. Write $\Phi c=\sum_i c_i\phi(x_i)$. Then the greatest possible error of the linear-in-response rule $\sum_i c_i y_i$, over all such worlds with **fixed inputs**, is exactly
$$
R(c)=L\|\phi(x)-\Phi c\|+\sum_i |c_i|\delta_i+\delta_*.
$$
The triangle inequality proves the upper bound. For equality, take a unit response direction $u$ and a rank-one operator mapping the normalized feature residual to $Lu$. Set $e_*=u\delta_*$ and $e_i=-u\delta_i\operatorname{sign} c_i$. A zero residual needs no operator and any zero coefficient needs no associated error.

Even a nonlinear learner cannot lower the uniform worst-case risk over these worlds. Indeed let
$$
\rho=\max_{\|h\|\le L,\ |\langle h,\phi(x_i)\rangle|\le\delta_i}
         \langle h,\phi(x)\rangle .
$$
The maximum can be taken in the finite-dimensional span of the query and support. With zero observed responses, choose the operators $T=\pm u h^\top$, cancel their outputs with the allowed support errors, and add $\pm\delta_*u$ at the query. The two feasible worlds imply a worst-case lower bound $\rho+\delta_*$. Finally $\rho=\inf_c [L\|\phi(x)-\Phi c\|+\sum_i |c_i|\delta_i]$ by duality: use $L\|v\|=\max_{\|h\|\le L}\langle h,v\rangle$, exchange min and max by convexity and compactness of the ball, then minimize each scalar coefficient. Thus linear prediction is minimax here. This is a fixed-design statement before seeing the responses. A particular nonzero response record can reduce the ambiguity further.

With zero support noise, positive $L$ and $\delta_*=0$, exact identification uniformly over the class is equivalent to $\phi(x)\in\operatorname{span}\{\phi(x_i)\}$. The residual is a distance to this span, computable with kernel evaluations. Ridge weights solve a related squared residual plus squared-coefficient objective. They need not minimize $R$ for componentwise errors. A bound with unknown $L,\delta_i,\delta_*$ is conditional, and agreement on all translated measurements cannot prove a small $\delta_*$ at the query.

For a residual around a fixed estimator $g$, apply the same theorem to $y_i-g(x_i)$ and add $g(x)$ at the query. Transfer can therefore improve even a high-quality packet decoder if its *errors* share a predictable mechanism across space. If the residual is not transferable, the correction can hurt. That sign must be established by independent examples.

## Estimators and held-out evidence

For each isolated problem use an earlier set of eight disjoint five-frame windows at eight displaced centers. Treat each of six layouts separately in the estimator. Values are centered within a packet. The normalizer combines the RMS of the latest difference, the RMS of the pilot second difference and 3% of the centered level RMS in quadrature. The response uses the same scale. Kernels use signed latest differences with and without spatial centering, centered levels and pilot curvature. In separate challengers we fit linear ridge regressions, coupled linear regression, two radial kernels and a product kernel, each at three regularization settings. A signed pattern and its negative can have different conditional responses. Nearest-analogue averaging and truncated least squares in the leading eight right-singular directions provide additional controls.

The same observations can estimate a direct map to a spatial increment or a correction to a pretrained prediction. To keep the support fit separate from model selection, make predictions using:

* eight held-out times, excluding all displacements at a given time, and
* two held-out sides, excluding all times and displacements on one side.

The sites at displacements 34 through 40 and their negatives are separated by at least 68 grid cells. No template extends more than 18 along an axis. The spatial holdout has disjoint input and output locations across sides. Within one side, observations may be shared between translated problems, so random deletion of individual rows would give the wrong type of validation. These procedures are two views of the same finite support, not 128 independent examples.

The portfolio consists of flat, a frozen packet reader, twenty direct fits and twenty residual fits. Normalize centered validation discrepancies by the mean target amplitude of the exterior patches. Optimize their convex combination with a smooth approximation to the maximum of three risks: all left-to-right, all right-to-left and all time-block transfers. The smooth RMS uses an additive squared floor of $10^{-6}$. The temperature is 0.065. The squared distance penalty of 0.012 is relative to the frozen reader. Use 32 projected steps with a bounded Armijo search. The same steps are offered to the average-risk and single-mode controls. Denoting the three domain risks by $r_k$, the smoothed risk lies in
$$
\max_k r_k - 0.065\log 3\ \le\ 0.065\log\left(3^{-1}\sum_k \exp(r_k/0.065)\right)\ \le\ \max_k r_k .
$$
This bounds only the smoothing bias. The optimization has a finite iteration budget and the target law can lie outside the mixture of these domains.

For decision the entire dictionary and its combination weights must be inferred on the *other* side before predicting a proxy. On that side use temporal folds only, grouping their losses by both the whole side and the two subregions of two displacements each. The held-out side supplies a loss vector across layouts for each pilot and its nearest-neighbor controls. The policy averages across sign-aligned analogs of the query pilot with a uniform regularizer and penalizes layout-dependent disagreement between the two directions of transfer. Only errors on these **prior, exterior** cases enter. Predicting the loss of a half-support learner can be biased for a full-support estimator.

In the fixed 75-value problem the geometry is given but no exterior history is available. Here the history gives all six earlier layouts in addition to 64 proxy responses. None of those law-dependent values, decisions or cached moments are allowed back into the packet-only path. Do not combine the two budgets into a single leaderboard.
