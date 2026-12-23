# Which systems benefit from sharing propagation parameters?

[Implementation](sharing.py) · [Tests](tests_sharing.py)

### Comparing responses under one common disturbance

Sparse draws from two systems cannot be paired experimentally in the
target task. Use a common reference distribution over **measured
contrasts** instead. For training population i, use the slope $L_i$
of a regularized linear map from the 75 standardized observations to
the signed response, with a separate intercept. For two such slopes,

$$
\langle A,B\rangle_C
=\operatorname{tr}(A^\top C B)
=E[\langle A^\top Z,B^\top Z\rangle],\qquad E[ZZ^\top]=C.
$$

Choose C as an equally weighted average of second moments on the
16 fitting populations with diagonal ridge .005. No samples from Z
are needed. Its distribution need not correspond to a physically
possible input for each system. Comparing slopes using different
population measures in the two slots would forfeit this identity.

Build feature vectors for changes of center mean, center texture,
signed quadrature at all depths on 16 rays, and four contrasts between
nested subregions and their enclosing rings at adjacent times. Normalize
each vector under C. Use a separate normalized intercept feature for
the center. Concatenate the five blocks after multiplying by the square
roots of .43, .52, .5, .5, .05 respectively. Set the two deep blocks
to zero for the six populations lacking full time profiles. A zero
norm in any coordinate group is handled by a numerical floor. Normalize
again after concatenation. Let G be the matrix of inner products of
these vectors. G is positive semidefinite even when some of the pairs
have strongly negative correlations.

The wave representation retains the relative amplitudes of both
quadratures between rays and ranges, and penalizes reversing their
sign. The scale feature incorporates the same nested contrasts
at successive times. It measures agreement of signed changes,
without identifying the physical mechanism or causal direction of
their propagation. A common change of time index applied to every map
can preserve this similarity. The experiment includes direct phase
and transport tests for this reason.

### Estimating the relevance of a training law

Let w be the soft weights computed from an observed trace's direction
and rate, using [the per-source training statistics](sector.py). The
vector wG contains its average signed affinities. In the idealized
experiment where the latent response map is a draw from these linear
references with weights w, its expected squared distance to a unit
feature $v_j$ equals $2-2(wG)_j$. This does not establish that w is
the true posterior, or that distances for extrapolated solutions have
the same distribution as those for the fitted linear maps.

An exterior network uses w, wG and the original trace summaries to set
**one distribution over hidden channels per nonlinear layer**, including
the input and final readout. Every nonlinear block modulates the product
of the local and oriented pooled signals, and retains an unmodified skip
path. The last step uses the [tensor product readout](CONVEX.md).
Sharing multiplies the rates on each channel group by twice the square
root of a probability. Mean squared multiplier over the four groups
is one. No extra gradient balancing between simulators, no second
forecast pass, no observed law identifier.

### Controls

* MuteShare restores the original NoForce carrier. Equivalence is
  tested numerically with identical parameter initialization.
* Confuse relabels the rows and columns of G consistently but leaves w
  fixed. Its eigenvalues, signs and entry distribution are unchanged.
  OnlyTrace replaces G with identity. SmoothShare uses entrywise
  absolute values, which need not preserve positive semidefiniteness.
* TurnShare injects signed similarities linearly into the channel
  corrections. NoDepthShare removes modulation of the nonlinear
  layers while retaining input and receiver changes. FineShare and
  PaceShare add auxiliary losses for deviations from the mean and
  for changes on short time scales.

No single development fit establishes transfer. In particular,
breaking the correspondence between systems and their signatures
can still act as regularization. Distinguish a predictive improvement
from evidence about its mechanism.


### Historical results

[Long](sharing22long.json) and [short](sharing22short.json) use the
[16-source protocol](SHARE.md), one seed 929419. The first table
reports the simulated-validation checkpoint for each long model.
The second is the same experiment at the short times. Interpret the
columns in [the same units](RELAY.md), with endpoint RMSE and deep
or between-depth complex squared errors all relative to zero.
The terminal scores, irrespective of validation, are included in the
fixed field of every record.

|Model|Steps|Layer|Gauss|Heating|Layer deep|Layer pair|Gauss deep|Gauss pair|Heating deep|Heating pair|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Sharing|2304|15.90|23.11|9.01|19.82|11.91|20.11|18.48|12.54|8.82|
|MuteShare|2304|15.78|23.80|11.65|18.85|11.60|20.80|19.95|14.35|9.91|
|Confuse|2304|14.29|23.12|11.11|19.40|12.60|20.84|20.43|14.05|9.51|
|OnlyTrace|2304|14.67|23.28|11.67|20.34|13.95|18.39|18.05|13.93|10.01|
|TurnShare|1920|14.60|23.89|11.14|19.80|10.16|18.88|17.92|12.04|9.46|
|SmoothShare|2304|15.30|22.46|9.55|18.99|11.41|19.79|18.39|10.63|10.66|
|NoDepthShare|1920|14.85|21.85|9.97|19.03|10.20|19.66|18.42|17.18|11.65|
|FineShare|2304|15.41|24.06|11.56|20.13|12.68|20.58|19.60|11.50|9.83|
|PaceShare|2304|14.57|22.88|10.77|18.77|12.49|21.28|20.49|10.29|7.07|

|Model|Steps|Layer|Gauss|Heating|Layer deep|Layer pair|Gauss deep|Gauss pair|Heating deep|Heating pair|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Sharing|2304|12.88|18.63|14.22|16.86|11.73|15.67|14.53|18.76|10.30|
|MuteShare|1920|13.02|19.84|10.91|16.05|10.54|16.31|14.64|14.84|8.56|
|Confuse|2304|13.74|20.07|12.65|16.33|10.91|17.92|15.87|18.17|11.05|
|OnlyTrace|2304|13.36|20.73|13.90|17.00|12.27|17.63|16.16|19.60|12.11|
|TurnShare|2304|13.91|20.39|13.21|14.48|9.35|17.91|16.99|15.60|8.87|
|SmoothShare|2304|13.10|19.04|12.72|16.80|11.58|17.86|17.02|18.50|10.88|
|NoDepthShare|2304|12.26|20.04|13.14|14.96|10.21|16.44|14.25|17.01|9.33|
|FineShare|1920|12.25|17.79|11.00|13.99|6.96|17.36|14.70|17.88|11.00|
|PaceShare|2304|12.62|20.21|14.86|14.68|10.54|16.34|15.54|16.54|9.77|

For Heating in the short-array experiment, selecting via simulation
makes Sharing appear 3.31 points better than MuteShare. At step
2,304 on **both** models, MuteShare achieves 13.37 and Sharing
14.22. The 0.85 point difference is much smaller. The long-layout difference at the same step is −2.64
points. No sampling significance is implied. The direction of
change also reverses on Layer. At step 2,304 the short-layout
version of MuteShare scores 14.16 on Layer and 20.81 on Gauss.
Both exceed Sharing. Even at the validation-selected snapshot
OnlyTrace has higher deep Heating and pair skill than Sharing.
The signed matrix is not demonstrated to be a reliable source
of transfer.

~~~sh
python -Bm observatory.h22.broad SIM BLOCKS long.jsonl Twelve Sharing,MuteShare,Confuse,OnlyTrace,TurnShare,SmoothShare,NoDepthShare,FineShare,PaceShare 2304 929419
python -Bm observatory.h22.broad SIM BLOCKS short.jsonl Thermal1Now Sharing,MuteShare,Confuse,OnlyTrace,TurnShare,SmoothShare,NoDepthShare,FineShare,PaceShare 2304 929419
~~~
