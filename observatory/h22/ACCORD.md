# Which physical priors should update the same degrees of freedom?

[Code](accord.py) · [Tests](tests_accord.py)

Global similarity between exterior signals need not imply the same
internal response. Distinct laws can agree predominantly in the mean,
in the spatial variation, or at different phase relations. Use a
separate learned sharing rule for each band. Each training population
supplies an operator fitted on the same observed geometry. There is no
test label for selecting the population.

### Estimated agreement on one common trace

On the training fold compute ten ridge references for the signed
components of the response. Apply each reference to the current trace,
with an intercept and the same rate normalization across components.
The four response groups are the central level, its mean-free part,
two signed temporal quadratures at the near and far ends of 16
rays, and the signed inner-square versus outer-ring contrasts at
four lengths and times. Standardize by a smoothed per-band norm.
For the resulting reference $u_i(z)$ and observed-direction prior
weights $p_i(z)$, compute

$$
 b_i=\sum_{j\ne i}p_j u_j,\qquad
 c_i=\frac{\langle u_i,b_i\rangle}
              {\sqrt{\epsilon+\|u_i\|^2\|b_i\|^2}} .
$$

An isolated reference cannot support itself. A contradiction changes
the sign, whereas two nearly orthogonal responses do not vote strongly
in either direction. In the absence of evidence, the response
agreement term vanishes. The original direction prior is still active.
Inputs consist of 75 exterior values in each of two layouts.
References and likelihoods use fixed training populations. This
differs from estimating posterior probabilities of independent laws.
Training sources can be highly correlated and the most relevant law
can be absent. Large agreement can therefore be wrong.

For each band combine the learned evidence, signed agreement and a
learned correction from all band scores. Map the distribution over
reference laws to a distribution over four latent coordinates using
a shared learned stochastic matrix. Interpolate with the distribution
from the original exterior encoder and use **square roots** as feature
amplitudes in the [overlap representation](CONVEX.md). All bands use
one bank of physical output weights. A change of the channel mixture
changes the inner product between examples in the last linear layer.
Predict the endpoint mean and texture with their respective weights.
Fill the other 484 coordinates with the other two routes. Only the
computation of prior features is per source. Net outputs do not sum
a bank of separately trained prediction networks.

### Tests of the interpretation

* BlindAccord sets the interpolation to zero. The attached unit test
  checks numerical equality with the original carrier on both layouts.
* SourceOnly drops agreement and response magnitude and keeps
  observation likelihoods. RawAccord discards the sign. Disagree
  reverses it. Discord assigns fixed signs independently to components
  of each reference, preserving component energies exactly.
* SharedAccord uses a common average reference distribution.
  SplitAccord includes an additional signed texture loss. SignedAccord
  allows a bounded positive amplitude multiplier per route.
* Agreement is a predictive feature. It does not certify identifiability.
  Evaluate its contribution at equal time and at equal number of updates.
  Monitor the signs of the individual increments and the realized
  reduction in error in the depth-resolved audit before attributing
  gains to phase or cross-scale transport.


### Historical assay with the long array

[Complete run](accord22long.json). One seed (929419) on the reduced
[16-population setup](SHARE.md), with the same time horizon and
physical labels. Use the [Relay](RELAY.md) definitions of center
RMSE reduction, deep signed and near-to-deep product squared-error
reduction, in percent. The optimizer selected one validation snapshot
per model, without using these historical scores.

|Model|Steps|Layer|Gauss|Heating|Layer deep|Layer pair|Gauss deep|Gauss pair|Heating deep|Heating pair|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Accord|1920|13.54|24.37|11.42|16.80|9.58|19.77|18.61|15.46|10.10|
|BlindAccord|2304|15.78|23.80|11.65|18.85|11.60|20.80|19.95|14.35|9.91|
|SourceOnly|2304|13.02|23.15|12.70|16.68|10.08|20.03|21.22|16.91|10.85|
|Disagree|2304|14.19|23.22|13.66|18.62|12.00|18.84|19.48|15.52|12.44|
|SplitAccord|2304|13.41|22.45|11.31|17.91|9.85|17.96|18.57|15.61|10.80|
|Discord|2304|12.84|22.92|12.36|16.98|10.43|18.69|19.76|17.21|12.04|
|RawAccord|2304|13.15|22.81|11.90|17.03|10.03|18.81|19.13|15.96|9.80|
|SharedAccord|1920|13.96|23.90|11.84|17.78|9.04|20.06|18.38|16.71|11.29|
|SignedAccord|1920|13.86|24.26|12.23|17.32|9.93|20.37|18.81|14.83|9.26|

Accord slightly improves the Gauss endpoint by 0.57 points over
BlindAccord. It loses both Gauss phase comparisons. The rule reversing
the agreement sign wins the Heating endpoint and pair tests. The
scrambled correspondence wins Heating deep skill by 1.75 points
over the intended mapping. These reversals are evidence against a
general mechanism based on this agreement rule under long sampling.
The endpoints of the original and muted rules correspond to different
steps. This experiment is insufficient to establish either a robust
harm or improvement.


### Historical assay with the short array

[Same recipe](accord22short.json), with short sampling only.

|Model|Steps|Layer|Gauss|Heating|Layer deep|Layer pair|Gauss deep|Gauss pair|Heating deep|Heating pair|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Accord|2304|13.73|19.84|15.41|15.23|10.13|18.47|15.78|14.26|9.19|
|BlindAccord|1920|13.02|19.84|10.91|16.05|10.54|16.31|14.64|14.84|8.57|
|SourceOnly|2304|14.29|19.80|12.93|16.11|10.51|18.23|16.78|15.37|9.07|
|Disagree|2304|14.18|19.97|12.29|15.97|10.61|18.00|15.30|16.06|10.77|
|SplitAccord|2304|13.72|20.18|13.77|17.75|11.41|17.68|15.07|16.90|9.06|
|Discord|2304|14.51|19.54|13.74|17.29|11.24|18.09|15.74|16.96|10.17|
|RawAccord|2304|13.52|19.24|15.23|15.65|10.80|18.01|17.33|16.99|11.58|
|SharedAccord|2304|14.43|19.65|12.54|16.49|11.88|17.40|15.76|13.97|9.91|
|SignedAccord|2304|14.08|19.97|14.33|16.63|9.47|16.24|14.89|17.09|12.01|

On Heating the selected Accord endpoint is 4.50 points higher than
BlindAccord and 1.67 higher than the scrambled map (rounded values).
Its deep score is 0.58 lower than BlindAccord and 2.70 lower than
Discord. On Gauss, the endpoint hardly changes while the deep score
increases. SignedAccord has the strongest deep Heating score here,
without beating Accord at the endpoint. The divergence between
endpoint and propagated signal is evidence to retain both diagnostics.
The fixed-step comparison is essential before attributing the 4.50
point improvement to agreement.

~~~sh
python -Bm observatory.h22.broad SIM BLOCKS long.jsonl Twelve Accord,BlindAccord,SourceOnly,Disagree,SplitAccord,Discord,RawAccord,SharedAccord,SignedAccord 2304 929419
python -Bm observatory.h22.broad SIM BLOCKS short.jsonl Thermal1Now Accord,BlindAccord,SourceOnly,Disagree,SplitAccord,Discord,RawAccord,SharedAccord,SignedAccord 2304 929419
~~~
