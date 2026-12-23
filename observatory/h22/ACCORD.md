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
