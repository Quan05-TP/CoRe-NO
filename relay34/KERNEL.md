# Continuous-time, finite-aperture controls

The spatial kernel underlying Spherical is the angular average of
plane waves in three dimensions. See [Brunnström et al., section
III](https://arxiv.org/html/2509.05720v1) for the j₀ covariance and
a time-domain treatment. The benchmark here has a particular missing
block and a forecast horizon. [Our implementation](wave_kernel.py)
integrates cos(ωΔt) times the spatial kernel under five smooth bands,
then applies the actual signed difference at the targets. Circular
uses the 2-D directional integral J₀ instead. Directed and Drift try
a moving packet and a translating smooth field. These are adaptations,
with no claim of reproducing published experiments. The sparse-source
alternative has different assumptions. See [Antonello et al.](https://ieeexplore.ieee.org/abstract/document/7987742).

Condition the 16 increments on 75 scalars, integrate out a common
offset and scale, and average possible speeds and noise levels by
their contrast likelihood. No case identifier or calibrated clock
is available. The last output columns contain log evidence, weight
concentration, explained energy fraction under the prior, and
predictive RMS norm. The latter three require external checks before
they can be treated as confidence. Mix4 gives equal prior mass to
each family. Mix5 adds a fifth mechanism, the H30 spectral covariance
with a specific periodic start, speed and grid. That hypothesis carries
prior knowledge of one development system. Expose it as a separate
comparator and make it available equally wherever used.

[Development scores](development/kernel.csv) are skill percentages
against no change, using mean spatial RMSE. Same H29 histories, one
CPU thread, no supervised fits. The additional checks use the first
row of each simulated block. Mixtures reuse family outputs. Their
zero cost columns do not include the family computations.

|Method|Layer|Gauss|Periodic|Devito in|Devito out|Roll H|Roll V|
|---|---:|---:|---:|---:|---:|---:|---:|
|Spherical|−20.05|−36.26|15.44|−7.53|−3.35|−8.42|−13.67|
|Circular|−32.46|−56.19|3.09|−48.87|−4.23|−15.41|−37.19|
|Periodic|−213.27|−231.69|53.26|−51.70|−53.73|−313.03|−374.10|
|Mix4|−34.45|−72.51|13.54|5.21|−2.94|−6.70|−7.84|
|Mix5|−34.45|−72.51|53.24|5.21|−2.94|−6.70|−7.84|

A template can transfer useful information about the correct forward
law, yet fail badly on an incompatible one. Competition in the
exterior marginal alone did not repair these errors. No new reserve
was used here. Rebuild via kernel_study.run(study34,study32).
