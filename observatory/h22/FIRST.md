# Crossed-block diagnostics on the historical panels

These are **development** results. The four [additional archives](CROSSED.md)
and the [three additional external sources](OUTGROUP.md) remain sealed. No result
here selects a winner in the earlier H18, H19 or H21 trials.

Using only the crossed acoustic simulations, train on files 4–27 of each
family (24,576 windows per family). Validate on file 0 and select using
the mean of two gains. [Single-thread CPU driver](screen.py). Every
reader sees the same long 75 readings. All 13 fits use seed 351507,
2,560 updates, batch size 96, width 112, and no training on public fields.
Most models have three pooled layers. Flow retains four.
The table reports percent reduction in mean central RMSE vs zero change
on the first 128 training cases from each public archive. Shorter wall
time is informative, but the jobs run concurrently with simulation.
No equal-time claim or sampling uncertainty estimate applies.

|Reader|Seconds|Layer|Gauss|
|---|---:|---:|---:|
|[Crossed](exchange.py)|207.65|17.31|27.12|
|Self instead of swap|209.63|17.07|26.91|
|No material modulation|209.23|16.24|26.33|
|Reverse donor roles|207.18|17.90|29.10|
|Dense Flow|77.81|16.89|27.02|
|[Leave-one-out](projected.py)|73.24|16.74|24.95|
|Sum plus direct center|71.70|17.21|25.64|
|Inclusive four means|73.58|15.29|25.58|
|Means and contrasts|75.52|17.53|26.34|
|Contrasts alone|73.50|17.35|26.51|
|Block-scaled total|75.05|16.60|26.60|
|Permuted blocks|70.16|19.03|24.94|
|Dense three layers|83.75|14.29|26.83|

[First five fits](wave22a.json) · [Next eight](wave22b.json).
The other four historical tasks are retained in the files. Training
only on acoustic simulations hurts them almost universally. The crossed
decoder exceeds its self-swap control by 0.24 and 0.21 percentage points.
The reversed donor roles are better on the historical tasks and worse
at recombining inputs on the two simulated development sets
(3.74 vs 4.22 and 20.60 vs 22.51). A high score cannot establish the
semantics of latent factors. In the NoSwap record, the field named
cross is a self prediction by construction. Never compare it as if
it excluded the evaluated corner.

## Factor energy

For four rows $(00,01,10,11)$, compute the orthogonal transform with
the four Walsh characters divided by two. Report each coefficient's
mean square divided by their sum. The four coordinates are the
common level, change of medium, change of source and their interaction.
The first column of each pair uses the exterior centered and divided by
its own standard deviation. The second uses physical central increments.
These energy fractions for finite parameter differences do not estimate
the Bayes error or the effects under a different simulator measure.

|Source|Medium exterior long|Medium central|Interaction exterior long|Interaction central|
|---|---:|---:|---:|---:|
|Layer|16.68%|30.97%|6.14%|11.09%|
|Smooth|9.52%|25.00%|3.49%|8.43%|
|Heated|2.14%|15.39%|1.61%|14.83%|
|Slab|6.81%|29.22%|2.70%|24.20%|

[Training estimates](shares.json) use 48 files from each family
except slab (16). For the short array the heated interaction rises
to 6.24% outside and slab falls to .88%. This is a rationale to
test derived observables on weak signals.

For arbitrary response values $h_{ij}$, an alternative to the
inclusive factorial means uses the four terms

$$
h_{i'j'},\quad h_{ij'}-h_{i'j'},\quad h_{i'j}-h_{i'j'},\quad
h_{ij}-h_{ij'}-h_{i'j}+h_{i'j'}.
$$

The sum is exactly $h_{ij}$. With independent identically distributed
excitation and material donors, conditional expectations of the four
terms given the target cell's excitation and material are the
corresponding population mean, source effect, material effect and
interaction. This follows by integrating out each primed index.
The training pairs here include local perturbations. The losses also
reweight by per-row and per-block scales. The sum identity is exact
but population unbiasedness does not follow. [Unit tests](tests_factorial.py).

~~~sh
python -Bm observatory.h22.factorial BLOCKS shares.json
python -Bm observatory.h22.screen BLOCKS SIM a.jsonl Twelve 2 24,24 2560 Full,NoSwap,NoLaw,Reversed,Flow 351507 96 112 24 3
python -Bm observatory.h22.screen BLOCKS SIM b.jsonl Twelve 2 24,24 2560 ANOVA,Fast,Center,Decompose,Interaction,Matched,Permuted,Plain 351507 96 112 24 3
~~~
