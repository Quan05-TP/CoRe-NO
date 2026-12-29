# The same pilot can make a purchase essential, useless or impossible

**Post hoc diagnostic on the final 27 + 48 layout.** [Earlier waves](PULSES.md) used a different design. These are constructed solutions of the constant-speed scalar wave equation on the plane. They establish possibilities for the measured quantity, with no claim about frequencies of these cases in the public archives or the performance of a trained method on new physical laws.

## Exact construction

Use integer space-time coordinates of the [six purchase plans](aperture.py). For each integer quadruple $(a,b,c,d)$ in the [table](report/gradient/waves/templates.csv) set $\phi=ax+by-ct$. Set $F(s)=\cos^4(\pi s)$ when $|s|<1/2$ and zero elsewhere. Let $B$ be a linear function of space and time. In both worlds the scalar field is

$$
u_\pm(x,y,t)= B(x,y,t)\ \pm\ F(\phi-d).
$$

Spatial and temporal second derivatives of $B$ vanish. The derivatives of $F$ through order three are continuous at the boundary of its support. The two fields solve the same homogeneous wave equation with positive speed $c/\sqrt{a^2+b^2}$. At integer coordinates the compact term is exactly the indicator that $\phi=d$. Subtracting the local mean of the last increment removes the entire contribution of $B$. The signed target is therefore $\pm y$ for a nonzero 16-vector $y$ formed by centering the difference of two indicator arrays.

All templates are invisible at the 27 pilot readings. For gaps 4, 8 and 14, respectively, the deterministic search keeps 12 waves invisible under all purchases and 12 for each of the five possible unique revealing plans. Every extra reading of Dense appears in at least one other plan. Dense cannot be the *only* revealing option for a difference in individual sampled values. It may still be best for some other estimation problem. The code checks this set identity on all three layouts. Each gap uses a distinct lookup table of 72 triples with no repeats within a table.

* **Hidden.** Both signs agree at every allowed sensor-time pair. For example, at gap 14 the tuple $(-1,0,2,-1)$ works. For an equally probable sign, the triangle inequality implies that the mean norm error of any fixed prediction is at least the target norm. A flat spatial prediction attains it. Randomizing a purchase or a prediction cannot beat the bound.
* **Aligned.** Draw equally from 60 templates with a unique revealing purchase. Set $B=\phi/16$. The pilot's 27-by-3 coordinate matrix has rank three. Solving the linear system yields $(a,b,-c)$, which uniquely determines $d$ and the revealing plan **given the constructed dictionary**. Buy 48 measurements with that plan. Subtract the known background on those paid coordinates. The sign of the residual sum determines the sign of $y$. Both purchase hit rate and reconstruction of the centered increment can therefore be exact with the same scalar budget and this extra knowledge.
* **Blank.** Set $B=0$. The same pilot is shared by every template and both signs. With equally many templates per informative action, any choice of such an action hits 20% of cases. Uniform sampling among all six hits 1/6. Hit rate does not equal gain in reconstruction error.
* **Shuffled.** Pair each of the 60 templates independently with all 60 linear backgrounds, preserving both marginals. The pilot identifies the background but carries no information about the revealing plan. A rule that never picks Dense again hits 20%. The 3,600 pairs are an exact finite product, not 3,600 independently collected waves.

For each template that a policy misses, both signs produce identical paid packets. A lower bound on the ratio-of-sums error is the sum of target norms on the missed templates divided by their total sum. It is optimistic for an estimator that must also identify the underlying template. The [experiment](wave_support.py) checks this inequality for Slack and Even, with both signs evaluated. Source-trained weights and thresholds stay frozen. The lookup decoder has privileged knowledge of this constructed class and is a feasibility witness only.


## Results on the constructed distribution

Each entry averages eight seeds. The two values are limited-time / fixed-update checkpoints on the original training path. No optimization used these templates. These follow-ups are explanatory comparisons without a hypothesis-testing claim.

| Gap | Aligned pilot, Slack hit rate | Independent marker hit rate | Normalized error after forcing the right purchase, Gradient | Sign-dependent response amplitude |
|---|---:|---:|---:|---:|
| 4 | 20.83 / 23.13% | 20.00 / 19.96% | 0.996409 / 0.996410 | 1.327 / 1.327% |
| 8 | 18.75 / 18.13% | 20.00 / 20.00% | 0.999930 / 0.999930 | 0.0270 / 0.0271% |
| 14 | 20.42 / 19.58% | 20.00 / 20.00% | 1.000112 / 1.000112 | 0.0419 / 0.0419% |

**Acquisition.** At distance 14 the aligned, blank and shuffled pilots all give Gradient with Slack essentially unit error. The optimistic lower bound based solely on misses is 0.7803 / 0.8025 with aligned cues. The hit rates near 20% do not support reliable detection of the useful action. This is a finite, balanced test. The gap from the lookup solution does not isolate statistical learning from ignorance of the constructed prior. [All queries](report/gradient/waves/results.csv) · [Per-seed data](report/gradient/waves/seeds.csv).

**Decoding.** A second test [solves for the action](wave_decode.py) from the pilot with the known dictionary. It checks that a decoder with the same dictionary can then recover the exact response for both signs, using only the selected measurements. Give every frozen reader the identical resulting packet, without that dictionary. Under this intervention, all 12 readers' spatial errors at gap 14 are between 0.9996 and 1.0002. For predictions $v_+$ and $v_-$ in a pair, center both outputs and compute $h=(v_+-v_-)/2$. Amplitude is $\sum\|h\|/\sum\|y\|$. This isolates sensitivity to the revealing measurements, since the sign reversal fixes the pilot, background and action. For Gradient even the signed component has normalized error 1.000112 and amplitude only about 0.000419. Supplying the correct action cannot fix a representation that ignores most of the newly visible signal. The near-unit errors for the other readers make this a challenge shared with several baselines. [All readers](report/gradient/waves/summary.csv) · [Per-seed decoding](report/gradient/waves/costs.csv).

**Interpretation.** There are at least three distinct failure modes under one fixed measurement budget. Some signed responses are observationally indistinguishable. Some are resolvable but the pilot rule fails to choose the revealing observation. Even a reader with the right purchase can ignore it. No claim about the prevalence of these cases in Maze follows from these deterministic controls. A future model should be tested on withheld variations in phase, pulse width, speed and background, with noise and deliberately misleading cues. A lookup table tailored to the constructed class cannot serve as a natural-data baseline.
