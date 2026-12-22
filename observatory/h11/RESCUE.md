# Can five different stations expose the invisible waves?

**Yes for a particular distribution of ambiguity, with a measurable cost on clean waves.**
The construction in [STRESS.md](STRESS.md) defeats all six H11 layouts,
including any policy that chooses among them from the common pilot. We
retain the same 10 pilot sites and allow five additional sites from the
290 other exterior locations. All stations return the same five archived
frames. Each estimator sees 75 scalar readings. Different layouts see
different values. This is a synthetic observation-design experiment with
known wave speed and a deliberately specified class of missing modes.
It has no bearing on the locked H11 score.

## Procedure

Run `python -B -m observatory.h11.rescue` and
`python -B -m unittest observatory.h11.test_rescue` from the checkout.
No external data or weights are needed.

1. Construct a factor F for the joint second moment of five-frame
   exterior readings and the 16 signed changes in the center. Base uses
   1,024 cosines from the nominal wave law (seed 23016) with columns
   scaled by √(2/1024). Joint augments F with 64 columns divided by 8.
   These columns are the first four singular directions of the center
   change map restricted to the old menu's null space, each with center
   RMS 0.6, from each of 16 independent 512-wave dictionaries
   (seeds 23000–23015). The old menu defines **constraints** for this
   prior. No readings from its 39 sites are provided free of charge.
2. Condition the second moment on the pilot. For each remaining site
   let V be the conditional covariance of its five readings including
   independent noise variance 0.05², and C their cross covariance
   with the 16 changes. Choose the site maximizing tr(CᵀV⁻¹C) and
   condition again, five times. This is the exact one-step decrease
   of squared error for the best linear predictor under these moments.
   The five-step search is greedy. Layouts are fixed before testing.
   Base adds (15,9), (9,16), (4,8), (15,12), (9,4).
   Joint adds (9,16), (15,12), (16,12), (3,7), (3,10).
   Geometry completes the original farthest layout. Random samples
   128 uniform five-site subsets without replacement within each
   subset (seed 23017).
3. Use the **same Joint prior for every reader**. With X and D the
   observed and target rows of that factor, each predicts
   DXᵀ(XXᵀ + σ²I)⁻¹z from one reading vector z. Only the chosen rows
   change. The noise level σ is known. Offline design costs differ.
4. Evaluate 192 independent eight-mode backgrounds (seed 23018)
   crossed with both signs of 32 previously unseen leading hidden
   directions (seeds 24000–24031). The prior anticipates the mechanism
   creating these directions. It never sees the test dictionaries,
   signs or backgrounds at design time. With L the linear reader, the
   pooled mean squared error on twins is exactly the sum of clean
   background MSE including σ²‖L‖²_F/16 and the noiseless MSE of L on
   the hidden perturbation alone. Averaging over signs cancels the
   cross term. Independent zero-mean measurement noise is integrated
   analytically. Neither paired observations nor a clean reference
   are inputs to the reader.

## Results

The gap is the average RMS half-separation at the five new stations,
before noise. Other columns are pooled RMSE, with Random averaged over
layouts after taking each square root. The hidden column measures the
perturbation contribution. It excludes background and noise error.

|σ|Layout|Gap|Clean|Hidden|Twins|
|---:|---|---:|---:|---:|---:|
|0|Geometry|0|0.61037|0.60000|0.85589|
|0|Random|0.18828|0.66504|0.49751|0.83154|
|0|Base|0.14570|0.59777|0.44322|0.74416|
|0|Joint|0.27307|0.62330|0.32378|0.70238|
|0.05|Geometry|0|0.61921|0.60000|0.86222|
|0.05|Random|0.18828|0.65825|0.51093|0.83412|
|0.05|Base|0.14570|0.61591|0.47190|0.77591|
|0.05|Joint|0.27307|0.63725|0.35212|0.72806|
|0.2|Geometry|0|0.63239|0.60000|0.87173|
|0.2|Random|0.18828|0.66164|0.53623|0.85217|
|0.2|Base|0.14570|0.64276|0.52402|0.82930|
|0.2|Joint|0.27307|0.66992|0.41693|0.78907|

At σ = 0.05 the 10th and 90th percentiles of Random twin RMSE are
0.80734 and 0.86122. On the original seed 379 alone Joint reaches
0.73976 versus Base 0.79410. For these fixed readers and the 32 test
directions, Joint's extra clean MSE outweighs its hidden-mode benefit
when fewer than approximately 27.1% of examples carry such a perturbation.
This follows by equating clean MSE plus prevalence times hidden MSE.
Real prevalence is unknown. No field deployment threshold follows.

**Counterexample after redesign.** Extend the original 39-site constraint
with the five Joint sites and construct a new leading hidden wave
(seed 25000). Its Joint gap vanishes and its center RMS remains 0.6.
At σ = 0.05, Joint twin RMSE rises to 0.87526 versus Base 0.86041.
Expanding the menu can address a predictable family of blind directions.
Finite sampling still leaves exact ambiguities for this wave class.
