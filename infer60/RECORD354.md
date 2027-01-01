# H354 · Can an adaptive correction protect the observed wave modes?

[Pre-data goals](RESERVE346.md) · [Input audit](RUN347.md) · [Forward and inverse](RUN350.md) · [First pilot](probes351/curves.csv) · [Cross-fitted bank](probes352/sealed.json) · [Directional pilot](probes353/curves.csv) · [Source](formal354.py)

## Decision made before final scoring

We started the formal training program with the choice rule below pending validation. We will take **Adaptive** with the local residual network as our single candidate at both budgets, independent of the H354 training outcome. No selection among the ten models on either test split. All H348–353 analyses used only training and development images with the exception of the separate pre-fit integrity checks. This task concerns one family with three known training media. Training includes labels from all three. Each medium has a fitted operator, and H354 receives the appropriate bank for the given medium. There is **no unseen-medium evidence here**. A later estimation task will separately address identifying an operator from one record.

**Motivation.** H351 held out 500 paired line sources. With 1,024 pilot updates, the range-preserving residual was best on both rough media (mean relative errors .02866 and .02875), but failed on the lens (.30835). Forcing the latent wave estimate identically cost .38995, .05802 and .05309, while releasing spatially uncertain coefficients using a sensitivity diagonal gave .22823, .02972 and .02970. A residual U-Net with the same inputs gave .24647, .04133 and .04141. A residual FNO gave .29068, .05265 and .05274. Raw pressure U-Net/FNO are additional, much less accurate adaptations, and are not the main baseline. With stronger features and 1,536 updates, H353 Soft reached .19742 on lens and Range reached .02574 and .02565 on the other media. These are single-seed development results with different training budgets from H354.

## How it works

Use the notation of [H350](RUN350.md). Let $p$ be the common box-constrained estimate (256 iterations, damping $10^{-8}$), $q$ a sparse estimate (64 updates, threshold .001, damping $10^{-10}$), $b=u-GRp$ with the first damping, and $d$ a network residual. The input consists of these two estimates, an estimate at $10^{-12}$ and a residual at $10^{-10}$, diagonal visibility, the regularized estimate, coordinates and the residuals at $10^{-6}$ and $10^{-8}$. Every estimator uses the same four folds and validation bank. The H352 cache stores image features as binary16 and the residuals before that quantization.

For each local $9\times9$ window in the 64² field let $N$ be the average squared disagreement $|R(p-q)|^2$ and $S$ the average $|Rp|^2$. Put $w=N/(N+0.025^2(S+0.01)+10^{-8})$ and $W=\operatorname{diag}(w)$. Before clipping to the image box we return
$$
p+(I-DR)d+D W [b+(I-G)Rd].
$$
The pool includes zeros only where they belong to the image, with boundary averages using their available support. Small disagreement discourages any change that alters the inferred latent image. In areas of disagreement, directions seen by the wave operator attract the predicted source to the readings, and poorly resolved directions rely on the learned image prior. When $W=I$, each residual direction receives attenuation $\lambda/(\sigma^2+\lambda)$ for retained singular values $\sigma$. When $W=0$, the learned correction is in the resize nullspace. The network is trained through the update.

**Limits.** This gate uses local sensitivity to two solver choices. It is not a calibrated confidence interval. Large disagreement can come from priors or model error. Local $W$ need not commute with $G$ and therefore generally mixes their modes. The exact mode attenuation applies to the special case above. In the general case the pre-clipping derivative in latent coordinates has spectral norm at most one because $\lVert W\rVert_2\le1$ and $\lVert I-G\rVert_2\le1$. This bound is for the postprocessing of a fixed residual and fixed gate. It does not prove stability of the entire observation-to-estimate function. Clipping, while nonexpansive in image norm, can move energy between subspaces. The resize-nullspace is a proven ambiguity for unrestricted images. Learning it from data is extrapolation from a source distribution.

An external Carbon High review via Antigravity suggested the range/null split, waveform refocusing and matched FNO comparison. Its conjectures about recovering medium speed, speed-invariant transfer and wall time are not evidence. The two-solver gate and tests here are independent implementations. No credentials, recordings, labels or source files were sent in these review prompts.

## Paired design

|Method|Role|
|---|---|
|Free|Residual network with no output constraint|
|Range|Only the resize-null component of the learned correction before clipping|
|Split|Spatial sensitivity diagonal applied to the correction|
|Soft|Full nonlocal update with $W=I$|
|Global|One disagreement weight per recording|
|Adaptive|Local disagreement plus directional update|
|UNet, FNO|Residual feature U-Net and Fourier operator|
|AdaptiveUNet, AdaptiveFNO|Same output rule with those two backbones|

Train on the same paired minibatches of 24 in the same order per seed. All 10 estimators see all 128×128 pressure values through the same signal processing pipeline. The output rules have access to the same fitted Green matrix. Sharing the preprocessing costs and charging them to each method makes the comparison meaningful. A direct raw U-Net or Fourier operator does not bear that cost, so those H351 controls remain pilots. Include the strongest long classical baseline and the best H348 clipped inverses in the final error table at their own costs.

Use seeds 391, 3619, 1765, 821, 6124, 3789, 3352, 4610. Use AdamW at .001, the mean log stabilized relative Euclidean loss, six validation reviews per budget and the lowest three-medium mean relative validation error. A single trajectory yields two selected checkpoints, one for 4,608 steps and one for 60 seconds with eight-step synchronized blocks. The time cap can be exceeded by the last block only. Report elapsed time, warm-up, validation and feature generation separately. These are equal-update and equal-training-time controls, not exact equality of total FLOPs. Select by each method's own development results within budget. Do not pair a validation score from one budget with a test prediction at another.

**Before evaluation.** Freeze all predictions and the source code for every split, including transfer, before opening the common test targets. Measure mean relative Euclidean error per source and sum of error norms divided by sum of target norms, with zero counts and handling explicitly reported. Break out the orthogonal range and resize-nullspace errors. Pair within each source ID across all three media, across methods, and within each seed. Resample source IDs and seeds independently with replacement for 10,000 draws, using the same samples across methods. Recompute the strongest competitor in each draw. Report seed counts and intervals both per medium and in the three-medium average. Treat digits as a separate shift. A claim of stable all-medium leadership requires improvement in every medium, both budgets and positive lower confidence limits against the strongest alternative. Report failures as well.
