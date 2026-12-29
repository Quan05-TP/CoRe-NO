# Supplemental grid and graph controls on the Census split

This supplement is separate from the [frozen primary comparison](CENSUS_METHOD.md). The protocol was written after acquisition training started, before unlocking any extra observations or computing test metrics. It does not change the registered ranking or gate. We test whether a generic spatial method, with the same data and training loop, can outperform the current proposal. Report all results, including failed fits.

## Common input

One packet of 75 values, the sampling geometry and native elapsed time, from exactly the same Reserve or Even purchase. Subtract the sample mean and divide by sample RMS. Use up to five times on the same 33 stations as SHRED, with binary validity channels and four normalized temporal differences. Normalize differences by their RMS on observed pairs only, with the same 0.002 floor as the other readers. The output is a 4 by 4 change in units of that RMS before restoring physical units. No task ID, answers, alternative purchases, interior anchors or target adaptation.

* **MaskedFNO** lifts observations and mask to a 36 by 36 grid, appends grid coordinates, time and magnitude information, and uses three learned Fourier convolutions with a pointwise branch. Predict a change directly at the 16 target pixels.
* **FilledFNO** uses the same layers and nearest-station continuation with a sparse position mask. Retain both a site mask and the offsets to the assigned station. The fill is computed from the geometry and the readings already purchased.
* **KernelGraph** uses learned functions of relative position and squared distance as channel-wise integral kernels. Two station updates are followed by a station-to-query transform and a pointwise residual head. Pool only measured vertices.
* **OddGraph** antisymmetrizes the same graph reader by averaging the predicted field at the original input and the negative prediction at the negated input. This tests whether a sign constraint is useful in a generic geometry-aware reader.

These are specified adaptations, not reproductions of optimized published implementations. Use the same 1,658,880 training cases, eight paired seeds, sampling prefix, single purchase per training case, optimizer, loss of the conventional readers, averaged weights, batch and A800 clocks as Census. Use 78 seconds and 16,384 updates. Time includes initialization and graph capture. Supplementary predictions are sealed separately using the already fixed order hashes. No new policy is trained. Primary test outcomes may be released while these additional models run. This comparison only supports conditional reader claims.

For each gap, both clocks, both acquisitions, and each panel, contrast Census with each reader and the best of the four reselected at panel level. Also report the best of the previous 45 and these four controls. Keep all eight seeds, denominator, clustering, family weights, 10,000 resamples and random seed from Census. These intervals are descriptive.
