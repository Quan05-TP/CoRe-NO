# Input isolation amendment before the 704 fits

A development-stage audit (tune bundle `a98c4a6152`) rejected several
long runs before writing any checkpoint. The test compared a strided
matrix with a contiguous reordered matrix using the training TF32
settings. It changed two variables at once. Those records must be
recreated from the same schedule, even if they failed for numerical
reasons. Preserve successful checkpoints by digest. Retain the original
and canonical development metrics. Keep the original logs.

For both clocks of the new study, serialize both checkpoints before
the acceptance checks, and write a completion receipt only after both
pass. The objective, fit procedure, candidate list, seeds, timing,
limits and data are unchanged. Run all of the following outside the
measured training trajectory, before any test prediction.

1. Reproduce mixed strides and contiguous-only row reversal in the
   training precision and measure a layout-only change. Record max
   discrepancy and count exceeding the old development threshold for
   the field and first six scores. These are diagnostics.
2. Use contiguous inputs and turn off TF32 for validation and future
   forecasts. Check reversal and substitution of **every other row**
   for all fields, auxiliary heads and latent readouts at absolute
   tolerance 0.0003 and relative 0.0005. Record singleton and
   mixed-stride discrepancies separately.
3. Repeat the two checks and enforce singleton equivalence in FP64
   at absolute and relative tolerance 2e-8. The development-only
   Evolution.Readout hard-codes FP32 casts. Apply the same layers
   without the casts and cross-check this implementation in FP32.
4. Serialize failures to the logs. Never replace individual failed
   fits by other seeds. If an invariant fails, investigate before use.
   Never infer isolated predictions just from a permutation test.

On each GPU a per-device lock serializes development, recovery and
formal training. The recovery driver also briefly probes untrained
networks on two cards during development. All such probes finish
before the corresponding formal measurement.
