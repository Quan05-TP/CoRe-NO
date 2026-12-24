# Locked shared inverse computation

This is a component lock before releasing any observations to an
estimator. The [archive contract](ARCHIVES.md) also applies. No new
response is available for design or training. The two prior local
trials have their own locks. Do not use their results to choose H24
models. The training and scoring contract for readers of this common
bank will follow before linking a reader to this archive.

## Input and common work

Use the two original arrays and the pilot policies with and without
absolute level information. All four policies are reported separately.
The primary policy uses absolute levels. A fixed array still has to
pay for the first sixteen. The [policy](allocation.py) is fitted solely
on the simulated fit split of four physical families. The other 59
unique measurements are inaccessible at decision time. Producing the
two potential outcomes pays for two 75-reading experiments. Never
combine them in a prediction.

[Code](front.py) uses no true label. Evaluate each array on its own.
The entire cost of the policy, prior and inverse passes is shared
equally, with the full cost charged to **each** method having access
to the bank. Record raw process times, including cold preparation of
operators. Record training simulations and development separately.
The cost of executing a mixed policy in isolation can differ from
constructing both arrays in advance.

1. With 75 observations, use the same profile and covariance scores
   to detect a high-confidence buoyancy trace, as specified by
   [plan](allocation.py). The score depends on units and origin.
   Thermal claims must be tested on the actual external data.
2. For the rest, attempt the [homogeneous wave inversion](chart.py)
   with clock search, source repairs, and [local linear response](sensitivity.py).
   Accept if the squared exterior residual fraction is below .003, or
   below .085 with at least 1.5 more log-score units in the excitation
   profile than either heterogeneous medium.
3. Run the [six-start heterogeneous inverse](paths.py) on every other
   sample. Reconstruct all four hidden increments and the fitted
   traces. Do not drop bad fits.

A 16-case smoke test per array exercised all branches. On a separate
64-case heterogeneous simulation batch, minimum residual fractions
under the mismatched homogeneous model were .1762 and .0347,
respectively. Profile evidence is needed even with apparently good
fits. These are screening observations. A hit in a library containing
the correct law does not establish discovery of unknown equations.

## Reproduction

~~~sh
python -Bm unittest transfer24.test_instruments
python -Bm transfer24.cohort OUT WORK
for mode in Twelve Thermal1Now
do
    python -Bm transfer24.front OUT "$mode" BLIND_JSON_SHA256
done
~~~

Use one thread per linear algebra library. Batch boundaries are for
memory and restarting. Decisions have no cross-example statistics.
The two pilots must match across the two runs. Keep the manifests
with input hashes, processing times, and output digests as a separate
receipt. The curator uses only the prediction files after their lock.
