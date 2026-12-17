# Reconstructing response fields with a permanent spatial gap

The development data loader accepts only training and validation files. Post-freeze replay uses separate, explicit scoring modules. See [the complete comparison](RESULTS.md) and [mechanism assumptions](MECHANISMS.md). The official Atlas test protocol, previously chosen training budgets, and score receipts remain separate. A task label selects a data adapter. The predictive modules only receive tensors.

## Evidence and protocol

Each row uses one independent object per group, at most 512 training objects and 96 validation objects, one window per trajectory, no target sensors. Up to 256 external tokens and 256 reference labels are retained by geometry-only coverage. On HX and LDC the reference support stays at the same 40 or 42 peripheral sites across objects. The previously inspected development centers have 627 or 841 queries. The other real-data tasks use Atlas validation queries and have different support geometries. Some have no permanent central hole. In particular this pilot cannot establish full-domain scores or cross-system zero-shot generalization.

Coated and Pulse are controlled elliptic and wave examples, not community benchmarks. The synthetic generator exposes material geometry and boundary traces. Its separate holdout function must not be called until the comparison, weights and analysis plan are locked. Report ID, geometry shift, frequency shift and joint shift separately. New generator results cannot replace a missing public benchmark.

Set NEXTOP_CENTER_ROOT to the data root containing HXN/val.npz and LDN/val.npz. Run these commands from the repository root. DATA denotes the compiled Atlas directory. Use a fresh output directory.

```sh
python -B -m unittest nextop.test_data nextop.test_response nextop.test_kernel nextop.test_synthetic nextop.test_audit
python -B -m nextop.runner --root "$DATA" --out "$OUT" --seeds 13 29 47 --save-weights
```

For a Linux cluster with shared storage, launch exactly eight processes with disjoint slots 0 through 7, one per dedicated GPU. The static partition prevents duplicate fitting even with host-local locks. Each process needs a unique slot and exactly one visible device. Use identical settings and source files across hosts.

```sh
CUDA_VISIBLE_DEVICES="$DEVICE" python -B -m nextop.queue --root "$DATA" --out "$OUT" --slot "$SLOT" --save-weights
python -B -m nextop.audit --run "$OUT" --out "$REPORT" --tasks HX LDC PO CY EL AR Coated Pulse Transport Darcy Lake --controls Free Direct InSample Base Kernel DeepONet FNO GINO GlobalGaussian Transolver --seeds 13 29 47
```

To repeat the full 705-fit design on the current checkout, use the following command once per device. Export the same absolute DATA, NEXTOP_CENTER_ROOT and fresh OUT on each host. The source tree must remain unchanged. Prepare the public, Lake and twins views using the [Atlas protocol](../atlas/README.md). Lake requires private data. Keep test access restricted to the evaluation stage. Use a dedicated output folder outside the repository. The wrapper invokes both training and scoring and requires access to both at their respective stages.

```sh
CUDA_VISIBLE_DEVICES="$DEVICE" SLOT="$SLOT" bash nextop/reproduce.sh
```

The consolidated launcher implements the stage commands used on the cluster. It uses the current checkout throughout. The original execution had three versioned source trees, separate launchers and explicit digest checks. Save the produced digests independently. For an independent public comparison, use previously unseen objects. Replaying the existing splits remains retrospective.

The default pilot has 363 fits. Wall time starts before model construction and includes analytic solves and training-feature preparation. Data materialization and final inference are separate. Timed methods check the synchronized clock in blocks of four updates, so use the actual elapsed seconds. The 200-update snapshot shares initial step sizes and object indices, but may be absent for slower models. Compare analytic methods at their measured cost. Neither wall time nor update count equates FLOPs or inference cost. All seeds use one panel, so the three deterministic kernel repeats do not add independent statistical evidence.

## A conditional robustness result

For each output channel let the reference dictionary have weighted design A and labels b, both premultiplied by square roots of the normalized quadrature weights. Write H = AᵀA + λI and θ̂ = H⁻¹Aᵀb. For a feature column φ, define p = √(λ φᵀH⁻¹φ). Let s be the 90th percentile of p on training sites with a floor of 0.001. Consider coefficient vectors satisfying

    (θ − θ̂)ᵀH(θ − θ̂) ≤ λ/s².

For each scalar prediction, the attainable discrepancy from the fitted value is exactly [−a,a], where a = p/s. The upper bound follows by Cauchy–Schwarz in the H metric, and nonzero φ attains both endpoints along ±H⁻¹φ after normalization. A scalar neural shift c thus increases worst-case squared discrepancy by 2a|c| + c². An increase budget ε admits exactly

    |c| ≤ ε / (√(a²+ε) + a).

Response uses the smooth tanh map into this interval with ε = 1 in standardized coordinates. Training residuals come from four spatial sectors removed in turn across all objects. For a single occupied sector use object folds instead. InSample uses ordinary in-sample residuals. Free removes the interval. Direct uses the same features without the residual skip. Base returns the ridge reference alone. Kernel separately calibrates a 12 by 5 family of driver and spatial kernels with leave-one-object-out and spatial block predictions.

The ellipsoid describes dictionary uncertainty under a chosen tolerance. It does not contain an arbitrary true PDE solution by construction. The result bounds worst-case deterioration relative to the reference in this set and offers no guarantee of improving actual risk. A smooth field supported wholly inside an unobserved region can give identically zero exterior evidence if its source is unknown. Additional priors or measurements are essential. A plain bounded residual, linear recovery or use of sparse observations alone should not be claimed as a new class of operators.

## Independent center comparison

The 16-reference companion study in fieldcv uses a different sample budget. The geometry-aware estimator assumes complete target coordinate clouds. Its modes include reflection, local square harmonics, an inferred amplitude minimum, and a velocity-dependent pressure term. The dual controls share this prior and change how driver responses are fitted. They test whether any gain survives granting a competing kernel regression the same information and priors. All arms must be disclosed, including redundant controls and negative effects.
