# Disentangling signed propagation failures

This is a secondary decomposition, specified before the first H21
result is opened. It uses ground truth to analyze a frozen prediction.
It is **never** a competing predictor or an amendment to [the
contest](FAMILIES.md). Read the nominal risks and all registered
mechanism checks alongside it. A new field decoder is ineligible if
only its endpoint was saved. Its risk still counts in the competition.

## What failed along the propagation path?

Use the primary pilot design, the selected time-budget checkpoint and
the first (point) field of each saved decoder. Take the last four
consecutive signed increments. On each oriented inward line of the
eight registered rays, compare the outermost missing cell to each of
depths 2 through 5. Analyze both the raw increments and the residuals
after subtracting each frame's 10 by 10 missing-area mean. For the
thermal question also compare **nonoverlapping** mean histories.
Use the outer 10-minus-8 annulus as anchor and the central 4 by 4 patch
as destination. Repeat with 8-minus-6 and 6-minus-4 as the anchors.
Using disjoint sets precludes a shared-pixel explanation. It does not
resolve the causal direction of a statistical association.

Apply the orthonormal real Fourier transform to each history of four
increments. Report the interior complex frequency alone and the entire
Parseval-weighted spectrum. The interior coefficient represents a
quarter-cycle per sample, not a physical frequency in Hz. The full
spectrum includes a real offset and a real alternating component.
For the destination coefficient write

    v = |v| a b,     a = u / |u|,     b = (v / |v|) conj(a).

Here u is the simultaneous coefficient at the anchor. Both u and v are
inside the hole. The anchor is the model's own forecast, not an extra
observation. The signed field requires three correct quantities. A
global phase rotation cancels in b. In particular, perfectly predicting
b and the destination amplitude can still reverse every signed response.

Use the squared distance of the predicted v from the observed v, summing
over frequencies, rays and samples. Measure its reduction if any subset
of amplitude, anchor phase and relative phase were supplied by an oracle.
Average the marginal effect of each replacement over the six possible
orders (the three-player Shapley formula). These three terms sum to the
original error on eligible entries. Contributions may be negative when
two errors cancel. A coefficient is eligible only if all four complex
values are nonzero. Assign all error of the other entries to an explicit
unresolved term. Normalize by total true destination energy and give the
fraction of true energy eligible, as well as the original signed skill
relative to zero. Do not average angles linearly. Measure relative phase
alignment by the true destination power weighted cosine of the relative
phase error on eligible entries. Also give the analogous absolute-phase
cosine, unnormalized power ratio, and the signed skill for replacing
each factor alone. Very small predicted amplitudes can have unreliable
angles, so pair any angular interpretation with these energy quantities.

Report each seed and panel separately. Compare the nearest and deepest
targets and adjacent versus nonadjacent scales. No threshold, post-hoc
rescaling, sample exclusion from the full risk, or architecture
selection is allowed. The diagnostic can reveal where predicted fields
disagree with recorded data. It cannot establish that the missing
factor could have been observed or learned, that changing one hidden
feature would have the same effect in a retrained model, or that the
sampled region is a causal propagation path. This energy decomposition
is not additive in the official **mean of per-query RMSE** score.
