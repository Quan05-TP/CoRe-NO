# Source variation with the same training and observation budgets

[H47](../aperture47/RESERVE.md) is a development result here. On the
released four rooms, the overall magnitude of Concord's reconstruction
relative to the truth is about 19% versus 3.5% for the conservative
analytic control. The empirical pooled least-squares gain on Concord
is 0.38. On the porous boundary it is 0.86 and the mean spatial
component of the change has pooled cosine 0.766 against 0.798 for
the H47 DeepONet adaptation. These are post hoc diagnostics. The
corrective multiplier is never computed from held labels at deployment.

The difficulty is to avoid extrapolating a high-confidence change
from a short correlation length, without suppressing the response
to a coherent change in another system. A single extra scalar
coefficient cannot repair a missing direction. Neither H48 scores
nor H47 results for the newly prepared A simulations were available
when this source and these new controls were created. All H47 and
H48 panels will be considered exploratory for H49.

Use the same Cross geometry and identical queries, including every
window of all seven archives. Keep three frames, 25 sites and one
signed response at 16 target cells inside a 10 by 10 exclusion zone.
Use no true metadata, target labels, related queries, coordinates in
physical units, or task identifiers during inference. The source
bank is 215,040 records. Keep 7 of 14 replicates per block from the
[H47 simulator family](../aperture47/signals.py) with independent
seeds. Replace the other half with the [new simulation code](signals.py).
In the replacement half a cycle has ten environments followed by five
more from the first five distributions with independent random draws.
These include frequency-direction coupled waves, phase curvature,
localization, evolving filaments, slow backgrounds and renewal.
Parametric simulation is a training prior. It is not a high-fidelity
numerical solution of any one test system. Block IDs are implicit in
construction order only. No model receives a block ID.

All methods fit from scratch on the same records, permutation generator,
eight seeds, AdamW rule, nominal 135-second endpoint and 16,384-update
endpoint. Refit the previous seven practical learned references,
Concord, OddDeep, GroupDeep and Vector for 88 control fits. Include the
four regression methods, simple readers and analytic baselines again.
Compare each method with its own result before the source change.
Composition and finite-sample realization change jointly. These
comparisons cannot isolate data quantity or simulator family effects
from realization effects. The one-layout design holds readings fixed.
A different layout from another source is reported separately.

The source and reference manifest is
`40e37fd5d1dbd84ef47ee1bdd530530ea0fcddc81fb3f762bc542704f5b9386b`.
The dependency is [the H48 reducer](../orbit48/release.py) with
manifest `6be457463821ef7e91898a24c6fa2320e9b33d0d5040e7e13bcb06ebbb6a3b10` and its dependencies.
