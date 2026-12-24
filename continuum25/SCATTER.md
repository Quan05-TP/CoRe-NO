# Held-out scattering transfer

Prospective auxiliary test prior to any H25 forecast. Keep the signed
center change, 16+59 measurement policy, full reference set and both
budgets of [the external reserve](RESERVE.md) unchanged. Include
two additional families from [The Well](https://arxiv.org/abs/2412.00568),
Polymathic AI, CC BY 4.0, from the published train partition.

* [Discontinuous](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_discontinuous)
  chunk 10 at revision 1103c80a2975647674a07e08bcf5be0fe4c71ea1.
* [Inclusions](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_inclusions)
  chunk 26 at revision c17cd1d16fd351594ccea628e575650b404c4a91.

Use all 100 indices from each file, in both cases outside our earlier
trajectory lists. Existing studies have used other files of these
families. Check trajectory exclusions, initial field hashes and clocks.
Keep the two panels separate and state if the initial fields recur.
Predict the pressure increment at times 52 minus 51 using pressure
only at indices 38–50. Ignore velocity and material fields. Project
the 256 by 256 lattice by disjoint cell-center bins before masking.
Use one query per trajectory. Retain all errors and ties. Do not
supply a center pixel to any reader, including at past indices.

This is a transfer test from the non-scattering training generators
to a different physical specification and solver. It cannot demonstrate
transfer to an arbitrary medium, nor generalization to an unseen PDE
solely from the fact that the file differs. The archive, native size,
sampling interval and medium are not inputs. No re-optimization,
calibration or changes to the original decision on account of this
auxiliary panel. Disclose all data failures.
