# H68. New exterior-record tests

This acquisition plan is written after H66, during H67 source fits. No H67 target score has been opened. The studies have different units and histories. H68 is additional evidence. None of its records belongs in the H67 tests. The source articles establish the data provenance. The derived observation tasks are ours.

## Archives and isolation

All downloads and computation are in the shared experiment directory on the cluster. [Source code, LFS hashes and Zenodo checksums](vault68.py). Stop on an invalid signature or a shape mismatch. Keep all cases regardless of amplitude or failure of the model. File access and schema verification may precede the acquisition plan. Archive acquisition confers no eligibility to read a response or adapt a reader.

1. [Eirik Fagerbakke, Zakharov–Kuznetsov equation](https://huggingface.co/datasets/eirikfagerbakke/zk/tree/42d7551159b0a2f74d1f03d171c14619c0260cec). MIT. Use the entire 150-trajectory test parquet with 32 snapshots on a 128 × 128 grid. Keep each complete trajectory together. Simulations of interacting dispersive structures do not establish performance on a plasma measurement.
2. [FluidVerse, shock-induced air bubble collapse in water](https://huggingface.co/datasets/FluidVerse/2D_SABW_OOOO/tree/58a0448714584e561d25baa2715fe5fadc483e92). CC BY 4.0. Use every case in the 256 × 256 test file with extrapolated shock Mach numbers 1.1 and 2.3, bubble counts one through five, and open boundary conditions. Use the pressure channel with 101 frames. No inlet speed or bubble geometry is given to the estimator. Group by complete trajectory, plus sensitivity to Mach number as far as the metadata allow.
3. [Stefanski, Laiu, Norman, Gounley and Zhang, liquid-metal MHD lid-driven cavity](https://doi.org/10.5281/zenodo.19857524). CC BY 4.0. All 30 combinations of ten external magnetic fields and three magnetic Reynolds numbers. Take induced magnetic field component 0 (channel index 2), never the velocity or imposed field. Keep entire configurations together, and treat configurations with common imposed field as clusters in a sensitivity analysis. These are numerical parameter sweeps, not independent random draws from every possible configuration.

If a public archive is unreachable, leave its reserved row explicitly unavailable. Acquisition is independent of results. Do not substitute a different split or determine eligibility based on typical signal. Check first-frame and whole-trajectory hashes. Shared initial conditions are possible in a deterministic sweep and must be reported.

## Spatial and temporal plan

Use the original six uncompressed packet layouts at gap 14. Use the same query price and the same centered signed last-step loss and full guard as H67. Keep gap 4 as secondary. A hole remains entirely unobserved even at earlier times. Charge each historical union and every query separately. Never share observations across isolated holes.

| Panel | Center positions on array axes | Spacing in original frames | Frame indices for query endpoints |
|---|---|---:|---|
| Dispersive | {60,68} × {40,64,88} | 1 | 24,26,28,30 |
| Shock | {96,128,160} × {96,128,160} | 1 | 48,52,…,100 |
| Cavity | {60,68} × {40,64,88} | 8 | 256,320,…,1984 |

Use only four disjoint five-frame history windows, endpoints 4,9,14,19 in units of the chosen spacing from index zero. At each time use the eight exterior translations of H67 along the first axis. The most recent calibration endpoint precedes even the earliest measurement of the first query. The union of all translated layouts plus the 4 × 4 external response measurements is priced in the ledger. The central measuring device, source command and internal response cannot be used by a learner. The history is an adaptation set distinct from the masked query task. The present study does not make a 75-reading claim for a model trained on this additional information.

Freeze the inference rules separately before releasing any pilot, support example or optional observation. Keep the ordering of purchases, potential predictions and labels. The study is a zero-target-interior test. Repeated physics themes such as wave motion, shock and magnetic transport have appeared in development on other archives.
