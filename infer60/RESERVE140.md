# H140 · New measurement reserve after the failed H132 test

[Eligibility](fetch139.py) · [Pinned downloads](fetch140.py) · [Extraction](prepare140.py) · [Previous result](RUN133.md)

The purpose is a smaller prospective replication after the H132 failure. These are **three groups** with four reporting panels. They do not supply four independent physical systems and there is no new claim about waves or thermal convection. All retrieval and numerical processing was on the cluster. No measurement or target array is exported. The new studies have not been used for fitting or development at the time of reservation. Only release documentation, storage structure, checksums, finite-value checks, inventory and overlap diagnostics have been inspected.

| Group | Panel | Release | Field | Records | Requests per record |
|---|---|---|---|---:|---:|
| Cylinder wake | Wake | [PyFR cylinder holdout](https://huggingface.co/datasets/empirischtech/pyfr-cylinder-kh/tree/ab57aa97e68fcaa65c70b3dc84ed4d70a69632ec/cylinder/holdout) | transverse velocity | 30 | 2 |
| Double shear layer | Layer | [PyFR KH holdout](https://huggingface.co/datasets/empirischtech/pyfr-cylinder-kh/tree/ab57aa97e68fcaa65c70b3dc84ed4d70a69632ec/kh/holdout) | transverse velocity | 10 | 10 |
| Vorticity | Vort | [test.h5](https://huggingface.co/datasets/sogeeking/vorticity/tree/8a20d9840fc7b53a70a84e0add8881b70ec578ec) | states channel 0 | 1,200 | 1 |
| Vorticity | Ood | [val.h5](https://huggingface.co/datasets/sogeeking/vorticity_ood/tree/81b5a69c018ea992be924e3b7d36cf7fb3b31e22) | states channel 0 | 120 | 1 |

The [PyFR description](https://huggingface.co/datasets/empirischtech/pyfr-cylinder-kh) gives higher-Re and higher-Mach holdout regimes, interpolated to a Cartesian grid by the publisher. There is no access to the geometry mask, other channels, times, case parameters or normalized statistics in our models. The two PyFR regimes use the same solver. File ordinals 0–9 occur in both collections and are local case labels. They do not denote shared realizations. Ood is the name of a repository partition. The HDF group in its validation file is called train. Neither its distribution shift nor an official benchmark score should be inferred from its name. Test and validation files have distinct seed sets. The two vorticity studies are counted jointly. Prior tests on wake-like flows, shear layers and related vorticity processes preclude claims of entirely new equations. The additional Driven candidate has a pair of arrays of shape 279 × 1024 × 1024 with no documented independent trajectory axis in that file. It is excluded at eligibility review.

## Observations

Apply the [H110 addresses](RESERVE110.md), the same gaps 14 and 4, central 4 × 4 patch and Dense array, all 4,060 historical values and 75 current values. No interpolated readings are created. Five windows end at frames 3, 8, 13, 18, 23 on each of four exterior neighborhoods. Use queries at frames 28, 36, … while available through frame 100. All 1,360 histories contribute 1,480 requests at each gap. Only the inputs from a single recording at a single request can be used. Compare spatially centered increments by unsquared RMS sums. Retain all rows including any with zero change.

No exact initial-field or instrument duplicate occurs within these panels or between Wake and Layer or between Vort and Ood. This check does not imply that related flow solvers or parameter families are independent. All remote inputs were matched with the pinned LFS SHA-256 metadata before the measurement and answer files were separated. The locked instrument inventory digest is `3170c95efc15785bf5ede6893b594f604dabbf486dd1def49e361f399ef7fcf7`. A separate protocol and forecast seal are required before accessing target scores.
