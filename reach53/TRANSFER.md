# Transfer | Locked evaluation on four additional PDEGym archives

[Origin algorithm and comparisons](ORIGIN_METHOD.md) · [PDEGym](https://huggingface.co/collections/camlab-ethz/pdegym) · [Original experiments, Appendix B](https://arxiv.org/html/2405.19101v2) · [Source code for the original tasks](https://github.com/camlab-ethz/poseidon)

This protocol is specified after Path and before scoring Origin, with science code frozen at 48d4d90. The public metadata show four compatible arrays. No coefficient, control, architecture, sampling window, task weight, training length or threshold may change based on their field values. Use all 66 readers and the 53 deployable acquisition rules of Origin with their original weights. There is no fine tuning. Use the previously nominated Origin reader and Floor policy. One extra evaluation of transfer on completely separate source archives, never a replacement for a failed test. Our repository search found no previous use of these four exact archives. The governing equations and related phenomena are familiar in several cases.

## Fixed design

For each pinned archive, select the last 96 rows of solution_1.nc in increasing order. Each source is a single file. Use the scalar field for ACE and stored channel **zero** for all other arrays. Retain the stored order and raw numerical values. Read frame zero for overlap auditing and seven consecutive frames for extraction. All frame numbers and rows below are zero-based and local to the file. Each public archive credits the authors of Poseidon and is distributed under CC BY-NC 4.0. Only derived scores and provenance are published here.

| Short label | Public dynamics | Revision | Rows | Frames |
| --- | --- | --- | --- | --- |
| Phase | [Allen–Cahn](https://huggingface.co/datasets/camlab-ethz/ACE) | 15b60d539fa0723ece1389c817f7090fa708643e | 3654–3749 | 7–13 |
| Forced | [Forced Kolmogorov flow](https://huggingface.co/datasets/camlab-ethz/FNS-KF) | 0c38465ba9159c5146af5a0c5c054a3b524839e5 | 1571–1666 | 7–13 |
| Shock | [Richtmyer–Meshkov](https://huggingface.co/datasets/camlab-ethz/CE-RM) | e7b69d8dd998505b7a0226cf07888b45007b1f3b | 534–629 | 7–13 |
| Gravity | [Gravitational Rayleigh–Taylor](https://huggingface.co/datasets/camlab-ethz/GCE-RT) | e30f78603ce765ee0cede828ec6c7dea4fc0b274 | 534–629 | 2–8 |

Use native ticks equal to one on every task. There is no stored time coordinate dataset with physical values in these four file headers. Use the existing exterior layouts and three five-frame windows, centered on (32,32), (32,96), (96,32) and (96,96) at pitch 1, and on (64,64) at pitch 3. This gives 1,440 windows per task per distance. As before there are 27 pilot and 48 additional scalars, no interior anchors, identifiers, equation labels or other channels. Cluster all views per original row. Check initial frames, seven-frame blocks and source IDs against the same history and all subsequent cohorts. Record any repeats or degeneracies and do not select replacements. Any collision invalidates a clean transfer pass. If any required source fails after retries, report incompleteness.

Weight the three equation groups equally. Phase and Forced receive a third each. Shock and Gravity split the remaining third as two compressible Euler examples. Report each dataset and the equal four-task mean as well. Run the identical paired cluster analysis, 10,000 resamples, seed 29131271, with fixed task weights and paired seed resampling. Use the [Path gate](PATH_METHOD.md) on distance 14, with no changes to the three required tests and both clocks. Other distances and means are descriptive. Conditioning on four tasks and a single source file per task limits the interpretation. This custom inverse problem has no direct comparison to published full-state forward prediction scores.

Fix split and cost ledgers, acquisition orders, and all forecast digests in sequence before accessing respectively the pilot, additional values and outcomes. All phases are run by the same research group. An independent, external blinding service was not used.
