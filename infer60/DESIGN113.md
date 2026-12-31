# H113 · Full-history comparison on the H111 training stream

[Estimator definitions](control113.py) · [Source paths](train113.py) · [Source-only selection](choose113.py) · [Checks](check113.py) · [Mechanism](RECOVERY111.md)

The spatial controls are adaptations to a sparse measurement task. They share the [same preprocessor](basis91.py), dense observation geometry, six non-neural proposals, training and source validation rows, batch size, loss, pseudorandom index draws, optimizer and checkpoint budget with H111. Each historical window contains two normalized spatial features at 97 sites plus 9 lagged readings. A separate packet representation retains the sparse contrasts, scale summaries, pilot changes and candidate responses. Both paths discard absolute offsets and some absolute scale information. None uses the absolute query step, the study identifier, or the label of another request.

The history adapter processes all 20 windows. A position embedding, learned similarity, and uniform mean provide query context. The main readout also includes a learned correction of the six proposal weights using errors at the measured centers. All methods predict contrasts of the hidden response. This independent adapter and the H111 adapter differ. Only the interventions in H111 hold the detailed architecture fixed.

| Implementation | What is varied | Parameters |
|---|---|---:|
| Fourier113 | Three spatial Fourier layers with an explicit nonuniform transform on 33 sensors and 16 unobserved coordinates. Include the DC mode and the 24 pairs through spatial order three. Real and imaginary weights combine learned channels. The graph also has local paths. | 238,113 |
| Graph113 | Four graph blocks with a residual network on messages from four scales of radial coordinate kernels. Include the pilot mask and exact coordinates. | 276,777 |
| Branch113 | A separable branch function of the packet and historical context paired with a learned coordinate trunk. | 266,792 |
| Perceiver113 | Read spatial and historical tokens through eight latents. Mix them by self-attention and decode on the 16 output tokens. | 282,281 |
| Recurrent113 | Update a GRU-style state across the five exterior windows using all four corners together. | 336,920 |
| Ridge113 | Learn a kernel map to the proxy residuals with seven steps of regularized conjugate gradients plus a direct query residual. | 227,065 |

These comparisons use task-specific coding of the sensors and of the candidate estimates at the unknown cells. Candidate values are predictions, with an explicit mask to separate them from readings. Equal objective and optimizer allowances leave differences in capacity and throughput. The original dense forecasting benchmarks of the respective papers have different inputs. Their published scores are not used. To assess an algorithmic gain, keep the most competitive external and historical methods, the H111 lag controls and the H106 paired propagation routes.

## Checks and reproducibility

[Tests](check113.py) on the training workspace verified the DC multiplier and conjugate-mode convention by a second, complex-valued transform, maximum absolute difference $4.69\times10^{-8}$ or less. All 14 scalar checks passed. At initialization all six networks gave finite gradients through each of the 20 historical inputs. Changing measurements outside the contemporaneous sensor list changed all six outputs. Neither check establishes that an optimized decoder makes useful use of history.

In the cluster working directory with the source caches and the two packages on PYTHONPATH, run `bash SCRIPT/launch111.sh node NODE now` and `bash SCRIPT/launch113.sh node NODE after` on each four-card host, with NODE 0 or 1 and SCRIPT the path to infer60. The second launch waits for the corresponding first fit to finish. Each arm has eight training replicates and three rates. Select a common rate per arm under 162 seconds per path and separately at 24,576 updates. An additional earlier check can select from five fixed update counts. Setup of the model and optimizer counts within the time allowance. Data conversion and validation are separate. The full paths produce both endpoints. Report actual elapsed time per validation, peak memory and per-path cost, without multiplying the allocation by the number of stored checkpoints.
