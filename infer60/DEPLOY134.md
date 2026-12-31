# H134 · How much does one deployment cost?

[Measurement](latency134.py) · [All component timings](probes134/stages.csv) · [Per-reader sums](probes134/deployment.csv) · [Source ledger](probes130/source.csv) · [Fit costs](probes130/ledger.csv)

Eight A800 devices, one source replicate per device. Use only earlier source packets, one request in each independent history. All inputs start on the device, with the classical library and decision layer evaluated on a CPU thread. Wall timings use CUDA synchronization. Each component has one warmup, then five trials, except the free state fit with two trials. The numbers below are medians across slots in milliseconds. The estimate for a single adapted reader sums its own component medians on each slot and takes the median of that sum. Adding the individual column medians need not reproduce it. Peak allocated bytes are relative to the starting live allocation. The times can vary with node contention and batch size.

| Gap | Histories | AKR | H53 | Trace + J0 | History library | Free fit | Q130 Current | Q130 Fourier | Q130 Perceiver |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 14 | 1 | 1.12 | 3.03 | 2.95 | 146.68 | 3087 | 3648 | 3646 | 3645 |
| 14 | 4 | 1.25 | 2.69 | 3.47 | 160.16 | 10341 | 10954 | 10951 | 10950 |
| 4 | 1 | 1.11 | 2.83 | 3.01 | 137.97 | 3071 | 3605 | 3603 | 3602 |
| 4 | 4 | 1.31 | 2.82 | 3.61 | 153.18 | 10489 | 11164 | 11162 | 11162 |

The single-stage AKR, H53 and Trace routines take the current packet only. The Trace implementation returns two answers in the same timing. History library measures a joint replay of H53, AKR, Trace, TraceJ0 and Kriging including history variations. The four-history row is total batch wall time. Source training, provisioning, model loading, individual file I/O, serialization, the H106 comparison and extra frozen-law interventions are outside these deployment estimates. Q130 uses the shared classical estimates, exterior library, history adapter, free state fit, evidence construction, one readout and one decision policy. Some shared routines compute auxiliary candidates that a dedicated implementation could omit.

At matched training budgets the adapted controls bear a very similar cost to the proposed method. The same cannot be said of a cheap direct estimate. A small gain over a light method does not establish compute efficiency. Long-gap single-history inference is dominated by the shared fit of the initial state, propagation and elapsed time. Sharing across all compared readers in the benchmark makes the experiment cheaper but does not make the estimator cheaper to deploy.

Cluster archive SHA-256 `f9a647ae02f0acc6b5b4159820f7afa192a8d651b778842be3f6c4654c64c77f`. [Summary digests](probes134/manifest.json).
