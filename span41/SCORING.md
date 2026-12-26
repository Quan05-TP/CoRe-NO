# H41 scoring artifacts before training completes

[Decision and primary](DECISION.md) · [Prediction receipt](receipt.py) · [Scorer](evaluate.py) · [Local audit](report.py)

The prediction package and protocol were fixed in commit 3032b65 before
external reports were released. The two literal identifiers in the
scorer now specify the prediction manifest and released observations.
No scoring or predictor logic changed. The paired GPU queues were
confirmed waiting behind the H38 forecasts on all eight devices.
The answer packet cannot be made by [courier](courier.py) until the
combined commitment passes its checks.

|Object|SHA-256|
|---|---|
|Released 15,480 × 75 array file|75d18e2f4260f53ee422fa44503e4fbb1dd4d49063611b0a7a0a0d55a235f1a2|
|Histories4175d18e2f42.zip|a1f6b58c97e438c36f99b027b72b367dbc59491cea9ce379f0858e8078736485|
|Ten local reference receipts|26ec1cd8630f48544dee490bb7c1d31891f0a7f64316f5ff4913cc42944c6e1d|
|Scoring source manifest|ad517f2a3f89e34e0b09055f600086b13450c85452ebdec673d8656c2203addb|
|Readout41ad517f2a3f.zip|5d43f0b040053fdeb60ff6a2a70efbe1eafe81b14eb6524d9e4ac34728af7a8a|

The 48 readers per seed share training data and an observation budget.
The independent room and thermal initialization counts are 36 and 24
respectively. Thermal initializations are clustered jointly across all
three control values. Comparisons under the training clock and fixed
updates come from one trajectory. Confidence intervals across these
panels share seeds and systems. The comparison against the best
analytical or neural implementation in the practical pool is separate
from the comparison against readers given the identical final projection.

To reproduce the order of checks, use `curation.approve` with the eight
shard receipts, publish the resulting digest and both commitment files,
then run `courier.targets`, `evaluate.run` and `report.run`. The returned
file has a separate checksum and includes the combined commitment,
input packet, target, program, code and observation identifiers.
The local audit recomputes the ten static reference errors directly
and tests the bootstrap inputs and paired decisions. Raw simulated
fields, provider archives, private connection information, and full
model checkpoints are excluded from Git.
