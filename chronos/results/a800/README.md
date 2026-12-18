# Chronos replication on A800 hardware

All eight worker logs completed 48 distinct neural fits each. The 384 device
records identify NVIDIA A800 80GB PCIe GPUs. The logs do not identify
individual boards by UUID. The three layouts contain 480 forecast records
each, and the order study contains 96 including 32 shared reference records.
Each learned network used 512 updates.

At 25 sites over three frames, Transfer's mean gain against the strongest
same-layout external control was 0.289% across three systems. The paired
95% interval for the error ratio was 0.98431 to 1.01619. No system passed
the stability rule. Error on the central 6 by 6 region rose by 0.655%.
RBv is a separate probe excluded from the macro average.

The same method improved by 13.178% relative to a single frame at 75 sites.
These layouts match reading counts but change the observed information.
Transfer lowered error by 7.223% relative to repeating the latest frame.
Swapping the first two frames yielded a gain of just 0.045%
for the original order. These results agree with the local estimates to
three decimals and provide little evidence for order sensitivity.

The primary intervals use 10,000 paired draws and reselect controls per task.
The local and A800 runs share data, so replication here checks computation.
Run `python -m evolve.recheck ARCHIVE_DIRECTORY` from `research423` with
both returned archives. The script checks all 1,536 Chronos prediction and
score archives against their receipts and verifies the exported tables.
The paired tables are additional contrasts outside the original report
manifests. Their hashes are recorded in the replication receipt.
