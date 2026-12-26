# Reproduce measured-field transfer

[Decision before release](https://github.com/Quan05-TP/CoRe-NO/commit/b452ffd)
· [Data source](RESERVE.md) · [H41](../span41/DECISION.md)

The raw-data side requires public access to the reserved Hugging Face
revision. Use locally stored simulation controls and model states
from H41. No answers are inputs to the prediction procedure. Work in
a fresh directory. Use Python with assertions enabled. Run from the
repository root and keep all data paths outside Git.

1. Download the release's dataset tree as a JSON dict with fields
   `id`, `sha`, `siblings` from the Hugging Face dataset API for the
   specified revision. Within each task, download the five small
   files in `protocol.FILES` to `protocol.meta(folder, task, file)`.
   Call `protocol.plan(folder, Path("trial42/schedule.json"))` to
   check the schedule. You may skip this step if using the checked
   schedule and the same revision's tree directly.
2. Call `remote.scan(tree, data/"meta")`, `curator.study(data)` and
   `curator.inspect(data, Path("trial42/records.json"))`. The 281
   shards require range requests. The 408 selected channel blocks
   total 668,467,200 bytes before reduction. The raw range hashes
   apply only to fetched bytes. Compression, NumPy or platform
   differences may change digests of derived files. Investigate any
   disagreement without overwriting the official manifests.
3. Put the preceding Forward41 ZIP into the packet directory. Run
   `package.build(packet,packet)` and compare with the locked digest.
   Set `args=(h35, data/"held")`, where the first directory holds
   the earlier pod bank. Run `curation.release(args, dest, packet)`
   and save `curation.metadata(args)` to `dest/"labels.npy"`.
   Run `curation.local(args, dest)`. Validate the public split
   breakdown with `layout.columns` and exercise `layout.Layout`
   on the labels and `inventory.order()`.
4. Extract the forward ZIP in a fresh source directory named src
   followed by the first ten hex digits of its manifest. The sibling
   directory external42 holds only readings.npy. Each worker uses
   `python -Bu -m trial42.deploy HOME CODE SLOT READINGS` with
   CUDA_VISIBLE_DEVICES set to slot modulo four on the corresponding
   four-card node. Use one process per slot on the original cards.
   Each waits for its previous log, receipt and lock, checks H41
   weights and uses their original priors. No new training is needed.
   Sources and fits in the combined receipt refer to H41, predictions
   refer to H42.
5. Use the packet's `receipt.write` once all eight output receipts
   exist. Use `curation.approve` with the returned archive and both
   digests. Publish the combined prediction commitment. Only then
   may `courier.targets` decode the separate answers. The score code
   is assembled by `courier.build`. Call `evaluate.run` in its own
   fresh process with the committed digest and target packet. Verify
   the result packet and use `report.run` locally to reconstruct
   the paired risk tables, timing and checks.

|Release artifact|SHA-256|
|---|---|
|External readings|0de4a9814ec65b7cb64773ea16b7ea9d1b9c2fc281878ff693004acedcdc331b|
|Input packet|5138efa86e8a5d20b7fde10bb9ee1984aa364ff8bddfd4f25f266987965854d0|
|Ten reference predictions and timing|5b16911fb497ecb79663112c55fbfe71207b59bf6d33d9851d159d13cc359cf1|
|Scoring manifest|cde36347bf44b21f2f55316f730ca14f870f8007e5abfab7cc2e4727cc2a1828|
|Scoring archive|9e1d24ac5181323b4e47a7a14f5903f1c05e433f1b713d040c7902648a003890|
