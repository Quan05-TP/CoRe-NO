# H36 startup record

On December 25 UTC, after H31 prediction, the two four-GPU nodes
started the original workers. During common simulation generation,
workers on the second node encountered outputs already produced
by the first. The no-overwrite condition in relay34.material.save
stopped slots 4–7. Logs show repeated builds across nodes despite
the use of process-level file locks. The server's locking
implementation has not been diagnosed further.

The four first-node workers kept running. The recovery launcher
required the original input and code digests, the error location,
absence of a completed fit in the affected worker, and an available
slot lock. It kept the interrupted logs separately and delayed those
four workers until all 61 shared source receipts existed. Only those
four workers restarted. Each ran the same deployment command and
read and hashed the entire common bank before starting training.
All eight workers were observed taking training steps at 21:43 UTC.
The restart supplied no new seed, no calibration data and no scoring
outcomes. No prediction, source simulation or fit was removed. The
per-worker setup time for restarted workers excludes the interrupted
attempts. Total elapsed time includes recovery.

The experiment uses the [original bundle](DECISION.md). No worker,
simulation, example or score definition changed. The full source
digest for every slot, all paired sampler digests, weights and
outputs must still pass the original receipt checks before scoring.
For future launches on this storage one can generate once on one host,
then admit readers on all hosts after all source receipts are present.
