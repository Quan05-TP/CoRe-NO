# Running the independent comparison

This is a separate experiment from the two older A800 campaigns.
A run has one hardware class, either one visible CUDA GPU or eight
identical GPUs on shared storage. Choose at launch and retain it for
the complete selection and matched comparisons. Durations in the tests
do not count CPU simulation or scoring. Use Python 3.10+, NumPy, SciPy,
PyTorch with CUDA graph capture and fused AdamW, h5py, numba and requests.
Run from a clean checkout. Byte hashes of all old simulation files and
the probe predictions are required. These include a reduced archive from
the earlier project, which is not distributed here. Data preparation
therefore requires access to those files for exact reproduction.

## Inputs

* SIM contains the [old simulated bank](../h20/DEVELOPMENT.md), its
  train, design, validation and calibration folds, dense labels, the
  historical archive and 12 probe files under menu. It is sufficient
  to copy the design forecasts in the right shape for the 12 probes
  if the [checked values](../h21/policy.py) match byte for byte.
* Place the new masked tables in HOME/blind. Keep the answer trees
  and manifests in HOME/sealed for the curator only. The
  [first four panels](HISTORICAL.md), [outgroups](OUTGROUP.md)
  and [permutation](panel.py) have separate provenance.
  SIM and the two archives are outside the Git repository. Restrict
  access to label trees at the operating-system or mount level on a
  shared machine. The program enforces a receipt in the scorer and
  does not provide operating-system isolation.
* Generate the [new simulation bank](CROSSED.md) in BLOCKS, apply the
  [timing correction](RESOLVABLE.md) into HOME/resolved, then verify
  and pack it into HOME/pack. The last line gives STOCK, the SHA-256
  digest of data.json. Compare it to the [published hash](STOCK_SHA256.txt).
  The full content of that manifest is mirrored as [stock.json](stock.json).
* Set RUN to HOME/trial22, initially absent. Keep all logs outside RUN.
  Its parent contains pack and blind. Stage only SIM, pack and blind
  on workers. For scoring restore sealed and the 18 reserved archives and changes.json in HOME/resolved after the publication gates. The additional [intervention checks](INTERVENTION.md) use the recorded archive hashes.

~~~sh
python -Bm observatory.h22.resolvable slab BLOCKS HOME/resolved
python -Bm observatory.h22.resolvable others BLOCKS HOME/resolved
python -Bm observatory.h22.blocks audit HOME/resolved strata/68 bumps/68 bumpforce/1056 slab/416
python -Bm observatory.h22.supply SIM HOME/blind HOME/resolved HOME/pack
python -Bm unittest discover -s observatory/h22 -t . -p 'tests_*.py'
python -Bm observatory.h22.check SIM HOME/resolved cpu
python -Bm observatory.h22.validate SIM HOME/resolved cpu
python -Bu -m observatory.h22.headroom SIM HOME/pack STOCK
~~~

The last command runs six timed preflights with distinct non-trial
seeds. It checks both snapshots, calibration, auxiliary arrays and
timing on simulation data. It saves no weights, scores or predictions.
Keep the timing log separately. These six fits do not enter selection.

## One host

Use one command per stage. N is 1 or 8. The command runs all readers,
layouts, controls and seeds for that stage. Publish the digest of
RUN/nomination.json as NOM before starting forecasts. Publish the
digest of RUN/seal.json as PIN before allowing the scorer to see
references. Use a new destination OUT for each scoring attempt.

~~~sh
python -Bu -m observatory.h22.pipeline selection SIM RUN STOCK --devices N
python -Bu -m observatory.h22.pipeline forecasts SIM RUN NOM --devices N
python -Bu -m observatory.h22.pipeline score SIM RUN PIN --output OUT
python -Bu -m observatory.h22.tournament replay OUT
~~~

## Two four-GPU hosts

Run each prepare and finish **once**, on the lead host. Run four.sh
on each node in parallel, only after prepare succeeded. Wait for
both workers to return zero before finish. Use the same paths and
versions across nodes. Node 0 has slots 0 to 3 and node 1 has slots
4 to 7. Each worker exclusively locks its own slot for the lifetime
of its process. The shared filesystem must support inter-host locks.

~~~sh
python -Bu -m observatory.h22.pipeline prepare-selection SIM RUN STOCK --devices 8
bash observatory/h22/four.sh selection 0 SIM RUN STOCK
bash observatory/h22/four.sh selection 1 SIM RUN STOCK
python -Bu -m observatory.h22.pipeline finish-selection SIM RUN STOCK --devices 8
~~~

After publication of NOM, run the forecast stage.

~~~sh
python -Bu -m observatory.h22.pipeline prepare-forecasts SIM RUN NOM --devices 8
bash observatory/h22/four.sh forecasts 0 SIM RUN NOM
bash observatory/h22/four.sh forecasts 1 SIM RUN NOM
python -Bu -m observatory.h22.pipeline finish-forecasts SIM RUN NOM --devices 8
~~~

The scoring command is identical to the one-host version. GPU count
is not a scoring input. Slots write their logs under RUN.slots.
Assignment of every fit is deterministic. All architectures are compared
on the same GPU for a given evaluation seed, with order randomized.
Every development method visits four slots when N is eight. The
non-SGD estimators run on slot zero. Preserve damaged files and full
error logs separately if a crash interrupts a write. A completed
forecast is skipped only after matching its digest and nomination.
Any failure, repair or change of hardware must accompany the report.
