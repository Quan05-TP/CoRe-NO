# Prediction manifest, published before transferring benchmark answers

On 28 December 2026 UTC the frozen [primary](RESERVE.md) and
[supplement](AUXILIARY.md) jobs completed blind prediction. All trained
readers and policies had already been selected. Seals precede uploading
the signed target increments to the scoring workers. This timestamped
internal record is not a third-party audit or a guarantee of novelty.

|Object|SHA-256|
|---|---|
|Canonical protocol|5d5c6fffbe6d4958b581b4c868e834ef2dd03e6430cc4014e1c1910a10c2e6a8|
|SEAL.json|97eeecae3fe02464d90420a72bac645cee902b1b8f90fe7319a54aaae178135e|
|SUPP.json|405b5d59a44dfbb2174a40863c2bf6fbb3c1c1da36a4bcea2f606c556e40a5df|

The [primary seal](audit.py) binds 4,518 records and 61,656,678,912
bytes of prediction and decision arrays. The [supplement](supplement_check.py)
binds another 288 records. The [cost ledger](costs.py) covers 264 search
fits, 352 final reader fits and 256 observation-policy fits. Both training
clocks are taken on each optimizer path. We did not double the count.

The checkpoint selected on [development cases](DEVELOPMENT.md) was
RelayPlain for the main fixed-layout comparison and Paired for the
active comparison. The plan includes a comparison to 47 alternatives
per fixed-layout panel. This file contains no numerical outcomes on
the reserved targets. The time and joint acquisition experiments have
separate signatures and must be evaluated separately.


## Older record study

All 160 fits completed with eight paired lanes. The orders of all
policies were written before consuming older measurements. The
[blind prediction seal](span_blind.py) binding the four archives and
all six readers was computed before loading independent target labels.
The transfer test follows [SPAN_TEST](SPAN_TEST.md).

|Object|SHA-256|
|---|---|
|Time manifest|cbe8a9203dda4d3d3734014e14a80f60ba6b73f5990c703366f01d3905cf0379|
|Time predictions|bd3c6758d5891fccc35277ddf7e16e3060959073bf061562be1f2c4f889954e2|
