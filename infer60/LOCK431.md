# H431 · Official FD-DOT prediction commitment

[Prespecified comparison](RECORD428.md) · [Secondary timing sensitivity](RECORD449.md) · [48 fits](probes429/timing.csv) · [144 outputs](probes431/times.csv)

The official FD-DOT test target has not been opened. All 48 training runs and every prediction file for 5,000 examples and three layouts are locked on GPFS. No example, raw volume, weight file or measurement is redistributed. Published SHA-256 commitments are for the canonical JSON ledgers containing the individual model and prediction digests.

* H429 models and durations `9460609cb45725f2bbb98a8b67b829934bdb433d15d7d29d429ed4091c01e316`
* H431 all predictions and risks `ec026c41821441e568f133b886901dac9bfb3ce16f1511af61d55848b841383e`
* Original layout has 641,151 active positions. The left and random layouts each have 327,447, with the same counts within each scan. The test sensor masks were read first. Neither Y nor W was read to make any prediction.

H432 checks the commitment, loads Y exactly once to the scoring directory and verifies every output before calculating its errors. Observed run times are not used in choosing the primary. The registered alternate-node validation will be scored and reported separately. H429 setup figures in the ledger concern model setup, with dataset loading timed once per worker outside the loop. All publishable numerical results are aggregates and integrity records.
