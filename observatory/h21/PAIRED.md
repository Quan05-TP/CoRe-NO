# Different Rayleigh numbers at one shared starting temperature

The [two archives](https://huggingface.co/datasets/ashiq24/Rayleigh_Benard_Convection)
use names 12e3 and 20e3. Take the provided temp channel and two consecutive
time differences in the future relative to each observation cutoff. Score
the last of these differences in the center, as in the other tasks. The
physical time origins differ. Align by index, at the same archived time
increment 0.00002. Both have identical initial temperature bytes despite
their distinct first timestamps. We do not assert equality of unobserved
velocity or any other putative cause.

* Each temperature field is 128 by 128. In both files the first native
  row is identically 1 and the last is 0. Transpose to make vertical
  position the second axis starting at the warm plate.
* Use the same 33 non-overlapping windows per file. Frame 12, then every
  15th frame up to 492, is the observation cutoff. Include the 12 earlier
  frames and 2 future frames of each window. Forecast each independently.
* Compare errors per archive, also the RMS error in the difference of
  forecasts between conditions at the same window index. The subtraction
  is performed by the scorer, never by the predictor. The reference is
  zero difference. These 66 histories share one initial temperature.
  They receive no bootstrap or independent-panel win count.
* Temperature change during a window depends on many time steps.
  A different response is not proof that the cause has been identified.

[Cache and SHA-256 pins](cache.py) · [Collector](paired.py)

* Initial temperature `77d5f911cad33ec705f29460801af84373f85a290282b2008b50ba3c5d4322f0`
* Ledger `f3c8fbabb09c64413f42de4e68d7d7385c8d9b788a7f69fbb21ac8fde7cb3177`
* Manifest `41f0a0d57f7bf0bdb734efcce86f6aeefd0d265cd014bd7ee31018d1af17b4c4`
* Exterior data `b7cbc55979f5fe19e797ed5aee4d1a9dbbc0f6d587f3e7edb323df21d58a6c35`

~~~sh
python -Bm observatory.h21.cache CURATOR/raw rb12 rb20
python -Bm observatory.h21.paired CURATOR PAIRED_BLIND
~~~
