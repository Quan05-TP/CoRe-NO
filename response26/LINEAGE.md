# Correction to the source description of the square cell

The heading “A new thermal archive” in the [frozen reservation](RESERVE.md)
was incorrect. This correction is recorded during H25 training, before
H26 predictions or scores. The primary decision, datasets, files, indices,
forecast code, thresholds and scoring code remain frozen.

The [H17 inventory](../observatory/h17/confined.py) uses the **same**
MohitAndSahu revision c957223ce4a0e1661d155939c471ebbedb55ac24 and
the same 22 runs. Those trajectories were known to the research process
before H26, even though the H26 windows were reserved before assembling
its inputs. H17 and H26 share no selected frame. Their minimum separation
is only 12 solver indices, which does not guarantee decorrelation.
Reproduce the check from the repository root with

```python
from observatory.h17 import confined as old
from response26 import square as new
a = {t-j for t in old.CUTOFF for j in (*old.LAGS, -1, -2)}
b = set(new.SEQUENCE.ravel())
assert old.REV == new.REV and not (a & b)
assert min(abs(t-u) for t in a for u in b) == 12
```

Read square cell results as **time transfer on previously studied
trajectories**. There are 22 trajectory clusters with eight windows
each, not 176 independent runs. Even a favorable result cannot establish
transfer to a new thermal source. Likewise the two wave panels test fresh
starts in familiar families. A new-source evaluation has to be separate,
with its own manifest and an unchanged fitted predictor.
