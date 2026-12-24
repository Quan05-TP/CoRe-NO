# Source identity correction before H28 scoring

On checking all project generations after queue submission and before
opening H26, H27, or H28 challenge scores, we found an earlier use
of [the Farazmand file](https://zenodo.org/records/15832023). The
[H22 Convection evaluation](../observatory/h22/OUTGROUP.md) and H28 DEIM
have exactly the same source SHA-256,
`a7e6f8026dbbbe2bd9541f8c8e682e62eb6b490c969202e0644b80122edf85d1`.
The H28 registration incorrectly calls this a new source. The previous
study used [overlap weights and 13 cutoffs](../observatory/h22/outgroup.py)
from frames 12 through 192 at stride 15. H28 uses [disjoint nearest
bins](motion.py) and 28 windows of length seven. H22 used frames 0 to
194 and H28 uses 0 to 195. Both end a scored increment at index 104.
Changing sampling does not create a separate trajectory.

**DEIM is a repeat challenge.** Retain the registration, both original
summaries, all models, same weights and rules, and their negative or
positive outcomes. To make the effect of this overlap visible add only
a separately named sensitivity statistic, withoutDEIM, using one eighth
for each of the four wave panels and one half for PIV. It also requires
a single rival across PIV runs before selecting the best competitor.
No outcome-based dropping or replacement. The original sweep is unchanged.
The additional summary cannot establish transfer to new temperature data.
The five PIV runs measure vertical velocity.

The remaining 1,816 windows contain 1,496 distinct wave starts by
the registered hashes, plus 320 windows of five PIV recordings. A new
wave start in a familiar family is not an unseen physical law. Counting
all 1,844 H28 windows as independent test samples is incorrect.
See [the locked roster](DECISION.md) and [the earlier protocol](../observatory/h22/PROTOCOL.md).
