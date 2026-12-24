# What the 160 development runs identified

The [archive](results/tune/archive.sha256) contains 128 long fits
(32 configurations, both arrays, two seeds, 32,768 updates) and 32
short timing runs (16 references, both arrays, 2,048 updates).
All [receipts](results/tune/identity.csv) were checked. Per-update
time after the first quantum ranged from 2.66 to 7.96 ms on long fits
and from 2.19 to 12.14 ms in the short survey. See
[long records](results/tune/curves.csv) and [short costs](results/tune/timing.csv).
This is a development analysis on familiar problems. No results here
select a configuration, threshold or stopping point on the reserve.

## Paired changes in skill points

Each entry is the first method minus the second, averaged over four
array and seed combinations. The first four columns use mean central
RMSE relative to zero increment. PulseSign uses pooled squared error
of a paired heating change. The last three are pooled squared errors
of signed changes of internal plume quartets, relative to zero
contrast. Each skill is 100 times one minus the appropriate ratio.
Detailed [means](results/tune/means.csv) also include the two wave
quartet families and all other scores.

| within family | Layer | Gauss | Plate | Pulse | PulseSign | polarity | width | interaction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rate vs Static | 29.20 | 26.75 | 21.96 | 13.83 | 7.89 | 5.90 | 4.25 | 7.43 |
| Rate.Packet vs NoPhase | 0.09 | 0.33 | 0.09 | −0.15 | −0.77 | −0.30 | −0.26 | −0.13 |
| Rate.Packet vs NoBand | −0.83 | −0.83 | 0.02 | −0.06 | −0.07 | −0.06 | 0.42 | 0.11 |
| Lift vs NoPhase | 0.17 | 0.30 | −0.21 | −0.05 | 1.29 | −0.43 | 1.55 | 0.10 |
| Lift vs NoMix | 0.73 | −0.18 | −0.19 | 0.26 | 1.59 | −0.08 | 0.65 | 0.35 |
| Lift vs Free | −0.02 | −0.11 | 0.04 | 0.27 | 1.92 | −0.29 | −0.17 | 0.26 |
| Lift.Free vs NoCenter | 0.60 | 0.91 | 1.64 | 2.03 | −0.18 | 1.02 | 2.68 | 2.02 |
| Lift.Offset vs Free | 0.92 | 0.41 | 0.70 | 0.88 | 1.43 | 0.00 | 0.34 | 0.50 |
| Lift.Free vs NoSign | 0.29 | −0.04 | −0.75 | −0.16 | 7.13 | 11.58 | 23.20 | 9.16 |
| Lift.Pure vs Zero | 0.43 | −0.05 | −0.75 | 0.18 | 9.31 | 14.30 | 27.96 | 11.88 |
| Lift.Free vs Pure | −0.10 | 0.09 | −0.17 | 0.00 | −0.09 | 0.16 | 1.30 | −0.01 |
| Lift.Hard vs Free | −0.09 | −0.22 | −0.62 | −0.44 | 2.85 | 2.71 | 2.86 | 2.00 |

The [Rate](rates.py) comparison against a fixed map shows the value
of conditioning. The phase and mixing tests use Packet as the
matched control since ordinary Rate does not use the rotation block.
There is no consistent improvement from this rotation across waves
and heat. In [Lift](lift.py), Free, Pure, NoSign and Zero form a
two by two comparison without a packet rotation. The large signed
benefit is from supervising the contrast of **actual forecasts**.
It appears in all four matches for each of the four thermal signed
scores, with and without the frozen-action penalty. The Plate
field skill drops in all four in each comparison. Increasing the
weight in Hard helps signed responses while costing field accuracy.
Free vs Pure provides little evidence for the extra action penalty.
NoCenter removes a level cue and associated polarity adjustment.
Offset adds an unrestricted prediction from the trunk, improving
average ordinary skill while barely moving first plume contrast
skill. None of these establishes recovery of an internal generator.

## Numerical audit

The [isolation amendment](VALIDATION.md) retained the 32 completed
short runs. All long runs were repeated on the original schedule
after the initial layout-sensitive check. For all 128 long fits
the mixed-stride TF32 comparison flagged differences. The same
contiguous layout with reordered observations had **zero** flagged
elements in every fit. Changing the layout alone reproduced these
differences. No FP32 or FP64 audit failed. Maximum recorded canonical
discrepancies across 160 checks were 3.53e−5 and 3.20e−14 respectively.
The largest absolute difference between any legacy and canonical
development metric was 0.137 or less. See [diagnostics](results/tune/audit.csv)
and [original precision scores](results/tune/legacy.csv). The receipt
reader compares deserialized histories to lists, the JSON
representation of the recorded pairs. No timing tolerance was changed.
