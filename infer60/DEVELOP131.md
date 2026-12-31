# H131 · Does a localized moving profile match the current exterior?

[Model](shapes131.py) · [Development run](dev131.py) · [All results](probes131/measure.csv) · [Diagnostics](probes131/gate.csv)

Fit a single traveling shape to observed increments, local midpoint and optionally nine earlier differences at the current packet. Search planar and circular coordinates, signed speeds, widths and offsets for a smooth step, a Gaussian pulse or a signed derivative. Profile channel amplitude and constant level. A packet-specific distribution over the admissible shapes gives a posterior average, with amplitude capped relative to exterior changes. This is a scoring distribution, without a correct-specification claim. No other current request is accessible. Reverse changes a lag alignment score, rather than recomputing all three profile times. The NoLevel arm removes midpoint terms. The NoLag arm omits the lag score.

All six public development panels appear at both gaps. Use the first frozen fixed-update H53 as reference. Average the six separate ratios of sums of patch RMS errors. This is a pre-screen on old panels. No hypothesis from H131 is included in H132.

| Rule | Far | Near |
|---|---:|---:|
| Profile | .94231 | .68767 |
| NoLevel | .96614 | .68091 |
| NoLag | .94344 | .67619 |
| H53 | .84422 | .53399 |
| Mix with H53 using observed fit | .84576 | .54319 |
| Permissive mix | .85960 | .55843 |
| Strict mix | .84458 | .53416 |

The gain from .86700 to .86523 on far Scatter disappears on near Scatter (.36999 to .41213) and on far Thermal (.98764 to .98769). Scale inversion and amplitude checks were run on GPFS. The shape bank has 235,093 members in the far geometry, 234,696 in the near one. More candidates alone do not establish successful model identification.

## Composition checks before H132

[Checks](check132.py) · [Table](probes131/test.csv). All 24 combinations of gap and earlier panel ran with the first three histories and an additional replay of one request. The last group H118 used initialized weights for this interface test while the selected group was training. It also used placeholder copies of the primary decision layer and standard-law diagnostics to test tensor compatibility. All omitted-input interventions kept their corresponding output exactly after corrupting the removed signal. The maximum discrepancy of the primary on the first isolated request was less than 5.6e-8, divided by the H117 request scale. The maximum across raw readers was .000268 or less. The comparison column uses the previously stored raw Current117 outputs and normalizes by the maximum scale in the batch. These checks do not rerun the variable projection from scratch. Summary archive SHA-256 `bd6219aece6d67ee25002ee880ffe2b47bee6e055fd5ff1a2ced893b3ef7ed0d`.
