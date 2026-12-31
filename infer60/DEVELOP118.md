# H118 · What changes with access to the complete history and a fixed H53?

[Control implementations](control118.py) · [Primary history reader](current117.py) · [Time and order interventions](DEVELOP117.md) · [Baseline design](DESIGN113.md) · [Draw and weight digests](probes118/fits.csv) · [Source selection](probes118/selected.csv) · [All development results](probes118/neural.csv) · [Means](probes118/macro.csv)

All six controls use the same 21 frozen H53 proposals, exterior data and pair loss as Current117. Each receives the current packet, five windows at each of four historical neighborhoods and the measured center of each of those neighborhoods. All eight (slot, seed, train, validation, draw) tuples matched between H117 and H118. The source selection at [d22c89a](RECORD132.md) preceded application to the five new studies. All choices come from independent source validation. This report uses the **twelve opened** systems from [H111](DEVELOP111.md) including six numerical generators. Lower values mean lower error of centered change. Numbers are means across eight independently scored replicas and twelve equally weighted panels.

| Method | Parameters | Mean time-clock updates | Far time | Far fixed | Far early | Near time | Near fixed | Near early |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fourier118 | 242010 | 81976 | .86679 | .84886 | .84886 | .40049 | .39780 | .39780 |
| Graph118 | 280698 | 62392 | .89114 | .85387 | .85387 | .41038 | .40260 | .40260 |
| Branch118 | 273737 | 161304 | .90605 | .85317 | .85317 | .40277 | .39921 | .39921 |
| Perceiver118 | 286218 | 77264 | .91940 | .85865 | .85865 | .41316 | .40218 | .40218 |
| Recurrent118 | 342841 | 122000 | .90721 | .85347 | .84755 | .40604 | .39970 | .39627 |
| Ridge118 | 233242 | 82944 | .94981 | .88245 | .86788 | .41875 | .40482 | .40414 |

The H117 signed primary far scores are .95567, .92288 and .89681 for the three clocks. It loses to every control above at each budget. The same primary frozen at its learned spatial blend scores .83927, .83868 and .83845. This ablation can outperform every H118 row here. It has no standing as an alternative primary, shares the fitted upstream model and is not required to win against all the earlier alternatives in these development tables. At short distance the time-clock Current117 score .40137 trails Fourier118 by .00088. These results motivate separate tests of exposure shift, decision quality, and value beyond the common spatial bank.

The 162-second cap covers optimizer work per training replicate and learning rate. The fixed checkpoint is 24,576 updates of 64 pairs. Early is validation-selected among five prespecified checkpoints. These clocks reuse trajectories, and equal seconds do not imply equal numbers of samples. All six methods worsen from fixed to time on the long gap. Longer optimization of the same synthetic training objective has weak support as a fix. Model architecture, matrix size, selection, and deployment times still matter.

Selection SHA-256 `731cdea77baec35382445f01d32deb46277ae55145c06ff30a5ca01cf2de20f9`. Cluster summary SHA-256 `6baf4c013bc7cda5d527dd232119066e5b8bea377ea7ab5dfeb63ba815992f5b`. [File digests](probes118/manifest.json).
