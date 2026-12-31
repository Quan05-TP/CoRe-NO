# H153 · A separate test of transfer on periodic simulations

[Original collection](https://huggingface.co/mamoeed/apebench-pde-simulation-data/tree/ba614e7ff809f6a744514ba0faca6a9a3709bd87) · [APEBench](https://github.com/Ceyron/apebench) · [Download](fetch153.py) · [Instrument](prepare153.py) · [Common inputs](bases154.py) · [Frozen controls](control154.py)

We reserve all eight test files in this independently released APEBench-derived collection. These simulations use the same generation framework. This is a transfer experiment with a different observation operator and loss from the upstream task. Several PDE families are related to those used earlier. Eight panels do not give eight statistically independent physics replications. No records from this collection were used in developing H149. None of the new responses or model performance may be used until predictions for this reserve are locked. The control stage recomputes the existing 341 H149 columns with their [frozen source weights](RECORD149.md). It can proceed before development of a new estimator. No changes are made to the historical verdict.

| Panel | Folder | Measured scalar |
|---|---|---|
| Transport | advection2D_hard | channel 0 |
| Mixed | advdiff2D | channel 0 |
| Viscous | burgers2D | channel 0 of two |
| High | dypdiff2D | channel 0 |
| Fisher | fisher2D | channel 0 |
| Gray | grayscott2D | channel 0 of two |
| Kolmogorov | kolmflow2D | channel 0 |
| Chaotic | kuramoto2D | channel 0 |

Take the 30 recordings per panel in file order, using the single 128 by 128 grid and the central 4 by 4 patch. The source stores 201 frames. Keep the same ten requests through frame 100 as the long recordings in H140, starting at frame 28 and advancing by eight. There are 240 panel-records with 2,400 requests per gap at gaps 14 and 4. Each estimate has one 4,060-entry exterior history and one 75-entry Dense packet. Five historical windows at each of four exterior sites include measured changes at their centers. The current target has no measurements at any time. No run index, future request, panel ID, file metadata, additional channel or equation parameter is provided. History and time are not the same as 4,135 independently sampled observations.

All eight whole-file SHA-256 digests match the LFS records at the pinned revision. Data processing and training remain on shared cluster storage. Earlier development and test studies were checked for exact overlaps with this reserve. Across 488 comparisons, including all cross-panel pairs within this reserve, no histories, current packets or complete inputs were repeated. However, the first four panels have **identical initial channel-0 fields** at all 30 corresponding file indices. To respect possible common random numbers, the primary resampling unit for all eight panels is the same trajectory index across systems. Retain all repeated times together. The effective number of such clusters is 30. Do not infer independence of other panels from missing exact duplicates.

[Counts](survey153/census.csv) · [Initial condition overlap](survey153/initial.csv) · [Input overlap](survey153/overlap.csv) · [Inventory](survey153/inventory.json) · [Digests](survey153/manifest.json)

Instrument inventory `0c768f57fcad2a622491effcd33444ba4ce99f93bf2ea25e65f536d6cb26f8b8`. Archive SHA-256 `73dfa0b7359873192debb606786101a836e66226b80c147d59b32b110e3fc827`. An additional rule and prediction digest are required before scoring.
