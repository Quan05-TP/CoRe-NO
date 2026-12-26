# H43 observation inventory

[Reserved flows, acoustics and internal cases](RESERVE.md) ·
[Additional thermal simulations](THERMAL.md) · [Score](SCORING.md) ·
[Component digests](inventory43.json)

This release predates H41 scoring and the H43 fits. All 194 components
were assembled, including all 233 processor pieces across the nine
RIHAC runs. The ZIP contains a single array with 45,660 rows and 83
candidate readings per row. The 67 common plus 8 chosen readings are
the complete observation budget. No labels, scores, room identifiers,
coordinates, case order, timing metadata or withheld statistics are in
the packet. The curator produced three separate reference files
for Hold, Trace and TraceJ0. Neither those predictions nor the targets
are included in the packet.

## Rotating convection clocks

The following are the minimum and maximum consecutive differences in
the simulation time coordinate of the retained 256 snapshots per run,
rounded here to nine significant digits. The integer strides 1, 2 and
4 apply to snapshot indices. A given test window can have unequal time
intervals between measurements. Time estimation and inference under
this shift are part of the difficulty. Missing physical time prevents
a claim about identification of absolute speed.

|Run|Minimum|Maximum|
|---|---:|---:|
|RIHAC_00|0.00985963368|0.0221522600|
|RIHAC_01|0.00154221627|0.00277308162|
|RIHAC_02|0.000929246567|0.00344484761|
|RIHAC_03|0.000186723337|0.00123382274|
|RIHAC_04|0.00529712998|0.0119213886|
|RIHAC_05|0.00628150139|0.0115449367|
|RIHAC_06|0.00129906219|0.00363327606|
|RIHAC_07|0.00236766173|0.00844408129|
|RIHAC_08|0.00416045237|0.00512385156|

## SHA-256

|Record|Digest|
|---|---|
|Published inventory with newline|103f1232e1076f0f5153460a5b89f3577d94e8e997bb5c5faeedfef736566a69|
|Readings array|b26c7e0153261a7c2a6efa7c9bd0d1e8c860ad3a8bc81ee896bbbbcd5cb8e05f|
|Observation ZIP|45260608fd0dfc6f3b577be847c9e888dd6c1ae5f61a4716aed39c837e61296a|
|Case permutation|3122b0072f9c405ebcb4058c61e6c37e1a7c9be165c193ea1571702f5f45e68d|
|Curator-only grouping array|2cbaa22a42e4947005cdd48300773932413bd467748b5fe341dd91eac92efe0c|
|CPU forecast receipt|23547833ff00ea36b2fa94b4c7210086629b279971f9525c2bbd5fb6a368b360|
