# Transfer to convection in a porous medium

[Room reservation](RESERVE.md) · [Data](https://zenodo.org/records/17529345)
· [Publication](https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/flow-morphology-and-patterns-in-porous-media-convection-a-persistent-homology-analysis/D0A081191E068B5E6341D0ADD11D269A)

Use the C experiments of De Paoli, Pirozzoli and Kondic, CC BY 4.0.
This is a separate, demanding long-time test of a blind central
increment. The temperature snapshots were recorded in statistically
stationary convection with roughly 10 or 20 convective time units
between saved fields. By comparison, ISOBEL can contain partially
coherent arrivals. Even a perfect forecast of the visible variation
might not imply that much can be inferred at the center here.
Retain this comparison when the best prediction is zero change.

Keep every C simulation whose 20 temperature files are each smaller
than five million bytes before ZIP decompression. This data-volume
limit selects C1 through C11 and C14. It limits the range of
resolutions and physical conditions. Include both horizontal planes
named center and boundary, all ten time indices in numeric order.
Use the source reader's Tred plus 0.5. Treat them as two correlated
panels of 12 runs. Each pair of planes from one simulation must
stay together. These are control settings and do not imply 12
independently replicated realizations of one condition.

For each plane of each run use the four consecutive seven-snapshot
windows. Take 16 centers at 1/8, 3/8, 5/8, 7/8 of each index axis
in both dimensions, rounding down. Use widths 20, 40, 60 and 80.
Average disjoint squares to a resolution of 20 by 20. No native
sample from the central 10 by 10 may enter the exterior. Use
exactly the same 75-report choices and scalar target in the
central 4 by 4 as in the [room test](RESERVE.md). Report the two
planes separately and together, and show each spatial scale.
There are 3,072 windows in each plane group. The first case
corresponds to measurements 1 through 5 and target 7 minus 6.

Before the choice we inspected metadata, archive layout, file lists,
the accompanying reader as plain text, and variable names, types
and shapes for the first center snapshots of C1 and C10. No values
were used. H41 is in prediction, H42 is next and H43 is pending.
No score from any of them was used to define the comparison.

The C archive is 10,253,848,073 bytes. Its 417-entry directory
has the same canonical format as the ISOBEL check and digest
`6c6a2896272defb70ed7e28490b400754974523dcec00a401413de5c08c41f0e`.
Download the selected data members only. Check each CRC, expected
variable, numerical type and finiteness. Fail on missing data and
keep the answer files separate.
