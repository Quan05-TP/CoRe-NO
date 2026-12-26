# A fresh elastic-wave transfer test

The sole nominee, **Concord on Cross**, is fixed by the training
manifest `e104ca7a3eabde9b6faf4db450ccfd15ec6b4f8393eba8970c35a8c1ac6319e3`.
It applies to every new source and every previous panel, at all three
delays. The 112 control fits are running and the corresponding 112
candidate and ablation fits are queued. No H47 prediction output has
been seen. The [H46 results](../interval46/RESULTS.md) informed the
choice of primary layout. Those archives cannot count as fresh tests.

Use [Aichele's SALVUS simulation](https://zenodo.org/records/14800925)
under CC BY 4.0. It provides two signed displacement components in a
two-dimensional elastic medium with compression and shear. It is a
different wave problem from the pressure or guided-wave datasets.
Take both single-source and 30,000-source runs, both components in
separate queries and all scheduled windows. They share one medium
and solver. Treat these as new descriptive tests only. No assumption
that a room impulse response and an elastic displacement obey the
same equation. No RIR recordings or musical material are involved.

Use the [curator](elastic.py) with the published MD5 digests. The header
and coordinate metadata have been checked, leaving the displacement
array unread before freezing this design. Each run is a 300 × 2,400 ×
2 × 101 tensor, dt 0.25 ms. Use x centers 60, 150, 240 and depth centers
480, 1200, 1920. The native step is about 8 times smaller in depth.
Use point strides (1,8), (2,16) and (4,32), for an approximately
square physical grid. Start at the specified center minus ten steps
on each axis. Keep terminal indices 16,20,…,100 with time stride
1 or 3. Each query has 25 exterior sites at three frames, with the
same exclusion zone and central contrasts as [H46](../interval46/PROTOCOL.md).
Score all 2,376 windows per source regime. Include quiet windows.

Report the 135 s and 16,384-update endpoints separately, with eight
training seeds. Use the mean RMS per signed change normalized by the
zero prediction of that panel. If the entire true panel is zero, mark
the normalized score undefined. Do not drop the panel. Use the strongest
per-panel reference at the identical inputs and the strongest over the
two tested layouts. Include the previous refits and kernels in the pool.
Report extra interventions separately. Include both signs and failures.
Require the [H46 replication rule](../interval46/FIELD.md) for any
claim of a stable win. No single elastic or solar record can qualify.
