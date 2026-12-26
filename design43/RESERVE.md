# New sites and trajectories for adaptive sensing

[Fixed schedule](reserve.json) · [Generator](reserve.py)
· [Instrument](MECHANISM.md) · [Development](PILOTS.md)

Reserve the following cases from the public metadata and prior manifests
before decoding their fields. H38 is scoring, H41 training and H42 queued.
No H38–H42 test outcomes have been used for this choice. The 67 fixed
observations and the eight sequential requests are scalar exterior
readings. Current readings can be addressed in any order under a
zero-delay readout model. The answer is the signed increment on the
central 4 × 4 inside a missing 10 × 10. Preserve every requested window.
The decision rule and access protocol must be committed before test
observations enter any prediction or placement method.

## Real flow

Use the same revision of Hu et al.,
[RealPDEBench](https://huggingface.co/datasets/AI4Science-WestlakeU/RealPDEBench/tree/171ca0ef05e3ea13047f0c6d1fe31ec8fb561a38)
as [H42](../trial42/RESERVE.md), CC BY-NC 4.0. Use the measured v
component. Within each instrument take **all** trajectories whose first
filename parameter never occurred for that instrument in H42. Retain
all repetitions, cluster by the first parameter. The H42 metadata
parser already read headers and offsets while identifying that sample.
Keep recordings and derived signal arrays out of the public repository.

|Instrument|Trajectories|Leading parameter values|Windows|
|---|---:|---:|---:|
|Cylinder|72|72|12,960|
|Controlled cylinder|9|1|1,620|
|Fluid–structure interaction|30|5|5,400|
|Foil|29|6|5,220|

Use four 25-frame blocks beginning at 120, 756, 1392 and 2028,
zero-based. Same three strides (1, 2, 4), three widths (20, 40, 60)
and five positions as H42. Compute spatial means over disjoint
cells for each view. These are new instrument trajectories in our
work. They include cases outside the provider's official test lists.
Do not compare to an official benchmark score or treat the four
instruments as independent physical laws. A single controlled-cylinder
parameter is descriptive only. Some apparatus and flow controls
can be shared across scenarios.

## Measured acoustics

Use the four sources of Haneda and Ren's
[3D Meshgrid part I](https://zenodo.org/records/17051811), CC BY 4.0.
Reserve every z in {3, 9, 15, 22} with the positions, causal 17-tap
filter, cutoffs and strides of [H38](../pulse38/RESERVE.md).
Compute the filtered report for all addressable sites. There are
7,680 windows. These planes exclude those used by H38 but observe
the same room and sources. Treat the entire panel as descriptive.

## Simulations

In addition to the measured cases, retain role 2 of our two
[generators](waves.py) under the same settings as validation with
disjoint seeds. No held simulator trajectory or pulse has yet been
generated. Keep initial states together across clocks, widths and
phases. A new state from a known simulator cannot establish recovery
of an unknown law.

Schedule SHA-256
`f9f292436b02008c7ec05604d7fe3f0d25e643b958c00fa143ac38aaa898ea6a`.
