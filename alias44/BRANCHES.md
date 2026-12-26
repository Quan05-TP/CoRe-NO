# Opposed sensors do not uniquely determine the half-distance phase

[Model](roots.py) · [Checks](audit.py) · [All new development runs](aliases.csv)
· [Older first seed](../design43/continuation.csv) · [Measured room reservation](RESERVE.md)

For one complex plane wave write u for the unit phase shift in
one cell. Between sensors on opposite sides the noiseless phase
is g = u¹¹. At the center we need u⁵. Every phase consistent with
g can be written as

    uₖ = exp(i arg(g)/11) exp(2πik/11),  k = 0,…,10.

All eleven give **different** center phases because 5 is coprime
to 11. Without a preference their mean center response is zero.
Changing the angle branch of g only permutes the terms. Treat
the observed one-step ratios from both ends as independent circular
evidence in a common direction. The working weight is proportional to

    exp(Re[((κ (left + right) + τ) conjugate(uₖ))]).

In the ideal single-mode case with independent equal-concentration
von Mises errors and a von Mises prior centered at zero phase, this
is the conditional weight under a noiseless g. The weighted fifth
power is the minimum squared-error complex prediction over this
family. A finite aperture, noisy g, interference and curved phase
fronts violate those assumptions. The weights in the network are
features for a spatial RMS loss, with no claimed calibration.

The implementation uses damped local ratios and a separate long-path
reliability factor. Alias, Vague and Sharp fix κ at 9, 2 and 42.
OneEnd copies the first contrast instead of observing both in the
weight calculation. AdaptiveRoot learns κ and τ. Blind disables the
propagated term while retaining the reliability and contrast features.
Diffuse sets all weights equal. It still supplies measured contrasts to
the general decoder. The NoLong control in the original architecture
retains a five-step local propagation but removes the long-path check.

## Evidence on simulation development windows

The four columns are the [same development families](../design43/SENSORS.md)
and 7,488 cases as before. Each row is the mean of three seeds on
a local RTX 4060. The average gives equal weight to each column.
Lower is better. Programs are independently fitted on common draw
streams. No held instrument, role 2 state or prospective score enters
these checks.

|8,192 steps|Heat|Pulses|Transport|Delayed|Average|
|---|---:|---:|---:|---:|---:|
|AdaptiveRoot|.52778|.54123|.75453|.60605|.607398|
|Coupling|.52820|.54059|.76050|.61105|.610084|
|NoLong|.52425|.53813|.75725|.60694|.606641|
|Focused|.52418|.53902|.76603|.60914|.609593|
|Blind|.52959|.53810|.75289|.60982|.607598|
|Diffuse|.52265|.53872|.75911|.60929|.607440|

|48 seconds|Heat|Pulses|Transport|Delayed|Average|
|---|---:|---:|---:|---:|---:|
|AdaptiveRoot|.53074|.54358|.75691|.60911|.610084|
|Coupling|.53190|.54223|.76198|.61460|.612679|
|NoLong|.52391|.53993|.75792|.61039|.608037|
|Focused|.52522|.54099|.76438|.61178|.610593|
|Blind|.52929|.54122|.75520|.61090|.609153|
|Diffuse|.52452|.54319|.75839|.61380|.609975|

AdaptiveRoot gains 0.44% at fixed steps and 0.42% at fixed time
against Coupling, winning two of three seeds in both cases. It loses
0.12% and 0.34% to NoLong, winning one and zero seeds. Against Diffuse
it gains just 0.007% at fixed steps and loses 0.018% at fixed time.
There is no sign of a reliable aggregate gain from resolving the
branches. Dense controls, priors and designer choices are tuned on
this development set. Timings include first-run setup and concurrent
CPU work. These tests do not change any H41, H42 or H43 decision.

## Reproduce

Use the H43 source files and the CUDA setup in [the H43 scripts](../design43/screen.py).
Run `python -m alias44.audit`. Call the following once for roots44
then once for reroot44, in separate processes with no other GPU fit.
Capture stdout in the respective log files.

```python
from design43 import screen as S
from alias44 import roots as B
from functools import partial
R = lambda k: partial(B.Reader, key=k)
# roots44
names = ["Alias","AdaptiveRoot","Blind","Diffuse","Sharp","Vague","OneEnd"]
S.run(base, [R(k) for k in names], seed=43537)
# reroot44
a = [R("AdaptiveRoot"), R("Blind"), "Coupling", "NoLong", "Focused", R("Diffuse")]
for seed, order in [(43541,a[::-1]), (43543,a)]:
    S.run(base, order, seed=seed, extra=False)
```

Use `design43.pilot_log.table(log_folder, output, ["roots44","reroot44"])`.
Take the three old models at seed 43537 from the development file
linked above. Never count a duplicate trajectory as another seed.
