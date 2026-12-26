# What is gained by adapting the design?

[Results for every launch](sensors.csv) · [Replay](pilot_log.py)
· [Earlier development](EXCHANGE.md) · [Checks](audit_paths.py)

This is development on 7,488 repeatedly reused synthetic cases. An
extra [source library](diversity.py) adds 129,024 transport, eddy and
wave examples to the earlier 124,416. These examples are available to
every reader including the fixed controls. Use the earlier 3,456
validation examples and 576 new validation examples from each of
seven supplementary generators. The score is the mean spatial RMS
of the change prediction error divided by that of persistence,
separately by generator. Average the ratios within a column. Lower
is better. Each row below averages seeds 43537, 43541 and 43543.

|8,192 updates|Convection|Pulses|Transport|Delayed|Average|
|---|---:|---:|---:|---:|---:|
|Repeat|.56204|.53703|.77057|.59159|.61531|
|Position|.52492|.56701|.76455|.61785|.61858|
|Bridge|.53259|.54603|.75908|.61215|.61246|
|Window|.58631|.53955|.77143|.60458|.62547|
|PathsTime|.57315|.53987|.77084|.59720|.62026|
|Balanced|.53152|.54517|.75745|.60564|.60995|
|Paths|.52518|.54497|.75705|.61135|.60964|
|Paths precommitted|.52541|.54492|.75597|.61161|.60948|
|Paths at most four new sites|.54891|.54320|.75984|.61200|.61599|

|48 seconds on laptop GPU|Convection|Pulses|Transport|Delayed|Average|
|---|---:|---:|---:|---:|---:|
|Repeat|.56188|.53760|.76968|.59267|.61546|
|Position|.52512|.56751|.76437|.61879|.61895|
|Bridge|.53248|.54628|.75914|.61260|.61262|
|Window|.58839|.53522|.77367|.59750|.62370|
|PathsTime|.57373|.54020|.77025|.59753|.62043|
|Balanced|.53037|.54097|.75662|.60130|.60732|
|Paths|.52633|.54708|.75781|.61267|.61097|
|Paths precommitted|.52699|.54777|.75779|.61432|.61172|
|Paths at most four new sites|.54950|.54589|.76281|.61413|.61808|

## What the controls distinguish

[Repeat](designs.py) completes the old history. Position uses
eight new locations. Bridge buys a normal derivative and four
temporal reports. Each is trained on its own design. The same
[response operator](channel.py) and paired error prediction also
allow a choice between four programs, consuming four scalar reports
before each subsequent choice. The [training policy](junction.py)
uses a sixteenth of the batch as matched counterfactual cases.
For the remainder use the learned route with probability .72 and a
uniformly sampled route otherwise. The first decision estimates a
difference of costs given how the second one will be made. The
second can observe the first four readings. Static commits both
decisions from the prefix. No source or physics ID is provided.

[Paths](paths.py) also composes the observed relative phase of two
rows on each side. Use the fifth power as a candidate interior
propagator. Compare the eleventh power with the observed cross-gap
phase before mixing the candidates. The aperture is short and a
single spatial phase is only a hypothesis. The opposite face
can contradict that hypothesis. PathsTime trains the same reader
to complete the original temporal stencil.

At equal updates Paths improves on Bridge by 0.46% in the four-column
average but gives up 1.48% against Repeat on the first wave family
and 3.34% on delayed waves. At equal time Balanced is better overall
than Paths. The small difference from the precommitted policy gives
little reason to attribute the score to the second decision.
The four-site limit matters in convection. None of these observations
certifies that phase or sensing adaptation beats the best specialist.

## Checks and reproduction

Use the two source preparations in [EXCHANGE](EXCHANGE.md). Call
`pilot_log.runs(base, name)` and capture standard output in
`name + ".log"` for each run in `pilot_log.results`. Call
`pilot_log.results(logs, output)`. The two adjacent exploratory
launches policyK43 and policyP43 overlapped on one card during
Window and Paths. Their elapsed-time readings are contaminated.
All table entries above use the isolated rerun isolate43. This rerun
used the same three seeds, reversed seed order and a fixed model
order. Small wall-time differences should be interpreted cautiously.
An earlier search on the small source bank used an incorrect
per-view axis and is excluded. Current code asserts the per-case
shape. The sign of the opposite inward derivative in a subsequent
cubic continuation was corrected before training by a known linear
field test. Run `python -m design43.audit_paths` to test it and
the phase convention, forced replay, removal of every unrequested
report, reversal of case order and signed scaling with offset.

No signal or answer from the reserved instruments, buoyancy
archive or role 2 was used here.
