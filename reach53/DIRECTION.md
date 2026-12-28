# Limits of a frozen action set on the earlier cohorts

This analysis uses only the 60 previously seen H52 trajectories in
[small.py](small.py). There are 20 per panel. For parity with the acquisition
screens use two target times (4 and 6 in the old archive), three gaps and two
observation periods at lateral spacing one. These are development results
with the frozen H53 weights. They do not enter the main evaluation.
There is no claim that elapsed training alone explains differences from
earlier studies, which also changed data and architectures.

## Intervention on a model output

In each window let $t$ and $v_a$ be the true and predicted signed changes
after subtracting their own patch means, for the 45 admissible actions.
The input budget is 69 common plus six purchased exterior readings.
Scoring can evaluate every action. A policy can only deploy one of them.
For any fixed reader, the lowest possible RMS after changing the **pair**
is bounded below by $\min_a\|t-v_a\|/4$. The empirical mean of that minimum
is attained only by a privileged label-aware choice or a policy that
happens to make an equivalent decision. Randomizing cannot lower it.

For a prescribed prediction vector $v$, allow a different gain on every
window. The signed optimum for nonzero $v$ is
$\alpha=t^\top v/\|v\|^2$. For a nonnegative multiplier, take its positive
part. A zero vector stays zero in both cases. These gains minimize the RMS
as well as its square per window. A two-band version fits one signed gain
on the first two DCT contrasts and one on the remaining 13. Sum the squared
residuals of the orthogonal projections before taking the square root.
Consequently the ratio of summed RMS to summed zero RMS admits a ladder of
lower bounds for the corresponding classes of restricted interventions.
This decomposition is about fixing particular predictions. It is **not**
a lower bound on the unrestricted statistical problem. Sign changes,
projection and action choices with target access are never baselines.

## Results

Eight paired optimization seeds. Mean ratio after within-panel aggregation.
Lower is better. The nonpositive column gives the fraction of total target
contrast norm carried by windows where $t^\top v_0\le 0$.
Action zero is the original layout. Except for the pair column all
diagnostics keep that layout fixed. Time-limited RelayPlain results follow.

|Panel|Gap|Original|Best pair|Nonpositive|Positive gain|Signed gain|Two gains|
|---|---:|---:|---:|---:|---:|---:|---:|
|Inclusion|4|0.7604|0.7327|20.08%|0.6531|0.6314|0.5375|
|Inclusion|14|0.9572|0.9361|43.34%|0.8555|0.7871|0.6878|
|Interface|4|0.6233|0.5886|11.28%|0.5063|0.4943|0.4242|
|Interface|14|0.9254|0.8913|38.25%|0.7836|0.7240|0.6306|
|Buoyant|4|0.9564|0.9365|32.55%|0.8518|0.8195|0.7347|
|Buoyant|14|1.0001|0.9964|50.35%|0.9452|0.8924|0.8167|

At gap 14 even privileged pair selection leaves smoke close to predicting
zero. At fixed updates the smoke ratio is 1.0006 and its best pair gives
0.9969. Time-limited Lift gives 0.9999 and 0.9964, respectively.
Therefore in this population the current reader and candidates leave
little room to improve by training a selector alone. The pressure
diagnostics also show why it matters to keep target pitch fixed.

|Gap 14|Target pitch|Original|Best pair|Positive gain|Signed gain|
|---|---:|---:|---:|---:|---:|
|Inclusion|1|0.8151|0.7475|0.6237|0.5808|
|Inclusion|3|0.9968|0.9862|0.8994|0.8117|
|Inclusion|6|1.0005|0.9994|0.9751|0.9274|
|Interface|1|0.6747|0.5846|0.4450|0.4241|
|Interface|3|0.9971|0.9747|0.8602|0.7862|
|Interface|6|1.0025|0.9991|0.9494|0.8877|
|Buoyant|1|1.0002|0.9951|0.9321|0.8670|
|Buoyant|3|1.0000|0.9994|0.9754|0.9508|

A projection selected with the target can fit some noise even if the two
vectors are independent. In particular the signed oracle should never be
interpreted as recovered signal. Neither a favorable nor an unfavorable
empirical ceiling establishes structural identifiability.

Run [direction.py](direction.py) with a destination, the development archive, main fit
directory and slot numbers. The archive can be rebuilt from [dev.py](dev.py)
and small.tracks. A zip of the 32 JSON files under diagnose53a is read by
[direction_report.py](direction_report.py). The result archive SHA-256 is
`82ee9ca3a4359d8b95ae374caaa04db544e9df6a28ee3b9871c0e8fc6e2aa39f`.
