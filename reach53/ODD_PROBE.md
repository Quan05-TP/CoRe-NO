# A one-observation test of phase ambiguity

[Recovery](report/phasor/analytic.csv) · [Decisions](report/phasor/choice.csv) ·
[Tests](test_odd_probe.py) · [Earlier spatial phase analysis](../alias44/BRANCHES.md)

## Restricted positive result

Consider a real wave $b+A\cos(k^\top x-\omega t+\phi)$ with a common
offset, nonzero amplitude and three observations per site at times
−4, −2 and 0. Replacing $\omega$ by $\omega-\pi$ keeps every even-time
reading unchanged. It changes the sign of the oscillatory term at −1.
Typically the last interior change differs, including after the spatial
mean is removed. Under equal prior probability, any predictor based on the
common observations has mean squared error at least one quarter of the
squared distance between the two responses. To see this, expand the two
squares around their midpoint. The identity also holds after any linear
projection of the response, including spatial centering.

At the middle time, subtract each frame's spatial mean across 24
complete stations. Project the average of the first and last centered frames
onto the middle one to recover $c=\cos(2\omega)$ by the cosine addition law.
A spatially constant middle frame, $|c|=1$, or an unknown stationary
offset per site breaks this calculation. With raw frames $L,M,R$, set

$$
 z_x=\frac{2M-L-R}{2(1-c)}+i\frac{R-L}{2\sqrt{1-c^2}} .
$$

This gives the complex wave at −2 up to conjugation. Infer a signed
wave vector by the argument of neighboring complex products on four
transverse cuts. Require the absolute phase difference on every used
edge to be below $\pi$, positive total weight for both axes and an
actually planar wave. Average the phases after transporting each
station back to the center. In code the cosine is clipped to
[−0.975, 0.975] and small denominators are floored. The exact argument
requires these guards to be inactive.

Pay 74 readings, omitting −4 at one station. The explicit solver
uses the 72 readings on complete triples and the remaining two in
normalization. It produces two candidates with odd-time predictions
$b+u_x$ and $b-u_x$. Of 25 eligible stations buy −1 at a site maximizing
$|u_x|$. Decide by proximity. Conditional on an exact candidate pair and
a strictly positive maximum, this maximizes the worst-case permissible
additive error on the **last** reading. Below the half-gap the correct
branch is unique. At the half-gap both candidates can generate the
midpoint. Nothing in this argument applies to arbitrary mixtures,
inaccurate even readings or piecewise propagation laws.

## The implication fails on previously studied fields

On the four CUT panels at gap 14, average the two lateral spacings,
pooling all sample scales within each spacing. All risks concern the
centered increment, with zero prediction equal to 1. All methods
here use the **analytic** reader, without neural fitting. Fixed buys
the odd sample at station 25. Max chooses the largest gap. Past uses
all 75 at even times with the folded frequency. Fold uses the 74-reading
candidate without trying to switch. Hindsight selects the better of the
two 74-reading candidates with the true central answer in every window.
It is only a lower bound for selectors restricted to these candidates.

|Panel|Past|Fold|Fixed|Max|Hindsight|Mean gap ratio Max/Fixed|
|---|---:|---:|---:|---:|---:|---:|
|Wave|1.102|1.102|1.796|1.627|1.052|1.528|
|Rolls|1.047|1.047|1.774|1.637|0.999|1.339|
|Plume|1.081|1.082|2.354|2.105|1.055|1.470|
|Gas|1.204|1.208|2.722|2.555|1.181|1.420|

Max beats Fixed but both perform worse than the default branch.
On Wave, Max chooses the better candidate 65.2% of the time with
half credit for ties. The folded candidate already wins strictly in
83.6% of windows. On Rolls the corresponding numbers are 61.8% and
85.4%. Increasing apparent separation does not protect against both
candidates missing the true response. Even the best of the pair is
worse than zero in three of four deep panels. At wave pitches 1, 3
and 6 its risks are 0.937, 1.096 and 1.054. The scale column for Rolls
measures the time interval in multiples of 0.05. Spatial pitch stays one.
These are diagnostic public-data and simulation replays. There is no
empirical claim of optimality or prospective generalization.

Run from the checkout with python -m reach53.odd_probe DATA REPORT,
using the CUT directory for DATA. The reader never receives the scale
column, case identity or interior answer. The counterfactual output
tables have one row for all scales (pitch zero) and additional breakdowns.
