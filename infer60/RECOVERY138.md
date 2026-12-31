# H138–H139 · Recognizing a law and recovering a response

[Geometry](orient138.py) · [Six measurement designs](probes138/layouts.csv) · [Paired fields](value138.py) · [Results](probes138/summary.csv) · [Misspecification checks](support139.py) · [New draws](probes139/summary.csv)

## Response-weighted law uncertainty

Let $D$ denote a measurement design, $O$ its exterior observations at all paid times, $S$ a finite unknown law, and $Y$ the spatially centered hidden response with finite second moment. For $m_s=\mathbb E[Y\mid O,S=s]$, $p_s=\Pr(S=s\mid O)$ and $m=\sum_s p_s m_s$, the gain in expected squared RMS over zero is

$$
V(D)=\mathbb E\|m\|^2
= \underbrace{\mathbb E\|m_S\|^2}_{\text{signal retained if the law were known}}
- \underbrace{\tfrac12\mathbb E\sum_{s,t}p_s p_t\|m_s-m_t\|^2}_{\text{cost of remaining ambiguity}} .
$$

The norm uses the same normalized spatial inner product throughout. Expand both norms inside the conditional mixture and use the tower property. There is no independence assumption between the evidence and the response estimates. The conditional mean minimizes quadratic error. For an arbitrary response-only predictor $a(O)$ the gain is exactly $V(D)-\mathbb E\|m-a\|^2$. Arbitrary labels of laws with equal means do not matter. Perfect classification with zero retained signal is worthless. An unresolved sign with opposite predictions of equal posterior mass loses the whole signal. The identity is conditional variance decomposition. The useful consequence here is a direct way of evaluating *which exterior pairs to purchase*. It is not an equality for unsquared RMS. Measure both criteria.

## Designs and cost

Use the same two signed offsets as [H137](RECOVERY137.md), their four unoriented square rotations/reflections, and two covariance signs, giving eight equally weighted laws. Correlation magnitude is .42. The sign is the sign of the lagged **spatial** covariance of increments. The laws are stationary positive-definite fields since their spectral densities are $1+2s(.42)\cos(k\cdot v)$, bounded below by .16. Twenty independent history windows and one current window use 33 increments per window, all on the same array. Nine pilot coordinates stay fixed. These are different measurements from the public history. They fit within its scalar budget. Arrays are designed without observing sample values.

For each possible offset $v$, count target-to-sensor links $q_v$ and observed pairs $e_v$. Retain favors $q_v$, Diagnose favors $e_v$. Joint approximately values $q_v(1-\exp(-.85 e_v))$. Robust uses .16 in place of .85 to value additional observed pairs. Sum log utilities with a minimum-direction term and a small tie term. Obtain one target link per direction before greedy selection for the combined criteria. This addresses the complementarity of the first informative pair. It does not find a certified optimum. Use the first seed for each rule, common draws on the union of the layouts for paired comparison, and no runtime selection across rules.

## Results on 16,384 draws per setting

At gap 14 with aligned laws and an exact Bayesian reader, all computations depend only on the paid exterior array for that method. Known-law energy and ambiguity are per-pixel squared quantities. Accuracy counts a tie fractionally. The final column is the **unsquared** ratio of RMS sums, where zero prediction is 1.

| Layout | Law accuracy | Known-law energy | Remaining mean squared distance to oracle | Error |
|---|---:|---:|---:|---:|
| Dense | .12500 | .04134 | .04141 | 1 |
| Complete | .12500 | 0 | 0 | 1 |
| Retain | .12500 | .06202 | .06187 | 1 |
| Diagnose | .99908 | 0 | 0 | 1 |
| Joint | .95984 | .04448 | .00269 | .97800 |
| Robust | .98883 | .03931 | .00063 | .97935 |

Joint's posterior variance is .00271. The known-law error is .97662. At gap 4 Retain can cover some observed pairs incidentally and achieves .95972 versus .96179 for Joint and .98356 for Complete. **Joint does not always win.** In this family at gap 14 the first two marginal goals can fail completely, while a combined objective has positive utility. At gap 4 a high carrier count can suffice.

Inverting the relationship between the historical and query signs inflates the Joint errors to 1.06277 and 1.10553 at gaps 14 and 4. Allowing the current sign to be independent of the historical sign, while retaining the same direction, gives .99156 and .98153. This uses the current exterior pairs for sign evidence. It does not estimate an unobserved temporal transfer coefficient. If a new offset is missing from the dictionary, the same rule still yields 1.00490 and 1.01142. The accuracy field for an omitted family is only an index match and has no physical interpretation. For deterministic known-law and zero predictions the accuracy and posterior variance placeholders are unused.

## Testing a failure of support

Suppose $p_1,\ldots,p_J$ are the admitted normalized observation densities and $q$ is a normalized alternative specified in advance. The rule rejects the whole dictionary when $q(O)/\max_j p_j(O)\ge 1/\alpha$. For each true member $i$ the probability is at most $\alpha$ because on the rejection set $p_i\le\alpha q$. The same argument works for arbitrary mixtures of these laws. This is a marginal type-I bound for one observation vector including its whole history. It supplies no guarantee of high power, post-selection coverage, residual sign agreement, or validity on a public PDE. If a missing law has the same observational distribution as a member, detection probability cannot exceed the type-I bound.

H139 uses entirely new draws. The alternative is independent standard Gaussian exterior increments, and $\alpha=.05$. Rigid assumes equal signs. Free allows sign flips. Screen vetoes Free whenever the dictionary of both possibilities is rejected. Open mixes Free with the independent field, with equal prior mass on either explanation. Pool uses a .1 prior chance of a sign flip for the coupled case. These priors are specifications for a stress test.

| Gap | Condition | Rigid | Free | Screen | Open | Rejected |
|---:|---|---:|---:|---:|---:|---:|
|14|Aligned|.97766|.99229|.99230|.99273|.00043|
|14|Opposite|1.06045|.99254|.99254|.99302|.00031|
|14|Wrong offset|1.01567|1.00448|1.00429|1.00033|.07874|
|14|White|1.01632|1.00484|1.00459|1.00049|.07825|
|4|Aligned|.96169|.98179|.98180|.98242|.00085|
|4|Opposite|1.10516|.98190|.98191|.98243|.00073|
|4|Wrong offset|1.02653|1.01094|1.00670|1.00052|.47333|
|4|White|1.02705|1.01076|1.00716|1.00049|.46875|

The fixed-level veto misses most bad cases, especially at large gaps. Model averaging mitigates a bad extrapolation without making the missing response recoverable. An open-world method should expose this distinction. These post-H132 diagnostics identify a mechanism in an explicit experiment. They do not establish a public lead, a certified error bar on real systems, or a novel decomposition of variance.

[H138 manifest](probes138/manifest.json) `a8d9072db2c10840c3030455275a1006d0f364cc100f9bd2c143678de52da5d2`. [H139 manifest](probes139/manifest.json) `d35399a7d28beb9b7999dc5210a4dda9dbd48ff7f1267c3d35f2bf71144091de`. Eight A800 devices ran both diagnostics on the cluster.
