# Spending the same 75 exterior measurements on space or time

This is a development experiment on the four **already observed** [RIM](RIM.md) panels. It tests why a choice that beats a frequency control in [FORK](FORK_RESULTS.md) can lose to a fixed plan. It does not provide a new independent performance claim.

## Fixed budget

All decisions start with three instants (−2, −1, 0) at eight exterior stations and one asymmetric reference site. The 27 values, exterior grid distance (4, 8 or 14) and time step are public. The decision consumes exactly one 48-value block. Only distance, timing, actual layout and the resulting 75 values are available to the reader. The estimand is the last native increment in a 4 × 4 central patch. There is no future information.

| Purchase | Additional information |
|---|---|
| Even | 16 evenly spaced additional sites at all three instants |
| Angular | 16 additional sites approximating uniform angle at all three instants |
| Dense | 24 additional sites at −1 and 0 on the inner perimeter |
| Back | 16 inner and eight outer sites at −1 and 0 |
| Long | 16 extra sites at −1 and 0 and two older instants at the eight original symmetric sites |
| Old | 16 extra sites at −4, −1 and 0 |

The union of all purchases is a curator resource for paired tests. The policy sees a copy of the pilot only. The reader receives exactly one purchase. Repeated observations shared across actions use exactly the same noise realization in the source bank. The tests poison every unpaid value and every answer with a nonfinite number before assembling each deployed input. A common reference site moves when expressing the data in rotated coordinates. It enters the raw path with its actual coordinates and is excluded from directional spatial differences.

## Variance as a decision rule

For covariance hypothesis k, let V(k,a) be conditional target covariance after purchasing a and C be the matrix that subtracts the target mean. For the conditional mean and squared centered loss, the posterior risk under this hypothesis is proportional to tr(C V(k,a)). Hypotheses can be weighted by pilot likelihood and estimated energy. The [linear study](report/aperture/) records all actions, all twelve weighted risk rules, a within-frequency control and hindsight. The latter requires the answer and is never a valid policy.

With equal weight per panel and distance, the Transport reader achieved 0.84191 with Old, 0.84445 with its best tested pilot rule and 0.79746 with hindsight. With Static the best fixed error was 0.85721 versus 0.85786 for the best tested rule. All six readers had a better fixed option than their best tested posterior rule. This pilot did not justify the acquisition criterion. The covariance ignores prior misspecification, the realized bias of a learned reader and the distinction between expected RMS and expected squared error.

## Matched nonlinear readers

A common bank mixes 196,608 analytic and 196,608 numerical windows. Stage 0 trains the reader on one randomly assigned purchase per row. Stage 1 uses independent seeds for estimating action effects. Common random numbers pair different readers. Chord uses signed spatial differences, slopes across time and differences of slopes. An even state controls how signed components are combined. Logits from eight transformed coordinate charts mix the predictions. The centered output is scaled separately from its uniform component. The seven controls remove features, change normalization or output scaling, remove chart averaging or replace the signed computation by a gated network. Each of eight seeds sees all eight arms. Balanced order places each arm in each run position once. All 64 paths use the same optimizer, batch 128 and checkpoints at 50 A800 seconds including setup and at 8,192 updates. These are exploratory budgets.

Run the tests, give each worker one visible A800 and provide the eight successful RIM lane logs in PREVIOUS. ROOT/panels contains the development files and ROOT/source is a writable directory on shared storage. Run the last command once after all workers finish.

```sh
python -m unittest reach53.test_rim reach53.test_rim_reader reach53.test_aperture
python -m reach53.aperture_linear ROOT/panels OUT
python -m reach53.aperture_fit ROOT SLOT PREVIOUS
python -m reach53.aperture_fit ROOT report OUT
```
