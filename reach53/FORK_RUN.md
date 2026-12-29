# Reproducing the midpoint and history decision

[Locked comparison](FORK_TEST.md) · [Policy](fork.py) · [Training](fork_fit.py)
· [Decision and reveal stages](fork_blind.py) · [Analysis](fork_score.py).

Build the new archive using `python -m reach53.fork_data WORK/h53/fork MODE` with
the same prior evidence tree as [WITNESS_RUN](WITNESS_RUN.md). Modes are header, public,
thermal and assemble. Manifest SHA-256 for this run is
`30a9787b3d7b98f9fde25a81e9379640f671fb702e9ab92878c0d9e5f43d22ae`.
200 unique initial pressure fields, none matching 2,427 earlier hashes. The two
controlled refinement checks reached maximum relative discrepancies of 0.000012
and 0.00990 in the increments. In Thermal there are six distinct starts in 70
records, of which 31 had earlier matches. All 70 measured blocks differ. Thermal
remains a diagnostic, outside the primary claims.

Use separate folders. Only *Public.npz, *Sources.json and manifest.json go to DATA.
Initialize empty TRAIN and BLIND folders. As in [WITNESS_RUN](WITNESS_RUN.md) use
the main BASE for reader weights, one visible A800 per S, slots 0–7 and the log
path of the preceding run for PREVIOUS.

```sh
python -Bu -m reach53.fork_fit TRAIN S PREVIOUS BASE >TRAIN/laneS.log 2>&1
python -Bu -m reach53.fork_blind BLIND S TRAIN DATA BASE >BLIND/laneS.log 2>&1
```

Once after all eight orders are finished, run
`python -Bu -m reach53.fork_blind BLIND lock TRAIN DATA BASE`. Commit the
printed LOCK before providing *Options.npz in EXTRA. Run the purchase once per S.
Commit the result of seal as SHA before making *Answer.npz available in ANSWERS.
Only the last command can read the answers.

```sh
python -Bu -m reach53.fork_blind BLIND purchase S TRAIN DATA BASE EXTRA LOCK
python -Bu -m reach53.fork_blind BLIND seal TRAIN DATA BASE EXTRA LOCK
python -Bu -m reach53.fork_score OUT BLIND TRAIN DATA BASE EXTRA ANSWERS SHA
```

Each seed simulates 307,200 records, with the same pairs of analytical and numerical
examples for all selectors and readers in that seed. Normalize each training loss
and movement by the same scale estimated from the first 50 values plus a small
source-unit floor. The clock-only control sees timing and array coordinates. The
power control also sees a few summaries of measured values. NoCross replaces one
interaction by squared features and retains shared nonlinear processing. Movement
predicts the difference in the two predicted deviations from zero. This rule
deliberately ignores target direction. Source selects one constant per gap and spacing
using total realized centered losses on source episodes. HardVote uses hard labels
weighted by the predicted-field difference on source, Win uses unweighted hard
labels, EqualWeight uses soft labels without the movement weight. NoMeasure omits
the size regression head from the loss.

The relative sign of predicted leverage is evaluated before calibration to target
cases. A correct direction when both changes have negligible size is not evidence
for valuable measurements. Keep cost, empirical action frequency, loss and movement
calibration together. The permutation reference uses the exact expectation over
all assignments with the same action counts, within panel, layout and seed. It is
a diagnostic and not an additional trained policy. The two time budgets for a
given reader use distinct source outcomes, hence 8 × 2 × 2 × 12 = 384 new fits.
In the ledger sum source time once per slot and outcome generation once per bank.
