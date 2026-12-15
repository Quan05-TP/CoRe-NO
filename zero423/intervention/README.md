# Paired source responses for zero-interior reconstruction

The experiment tests whether fitting *changes* between matched sparse source
fields helps at fixed model capacity and fixed training work. Every prediction
uses one target's permitted external inputs. No target pairing, identity or
interior measurements enter the predictor. We fit independent weights per
split. The contrast principle is shared. Physics and geometry priors differ.

For errors e at matched spatial points, optimize the field loss plus a
weighted loss on e_i − e_j. In CH the shared background cancels, so we form
the difference before adding the background. Each Direct arm uses the same
architecture, initial weights, physical constants, matched examples, query
locations, optimizer, validation schedule and arithmetic as Paired. Only the
difference weight changes to zero. The two arms take alternating turns going
first on one GPU and are timed separately with synchronization. Wall time
excludes shared sampling and validation. This controls training work within
a pair. The historical methods use other priors and different compute.

| Split | Shared model and matching | Other strong references |
|---|---|---|
| CH | Pre-command plate sensors, commands, thermal diffusion Green function, bounded transport gain. Two programs per initial state | Zero change, untrained physics, previously frozen Guarded, CF, NP |
| AR, AA, AG | Identical pressure panel for velocity and pressure, transport model for eddy viscosity. Match similar contours and nearby lattice locations | Same pressure panel with historical GF viscosity |
| LDC | Cubic trend and residual with fourfold rotational prior. Match early drive histories | Geometry |
| HX | Cubic trend and reflection-aware inverse distance extension. Match flux and inlet conditions | IDWRidge |
| LK | Weather-driven thermal stratification. Match the same station, lake and depth | Frozen MIMONet |
| RP, RW | Diagonal sine transfer, 64 sparse exterior source labels and full input field. One normal-equation solve per arm | Direct modal regression |

Only CH has randomized paired interventions. In the observational splits,
differences need not be causal. In RP and RW the equation and geometry are
fixed, but the input is an entire field. Report these as separate linear
operator diagnostics. Each uses a 32×32 withheld center on a 64×64 grid.
The training files contain complete fields. Only 64 exterior labels enter the
estimator. Full source spectra were inspected when choosing a basis, so these
controls are exploratory and cannot establish blind sparse model selection.

## Design and inference

Use three seeds 13, 29, 47, AdamW with 5,000 steps and batches of eight on
each non-linear arm. Freeze all 27 split-seed blocks before scoring. Generate
a third CH cohort of 32 independent initial states with the existing simulator,
16 ID and 16 OOD. Two co-primary tests compare Paired to Direct on this cohort
at 32×64, full-field standardized RMSE and physical RMSE of the field change.
Use 10,000 paired bootstrap draws stratified by ID/OOD, holding all fits fixed.
Apply Holm correction within the two tests. Require improvements on both to
claim a joint benefit. Report the pure physics comparison even if it wins.
Compare six retrospective field contrasts with Direct as a separate family.
Other tests are diagnostics, including two higher resolutions of the same
thermal trajectories. The airfoil splits overlap and do not represent three
independent physical systems.

## Reproduction

From zero423 run the following with the original campaign and the previous
universal run in separate, read-only input directories. The runner checks
their frozen digests. Use the staged source files from the previous run and
include followup/geometry.py, universal/guard.py and intervention/. Use a clean
LF checkout on Linux. The empty package markers under followup and universal
match the previous deployment. For a fresh checkout, the following archives
all the runner's source directories. Put SOURCE_ZIP outside these directories.

```sh
python -B -m unittest discover -s intervention -t .
python -B -m zipfile -c "$SOURCE_ZIP" *.py cht universal followup intervention
python -B -u -m intervention.run "$OLD" "$UNIFIED" "$OUT"
python -B -m intervention.audit "$OUT/results.zip" --sha256 "$SHA256" --original "$ARCHIVE423" --deployment "$SOURCE_ZIP" --out "$TABLES"
```

Use a fresh output directory. The runner requires four A800 devices. Existing
completed blocks are usable only with the exact same design. Review state.json,
freeze.json and the final results.zip checksum. The original campaign stores
historical checkpoints and evaluation scores separately. Data, weights and
machine-specific connection details remain outside the repository.

Here SHA256 is the digest printed by the run, ARCHIVE423 contains the original
score receipts and SOURCE_ZIP is the exact staged code archive. For a new run,
retain a copy of the files used to compute design.json at those relative paths.
The audit checks the files listed by the design. It writes per-arm budgets,
paired comparisons and a compact key table. Extra diagnostics break down
standardized errors by channel and omit one training seed at a time.
For each thermal pair with errors a and b in physical units, the mean squared
field error equals the squared error of the pair mean plus (a − b)²/4.
The reported upper bound on field improvement holds that mean fixed.
These diagnostics do not alter the frozen hypotheses or checkpoints.
