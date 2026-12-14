# Verifying a completed 423-run experiment

This is an offline verification path for the fixed full experiment. It uses Python 3.11 and NumPy. Run the exporter on the machine that holds the work directory. Run the other checks on a copy of its ZIP in a private analysis directory.

    python -B zero423/audit/export423.py experiment
    python -B zero423/audit/audit_result423.py analysis/results423.zip --sha256 "$DIGEST" --all
    python -B zero423/audit/sensitivity423.py analysis/results423.zip --sha256 "$DIGEST"
    python -B zero423/audit/diagnose423.py analysis/results423.zip --sha256 "$DIGEST"

Here `experiment/results/rolling.json` must be complete. The exporter writes `experiment/results423.zip` without overwriting a different export. Record the printed SHA-256 independently, transfer the ZIP to `analysis/` and set `DIGEST` to the recorded value. Keep the archive private unless the underlying data terms permit sharing group errors and validation histories.

The audit checks the frozen schedule, fit and scoring receipts, pilot table, metric rows, reference selection and 10,000-draw bootstrap. The program accepts the two exact source maps for the original deployment and the LF checkout of commit `93497db`. They differ only in line endings for `run.py`, `engine.py` and `episodes.py`. Each experiment must retain its own complete original freeze and manifest. Changes to the training code, fitting settings, task inventory or split sizes require a separate audit definition.

The sensitivity script reports centered paired bootstrap tests with Holm correction across the three main contrasts. The diagnostic script writes or replaces `methods423.csv` and `contrasts423.csv` beside the archive. A fit's training time appears again in each view that reuses it. Count the fit only once when totaling cost. For XC the test error is in physical units. Airfoil coverage uses the full spatial domain even when the primary error uses its core.

Positive reductions favor P. The primary baseline minimizes mean validation error among external methods. The explicit context subgroup and S and I comparisons are supplementary. Test rankings help identify differences between validation and test conditions. They do not select the reference. The bootstrap conditions on fitted weights and selected references. Groups are anonymized and the ZIP omits predictions, data and weights. Verifying those inputs and the independence of groups requires the original work directory.
