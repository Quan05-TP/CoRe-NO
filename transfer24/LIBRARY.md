# Shared learned library

Train four estimators of the thermal response on the
[arm-independent simulator](PROPAGATION.md) and its fine-grid
variant. Use all 2432 fit trajectories, with 128 additional
fine trajectories in each of development, calibration and
check. Other calibration procedures may use the other splits,
but never train these networks on them. The library has no link
to the new evaluation tranches. Weight selection uses the best
mean central RMSE on the same development split of 224 trajectories
assessed every 256 steps with identity orientation.

* Each of eight replicates uses four three-hidden-layer width-160
  MLPs with 235 outputs. Each network has 12,288 updates of 96
  windows and a 220 process-second ceiling including development.
  Report realized costs. A job hitting the ceiling fails the
  protocol. Reusing weights across methods requires allocating the
  same full costs to each of them.
* Each training draw chooses a trajectory, history cutoff, two
  reflections and a periodic shift. No channel in the interior or
  future is an input. The readers share the same input dimensions
  and 75-value limit. The direct model is trained on 16 labels only
  with dormant extra heads. The supervised profile also learns the
  remaining values of the unseen strip. The missing-data model
  trains with the [six omissions](instruments.py), a pilot-only
  condition and sensor subsets arising from the reflections.
  The fourth learns to predict the missing exterior in addition to
  coarse and fine components and the temporal gradient.
* Use all readings at inference and average predictions across the
  four reflections as a strong control. For the fourth network we
  also compute what would have been predicted without each group,
  including its expected exterior. Those predicted exterior values
  can be compared with what was actually observed before deciding.
  Removing a receiver excludes it from standardization too.

### Screening results

Coarse training only, validation on the union of coarse development
and the development draws among the first 192 groups of the refined
simulations. One seed 248944, 4096 updates. On the refined calibration
subset the direct model with reflections recovered 14.63 and 18.88
percentage points over zero. For the profile these were 13.93 and
18.66. Joint recovery with the multiscale loss gave 14.37 and 16.65.
The pilot alone in this last model gave 2.63 and 3.45. These are
development numbers, motivating a genuine direct reader in the
comparison.

### Commands

~~~sh
for mode in Twelve Thermal1Now
do
    python -Bm transfer24.relay OUT "$mode" 12288 0 1 2 3 4 5 6 7
done
~~~

Use one BLAS thread. [Code](relay.py) records validation losses,
cost, seed and the SHA-256 of every set of fitted weights. The
[sparse acquisition](FRONT.md) is common to all of the readers.
