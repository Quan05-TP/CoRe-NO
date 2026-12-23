# Additional sparse-inference comparisons

These are independent implementations for the 75-scalar task. No
architectural result here should be read as a reproduction of a published
leaderboard. The named controls share representations or learning
principles with the cited work. The exact grids, time convention, data
splits, normalization, supervised targets and optimizer differ.
All methods receive only one allowed sensor history at inference.

* **Adapted.Recurrent** uses the LSTM, Fourier coordinate embedding
  and shift-modulated Fourier multi-component implicit decoder
  proposed in [STRIDE, Sec. 2](https://arxiv.org/html/2602.04201v1#S2).
  Two recurrent layers summarize five masked records. The spatial
  coordinates are augmented by the midpoint of the target increment.
  Trainable coordinate projection, three modulated hidden layers,
  fixed sinusoidal features, and a scalar output at each point.
  A single 16-vector forecast and a dense 500-vector training view
  are taken from the same decoder.
* **Adapted.Voronoi** uses the measurement embedding and the
  spatial-branch/time-trunk factorization of
  [FLRONet, Sec. III](https://arxiv.org/html/2412.08009v1#S3).
  Assign the nearest observed value and its distance on a 20 by 20 grid
  at each available time. Apply four blocks of a small FNO. The trunk
  uses Fourier features of the lag from the target to each record.
  Take a dot product over channels. Our branch encodes the five records
  jointly. We predict signed increments at five times on this grid.
* **Adapted.Grounded** borrows the complete-context teacher, grounding,
  masking and variance objectives of
  [SCOPE, Sec. 3](https://arxiv.org/html/2609.36527v1#S3).
  A record for each of five sampled frames and each of five target
  increments gives ten temporal tokens. The online transformer processes
  the measured tokens and empty target slots. A predictor receives
  availability embeddings. The shared decoder reconstructs the hidden
  changes. On dense training rows also encode the observed and full
  target tokens with both a temporally averaged teacher and the online
  encoder. Predict all teacher tokens. Use the shared decoder to ground
  the full view in the field. We use fixed auxiliary weights and
  time-token representations in place of the paper's adaptive gradient
  caps and spatial patches. Teacher weights are initialized from the
  encoder and updated after every optimizer step with coefficient 0.008.
  No teacher target, teacher inference or test-batch statistics are used
  to construct a forecast.

The dense models have the same access to numerical labels including
neighbor pairs and the same base loss as the proposed models. The
teacher uses additional losses on those same labels. All preparation,
auxiliary work and validation for a neural reader count toward its
training allowance. The measured number of updates, the equal-update
checkpoint and parameter counts are important parts of each comparison.
