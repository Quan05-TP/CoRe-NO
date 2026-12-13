# Baselines for the shared observation protocol

These are compact PyTorch adaptations. No upstream weights are loaded. They support controlled comparisons in this pipeline. A run of an adapted model does not reproduce a published number. Reporting a native benchmark requires independent verification of preprocessing, optimization, split and metrics using the authors' code.

## Interface

Use build_baseline(method, din, dout, width=64). Pass x[B,M,D] and q[B,Q,2] to forward with an optional ctx dictionary containing source-only x[B,S,M,D], q[B,S,K,2] and y[B,S,K,C]. The first two columns of the observation tokens and both query coordinates must be normalized to the unit interval. Provide explicit observed tokens with at least one payload column. Padded measurements count as real observations. Do not append them.

For DK, NP and CF call model.loss(x,q,ctx,y) during training. Other methods use the shared supervised loss. Evaluation uses model(x,q,ctx) for all methods. Only DK, B, ICON and NP use explicit cross-instance context at inference. Other models learn from the same permitted source labels during training. Keep context fixed across chunks of one prediction. Inputs must never contain hidden test measurements.

## Scope

| Key | Adaptation and limitations |
|---|---|
| F | Fourier neural operator. Bilinear scatter, occupancy, padding, three spectral layers and coordinate interpolation. |
| C | Convolutional neural operator. Encoder/decoder with oversampled activation and bicubic antialiased projection. Different filter from the reference implementation. |
| G | Geometry-informed neural operator. Learned four-edge graph integrals on input and output and a Fourier stack on an auxiliary grid. |
| GF | Geometry-conditioned Fourier model for airfoils. Cartesian nearest-wall features, normals, signed offset and near-wall velocity damping. This does not implement GP-FNO's body-fitted mapping or its complete physics loss. |
| V | Voronoi CNN. Closest measured value, displacement and occupancy as inputs to dilated convolutions. |
| T | Transolver-style soft physical slices, attention and deslicing. Cross-attention readout keeps distinct target queries independent. |
| SE | Senseiver-style latent sensor cross-attention with two latent attention layers and coordinate decoding. |
| D | DeepONet with an unordered set branch and a continuous positional trunk. |
| MIMO | Multiplicative branch fusion with separate channel groups and a multi-output trunk. Groups use up to four contiguous channel partitions rather than the authors' modality-specific subnetworks. |
| DK | Learned finite-rank deep kernel conditioned by a source residual solve. Optional source footprints use equally weighted quadrature with shape [B,S,K,J,2]. Outputs share a kernel. Rank follows width. |
| NP | Attentive neural process with Gaussian field latent. Training uses a variational objective. Evaluation uses the latent prior mean and does not condition on evaluation labels. |
| B | Basis-to-basis operator with learned dictionaries, regularized coefficient recovery and a similarity-weighted context correction. |
| ICON | In-context cross-attention over compressed source pairs and a target prompt. |
| LANO | Latent autoregressive decoder over eight spatial summary slots. A stationary adaptation for airfoils with sparse supervision. It does not reproduce the authors' full multi-stage training. |
| CF | Conditional flow matching with spatial Fourier noise. Reports the average of four fixed antithetic samples integrated by eight Euler steps. Increase sample count for probability scores. |
| PG | Process-guided LSTM variant with positive diffusive mixing of learned profiles. Uses a normalized-depth diffusion step. No physical lake simulator, density inversion penalty or physical heat budget is implied. |
| CORE | CoRe-NO-style screened dual flux projection on a 32-node depth chain using a Transolver backbone. Background learned from source data. Omits the historical PDE cache, OOD calibration and ensemble. |

Set grid_size=128 for PDE-OBS on methods exposing the attribute. Grid interpolation is an input/output adapter. Report its effect on high-frequency reconstruction separately. Airfoil GF assumes [x,y,wall,u_in,v_in,nx,ny,tap,p] with raw flags and unmodified normal signs. PG and CORE use the second query coordinate depth/(depth+10). PG consumes the time series in chronological order.

Run python -B test_baselines.py -v in this directory for single-thread CPU smoke checks. They exercise one optimization step, query splitting, support permutation for conditional methods, scalar endpoints and bfloat16 autocast. They do not measure accuracy or GPU runtime.
