# Does the acoustic discretization explain the whole delay?

We kept the incident field, density, grid, sampling interval and substep count fixed within each quadruplet. The geometry and initial pressure come from the **training generator**. These are independent CPU simulations at the same three resolutions, with 48 ordinary and 48 channelled draws at each resolution, including recurring seeds across resolutions. None is a held-out trajectory.

We compared the previous directional split (`source`), a two-layer ghost treatment (`ghost`), limiting via a traveling-wave projection (`normal`), and transverse fluctuations with no directional splitting (`joint`). See the [classic finite-volume formulation](https://github.com/clawpack/classic/blob/master/src/2d/flux2.f90), [acoustic transverse Riemann solve](https://github.com/clawpack/riemann/blob/master/src/rpt2_vc_acoustics.f90), [solver options](https://github.com/clawpack/pyclaw/blob/master/src/pyclaw/classic/solver.py) and [public maze setup](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_maze/blob/main/generation/acoustics_2d_interface_maze.py). Our PyTorch implementation probes sensitivity. It does not reproduce a specific release bit for bit.

For grid size N and output interval 2/101 we take ceil(N × 2/101 × sqrt(e) / .83) substeps, judging only runs with a maximum directional Courant number below .84. After about 50 output frames we average to the 20 × 20 grid. We compare the 4 × 4 center's first temporal differences for the five common time intervals, keeping one additional difference at either end of the reference to allow time shifts. Relative error divides the pooled RMS difference by the comparison signal's RMS.

| Grid | Medium | Source vs joint, relative | Same-time cosine | One earlier | One later | Normal vs joint, relative |
|---|---|---:|---:|---:|---:|---:|
| 160 | mixed | 6.29% | .9980 | .8740 | .9167 | 4.31% |
| 160 | channels | 6.54% | .9979 | .8298 | .8691 | 6.34% |
| 200 | mixed | 5.19% | .9987 | .8681 | .9054 | 3.38% |
| 200 | channels | 6.87% | .9976 | .7811 | .8323 | 6.69% |
| 260 | mixed | 3.91% | .9992 | .8666 | .8959 | 2.20% |
| 260 | channels | 4.31% | .9991 | .8084 | .8325 | 4.12% |

All six pooled comparisons prefer zero shift. Transverse treatment changes the waveform substantially in the channel case, despite small angular deviations. A full-frame error in H15 cannot be attributed to the direction split on this evidence alone. Local delays, small-amplitude components, resampling, geometry mismatch and the learned propagation still need separate tests. The results do not identify the correct discretization in a new medium. We kept the faster training simulator and included direct cross-depth phase tests on the independently generated public trajectories.

[Complete sensitivity table](long_scheme.json)

```bash
for n in 160 200 260; do
  python -m observatory.h18.finite numerical "$n" 12 1823211 1823613 1823751 1824087 1824511 1824953 1825277 1825721
done
python -m observatory.h18.finite numerical measured.json
```
