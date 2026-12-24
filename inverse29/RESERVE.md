# Prospective H29 data reservation

H25 scores were known. H26–H28 model evaluation was incomplete and their
central targets were unavailable to model design at reservation. We use
the same deep response, the final signed increment in the central 4 by 4
of an entirely unobserved 10 by 10 block on a grid of 20 by 20. There
is no value from that block at any observation time. Raw sample
acquisition, interpolation and sealing are the curator's responsibility.
The [curator](sampling.py) retains the 333 eligible historical sensor
coordinates for the final five frames outside the hidden block locally.
Only the 75 specified by H25 Thermal1Now may go into the model packet.
No location, time step, solver ID, physical parameter, channel label,
other view of the same event or held-out observation may go with them.

## Two new data sources

**Seismic waves.** [Devito fields](https://huggingface.co/datasets/subsurfacegen/field-scale-dataset/tree/c612dc2255f6dc4a139bb667f12eaaedf61a8d3d)
have not been used in training or earlier decisions. They are full
simulated pressure fields in realistic media. The source is a filtered
Ricker wavelet and the boundary is absorbing with a free top.
[Extraction](seismic.py) uses both official test lists. Use all 100
test-in slices of 41 models (5 underlying model types) and all 80
test-out slices from **one** Penobscot model. The in/out labels describe
the archive split. Neither portion trains this algorithm. Use 3–6 Hz
and 3–12 Hz, positions 54,57,…,72 at 14 ms archive spacing, for a 42 ms
sampling interval. Horizontal coordinate first and depth second. Use
two centered square views 1.2 km and 2 km wide at 1.44 km depth in
the horizontal HDF5 tile containing the source, clipping at valid tile
edges. Use equal nonoverlapping bins. This is a pressure sensor task
in the volume, distinct from a surface shot gather.

Record 400 and 320 windows respectively. Average the two scales and
two bands within each slice when assessing uncertainty. Resample model
IDs jointly for the first group. The second group is descriptive at
the new-geology level. Report skill by band, scale and model type,
and paired differences. No filtering on arrival, signal strength,
estimated learnability or outcome. This use of public metadata for
placement is common to all competitors.

**Three-dimensional convection.** [pySDC data](https://huggingface.co/datasets/chelseajohn/FNOBenchmark/tree/2538b3f2ef09303295e62237d5c1c4a78c0772f4)
at Ra 100,000 and Pr 0.7. This is a new source, distinct from
the two-dimensional Dedalus simulations used in H22. The
[solver](https://parallel-in-time.org/pySDC/coverage/z_91faa57f8583c837_RayleighBenard3D_py.html)
orders u, v, w, temperature, pressure. The plate-adjacent profiles at
a corner agree with that channel order. Check all 2,401 input/output
pairs by exact equality of 1,024-byte exterior corner fingerprints.
They produce six contiguous runs at row boundaries 0, 489, 865, 1356,
1626, 2102, 2401. Do not divide into equal lengths or join the breaks.

[Sampling](plumes.py) fixes 16 disjoint seven-state windows in each
run. Each yields two horizontal temperature views averaging adjacent
planes 12–13 and 18–19 and two vertical temperature views at horizontal
indices 16 and 48 with upward bin ordering on the nonuniform grid.
This gives 384 windows across six independent simulation units at most.
Keep both orientations, both planes, and all times of each simulation
together in resampling. The windows and the four views are correlated.

The in-memory metadata and initial access checks on a few byte ranges
are data engineering checks. No test score or central field value was
used to pick times, geometries, frequencies, labels or architectures.

## Recurring families with new initial conditions

* [Layer](https://huggingface.co/datasets/camlab-ethz/Wave-Layer) and
  [Gauss](https://huggingface.co/datasets/camlab-ethz/Wave-Gauss).
  [Read](pressure.py) 288 per archive, zero-based 7956–8243, verify
  HDF5 chunk identity and check initial states against 4,792 preceding
  records across both archives.
* [Periodic wave](https://huggingface.co/datasets/XifengZhang/FM4PDE-pde-data/tree/f5407e93f3fcfef4dc569dee42996701f9ab55e4/wave).
  [Use](periodic.py) the next 528 test initial conditions 1056–1583,
  at the same final frame as H27 and H28. Fixed physical speed and a
  known generator make this a structured positive control.

Total 2,208 windows. Report these panels even if their results contradict
those on new sources. The primary comparison of new sources weights
the two physics families equally, giving half of the seismic mass to
the first group and half to the Penobscot challenge. Also give an
inferential macro excluding Penobscot and an equal-family average of
the three recurring waves with a separate score per archive. Confidence
in the small number of source systems must remain qualified. Prospective
uncertainty within a suite cannot support a population claim about all PDEs.
