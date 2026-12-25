# Two additional room acoustics diagnostics

This reservation follows the H29 development checks of the interaction
and modal heads. H30 scores are unavailable and H31 has not been
launched. Both providers below are separate from all prior development
and assessment sets here. We examined the papers, a directory index,
channel and array metadata, and microphone and source positions. No
impulse response was used to pick sites, bandwidths, times or models.
Do not select times on measured peaks. Keep all cases from the design,
even if the source is off, silent, outside the array, or aliased.

## Measurement and score

Take the lower 20 of the 21 points on each axis of the planar measured
array. For the simulated rooms take the central 20 by 20 in y and z on
the plane at x index 11 (zero based). No spatial interpolation. We
only need 108 distinct spatial sites, including 40 for a hidden strip.
Filter every recorded microphone with a fixed causal low pass FIR
(Hann window, unity DC gain, scipy.signal.firwin). Report a scalar at
the last sample, never use a sample after that time, never smooth across
microphones. These are **instrument-filtered** scalars. Count each as
one transmitted value. Time support of a filter overlaps between
reports. This is not a budget of 75 raw ADC samples.

Use the same seven-frame problem, centered 10 by 10 missing region,
75 exterior Thermal1Now values through frame four and the central four
by four increment from frame five to six. For phase analysis retain the
target strip as in H31. Only the curator sees time, source and geometry.
No normalization, volume or delay estimated across test cases. Pool
per-window spatial RMSE within each panel and give the two strides
separate results too. Measure skill relative to zero change. Also
report temporal mean vs complex mode, center vs face, and incident
vs reflected contributions by predeclared index ranges where possible.
Keep recorded and simulated rooms separate. These are two stress tests,
never a second opportunity to select a nominee on the first reserve.

* [SpaDenRIR](https://zenodo.org/records/21618947), Matthesen et al.,
  CC BY 4.0. Room files 000 through 031, all five sources, at 48 kHz.
  Image-source simulation. Use a 25-tap 5500 Hz instrument.
  Take the rounded nominal source-to-tile-center propagation index
  at 343 m/s **only from coordinates**, plus offsets 12,24,...,192
  measured in raw samples for the observation cutoff. Strides 3
  and 5. This range covers different fixed latencies without measuring
  one. Report earlier and later offsets (first eight and last eight)
  without assuming a pure incident or reflected wave. Total 5,120
  windows. Resample whole rooms, including all sources and times.
* [MeshRIR v1.3](https://zenodo.org/records/25231266), Koyama et al.,
  CC BY 4.0, S32-M441 numpy archive, all 32 loudspeaker positions,
  48 kHz, 5 cm spacing. Use a 41-tap 2400 Hz instrument. Cutoffs
  8192 + 16k, k from 0 to 47, and strides 5 and 9. These bracket
  [the example times for the other array](https://arxiv.org/abs/2106.10801).
  There is no assumption of identical latency. Break out k below 24
  and k at least 24. Total 3,072 windows in a **single measured room**.
  Preserve dependence across all source positions. This is descriptive
  field evidence, never 32 independent rooms. Use the recorded positions
  to reconstruct the grid. File number alone is not spatial order.

If a file has nonconforming metadata, provisionally stop that panel and
record the discrepancy. Do not drop individual files or times based on
an outcome. Range reads verify extents and record digests. For ZIP
members verify the CRC and unpacked size. No raw data enter Git.
