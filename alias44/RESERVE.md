# Four new measured rooms

This is a prospective test of transfer across room recordings. H41
is training. H42 and H43 have not produced scores. The simulated
checks in this directory are still running. No signal sample from
the following measurements has entered model design, training or
selection. This is a new test, separate from H41 to H43. Freeze
the estimators and score before giving them any readings.

## ISOBEL

Use [the ISOBEL Sound Field Dataset](https://zenodo.org/records/4501339)
by Kristoffersen, Møller, Martínez-Nuevo and Østergaard (CC BY 4.0).
See [the project](https://isobel.dk/index.php/data-code/) and
[acquisition details](https://arxiv.org/abs/2102.06455). The original
paper reconstructs a different quantity. No claim of a standard
ISOBEL score. The present test uses the estimated impulse responses
at 48 kHz in the published coordinate and time reference. No use
of raw excitations or audio playback. Do not assume that all
room channels give simultaneous measurements of a live source.
Reconstruction concerns the response to a repeatable excitation.

Use Room B at 100 cm and VR Lab, Listening Room and Product Room at
130 cm. Include each of the two sources once per room. Use the center
20 by 20 with lower corner (7, 7) in one-based file indices X, Y.
Keep the native horizontal pitches, including different spacing by
axis and room. These pitches and source positions are unavailable to
the reader. Coordinate axes are in grid steps. No warping. The
[H43 columns](../design43/forward.py) use 28 potential exterior
positions and 16 central target sites inside an excluded 10 by 10.
All 44 positions exist in each of these eight cases. No interpolation
of missing positions. Each reading is one filtered scalar at one site.

At every position apply each of two causal 257-tap Hann low-pass
filters with unit DC gain. Use FIR windowed sinc at 320 Hz with
strides 16, 32 and 48 stored samples and at 860 Hz with strides
8, 12 and 16 samples. Use the original stored time axis. Do not
remove the filter delay, align peaks or drop silent windows. Let
the last observed instant be 512 + 48j for j from 0 to 127 in
zero-based samples. In stride units the prefix and queries cover
−4 to 0. Predict the signed change from +1 to +2 at all 16 target
cells. There are 6,144 overlapping windows. Treat each **room**
as a single unit across all sources, strides, times and filters.
Report early and late halves, filter and stride, each room, and
the room average. Sampling intervals or seed agreements with only
four rooms are inherently uncertain.

## Prior access

The archive has 39,177,489,615 bytes. Prior checks covered archive
and file headers, grid addresses, descriptions, measurement reports
and four MAT variable lists, one outside the retained patch in each
room. No values were used. The directory has 47,010 entries. SHA-256
over canonical JSON rows of name, length, compressed length, offset,
CRC and compression type in archive order is
`215baf929ca740e463795ca5783b603a564fca6361840897af6ae965c3544fce`.
Use ranged retrieval and check CRCs and content hashes individually.
Retain separate physical files for readings and undisclosed targets.
Stop on missing required measurements. Never condition inclusion on
the errors or on signal strength.
