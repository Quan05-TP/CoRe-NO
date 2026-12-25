# Header corrections before field scoring

The fixed-force PDEArena test file 126488 at the revision in
[the reservation](RESERVE.md) has 25 episodes with only 14 stored
frames, unlike the older conditioned data. Indices 28–34 are outside
the file. Use indices **5 through 11 inclusive** for every episode
in all eight selected files, keeping the cutoff near 60% of the saved
duration. Check for exactly 14 frames, the 0.5 coefficient, monotone
times and 128 by 128 spatial dimensions and stop on any mismatch.
The file seeds are 126488, 142303, 153464, 234661, 350240, 403421,
429973 and 433343. Only HDF5 metadata was inspected to choose the
replacement. No comparison has been run on this group.

The first two PDEGym tiles of both archives are at offsets 10544 and
76080, below the old sampler's assumption of a 128 KiB prefix.
The [reader](pressure.py) uses the HDF5 chunk metadata API and checks
it independently against the raw leaf records. No case, readout or
time was changed in either wave archive.

The spherical test file 11 verifies the spatial dimensions r, theta,
phi in this order and inner radii 404.4, 541.4 and 724.7 solar radii.
These match the intended sub-photospheric range. All files still need
separate coordinate and time checks. Keep density in the recorded
units. The absolute scale is outside the familiar thermal range.
