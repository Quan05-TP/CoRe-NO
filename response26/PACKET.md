# Supplemental program identity

One train, prediction and scoring packet for [the decision](DECISION.md).
A line is the lower-case SHA-256 of the file, two spaces, the relative POSIX
path and LF. Sort by relative path. The manifest is hashed as bytes.
The independent [screening tables](development/README.md) are provenance
only. No historical field or local credential is included in the packet.

* Program manifest [pins.sha256](pins.sha256) `930181fe381282fbbfedd16a8d35df4248fe17e3514ea6a40faf4df029ddc5f1`
* Deployment archive `7434cbf972f62d674b5f9d95c86b0fd2facb9436fc31d8d62375d0bf1a51b9b5` (371163 bytes)
* Exterior-only archive `852a0ca7799991911fa71bc97d7abc0dae85d1210a39373320389a8850e2fbc3`

Build with `python -m response26.packet OUTPUT.zip` from this checkout.
Use the training, prediction and loss stages separately. The shared H25
weights are read-only inputs. Publication of commitments precedes scoring.

The deployed arrays.json had CRLF line endings, while the corresponding
Git blob has LF. The archive builder tries both only when needed and
accepts only an exact per-file hash match. The execution and scoring
sources remain unchanged.
