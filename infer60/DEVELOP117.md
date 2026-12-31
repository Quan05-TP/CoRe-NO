# H117 · Can the response use the order of historical windows?

[Model and restrictions](RECOVERY117.md) · [Chronology controls](review117.py) · [All paths](probes117/fits.csv) · [Validation](probes117/selected.csv) · [Development scores](probes117/neural.csv) · [Macro estimates](probes117/macro.csv)

The inference budget is one exterior history of 4,060 scalars and 75 measured scalars at the current request. The same 12 development systems used in [H111](DEVELOP111.md) are considered here, including six simulations. Source validation selects one rate per reader and clock across all eight training replicates. The table reports equal means of ratios of summed spatially centered patch RMS errors to summed target RMS. Smaller values are better. The three source budgets share a training path. The time clock is capped at 162 seconds for each seed and rate, fixed uses 24,576 updates, and early selects among five fixed checkpoints. The 179,350 parameters and minibatch size of 64 pairs are the same across the six refits. Some branches are masked.

| Reader | Far time | Far fixed | Far early | Near time |
|---|---:|---:|---:|---:|
| Current117 | .95567 | .92288 | .89681 | .40137 |
| Even117 | .94491 | .91758 | .89820 | .39669 |
| Permuted117 | .95524 | .92603 | .86861 | .40362 |
| Attention117 | .87459 | .87324 | .87324 | .40127 |
| State117, signed branch disabled | .85349 | .84970 | .84970 | .39651 |
| NoPair117 | .94124 | .90915 | .88439 | .39733 |
| Reverse windows after training | .95588 | .92302 | .89680 | .40127 |
| Shift order after training | .95235 | .92238 | .89798 | .40147 |
| Static field before signed update | .94625 | .91652 | .89244 | .40079 |
| Learned blend alone | .83927 | .83868 | .83845 | .38129 |

The last four rows reuse Current117 weights. The learned blend includes seven candidate estimates (one is the frozen H53) selected by exterior performance and learned logits. It is not a plain average. The signed branch can respond to a change in ordering by construction. The near equality of average prediction errors after reversal gives no evidence of accurate signed propagation. It does not imply that two predictions are identical on individual requests. The short-gap setting likewise favors the learned blend. The far discrepancy grows with longer training. Increasing the time budget for this loss is unpromising.

H117 and H111 share the raw source records. The training feature hashes change because H117 appends the frozen H53 outputs. The separate matched six-baseline comparison is H118. Source selection SHA-256 `166aebd69f7d7bcdd6d1d6603d3e9ae8b6c095cfdec64183a8766de1f3b7b164`, cluster summary SHA-256 `3f0408991b9db1393bf88c3fa89e4bfea5d194bc3f52f2954f22e214ecfc700f`. [Manifest](probes117/manifest.json).
