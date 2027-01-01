# H189–H192 · Frozen controls and independent-request checks

[Shifted controls](probes189/sealed.json) · [Temporal controls](probes191/sealed.json) · [H185 predictions](RECORD190.md) · [Audit](audit192.py) · [Measurements](probes192/stats.csv)

The initial-spectrum shift has 192 frozen blocks, each containing 341 columns. The distinct data source has 48 blocks, also with 341 columns. These include eight training replicas under each of two budgets, 12 and three panels respectively. All histories were recomputed. H191 transfers the networks in their original local template order and uses the new locations to obtain the observations. The old models do not receive a newly learned grid encoding. Their inductive bias can be mismatched.

On the already opened H173 development cases only, perturb one batch member of a two-request pair and exchange their positions. The remaining answer for the other request differs by at most 5.1e-13, with identical width weights. A second test perturbs every entry of the query by independent Gaussian noise of standard deviation 1e-4 times the empirical standard deviation of the two query packets together. Only this artificial stress generator pools the packets for the perturbation scale. The history is clean and no model receives the scale. The errors shown are a single seeded stress realization on 200 recordings per panel.

| Panel | Clean | Perturbed | Fixed correction, clean |
|---|---:|---:|---:|
| Heat | .00002747 | .00020426 | .00002747 |
| Reaction | .00241953 | .00240026 | .00350818 |
| Burgers | .00439513 | .00463956 | .00687331 |
| Navier | .00009694 | .00368389 | .00036011 |

Small relative query perturbations can dominate the recovery error even for very smooth data. H185 has not established robustness. The slight decrease in the reaction error is not evidence that noise is beneficial. H192 does not inspect either H188 response collection.

| Item | SHA-256 |
|---|---|
| Shifted control seal | `98e7c7f6a19debd26e694650ad84f63b008c5c72a723ee6c87bd7f611ec9d71c` |
| Temporal control seal | `d6edcfe513fc05599ea1c7f71ff0c03d0d3b04c253b89f5493d27a9f996fddaa` |
| H189 archive | `ec24fea9a2fa3bc0eee285e498177ea4588255415ee184f79232882d53662c8c` |
| H191 archive | `b37e728d3d2dc283883dd7e2fb65d9486ba7fd08613e77d1357580a4750c4252` |
| H192 archive | `b4f44defbb35ffc290c1ce0417fe36f199a42d20a1a5c62f4d318c9bd2c747e3` |
