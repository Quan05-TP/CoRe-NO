# H178 · Repeated baseline set and experimental bookkeeping

[Reservation](RESERVE175.md) · [Inventory](survey175/inventory.json) · [Counts](survey175/census.csv) · [Overlap](survey175/overlap.csv) · [Shared initials](survey175/shared.csv) · [H176 manifest](probes176/sealed.json) · [H178 manifest](probes178/sealed.json)

The four first-shard panels contain 600 trajectories each and two requests per trajectory, with distance 14 only. There are 345 publisher-test recordings. No repeated inputs in 194 comparisons. There are no shared initial fields across panels or with the earlier short release. These are additional records of the same public construction. The previous 398 columns are sealed but the H175 answers are unopened. The same earlier H53, H117, H118 and H145 weights are used, with the unchanged time and step budgets. Compute is distributed in 300-row chunks. The shared runtime in the log sums over the two half-panel fits. Never multiply that runtime by the slot count when auditing cost.

| Record | Digest |
|---|---|
| Inventory | `da899538e6c50eb195dbd84edd2ac530011b07ac84490b6148561647fb1d9b15` |
| H176, 341 inputs to comparison | `9ab508f70d57cfa83c43c016cde040a268c3b14b66c6068526112ede576a658d` |
| H178, 57 additional columns | `57b4299e9cc30f30cc3ed5d831c19d987b621e889c70276addea08e0dea54768` |
| H175 archive | `20156129a1b23aa4d29bab6d02c6a9d66408e42114134325d617adc89d1d64c0` |
| H176 archive | `b816bf2ad24a790f7adc1e6c815da6007b33ac4961368e98a7833f7139fad45e` |
| H178 archive | `6bf9b53d9b15eb1beada739e39213bff764a5c8913cae60328b952e1145d9a5a` |

## Development chronology

[H177](REPLAY177.md) and the [midpoint experiment](midpoint177.py) use the **opened H173** records. We looked at their fully observed fields, spectra, generator descriptions and high-regime errors. We also examined the power in the first several spatial harmonics of the initial conditions on H173. The four families share exceptionally smooth starts, even when small scales form later. The [first rough nonlinear inverse](engine179.py) uses this fact, the equations and the periodic structure. H179 tested 16 of the opened recordings per family and regime, with two requests each. The high-regime H179 losses are .0000092 for Heat, .031346 for Reaction, 1.187345 for Burgers and .021780 for Navier. Every one of those 192 recordings was routed to the matching candidate family by an early exterior regression. This is a very specific test of a known operator library.

A fifth successful text consultation with Carbon High, after a timeout, suggested competing the nonlinear laws on smooth starts, fitting the initial field and profiling over time with stability precautions. Our independent work was already testing midpoint derivatives, the smooth initial support and nonlinear propagation. The advice does not supply a rank proof. Repeated measurements at 33 positions need not constrain 49 spatial modes. Even if 66 scalars are observed, the two frame matrices could be proportional. We did not use the suggested scalar target, ground-truth horizon narrowing, multistart adjoint or fixed mismatch floor. The signed last change on all 16 pixels is the unchanged target. Only an abstract problem and aggregate information were shared.

H180 compares eight resolutions and early fitting windows on the same 48 development Burgers records. The initial spectrum is inferred from the first observations and the last measurement time is profiled. Longer fitting windows at modest resolution can bias the rates, because the trials and the field no longer contain the same scales. The eight high-regime errors are .5350, .0484, .0161, .0950, .6920, .0276, .4461 and .0158. The two best modes fit the earliest part, then evolve a nonlinear field on the full grid. The third uses a 48-grid fit to the first transition and the eighth includes a 128-grid refinement on the first two. These outcomes motivated H181. They are development evidence only.

[H179 results](probes179/all.csv) · [H180 results](probes180/all.csv) · [H179 evaluation](dev179.py) · [H180 evaluation](dev180.py)

H179 archive SHA-256 `15914c35f6f7d2c715a0805da74a3babab243d2031e7434f8f49e460f66eb867`. H180 archive SHA-256 `437863e2986dfe9ccc7730c649752191585c2a6d5d2e746810defb7148719a1c`.
