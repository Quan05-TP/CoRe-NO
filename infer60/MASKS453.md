# H451–453 · Vary aperture before claiming an optimal position

[Original development operator](locus425.py) · [Screened validation split](probes433/sealed.json) · [Anchor runs](probes451/masks.csv) · [Every contiguous orientation](probes452/masks.csv) · [Alternate sparse layouts](probes453/masks.csv)

All comparisons in this note are exploratory. Images are from the screened 171 of 279 validation cases, using the earlier provisional operator learned on the H418 training prefix. This is a geometry stress test within one public archive, not an independent test or a universal design rule. The same full 1,800-sample history is available at every selected receiver. The estimator uses the fixed full-array step, the same .0003 shrinkage and 256 accelerated proximal iterations. No mask-specific gain or regularization selection. Receiver subsets are indexed in the order of the released active rows.

| Receivers | Layout | Distinct phases evaluated | Relative L2 | Central 64 × 64 |
|---:|---|---:|---:|---:|
| 32 | Full | 1 | .18479 | .17448 |
| 24 | Omit one contiguous arc | 32 | .24813 | .24491 |
| 24 | Omit every fourth | 4 | .24765 | .24732 |
| 24 | Omit two in each eight | 4 | .25303 | .25610 |
| 16 | Contiguous half | 32 | .46495 | .44267 |
| 16 | Alternate receivers | 2 | .45397 | .47224 |
| 16 | Omit four in each eight | 4 | .48942 | .52167 |

The initial four-slot H451 rotation by four positions repeats the same alternate and three-of-four masks. These repeats are one phase, not four independent samples. H453 includes both parities twice and all four distinct three-of-four phases. For the block-of-eight variants we measured four phases. The 32 orientations in H452 are distinct. All layouts use the **same** images. Never count the rotations as independent scenes.

At 16 receivers, alternating the sensors reduces whole-field error by 2.36% relative to averaging across contiguous halves. Conversely, retaining a contiguous half reduces central error by 6.26% compared with alternating. Even the worst contiguous phase in this comparison scores .44964 on the center, below the best alternating phase (.47161). The ordering can change with the target region and sampling rate. It need not be predicted by global sensor count or distance alone. This result motivates a prospective test of whether a region-specific information score can select a layout **before** seeing the withheld fields. The means themselves cannot demonstrate a learned policy, universal recoverability or independent generalization.
