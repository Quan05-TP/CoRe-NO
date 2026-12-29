# Census | Secondary audit of the candidate set

This diagnostic is specified before releasing any additional observations or outcomes. It uses the already trained Census model and no new fit. Run it **after** the main forecast is sealed. All reader outputs used here must agree with the sealed forecasts. These diagnostics are not alternatives to the primary test.

## Error accounting

In the two-dimensional candidate plane of the [reader](CENSUS_METHOD.md), the smallest error achievable by any *signed* combination can be obtained by projecting each response onto the plane. Its residual norm measures error outside the span of the two proposed components. For nonnegative coefficients, clip each signed projection to zero. For the bounded grid, evaluate all candidates exactly. With centered RMS loss this gives nested lower bounds in each observation window.

| Term | Definition |
| --- | --- |
| Outside the two directions | Error of the best signed combination |
| Opposite sign | Best nonnegative error minus best signed error |
| Amplitude and discretization | Best grid error minus best nonnegative error |
| Selection | Error of the fitted choice minus best grid error |

These four terms sum to the deployed centered error. Use the same denominator as the primary result. Record the best tied-gain and the unrestricted grid error and the exact loss of the unadjusted field. The tied gain search includes the origin and the unadjusted field. The oracle uses interior answers, so each comparison is a description of opportunity. The gap includes irreducible conditional uncertainty, and cannot be attributed solely to a poor training objective.

For both Reserve and Even, report distance, pitch, frequency of zero, frequency of unequal gains, conditional gain on retained windows and mean predicted and realized advantage over zero. Separately compare against matched-frequency randomized allocation, retaining the cost of moving away from Even. For the oracle reconstruction comparison evaluate the same purchased values. An oracle over both possible purchases and reconstruction gains would conflate two different sources of error. Check every reported panel and keep the statistical unit and bootstrap seed from the [main study](CENSUS_METHOD.md).

## Integrity

Read only the frozen pilot, ordered extras and checksummed model for reconstruction. Replay full packets in the same batch shapes used by the sealed prediction stage, compare with sealed predictions, then pool window losses with the committed target. The same analyst controls all stages. The comparison does not imply that a new predictor has been independently replicated.
