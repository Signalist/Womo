# Coupling with limited variance inflation

The question is how quickly unchanged inverse-probability weights can recover a calibrated gain when the exact joint residual variance bound is relaxed for three issued forecasts. Keep the same locked three forecasts, causal prefix, pilot covariance, inclusion marginals and six-reading budget as the previous NOAA experiment. Independence is the baseline. Use the closed ray based on the leading group's worst direction and the two-group Schur complement. Choose its largest closed-form certified step, capped by nonnegative cell probabilities. The design uses only issued forecasts and the historical residual covariance. The added independent white-noise coefficient must remain unchanged.

Test target is a new set of 28 station IDs in the 2023 standard meteorological archive. These IDs must have no previous local station archive or membership in the published comparison cohorts. Select by publisher region and presence in the 2023 file index, with no weather values used. Do not replace unavailable or empty stations. These represent new IDs in an archive year used for other sites.

| Geographic group | Weather station IDs |
|---|---|
| Northern Atlantic | 44009, 44022, 44065, 44066 |
| Western Atlantic | 41033, 41044, 41046, 41048 |
| Gulf and Caribbean | 42013, 42022, 42023, 42058 |
| Pacific Northwest | 46098, 46099, asto3, nwpo3 |
| California | 46059, 46069, cecc1, ljac1 |
| Alaska | 46071, 46072, 46073, 46081 |
| Great Lakes | 45022, 45023, 45024, sblm4 |

Primary endpoint is the joint audit RMSE ratio to independence at 1% permitted relative increase of the worst residual variance. Secondary caps are 0.01%, 0.1% and 5%. Calculate exact expectations over the nine masks rather than sampling. For each cap, report RMSE, immediate winner regret, actual maximum cap, maximum white-noise coefficient difference, numerical fallback count and the ratio of pilot gain to the necessary Schur upper bound. Use 50,000 paired geographic bootstrap samples, seed 914623. Average within station, then within region, then across regions, all with equal weights at each level. A primary improvement requires a 95% ratio interval below one, at least six regions, and all variance and noise checks. Same-window regret does not imply utility for later windows.

Before testing, check the closed ray and upper bound against an independent SDP on predicted contrasts from previously opened stations and an explicit toy family. Recompute the first usable station in each of the first two usable regions from timestamped archives with an independent parser. Compare the fixed ray to an explicit probability enumeration, retaining both check results.
