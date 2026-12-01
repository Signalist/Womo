# Confirming joint decoding at the exact minimax variance

Use the same weather forecasts, residual moments, anchor and 18-coordinate audit from the already frozen joint_decode_weather_lock.json. Two consecutive triplets of hourly observations each retain one fixed native variable, exactly six scalar values. The same independent nine-outcome mask law and same 0.05 covariance regularization serve all decoders. Include inverse-probability weighting, unconstrained joint decoding, and joint decoding capped at the baseline's exact largest residual variance. This last design solves for the best joint correction subject to unbiasedness and preserving the baseline's top eigenspace and its covariance couplings, then uses the maximal feasible step on that ray, limited to one. Compare the three designs for identical draws. A direct later conditional decoder from the previous protocol remains a decision-only reference and uses the same acquisition budget.

The primary metric is the capped-to-inverse-probability ratio of score-gap RMSE, with equal weighting across stations within region and then across regions. Predefine a bootstrap over geographic regions with seed 61048 and 50,000 draws. Measure the maximum ratio of worst residual variance (baseline for each issue), the fraction of projected nominal improvement retained, and the separate increase in trace that applies to added white readout noise. In the runtime ensure one-step no-overflow, exact design unbiasedness verified per coefficient and by each exact lottery, and largest eigenvalue at or below baseline within 5e-10 relative numerical tolerance. Eigenspaces within 1e-10 relative of the largest eigenvalue are protected. The primary guarantee concerns measured residuals, with no extra readout noise added to this replay. The later regret of each audit rule uses the same frozen affine score-to-deployment mapping as the joint decoder study. Report paired differences and the direct conditional baseline.

The development pass applies the method to the previously opened 2025 sites. This is not a confirmatory result. Use a disjoint set of station locations and archive year for the new confirmation below. From the public NDBC directory, these 24 station-year archives were chosen without reading their values. Use only the same timestamp and complete-case rules, including without replacing empty files. No current test site appeared in the previously supplied NDBC training, calibration or test lists.

| Geographic group | Frozen 2022 station IDs |
|---|---|
| New England | 44005, 44017, 44018 |
| Western Atlantic | 41008, 41040, 41049 |
| Gulf | 42035, 42036, 42039 |
| Pacific Northwest | 46027, 46015, 46002 |
| California | 46012, 46028, 46042 |
| Alaska | 46061, 46080, 46035 |
| Central Pacific | MOKH1, KLIH1, KWHH1 |
| Great Lakes | 45004, 45006, 45012 |

Use full recorded native units and 12-hour windows from joint_decode.md. Report usable station and region counts plus reasons for missingness. Geographical groups can share weather patterns. Check the exact clipping calculation against independent bisection, and compare some computed solutions to an unconstrained oracle on the minimax set using a separate cone solver. Reparse at least two usable station archives with the independent time parser and independently verify decoder constraints and masked MSE. Code for training and calibration is held fixed. Keep all source hashes and derive the release from a clean extraction.
