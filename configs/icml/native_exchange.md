# Finite variance allowance with a certified optimum

Compare the original closed-form ray with a four-variable probability optimization under the same 1% permitted relative worst-residual variance increase. Keep the 3-by-3 native choice law, all within-group marginals, inverse-probability weights, and six readings. Compare against product sampling. Use a linear program with successive singular-vector inequalities on the Schur-slack matrix. Each iteration contracts the trial law toward independence to satisfy the exact cap and nonnegative probabilities. The relaxed dual, corrected using the probability-coordinate box, bounds the optimum. Stop at relative gain gap 1e-5 with at most 48 iterations. Check the interval by comparing against the pre-existing conic verifier on its nine development cases. Use exact expectation over the nine possible masks. No policy may use the verification target.

The primary empirical comparison is joint audit RMSE for certified optimization versus the closed ray on a disjoint 2025 NOAA test cohort. Schedule the 28 IDs listed below from data-index metadata before fetching values. Exclude IDs used in earlier local archives or protocols. Retain empty records, with no substitutions. Reuse the frozen persistence and two ridge forecasts, moment and fixed marginal rule. Average equally across windows in a site, sites in a region and regions. Use 50,000 paired region bootstrap draws, seed 231388. The confirmatory improvement criterion is the upper limit below one and at least six usable regions. Also report the certified calibration gain, relative objective gap, feasibility checks, iterations, contemporaneous regret, and following-window regret.

| Geographic group | 2025 station IDs |
|---|---|
| Northern Atlantic | 44029, 44030, 44032, 44033 |
| Western Atlantic | 41052, 41053, 41056, 41037 |
| Gulf | 42026, 42027, 42028, 42031 |
| Pacific Northwest | chao3, poro3, sbeo3, neaw1 |
| California | 46092, lndc1, pcoc1, pryc1 |
| Alaska | 46077, 46078, 46085, jnea2 |
| Great Lakes | 45025, 45026, 45027, wfpm4 |

For following-window selection, fit an affine map from the two exact audit score contrasts to the residual correction of the two later forecast-score contrasts. Train on the original pilot stations only. At test time the map receives the estimated audit contrasts. Evaluate a same-mask conditional predictor of later gaps using only the same early coordinates and the paired pilot covariance. Hold both later selectors fixed for every sampling law. Average regret over masks and report paired region intervals. Later labels never enter the design.

The physical transfer is a retrospective comparison using the same original Twin Gas Sensor Array data and hardware-board split as the previously published pair experiment. Fit a third, reduced challenger using only the six latest prefix values and exactly the earlier training board and penalty. Use board 2 for the later mapping. Hold out boards 3 through 5. Reuse the full forecaster and old covariance. Average within run, then board-condition cell, then across boards in each condition, then across the 40 conditions. Resample conditions, while the hardware population consists of only three tested boards. Score RMSE and the same two decision targets. Report all physical runs and test every feasibility check. No waveforms from the user's separate fluid or EIT project are copied into this folder.

Independently reconstruct the first eligible site per first two eligible weather regions, and at least one native holdout run per board. Use direct enumeration of score error matrices to check the finite-allowance solutions. Weather is the sole prospective comparison. Neither data source tests actual hardware switch overhead.
