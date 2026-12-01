# Shared readouts for a weather forecast menu

The test compares three issued forecasts of the same six-hour NDBC verification window using one common six-scalar readout. The menu is persistence, ridge using the last prefix reading and cyclical clock features, and the earlier full-prefix ridge. Both ridges use the same training archives and the original 0.01 ridge penalty. Reuse the previously frozen full-prefix forecast and residual calibration. Fit the reduced ridge only on its historical training archives. No test values enter either fit. The reduced predictor and its code and source digests are locked before opening any new station-year values.

Use the same timestamp, prefix, window and channel conventions as the earlier weather trials. With three candidates, use the two columns of the orthonormal Helmert basis [(1,-1,0)/sqrt(2), (1,1,-2)/sqrt(6)] to report all differences without picking a reference forecast. Both estimators use the original ridge residual anchor. The two groups are consecutive audit triplets, each retaining one native channel at all three leads. Independently draw a channel in each group by RMS contribution to the sum of the two pilot score variances and mix one percent uniform. Evaluate inverse-probability decoding, unconstrained calibrated joint decoding, the fixed-law joint decoder capped at the exact vector minimax variance, and a biased conditional covariance comparator with the same masks. The minimum-noise coupling is assessed by the rank obstruction, with numerical rank threshold 1e-8.

The primary endpoint is the capped-to-inverse-probability ratio of joint audit RMSE. Compute squared Euclidean error on the two score coordinates per draw, average over all nine common masks, average equally within station and region, and take the square root. Use 50,000 paired region bootstrap samples at seed 128071. A confirmatory benefit requires an interval upper bound below one, at least six usable regions, and the per-window exact variance constraint within 5e-10 relative tolerance. Report all sites and exclusions. Secondary outcomes are regret and error rate for identifying the lowest-loss forecast on that audit window, and expected white readout-noise coefficient. Do not interpret a same-window winner as optimal on later data. Independently reparse the first usable site in each of the first two usable geographic groups in the listed order and use direct variance bisection to verify the scorer. Include mathematical controls for the coupling rigidity and winner-regret bounds.

Test use only the following disjoint station IDs from the publisher's 2024 file index. This is a new-station prospective replay in a previously evaluated archive year, with no earlier values from the named stations in the project. If a locked station has no complete window, report it and leave it empty.

| Geographic group | 2024 station IDs |
|---|---|
| Northern Atlantic | 44011, 44014, 44041 |
| Western Atlantic | 41004, 41009, 41047 |
| Gulf | 42040, 42056, 42057 |
| Pacific Northwest | 46087, 46088, 46097 |
| California | 46047, 46053, 46086 |
| Alaska | 46066, 46070, 46084 |
| Central Pacific | 51wh1, iloh1, nwwh1 |
| Great Lakes | 45013, 45014, 45161 |
