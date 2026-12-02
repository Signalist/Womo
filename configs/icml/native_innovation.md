# A one-number prefix-innovation correction on independent smartphone trials

Lock before opening acceleration values. Use the Koya University naturalistic
handheld smartphone gait release, Figshare 30597743 version 1, DOI
10.6084/m9.figshare.30597743.v1. Only its raw three accelerometer columns
are used, in g after division by 9.81. Use the publisher's participant
groups and trial boundaries, with no identity-prediction task or attributes.
Sort numeric participant IDs and permute using NumPy default_rng seed 761255.
Assign 30 to forecast fitting, 35 to direct learned-priority fitting, 49
to calibration and the remainder (276 if all 390 are present) to held-out
evaluation. Keep the same assignments if a person is unusable. In published
row order, split each trial at nonfinite acceleration values. Use all
eligible nonoverlapping 24-frame windows at the original nominal 30 Hz.
Use the first 18 frames as forecast context and the last six for verification.

Fit the same three forecasts and Gaussian gap decoder as in the PADS and
KU-HAR experiments, using only forecast participants. The no-read reference
is chosen on the same forecast group by equal-subject training MSE.
The unit budget is 10% of its no-read-to-oracle improvement plus 1e-12.
Every terminal rule reads the first four target frames. It either uses the
four-frame forecast choice or reads both remaining frames and makes the
exact full-score choice. Acquisitions never use unread accelerations.
The same chronological decoder is used in every policy.

The candidate changes only the score used to decide whether to complete.
Let the training residual covariance about the ridge-18-adjusted anchor
be Sigma, as in the earlier experiments. In a common inverse-gamma
Gaussian scale mixture with unconditional covariance Sigma and degrees of
freedom nu=4, the observed 12-component residual has quadratic innovation
Q=r_obs^T Sigma_obs,obs^{-1} r_obs. The conditional gap means are the same
as those of the Gaussian decoder. A rival with current nonnegative gap m
and Gaussian conditional variance v has a Student t gap with df nu+12 and
squared scale v*(nu-2+Q)/(nu+12). The score is the maximum expected
positive advantage over either rival, using the analytic univariate
t tail with these parameters. No tail parameter is estimated or tuned.

Compare (i) the unconditioned Gaussian-risk priority with the identical
means and baseline covariance, (ii) the KU-HAR direct four-feature
quadratic ridge for four-frame regret, fit on the 35 separate people, and
(iii) the same-risk fixed integer count. A prespecified diagnostic isolates
the Gaussian priority with the Student conditional variance
v*(nu-2+Q)/(nu+12-2) and the same means. All priorities use the existing
exact terminal score and split rank. The same full fitting-cohort charge
is used for each rule, including the rules that require fewer fits.

The primary gate requires at least 200 eligible test people, at most
10% observed unit violations, at least 15% all-in savings versus full
verification charging both training groups and all calibration clients,
and at least 5% fewer test requests than the calibrated integer baseline.
The candidate must also reduce equal-subject mean regret by at least 15%
against both Gaussian-risk and learned-regret priorities when the number
of optional completions is fixed to its realized per-subject number.
Require a positive paired 95% lower endpoint for both improvements and
the fixed-read saving. Use 50,000 shared participant-bootstrap draws with
seed 63019. Report whether the same-budget Gaussian-scale ablation keeps
or changes any gains. Charge training and calibration as separate pilots
as a secondary cost case and report observed results even on gate failure.

Publisher file metadata, archive member inventory, and two forecast-only
CSV headers were checked before calibration or test outcomes. The raw
All_Sensor_390 tree has 390 opaque subject directories with exactly ten
CSV trials each. Lexicographically order these directory keys, assign
internal ordinals 1 through 390, and apply the frozen permutation to the
ordinals. Only the ordinals and record counts are retained in outputs.
Use accx, accy and accz. The archive md5 matches Figshare and its complete
SHA-256 is locked.
