# Four-frame chronological verification with terminal completion

Use the KU-HAR v5 publisher's raw time-domain archive (doi:10.17632/45f952y38r.5).
Lock before opening acceleration readings. Require the release to support a
documented participant identifier, distinct from activity, recording, and
subsample IDs. Sort participant IDs numerically and use one NumPy default_rng
permutation with seed 538187. Assign the first 10 to forecast fitting, the
next 11 to priority fitting, the next 19 to calibration, and the remaining
50 to testing. Keep the assignment if any data are unusable. Do not create
pseudo-participants from activity IDs or treat trials as independent people.

Use only the raw accelerometer timestamp and the three acceleration axes,
scaled from m/s² to g by 9.81. Keep the publisher's recorded row order.
Start a new segment on a new trial, an invalid record, a nonincreasing time
or a time gap over 200 ms. Within each segment, keep its first frame, then
the first available frame at least 40 ms after the last kept frame. Preserve
the recorded values without interpolation. Discard incomplete end windows
and use all nonoverlapping 24-frame windows. The first 18 frames supply
forecast context and the last six are the verification targets. This is a
raw-time reduction with nominal maximum retained rate of 25 Hz. No activity,
person, trial or phone metadata enter forecasting or acquisition features.

Fit the same three forecasts and Gaussian gap decoder as CAPTURE-24 on the
forecast people. Use the better subject-balanced training-MSE no-read
reference between the fixed issued forecast and the zero-prefix decoder's
winner, with ties favoring the fixed model. Set each participant's mean
regret budget to 10% of its reference-to-oracle gain plus 1e-12.

Always read the first four target frames. Make exactly one binary decision
per window, either use its four-frame choice or read both remaining frames
and use the complete-data winner. Train one 15-coefficient quadratic ridge
on the 11 priority-fit people, using their observed four-frame regret as the
target. Use the same four frame-four features and preprocessing as in
native_gain.md. After the signed prediction is made, use its strictly
increasing arctangent transform as the priority. Complete four-frame regret
is nonnegative, though the fitted linear output may be signed. Compare
matched full remaining Gaussian risk, confidence, and a uniform
pseudorandom priority. To make the random comparator reproducible without
using subject or target values, generate a vector of uniform [0,1) values per
participant with the same fixed generator seed 47513 in published trial
order. All methods share the decoder and physical read schedule. The
same-risk fallback comparator calibrates the exact fixed-count safe-tail
score over integer counts zero through six.

At a threshold t, complete a window exactly when its priority exceeds t.
The participant's remaining regret sums the uncompleted windows' full-data
four-frame regret. Compute the largest safe boundary for the strict gate,
grouping equal priorities and choosing a conservative boundary on ties.
Use the ascending safety score -boundary with the same ceil((n+1)*0.90)
split rank and a full-read fallback if the rank is unavailable. Zero
regret with no reads beyond the common four gives an infinite safe
boundary and an extended-real score. State the resulting marginal
participant-level guarantee under exchangeable units and a fixed fit.

The primary gate requires at least 40 test participants, at most 10% over
budget, at least 15% fleet savings over six frames when all new forecast-fit,
priority-fit, and calibration people are also served at full audit cost,
and at least 5% fewer test frames than both the risk-calibrated integer
baseline and the cheapest matched priority, including the uniform rule.
Use positive paired 95% lower limits for both required comparisons.
Report 50,000 participant bootstrap draws with seed 141701. Count
calibration-only co-service and the separate-pilot alternative in addition
to the all-in primary denominator. Compare equal per-person optional
counts across priorities and with the hindsight largest observed losses.
Report calibration scores, test costs, violations and any practical
failures independently of the other gate outcomes.

Archive membership and two forecast-training records were checked before
opening calibration or test readings. The public ZIP contains all 1,945
trial CSVs but 89 distinct participant prefixes, consistent with the
[DAGHAR reader's user-code convention](https://github.com/H-IAAC/DAGHAR/blob/master/readers.py#L65)
and a [separate grouped KU-HAR analysis](https://arxiv.org/abs/2610.23941). Therefore the fixed 10/11/19 partition leaves 49 held-out
people, with no replacements. The acceleration clock is stored as decimal
seconds. Two forecast-only standing records span 60.43 and 61.99 seconds
with a median step of 0.010 seconds, despite the release text referring
to milliseconds. Read columns 1–4 without a header and convert the clock
to milliseconds before applying the locked rules. Compare clock limits
with 1e-9 ms roundoff allowance. The SHA-256 matches the publisher value.

The secondary hindsight bound sorts observed four-frame regrets within
each unit and completes the smallest leading set required to meet its
budget. Charge these hypothetical requests under the locked fleet cost.

After the locked held-out evaluation, additionally evaluate the learned
priority at the maximum of the existing 19 calibration scores. This is
a post-replay sensitivity to a more conservative rank, leaving the
registered 18th-rank test and its gates unchanged. Discuss finite-cohort
randomization under tie-free scores when assessing a single draw's error
count.
