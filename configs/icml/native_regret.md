# Exact unit-regret calibration on new PAAL wrist recordings

This is a confirmation on PAAL ADL Accelerometry v2.0 (Zenodo 5785955).
Freeze the protocol before downloading the release or inspecting acceleration.
Use the publisher's 52 participant IDs, sorted numerically then permuted using
NumPy default_rng seed 148021. Assign 12 to training, nine to calibration,
and the remaining 31 to locked testing. Never reallocate participants.
Report all exclusions. Use only the native three-axis wrist acceleration
from data.zip. Each recording is one segment. Remove documented format
metadata, split on any invalid data row, and keep all complete nonoverlapping
24-frame windows from each remaining segment in file order, in the original
units of g. Each window has an 18-frame past and six future frames.
Each future request reads one intact three-axis frame.

Reuse the WISDM forecast menu, subject-balanced fit, covariance and conditional
gap prediction. Fit only on PAAL training participants. Use the shared
chronological path (zero through six consecutive frames) as primary. An
offline buffered path that uses the shared greedy posterior incident-gap
variance rule is secondary. At each proper step the predicted winner and its
least standardized margin give the decision and confidence; at step six use
the exact winner. Choose a no-read reference between the fixed training-MSE
winner and the prefix-at-zero predicted winner by subject-balanced training
MSE, with ties resolved in favor of the fixed forecast. All candidates and
both read orders share this reference. Do not give participant, activity or
trial metadata to any forecast or stopping rule.

For each participant let D be the average loss of the no-read reference
minus the average loss of the oracle in the menu. A policy is unsafe when
its average excess MSE over the same oracle exceeds 0.10 D plus 1e-12.
This tests retention of 90% of the MSE benefit of full verification, with
the benefit measured per participant. Thresholds can vary only by named
method and read order. For each calibration participant enumerate every
record-confidence interval [prior record, current record) at proper steps,
with lower endpoints clipped to zero. At a given threshold the policy's
regret is the weighted sum on its attained intervals. Calibrate the largest
unsafe right endpoint using the ceil((n+1)*0.90) order statistic. Compare
a separable upper-envelope rule using, at each threshold, the sum of each
window's maximum regret over that window's subsequent eligible thresholds.
This is a matched confidence-rule baseline with the same safety event. Also
calibrate the minimum fixed count that is safe at all later counts, using the
same rank and loss budget. Retain the corresponding exact-winner
(first wrong exit in any window) rank-calibrated policy as a stricter
comparison; it does not match the new risk target.

Primary practical gate for chronological exact unit-regret: at least 20
eligible test subjects, at most 10% exceeding their regret budgets, at least
15% fewer cumulative frame requests than full verification including
calibration clients, and a strictly positive paired 95% subject-bootstrap
lower bound for the test-phase saving. Scientific gate: at least 5% fewer
participant-mean reads than both the matched separable rule and the
risk-calibrated fixed count, with paired 95% lower endpoints above zero.
Record each gate separately and count the study as passing only if both hold.
Report the recovered fraction of oracle improvement, regret, all observed
violations, early stops, per-subject calibration scores, test frame costs and
the alternate incremental pilot cost. If the no-read reference already has
zero excess regret for a participant, retain the participant and use only
numerical tolerance in the budget. Resample test participants 50,000 times
using shared draws with seed 701294. Report both chronological and buffered
outcomes regardless of result; the buffered comparison is secondary.

Before calibration and test records were opened, two training participants
confirmed the release uses three numeric columns without timestamp or
sampling-rate header rows. Raw counts are divided by 64, following section
2.1 of the companion data paper (doi:10.1016/j.dib.2022.107896). Use the
release membership convention dataset/<activity>_<id>_<repetition>.csv,
with publisher registry IDs only. Do not use activity or trial identifiers
for weighting, predicting or stopping. Source MD5 and SHA-256 are pinned.
