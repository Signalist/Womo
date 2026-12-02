# Predicting the signed gain of one additional verification frame

This prospective study uses the 151 official CAPTURE-24 wrist records from
Oxford Research Archive (doi:10.5287/bodleian:NGx0JOMP5). Freeze before opening
any participant data. Randomly permute the official numeric IDs P001-P151
with NumPy default_rng seed 841706. Assign 25 participants to forecasting,
40 to optional-read priority fitting, 36 to risk calibration, and 50 to the
final held-out set. Keep all assignments even if a record is unusable.

Use only the original timestamp and x,y,z acceleration in g. Retain the first
180,000 rows of each public 100 Hz record. Split at invalid data, nonincreasing
timestamps or gaps over 50 ms. Keep every fourth frame starting at the first
frame of each valid segment, then use all nonoverlapping complete 24-frame
windows. Eighteen frames are forecast context and six are targets. Count a
request for all three axes of one 25 Hz stride position. Use interpolation
neither for missing times nor for acceleration. This is an early-record
benchmark, not a complete-day evaluation. Activity and personal metadata
do not enter any fit, score or decision.

Reuse the chronological forecast menu and conditional gap decoder from
OxWalk. Fit them only on the 25 forecast participants. Choose the no-read
reference by their subject-balanced MSE. As before, a participant's mean
excess loss budget is 10% of the reference-to-oracle gain plus 1e-12. The
floor count and at most one optional next-frame rule have the same exact
unit score and split rank as OxWalk. Compare Gaussian next-frame value,
full remaining risk, confidence, and the risk-calibrated fixed count.

Fit one subject-balanced ridge regression per stage on the 40 separate
priority-training participants. The response is the signed complete-window
loss of choosing at stage k minus the loss of choosing at stage k+1, using
the same prefix decoder. Its feature inputs are the Gaussian next-frame
value, full remaining risk, squared norm of the latest observed acceleration
difference, and mean squared norm of the last six observed differences.
The candidate uses all four nonnegative values, replacing each by
log(1 + value/scale) where the scale is its median positive value in the
priority-training windows, or one when there is no positive value.
Standardize these training features by subject-balanced moments and use
their linear, square, and pairwise product terms. Apply subject-balanced
ridge with penalty 0.01, an unpenalized intercept and a minimum feature scale
of 1e-12 (replace smaller scales by one). The learned ordering is the predicted
signed gain. Convert it monotonically to a positive priority by
0.5 + arctan(predicted gain / scale)/pi, using the subject-balanced RMS
training response for scale or one if below 1e-12. Derive all policy scales
from the same 40 priority-fitting participants, using each stage's median
positive priority or one. Full training labels are available in this stage.

Calibrate once on the 36 other participants, using rank ceil((n+1)*0.90),
then evaluate untouched test participants. The primary requires 40 eligible
test people, a budget exceedance in at most 10%, inclusive fleet saving
of at least 15% over full reads, and at least 5% test read saving against
both fixed count and the best of the Gaussian, full-risk, and confidence
priorities, with all paired 95% lower endpoints above zero. Fleet savings
charge the complete calibration cohort. Report separately the extra-pilot
cost and a sensitivity count also co-serving the 25 and 40 fitting
participants with full reads. Secondary evaluation holds the learned
policy's floor and optional read count per person fixed and assigns that
count by each other priority and by complete outcome differences, to
separate ranking quality from calibrated read volume. Report paired
participant-bootstrap intervals from 50,000 draws with seed 67919.
Eligibility, safety, cost, conditional equal-budget gain and exclusions
must be reported even when a primary gate fails.

The publisher ZIP stores capture24/Pnnn.csv.gz. The archive member headers
and two of the frozen forecast-training streams confirm the columns
time,x,y,z and that the clock is printed as an ISO 8601 datetime with
fractional seconds. Use the public archive entry rpr76f381b. The priority
comparison uses the minimum point estimate of mean requests among the
three locked priority baselines, regardless of their realized risk. The
paired intervals and risk counts of all baselines remain visible.

After the first held-out replay, we added a descriptive check for reading
only the learned rule's fixed floor, with no optional requests. It uses
the already recorded floor loss and changes neither calibration nor the
locked gates. We report the maximum possible inclusive saving for this
floor and the number of calibration people whose integer safe-tail score
requires a larger count.
