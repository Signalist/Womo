# Independent whole-frame WISDM test

Protocol locked before opening any raw participant record or calculating any
outcome. WISDM is a new source for the buffered early-stop method. Use the
publisher's raw phone accelerometer records for IDs 1600 through 1650 and
one pseudorandom permutation (NumPy default_rng, seed 991738) of the ascending
IDs. The first 12 are for training, the next nine for split calibration, and
the last 30 for testing. Keep the assignments if a recording is unusable.
Report exclusions and retained windows per person.

In file order, split at malformed records, activity changes, nonincreasing
timestamps or gaps exceeding 250 million nanoseconds. Start nonoverlapping
24-frame windows at the first frame of each resulting segment. Use the first
18 frames as a prefix and the last six as targets. Ignore the final short
remainder of each segment. Activity codes only define boundaries. Divide all
three acceleration channels by 9.81 before fitting or scoring. A request returns
one stored frame with all three axes together. There are exactly six possible
requests. The test models never use subject or activity identifiers.

The menu is last-frame persistence and separate 4- and 18-history ridge models.
Standardize training features consisting of last acceleration and the preceding
acceleration differences relative to the last frame. Use equal weights per
training person, ridge penalty 0.001 relative to the mean squared loss, an
unpenalized intercept, and target acceleration differences relative to the last
frame. Replace feature scales below 1e-12 by one. Estimate the 18-history
forecast's mean and centered covariance of in-sample residuals, equally weighting
training persons. Add one percent of mean diagonal variance to the diagonal.
Use the corrected 18-history prediction as a decoding center only. Choose the
fixed no-read forecast by subject-balanced complete training MSE.

Freeze the full readout graph and common greedy path using next-frame posterior
gap variance summed over contrasts incident to the current winner, breaking
ties by earliest frame. Using all windows of each calibration person, calibrate
both the highest reachable first-trigger confidence of an incorrect choice
and the maximum one-sided winning-gap error over the proper readout states.
Use the same rank ceil((n+1)*0.90) for both. Use a strict threshold, and at six
frames use the exact scores. Separately calibrate the chronological sequence
with the wrong confidence record and its matched one-sided winning-gap band.
A positive regret above 1e-12 is an error. After fixing all calibration
thresholds, use full test targets only for scoring and reporting the fixed
policies, without using them to fit, choose or calibrate a policy.

The primary buffered test requires at least 20 held-out persons with eligible
windows, at least 15% read savings over full verification counting all nine
calibration clients at full budget, a positive lower endpoint of a paired
95% subject-bootstrap interval for test-phase savings, and errors in at most
10% of the held-out persons. It also requires at least 2% lower subject-mean
reads than the equally calibrated buffered one-sided band, with a 95% lower
endpoint above zero. Use 50,000 shared participant bootstrap draws with
seed 19723. Report complete and attempted sample counts, confidence cutoffs,
error windows and persons, forecast MSE, regret, average frame reads, fleet
savings and savings if calibration is an additional pilot with no service
credit. Report the minimum number of similarly distributed test windows needed
to pay back the extra pilot. Against the fixed no-read forecast, at least
5% lower subject-balanced test MSE with lower 95% endpoint above zero is
a separate practical comparison. The chronological study is secondary.
