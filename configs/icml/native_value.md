# One optional chronological frame on OxWalk

Freeze this protocol before opening raw outcomes. Use the Oxford Research
Archive release OxWalk_Dec2022.zip (uuid:19d3cb34-e2b3-4177-91b6-1bad0e0163e7).
Use only the 25 Hz wrist accelerometer, in g, from the 39 official subject
files. Sort distinct publisher IDs naturally before NumPy default_rng
permutation (seed 47291). Use nine training subjects, nine calibration
subjects and the remaining 21 as held-out tests. Keep the assignments if
any trace is unusable. Split a trace on invalid acceleration, nonincreasing
timestamps, or a gap over 200 ms; where the release omits timestamps use row
order and split only on invalid acceleration. Keep all nonoverlapping
complete 24-frame windows in each segment. The first 18 frames are past
context. The last six are targets. Each chronological request returns one
entire three-axis frame. Forecasts, acquisition, and evaluation do not use
step annotations or participant attributes.

Reuse the PAAL menu, training-weighted covariance and prefix gap decoder,
fitting on the OxWalk training subjects only. The reference is the better
subject-balanced training-MSE no-read forecast between the fixed forecast
and the prefix-predicted winner, with ties going to the fixed forecast.
The per-subject budget is 10% of the no-read to full-read oracle loss
improvement plus 1e-12. A policy retains the same risk target throughout.

At prefix length k of the target window consider only stopping or obtaining
one more frame. A candidate value is the maximum over the two rivals of
the Gaussian expected positive advantage over the current winner after the
next frame. Use the current predicted score gap for the mean and the
reduction of its conditional variance after the next frame for the update
variance. Set the value to zero for zero update variance. Use the marginal
normal formula without integration or Monte Carlo. For fair comparison
the full-posterior risk priority uses the entire remaining gap variance in
that same formula. The confidence priority uses 1/(1 + the smallest
standardized winning gap). The priorities share the same path and choice.
For each priority and prefix count use the median of positive training
values as its deterministic scale s, or one if none is positive.

A single real index t in [0,6] sets the common floor count floor(t) and
at most one optional extra frame per window. At stage k, an extra read
occurs iff t >= k+0.25+0.5*s/(s+v), where v is that priority. Integer
indices implement the exact fixed-count policies. The threshold order is
strictly increasing with read counts. Compute each calibration subject's
smallest index beyond which all larger indices always respect its budget,
using the exact interval endpoint sweep. Calibrate its ceil((n+1)*0.90)
split rank. The fixed comparator calibrates the identical safe-tail
statistic on integers alone. A rank over n defaults to full reads.
Sequentially apply the thresholds using only acquired readings. The
usual subject-exchangeability guarantee applies even if the Gaussian
approximation used to prioritize reads is imperfect.

Report the stage, frame requests, wrong windows, mean squared error,
fraction of the full-read improvement retained, number of subjects over
budget, and calibration charges for each policy. Use 50,000 shared paired
subject bootstrap draws, seed 29319. The primary gate requires at least
20 eligible test subjects, no more than 10% over budget, at least 15% fleet
savings versus full verification when calibration subjects are also served,
and a strictly positive lower 95% limit for test savings. It also requires
at least 5% fewer mean test reads against each of the fixed count,
full-posterior, and confidence comparators, with strictly positive paired
95% lower limits. Report gaps even if the gate fails. For a secondary
diagnostic only, hold each participant's realized number of extra frames
fixed and allocate them by the complete-data loss difference of reading
k+1 rather than k. This reveals the attainable margin in the same class
without influencing any decision or accompanying guarantee.

Before opening any calibration or test outcomes, the archive listing confirmed
all 39 members of Wrist_25Hz. The publisher README and two training IDs
confirmed x, y, z, and timestamp columns and a median 40 ms clock step.
Parse ISO 8601 timestamps at their published precision. The frozen source
is identified by DOI 10.5287/bodleian:ORQ2abnbR and the recorded SHA-256.
