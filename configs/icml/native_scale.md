# Independent test of a single Gaussian variance correction

This study independently tests the simple scale-only priority seen on the
Koya archive. Freeze it before opening acceleration values. Use the chest
accelerometer of the published University of Puerto Rico–Mayagüez wearable
IMU HAR v2 release, DOI 10.5281/zenodo.15830858. Use only its triaxial
acceleration in g, with no activity labels, other sensors or demographics.
Sort subject codes numerically and apply NumPy default_rng seed 816042.
Assign eight to forecasting, ten to direct-priority fitting, nine to
calibration and all remaining subjects to testing (40 if all 67 are present).
Keep the assignments on missing or unusable data.

Use one ordered recording per subject. Cut wherever acceleration is invalid,
keep every second original frame within each valid segment, and use all
nonoverlapping complete 24-frame windows at 25 retained frames per second.
Use 18 frames as forecasting context and six as targets. As in Koya, the
no-read reference is fitted on the forecast cohort. Set the true unit
budget to 10% of its no-read-to-oracle improvement plus 1e-12.
The runtime always observes the first four targets, then either stops or
buys both remaining targets and takes the full-score winner.

The sole candidate modification multiplies each Gaussian remaining-gap
variance by (2+Q)/14, where Q is the Mahalanobis energy of the 12 observed
target coordinates about the frozen ridge-18 residual anchor. The Gaussian
gap means and chosen winners stay fixed. The multiplier is the fixed
nu=4 common-scale conditional-variance formula from the Koya comparison,
with no local fit of a degree of freedom or slope. The conventional
Gaussian uses factor one. The strongest separate learned priority is the
four-input, subject-balanced quadratic regression already used at Koya.
The Student diagnostic uses the same updated variance and the conditional
t tail. Every policy uses independent unit-level split rank and the exact
terminal regret score. The calibrated fixed-count comparator uses the
integer safe-tail score over stages zero through six.

The primary gate requires at least 35 eligible test subjects, observed
budget violations in at most 10%, all-in savings of at least 15% versus
full reads charging both whole fit cohorts and calibration clients, and
at least 5% fewer mean test reads than the fixed count with a positive
paired 95% lower endpoint. At equal realized optional counts for each
test subject the candidate must reduce mean regret by at least 15% versus
both conventional Gaussian and direct learned priorities, also with
strictly positive paired lower endpoints. Use 50,000 shared bootstrap
draws from the test subjects with seed 176831. Show the calibrated Student
comparator and matched-count tail diagnostic. Report common fitting and
calibration as extra pilots, and report the actual additional-pilot
sensitivity for the analytic candidate, which needs full labels from the
forecast and calibration cohorts only. The latter keeps the held-out
delivery population fixed and does not change primary accounting.

The experiment is a sensor verification replay. Report the estimated
risk, paired effects, complete window counts, eligibility, and requester
costs even if the gate fails.

The published article describes g and the archive README describes m/s².
Use the three chest columns exactly as stored, without a unit conversion.
The release removes transitions and omits timestamps, so windows refer to
consecutive archived rows. The filename and column names were checked on
the header of forecast subject 15 before calibration or test scoring.
