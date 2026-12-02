# Batch four-frame verification on independent PADS participants

Freeze this study before opening any accelerometry outcomes. Use PhysioNet
PADS v1.0.0 (doi:10.13026/m0w9-zx22). Only use raw left-wrist triaxial
acceleration in g for the 469 documented participant IDs 001 to 469. The
analysis is for mechanical forecast verification. Do not open or use
diagnoses, demographics, questionnaire records, or right-wrist signals.
Use ID only to group recordings and define the split. Sort IDs and use
NumPy default_rng seed 880157. Assign 35 to forecast fitting, 45 to priority
fitting, 49 to calibration and 340 to test. Preserve assignments on missing
or unusable recordings.

Each raw task recording forms its own boundary. Discard its first 50
source rows, following the release's documented initial vibration.
Split further at nonfinite acceleration rows. Take every fourth original
row in each valid segment, from its first row, for a 25 Hz audit stream.
Keep all complete nonoverlapping 24-frame windows, regardless of task.
The first 18 frames give forecast context. The audit requests all three
axes at each of six target frames. Task identifiers are for boundaries only.

Use the forecast menu and conditional Gaussian gap decoder of KU-HAR, fit
only on the forecast cohort. Select the no-read reference by subject-balanced
training MSE. The participant's real mean regret budget is 10% of its
no-read to full-read oracle improvement plus 1e-12. All terminal rules take
four frames in every window first. They may then complete any window with
both remaining frames, making its realized error relative to the oracle zero.

Use the same four prefix inputs and quadratic subject-balanced ridge fits
as the KU-HAR development replay. Train on the priority-fit participants to
predict (1) full-target regret of the four-frame choice and (2) improvement
of full verification over the no-read reference. Clamp both predictions at
zero. Treat all eligible four-frame prefixes of a participant as an available
batch. Order their windows by predicted regret, using published member and
window order for ties. For a candidate completed count k, define the score
as mean predicted remaining regret divided by 0.10 times mean predicted
reference improvement plus 1e-12. Complete the fewest windows with score
strictly below one calibrated threshold, using full verification as fallback.
For calibration let k* be the first completed count meeting the real unit
budget. Use minus the predicted ratio at k*-1 as its nonconformity score,
with negative infinity at k*=0. Use split rank ceil((n+1)*0.90).
Explain why this is exact even with prediction error and ties.

Matched controls are the absolute batch remainder (same ordering and
calibration, without budget division), the global KU-HAR-style terminal
gate with the same unrestricted learned regret score, and a global
Gaussian remaining-risk gate. Also compare the risk-calibrated integer
read count, using the same menu and exact safe-tail rank in all controls.
The lowest held-out mean frame count among the three adaptive controls is
the registered strongest adaptive comparison. Read-use and budget counts
are reported for every method. As a secondary diagnostic only, take the
learned rule's realized total optional completions across test participants
and allocate the same total by pooled raw priority. This separates between
participant allocation from within participant ranking at the same cost.

The primary gate requires at least 300 eligible test people, observed
violations in at most 10%, and at least 15% all-in request saving against
full verification with forecast-fit, priority-fit and calibration people
charged as full-read clients. It also requires at least 5% fewer mean
test reads than both fixed counts and the strongest adaptive control,
with positive paired lower 95% endpoints. Use 50,000 participant bootstrap
draws with seed 36196. Also report the calibration-only co-service and
extra-pilot cost scenarios. This study evaluates batch retrospective
access after four chronological frames per window. It makes no clinical
decision or prospective streaming claim.

The versioned PhysioNet manifest contains hashes for 5,159 selected
left-wrist records. Only these files are used. Retrieval may use the
public PhysioNet AWS mirror and verify every returned record against the
publisher manifest. The two forecast-training files have a leading relative clock before the
six documented signal columns. Its median interval is 0.010 seconds.
Use headerless columns two through four for acceleration. This format
correction was frozen before reading any calibration or test signals. Package only result summaries,
code, and provenance, following the source licence for the recordings.

After inspecting the locked replay, add two finite-cohort hindsight
diagnostics at the locked total number of completions. In the first
replace the predicted budget by the true budget while holding the learned
regret path and ordering fixed. In the second replace the regret path and
ordering by full-target truth while keeping the fitted budget. For each
variant, sort the ratios immediately preceding individual completion
increments across participants. Take the largest values up to the same
total number of completions. Preserve within-participant prefix order on
ties. Neither substitution contributes to any locked test or decision.
