# Certifying realized corrections within the purchase budget

The 2011, 2013 and 2025 results informed this design. Freeze the complete
procedure before fetching the 2010 and 2014 records. Use the 48 station
IDs from the native_chrono weather test list in each new year, its full
public-file inclusion rules and frozen forecast fits. Each year is a
separate finite population. Regions, instruments and station identities
may recur. Discard at most three trailing archive windows before forming
four equal groups of size M by the masked four-frame standardized margin.

Spend exactly M two-frame completions. In each of the three higher-margin
groups sample ceil(0.01 M) windows without replacement. Assign every other
completion to the lowest-margin group. A randomized ordering per group
from NumPy seed 914132 plus the calendar year implements all policies with
shared permutations. Count an error correction for full-vs-prefix excess
MSE above 1e-12. Secondary loss is the residual mean excess MSE. Numerator
for certification is the observed total C of corrected errors across all
purchased windows. Comparator is the largest of the four unknown group
error counts, i.e. the total corrected by the best complete equal-size
group using M purchases. Also report the stronger individual-error oracle.

For each group invert the lower hypergeometric tail at alpha=0.025 to get
its one-sided upper bound on its total. Use the maximum of these upper
bounds as denominator. This bounds the best group's total at 97.5% per
year since its identity is fixed by the population, giving joint 95%
coverage for the primary policy across the two years. If all upper bounds
are zero, report a unit certificate by convention. Truncate ratios at one.
The certificate concerns the realized purchases, with no resampling on
failure. The fixed comparators allocate 5% rounded up to each rival
(the exploration cost of the earlier equal pilot), 0% to rivals, or near
uniform counts. Compute the same one-sided certificate for each, with no
simultaneous policy-selection claim. For zero rival observations the
upper count is M. No comparator or tuning changes the deployed policy.

The primary gate in each year requires >=1,000 windows, realized
certificate >=0.95, >=0.05 more than the fixed 5% certificate, and
>=95% of direct unpiloted corrected errors. Both years must pass.
Record whether each beats direct in raw corrections, individual oracle
and residual MSE. Check upper-limit coverage against complete hidden
labels after decisions. Exhaustively validate small population coverage
and compare one-sided endpoint calculations with finite enumeration.

Following completion of both confirmation tests, record a secondary
diagnostic using the same purchases and the existing nine-hour forecast
outputs. This is a retrospective check on the same two archives. In each
window compare the four-frame selected model with the winner after all
six target frames. Score their issued predictions strictly on hours seven
through nine. Apply the already determined primary and direct purchase
masks. Also score all-four, all-six and the later-outcome oracle. Report
equal-site future MSE, window-weighted future MSE and paired equal-site
relative improvement intervals over 50,000 bootstrap resamples at seed
326911 plus the year, against four frames and direct allocation. This
cannot establish a causal deployment advantage because the batch margin
quantiles were formed across the archive and the fits postdate these years.
