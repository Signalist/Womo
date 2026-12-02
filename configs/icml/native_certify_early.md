# Stopping paid labels when the decision is already certified

Freeze before accessing the 2013 files or replaying any sequential audit.
Use the 48 stations and the frozen forecast, four-frame confidence strata,
binary error payoff, capacity M per stratum and M total completions from
native_paid_bounds.md. Test only the 2013 archive. It is an independent
calendar replay on the same station list. Report all scheduled stations,
including unavailable or ineligible records. Never substitute records.

Randomly permute each stratum with seed 120912 + year. At pilot depths
8, 16, 32, ... strictly below ceil(0.05 M), plus that final depth, reveal
the same cumulative number s per group. Discard duplicate depths. At each
look compute simultaneous intervals for the four remaining binary totals by
inverting the two hypergeometric tails. Split error 0.05 equally across the
sequential and fixed procedures, groups and tails. For the sequential rule
also divide by the total number of scheduled looks. Choose the stratum
with the most pilot hits, breaking ties toward the lowest predicted margin.
Certify the conditional expected number of corrected errors after spending
all remaining purchases in that group, including already corrected pilot
errors in the numerator. The oracle in the denominator has M purchases and
knows each group's total errors before paying for any labels. Stop at the
first look whose exact box certificate reaches 0.95, or use the final look
when it cannot. The policy uses four affine comparisons at two endpoint
choices each. Never fit a ranking model or optimize allocations.

Compare with the same empirical-best rule at the final fixed pilot depth,
using its single-look allowance and the same prefix of each permutation.
Compare against the direct lowest-margin rule that uses no pilots,
uniform unpiloted reads, and unrestricted individual-error oracle. Charge
all pilot purchases and all four mandatory target frames. Report expected
and realized corrections, mean remaining excess MSE, both certificate
paths and interval coverage. Conditional expected corrections, given the
observed pilot, are the certified quantity. The confirmation gate requires
at least 1,000 windows, a sequential certificate of at least 0.95, at least
0.05 higher than the fixed certificate, and expected corrections at least
95% of the unpiloted lowest-margin rule. Report whether more errors are
corrected than by that unpiloted rule. The earlier 2011 and 2025 results
informed this design and do not count as fresh evidence for it.
