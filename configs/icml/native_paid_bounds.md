# Paying for gain intervals on a finite weather archive

Freeze the design before opening 2011 weather files or calculating grouped
error outcomes on either cohort. Use the station IDs in the test list of
native_chrono.json at 2011 and 2025. The 2011 records are new to this
experiment. The 2025 records have been analyzed previously. Treat the years
separately. Exclude unavailable files or units with no complete windows,
record reasons, and never substitute station IDs. Existing frozen forecast
menus, scaling and covariance from native_chrono are used as issued.
This is a retrospective archive selection task conditional on the existing
forecasts and on the provider's complete-window eligibility.

Read the first four out of six target frames. Rank windows by the predicted
winner's standardized margin after those four frames, smallest first,
breaking ties in archive order. Before sorting discard the last zero to
three archive windows to form four equal strata of M windows. Full
completion buys the final two frames and corrects one error exactly when
the four-frame decision has full-read excess MSE above 1e-12 (use the
existing ERR_TOL value if numerically different). The sole payoff here is
a corrected forecast choice. Spend exactly M completions, including the
pilots. Sample s=ceil(0.05 M) pilot completions uniformly without replacement
per stratum, with NumPy seed 191707 plus the calendar year. Invert each
hypergeometric tail at 0.05/16, simultaneous over the two years and four
strata, subtract pilot hits to bound remaining hits. Maximize the
worst-case ratio of expected total corrections, including the actual pilot
hits, to the best single full stratum's total corrections. The latter
spends M completions and knows the four stratum totals. Outer intervals
are simultaneous over the pilot draw conditional on fixed archived labels.
Sample the remaining windows uniformly within strata, using randomized
rounding preserving expected quotas and the exact total purchase count.

Compare by conditional expected corrections for the robust allocation,
empirical best stratum, uniform remaining allocation, and the lowest-margin
stratum after identical pilots. Also compare against direct unpiloted
lowest-margin M completions, uniform M completions, and an oracle knowing
individual errors. Report achieved corrections for one rounding and draw,
MSE cost as a secondary diagnostic, and shared prefix and all pilot costs.
The substantive primary test requires at least 1,000 windows, a certified
end-to-end ratio of at least 0.75 on 2011, and a gain of at least 0.05 in
the certified ratio over both empirical-best and uniform remaining
allocations. Separately test whether expected corrections exceed the direct
unpiloted margin policy by 5%. Verify the certificate for each allocation
against all box vertices and report both years even on failure.
